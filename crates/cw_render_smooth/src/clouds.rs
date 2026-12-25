//! Volumetric cumulus (`smooth_clouds.wgsl`): two tileable 3D noise textures baked once, a weather
//! map of the cloud cover (from the climate through [`CloudWeather`], climatology elsewhere), a
//! quarter resolution march spread over four frames (2 x 2 checkerboard) with reprojection, a full
//! resolution composite over the opaque frame, the cloudy sky dome the water reflects and the sky
//! light integrates, and a 512^2 top-down cloud shadow map the scene shaders sample.
//!
//! Render only: the clouds read the climate's cover and never feed back into the simulation.

use crate::atmos::{AtmosGpu, SKY_VIEW_SIZE};
use cw_core::glam::{DVec2, DVec3, Mat4, Vec3};
use cw_data::CloudsData;

pub(crate) const CLOUDS_WGSL: &str = include_str!("../assets/shaders/smooth_clouds.wgsl");

/// Edge of the weather map in cells.
pub const WEATHER_SIZE: usize = 256;
/// Edge of the base shape noise in texels.
const SHAPE_SIZE: u32 = 128;
/// Edge of the detail noise in texels.
const DETAIL_SIZE: u32 = 32;
/// Edge of the cloud shadow map in texels.
const SHADOW_SIZE: u32 = 512;
/// Ground covered by the cloud shadow map (m).
const SHADOW_EXTENT_M: f64 = 8000.0;
/// The shadow map is rebaked this often (s of animation time), or when the camera has moved
/// this far from its centre (m).
const SHADOW_PERIOD_S: f32 = 0.5;
const SHADOW_RECENTRE_M: f64 = 1000.0;
/// Primary march steps (the pass gate of the spec: at most 48).
const MARCH_STEPS: f32 = 48.0;
/// In a full storm the cloud cover is at least this everywhere (a closed rain deck).
const STORM_COVERAGE: f32 = 0.9;
/// A full storm's clouds are this much denser (dark, heavy bases)...
const STORM_EXTINCTION: f32 = 0.8;
/// ...and their sky-lit ambient this much dimmer.
const STORM_DARKENING: f32 = 0.15;
/// A full storm's sky light inside the clouds is this much grey (overcast is colourless).
const STORM_GREY: f32 = 0.8;
/// Format of the march and history targets.
const TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// The cloud cover the renderer draws, built by the application from the climate.
#[derive(Clone, Debug, PartialEq)]
pub struct CloudWeather {
    /// Cloud cover 0 (clear) to 255 (overcast) per cell, row-major (`z * 256 + x`), 256 x 256.
    pub coverage: Vec<u8>,
    /// World position (x, z) of the minimum corner of cell (0, 0), metres.
    pub origin_m: [f64; 2],
    /// Edge of one cell in metres.
    pub cell_m: f64,
    /// Wind at cloud height (x, z) in m/s.
    pub wind_m_s: [f32; 2],
    /// Cloud base (m, world y).
    pub base_m: f32,
    /// Top of the tallest cumulus (m, world y).
    pub top_m: f32,
}

impl CloudWeather {
    /// Uniform cover over a map centred on `(x, z)` (climatology, no climate data).
    pub fn uniform(data: &CloudsData, centre_m: [f64; 2], cell_m: f64) -> Self {
        let half = cell_m * WEATHER_SIZE as f64 * 0.5;
        Self {
            coverage: vec![coverage_byte(data.climatology_coverage); WEATHER_SIZE * WEATHER_SIZE],
            origin_m: [centre_m[0] - half, centre_m[1] - half],
            cell_m,
            wind_m_s: data.wind_m_s,
            base_m: data.base_m,
            top_m: data.top_m,
        }
    }
}

/// A cover fraction (0 to 1) as a weather map byte.
pub fn coverage_byte(fraction: f32) -> u8 {
    (fraction.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Mirrors `Clouds` in `smooth_clouds.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct CloudUniform {
    cam: [f32; 4],
    cam_fwd: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    sun: [f32; 4],
    prev_view_proj: [[f32; 4]; 4],
    layer: [f32; 4],
    phase: [f32; 4],
    noise: [f32; 4],
    weather: [f32; 4],
    shadow: [f32; 4],
    sizes: [f32; 4],
    misc: [f32; 4],
    storm: [f32; 4],
    tint: [f32; 4],
}

/// What the scene shaders need to sample the cloud shadow map (see `EnvUniform` in renderer.rs).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ShadowParams {
    /// World (x, z) of the minimum corner of the map, 1 / extent (1/m), cloud base (m).
    pub map: [f32; 4],
    /// Drift (x, z) of the clouds since the map was baked (m), mean transmittance outside the
    /// map, 1 when the map holds clouds.
    pub drift: [f32; 4],
}

/// Per-frame inputs of the cloud pass.
pub(crate) struct CloudFrame {
    pub cam: DVec3,
    pub forward: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub tan_y: f32,
    pub aspect: f32,
    pub altitude_km: f32,
    pub sun: Vec3,
    /// Illuminance of the light of the layer (pi times the sun intensity for the sun; the moon
    /// after sunset, see `celestial::cloud_light`).
    pub sun_illuminance: f32,
    /// Linear tint of that light (white for the sun, silver-blue for the moon).
    pub sun_tint: Vec3,
    /// Previous frame's unjittered view-projection (directions only are reprojected).
    pub prev_view_proj: Mat4,
    pub time_s: f32,
    /// The temporal history must not be used (camera cut, first frame).
    pub reset: bool,
    pub underwater: f32,
    pub aerial_far_m: f32,
    /// Storm strength 0..1 (rain, heavy snow): the deck closes, thickens and darkens.
    pub storm: f32,
}

struct Stage {
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
}

/// Size-dependent targets and the bind groups that read them.
struct Targets {
    quarter: (u32, u32),
    march: (u32, u32),
    _textures: Vec<wgpu::Texture>,
    march_bind: wgpu::BindGroup,
    /// Reconstruct reading history `i`, writing `1 - i`.
    reconstruct_binds: [wgpu::BindGroup; 2],
    /// Composite reading history `i`.
    composite_binds: [wgpu::BindGroup; 2],
}

/// The cloud pass.
pub(crate) struct CloudsGpu {
    data: CloudsData,
    uniform: wgpu::Buffer,
    samp_repeat: wgpu::Sampler,
    samp_clamp: wgpu::Sampler,
    shape_view: wgpu::TextureView,
    detail_view: wgpu::TextureView,
    weather_tex: wgpu::Texture,
    weather_view: wgpu::TextureView,
    shadow_view: wgpu::TextureView,
    /// The atmosphere's transmittance LUT, clear sky view and aerial perspective froxels.
    atmos_views: (wgpu::TextureView, wgpu::TextureView, wgpu::TextureView),
    _textures: Vec<wgpu::Texture>,
    dome: Stage,
    dome_bind: wgpu::BindGroup,
    shadow: Stage,
    shadow_bind: wgpu::BindGroup,
    march: Stage,
    reconstruct: Stage,
    composite_pipeline: wgpu::RenderPipeline,
    composite_bgl: wgpu::BindGroupLayout,
    targets: Option<Targets>,
    /// Placement and wind of the weather map that is uploaded.
    weather: CloudWeather,
    /// History index the next reconstruct writes.
    write: usize,
    /// Frame counter (0..1023): the low two bits are the checkerboard frame.
    frame: u32,
    history_valid: bool,
    /// Shadow map: bake this frame, and the state it was last baked with.
    bake_shadow: bool,
    shadow_time_s: Option<f32>,
    shadow_origin: DVec2,
    shadow_params: ShadowParams,
    /// How far the wind has carried the clouds (integrated, so a change of wind never jumps).
    drift: CloudDrift,
    /// The drift when the shadow map was last baked.
    shadow_drift_m: DVec2,
}

/// Longest clock step the cloud drift integrates, s (a stalled frame does not fling the clouds).
const MAX_DRIFT_STEP_S: f32 = 1.0;

/// The distance the wind has carried the clouds, integrated frame by frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct CloudDrift {
    offset_m: DVec2,
    last_s: Option<f32>,
}

impl CloudDrift {
    /// Advances to clock `time_s` in the wind `wind_m_s` (x, z) and returns the drift, m. A
    /// clock that goes back restarts the step without a jump.
    pub(crate) fn advance(&mut self, wind_m_s: DVec2, time_s: f32) -> DVec2 {
        let dt = self
            .last_s
            .map_or(0.0, |t| time_s - t)
            .clamp(0.0, MAX_DRIFT_STEP_S);
        self.last_s = Some(time_s);
        if wind_m_s.is_finite() {
            self.offset_m += wind_m_s * f64::from(dt);
        }
        self.offset_m
    }
}

fn tex_entry(binding: u32, dim: wgpu::TextureViewDimension) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: dim,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_entry(
    binding: u32,
    format: wgpu::TextureFormat,
    dim: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: dim,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn uniform_entry() -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

const D2: wgpu::TextureViewDimension = wgpu::TextureViewDimension::D2;
const D3: wgpu::TextureViewDimension = wgpu::TextureViewDimension::D3;

/// The layer inputs every march-like stage reads: uniform, noise, weather, samplers, atmosphere.
fn layer_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    vec![
        uniform_entry(),
        tex_entry(3, D3),
        tex_entry(4, D3),
        tex_entry(5, D2),
        sampler_entry(6),
        sampler_entry(7),
        tex_entry(8, D2),
        tex_entry(9, D2),
        tex_entry(10, D3),
    ]
}

fn view(t: &wgpu::Texture) -> wgpu::TextureView {
    t.create_view(&wgpu::TextureViewDescriptor::default())
}

fn entry(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource }
}

fn tv(view: &wgpu::TextureView) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::TextureView(view)
}

impl CloudsGpu {
    /// Creates the textures and pipelines and bakes the noise (submitted at once). `sky_view` is
    /// the atmosphere's sky view LUT, which the dome pass writes (clear sky plus clouds).
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        hdr_format: wgpu::TextureFormat,
        atmos: &AtmosGpu,
    ) -> Self {
        let data = CloudsData::load_bundled().unwrap_or_else(|e| {
            tracing::warn!("cloud data unavailable, using the defaults: {e}");
            CloudsData::default()
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth clouds"),
            source: wgpu::ShaderSource::Wgsl(CLOUDS_WGSL.into()),
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smooth clouds uniform"),
            size: size_of::<CloudUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = |label: &str, mode: wgpu::AddressMode| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(label),
                address_mode_u: mode,
                address_mode_v: mode,
                address_mode_w: mode,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            })
        };
        let samp_repeat = sampler("smooth clouds repeat", wgpu::AddressMode::Repeat);
        let samp_clamp = sampler("smooth clouds clamp", wgpu::AddressMode::ClampToEdge);
        let texture = |label: &str,
                       size: (u32, u32, u32),
                       dim: wgpu::TextureDimension,
                       format: wgpu::TextureFormat,
                       usage: wgpu::TextureUsages| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: size.2,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: dim,
                format,
                usage,
                view_formats: &[],
            })
        };
        let store_sample =
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
        let shape = texture(
            "smooth clouds shape noise",
            (SHAPE_SIZE, SHAPE_SIZE, SHAPE_SIZE),
            wgpu::TextureDimension::D3,
            wgpu::TextureFormat::Rgba8Unorm,
            store_sample,
        );
        let detail = texture(
            "smooth clouds detail noise",
            (DETAIL_SIZE, DETAIL_SIZE, DETAIL_SIZE),
            wgpu::TextureDimension::D3,
            wgpu::TextureFormat::Rgba8Unorm,
            store_sample,
        );
        let weather_tex = texture(
            "smooth clouds weather",
            (WEATHER_SIZE as u32, WEATHER_SIZE as u32, 1),
            wgpu::TextureDimension::D2,
            wgpu::TextureFormat::R8Unorm,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        let shadow_tex = texture(
            "smooth cloud shadow",
            (SHADOW_SIZE, SHADOW_SIZE, 1),
            wgpu::TextureDimension::D2,
            wgpu::TextureFormat::Rgba8Unorm,
            store_sample,
        );
        let (shape_view, detail_view, weather_view, shadow_view) = (
            view(&shape),
            view(&detail),
            view(&weather_tex),
            view(&shadow_tex),
        );

        let make_stage =
            |label: &str, entry_point: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
                let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some(label),
                    entries,
                });
                let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(label),
                    bind_group_layouts: &[Some(&bgl)],
                    immediate_size: 0,
                });
                let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some(entry_point),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                });
                Stage { pipeline, bgl }
            };
        let rgba8 = wgpu::TextureFormat::Rgba8Unorm;
        let noise_shape = make_stage(
            "smooth clouds shape bake",
            "cs_noise_shape",
            &[uniform_entry(), storage_entry(1, rgba8, D3)],
        );
        let noise_detail = make_stage(
            "smooth clouds detail bake",
            "cs_noise_detail",
            &[uniform_entry(), storage_entry(2, rgba8, D3)],
        );
        let mut dome_entries = layer_entries();
        dome_entries.push(storage_entry(11, TARGET_FORMAT, D2));
        let dome = make_stage("smooth clouds dome", "cs_dome", &dome_entries);
        let mut shadow_entries = layer_entries();
        shadow_entries.push(storage_entry(20, rgba8, D2));
        let shadow = make_stage("smooth clouds shadow", "cs_shadow", &shadow_entries);
        let mut march_entries = layer_entries();
        march_entries.push(storage_entry(12, TARGET_FORMAT, D2));
        march_entries.push(storage_entry(13, TARGET_FORMAT, D2));
        let march = make_stage("smooth clouds march", "cs_march", &march_entries);
        let reconstruct = make_stage(
            "smooth clouds reconstruct",
            "cs_reconstruct",
            &[
                uniform_entry(),
                sampler_entry(7),
                tex_entry(14, D2),
                tex_entry(15, D2),
                tex_entry(16, D2),
                tex_entry(17, D2),
                storage_entry(18, TARGET_FORMAT, D2),
                storage_entry(19, TARGET_FORMAT, D2),
            ],
        );
        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth clouds composite"),
            entries: &[
                uniform_entry(),
                sampler_entry(7),
                tex_entry(16, D2),
                tex_entry(17, D2),
                wgpu::BindGroupLayoutEntry {
                    binding: 21,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let composite_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth clouds composite"),
            bind_group_layouts: &[Some(&composite_bgl)],
            immediate_size: 0,
        });
        // Premultiplied: framebuffer = cloud + framebuffer * transmittance.
        let blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::SrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let composite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth clouds composite"),
            layout: Some(&composite_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_composite"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_composite"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
                    blend: Some(blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let layer_resources = || {
            vec![
                entry(0, uniform.as_entire_binding()),
                entry(3, tv(&shape_view)),
                entry(4, tv(&detail_view)),
                entry(5, tv(&weather_view)),
                entry(6, wgpu::BindingResource::Sampler(&samp_repeat)),
                entry(7, wgpu::BindingResource::Sampler(&samp_clamp)),
                entry(8, tv(atmos.transmittance())),
                entry(9, tv(atmos.sky_clear())),
                entry(10, tv(atmos.aerial())),
            ]
        };
        let bind =
            |label: &str, layout: &wgpu::BindGroupLayout, entries: &[wgpu::BindGroupEntry]| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout,
                    entries,
                })
            };
        let mut dome_res = layer_resources();
        dome_res.push(entry(11, tv(atmos.sky_view())));
        let dome_bind = bind("smooth clouds dome", &dome.bgl, &dome_res);
        let mut shadow_res = layer_resources();
        shadow_res.push(entry(20, tv(&shadow_view)));
        let shadow_bind = bind("smooth clouds shadow", &shadow.bgl, &shadow_res);

        // Bake the noise once.
        let shape_store = view(&shape);
        let detail_store = view(&detail);
        let shape_bind = bind(
            "smooth clouds shape bake",
            &noise_shape.bgl,
            &[
                entry(0, uniform.as_entire_binding()),
                entry(1, tv(&shape_store)),
            ],
        );
        let detail_bind = bind(
            "smooth clouds detail bake",
            &noise_detail.bgl,
            &[
                entry(0, uniform.as_entire_binding()),
                entry(2, tv(&detail_store)),
            ],
        );
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("smooth clouds noise bake"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("smooth clouds noise bake"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&noise_shape.pipeline);
            pass.set_bind_group(0, &shape_bind, &[]);
            pass.dispatch_workgroups(SHAPE_SIZE / 4, SHAPE_SIZE / 4, SHAPE_SIZE / 4);
            pass.set_pipeline(&noise_detail.pipeline);
            pass.set_bind_group(0, &detail_bind, &[]);
            pass.dispatch_workgroups(DETAIL_SIZE / 4, DETAIL_SIZE / 4, DETAIL_SIZE / 4);
        }
        queue.submit([encoder.finish()]);

        let weather = CloudWeather::uniform(&data, [0.0, 0.0], 32.0);
        let mut clouds = Self {
            data,
            uniform,
            samp_repeat,
            samp_clamp,
            shape_view,
            detail_view,
            weather_tex,
            weather_view,
            shadow_view,
            atmos_views: (
                atmos.transmittance().clone(),
                atmos.sky_clear().clone(),
                atmos.aerial().clone(),
            ),
            _textures: vec![shape, detail, shadow_tex],
            dome,
            dome_bind,
            shadow,
            shadow_bind,
            march,
            reconstruct,
            composite_pipeline,
            composite_bgl,
            targets: None,
            weather: weather.clone(),
            write: 0,
            frame: 0,
            history_valid: false,
            bake_shadow: false,
            shadow_time_s: None,
            shadow_origin: DVec2::ZERO,
            shadow_params: ShadowParams::default(),
            drift: CloudDrift::default(),
            shadow_drift_m: DVec2::ZERO,
        };
        clouds.set_weather(queue, &weather);
        clouds
    }

    /// The cloud layer data.
    pub(crate) fn data(&self) -> &CloudsData {
        &self.data
    }

    /// Replaces the cloud layer data (base and top come from the weather).
    pub(crate) fn set_data(&mut self, data: CloudsData) {
        self.data = data;
    }

    /// Uploads a new weather map. A map of the wrong size is ignored (logged).
    pub(crate) fn set_weather(&mut self, queue: &wgpu::Queue, weather: &CloudWeather) {
        if weather.coverage.len() != WEATHER_SIZE * WEATHER_SIZE
            || weather.cell_m.is_nan()
            || weather.cell_m <= 0.0
            || weather.top_m.is_nan()
            || weather.base_m.is_nan()
            || weather.top_m <= weather.base_m
        {
            tracing::warn!(
                cells = weather.coverage.len(),
                "ignoring a malformed cloud weather map"
            );
            return;
        }
        // A new cover (a climate tick, a recentred map) changes slowly: the reprojected history
        // follows within a few frames, so it is kept.
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.weather_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &weather.coverage,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(WEATHER_SIZE as u32),
                rows_per_image: Some(WEATHER_SIZE as u32),
            },
            wgpu::Extent3d {
                width: WEATHER_SIZE as u32,
                height: WEATHER_SIZE as u32,
                depth_or_array_layers: 1,
            },
        );
        self.weather = weather.clone();
        // New cover: the shadows follow at once.
        self.shadow_time_s = None;
    }

    /// The cloud shadow map (r = transmittance of the layer along the sun).
    pub(crate) fn shadow_view(&self) -> &wgpu::TextureView {
        &self.shadow_view
    }

    /// Where the scene shaders find the cloud shadow map this frame.
    pub(crate) fn shadow_params(&self) -> ShadowParams {
        self.shadow_params
    }

    /// (Re)creates the quarter resolution targets for an internal resolution and binds the
    /// opaque depth the composite tests against.
    pub(crate) fn bind_targets(
        &mut self,
        device: &wgpu::Device,
        internal: (u32, u32),
        depth: &wgpu::TextureView,
    ) {
        let quarter = (internal.0.div_ceil(2).max(1), internal.1.div_ceil(2).max(1));
        let march = (quarter.0.div_ceil(2), quarter.1.div_ceil(2));
        let target = |label: &str, size: (u32, u32)| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: TARGET_FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let march_col = target("smooth clouds march", march);
        let march_dist = target("smooth clouds march distance", march);
        let hist: [wgpu::Texture; 2] =
            std::array::from_fn(|_| target("smooth clouds history", quarter));
        let hist_dist: [wgpu::Texture; 2] =
            std::array::from_fn(|_| target("smooth clouds history distance", quarter));
        let (mc, md) = (view(&march_col), view(&march_dist));
        let hv: [wgpu::TextureView; 2] = std::array::from_fn(|i| view(&hist[i]));
        let hdv: [wgpu::TextureView; 2] = std::array::from_fn(|i| view(&hist_dist[i]));
        let bind =
            |label: &str, layout: &wgpu::BindGroupLayout, entries: &[wgpu::BindGroupEntry]| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout,
                    entries,
                })
            };
        let march_bind = bind(
            "smooth clouds march",
            &self.march.bgl,
            &[
                entry(0, self.uniform.as_entire_binding()),
                entry(3, tv(&self.shape_view)),
                entry(4, tv(&self.detail_view)),
                entry(5, tv(&self.weather_view)),
                entry(6, wgpu::BindingResource::Sampler(&self.samp_repeat)),
                entry(7, wgpu::BindingResource::Sampler(&self.samp_clamp)),
                entry(8, tv(&self.atmos_views.0)),
                entry(9, tv(&self.atmos_views.1)),
                entry(10, tv(&self.atmos_views.2)),
                entry(12, tv(&mc)),
                entry(13, tv(&md)),
            ],
        );
        let reconstruct_binds = std::array::from_fn(|i| {
            bind(
                "smooth clouds reconstruct",
                &self.reconstruct.bgl,
                &[
                    entry(0, self.uniform.as_entire_binding()),
                    entry(7, wgpu::BindingResource::Sampler(&self.samp_clamp)),
                    entry(14, tv(&mc)),
                    entry(15, tv(&md)),
                    entry(16, tv(&hv[i])),
                    entry(17, tv(&hdv[i])),
                    entry(18, tv(&hv[1 - i])),
                    entry(19, tv(&hdv[1 - i])),
                ],
            )
        });
        let composite_binds = std::array::from_fn(|i| {
            bind(
                "smooth clouds composite",
                &self.composite_bgl,
                &[
                    entry(0, self.uniform.as_entire_binding()),
                    entry(7, wgpu::BindingResource::Sampler(&self.samp_clamp)),
                    entry(16, tv(&hv[i])),
                    entry(17, tv(&hdv[i])),
                    entry(21, tv(depth)),
                ],
            )
        });
        let [h0, h1] = hist;
        let [d0, d1] = hist_dist;
        self.targets = Some(Targets {
            quarter,
            march,
            _textures: vec![march_col, march_dist, h0, h1, d0, d1],
            march_bind,
            reconstruct_binds,
            composite_binds,
        });
        self.history_valid = false;
    }

    /// Writes this frame's uniform and decides whether the shadow map is rebaked.
    pub(crate) fn prepare(&mut self, queue: &wgpu::Queue, f: &CloudFrame) {
        let Some(t) = &self.targets else {
            return;
        };
        let (quarter, march) = (t.quarter, t.march);
        let w = &self.weather;
        let wind = DVec2::new(f64::from(w.wind_m_s[0]), f64::from(w.wind_m_s[1]));
        let wind_off = self.drift.advance(wind, f.time_s);
        // Shadow map: rebake at 2 Hz, when the camera left its centre or the weather changed.
        let cam_xz = DVec2::new(f.cam.x, f.cam.z);
        let due = match self.shadow_time_s {
            None => true,
            Some(t0) => {
                f.time_s - t0 >= SHADOW_PERIOD_S
                    || f.time_s < t0
                    || (cam_xz - self.shadow_origin).length() > SHADOW_RECENTRE_M
            }
        };
        let texel = SHADOW_EXTENT_M / f64::from(SHADOW_SIZE);
        if due {
            self.shadow_origin = (cam_xz / texel).round() * texel;
            self.shadow_time_s = Some(f.time_s);
            self.shadow_drift_m = wind_off;
        }
        self.bake_shadow = due;
        let shadow_min = self.shadow_origin - DVec2::splat(SHADOW_EXTENT_M * 0.5);
        let drift = wind_off - self.shadow_drift_m;
        // Mean transmittance where the map does not reach: the climatological cover shading
        // about half the sun.
        let storm = f.storm.clamp(0.0, 1.0);
        let floor = STORM_COVERAGE * storm;
        let mean_t = 1.0 - 0.5 * self.data.climatology_coverage.max(floor);
        self.shadow_params = ShadowParams {
            map: [
                shadow_min.x as f32,
                shadow_min.y as f32,
                (1.0 / SHADOW_EXTENT_M) as f32,
                w.base_m,
            ],
            drift: [drift.x as f32, drift.y as f32, mean_t, 1.0],
        };
        if f.reset {
            self.history_valid = false;
        }
        let extent = w.cell_m * WEATHER_SIZE as f64;
        let d = &self.data;
        let uniform = CloudUniform {
            cam: [
                f.cam.x as f32,
                f.cam.y as f32,
                f.cam.z as f32,
                self.frame as f32,
            ],
            cam_fwd: [f.forward.x, f.forward.y, f.forward.z, f.tan_y],
            cam_right: [f.right.x, f.right.y, f.right.z, f.aspect],
            cam_up: [f.up.x, f.up.y, f.up.z, f.altitude_km],
            sun: [f.sun.x, f.sun.y, f.sun.z, f.sun_illuminance],
            prev_view_proj: f.prev_view_proj.to_cols_array_2d(),
            layer: [
                w.base_m,
                w.top_m,
                d.extinction_per_m * (1.0 + STORM_EXTINCTION * storm),
                d.ambient_scale * (1.0 - STORM_DARKENING * storm),
            ],
            phase: [
                d.phase_forward_g,
                d.phase_back_g,
                d.phase_forward_weight,
                d.powder,
            ],
            noise: [
                1.0 / d.shape_scale_m,
                1.0 / d.detail_scale_m,
                wind_off.x as f32,
                wind_off.y as f32,
            ],
            weather: [
                w.origin_m[0] as f32,
                w.origin_m[1] as f32,
                (1.0 / extent) as f32,
                d.climatology_coverage,
            ],
            shadow: [
                shadow_min.x as f32,
                shadow_min.y as f32,
                (1.0 / SHADOW_EXTENT_M) as f32,
                texel as f32,
            ],
            sizes: [
                quarter.0 as f32,
                quarter.1 as f32,
                march.0 as f32,
                march.1 as f32,
            ],
            misc: [
                f32::from(u8::from(self.history_valid)),
                f.aerial_far_m,
                f.underwater,
                MARCH_STEPS,
            ],
            storm: [floor, STORM_GREY * storm, 0.0, 0.0],
            tint: [f.sun_tint.x, f.sun_tint.y, f.sun_tint.z, 0.0],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
    }

    /// Advances the checkerboard and the history ping-pong (call once per encoded frame).
    pub(crate) fn end_frame(&mut self) {
        if self.targets.is_some() {
            // The low two bits pick the checkerboard pixel, the rest decorrelates the jitter.
            self.frame = (self.frame + 1) % 1024;
            self.write = 1 - self.write;
            self.history_valid = true;
        }
    }

    /// Records the compute work of the frame: the cloudy sky dome, the shadow map (when due), the
    /// march and the reconstruction (unless `skip_march`), then the atmosphere's sky spherical
    /// harmonics, which integrate the dome.
    pub(crate) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        atmos: &AtmosGpu,
        skip_march: bool,
        timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("smooth clouds"),
            timestamp_writes: timestamps,
        });
        pass.set_pipeline(&self.dome.pipeline);
        pass.set_bind_group(0, &self.dome_bind, &[]);
        pass.dispatch_workgroups(SKY_VIEW_SIZE.0.div_ceil(8), SKY_VIEW_SIZE.1.div_ceil(8), 1);
        if self.bake_shadow {
            pass.set_pipeline(&self.shadow.pipeline);
            pass.set_bind_group(0, &self.shadow_bind, &[]);
            pass.dispatch_workgroups(SHADOW_SIZE / 8, SHADOW_SIZE / 8, 1);
        }
        if let Some(t) = self.targets.as_ref().filter(|_| !skip_march) {
            pass.set_pipeline(&self.march.pipeline);
            pass.set_bind_group(0, &t.march_bind, &[]);
            pass.dispatch_workgroups(t.march.0.div_ceil(8), t.march.1.div_ceil(8), 1);
            pass.set_pipeline(&self.reconstruct.pipeline);
            pass.set_bind_group(0, &t.reconstruct_binds[1 - self.write], &[]);
            pass.dispatch_workgroups(t.quarter.0.div_ceil(8), t.quarter.1.div_ceil(8), 1);
        }
        atmos.dispatch_sh(&mut pass);
    }

    /// Blends the clouds over the opaque HDR frame in `target`.
    pub(crate) fn encode_composite(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let Some(t) = &self.targets else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("smooth clouds composite"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timestamps,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.composite_pipeline);
        // The history the reconstruct of this frame wrote.
        pass.set_bind_group(0, &t.composite_binds[self.write], &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_clouds_shader_validates() {
        let module = naga::front::wgsl::parse_str(CLOUDS_WGSL).expect("parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validate");
    }

    #[test]
    fn the_drift_integrates_the_wind_without_jumps() {
        let mut d = CloudDrift::default();
        assert_eq!(d.advance(DVec2::new(5.0, 0.0), 1000.0), DVec2::ZERO);
        let a = d.advance(DVec2::new(5.0, 0.0), 1000.5);
        assert!((a.x - 2.5).abs() < 1.0e-9);
        // A new wind moves the clouds on from where they are, not from `wind * time`.
        let b = d.advance(DVec2::new(0.0, 4.0), 1001.0);
        assert!((b - DVec2::new(2.5, 2.0)).length() < 1.0e-9, "{b}");
        // A stalled frame and a clock that goes back are bounded.
        let c = d.advance(DVec2::new(0.0, 4.0), 1100.0);
        assert!((c.y - b.y - 4.0 * f64::from(MAX_DRIFT_STEP_S)).abs() < 1.0e-9);
        assert_eq!(d.advance(DVec2::new(9.0, 9.0), 10.0), c);
        assert_eq!(d.advance(DVec2::new(f64::NAN, 0.0), 10.5), c);
    }

    #[test]
    fn the_uniform_matches_the_shader_layout() {
        // 14 vec4 and one mat4x4.
        assert_eq!(size_of::<CloudUniform>(), 14 * 16 + 64);
    }

    #[test]
    fn uniform_weather_covers_the_climatology() {
        let d = CloudsData::default();
        let w = CloudWeather::uniform(&d, [1000.0, 2000.0], 32.0);
        assert_eq!(w.coverage.len(), WEATHER_SIZE * WEATHER_SIZE);
        assert!(
            w.coverage
                .iter()
                .all(|&c| c == coverage_byte(d.climatology_coverage))
        );
        // Centred on the given point.
        let half = 32.0 * WEATHER_SIZE as f64 * 0.5;
        assert_eq!(w.origin_m, [1000.0 - half, 2000.0 - half]);
        assert_eq!(coverage_byte(0.0), 0);
        assert_eq!(coverage_byte(2.0), 255);
    }
}
