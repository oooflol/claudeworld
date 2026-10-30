//! The ray-marching renderer: owns the pipelines, the internal-resolution targets and the world
//! uploader, and records the compute passes plus the final upscaling pass.

use crate::error::RenderError;
use crate::shaders;
use crate::timing::{GpuTimer, GpuTimings};
use crate::uniforms::FrameUniform;
use crate::uploader::{SyncStats, WorldUploader};
use cw_core::consts::{BRICK_SIZE, VOXEL_SIZE_M};
use cw_core::glam::{DVec3, Mat4, Vec3, Vec4};
use cw_data::MaterialRegistry;
use cw_voxel::VoxelWorld;

const WORKGROUP_X: u32 = 8;
const WORKGROUP_Y: u32 = 8;
const TARGET_FORMAT_DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const TARGET_FORMAT_VOXEL: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Sint;
const TARGET_FORMAT_STEPS: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
const TARGET_FORMAT_COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Bytes per internal pixel over all targets (4 + 16 + 4 + 8).
const TARGET_BYTES_PER_PIXEL: u64 = 32;

/// What the lighting pass shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ViewMode {
    /// Fully lit.
    #[default]
    Lit,
    /// Albedo only (with per-voxel jitter).
    Albedo,
    /// Face normals.
    Normals,
    /// Ambient occlusion only.
    AoOnly,
    /// Traversal step-count heat map.
    Steps,
}

impl ViewMode {
    /// All modes in UI order.
    pub const ALL: [ViewMode; 5] = [
        ViewMode::Lit,
        ViewMode::Albedo,
        ViewMode::Normals,
        ViewMode::AoOnly,
        ViewMode::Steps,
    ];

    /// Display name.
    pub fn label(self) -> &'static str {
        match self {
            ViewMode::Lit => "lit",
            ViewMode::Albedo => "albedo",
            ViewMode::Normals => "normals",
            ViewMode::AoOnly => "ao only",
            ViewMode::Steps => "step count",
        }
    }

    /// Parses a CLI name (`lit`, `albedo`, `normals`, `ao`, `steps`).
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "lit" => Some(ViewMode::Lit),
            "albedo" => Some(ViewMode::Albedo),
            "normals" => Some(ViewMode::Normals),
            "ao" => Some(ViewMode::AoOnly),
            "steps" => Some(ViewMode::Steps),
            _ => None,
        }
    }

    fn shader_value(self) -> u32 {
        match self {
            ViewMode::Lit => 0,
            ViewMode::Albedo => 1,
            ViewMode::Normals => 2,
            ViewMode::AoOnly => 3,
            ViewMode::Steps => 4,
        }
    }
}

/// User-adjustable render parameters.
#[derive(Clone, Copy, Debug)]
pub struct RenderSettings {
    /// Internal resolution as a fraction of the window's physical size (0.25 to 1.0).
    pub render_scale: f32,
    /// Debug view.
    pub view_mode: ViewMode,
    /// Sun azimuth in degrees (0 = towards +z, 90 = towards +x).
    pub sun_azimuth_deg: f32,
    /// Sun elevation above the horizon in degrees.
    pub sun_elevation_deg: f32,
    /// Sun intensity multiplier.
    pub sun_intensity: f32,
    /// Vertical field of view in degrees.
    pub fov_y_deg: f32,
    /// Linear exposure before tonemapping.
    pub exposure: f32,
    /// Fog density in 1/metre.
    pub fog_density_per_m: f32,
    /// How strongly AO darkens ambient light (0 to 1).
    pub ao_strength: f32,
    /// Sky ambient light multiplier.
    pub ambient: f32,
    /// Distance beyond which mixed bricks render as one 0.8 m voxel (metres).
    pub lod_distance_m: f32,
    /// Width of the dithered LOD transition band (metres).
    pub lod_fade_m: f32,
    /// Distance beyond which shadow rays use coarse bricks (metres).
    pub shadow_lod_distance_m: f32,
    /// Temporal anti-aliasing / upscaling (sub-pixel jitter plus history resolve).
    pub taa: bool,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            render_scale: 0.5,
            view_mode: ViewMode::Lit,
            sun_azimuth_deg: 215.0,
            sun_elevation_deg: 38.0,
            sun_intensity: 3.2,
            fov_y_deg: 70.0,
            exposure: 1.0,
            fog_density_per_m: 1.0 / 700.0,
            ao_strength: 0.85,
            ambient: 0.9,
            lod_distance_m: 96.0,
            lod_fade_m: 24.0,
            shadow_lod_distance_m: 48.0,
            taa: true,
        }
    }
}

impl RenderSettings {
    /// Unit vector pointing from the surface towards the sun.
    pub fn sun_direction(&self) -> Vec3 {
        let (az, el) = (
            self.sun_azimuth_deg.to_radians(),
            self.sun_elevation_deg.to_radians(),
        );
        Vec3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos()).normalize()
    }
}

/// Camera pose in world metres.
#[derive(Clone, Copy, Debug)]
pub struct CameraView {
    /// Eye position in world metres.
    pub position_m: DVec3,
    /// Unit view direction.
    pub forward: Vec3,
}

struct Targets {
    width: u32,
    height: u32,
    depth: wgpu::Texture,
    voxel: wgpu::Texture,
    steps: wgpu::Texture,
    color: wgpu::Texture,
    primary_bind: wgpu::BindGroup,
    lighting_bind: wgpu::BindGroup,
    present_bind: wgpu::BindGroup,
}

/// Brick-map ray marcher.
pub struct Renderer {
    uploader: WorldUploader,
    frame_buffer: wgpu::Buffer,
    scene_bind: wgpu::BindGroup,
    primary_bgl: wgpu::BindGroupLayout,
    lighting_bgl: wgpu::BindGroupLayout,
    present_bgl: wgpu::BindGroupLayout,
    primary_pipeline: wgpu::ComputePipeline,
    lighting_pipeline: wgpu::ComputePipeline,
    present_pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    targets: Targets,
    timer: Option<GpuTimer>,
    frame_index: u32,
}

fn storage_buffer_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_texture_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn sampled_texture_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    sample_type: wgpu::TextureSampleType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn create_target(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

impl Renderer {
    /// Uploads `world` and builds all pipelines. `width`/`height` are the internal render size
    /// in pixels; `surface_format` is the swapchain format the present pass writes to.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
        world: &mut VoxelWorld,
        registry: &MaterialRegistry,
        internal_size: (u32, u32),
    ) -> Result<Self, RenderError> {
        let uploader = WorldUploader::new(device, queue, world, registry)?;

        let frame_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame uniform"),
            size: std::mem::size_of::<FrameUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_buffer_entry(1, true),
                storage_buffer_entry(2, true),
                storage_buffer_entry(3, true),
                storage_buffer_entry(4, true),
                storage_buffer_entry(5, true),
                storage_buffer_entry(6, true),
            ],
        });
        let scene_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene bind group"),
            layout: &scene_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: uploader.grid_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uploader.chunk_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: uploader.pool_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: uploader.material_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: uploader.region_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: uploader.dense_pool_buffer().as_entire_binding(),
                },
            ],
        });

        let primary_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("primary bgl"),
            entries: &[
                storage_texture_entry(0, TARGET_FORMAT_DEPTH),
                storage_texture_entry(1, TARGET_FORMAT_VOXEL),
                storage_texture_entry(2, TARGET_FORMAT_STEPS),
            ],
        });
        let compute = wgpu::ShaderStages::COMPUTE;
        let lighting_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lighting bgl"),
            entries: &[
                sampled_texture_entry(
                    0,
                    compute,
                    wgpu::TextureSampleType::Float { filterable: false },
                ),
                sampled_texture_entry(1, compute, wgpu::TextureSampleType::Sint),
                sampled_texture_entry(2, compute, wgpu::TextureSampleType::Uint),
                storage_texture_entry(3, TARGET_FORMAT_COLOR),
            ],
        });
        let present_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("present bgl"),
            entries: &[
                sampled_texture_entry(
                    0,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let make_compute = |label: &str, source: String, group1: &wgpu::BindGroupLayout| {
            // SAFETY: the voxel shaders only index with values derived from the uploaded grid
            // layout (cell coordinates are clamped to the volume, pool slots come from the
            // allocator and stay below the pool capacity), and the `gpu_march` test compares
            // their rays against the CPU reference.
            #[allow(unsafe_code)]
            let module = unsafe {
                cw_gpu::create_unchecked_shader_module(
                    device,
                    wgpu::ShaderModuleDescriptor {
                        label: Some(label),
                        source: wgpu::ShaderSource::Wgsl(source.into()),
                    },
                )
            };
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&scene_bgl), Some(group1)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let primary_pipeline = make_compute("primary rays", shaders::primary(), &primary_bgl);
        let lighting_pipeline = make_compute("lighting", shaders::lighting(), &lighting_bgl);

        let present_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("present"),
            source: wgpu::ShaderSource::Wgsl(shaders::PRESENT.into()),
        });
        let present_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("present"),
            bind_group_layouts: &[Some(&present_bgl)],
            immediate_size: 0,
        });
        let present_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("present"),
            layout: Some(&present_layout),
            vertex: wgpu::VertexState {
                module: &present_module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &present_module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("present sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let timer = device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
            .then(|| GpuTimer::new(device, queue));
        tracing::info!(gpu_timing = timer.is_some(), "renderer ready");

        let targets = Self::create_targets(
            device,
            &primary_bgl,
            &lighting_bgl,
            &present_bgl,
            &sampler,
            internal_size,
        );
        Ok(Self {
            uploader,
            frame_buffer,
            scene_bind,
            primary_bgl,
            lighting_bgl,
            present_bgl,
            primary_pipeline,
            lighting_pipeline,
            present_pipeline,
            sampler,
            targets,
            timer,
            frame_index: 0,
        })
    }

    fn create_targets(
        device: &wgpu::Device,
        primary_bgl: &wgpu::BindGroupLayout,
        lighting_bgl: &wgpu::BindGroupLayout,
        present_bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        (width, height): (u32, u32),
    ) -> Targets {
        let (width, height) = (width.max(1), height.max(1));
        let depth_tex = create_target(device, "gb depth", width, height, TARGET_FORMAT_DEPTH);
        let voxel_tex = create_target(device, "gb voxel", width, height, TARGET_FORMAT_VOXEL);
        let steps_tex = create_target(device, "gb steps", width, height, TARGET_FORMAT_STEPS);
        let color_tex = create_target(device, "lit color", width, height, TARGET_FORMAT_COLOR);
        let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor::default());
        let (depth, voxel, steps, color) = (
            view(&depth_tex),
            view(&voxel_tex),
            view(&steps_tex),
            view(&color_tex),
        );
        fn entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::TextureView(view),
            }
        }
        let primary_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("primary targets"),
            layout: primary_bgl,
            entries: &[entry(0, &depth), entry(1, &voxel), entry(2, &steps)],
        });
        let lighting_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lighting targets"),
            layout: lighting_bgl,
            entries: &[
                entry(0, &depth),
                entry(1, &voxel),
                entry(2, &steps),
                entry(3, &color),
            ],
        });
        let present_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("present source"),
            layout: present_bgl,
            entries: &[
                entry(0, &color),
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        Targets {
            width,
            height,
            depth: depth_tex,
            voxel: voxel_tex,
            steps: steps_tex,
            color: color_tex,
            primary_bind,
            lighting_bind,
            present_bind,
        }
    }

    /// Internal render size for a window size and scale.
    pub fn internal_size(window: (u32, u32), render_scale: f32) -> (u32, u32) {
        let scale = render_scale.clamp(0.1, 1.0);
        (
            ((window.0 as f32 * scale).round() as u32).max(1),
            ((window.1 as f32 * scale).round() as u32).max(1),
        )
    }

    /// Recreates the internal targets if the size changed.
    pub fn resize(&mut self, device: &wgpu::Device, internal_size: (u32, u32)) {
        let size = (internal_size.0.max(1), internal_size.1.max(1));
        if size == (self.targets.width, self.targets.height) {
            return;
        }
        self.targets = Self::create_targets(
            device,
            &self.primary_bgl,
            &self.lighting_bgl,
            &self.present_bgl,
            &self.sampler,
            size,
        );
    }

    /// Current internal render size.
    pub fn internal_dimensions(&self) -> (u32, u32) {
        (self.targets.width, self.targets.height)
    }

    /// Uploads bricks the world changed since the last call.
    pub fn sync_world(&mut self, queue: &wgpu::Queue, world: &mut VoxelWorld) -> SyncStats {
        self.uploader.sync(queue, world)
    }

    /// The world uploader (pool statistics, layout).
    pub fn uploader(&self) -> &WorldUploader {
        &self.uploader
    }

    /// Total GPU memory held by the renderer in bytes (voxel buffers plus targets).
    pub fn gpu_bytes(&self) -> u64 {
        self.uploader.gpu_bytes()
            + u64::from(self.targets.width)
                * u64::from(self.targets.height)
                * TARGET_BYTES_PER_PIXEL
    }

    /// Whether GPU timestamp queries are active.
    pub fn has_gpu_timing(&self) -> bool {
        self.timer.is_some()
    }

    /// Most recent completed GPU timings.
    pub fn gpu_timings(&self) -> Option<GpuTimings> {
        self.timer.as_ref().and_then(GpuTimer::latest)
    }

    /// Drains GPU timings completed since the last call (for benchmarks).
    pub fn drain_gpu_timings(&mut self) -> Vec<GpuTimings> {
        self.timer
            .as_mut()
            .map(GpuTimer::drain_fresh)
            .unwrap_or_default()
    }

    /// Builds the per-frame uniform block.
    pub fn frame_uniform(&self, camera: &CameraView, settings: &RenderSettings) -> FrameUniform {
        let layout = self.uploader.layout();
        let (w, h) = (self.targets.width, self.targets.height);
        let aspect = w as f32 / h as f32;
        // Inverse of a translation-free view-projection, written out directly: NDC (x, y, 1)
        // maps to forward + right * x * tan(fov/2) * aspect + up * y * tan(fov/2).
        let forward = camera.forward.normalize_or(Vec3::NEG_Z);
        let right = forward.cross(Vec3::Y).normalize_or(Vec3::X);
        let up = right.cross(forward);
        let tan_y = (settings.fov_y_deg.to_radians() * 0.5).tan();
        let inv = Mat4::from_cols(
            (right * (tan_y * aspect)).extend(0.0),
            (up * tan_y).extend(0.0),
            forward.extend(0.0),
            Vec4::W,
        );
        // Camera in voxels relative to the volume origin, computed in f64.
        let origin_vox = layout.origin_brick.as_dvec3() * f64::from(BRICK_SIZE);
        let cam_vox = camera.position_m / f64::from(VOXEL_SIZE_M) - origin_vox;
        let sun = settings.sun_direction();
        let o = layout.origin_brick;
        FrameUniform {
            inv_view_proj: inv.to_cols_array_2d(),
            camera_pos: [cam_vox.x as f32, cam_vox.y as f32, cam_vox.z as f32, 0.0],
            sun_dir: [sun.x, sun.y, sun.z, settings.sun_intensity],
            origin_brick: [o.x, o.y, o.z, 0],
            brick_dims: [
                layout.brick_dims.x,
                layout.brick_dims.y,
                layout.brick_dims.z,
                self.uploader.pool_capacity(),
            ],
            chunk_dims: [
                layout.chunk_dims.x,
                layout.chunk_dims.y,
                layout.chunk_dims.z,
                0,
            ],
            screen: [w, h, settings.view_mode.shader_value(), self.frame_index],
            params: [
                settings.exposure,
                settings.fog_density_per_m * VOXEL_SIZE_M,
                settings.ao_strength,
                settings.ambient,
            ],
            lod: [
                settings.lod_distance_m / VOXEL_SIZE_M,
                settings.lod_fade_m / VOXEL_SIZE_M,
                settings.shadow_lod_distance_m / VOXEL_SIZE_M,
                settings.lod_fade_m / VOXEL_SIZE_M,
            ],
            jitter: [0.0; 4],
            prev_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            prev_camera_pos: [cam_vox.x as f32, cam_vox.y as f32, cam_vox.z as f32, 0.0],
            out_screen: [w, h, 0, 0],
        }
    }

    /// Records the primary, lighting and present passes into `encoder`, rendering to `target`
    /// (the swapchain view, cleared and fully overwritten).
    pub fn render(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        camera: &CameraView,
        settings: &RenderSettings,
    ) {
        let uniform = self.frame_uniform(camera, settings);
        queue.write_buffer(&self.frame_buffer, 0, bytemuck::bytes_of(&uniform));
        self.frame_index = self.frame_index.wrapping_add(1);

        let groups = (
            self.targets.width.div_ceil(WORKGROUP_X),
            self.targets.height.div_ceil(WORKGROUP_Y),
        );
        let ts = |begin: u32, end: u32| {
            self.timer
                .as_ref()
                .map(|t| wgpu::ComputePassTimestampWrites {
                    query_set: &t.query_set,
                    beginning_of_pass_write_index: Some(begin),
                    end_of_pass_write_index: Some(end),
                })
        };
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("primary rays"),
                timestamp_writes: ts(0, 1),
            });
            pass.set_pipeline(&self.primary_pipeline);
            pass.set_bind_group(0, &self.scene_bind, &[]);
            pass.set_bind_group(1, &self.targets.primary_bind, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("lighting"),
                timestamp_writes: ts(2, 3),
            });
            pass.set_pipeline(&self.lighting_pipeline);
            pass.set_bind_group(0, &self.scene_bind, &[]);
            pass.set_bind_group(1, &self.targets.lighting_bind, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
        }
        {
            let timestamp_writes = self
                .timer
                .as_ref()
                .map(|t| wgpu::RenderPassTimestampWrites {
                    query_set: &t.query_set,
                    beginning_of_pass_write_index: Some(4),
                    end_of_pass_write_index: Some(5),
                });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("present"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.present_pipeline);
            pass.set_bind_group(0, &self.targets.present_bind, &[]);
            pass.draw(0..3, 0..1);
        }
        if let Some(timer) = self.timer.as_mut() {
            timer.record(encoder);
        }
    }

    /// Call after `queue.submit`: collects finished GPU timings.
    pub fn end_frame(&mut self, device: &wgpu::Device) {
        if let Some(timer) = self.timer.as_mut() {
            timer.after_submit(device);
        }
    }

    /// Copies a target texture back to the CPU (tightly packed rows), blocking until done.
    fn read_texture(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        bytes_per_pixel: u32,
    ) -> Vec<u8> {
        let (w, h) = (self.targets.width, self.targets.height);
        let unpadded = w * bytes_per_pixel;
        let padded = unpadded.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("texture readback"),
            size: u64::from(padded) * u64::from(h),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("texture readback"),
        });
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let data = buffer.slice(..).get_mapped_range();
        let mut out = Vec::with_capacity((unpadded * h) as usize);
        for row in data.chunks(padded as usize) {
            out.extend_from_slice(&row[..unpadded as usize]);
        }
        out
    }

    /// Copies the primary-ray G-buffer back to the CPU, blocking until done. For tests and
    /// tooling only. Row `y = 0` is the top of the image.
    pub fn read_gbuffer(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> GBufferReadback {
        let depth_bytes = self.read_texture(device, queue, &self.targets.depth, 4);
        let voxel_bytes = self.read_texture(device, queue, &self.targets.voxel, 16);
        let steps_bytes = self.read_texture(device, queue, &self.targets.steps, 4);
        GBufferReadback {
            width: self.targets.width,
            height: self.targets.height,
            depth_m: bytemuck::cast_slice(&depth_bytes).to_vec(),
            voxel: bytemuck::cast_slice(&voxel_bytes).to_vec(),
            steps: bytemuck::cast_slice(&steps_bytes).to_vec(),
        }
    }

    /// Copies the last lit image (internal resolution, before upscaling) back as tightly packed
    /// RGBA8 with sRGB encoding, exactly what the swapchain would show. Blocking; for
    /// screenshots and tests. Returns `(width, height, pixels)`.
    pub fn read_lit_image_srgb8(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<u8>) {
        let raw = self.read_texture(device, queue, &self.targets.color, 8);
        let halves: &[u16] = bytemuck::cast_slice(&raw);
        let encode = |linear: f32| -> u8 {
            let c = linear.clamp(0.0, 1.0);
            let s = if c <= 0.003_130_8 {
                c * 12.92
            } else {
                1.055 * c.powf(1.0 / 2.4) - 0.055
            };
            (s * 255.0 + 0.5) as u8
        };
        let mut rgba = Vec::with_capacity(halves.len());
        for px in halves.chunks_exact(4) {
            rgba.push(encode(f16_to_f32(px[0])));
            rgba.push(encode(f16_to_f32(px[1])));
            rgba.push(encode(f16_to_f32(px[2])));
            rgba.push(255);
        }
        (self.targets.width, self.targets.height, rgba)
    }
}

/// Converts IEEE half-precision bits to `f32`.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1F);
    let frac = f32::from(bits & 0x3FF);
    match exp {
        0 => sign * frac * 2f32.powi(-24),
        31 => {
            if frac == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + frac / 1024.0) * 2f32.powi(exp - 15),
    }
}

/// CPU copy of the primary-ray G-buffer (see [`Renderer::read_gbuffer`]).
pub struct GBufferReadback {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Hit distance in metres per pixel, `-1` for sky.
    pub depth_m: Vec<f32>,
    /// Per pixel: hit voxel xyz (volume-relative) and `material | normal_code << 16`.
    pub voxel: Vec<[i32; 4]>,
    /// Traversal steps per pixel.
    pub steps: Vec<u32>,
}

#[cfg(test)]
mod tests {
    use super::f16_to_f32;

    #[test]
    fn half_conversion() {
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert_eq!(f16_to_f32(0), 0.0);
        assert!((f16_to_f32(0x0001) - 5.960_464_5e-8).abs() < 1e-12);
        assert!(f16_to_f32(0x7C00).is_infinite());
    }
}
