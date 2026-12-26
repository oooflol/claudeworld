//! Rain streaks and falling snowflakes: one instanced draw over the lit HDR frame, tested against
//! the opaque depth (never written), premultiplied, writing motion vectors so the temporal
//! upscaler keeps the thin streaks and small flakes crisp.
//!
//! The particles live entirely in the vertex shader (`smooth_precip.wgsl`): each is a hash of its
//! instance index falling through one of three nested boxes around the camera that repeat in
//! space. The CPU only integrates the wind drift of the air ([`PrecipDrift`]) and picks the
//! instance range from the intensities ([`instance_range`]); nothing is drawn when neither rain
//! nor snow falls. Particles under a roof or in a cave are dropped by the heights of
//! [`crate::roof`].

use crate::mesher::MaterialTable;
use crate::roof::{RoofGpu, RoofMap};
use crate::weather::WeatherState;
use bytemuck::{Pod, Zeroable};
use cw_core::glam::{DVec3, Vec2};
use cw_voxel::VoxelRead;
use std::ops::Range;

const TERRAIN_WGSL: &str = include_str!("../assets/shaders/smooth_terrain.wgsl");
const PRECIP_WGSL: &str = include_str!("../assets/shaders/smooth_precip.wgsl");

/// Rain streaks at full rain (keep in sync with `PRECIP_RAIN_MAX` in smooth_precip.wgsl).
pub const RAIN_MAX: u32 = 1200;
/// Snowflakes at full snowfall (keep in sync with `PRECIP_SNOW_MAX`).
pub const SNOW_MAX: u32 = 1000;
/// Edge of the smallest of the three nested rain boxes, m (keep in sync with `PRECIP_BOX_M`;
/// the others are twice and four times as large, the snow boxes half as large as the rain's).
pub const BOX_M: f32 = 12.0;
/// The wind drift wraps at this distance, m: a multiple of every box, so the wrap never moves a
/// particle.
pub const WRAP_M: f64 = 48.0;
/// The clock wraps at this many seconds (keeps `f32` fall distances precise).
const CLOCK_WRAP_S: f64 = 3600.0;

/// WGSL of the pass: terrain lighting (sun, sky, shadow cascades) plus the precipitation shader.
pub(crate) fn precip_wgsl() -> String {
    format!("{TERRAIN_WGSL}\n{PRECIP_WGSL}")
}

/// `Precip` of smooth_precip.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct PrecipUniform {
    /// Wind drift (x, z, m, wrapped) and its step since the previous frame (x, z, m).
    drift: [f32; 4],
    /// Clock (s, wrapped), its step (s), rain and snow intensity.
    clock: [f32; 4],
}

/// The instances to draw for `rain` and `snow` intensities (0..1): the last rain instances and
/// the first snow instances, so a particle keeps its index while the intensity changes. `None`
/// when nothing falls.
pub fn instance_range(rain: f32, snow: f32) -> Option<Range<u32>> {
    let count = |x: f32, max: u32| {
        if x.is_finite() {
            (x.clamp(0.0, 1.0) * max as f32).round() as u32
        } else {
            0
        }
    };
    let (r, s) = (count(rain, RAIN_MAX), count(snow, SNOW_MAX));
    (r + s > 0).then(|| RAIN_MAX - r..RAIN_MAX + s)
}

/// How far the wind has carried the falling air, integrated frame by frame so a change of wind
/// never makes the particles jump.
#[derive(Clone, Debug, Default)]
pub(crate) struct PrecipDrift {
    /// Drift (x, z), m, wrapped at [`WRAP_M`].
    offset_m: [f64; 2],
    last_s: Option<f64>,
}

impl PrecipDrift {
    /// Advances to clock `time_s` in wind `wind_m_s` (x, z); returns the drift, its step and the
    /// clock step.
    fn advance(&mut self, wind_m_s: Vec2, time_s: f64) -> ([f64; 2], [f64; 2], f64) {
        let dt = self.last_s.map_or(0.0, |t| time_s - t).clamp(0.0, 0.25);
        self.last_s = Some(time_s);
        let w = if wind_m_s.is_finite() {
            wind_m_s
        } else {
            Vec2::ZERO
        };
        let step = [f64::from(w.x) * dt, f64::from(w.y) * dt];
        for (o, d) in self.offset_m.iter_mut().zip(step) {
            *o = (*o + d).rem_euclid(WRAP_M);
        }
        (self.offset_m, step, dt)
    }
}

const PRECIP_BGL_ENTRIES: [wgpu::BindGroupLayoutEntry; 2] = [
    wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    },
    wgpu::BindGroupLayoutEntry {
        binding: 1,
        visibility: wgpu::ShaderStages::VERTEX,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    },
];

/// Pipeline, uniform and the instance range of the precipitation.
pub(crate) struct PrecipGpu {
    pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    bind: wgpu::BindGroup,
    drift: PrecipDrift,
    range: Option<Range<u32>>,
    roof: RoofMap,
    roof_gpu: RoofGpu,
}

impl PrecipGpu {
    pub(crate) fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        velocity_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        samples: u32,
        frame_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth precipitation"),
            source: wgpu::ShaderSource::Wgsl(precip_wgsl().into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth precipitation"),
            entries: &PRECIP_BGL_ENTRIES,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth precipitation"),
            bind_group_layouts: &[Some(frame_bgl), Some(&bgl)],
            immediate_size: 0,
        });
        // Premultiplied: framebuffer = particle + framebuffer * (1 - alpha).
        let blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::OVER,
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth precipitation"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_precip"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..wgpu::PrimitiveState::default()
            },
            // Tested against the opaque depth (reverse Z), never written.
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: samples,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_precip"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    // The particle's motion vector replaces the background's where it shows.
                    Some(wgpu::ColorTargetState {
                        format: velocity_format,
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::SrcAlpha,
                                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent::OVER,
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            multiview_mask: None,
            cache: None,
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smooth precipitation"),
            size: size_of::<PrecipUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let roof_gpu = RoofGpu::new(device);
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smooth precipitation"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&roof_gpu.view),
                },
            ],
        });
        Self {
            pipeline,
            uniform,
            bind,
            drift: PrecipDrift::default(),
            range: None,
            roof: RoofMap::default(),
            roof_gpu,
        }
    }

    /// The heights that keep the precipitation off (to tell them of changed chunks).
    pub(crate) fn roof_mut(&mut self) -> &mut RoofMap {
        &mut self.roof
    }

    /// Reads the roofs around the camera from the renderer's copy of the world; free while
    /// nothing falls. Call it after [`PrecipGpu::prepare`].
    pub(crate) fn prepare_roof<W: VoxelRead + ?Sized>(
        &mut self,
        queue: &wgpu::Queue,
        world: &W,
        table: &MaterialTable,
        camera_m: DVec3,
    ) {
        if self.range.is_some() {
            let read = self.roof.update(world, table, camera_m);
            self.roof_gpu.upload(queue, &self.roof, &read);
        }
    }

    /// Advances the drift in the wind `wind_m_s` (x, z) to clock `time_s` and uploads the frame's
    /// values; `lit` is false in the debug views (nothing is drawn).
    pub(crate) fn prepare(
        &mut self,
        queue: &wgpu::Queue,
        weather: &WeatherState,
        wind_m_s: Vec2,
        time_s: f64,
        lit: bool,
    ) {
        let (offset, step, dt) = self.drift.advance(wind_m_s, time_s);
        self.range = if lit {
            instance_range(weather.rain_intensity, weather.snow_intensity)
        } else {
            None
        };
        if self.range.is_none() {
            return;
        }
        let u = PrecipUniform {
            drift: [
                offset[0] as f32,
                offset[1] as f32,
                step[0] as f32,
                step[1] as f32,
            ],
            clock: [
                time_s.rem_euclid(CLOCK_WRAP_S) as f32,
                dt as f32,
                weather.rain_intensity,
                weather.snow_intensity,
            ],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
    }

    /// Whether the last prepared frame draws anything.
    pub(crate) fn active(&self) -> bool {
        self.range.is_some()
    }

    /// Particles the last prepared frame draws.
    pub(crate) fn len(&self) -> u32 {
        self.range.as_ref().map_or(0, |r| r.end - r.start)
    }

    /// Draws the particles (inside a pass over the HDR frame with the opaque depth attached).
    pub(crate) fn draw(&self, pass: &mut wgpu::RenderPass<'_>, frame: &wgpu::BindGroup) {
        let Some(range) = self.range.clone() else {
            return;
        };
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, frame, &[]);
        pass.set_bind_group(1, &self.bind, &[]);
        pass.draw(0..4, range);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_is_drawn_without_precipitation() {
        assert_eq!(instance_range(0.0, 0.0), None);
        assert_eq!(instance_range(-1.0, f32::NAN), None);
        assert_eq!(instance_range(1.0, 0.0), Some(0..RAIN_MAX));
        assert_eq!(
            instance_range(0.0, 1.0),
            Some(RAIN_MAX..RAIN_MAX + SNOW_MAX)
        );
        // Particles keep their index as the intensity rises: the range only grows.
        let half = instance_range(0.5, 0.5).unwrap_or(0..0);
        let full = instance_range(1.0, 1.0).unwrap_or(0..0);
        assert!(full.start <= half.start && full.end >= half.end);
        assert_eq!(half.end - half.start, (RAIN_MAX + SNOW_MAX) / 2);
    }

    #[test]
    fn the_drift_integrates_the_wind_and_wraps_at_every_box() {
        for k in 0..3 {
            let b = 0.5 * f64::from(BOX_M) * f64::from(1u32 << k);
            assert_eq!(WRAP_M.rem_euclid(b), 0.0, "snow box {b}");
            let b = 2.0 * b;
            assert_eq!(WRAP_M.rem_euclid(b), 0.0, "box {b}");
        }
        let mut d = PrecipDrift::default();
        let (o, s, dt) = d.advance(Vec2::new(4.0, -2.0), 10.0);
        assert_eq!((o, s, dt), ([0.0, 0.0], [0.0, 0.0], 0.0));
        let mut t = 10.0;
        let mut sum = [0.0f64; 2];
        for _ in 0..1000 {
            t += 0.1;
            let (o, s, _) = d.advance(Vec2::new(4.0, -2.0), t);
            sum[0] += s[0];
            sum[1] += s[1];
            assert!((0.0..WRAP_M).contains(&o[0]) && (0.0..WRAP_M).contains(&o[1]));
        }
        assert!((sum[0] - 400.0).abs() < 1e-6 && (sum[1] + 200.0).abs() < 1e-6);
        let (o, _, _) = d.advance(Vec2::new(4.0, -2.0), t);
        assert!((o[0] - 400.0f64.rem_euclid(WRAP_M)).abs() < 1e-6);
        // A clock that jumps back or a broken wind does not move the air.
        let (o2, s2, _) = d.advance(Vec2::new(f32::NAN, 1.0), 0.0);
        assert_eq!((o2, s2), (o, [0.0, 0.0]));
    }

    #[test]
    fn the_shader_agrees_on_the_constants() {
        assert!(PRECIP_WGSL.contains(&format!("const PRECIP_RAIN_MAX: u32 = {RAIN_MAX}u;")));
        assert!(PRECIP_WGSL.contains(&format!("const PRECIP_SNOW_MAX: u32 = {SNOW_MAX}u;")));
        assert!(PRECIP_WGSL.contains(&format!("const PRECIP_BOX_M: f32 = {BOX_M:.1};")));
        assert_eq!(size_of::<PrecipUniform>(), 32);
        let (texels, texel_m) = (crate::roof::TEXELS, crate::roof::TEXEL_M);
        assert!(PRECIP_WGSL.contains(&format!("const ROOF_TEXELS: i32 = {texels};")));
        assert!(PRECIP_WGSL.contains(&format!("const ROOF_TEXEL_M: f32 = {texel_m:.1};")));
    }

    #[test]
    fn the_precipitation_shader_validates() {
        let module = naga::front::wgsl::parse_str(&precip_wgsl()).expect("parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("valid");
    }
}
