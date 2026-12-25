//! Smooth water: the transparent pass that draws chunk water meshes, the far water mesh and the
//! hydro shallow-water grid with one shader (`smooth_water.wgsl`).
//!
//! The hydro grid is drawn without any CPU readback: one instanced draw of 6 vertices per patch
//! (the bilinear piece between four cell centres) pulls ground height, water depth and flux
//! straight from the simulation's GPU buffers (`water_grid.wgsl`, the same step-cut logic as the
//! ray marcher). Dry patches collapse to degenerate triangles in the vertex shader. Only a window
//! of at most [`MAX_HYDRO_PATCHES`] patches per side around the camera is drawn; the far water
//! covers the rest.

use crate::mesher::WaterVertex;
use bytemuck::{Pod, Zeroable};
use cw_core::glam::DVec3;
use cw_render::{WaterGrid, WaterState};

const TERRAIN_WGSL: &str = include_str!("../assets/shaders/smooth_terrain.wgsl");
const WATER_GRID_WGSL: &str = include_str!("../../../assets/shaders/water_grid.wgsl");
const WATER_WGSL: &str = include_str!("../assets/shaders/smooth_water.wgsl");

/// Largest window of hydro patches drawn per side (about 200 m of 0.4 m cells).
pub const MAX_HYDRO_PATCHES: u32 = 512;

/// `struct WaterParams` of `water_grid.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct HydroParams {
    /// x: cells per side. y, z: slot of local cell (0, 0). w: 1 when a grid is bound.
    info: [u32; 4],
    /// x: cell size (m). y: blocks per side (unused). z: time (s). w: rain.
    geom: [f32; 4],
    /// xz: world position (m) of the minimum corner of local cell (0, 0).
    origin: [f32; 4],
    /// Unused by the smooth renderer.
    cam: [f32; 4],
}

/// `struct WaterDraw` of `smooth_water.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct DrawUniform {
    /// First patch i, first patch j, patches per row, rows.
    win: [i32; 4],
    /// World (x, z) minimum and maximum of the hydro water; minimum above maximum when unbound.
    rect: [f32; 4],
}

/// The patch window drawn for a camera: `(first i, first j, patches per row, rows)` in patches
/// of a grid of `cells` per side with cells of `cell_m`, whose local cell (0, 0) has its minimum
/// corner at world `(origin_x, origin_z)`.
pub(crate) fn patch_window(
    cells: u32,
    cell_m: f64,
    origin: (f64, f64),
    cam: DVec3,
) -> (i32, i32, i32, i32) {
    let patches = cells.saturating_sub(1) as i32;
    let side = patches.min(MAX_HYDRO_PATCHES as i32);
    let centre = |c: f64, o: f64| ((c - o) / cell_m - 0.5).floor() as i32;
    let first = |c: f64, o: f64| (centre(c, o) - side / 2).clamp(0, (patches - side).max(0));
    (first(cam.x, origin.0), first(cam.z, origin.1), side, side)
}

struct Bound {
    grid: WaterGrid,
    bind: wgpu::BindGroup,
}

/// Pipelines, uniforms and the hydro binding of the water pass.
pub(crate) struct WaterGpu {
    /// Mesh and hydro pipelines, without (0) and with (1) the night shading (`NIGHT_FX`: point
    /// lights, stars and moon in the reflections), which costs the day registers it never uses.
    mesh_pipelines: [wgpu::RenderPipeline; 2],
    hydro_pipelines: [wgpu::RenderPipeline; 2],
    /// The night variant is drawn this frame.
    night_fx: bool,
    depth_bgl: wgpu::BindGroupLayout,
    hydro_bgl: wgpu::BindGroupLayout,
    dummy_bind: wgpu::BindGroup,
    _dummy_buffers: [wgpu::Buffer; 2],
    depth_bind: Option<wgpu::BindGroup>,
    sampler: wgpu::Sampler,
    params_buffer: wgpu::Buffer,
    draw_buffer: wgpu::Buffer,
    bound: Option<Bound>,
    state: WaterState,
    /// Patches drawn by the last prepared frame (rows times columns of the window).
    patches: u32,
}

/// WGSL of the water pass: terrain lighting, hydro grid access and the water shader.
pub(crate) fn water_wgsl() -> String {
    format!("{TERRAIN_WGSL}\n{WATER_GRID_WGSL}\n{WATER_WGSL}")
}

impl WaterGpu {
    pub(crate) fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        samples: u32,
        frame_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let uniform_entry = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let both = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let depth_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth water bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                uniform_entry(1, both),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: both,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let hydro_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth hydro bgl"),
            entries: &[uniform_entry(0, both), storage(1), storage(2)],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth water"),
            source: wgpu::ShaderSource::Wgsl(water_wgsl().into()),
        });
        let mesh_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth water mesh"),
            bind_group_layouts: &[Some(frame_bgl), Some(&depth_bgl), Some(&hydro_bgl)],
            immediate_size: 0,
        });
        let hydro_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth water hydro"),
            bind_group_layouts: &[Some(frame_bgl), Some(&depth_bgl), Some(&hydro_bgl)],
            immediate_size: 0,
        });
        // Premultiplied: framebuffer = water + framebuffer * (1 - alpha).
        let blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::OVER,
        };
        let color_target = [Some(wgpu::ColorTargetState {
            format,
            blend: Some(blend),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let attributes = wgpu::vertex_attr_array![0 => Float32x3];
        let layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<WaterVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &attributes,
        };
        let make = |label: &str,
                    pipeline_layout: &wgpu::PipelineLayout,
                    entry: &str,
                    buffers: &[wgpu::VertexBufferLayout],
                    night_fx: bool| {
            let constants = [("NIGHT_FX", if night_fx { 1.0 } else { 0.0 })];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers,
                },
                primitive: wgpu::PrimitiveState::default(),
                // Tested against the opaque depth, never written.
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
                    entry_point: Some("fs_water"),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        ..Default::default()
                    },
                    targets: &color_target,
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let mesh_pipelines = [false, true].map(|night| {
            make(
                "smooth water mesh",
                &mesh_layout,
                "vs_water_mesh",
                std::slice::from_ref(&layout),
                night,
            )
        });
        let hydro_pipelines = [false, true].map(|night| {
            make(
                "smooth water hydro",
                &hydro_layout,
                "vs_water_hydro",
                &[],
                night,
            )
        });
        let buffer = |label: &str, size: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let params_buffer = buffer("smooth hydro params", size_of::<HydroParams>());
        // Stand-in for the hydro bindings while no grid is bound (the mesh pipeline always
        // declares them; the shader skips them when the window rect is empty).
        let dummy = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 256,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let (dummy_gd, dummy_flux) = (
            dummy("smooth hydro dummy gd"),
            dummy("smooth hydro dummy flux"),
        );
        let dummy_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smooth hydro dummy bind"),
            layout: &hydro_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dummy_gd.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dummy_flux.as_entire_binding(),
                },
            ],
        });
        Self {
            mesh_pipelines,
            hydro_pipelines,
            night_fx: true,
            depth_bgl,
            hydro_bgl,
            dummy_bind,
            _dummy_buffers: [dummy_gd, dummy_flux],
            depth_bind: None,
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("smooth water scene sampler"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            params_buffer,
            draw_buffer: buffer("smooth water draw", size_of::<DrawUniform>()),
            bound: None,
            state: WaterState::default(),
            patches: 0,
        }
    }

    /// (Re)binds the readable copies of the opaque depth and of the opaque HDR frame.
    pub(crate) fn bind_depth(
        &mut self,
        device: &wgpu::Device,
        depth_copy: &wgpu::TextureView,
        hdr_copy: &wgpu::TextureView,
    ) {
        self.depth_bind = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smooth water bind"),
            layout: &self.depth_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(depth_copy),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.draw_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(hdr_copy),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        }));
    }

    /// Binds (or unbinds) the hydro grid: the simulation's buffers are used as they are.
    pub(crate) fn set_grid(&mut self, device: &wgpu::Device, grid: Option<WaterGrid>) {
        let Some(grid) = grid else {
            self.bound = None;
            return;
        };
        let same = self
            .bound
            .as_ref()
            .is_some_and(|b| b.grid.ground_depth == grid.ground_depth && b.grid.flux == grid.flux);
        let bind = if same {
            None
        } else {
            Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("smooth hydro bind"),
                layout: &self.hydro_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.params_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: grid.ground_depth.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: grid.flux.as_entire_binding(),
                    },
                ],
            }))
        };
        match (bind, self.bound.as_mut()) {
            (Some(bind), _) => self.bound = Some(Bound { grid, bind }),
            (None, Some(b)) => b.grid = grid,
            (None, None) => {}
        }
    }

    /// Sets the animation state (ripples, foam, rain).
    pub(crate) fn set_state(&mut self, state: WaterState) {
        self.state = state;
    }

    /// The animation state.
    pub(crate) fn state(&self) -> WaterState {
        self.state
    }

    /// Writes the hydro parameters and the patch window for the camera.
    pub(crate) fn prepare(&mut self, queue: &wgpu::Queue, cam: DVec3) {
        let Some(b) = &self.bound else {
            self.patches = 0;
            let draw = DrawUniform {
                win: [0; 4],
                rect: [1.0, 1.0, -1.0, -1.0],
            };
            queue.write_buffer(&self.draw_buffer, 0, bytemuck::bytes_of(&draw));
            return;
        };
        let g = &b.grid;
        let origin = (
            g.origin_cell.0 as f64 * g.cell_size_m,
            g.origin_cell.1 as f64 * g.cell_size_m,
        );
        let params = HydroParams {
            info: [g.cells, g.origin_slot.0, g.origin_slot.1, 1],
            geom: [
                g.cell_size_m as f32,
                0.0,
                self.state.time_s,
                self.state.rain,
            ],
            origin: [origin.0 as f32, 0.0, origin.1 as f32, 0.0],
            cam: [0.0; 4],
        };
        queue.write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&params));
        let (i0, j0, nw, nh) = patch_window(g.cells, g.cell_size_m, origin, cam);
        self.patches = (nw.max(0) * nh.max(0)) as u32;
        let cs = g.cell_size_m;
        let draw = DrawUniform {
            win: [i0, j0, nw, nh],
            rect: [
                (origin.0 + (f64::from(i0) + 0.5) * cs) as f32,
                (origin.1 + (f64::from(j0) + 0.5) * cs) as f32,
                (origin.0 + (f64::from(i0 + nw) + 0.5) * cs) as f32,
                (origin.1 + (f64::from(j0 + nh) + 0.5) * cs) as f32,
            ],
        };
        queue.write_buffer(&self.draw_buffer, 0, bytemuck::bytes_of(&draw));
    }

    /// Hydro patches drawn by the last prepared frame.
    pub(crate) fn patches(&self) -> u32 {
        self.patches
    }

    /// Whether the hydro grid has anything to draw.
    pub(crate) fn has_grid(&self) -> bool {
        self.bound.is_some()
    }

    /// The bound hydro grid, if any.
    pub(crate) fn grid(&self) -> Option<&WaterGrid> {
        self.bound.as_ref().map(|b| &b.grid)
    }

    /// Whether this frame draws the night shading (point lights, stars and moon); without it the
    /// lean day variant is drawn.
    pub(crate) fn set_night_fx(&mut self, on: bool) {
        self.night_fx = on;
    }

    /// Selects the mesh pipeline with the frame and depth bindings (call before drawing meshes).
    pub(crate) fn begin_meshes(&self, pass: &mut wgpu::RenderPass<'_>, frame: &wgpu::BindGroup) {
        pass.set_pipeline(&self.mesh_pipelines[usize::from(self.night_fx)]);
        pass.set_bind_group(0, frame, &[]);
        if let Some(b) = &self.depth_bind {
            pass.set_bind_group(1, b, &[]);
        }
        let hydro = self.bound.as_ref().map_or(&self.dummy_bind, |b| &b.bind);
        pass.set_bind_group(2, hydro, &[]);
    }

    /// Draws the hydro grid (call after [`WaterGpu::begin_meshes`], which binds groups 0 and 1).
    pub(crate) fn draw_hydro(&self, pass: &mut wgpu::RenderPass<'_>, frame: &wgpu::BindGroup) {
        let Some(b) = &self.bound else {
            return;
        };
        if self.patches == 0 {
            return;
        }
        pass.set_pipeline(&self.hydro_pipelines[usize::from(self.night_fx)]);
        pass.set_bind_group(0, frame, &[]);
        if let Some(d) = &self.depth_bind {
            pass.set_bind_group(1, d, &[]);
        }
        pass.set_bind_group(2, &b.bind, &[]);
        pass.draw(0..6, 0..self.patches);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniforms_match_the_shader_layout() {
        assert_eq!(size_of::<HydroParams>(), 64);
        assert_eq!(size_of::<DrawUniform>(), 32);
    }

    #[test]
    fn the_patch_window_follows_the_camera_and_stays_inside_the_grid() {
        // 960 cells of 0.4 m, origin at 1000 m: 959 patches, a 512 window.
        let w = |x: f64, z: f64| patch_window(960, 0.4, (1000.0, 2000.0), DVec3::new(x, 50.0, z));
        // Camera in the middle: centred.
        let (i, j, nw, nh) = w(1000.0 + 192.0, 2000.0 + 192.0);
        assert_eq!((nw, nh), (512, 512));
        assert!(
            (i - (480 - 256)).abs() <= 1 && (j - (480 - 256)).abs() <= 1,
            "{i} {j}"
        );
        // Camera outside: clamped to the edges.
        assert_eq!(w(0.0, 0.0).0, 0);
        assert_eq!(w(1.0e6, 1.0e6).0, 959 - 512);
        // A small grid is drawn whole.
        let (i, j, nw, nh) = patch_window(65, 0.4, (0.0, 0.0), DVec3::new(5.0, 0.0, 5.0));
        assert_eq!((i, j, nw, nh), (0, 0, 64, 64));
    }

    #[test]
    fn the_water_shader_validates() {
        let module = naga::front::wgsl::parse_str(&water_wgsl()).expect("parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("valid");
    }
}
