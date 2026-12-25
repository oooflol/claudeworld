//! Smooth smoke: the transparent pass that draws the atmosphere window's aerosols
//! (`smooth_smoke.wgsl`). The simulation's GPU buffers are bound as they are and marched in the
//! fragment shader (bounding box of the window, depth tested against a copy of the opaque
//! depth); nothing is read back to the CPU. The plumes of machines ([`crate::plumes`]) are drawn in
//! the same pass.

use crate::plumes::PlumeGpuState;
use bytemuck::{Pod, Zeroable};
use cw_core::glam::{DVec3, Vec3};
use cw_render::SmokeGrid;

const TERRAIN_WGSL: &str = include_str!("../assets/shaders/smooth_terrain.wgsl");
const SMOKE_WGSL: &str = include_str!("../assets/shaders/smooth_smoke.wgsl");

/// `struct SmokeView` of `smooth_smoke.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct SmokeView {
    /// nx, ny, nz, mask of the gas voxel count.
    dims: [u32; 4],
    /// Slot origin x, y, z, 0.
    oslot: [u32; 4],
    /// Camera-relative minimum corner of local cell (0, 0, 0) (m), cell size (m).
    origin_cell: [f32; 4],
    /// Voxel volume (m3), single scattering albedo, extinction multiplier, 0.
    optics: [f32; 4],
    /// Extinction cross-section per umol of species slots 0..4 and 4..8.
    coef: [[f32; 4]; 2],
}

/// WGSL of the smoke pass: terrain lighting plus the smoke shader.
pub(crate) fn smoke_wgsl() -> String {
    format!("{TERRAIN_WGSL}\n{SMOKE_WGSL}")
}

/// World box `(min, max)` in metres covered by a window of `dims` cells with its local cell
/// (0, 0, 0) at absolute cell coordinates `origin_cell` and cells of `cell_m`.
pub(crate) fn window_box(origin_cell: [i32; 3], dims: [u32; 3], cell_m: f64) -> (DVec3, DVec3) {
    let lo = DVec3::new(
        f64::from(origin_cell[0]),
        f64::from(origin_cell[1]),
        f64::from(origin_cell[2]),
    ) * cell_m;
    let size = DVec3::new(f64::from(dims[0]), f64::from(dims[1]), f64::from(dims[2])) * cell_m;
    (lo, lo + size)
}

/// Pipeline, bindings and per-frame uniform of the smoke pass.
pub(crate) struct SmokeGpu {
    pipeline: wgpu::RenderPipeline,
    depth_bgl: wgpu::BindGroupLayout,
    grid_bgl: wgpu::BindGroupLayout,
    depth_bind: Option<wgpu::BindGroup>,
    uniform: wgpu::Buffer,
    grid: Option<(SmokeGrid, wgpu::BindGroup)>,
    /// The window has something to draw this frame.
    grid_active: bool,
    pub(crate) plumes: PlumeGpuState,
}

impl SmokeGpu {
    pub(crate) fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        frame_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let buffer_ty = |ty| wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let depth_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth smoke depth bgl"),
            entries: &[entry(
                0,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
            )],
        });
        let storage = wgpu::BufferBindingType::Storage { read_only: true };
        let grid_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth smoke grid bgl"),
            entries: &[
                entry(0, buffer_ty(wgpu::BufferBindingType::Uniform)),
                entry(1, buffer_ty(storage)),
                entry(2, buffer_ty(storage)),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth smoke"),
            source: wgpu::ShaderSource::Wgsl(smoke_wgsl().into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth smoke"),
            bind_group_layouts: &[Some(frame_bgl), Some(&depth_bgl), Some(&grid_bgl)],
            immediate_size: 0,
        });
        // Premultiplied: framebuffer = smoke + framebuffer * (1 - alpha).
        let blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::OVER,
        };
        let target = wgpu::ColorTargetState {
            format,
            blend: Some(blend),
            write_mask: wgpu::ColorWrites::ALL,
        };
        let plumes = PlumeGpuState::new(device, &module, target.clone(), frame_bgl, &depth_bgl);
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth smoke"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_smoke"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_smoke"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(target)],
            }),
            multiview_mask: None,
            cache: None,
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smooth smoke view"),
            size: size_of::<SmokeView>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            pipeline,
            depth_bgl,
            grid_bgl,
            depth_bind: None,
            uniform,
            grid: None,
            grid_active: false,
            plumes,
        }
    }

    /// (Re)binds the readable copy of the opaque depth.
    pub(crate) fn bind_depth(&mut self, device: &wgpu::Device, depth_copy: &wgpu::TextureView) {
        self.depth_bind = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smooth smoke depth bind"),
            layout: &self.depth_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(depth_copy),
            }],
        }));
    }

    /// Binds (or unbinds) the atmosphere window; the simulation's buffers are used as they are.
    pub(crate) fn set_grid(&mut self, device: &wgpu::Device, grid: Option<SmokeGrid>) {
        let Some(grid) = grid.filter(|g| g.dims.iter().all(|&d| d > 0)) else {
            self.grid = None;
            return;
        };
        let same = self
            .grid
            .as_ref()
            .is_some_and(|(g, _)| g.moles == grid.moles && g.stat == grid.stat);
        if same {
            if let Some((g, _)) = self.grid.as_mut() {
                *g = grid;
            }
            return;
        }
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smooth smoke grid bind"),
            layout: &self.grid_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: grid.moles.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: grid.stat.as_entire_binding(),
                },
            ],
        });
        self.grid = Some((grid, bind));
    }

    /// Writes the uniform. Returns whether the pass has anything to draw: the
    /// window is bound, smoke is switched on and `visible` accepts the window's camera-relative
    /// box.
    pub(crate) fn prepare(
        &mut self,
        queue: &wgpu::Queue,
        cam: DVec3,
        enabled: bool,
        visible: impl FnOnce(Vec3, Vec3) -> bool,
    ) -> bool {
        self.grid_active = false;
        let Some((grid, _)) = &self.grid else {
            return false;
        };
        if !enabled {
            return false;
        }
        let (lo, hi) = window_box(grid.origin_cell, grid.dims, grid.cell_size_m);
        if !visible((lo - cam).as_vec3(), (hi - cam).as_vec3()) {
            return false;
        }
        let rel = (lo - cam).as_vec3();
        let mut coef = [[0.0f32; 4]; 2];
        for (i, s) in grid.species.iter().take(8).enumerate() {
            if !s.is_gas {
                coef[i / 4][i % 4] = s.extinction_m2_per_umol;
            }
        }
        let u = SmokeView {
            dims: [
                grid.dims[0],
                grid.dims[1],
                grid.dims[2],
                grid.gas_voxel_mask,
            ],
            oslot: [
                grid.origin_slot[0],
                grid.origin_slot[1],
                grid.origin_slot[2],
                0,
            ],
            origin_cell: [rel.x, rel.y, rel.z, grid.cell_size_m as f32],
            optics: [
                grid.voxel_volume_m3 as f32,
                grid.single_scattering_albedo.clamp(0.0, 1.0),
                1.0,
                0.0,
            ],
            coef,
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        self.grid_active = true;
        true
    }

    /// Draws the smoke over the frame (inside a pass that loads the colour target).
    pub(crate) fn draw(&self, pass: &mut wgpu::RenderPass<'_>, frame: &wgpu::BindGroup) {
        let Some(depth) = &self.depth_bind else {
            return;
        };
        self.plumes.draw(pass, frame, depth);
        let Some((_, grid_bind)) = self.grid.as_ref().filter(|_| self.grid_active) else {
            return;
        };
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, frame, &[]);
        pass.set_bind_group(1, depth, &[]);
        pass.set_bind_group(2, grid_bind, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_uniform_matches_the_shader_layout() {
        assert_eq!(size_of::<SmokeView>(), 96);
    }

    #[test]
    fn the_window_box_is_in_absolute_metres() {
        let (lo, hi) = window_box([-10, 4, 100], [64, 32, 64], 0.8);
        assert!((lo - DVec3::new(-8.0, 3.2, 80.0)).length() < 1.0e-9);
        assert!((hi - lo - DVec3::new(51.2, 25.6, 51.2)).length() < 1.0e-9);
    }

    #[test]
    fn the_smoke_shader_validates() {
        let module = naga::front::wgsl::parse_str(&smoke_wgsl()).expect("parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("valid");
    }
}
