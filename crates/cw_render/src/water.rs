//! Water from the hydro grid: binds the simulation's GPU buffers (ground height, water depth,
//! flow) into the lighting pass and keeps the coarse max-level grid that lets the water march skip
//! dry ground. The buffers belong to `cw_sim_hydro` on the shared device; nothing is copied.

use bytemuck::{Pod, Zeroable};
use cw_core::glam::DVec3;

/// Patches (the bilinear piece between four cell centres) per side of a block of the max-level grid.
pub const BLOCK_PATCHES: u32 = 8;

/// The hydro grid as the renderer needs it (mirror of `cw_sim_hydro::GridView`, which this crate
/// does not depend on).
#[derive(Clone, Debug)]
pub struct WaterGrid {
    /// `array<vec2<i32>>` per slot: ground height in um, water depth in um (HU).
    pub ground_depth: wgpu::Buffer,
    /// `array<vec4<i32>>` per slot: discharges `qx, qz` (`f32` bits, m^2/s) of the east and south
    /// faces of the cell, then the volumes moved across them.
    pub flux: wgpu::Buffer,
    /// Cells per side of the (square) window.
    pub cells: u32,
    /// Slot coordinates of local cell (0, 0) (toroidal addressing).
    pub origin_slot: (u32, u32),
    /// Absolute cell coordinates of local cell (0, 0).
    pub origin_cell: (i32, i32),
    /// Cell edge in metres.
    pub cell_size_m: f64,
    /// Soil of the cells, for the wet look of the ground (absent: the ground stays dry).
    pub soil: Option<SoilBuffers>,
    /// Suspended sediment of the water, for its turbidity (absent: clear water).
    pub sediment: Option<SedimentBuffers>,
}

/// The soil water of the hydro grid (read only).
#[derive(Clone, Debug)]
pub struct SoilBuffers {
    /// `array<u32>` per slot: soil water in HU.
    pub water: wgpu::Buffer,
    /// `array<vec4<u32>>` per slot: x = soil capacity in HU (the rest is not read).
    pub params: wgpu::Buffer,
}

/// The suspended sediment of the hydro grid (read only).
#[derive(Clone, Debug)]
pub struct SedimentBuffers {
    /// `array<vec4<u32>>`: the two ping-pong halves of the suspended sediment in BU (vec4 index
    /// `half * cells^2 * 2 + slot * 2 + channel / 4`, see `hydro_sediment.wgsl`), then the
    /// pending bed. The renderer reads the larger of the two halves (one of them is the current
    /// state, the other at most one substep old).
    pub buffer: wgpu::Buffer,
    /// Sediment channels in use (at most 8).
    pub channels: u32,
    /// Light scattering per channel: a column holding `S` BU of channel `c` in `h` metres of
    /// water scatters `scatter_m_per_bu[c] * S / h` per metre.
    pub scatter_m_per_bu: [f32; 8],
}

/// Scattering (1/m) of `bu` sediment units per metre of water depth for a sediment of grains of
/// diameter `grain_diameter_m` packed with `porosity`, in the geometric optics limit (extinction
/// efficiency 2): `b = 3 C / (2 rho_s r)` per unit of mass concentration `C` (van de Hulst 1957),
/// with 1 BU = 1 um of bulk bed over a cell. The density cancels: `3e-6 (1 - porosity) / d`.
pub fn sediment_scatter_m_per_bu(grain_diameter_m: f32, porosity: f32) -> f32 {
    if grain_diameter_m <= 0.0 {
        return 0.0;
    }
    3.0e-6 * (1.0 - porosity.clamp(0.0, 1.0)) / grain_diameter_m
}

/// Dynamic state of the water look that does not come from the grid.
#[derive(Clone, Copy, Debug, Default)]
pub struct WaterState {
    /// Animation time in seconds (ripples and foam drift with it).
    pub time_s: f32,
    /// Rain intensity 0 (none) to 1 (heavy): roughens the surface.
    pub rain: f32,
}

/// `struct WaterParams` in `water_grid.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct WaterUniform {
    /// x: cells per side. y, z: slot of local cell (0, 0). w: 1 when a grid is bound.
    pub info: [u32; 4],
    /// x: cell size (m). y: blocks per side. z: time (s). w: rain intensity.
    pub geom: [f32; 4],
    /// xz: world position (m) of the minimum corner of local cell (0, 0).
    pub origin: [f32; 4],
    /// xz: camera position relative to `origin` (m). y: camera height (world m).
    pub cam: [f32; 4],
}

fn blocks_per_side(cells: u32) -> u32 {
    (cells.saturating_sub(1)).div_ceil(BLOCK_PATCHES).max(1)
}

/// Entries of the max-level buffer: level 1, level 2 (blocks of 8 x 8 blocks) and one flag.
fn block_entries(nb: u32) -> u64 {
    let nb2 = u64::from(nb.div_ceil(8));
    u64::from(nb) * u64::from(nb) + nb2 * nb2 + 1
}

struct Bound {
    ground_depth: wgpu::Buffer,
    flux: wgpu::Buffer,
    cells: u32,
}

/// Resources of the water passes.
pub(crate) struct WaterPass {
    uniform: wgpu::Buffer,
    light_bgl: wgpu::BindGroupLayout,
    build_bgl: wgpu::BindGroupLayout,
    build_pipeline: wgpu::ComputePipeline,
    build_pipeline_l2: wgpu::ComputePipeline,
    placeholder: wgpu::Buffer,
    light_bind: wgpu::BindGroup,
    build_bind: wgpu::BindGroup,
    bound: Option<Bound>,
    /// Blocks per side of the bound grid, 0 without one.
    blocks_per_side: u32,
    /// A grid is bound and drawing is switched on (set by `update`).
    enabled: bool,
}

fn entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bind_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

impl WaterPass {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let uniform_ty = wgpu::BufferBindingType::Uniform;
        let light_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water bgl"),
            entries: &[
                entry(0, uniform_ty),
                entry(1, read),
                entry(2, read),
                entry(3, read),
            ],
        });
        let build_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water blocks bgl"),
            entries: &[
                entry(0, uniform_ty),
                entry(1, read),
                entry(2, read),
                entry(3, write),
            ],
        });
        let source = crate::shaders::water_blocks();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water blocks"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("water blocks"),
            bind_group_layouts: &[None, None, Some(&build_bgl)],
            immediate_size: 0,
        });
        let make = |label: &str, entry_point: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let build_pipeline = make("water blocks", "main");
        let build_pipeline_l2 = make("water blocks level 2", "main_l2");
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("water uniform"),
            size: std::mem::size_of::<WaterUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let placeholder = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("water placeholder"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let (light_bind, build_bind) =
            Self::unbound_binds(device, &light_bgl, &build_bgl, &uniform, &placeholder);
        Self {
            uniform,
            light_bgl,
            build_bgl,
            build_pipeline,
            build_pipeline_l2,
            placeholder,
            light_bind,
            build_bind,
            bound: None,
            blocks_per_side: 0,
            enabled: false,
        }
    }

    fn unbound_binds(
        device: &wgpu::Device,
        light_bgl: &wgpu::BindGroupLayout,
        build_bgl: &wgpu::BindGroupLayout,
        uniform: &wgpu::Buffer,
        placeholder: &wgpu::Buffer,
    ) -> (wgpu::BindGroup, wgpu::BindGroup) {
        // The placeholder is bound read-only only: the build pass is never dispatched without
        // a grid, but its bind group must still be valid, so it gets a buffer of its own.
        let scratch = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("water placeholder blocks"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let light = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("water bind (none)"),
            layout: light_bgl,
            entries: &[
                bind_entry(0, uniform),
                bind_entry(1, placeholder),
                bind_entry(2, placeholder),
                bind_entry(3, placeholder),
            ],
        });
        let build = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("water blocks bind (none)"),
            layout: build_bgl,
            entries: &[
                bind_entry(0, uniform),
                bind_entry(1, placeholder),
                bind_entry(2, placeholder),
                bind_entry(3, &scratch),
            ],
        });
        (light, build)
    }

    pub(crate) fn light_layout(&self) -> &wgpu::BindGroupLayout {
        &self.light_bgl
    }

    pub(crate) fn light_bind(&self) -> &wgpu::BindGroup {
        &self.light_bind
    }

    /// Binds a hydro grid (or none). Cheap when the buffers did not change.
    pub(crate) fn set_grid(&mut self, device: &wgpu::Device, grid: Option<&WaterGrid>) {
        let Some(grid) = grid else {
            if self.bound.is_some() {
                let (l, b) = Self::unbound_binds(
                    device,
                    &self.light_bgl,
                    &self.build_bgl,
                    &self.uniform,
                    &self.placeholder,
                );
                self.light_bind = l;
                self.build_bind = b;
                self.bound = None;
                self.blocks_per_side = 0;
            }
            return;
        };
        if let Some(b) = &self.bound
            && b.ground_depth == grid.ground_depth
            && b.flux == grid.flux
            && b.cells == grid.cells
        {
            return;
        }
        let nb = blocks_per_side(grid.cells);
        let blocks = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("water blocks"),
            size: block_entries(nb) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        self.light_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("water bind"),
            layout: &self.light_bgl,
            entries: &[
                bind_entry(0, &self.uniform),
                bind_entry(1, &grid.ground_depth),
                bind_entry(2, &grid.flux),
                bind_entry(3, &blocks),
            ],
        });
        self.build_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("water blocks bind"),
            layout: &self.build_bgl,
            entries: &[
                bind_entry(0, &self.uniform),
                bind_entry(1, &grid.ground_depth),
                bind_entry(2, &grid.flux),
                bind_entry(3, &blocks),
            ],
        });
        self.blocks_per_side = nb;
        self.bound = Some(Bound {
            ground_depth: grid.ground_depth.clone(),
            flux: grid.flux.clone(),
            cells: grid.cells,
        });
    }

    /// Writes the uniform for this frame (call after `set_grid`).
    pub(crate) fn update(
        &mut self,
        queue: &wgpu::Queue,
        grid: Option<&WaterGrid>,
        state: WaterState,
        camera_m: DVec3,
        enabled: bool,
    ) {
        let mut u = WaterUniform::default();
        self.enabled = enabled && self.bound.is_some();
        if let (Some(g), true) = (grid, self.enabled) {
            let origin = DVec3::new(
                f64::from(g.origin_cell.0) * g.cell_size_m,
                0.0,
                f64::from(g.origin_cell.1) * g.cell_size_m,
            );
            u.info = [g.cells, g.origin_slot.0, g.origin_slot.1, 1];
            u.geom = [
                g.cell_size_m as f32,
                self.blocks_per_side as f32,
                state.time_s,
                state.rain.clamp(0.0, 1.0),
            ];
            u.origin = [origin.x as f32, 0.0, origin.z as f32, 0.0];
            u.cam = [
                (camera_m.x - origin.x) as f32,
                camera_m.y as f32,
                (camera_m.z - origin.z) as f32,
                0.0,
            ];
        } else {
            u.geom = [0.4, 0.0, state.time_s, state.rain.clamp(0.0, 1.0)];
        }
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
    }

    /// Rebuilds the max-level grid; call inside a compute pass before the lighting dispatch.
    pub(crate) fn dispatch_blocks(&self, pass: &mut wgpu::ComputePass<'_>) {
        if !self.enabled {
            return;
        }
        pass.set_pipeline(&self.build_pipeline);
        pass.set_bind_group(2, &self.build_bind, &[]);
        let groups = self.blocks_per_side.div_ceil(8);
        pass.dispatch_workgroups(groups, groups, 1);
        pass.set_pipeline(&self.build_pipeline_l2);
        let groups2 = groups.div_ceil(8);
        pass.dispatch_workgroups(groups2, groups2, 1);
    }
}

#[cfg(test)]
mod sediment_tests {
    use super::*;

    #[test]
    fn fine_sediment_scatters_far_more_than_sand() {
        // 1 mm of bulk sand (d = 0.4 mm) suspended in 0.5 m of water: a few 1/m.
        let sand = sediment_scatter_m_per_bu(4.0e-4, 0.4) * 1000.0 / 0.5;
        assert!((5.0..15.0).contains(&sand), "{sand}");
        // The same of clay (d = 1 um) is opaque mud.
        let clay = sediment_scatter_m_per_bu(1.0e-6, 0.32) * 1000.0 / 0.5;
        assert!(clay > 100.0 * sand);
        assert_eq!(sediment_scatter_m_per_bu(0.0, 0.3), 0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_size_and_blocks() {
        assert_eq!(std::mem::size_of::<WaterUniform>(), 64);
        assert_eq!(block_entries(115), 115 * 115 + 15 * 15 + 1);
        assert_eq!(blocks_per_side(920), 115);
        assert_eq!(blocks_per_side(9), 1);
        assert_eq!(blocks_per_side(10), 2);
    }
}
