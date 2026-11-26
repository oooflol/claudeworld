//! Volumetric smoke (and debug fields) from the atmosphere window: binds the GPU state of
//! `cw_sim_atmos` (amounts per species, energy, statics) on the shared device; nothing is copied
//! to the CPU. The renderer turns it into a density buffer and a map of the occupied blocks
//! (a rolling sweep, so the cost per frame is a fraction of the window), marches it at reduced
//! resolution and composites the result over the lit image before the temporal resolve. The
//! shaders name no species: every species slot has an extinction cross-section per micromole from
//! the gas data (zero for gases), and every aerosol with one is drawn.
//!
//! See `assets/shaders/smoke_common.wgsl` for the buffers and `docs/milestones/M5.md` (task D).

use bytemuck::{Pod, Zeroable};
use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::glam::IVec3;

/// Species slots of an atmosphere cell.
pub const SMOKE_SLOTS: usize = 8;
/// Cells along one side of a block of the occupancy map.
pub const BLOCK_CELLS: u32 = 4;
/// Default number of frames a full sweep over the window takes (a block is refreshed every this
/// many frames).
pub const DEFAULT_SWEEP_PHASES: u32 = 8;
/// March step in cells.
const STEP_CELLS: f32 = 0.75;
/// Workgroup size of the 1D passes (`smoke_grid.wgsl`, `smoke.wgsl`).
const GROUP_1D: u32 = 64;

/// Optical and thermal data of one species slot of the atmosphere.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SmokeSpecies {
    /// Extinction cross-section per micromole of the species in m2 (`k M` of the gas data):
    /// zero for a gas and for an aerosol that is invisible.
    pub extinction_m2_per_umol: f32,
    /// A gas counts in mole fractions; an aerosol does not.
    pub is_gas: bool,
    /// Molar heat capacity at constant volume in J/(mol K) (for the temperature overlay).
    pub cv_j_molk: f32,
}

/// What a debug overlay shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverlayKind {
    /// The mole fraction of one species.
    Fraction,
    /// The temperature of the gas in K.
    Temperature,
}

/// A debug field drawn in the 3D view instead of the smoke: the value is mapped to a colour ramp
/// and a translucency, both zero at `lo` (after subtracting from `reference` when `invert`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SmokeOverlay {
    /// The field.
    pub kind: OverlayKind,
    /// Species slot of [`OverlayKind::Fraction`].
    pub species_slot: u32,
    /// The ambient value of the field.
    pub reference: f32,
    /// Difference from `reference` at which the overlay starts to show (ramp 0).
    pub lo: f32,
    /// Difference at which the ramp is at its top.
    pub hi: f32,
    /// Show `reference - value` (a deficit) instead of `value - reference`.
    pub invert: bool,
}

/// The atmosphere window as the renderer needs it (mirror of `cw_sim_atmos::GridView`, which this
/// crate does not depend on). The buffers are bound as they are.
#[derive(Clone, Debug)]
pub struct SmokeGrid {
    /// Amounts per species, 8 `u32` (umol) per cell in slot order.
    pub moles: wgpu::Buffer,
    /// Gas energy, one `u32` (mJ) per cell.
    pub energy: wgpu::Buffer,
    /// Statics, two `u32` per cell; the low `gas_voxel_mask` bits of the first are the number of
    /// gas voxels of the cell.
    pub stat: wgpu::Buffer,
    /// Cells along x, y and z (multiples of 4, or the smoke is not drawn).
    pub dims: [u32; 3],
    /// Slot coordinates of local cell (0, 0, 0) (multiples of 4, or the smoke is not drawn).
    pub origin_slot: [u32; 3],
    /// Absolute cell coordinates of local cell (0, 0, 0).
    pub origin_cell: [i32; 3],
    /// Cell edge in metres (a whole number of voxels).
    pub cell_size_m: f64,
    /// Volume of one voxel in m3.
    pub voxel_volume_m3: f64,
    /// Mask of the gas voxel count in the first statics word.
    pub gas_voxel_mask: u32,
    /// Per species slot (at most [`SMOKE_SLOTS`]).
    pub species: Vec<SmokeSpecies>,
    /// Single scattering albedo of the smoke (share of the extinction that scatters).
    pub single_scattering_albedo: f32,
    /// A debug field instead of the smoke.
    pub overlay: Option<SmokeOverlay>,
}

impl SmokeGrid {
    /// Whether the window can be drawn: sizes and slot origin must be multiples of the block size.
    pub fn is_drawable(&self) -> bool {
        self.dims.iter().all(|&d| d > 0 && d % BLOCK_CELLS == 0)
            && self.origin_slot.iter().all(|&o| o % BLOCK_CELLS == 0)
            && self.species.len() <= SMOKE_SLOTS
    }
}

/// `struct SmokeParams` in `smoke_common.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct SmokeUniform {
    /// nx, ny, nz, mode (0 smoke, 1 fraction of a species, 2 temperature).
    pub dims: [u32; 4],
    /// Blocks along x, y, z, and their number.
    pub blocks: [u32; 4],
    /// Slot origin x, y, z, and the sweep phase of this frame.
    pub oslot: [u32; 4],
    /// Phases per full sweep, mask of the gas voxel count, overlay species, 0.
    pub sweep: [u32; 4],
    /// xyz: offset in voxels from frame to atmosphere units. w: volume of a voxel (m3).
    pub offset: [f32; 4],
    /// x: single scattering albedo. y: cell size (m). z: march step (cells). w: unused.
    pub optics: [f32; 4],
    /// Overlay: reference, low, high, 1 to subtract from the reference.
    pub ov: [f32; 4],
    /// Extinction cross-section per umol of the species slots 0..4 and 4..8.
    pub coef: [[f32; 4]; 2],
    /// 1 for a gas, 0 for an aerosol, per slot.
    pub gas: [[f32; 4]; 2],
    /// Molar heat capacity at constant volume per slot.
    pub cv: [[f32; 4]; 2],
}

fn blocks_of(dims: [u32; 3]) -> [u32; 3] {
    dims.map(|d| d.div_ceil(BLOCK_CELLS))
}

fn storage_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    read_only: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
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

fn buffer_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// Buffers derived from the bound window, rebuilt when its size changes.
struct Derived {
    dens: wgpu::Buffer,
    bl: wgpu::Buffer,
    occ: wgpu::Buffer,
    grid_bind: wgpu::BindGroup,
    view_bind: wgpu::BindGroup,
    dims: [u32; 3],
    moles: wgpu::Buffer,
    energy: wgpu::Buffer,
    stat: wgpu::Buffer,
}

/// Resources of the smoke passes.
pub(crate) struct SmokePass {
    uniform: wgpu::Buffer,
    grid_bgl: wgpu::BindGroupLayout,
    view_bgl: wgpu::BindGroupLayout,
    march_bgl: wgpu::BindGroupLayout,
    composite_bgl: wgpu::BindGroupLayout,
    sweep: wgpu::ComputePipeline,
    dilate: wgpu::ComputePipeline,
    light: wgpu::ComputePipeline,
    march: wgpu::ComputePipeline,
    composite: wgpu::ComputePipeline,
    derived: Option<Derived>,
    grid: Option<SmokeGrid>,
    /// Frames the passes have run (the sweep phase).
    frames: u32,
    /// The passes ran in the previous frame (the buffers hold current data).
    was_active: bool,
    warned: bool,
}

impl SmokePass {
    pub(crate) fn new(device: &wgpu::Device, scene_bgl: &wgpu::BindGroupLayout) -> Self {
        let c = wgpu::ShaderStages::COMPUTE;
        let grid_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smoke grid bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, c, true),
                storage_entry(2, c, true),
                storage_entry(3, c, true),
                storage_entry(4, c, false),
                storage_entry(5, c, false),
                storage_entry(6, c, false),
            ],
        });
        let view_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smoke view bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, c, true),
                storage_entry(2, c, false),
                storage_entry(3, c, true),
            ],
        });
        let march_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smoke march bgl"),
            entries: &[
                texture_entry(0),
                storage_texture_entry(1, crate::renderer::TARGET_FORMAT_SMOKE),
                storage_texture_entry(2, crate::renderer::TARGET_FORMAT_SMOKE_DEPTH),
            ],
        });
        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smoke composite bgl"),
            entries: &[
                texture_entry(0),
                texture_entry(1),
                texture_entry(2),
                texture_entry(3),
                storage_texture_entry(4, crate::renderer::TARGET_FORMAT_COLOR),
            ],
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smoke uniform"),
            size: std::mem::size_of::<SmokeUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let module = |label: &str, source: String| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        };
        let pipeline = |label: &str,
                        module: &wgpu::ShaderModule,
                        entry: &str,
                        groups: &[Option<&wgpu::BindGroupLayout>]| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: groups,
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let grid_module = module("smoke grid", crate::shaders::smoke_grid());
        let march_module = module("smoke march", crate::shaders::smoke());
        let composite_module = module("smoke composite", crate::shaders::smoke_composite());
        let grid_groups = [None, None, Some(&grid_bgl)];
        let sweep = pipeline("smoke sweep", &grid_module, "sweep", &grid_groups);
        let dilate = pipeline("smoke dilate", &grid_module, "dilate", &grid_groups);
        let light = pipeline(
            "smoke light",
            &march_module,
            "light",
            &[Some(scene_bgl), None, Some(&view_bgl)],
        );
        let march = pipeline(
            "smoke march",
            &march_module,
            "march",
            &[Some(scene_bgl), Some(&march_bgl), Some(&view_bgl)],
        );
        let composite = pipeline(
            "smoke composite",
            &composite_module,
            "composite",
            &[Some(scene_bgl), Some(&composite_bgl)],
        );
        Self {
            uniform,
            grid_bgl,
            view_bgl,
            march_bgl,
            composite_bgl,
            sweep,
            dilate,
            light,
            march,
            composite,
            derived: None,
            grid: None,
            frames: 0,
            was_active: false,
            warned: false,
        }
    }

    pub(crate) fn march_layout(&self) -> &wgpu::BindGroupLayout {
        &self.march_bgl
    }

    pub(crate) fn composite_layout(&self) -> &wgpu::BindGroupLayout {
        &self.composite_bgl
    }

    /// Binds the window (or none). The derived buffers are rebuilt when the window changes size
    /// or its buffers are replaced.
    pub(crate) fn set_grid(&mut self, device: &wgpu::Device, grid: Option<SmokeGrid>) {
        let Some(grid) = grid else {
            self.grid = None;
            return;
        };
        if !grid.is_drawable() {
            if !self.warned {
                tracing::warn!(
                    dims = ?grid.dims,
                    origin_slot = ?grid.origin_slot,
                    "the atmosphere window is not made of blocks of 4 cells: no smoke is drawn"
                );
                self.warned = true;
            }
            self.grid = None;
            return;
        }
        let same = self.derived.as_ref().is_some_and(|d| {
            d.dims == grid.dims
                && d.moles == grid.moles
                && d.energy == grid.energy
                && d.stat == grid.stat
        });
        if !same {
            let cells: u64 = grid.dims.iter().map(|&d| u64::from(d)).product();
            let blocks: u64 = blocks_of(grid.dims).iter().map(|&b| u64::from(b)).product();
            let make = |label: &str, size: u64| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: size.max(16),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            };
            let dens = make("smoke density", cells * 4);
            let bl = make("smoke block lights", blocks * 8);
            let occ = make("smoke occupancy", blocks * 8);
            let grid_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("smoke grid bind"),
                layout: &self.grid_bgl,
                entries: &[
                    buffer_entry(0, &self.uniform),
                    buffer_entry(1, &grid.moles),
                    buffer_entry(2, &grid.energy),
                    buffer_entry(3, &grid.stat),
                    buffer_entry(4, &dens),
                    buffer_entry(5, &bl),
                    buffer_entry(6, &occ),
                ],
            });
            let view_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("smoke view bind"),
                layout: &self.view_bgl,
                entries: &[
                    buffer_entry(0, &self.uniform),
                    buffer_entry(1, &dens),
                    buffer_entry(2, &bl),
                    buffer_entry(3, &occ),
                ],
            });
            self.derived = Some(Derived {
                dens,
                bl,
                occ,
                grid_bind,
                view_bind,
                dims: grid.dims,
                moles: grid.moles.clone(),
                energy: grid.energy.clone(),
                stat: grid.stat.clone(),
            });
            self.was_active = false;
        }
        self.grid = Some(grid);
    }

    /// Whether the passes run this frame.
    pub(crate) fn wanted(&self, enabled: bool) -> bool {
        enabled && self.grid.is_some() && self.derived.is_some()
    }

    /// Writes the uniform and, when the passes start after a pause, clears the derived buffers
    /// (they hold what the window held when the smoke was last drawn). Call before recording.
    pub(crate) fn prepare(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        origin_chunk: IVec3,
        sweep_phases: u32,
    ) {
        let (Some(grid), Some(d)) = (&self.grid, &self.derived) else {
            return;
        };
        if !self.was_active {
            encoder.clear_buffer(&d.dens, 0, None);
            encoder.clear_buffer(&d.bl, 0, None);
            encoder.clear_buffer(&d.occ, 0, None);
        }
        let phases = sweep_phases.clamp(1, 64);
        let blocks = blocks_of(grid.dims);
        let cell_voxels = (grid.cell_size_m / f64::from(VOXEL_SIZE_M)).round() as i64;
        let offset = [0, 1, 2].map(|a| {
            let chunk = origin_chunk[a];
            (i64::from(grid.origin_cell[a]) * cell_voxels
                - i64::from(chunk) * i64::from(CHUNK_SIZE)) as f32
        });
        let mut u = SmokeUniform {
            dims: [grid.dims[0], grid.dims[1], grid.dims[2], 0],
            blocks: [
                blocks[0],
                blocks[1],
                blocks[2],
                blocks[0] * blocks[1] * blocks[2],
            ],
            oslot: [
                grid.origin_slot[0],
                grid.origin_slot[1],
                grid.origin_slot[2],
                self.frames % phases,
            ],
            sweep: [phases, grid.gas_voxel_mask, 0, 0],
            offset: [offset[0], offset[1], offset[2], grid.voxel_volume_m3 as f32],
            optics: [
                grid.single_scattering_albedo.clamp(0.0, 1.0),
                grid.cell_size_m as f32,
                STEP_CELLS,
                0.0,
            ],
            ..SmokeUniform::default()
        };
        for (i, s) in grid.species.iter().enumerate().take(SMOKE_SLOTS) {
            u.coef[i / 4][i % 4] = s.extinction_m2_per_umol.max(0.0);
            u.gas[i / 4][i % 4] = f32::from(u8::from(s.is_gas));
            u.cv[i / 4][i % 4] = s.cv_j_molk.max(0.0);
        }
        if let Some(o) = grid.overlay {
            u.dims[3] = match o.kind {
                OverlayKind::Fraction => 1,
                OverlayKind::Temperature => 2,
            };
            u.sweep[2] = o.species_slot;
            u.ov = [o.reference, o.lo, o.hi, f32::from(u8::from(o.invert))];
        }
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        self.frames = self.frames.wrapping_add(1);
        self.was_active = true;
    }

    /// Marks the passes as not run this frame (the buffers go stale).
    pub(crate) fn skipped(&mut self) {
        self.was_active = false;
    }

    /// Records the sweep, the sun visibility of the occupied blocks and the march into `pass`.
    pub(crate) fn record_march(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        scene_bind: &wgpu::BindGroup,
        march_bind: &wgpu::BindGroup,
        internal: (u32, u32),
        sweep_phases: u32,
    ) {
        let (Some(grid), Some(d)) = (&self.grid, &self.derived) else {
            return;
        };
        let phases = sweep_phases.clamp(1, 64);
        let b = blocks_of(grid.dims);
        let total = b[0] * b[1] * b[2];
        let per_phase = total.div_ceil(phases);
        pass.set_bind_group(2, &d.grid_bind, &[]);
        pass.set_pipeline(&self.sweep);
        pass.dispatch_workgroups(per_phase, 1, 1);
        if grid.overlay.is_none() {
            // The sun visibility of the blocks the sweep just found occupied.
            pass.set_bind_group(0, scene_bind, &[]);
            pass.set_bind_group(2, &d.view_bind, &[]);
            pass.set_pipeline(&self.light);
            pass.dispatch_workgroups(per_phase.div_ceil(GROUP_1D), 1, 1);
            pass.set_bind_group(2, &d.grid_bind, &[]);
        }
        pass.set_pipeline(&self.dilate);
        pass.dispatch_workgroups(total.div_ceil(GROUP_1D), 1, 1);
        pass.set_bind_group(0, scene_bind, &[]);
        pass.set_bind_group(2, &d.view_bind, &[]);
        pass.set_pipeline(&self.march);
        pass.set_bind_group(1, march_bind, &[]);
        pass.dispatch_workgroups(
            internal.0.div_ceil(2).div_ceil(8),
            internal.1.div_ceil(2).div_ceil(8),
            1,
        );
    }

    /// Records the composite over the lit image into `pass`.
    pub(crate) fn record_composite(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        scene_bind: &wgpu::BindGroup,
        composite_bind: &wgpu::BindGroup,
        internal: (u32, u32),
    ) {
        pass.set_pipeline(&self.composite);
        pass.set_bind_group(0, scene_bind, &[]);
        pass.set_bind_group(1, composite_bind, &[]);
        pass.dispatch_workgroups(internal.0.div_ceil(8), internal.1.div_ceil(8), 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_size() {
        assert_eq!(std::mem::size_of::<SmokeUniform>(), 16 * 13);
    }

    #[test]
    fn blocks_round_up() {
        assert_eq!(blocks_of([160, 120, 160]), [40, 30, 40]);
        assert_eq!(blocks_of([5, 4, 1]), [2, 1, 1]);
    }
}
