//! The GPU side of the hydro window: buffers, pipelines and the per-tick command stream.
//!
//! All state is integer (see `assets/shaders/hydro.wgsl` and ADR 0003). The CPU talks to it in
//! three ways, all in submission order so results never depend on timing:
//! - [`HydroGpu::apply_updates`]: cell records (ground, soil, water) scattered into the grid, and
//!   the depth / soil water they overwrite gathered for a later readback,
//! - [`HydroGpu::step`] + [`HydroGpu::finish`]: one tick of sources, substeps and statistics; the
//!   results are read back by `finish`, which the caller calls one tick later,
//! - [`HydroGpu::snapshot`]: a blocking full copy of the state (tests, hashing, debugging).

use crate::config::ConfigError;
use crate::sediment::{MAX_CHANNELS, SedimentParams};
use bytemuck::{Pod, Zeroable};
use cw_gpu::{AfterSubmit, LastSubmission, SimSubmitQueue};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

const SHADER: &str = include_str!("../../../assets/shaders/hydro.wgsl");
const SEDIMENT_SHADER: &str = include_str!("../../../assets/shaders/hydro_sediment.wgsl");
/// Timestamp queries: five pass pairs of the water kernels, the first advection of sediment and
/// the erosion pass (0 to 13), then the ends of the tick's first two command buffers and the
/// begin of its third ([`Q_CB1_END`], [`Q_CB2_END`], [`Q_CB3_BEGIN`]).
const TIMESTAMP_QUERIES: u32 = 17;
/// Bytes of the resolved timestamps (queries are 8 bytes each).
const TIMESTAMP_BYTES: u64 = TIMESTAMP_QUERIES as u64 * 8;
/// End of the tick's first command buffer (the lateral seepage apply pass).
const Q_CB1_END: u32 = 14;
/// End of the tick's second command buffer (the last substep's apply pass, if not the first).
const Q_CB2_END: u32 = 15;
/// Begin of the tick's third command buffer (the sediment face pass, if sediment is on).
const Q_CB3_BEGIN: u32 = 16;
/// GPU time estimate of each of the tick's command buffers before the first measurement (ms).
const DEFAULT_CB_EST_MS: f32 = 1.0;
/// Bytes of the sediment border counters: low and high 16 bits of what left and of what was fed
/// in, per channel.
const BORDER_BYTES: u64 = (MAX_CHANNELS * 16) as u64;

/// Most cells one [`HydroGpu::read_cells`] call returns.
pub const MAX_READ_CELLS: usize = 4096;
/// Threads per workgroup side of the 2D kernels.
const GROUP_DIM: u32 = 16;
/// Lanes per workgroup in the partial-sum buffers.
const LANES: usize = 10;
/// Words per cell update record.
const UPDATE_WORDS: usize = 12;
/// Minimap block size in cells.
pub const MINIMAP_BLOCK: u32 = 4;

/// Errors of the hydro GPU layer.
#[derive(Debug, thiserror::Error)]
pub enum HydroError {
    /// Invalid configuration.
    #[error(transparent)]
    Config(#[from] ConfigError),
    /// A buffer readback failed.
    #[error("GPU readback failed: {0}")]
    Readback(String),
}

/// A record of the CPU -> GPU cell update list (12 words, layout shared with the shader).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CellUpdate {
    /// Slot of the cell in the toroidal grid (`z * n + x`).
    pub slot: u32,
    /// `UPDATE_INIT` and / or `UPDATE_STATIC`, or `UPDATE_ROOTS` alone.
    pub mode: u32,
    /// Ground height in um (with `UPDATE_STATIC`).
    pub ground_um: i32,
    /// Water depth in HU (with `UPDATE_INIT`).
    pub depth_hu: i32,
    /// Soil water in HU (with `UPDATE_INIT`).
    pub soil_w_hu: u32,
    /// Soil capacity in HU (with `UPDATE_STATIC`).
    pub soil_cap_hu: u32,
    /// Surface saturated conductivity in um/s as `f32` bits (with `UPDATE_STATIC`).
    pub ks_bits: u32,
    /// Conductivity below the soil store in um/s as `f32` bits (with `UPDATE_STATIC`).
    pub kb_bits: u32,
    /// Cell flags (with `UPDATE_STATIC`, or the root bits with `ROOTS`); bit 0 = blocked.
    pub flags: u32,
    /// Water added to the depth in HU, always applied (inflow, promotion of new water).
    pub add_depth_hu: i32,
    /// With `FLUX`: `f32` bits of `qx` and `qz` in m^2/s; otherwise padding.
    pub pad: [u32; 2],
}

impl CellUpdate {
    /// Set depth, soil water and clear the fluxes.
    pub const INIT: u32 = 1;
    /// Set ground, soil parameters and flags.
    pub const STATIC: u32 = 2;
    /// Set the face discharges `qx`, `qz` to the `f32` bits in `pad` (tests, scripted scenes).
    pub const FLUX: u32 = 4;
    /// Set only the root cohesion bits (bits 1..8, see `sediment::root_flag_bits`) of the flags;
    /// nothing else of the cell changes and its tile is not woken. Used alone, not with the
    /// other modes.
    pub const ROOTS: u32 = 8;
    /// Flag bit: the cell is inactive (its chunks are not loaded).
    pub const FLAG_BLOCKED: u32 = 1;
}

const _: () = assert!(std::mem::size_of::<CellUpdate>() == UPDATE_WORDS * 4);

/// Uniform block shared by all kernels (112 bytes, layout shared with the shaders).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuParams {
    n: u32,
    origin_x: u32,
    origin_z: u32,
    tick: u32,
    dt: f32,
    tick_dt: f32,
    manning_n: f32,
    gravity: f32,
    cell_len_m: f32,
    q_to_w: f32,
    hu_m3: f32,
    h_min_um: i32,
    rain_um: f32,
    evap_um: f32,
    seed: u32,
    n_updates: u32,
    gather_base: u32,
    mode: u32,
    minimap_dim: u32,
    force_active: u32,
    wave_cap_m: f32,
    tiles: u32,
    sed_on: u32,
    sed_ch: u32,
    sed_cur: u32,
    field_off_x: u32,
    field_off_z: u32,
    field_stride: u32,
}

/// Inputs of one tick.
#[derive(Clone, Debug)]
pub struct TickInput {
    /// Tick number (seeds the dither hash).
    pub tick: u32,
    /// World seed bits (seeds the dither hash).
    pub seed: u32,
    /// Slot of local cell (0, 0).
    pub origin: (u32, u32),
    /// Substeps of the tick (>= 1).
    pub substeps: u32,
    /// Tick length in seconds.
    pub tick_dt_s: f32,
    /// Expected rain depth in um per tick.
    pub rain_um: f32,
    /// Expected evaporation in um per tick.
    pub evap_um: f32,
    /// Manning roughness in s/m^(1/3).
    pub manning_n: f32,
    /// Minimum flow depth in um.
    pub min_flow_depth_um: i32,
    /// Render the minimap this tick (0 depth, 1 speed, 2 moisture, 3 ground).
    pub minimap_mode: Option<u32>,
    /// Run the pipe passes on every tile (after cells were written; otherwise only tiles with
    /// water and their neighbours run).
    pub all_tiles_active: bool,
    /// Depth in metres above which the pressure term does not grow (limits the wave speed of
    /// deep water, see the ADR).
    pub wave_depth_cap_m: f32,
}

/// Sums over the grid at the end of a tick.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GridTotals {
    /// Surface water in HU.
    pub surface_hu: u64,
    /// Soil water in HU.
    pub soil_hu: u64,
    /// Cells with water.
    pub wet_cells: u64,
    /// Deepest water in um.
    pub max_depth_um: u32,
    /// Fastest flow in mm/s (discharge over depth, only faces with at least 2 cm of flow depth
    /// count; at most 60 m/s).
    pub max_speed_mm_s: u32,
    /// Fastest wave signal in mm/s among the cells that move (surface differences above the
    /// rest threshold, or momentum; the border rule does not count): `sqrt(g min(h, cap))` plus
    /// 1.25 times the flow speed, the speed the time step condition is written for.
    pub max_wave_mm_s: u32,
    /// Cells with negative depth (must always be 0).
    pub negative_cells: u64,
}

/// Water added and removed by the sources of one tick, in HU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SourceCounters {
    /// Rain.
    pub rain_hu: u64,
    /// Evaporation.
    pub evaporated_hu: u64,
    /// Water the plants took from the soil store (only with a source field that asks for it).
    pub transpired_hu: u64,
    /// Drainage from the soil store to the groundwater sink.
    pub drained_hu: u64,
    /// Infiltration from the surface into the soil (internal transfer).
    pub infiltrated_hu: u64,
    /// Free outflow through the window border (all substeps).
    pub boundary_out_hu: u64,
}

/// What `finish` reads back for a tick.
#[derive(Clone, Debug, Default)]
pub struct TickOutput {
    /// Totals at the end of the tick.
    pub totals: GridTotals,
    /// Flows of the tick.
    pub counters: SourceCounters,
    /// GPU time of the tick's compute passes in milliseconds (needs timestamp queries).
    pub gpu_ms: Option<f32>,
    /// GPU time in milliseconds of: sources, activity, the first substep's pipe pass (proposals
    /// and limit), its apply pass, the statistics pass, and 0 (needs timestamp queries).
    pub pass_ms: Option<[f32; 6]>,
    /// GPU time in milliseconds of the first advection of sediment and of the erosion pass
    /// (needs timestamp queries and sediment).
    pub sediment_ms: Option<[f32; 2]>,
    /// Sediment results of the tick (with sediment enabled).
    pub sediment: Option<SedimentTick>,
    /// Soil saturation 0..=255 per slot, if [`HydroGpu::request_moisture`] was called before
    /// the tick.
    pub moisture: Option<Vec<u8>>,
    /// Elevation of the surface water in um per slot with [`crate::moisture::NO_SURFACE_WATER`]
    /// for cells that are not submerged, delivered with `moisture`.
    pub water_surface_um: Option<Vec<i32>>,
    /// With a source field (see [`HydroGpu::set_source_field`]): rain, evaporation and
    /// transpiration of the tick per 16 x 16 tile of local cells in HU, `[rain, evaporated,
    /// transpired]`, row-major with `tiles_per_side` tiles per row. Empty otherwise.
    pub tile_sources: Vec<[u32; 3]>,
    /// Tiles per side of the window.
    pub tiles_per_side: u32,
    /// One flag per 16 x 16 tile of local cells (row-major, `tiles_per_side` per row): `true`
    /// when the tile's surface water sum (`surface_hu`) is non-zero at the end of the tick.
    pub tile_has_surface: Vec<bool>,
    /// `(slot, depth_hu)` for the cells requested via [`HydroGpu::set_watch_slots`], read back
    /// in the same submission as `step` with no extra GPU wait.
    pub watched_depths: Vec<(u32, i32)>,
}

/// Whole voxels of bed change that a cell reached in a tick (see `hydro_sediment.wgsl`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BedCommit {
    /// Local cell coordinates in the window.
    pub local: (u32, u32),
    /// One signed nibble per channel: positive = voxels to deposit, negative = to remove.
    pub nibbles: u32,
}

impl BedCommit {
    /// Voxels of channel `channel` to add (positive) or remove (negative).
    pub fn voxels(&self, channel: usize) -> i32 {
        let v = ((self.nibbles >> (4 * channel)) & 15) as i32;
        if v >= 8 { v - 16 } else { v }
    }
}

/// Sediment results of one tick.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SedimentTick {
    /// Suspended sediment that left through the window border, per channel, in BU.
    pub border_out_bu: [u64; MAX_CHANNELS],
    /// Suspended sediment fed in at the margin of the window where water flows in (the
    /// equilibrium load of the river), per channel, in BU.
    pub border_in_bu: [u64; MAX_CHANNELS],
    /// Cells that reached whole voxels of bed change, in tile order (deterministic).
    pub commits: Vec<BedCommit>,
}

/// Sediment and pending bed that a batch of `INIT` records overwrote, per channel, in BU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SedimentExit {
    /// Suspended sediment.
    pub suspended_bu: u64,
    /// Pending bed change (positive = deposited, negative = eroded).
    pub pending_bu: i64,
}

/// A copy of the sediment state of the grid, per slot and channel.
#[derive(Clone, Debug, Default)]
pub struct SedimentSnapshot {
    /// Suspended sediment in BU, `slot * 8 + channel`.
    pub suspended_bu: Vec<u32>,
    /// Pending bed change in BU, `slot * 8 + channel`.
    pub pending_bu: Vec<i32>,
}

impl SedimentSnapshot {
    /// Totals per channel: suspended and pending.
    pub fn totals(&self) -> ([u64; MAX_CHANNELS], [i64; MAX_CHANNELS]) {
        let mut s = [0u64; MAX_CHANNELS];
        let mut p = [0i64; MAX_CHANNELS];
        for (i, &v) in self.suspended_bu.iter().enumerate() {
            s[i % MAX_CHANNELS] += u64::from(v);
        }
        for (i, &v) in self.pending_bu.iter().enumerate() {
            p[i % MAX_CHANNELS] += i64::from(v);
        }
        (s, p)
    }

    /// FNV-style hash of the state.
    pub fn hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for (&a, &b) in self.suspended_bu.iter().zip(&self.pending_bu) {
            for v in [a, b as u32] {
                h ^= u64::from(v);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }
}

/// A full copy of the grid state.
#[derive(Clone, Debug, Default)]
pub struct GridSnapshot {
    /// Ground height per slot in um.
    pub ground_um: Vec<i32>,
    /// Water depth per slot in HU.
    pub depth_hu: Vec<i32>,
    /// `[qx bits, qz bits, vx, vz]` per slot.
    pub flux: Vec<[i32; 4]>,
    /// Soil water per slot in HU.
    pub soil_w_hu: Vec<u32>,
    /// Soil parameters per slot: capacity, K_s bits, K_b bits, flags.
    pub soil_params: Vec<[u32; 4]>,
}

impl GridSnapshot {
    /// FNV-style hash of the state that matters for the dynamics (ground, depth, fluxes, soil).
    pub fn hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |v: u32| {
            h ^= u64::from(v);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        for i in 0..self.depth_hu.len() {
            mix(self.ground_um[i] as u32);
            mix(self.depth_hu[i] as u32);
            for q in self.flux[i] {
                mix(q as u32);
            }
            mix(self.soil_w_hu[i]);
        }
        h
    }
}

/// Handles to the grid buffers for renderers sharing the device (task B). The grid is toroidal:
/// cell `(x, z)` of the window (local coordinates `0..cells`) lives at slot
/// `((z + origin.1) % cells) * cells + (x + origin.0) % cells`.
#[derive(Clone, Debug)]
pub struct GridBuffers {
    /// `array<vec2<i32>>` per slot: ground height in um, water depth in HU (um of depth).
    pub ground_depth: wgpu::Buffer,
    /// `array<vec4<i32>>` per slot: the discharges per unit width `qx, qz` (`f32` bits, m^2/s,
    /// positive towards +x / +z) of the east and south faces of the cell, then the volumes (HU)
    /// moved across them in the last substep.
    pub flux: wgpu::Buffer,
    /// `array<u32>` per slot: soil water in HU.
    pub soil_water: wgpu::Buffer,
    /// `array<vec4<u32>>` per slot: soil capacity (HU), K_s bits, K_b bits, flags.
    pub soil_params: wgpu::Buffer,
    /// The sediment state (both halves of the suspended sediment, then the pending bed; see
    /// `hydro_sediment.wgsl`) and the number of channels, when sediment is enabled. Renderers
    /// read it only.
    pub sediment: Option<(wgpu::Buffer, u32)>,
    /// Cells per side.
    pub cells: u32,
}

struct Buffers {
    gd: wgpu::Buffer,
    flux: wgpu::Buffer,
    soilw: wgpu::Buffer,
    soilp: wgpu::Buffer,
    edge_acc: wgpu::Buffer,
    partials_stats: wgpu::Buffer,
    partials_src: wgpu::Buffer,
    updates: wgpu::Buffer,
    gathered: wgpu::Buffer,
    minimap: wgpu::Buffer,
    outv: wgpu::Buffer,
    prop: wgpu::Buffer,
    tile_state: wgpu::Buffer,
    cflags: wgpu::Buffer,
    seepv: wgpu::Buffer,
    field: wgpu::Buffer,
}

/// One raised cell whose surface water is displaced on the GPU (5 `u32` words in `updates`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DisplaceRecord {
    /// Grid slot of the raised cell.
    pub slot: u32,
    /// Window-local x coordinate of the raised cell.
    pub lx: u32,
    /// Window-local z coordinate of the raised cell.
    pub lz: u32,
    /// Ground elevation in um before the raise.
    pub old_ground_um: i32,
    /// Rise in um (`new_ground_um - old_ground_um > 0`).
    pub rise_um: i32,
}

struct Pipelines {
    gather: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
    displace: wgpu::ComputePipeline,
    sources: wgpu::ComputePipeline,
    seep_prop: wgpu::ComputePipeline,
    seep_apply: wgpu::ComputePipeline,
    pipe: wgpu::ComputePipeline,
    apply: wgpu::ComputePipeline,
    stats: wgpu::ComputePipeline,
    activity: wgpu::ComputePipeline,
    minimap: wgpu::ComputePipeline,
}

struct Binds {
    gather: wgpu::BindGroup,
    scatter: wgpu::BindGroup,
    displace: wgpu::BindGroup,
    sources: wgpu::BindGroup,
    seep_prop: wgpu::BindGroup,
    seep_apply: wgpu::BindGroup,
    pipe: wgpu::BindGroup,
    apply: wgpu::BindGroup,
    stats: wgpu::BindGroup,
    activity: wgpu::BindGroup,
    minimap: wgpu::BindGroup,
}

struct Timer {
    query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    period_ns: f32,
}

/// Buffers, pipelines and bind groups of the sediment kernels (created by
/// [`HydroGpu::enable_sediment`]).
struct Sediment {
    channels: u32,
    /// Both halves of S and the pending bed (see `hydro_sediment.wgsl`).
    sed: wgpu::Buffer,
    _tab: wgpu::Buffer,
    border: wgpu::Buffer,
    commit: wgpu::Buffer,
    exit: wgpu::Buffer,
    exit_staging: wgpu::Buffer,
    staging: wgpu::Buffer,
    /// Same as `params_tick` but with the other half of S as the one that holds the truth.
    params_flip: wgpu::Buffer,
    advect: [wgpu::BindGroup; 2],
    erode: [wgpu::BindGroup; 2],
    face: [wgpu::BindGroup; 2],
    face_pipe: wgpu::ComputePipeline,
    gather: wgpu::BindGroup,
    scatter: wgpu::BindGroup,
    advect_pipe: wgpu::ComputePipeline,
    erode_pipe: wgpu::ComputePipeline,
    gather_pipe: wgpu::ComputePipeline,
    scatter_pipe: wgpu::ComputePipeline,
    sat_pipe: wgpu::ComputePipeline,
    sat_bind: wgpu::BindGroup,
    sat8: wgpu::Buffer,
    /// Bytes of `sat8` that are copied out.
    sat_bytes: u64,
    sat_staging: wgpu::Buffer,
    sat_state: Arc<AtomicU8>,
    /// Half of `sed` that holds the truth between ticks.
    cur: u32,
    /// Set by `request_moisture`, consumed by the next `step`.
    want_moisture: bool,
}

const MM_IDLE: u8 = 0;
const MM_MAPPING: u8 = 1;
const MM_READY: u8 = 2;

/// A tick that was submitted and whose results are read by [`HydroGpu::finish`].
#[derive(Debug)]
pub struct PendingTick {
    mapped: Arc<AtomicU8>,
    has_timer: bool,
    substeps: u32,
    sed: Option<Arc<AtomicU8>>,
    moisture: Option<Arc<AtomicU8>>,
    watch: Option<(Arc<AtomicU8>, Vec<u32>)>,
}

/// The hydro grid on the GPU.
pub struct HydroGpu {
    /// Last submission of hydro work (what `wait_for` waits for).
    last_submission: LastSubmission,
    /// Where the tick's command buffers go (immediate unless the application defers them).
    submit: SimSubmitQueue,
    /// GPU time of each of the tick's three command buffers as last measured (ms).
    cb_est_ms: [f32; 3],
    /// Wall time spent waiting in `wait_for` since the last `finish` reported it.
    waited: std::cell::Cell<std::time::Duration>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    n: u32,
    groups: u32,
    buf: Buffers,
    pipes: Pipelines,
    binds: Binds,
    params_tick: wgpu::Buffer,
    params_upd: wgpu::Buffer,
    timer: Option<Timer>,
    readback: wgpu::Buffer,
    gather_staging: wgpu::Buffer,
    /// Staging for [`HydroGpu::read_cells`] and piggybacked watch-slot readbacks.
    cell_staging: wgpu::Buffer,
    /// Slots whose depths `step` copies into `cell_staging` at the end of each tick.
    watch_slots: Vec<u32>,
    minimap_staging: wgpu::Buffer,
    minimap_state: Arc<AtomicU8>,
    minimap_dim: u32,
    gathered_cursor: usize,
    /// Slot of local cell (0, 0) as of the last tick (tiles are woken in local coordinates).
    origin: (u32, u32),
    /// Maximum records of one update batch.
    update_capacity: usize,
    sed: Option<Sediment>,
    /// The source field in use: cells of the window origin past the first block (x, z) and
    /// blocks per row.
    field: Option<(u32, u32, u32)>,
}

/// Maps `slice` for reading; `state` turns `MM_READY` (or `MM_IDLE` on failure) when done.
fn map_into(slice: wgpu::BufferSlice<'_>, state: Arc<AtomicU8>) {
    slice.map_async(wgpu::MapMode::Read, move |r| {
        state.store(
            if r.is_ok() { MM_READY } else { MM_IDLE },
            Ordering::Release,
        );
    });
}

fn storage(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn uniform(device: &wgpu::Device, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: std::mem::size_of::<GpuParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn staging(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    entry: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: None,
        module,
        entry_point: Some(entry),
        // The kernels write their workgroup memory before reading it; the default zeroing is done
        // by a single thread per workgroup and costs more than the sources pass itself.
        compilation_options: wgpu::PipelineCompilationOptions {
            zero_initialize_workgroup_memory: false,
            ..wgpu::PipelineCompilationOptions::default()
        },
        cache: None,
    })
}

fn bind(
    device: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    entries: &[(u32, &wgpu::Buffer)],
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = entries
        .iter()
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("hydro bind group"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

impl HydroGpu {
    /// Creates the grid for `cells` x `cells` cells (a multiple of 8) on a shared device.
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, cells: u32) -> Self {
        let n = cells;
        let n2 = u64::from(n) * u64::from(n);
        let groups = n.div_ceil(GROUP_DIM);
        let workgroups = u64::from(groups) * u64::from(groups);
        let minimap_dim = n.div_ceil(MINIMAP_BLOCK);
        let update_capacity = (n2 as usize).min(32_768);

        let buf = Buffers {
            gd: storage(&device, "hydro ground+depth", n2 * 8),
            flux: storage(&device, "hydro flux", n2 * 16),
            soilw: storage(&device, "hydro soil water", n2 * 4),
            soilp: storage(&device, "hydro soil params", n2 * 16),
            edge_acc: storage(&device, "hydro boundary outflow", u64::from(n) * 16),
            partials_stats: storage(
                &device,
                "hydro stats partials",
                workgroups * (LANES as u64) * 4,
            ),
            partials_src: storage(
                &device,
                "hydro source partials",
                workgroups * (LANES as u64) * 4,
            ),
            updates: storage(
                &device,
                "hydro updates",
                (update_capacity * UPDATE_WORDS * 4) as u64,
            ),
            gathered: storage(&device, "hydro gathered", n2 * 8),
            minimap: storage(
                &device,
                "hydro minimap",
                u64::from(minimap_dim) * u64::from(minimap_dim) * 4,
            ),
            outv: storage(&device, "hydro limited outflow", n2 * 16),
            prop: storage(&device, "hydro proposed fluxes", n2 * 16),
            // second half: commit counts of the sediment pass per tile
            tile_state: storage(&device, "hydro tile state", workgroups * 8),
            cflags: storage(&device, "hydro cell flags", n2 * 4),
            seepv: storage(&device, "hydro lateral seepage", n2 * 16),
            field: storage(
                &device,
                "hydro source field",
                u64::from(n / 32 + 2) * u64::from(n / 32 + 2) * 16,
            ),
        };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hydro"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipes = Pipelines {
            gather: pipeline(&device, &module, "gather"),
            scatter: pipeline(&device, &module, "scatter"),
            displace: pipeline(&device, &module, "displace"),
            sources: pipeline(&device, &module, "sources"),
            seep_prop: pipeline(&device, &module, "seep_prop"),
            seep_apply: pipeline(&device, &module, "seep_apply"),
            pipe: pipeline(&device, &module, "pipe_pass"),
            apply: pipeline(&device, &module, "apply_pass"),
            stats: pipeline(&device, &module, "stats"),
            activity: pipeline(&device, &module, "activity"),
            minimap: pipeline(&device, &module, "minimap_pass"),
        };
        let params_tick = uniform(&device, "hydro params (tick)");
        let params_upd = uniform(&device, "hydro params (updates)");
        let binds = Binds {
            gather: bind(
                &device,
                &pipes.gather,
                &[
                    (0, &params_upd),
                    (1, &buf.gd),
                    (3, &buf.soilw),
                    (8, &buf.updates),
                    (9, &buf.gathered),
                ],
            ),
            scatter: bind(
                &device,
                &pipes.scatter,
                &[
                    (0, &params_upd),
                    (1, &buf.gd),
                    (2, &buf.flux),
                    (3, &buf.soilw),
                    (4, &buf.soilp),
                    (8, &buf.updates),
                    (13, &buf.tile_state),
                    (14, &buf.cflags),
                ],
            ),
            displace: bind(
                &device,
                &pipes.displace,
                &[
                    (0, &params_upd),
                    (1, &buf.gd),
                    (8, &buf.updates),
                    (13, &buf.tile_state),
                    (14, &buf.cflags),
                ],
            ),
            sources: bind(
                &device,
                &pipes.sources,
                &[
                    (0, &params_tick),
                    (1, &buf.gd),
                    (3, &buf.soilw),
                    (4, &buf.soilp),
                    (7, &buf.partials_src),
                    (13, &buf.tile_state),
                    (16, &buf.field),
                ],
            ),
            seep_prop: bind(
                &device,
                &pipes.seep_prop,
                &[
                    (0, &params_tick),
                    (1, &buf.gd),
                    (3, &buf.soilw),
                    (4, &buf.soilp),
                    (13, &buf.tile_state),
                    (14, &buf.cflags),
                    (15, &buf.seepv),
                ],
            ),
            seep_apply: bind(
                &device,
                &pipes.seep_apply,
                &[
                    (0, &params_tick),
                    (1, &buf.gd),
                    (3, &buf.soilw),
                    (13, &buf.tile_state),
                    (15, &buf.seepv),
                ],
            ),
            pipe: bind(
                &device,
                &pipes.pipe,
                &[
                    (0, &params_tick),
                    (1, &buf.gd),
                    (2, &buf.flux),
                    (11, &buf.outv),
                    (12, &buf.prop),
                    (13, &buf.tile_state),
                    (14, &buf.cflags),
                ],
            ),
            apply: bind(
                &device,
                &pipes.apply,
                &[
                    (0, &params_tick),
                    (1, &buf.gd),
                    (2, &buf.flux),
                    (6, &buf.edge_acc),
                    (11, &buf.outv),
                    (12, &buf.prop),
                    (13, &buf.tile_state),
                ],
            ),
            stats: bind(
                &device,
                &pipes.stats,
                &[
                    (0, &params_tick),
                    (1, &buf.gd),
                    (2, &buf.flux),
                    (3, &buf.soilw),
                    (7, &buf.partials_stats),
                    (13, &buf.tile_state),
                    (14, &buf.cflags),
                ],
            ),
            activity: bind(
                &device,
                &pipes.activity,
                &[
                    (0, &params_tick),
                    (2, &buf.flux),
                    (7, &buf.partials_stats),
                    (11, &buf.outv),
                    (12, &buf.prop),
                    (13, &buf.tile_state),
                ],
            ),
            minimap: bind(
                &device,
                &pipes.minimap,
                &[
                    (0, &params_tick),
                    (1, &buf.gd),
                    (2, &buf.flux),
                    (3, &buf.soilw),
                    (4, &buf.soilp),
                    (10, &buf.minimap),
                ],
            ),
        };
        // A window that was never filled has only blocked cells.
        {
            let init = pipeline(&device, &module, "init_blocked");
            let bg = bind(
                &device,
                &init,
                &[(0, &params_tick), (4, &buf.soilp), (14, &buf.cflags)],
            );
            queue.write_buffer(
                &params_tick,
                0,
                bytemuck::bytes_of(&GpuParams {
                    n,
                    ..GpuParams::default()
                }),
            );
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("hydro init"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("hydro init blocked"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&init);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(n.div_ceil(8), n.div_ceil(8), 1);
            }
            queue.submit([enc.finish()]);
        }
        let timer = device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
            .then(|| Timer {
                query_set: device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("hydro timestamps"),
                    ty: wgpu::QueryType::Timestamp,
                    count: TIMESTAMP_QUERIES,
                }),
                resolve: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("hydro timestamp resolve"),
                    size: TIMESTAMP_BYTES,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                period_ns: queue.get_timestamp_period(),
            });
        let readback_words =
            2 * workgroups as usize * LANES + 4 * n as usize + (TIMESTAMP_BYTES / 4) as usize;
        let readback = staging(&device, "hydro readback", (readback_words * 4) as u64);
        let gather_staging = staging(&device, "hydro gather staging", n2 * 8);
        let cell_staging = staging(&device, "hydro cell staging", MAX_READ_CELLS as u64 * 8);
        let minimap_staging = staging(
            &device,
            "hydro minimap staging",
            u64::from(minimap_dim) * u64::from(minimap_dim) * 4,
        );
        tracing::info!(
            cells = n,
            timestamps = timer.is_some(),
            "hydro grid created ({} MB)",
            (n2 * (8 + 16 + 4 + 16 + 4 + 16 + 16 + 8 + 16)) / (1 << 20)
        );
        Self {
            last_submission: LastSubmission::default(),
            submit: SimSubmitQueue::immediate(),
            cb_est_ms: [DEFAULT_CB_EST_MS; 3],
            waited: std::cell::Cell::new(std::time::Duration::ZERO),
            device,
            queue,
            n,
            groups,
            buf,
            pipes,
            binds,
            params_tick,
            params_upd,
            timer,
            readback,
            gather_staging,
            cell_staging,
            watch_slots: Vec::new(),
            minimap_staging,
            minimap_state: Arc::new(AtomicU8::new(MM_IDLE)),
            minimap_dim,
            gathered_cursor: 0,
            origin: (0, 0),
            update_capacity,
            sed: None,
            field: None,
        }
    }

    /// Uses a field of rain, evaporation and transpiration per block of 32 x 32 local cells
    /// instead of the uniform rates of [`TickInput`]: `offset` is the number of cells that local
    /// cell 0 lies past the start of the first block, `stride` the blocks per row, and `values`
    /// holds `[rain um, evaporation um, transpiration um]` expected per tick for every cell of
    /// the block, row-major. The transpiration is taken from the soil store of each cell (never
    /// more than it holds) and counted in [`SourceCounters::transpired_hu`]. `None` returns
    /// to the uniform rates. The per-tile source counters of the ticks are then read back too
    /// ([`TickOutput::tile_sources`]).
    pub fn set_source_field(&mut self, layout: Option<((u32, u32), u32)>, values: &[[f32; 3]]) {
        self.flush();
        self.field = layout.map(|((x, z), stride)| (x, z, stride));
        if layout.is_some() {
            let cap = (self.n / 32 + 2) as usize;
            let values: Vec<[f32; 4]> = values
                .iter()
                .take(cap * cap)
                .map(|v| [v[0], v[1], v[2], 0.0])
                .collect();
            self.queue
                .write_buffer(&self.buf.field, 0, bytemuck::cast_slice(&values));
        }
    }

    /// Routes the tick's command buffers through `queue` (see [`SimSubmitQueue`]); the default
    /// submits them at once. Work already waiting in the old queue is submitted first.
    pub fn set_submit_queue(&mut self, queue: SimSubmitQueue) {
        self.flush();
        self.submit = queue;
    }

    /// Submits the hydro buffers still waiting in a deferred queue. Everything that must be
    /// ordered after the last tick (a `write_buffer`, a direct submit, a wait) calls this first.
    fn flush(&self) {
        self.submit.flush(&self.queue);
    }

    /// Submits `commands` now, after anything still waiting.
    fn submit_now(&self, commands: wgpu::CommandBuffer) {
        self.flush();
        let index = self.queue.submit([commands]);
        self.last_submission.set(&index);
    }

    /// Cells per side.
    pub fn cells(&self) -> u32 {
        self.n
    }

    /// Minimap pixels per side.
    pub fn minimap_dim(&self) -> u32 {
        self.minimap_dim
    }

    /// Whether GPU timestamps are available.
    pub fn has_timestamps(&self) -> bool {
        self.timer.is_some()
    }

    /// The device this grid lives on.
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Handles to the grid buffers for rendering and for other GPU simulations.
    pub fn buffers(&self) -> GridBuffers {
        GridBuffers {
            ground_depth: self.buf.gd.clone(),
            flux: self.buf.flux.clone(),
            soil_water: self.buf.soilw.clone(),
            soil_params: self.buf.soilp.clone(),
            sediment: self.sed.as_ref().map(|s| (s.sed.clone(), s.channels)),
            cells: self.n,
        }
    }

    fn params(&self, t: &TickInput) -> GpuParams {
        GpuParams {
            n: self.n,
            origin_x: t.origin.0,
            origin_z: t.origin.1,
            tick: t.tick,
            dt: t.tick_dt_s / t.substeps.max(1) as f32,
            tick_dt: t.tick_dt_s,
            manning_n: t.manning_n,
            gravity: cw_sim::units::GRAVITY_M_S2 as f32,
            cell_len_m: cw_sim::units::CELL_SIZE_M as f32,
            q_to_w: cw_sim::units::FLUX_TO_UNIT_WIDTH as f32,
            hu_m3: cw_sim::units::HU_M3 as f32,
            h_min_um: t.min_flow_depth_um,
            rain_um: t.rain_um,
            evap_um: t.evap_um,
            seed: t.seed,
            n_updates: 0,
            gather_base: 0,
            mode: t.minimap_mode.unwrap_or(0),
            minimap_dim: self.minimap_dim,
            force_active: u32::from(t.all_tiles_active),
            wave_cap_m: t.wave_depth_cap_m,
            tiles: self.groups,
            sed_on: u32::from(self.sed.is_some()),
            sed_ch: self.sed.as_ref().map_or(0, |s| s.channels),
            sed_cur: self.sed.as_ref().map_or(0, |s| s.cur),
            field_off_x: self.field.map_or(0, |f| f.0),
            field_off_z: self.field.map_or(0, |f| f.1),
            field_stride: self.field.map_or(0, |f| f.2),
        }
    }

    /// Sets the slot of local cell (0, 0) used to wake tiles by the next [`HydroGpu::apply_updates`]
    /// (the origin of the window the records are written for; ticks carry their own).
    pub fn set_origin(&mut self, origin: (u32, u32)) {
        self.origin = origin;
    }

    /// Scatters cell records into the grid. The depth and soil water that `INIT` records
    /// overwrite are gathered first (in record order) for [`HydroGpu::read_gathered`]. Records
    /// must have distinct slots. Submitted immediately, ahead of the tick's compute.
    pub fn apply_updates(&mut self, updates: &[CellUpdate]) {
        self.flush();
        self.gathered_cursor = 0;
        if let Some(sed) = &self.sed {
            self.queue
                .write_buffer(&sed.exit, 0, &[0u8; MAX_CHANNELS * 16]);
        }
        let batches = updates.chunks(self.update_capacity).count();
        let mut batch_index = 0;
        for batch in updates.chunks(self.update_capacity) {
            let mut p = GpuParams {
                n: self.n,
                origin_x: self.origin.0,
                origin_z: self.origin.1,
                tiles: self.groups,
                n_updates: batch.len() as u32,
                gather_base: self.gathered_cursor as u32,
                sed_on: u32::from(self.sed.is_some()),
                sed_ch: self.sed.as_ref().map_or(0, |s| s.channels),
                sed_cur: self.sed.as_ref().map_or(0, |s| s.cur),
                ..GpuParams::default()
            };
            p.minimap_dim = self.minimap_dim;
            self.queue
                .write_buffer(&self.params_upd, 0, bytemuck::bytes_of(&p));
            self.queue
                .write_buffer(&self.buf.updates, 0, bytemuck::cast_slice(batch));
            let groups = (batch.len() as u32).div_ceil(64);
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("hydro updates"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("hydro gather"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipes.gather);
                pass.set_bind_group(0, &self.binds.gather, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
                if let Some(sed) = &self.sed {
                    pass.set_pipeline(&sed.gather_pipe);
                    pass.set_bind_group(0, &sed.gather, &[]);
                    pass.dispatch_workgroups(groups, 1, 1);
                }
            }
            let bytes = (batch.len() * 8) as u64;
            let offset = (self.gathered_cursor * 8) as u64;
            enc.copy_buffer_to_buffer(
                &self.buf.gathered,
                offset,
                &self.gather_staging,
                offset,
                bytes,
            );
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("hydro scatter"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipes.scatter);
                pass.set_bind_group(0, &self.binds.scatter, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            if let Some(sed) = &self.sed {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("hydro sediment scatter"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&sed.scatter_pipe);
                pass.set_bind_group(0, &sed.scatter, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
                drop(pass);
                batch_index += 1;
                if batch_index == batches {
                    enc.copy_buffer_to_buffer(
                        &sed.exit,
                        0,
                        &sed.exit_staging,
                        0,
                        (MAX_CHANNELS * 16) as u64,
                    );
                }
            }
            self.submit_now(enc.finish());
            self.gathered_cursor += batch.len();
        }
    }

    /// Displaces water off raised cells on the GPU (no CPU readback). Call after
    /// [`HydroGpu::apply_updates`] and [`HydroGpu::set_origin`], before [`HydroGpu::step`].
    pub fn apply_displacements(&mut self, records: &[DisplaceRecord]) {
        if records.is_empty() {
            return;
        }
        self.flush();
        // `buf.updates` holds `update_capacity` CellUpdates (12 words each) >= 2x DisplaceRecords.
        let cap = self.update_capacity.max(1);
        for batch in records.chunks(cap) {
            let p = GpuParams {
                n: self.n,
                origin_x: self.origin.0,
                origin_z: self.origin.1,
                tiles: self.groups,
                n_updates: batch.len() as u32,
                ..GpuParams::default()
            };
            self.queue
                .write_buffer(&self.params_upd, 0, bytemuck::bytes_of(&p));
            self.queue
                .write_buffer(&self.buf.updates, 0, bytemuck::cast_slice(batch));
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("hydro displace"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("hydro displace"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipes.displace);
                pass.set_bind_group(0, &self.binds.displace, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            self.submit_now(enc.finish());
        }
    }

    /// Reads the depth (HU) and soil water (HU) that the records of the last
    /// [`HydroGpu::apply_updates`] overwrote, in record order. Blocks until the copy is done.
    pub fn read_gathered(&mut self, count: usize) -> Result<Vec<(i32, u32)>, HydroError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let bytes = (count * 8) as u64;
        self.flush();
        let slice = self.gather_staging.slice(0..bytes);
        let state = Arc::new(AtomicU8::new(MM_MAPPING));
        let s2 = state.clone();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            s2.store(
                if r.is_ok() { MM_READY } else { MM_IDLE },
                Ordering::Release,
            );
        });
        self.wait_for(&state)?;
        let out = {
            let data = slice.get_mapped_range();
            let words: &[u32] = bytemuck::cast_slice(&data);
            (0..count)
                .map(|k| (words[2 * k] as i32, words[2 * k + 1]))
                .collect()
        };
        self.gather_staging.unmap();
        Ok(out)
    }

    /// Sets the grid slots whose `depth_hu` [`HydroGpu::step`] copies into `cell_staging` at the
    /// end of the tick so the next tick's [`HydroGpu::finish`] returns them without an extra wait.
    pub fn set_watch_slots(&mut self, mut slots: Vec<u32>) {
        slots.truncate(MAX_READ_CELLS);
        self.watch_slots = slots;
    }

    /// Reads `(ground um, water depth HU)` of the cells in grid `slots` (at most
    /// [`MAX_READ_CELLS`]; more are ignored). Blocks until the copy is done; call it while no
    /// tick is in flight so the values are the state after the last finished tick.
    pub fn read_cells(&mut self, slots: &[u32]) -> Result<Vec<(i32, i32)>, HydroError> {
        let slots = &slots[..slots.len().min(MAX_READ_CELLS)];
        if slots.is_empty() {
            return Ok(Vec::new());
        }
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("hydro read cells"),
            });
        for (k, &slot) in slots.iter().enumerate() {
            enc.copy_buffer_to_buffer(
                &self.buf.gd,
                u64::from(slot) * 8,
                &self.cell_staging,
                k as u64 * 8,
                8,
            );
        }
        self.submit_now(enc.finish());
        let bytes = (slots.len() * 8) as u64;
        let slice = self.cell_staging.slice(0..bytes);
        let state = Arc::new(AtomicU8::new(MM_MAPPING));
        let s2 = state.clone();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            s2.store(
                if r.is_ok() { MM_READY } else { MM_IDLE },
                Ordering::Release,
            );
        });
        self.wait_for(&state)?;
        let out = {
            let data = slice.get_mapped_range();
            let words: &[u32] = bytemuck::cast_slice(&data);
            (0..slots.len())
                .map(|k| (words[2 * k] as i32, words[2 * k + 1] as i32))
                .collect()
        };
        self.cell_staging.unmap();
        Ok(out)
    }

    fn wait_for(&self, state: &AtomicU8) -> Result<(), HydroError> {
        // The buffer may still wait in a deferred queue (its `map_async` runs on submit).
        self.flush();
        let started = std::time::Instant::now();
        while state.load(Ordering::Acquire) == MM_MAPPING {
            // Wait for the hydro work only: a plain wait would also wait for the render
            // frames the application submitted after it.
            self.device
                .poll(wgpu::PollType::Wait {
                    submission_index: self.last_submission.get(),
                    timeout: None,
                })
                .map_err(|e| HydroError::Readback(format!("{e:?}")))?;
        }
        self.waited.set(self.waited.get() + started.elapsed());
        if state.load(Ordering::Acquire) == MM_READY {
            Ok(())
        } else {
            Err(HydroError::Readback("buffer mapping failed".into()))
        }
    }

    /// Records and submits one tick: sources, `substeps` times (flux, apply), statistics, and
    /// the copy of the results into the readback buffer. Read them with [`HydroGpu::finish`].
    ///
    /// The tick is three command buffers (activity, sources and seepage; the substeps; sediment,
    /// statistics and the readback copies) handed to the [`SimSubmitQueue`] in that order, each
    /// with its last measured GPU time. The readbacks are mapped when the last one is submitted.
    pub fn step(&mut self, t: &TickInput) -> PendingTick {
        self.flush();
        let substeps = t.substeps.max(1);
        let params = self.params(t);
        self.queue
            .write_buffer(&self.params_tick, 0, bytemuck::bytes_of(&params));
        let zeros = vec![0u8; self.n as usize * 16];
        self.queue.write_buffer(&self.buf.edge_acc, 0, &zeros);
        if let Some(sed) = &self.sed {
            self.queue
                .write_buffer(&sed.border, 0, &[0u8; BORDER_BYTES as usize]);
            let flip = GpuParams {
                sed_cur: 1 - sed.cur,
                ..params
            };
            self.queue
                .write_buffer(&sed.params_flip, 0, bytemuck::bytes_of(&flip));
        }

        let timer = self.timer.as_ref();
        // Timestamps: pass pairs (sources, activity, first flux / limit / apply, stats).
        let ts = |pass: u32| {
            timer.map(|tm| wgpu::ComputePassTimestampWrites {
                query_set: &tm.query_set,
                beginning_of_pass_write_index: Some(2 * pass),
                end_of_pass_write_index: Some(2 * pass + 1),
            })
        };
        let stamp = |begin: Option<u32>, end: Option<u32>| {
            timer.map(|tm| wgpu::ComputePassTimestampWrites {
                query_set: &tm.query_set,
                beginning_of_pass_write_index: begin,
                end_of_pass_write_index: end,
            })
        };
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("hydro tick"),
            });
        let g = self.groups;
        self.origin = t.origin;
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hydro activity"),
                timestamp_writes: ts(0),
            });
            pass.set_pipeline(&self.pipes.activity);
            pass.set_bind_group(0, &self.binds.activity, &[]);
            pass.dispatch_workgroups(g, g, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hydro sources"),
                timestamp_writes: ts(1),
            });
            pass.set_pipeline(&self.pipes.sources);
            pass.set_bind_group(0, &self.binds.sources, &[]);
            pass.dispatch_workgroups(g, g, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hydro lateral seepage"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipes.seep_prop);
            pass.set_bind_group(0, &self.binds.seep_prop, &[]);
            pass.dispatch_workgroups(g, g, 1);
            drop(pass);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hydro lateral seepage apply"),
                timestamp_writes: stamp(None, Some(Q_CB1_END)),
            });
            pass.set_pipeline(&self.pipes.seep_apply);
            pass.set_bind_group(0, &self.binds.seep_apply, &[]);
            pass.dispatch_workgroups(g, g, 1);
        }
        let new_encoder = |label| {
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
        };
        let sources = std::mem::replace(&mut enc, new_encoder("hydro tick substeps"));
        self.submit
            .push(&self.queue, sources.finish(), self.cb_est_ms[0], None);
        for substep in 0..substeps {
            let first = substep == 0;
            let last = substep + 1 == substeps;
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hydro pipe"),
                timestamp_writes: if first { ts(2) } else { None },
            });
            pass.set_pipeline(&self.pipes.pipe);
            pass.set_bind_group(0, &self.binds.pipe, &[]);
            pass.dispatch_workgroups(g, g, 1);
            drop(pass);
            if let Some(sed) = &self.sed {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("hydro sediment advect"),
                    timestamp_writes: if first { ts(5) } else { None },
                });
                pass.set_pipeline(&sed.advect_pipe);
                pass.set_bind_group(0, &sed.advect[(substep & 1) as usize], &[]);
                pass.dispatch_workgroups(g, g, 1);
            }
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hydro apply"),
                timestamp_writes: if first {
                    ts(3)
                } else if last {
                    stamp(None, Some(Q_CB2_END))
                } else {
                    None
                },
            });
            pass.set_pipeline(&self.pipes.apply);
            pass.set_bind_group(0, &self.binds.apply, &[]);
            pass.dispatch_workgroups(g, g, 1);
        }
        let flow = std::mem::replace(&mut enc, new_encoder("hydro tick sediment and stats"));
        self.submit
            .push(&self.queue, flow.finish(), self.cb_est_ms[1], None);
        if let Some(sed) = &mut self.sed {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hydro sediment face"),
                timestamp_writes: stamp(Some(Q_CB3_BEGIN), None),
            });
            pass.set_pipeline(&sed.face_pipe);
            pass.set_bind_group(0, &sed.face[(substeps & 1) as usize], &[]);
            pass.dispatch_workgroups(g, g, 1);
            drop(pass);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hydro sediment erode"),
                timestamp_writes: ts(6),
            });
            pass.set_pipeline(&sed.erode_pipe);
            pass.set_bind_group(0, &sed.erode[(substeps & 1) as usize], &[]);
            pass.dispatch_workgroups(g, g, 1);
            drop(pass);
            sed.cur ^= substeps & 1;
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hydro stats"),
                timestamp_writes: ts(4),
            });
            pass.set_pipeline(&self.pipes.stats);
            pass.set_bind_group(0, &self.binds.stats, &[]);
            pass.dispatch_workgroups(g, g, 1);
        }
        let want_minimap = t.minimap_mode.is_some()
            && self
                .minimap_state
                .compare_exchange(MM_IDLE, MM_MAPPING, Ordering::AcqRel, Ordering::Acquire)
                .is_ok();
        if want_minimap {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hydro minimap"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipes.minimap);
            pass.set_bind_group(0, &self.binds.minimap, &[]);
            let m = self.minimap_dim.div_ceil(8);
            pass.dispatch_workgroups(m, m, 1);
            drop(pass);
            enc.copy_buffer_to_buffer(
                &self.buf.minimap,
                0,
                &self.minimap_staging,
                0,
                u64::from(self.minimap_dim) * u64::from(self.minimap_dim) * 4,
            );
        }
        // Results of the tick into the readback buffer.
        let wg_bytes = u64::from(g) * u64::from(g) * (LANES as u64) * 4;
        enc.copy_buffer_to_buffer(&self.buf.partials_stats, 0, &self.readback, 0, wg_bytes);
        enc.copy_buffer_to_buffer(
            &self.buf.partials_src,
            0,
            &self.readback,
            wg_bytes,
            wg_bytes,
        );
        enc.copy_buffer_to_buffer(
            &self.buf.edge_acc,
            0,
            &self.readback,
            2 * wg_bytes,
            u64::from(self.n) * 16,
        );
        if let Some(tm) = timer {
            enc.resolve_query_set(&tm.query_set, 0..TIMESTAMP_QUERIES, &tm.resolve, 0);
            enc.copy_buffer_to_buffer(
                &tm.resolve,
                0,
                &self.readback,
                2 * wg_bytes + u64::from(self.n) * 16,
                TIMESTAMP_BYTES,
            );
        }
        let mut moisture = None;
        let mut sed_state = None;
        if let Some(sed) = &mut self.sed {
            // Border outflow, per tile counts of commit words, commit words.
            let tiles2 = u64::from(g) * u64::from(g);
            enc.copy_buffer_to_buffer(&sed.border, 0, &sed.staging, 0, BORDER_BYTES);
            enc.copy_buffer_to_buffer(
                &self.buf.tile_state,
                tiles2 * 4,
                &sed.staging,
                BORDER_BYTES,
                tiles2 * 4,
            );
            enc.copy_buffer_to_buffer(
                &sed.commit,
                0,
                &sed.staging,
                BORDER_BYTES + tiles2 * 4,
                tiles2 * 256 * 4,
            );
            if std::mem::take(&mut sed.want_moisture) {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("hydro moisture"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&sed.sat_pipe);
                pass.set_bind_group(0, &sed.sat_bind, &[]);
                pass.dispatch_workgroups((self.n * self.n / 4).div_ceil(64), 1, 1);
                drop(pass);
                enc.copy_buffer_to_buffer(&sed.sat8, 0, &sed.sat_staging, 0, sed.sat_bytes);
                sed.sat_state.store(MM_MAPPING, Ordering::Release);
                moisture = Some(sed.sat_state.clone());
            }
            sed_state = Some(Arc::new(AtomicU8::new(MM_MAPPING)));
        }
        let watch_slots = if self.watch_slots.is_empty() {
            None
        } else {
            for (k, &slot) in self.watch_slots.iter().enumerate() {
                enc.copy_buffer_to_buffer(
                    &self.buf.gd,
                    u64::from(slot) * 8,
                    &self.cell_staging,
                    k as u64 * 8,
                    8,
                );
            }
            Some((
                Arc::new(AtomicU8::new(MM_MAPPING)),
                self.watch_slots.clone(),
            ))
        };
        let mapped = Arc::new(AtomicU8::new(MM_MAPPING));
        // The readbacks are mapped once the buffer that copies them is submitted.
        let after: AfterSubmit = {
            let last = self.last_submission.clone();
            let readback = (self.readback.clone(), mapped.clone());
            let watch = watch_slots.as_ref().map(|(state, slots)| {
                (
                    self.cell_staging.clone(),
                    (slots.len() * 8) as u64,
                    state.clone(),
                )
            });
            let sed = match (&self.sed, &sed_state) {
                (Some(sed), Some(state)) => Some((
                    (sed.staging.clone(), state.clone()),
                    moisture
                        .as_ref()
                        .map(|m| (sed.sat_staging.clone(), m.clone())),
                )),
                _ => None,
            };
            let minimap =
                want_minimap.then(|| (self.minimap_staging.clone(), self.minimap_state.clone()));
            Box::new(move |index: &wgpu::SubmissionIndex| {
                last.set(index);
                if let Some((buffer, bytes, state)) = watch {
                    map_into(buffer.slice(0..bytes), state);
                }
                if let Some(((staging, state), sat)) = sed {
                    map_into(staging.slice(..), state);
                    if let Some((sat_staging, state)) = sat {
                        map_into(sat_staging.slice(..), state);
                    }
                }
                map_into(readback.0.slice(..), readback.1);
                if let Some((staging, state)) = minimap {
                    map_into(staging.slice(..), state);
                }
            })
        };
        self.submit
            .push(&self.queue, enc.finish(), self.cb_est_ms[2], Some(after));
        PendingTick {
            mapped,
            has_timer: timer.is_some(),
            substeps,
            sed: sed_state,
            moisture,
            watch: watch_slots,
        }
    }

    /// Waits for a tick's results and decodes them. Call this one tick after [`HydroGpu::step`].
    pub fn finish(&mut self, pending: PendingTick) -> Result<TickOutput, HydroError> {
        self.waited.set(std::time::Duration::ZERO);
        let out = self.finish_inner(pending);
        // Tells a deferred queue whether the GPU had the tick ready (see `SimSubmitQueue`).
        self.submit.note_wait(self.waited.get());
        out
    }

    fn finish_inner(&mut self, pending: PendingTick) -> Result<TickOutput, HydroError> {
        self.wait_for(&pending.mapped)?;
        let wgs = (self.groups * self.groups) as usize;
        let out = {
            let data = self.readback.slice(..).get_mapped_range();
            let words: &[u32] = bytemuck::cast_slice(&data);
            let sum_lanes = |base: usize, lo: usize, hi: usize| -> u64 {
                (0..wgs)
                    .map(|w| {
                        u64::from(words[base + w * LANES + lo])
                            + (u64::from(words[base + w * LANES + hi]) << 16)
                    })
                    .sum()
            };
            let stats = 0;
            let src = wgs * LANES;
            let totals = GridTotals {
                surface_hu: sum_lanes(stats, 0, 1),
                soil_hu: sum_lanes(stats, 2, 3),
                wet_cells: (0..wgs)
                    .map(|w| u64::from(words[stats + w * LANES + 6] & 0x1FF))
                    .sum(),
                max_depth_um: (0..wgs)
                    .map(|w| words[stats + w * LANES + 5])
                    .max()
                    .unwrap_or(0),
                max_speed_mm_s: (0..wgs)
                    .map(|w| words[stats + w * LANES + 7])
                    .max()
                    .unwrap_or(0),
                max_wave_mm_s: (0..wgs)
                    .map(|w| words[stats + w * LANES + 8])
                    .max()
                    .unwrap_or(0),
                negative_cells: (0..wgs)
                    .map(|w| u64::from((words[stats + w * LANES + 6] >> 9) & 0x1FF))
                    .sum(),
            };
            let edge = 2 * wgs * LANES;
            let boundary_out_hu = words[edge..edge + 4 * self.n as usize]
                .iter()
                .map(|&v| u64::from(v))
                .sum();
            let counters = SourceCounters {
                rain_hu: sum_lanes(src, 0, 1),
                evaporated_hu: sum_lanes(src, 2, 3),
                transpired_hu: sum_lanes(src, 8, 9),
                drained_hu: sum_lanes(src, 4, 5),
                infiltrated_hu: sum_lanes(src, 6, 7),
                boundary_out_hu,
            };
            let mut pass_ms = None;
            let mut sediment_ms = None;
            let gpu_ms = match (&self.timer, pending.has_timer) {
                (Some(tm), true) => {
                    let ts = edge + 4 * self.n as usize;
                    let stamp = |k: usize| {
                        u64::from(words[ts + 2 * k]) | (u64::from(words[ts + 2 * k + 1]) << 32)
                    };
                    let ms = |a: usize, b: usize| {
                        stamp(b).saturating_sub(stamp(a)) as f32 * tm.period_ns * 1.0e-6
                    };
                    pass_ms = Some([ms(2, 3), ms(0, 1), ms(4, 5), ms(6, 7), ms(8, 9), 0.0]);
                    if self.sed.is_some() {
                        sediment_ms = Some([ms(10, 11), ms(12, 13)]);
                    }
                    // Wall time of each command buffer; a deferred queue may leave gaps (render
                    // frames) between them, which are not hydro time.
                    let q = |k: u32| k as usize;
                    let cb2_end = if pending.substeps > 1 { Q_CB2_END } else { 7 };
                    let cb3_begin = if self.sed.is_some() { Q_CB3_BEGIN } else { 8 };
                    let spans = [ms(0, q(Q_CB1_END)), ms(4, q(cb2_end)), ms(q(cb3_begin), 9)];
                    self.cb_est_ms = spans;
                    Some(spans.iter().sum())
                }
                _ => None,
            };
            TickOutput {
                totals,
                counters,
                gpu_ms,
                pass_ms,
                sediment_ms,
                sediment: None,
                moisture: None,
                water_surface_um: None,
                tile_sources: if self.field.is_some() {
                    (0..wgs)
                        .map(|w| {
                            let lane = |k: usize| words[src + w * LANES + k];
                            [
                                lane(0) + (lane(1) << 16),
                                lane(2) + (lane(3) << 16),
                                lane(8) + (lane(9) << 16),
                            ]
                        })
                        .collect()
                } else {
                    Vec::new()
                },
                tiles_per_side: self.groups,
                tile_has_surface: (0..wgs)
                    .map(|w| (words[stats + w * LANES] | words[stats + w * LANES + 1]) != 0)
                    .collect(),
                watched_depths: Vec::new(),
            }
        };
        self.readback.unmap();
        let mut out = out;
        if let Some((state, slots)) = pending.watch {
            self.wait_for(&state)?;
            let bytes = (slots.len() * 8) as u64;
            {
                let data = self.cell_staging.slice(0..bytes).get_mapped_range();
                let words: &[u32] = bytemuck::cast_slice(&data);
                out.watched_depths = slots
                    .iter()
                    .enumerate()
                    .map(|(k, &slot)| (slot, words[2 * k + 1] as i32))
                    .collect();
            }
            self.cell_staging.unmap();
        }
        if let (Some(state), Some(sed)) = (&pending.sed, &self.sed) {
            self.wait_for(state)?;
            let tiles2 = (self.groups * self.groups) as usize;
            {
                let data = sed.staging.slice(..).get_mapped_range();
                let words: &[u32] = bytemuck::cast_slice(&data);
                let mut border_out_bu = [0u64; MAX_CHANNELS];
                let mut border_in_bu = [0u64; MAX_CHANNELS];
                for c in 0..MAX_CHANNELS {
                    let lane = |k: usize| u64::from(words[k]);
                    border_out_bu[c] = lane(2 * c) + (lane(2 * c + 1) << 16);
                    border_in_bu[c] =
                        lane(2 * MAX_CHANNELS + 2 * c) + (lane(2 * MAX_CHANNELS + 2 * c + 1) << 16);
                }
                let base = 4 * MAX_CHANNELS;
                let counts = &words[base..base + tiles2];
                let commit = &words[base + tiles2..];
                let mut commits = Vec::new();
                for (t, &count) in counts.iter().enumerate() {
                    if count == 0 {
                        continue;
                    }
                    let (tx, tz) = (t as u32 % self.groups, t as u32 / self.groups);
                    for k in 0..256usize {
                        let word = commit[t * 256 + k];
                        if word != 0 {
                            commits.push(BedCommit {
                                local: (
                                    tx * GROUP_DIM + (k % 16) as u32,
                                    tz * GROUP_DIM + (k / 16) as u32,
                                ),
                                nibbles: word,
                            });
                        }
                    }
                }
                out.sediment = Some(SedimentTick {
                    border_out_bu,
                    border_in_bu,
                    commits,
                });
            }
            sed.staging.unmap();
        }
        if let (Some(state), Some(sed)) = (&pending.moisture, &self.sed) {
            self.wait_for(state)?;
            {
                let data = sed.sat_staging.slice(..).get_mapped_range();
                let n2 = (self.n as usize) * (self.n as usize);
                out.moisture = Some(data[..n2].to_vec());
                let wo = 4 * n2.div_ceil(4);
                let words: &[u32] = bytemuck::cast_slice(&data[wo..wo + 4 * n2]);
                out.water_surface_um = Some(words.iter().map(|&w| w as i32).collect());
            }
            sed.sat_staging.unmap();
        }
        Ok(out)
    }

    /// Allocates the sediment state (about 100 bytes per cell) and creates its kernels. Call
    /// before the first update or tick. Window sizes up to 1024 cells fit the buffer binding
    /// limit.
    pub fn enable_sediment(&mut self, params: &SedimentParams) -> Result<(), HydroError> {
        self.flush();
        let n2 = u64::from(self.n) * u64::from(self.n);
        // two halves of S, the pending bed, and one vec4 per cell for the ground that face erosion
        // has taken (see `facedrop_get` in the shader)
        let sed_bytes = n2 * 8 * 4 * 3 + n2 * 16;
        if sed_bytes > self.device.limits().max_storage_buffer_binding_size {
            return Err(HydroError::Readback(format!(
                "the sediment state of {} cells ({} MB) exceeds the storage buffer limit",
                self.n,
                sed_bytes >> 20
            )));
        }
        let workgroups = u64::from(self.groups) * u64::from(self.groups);
        let device = &self.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hydro sediment"),
            source: wgpu::ShaderSource::Wgsl(SEDIMENT_SHADER.into()),
        });
        let sed = storage(device, "hydro sediment", sed_bytes);
        let tab = storage(
            device,
            "hydro sediment table",
            (crate::sediment::TABLE_VECS_PER_CHANNEL * MAX_CHANNELS * 16) as u64,
        );

        self.queue
            .write_buffer(&tab, 0, bytemuck::cast_slice(&params.gpu_table()));
        let border = storage(device, "hydro sediment border", BORDER_BYTES);
        let commit = storage(device, "hydro bed commits", workgroups * 256 * 4);
        let exit = storage(device, "hydro sediment exits", (MAX_CHANNELS * 16) as u64);
        let exit_staging = staging(
            device,
            "hydro sediment exit staging",
            (MAX_CHANNELS * 16) as u64,
        );
        let stage = staging(
            device,
            "hydro sediment staging",
            BORDER_BYTES + workgroups * 4 + workgroups * 256 * 4,
        );
        // Saturation bytes (padded to words), then one i32 water surface per slot.
        let sat_bytes = 4 * n2.div_ceil(4) + 4 * n2;
        let sat8 = storage(device, "hydro moisture", sat_bytes);
        let sat_staging = staging(device, "hydro moisture staging", sat_bytes);
        let params_flip = uniform(device, "hydro params (flip)");
        let b = &self.buf;
        let pipe = |entry: &str| pipeline(device, &module, entry);
        let advect_pipe = pipe("sed_advect");
        let erode_pipe = pipe("sed_erode");
        let face_pipe = pipe("sed_face");
        let gather_pipe = pipe("sed_gather");
        let scatter_pipe = pipe("sed_scatter");
        let sat_pipe = pipe("sat_pack");
        let advect_entries = |p: &wgpu::Buffer| -> wgpu::BindGroup {
            bind(
                device,
                &advect_pipe,
                &[
                    (0, p),
                    (1, &b.gd),
                    (11, &b.outv),
                    (13, &b.tile_state),
                    (16, &sed),
                    (17, &border),
                ],
            )
        };
        let erode_entries = |p: &wgpu::Buffer| -> wgpu::BindGroup {
            bind(
                device,
                &erode_pipe,
                &[
                    (0, p),
                    (1, &b.gd),
                    (2, &b.flux),
                    (4, &b.soilp),
                    (13, &b.tile_state),
                    (16, &sed),
                    (17, &border),
                    (18, &commit),
                    (19, &tab),
                ],
            )
        };
        let face_entries = |p: &wgpu::Buffer| -> wgpu::BindGroup {
            bind(
                device,
                &face_pipe,
                &[
                    (0, p),
                    (1, &b.gd),
                    (2, &b.flux),
                    (4, &b.soilp),
                    (13, &b.tile_state),
                    (16, &sed),
                    (19, &tab),
                ],
            )
        };
        let face = [face_entries(&self.params_tick), face_entries(&params_flip)];
        let advect = [
            advect_entries(&self.params_tick),
            advect_entries(&params_flip),
        ];
        let erode = [
            erode_entries(&self.params_tick),
            erode_entries(&params_flip),
        ];
        let gather = bind(
            device,
            &gather_pipe,
            &[
                (0, &self.params_upd),
                (16, &sed),
                (21, &exit),
                (22, &b.updates),
            ],
        );
        let scatter = bind(
            device,
            &scatter_pipe,
            &[
                (0, &self.params_upd),
                (1, &b.gd),
                (16, &sed),
                (22, &b.updates),
            ],
        );
        let sat_bind = bind(
            device,
            &sat_pipe,
            &[
                (0, &self.params_tick),
                (1, &b.gd),
                (3, &b.soilw),
                (4, &b.soilp),
                (20, &sat8),
            ],
        );
        self.sed = Some(Sediment {
            channels: params.len() as u32,
            sed,
            _tab: tab,
            border,
            commit,
            exit,
            exit_staging,
            staging: stage,
            params_flip,
            advect,
            erode,
            face,
            face_pipe,
            gather,
            scatter,
            advect_pipe,
            erode_pipe,
            gather_pipe,
            scatter_pipe,
            sat_pipe,
            sat_bind,
            sat8,
            sat_bytes,
            sat_staging,
            sat_state: Arc::new(AtomicU8::new(MM_IDLE)),
            cur: 0,
            want_moisture: false,
        });
        tracing::info!(
            channels = params.len(),
            "hydro sediment enabled ({} MB)",
            sed_bytes >> 20
        );
        Ok(())
    }

    /// Whether the sediment state exists.
    pub fn sediment_enabled(&self) -> bool {
        self.sed.is_some()
    }

    /// Asks for the soil saturation of every cell with the next tick (see
    /// [`TickOutput::moisture`]).
    pub fn request_moisture(&mut self) {
        if let Some(sed) = &mut self.sed {
            sed.want_moisture = true;
        }
    }

    /// The sediment and pending bed that the `INIT` records of the last
    /// [`HydroGpu::apply_updates`] overwrote, per channel. Blocks until the copy is done; `init`
    /// is the number of `INIT` records of that call (the pending bed is summed with a bias).
    pub fn read_sediment_exits(
        &mut self,
        init: usize,
    ) -> Result<[SedimentExit; MAX_CHANNELS], HydroError> {
        let mut out = [SedimentExit::default(); MAX_CHANNELS];
        let Some(sed) = &self.sed else {
            return Ok(out);
        };
        if init == 0 {
            return Ok(out);
        }
        let slice = sed.exit_staging.slice(..);
        let state = Arc::new(AtomicU8::new(MM_MAPPING));
        let s2 = state.clone();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            s2.store(
                if r.is_ok() { MM_READY } else { MM_IDLE },
                Ordering::Release,
            );
        });
        self.wait_for(&state)?;
        {
            let data = slice.get_mapped_range();
            let words: &[u32] = bytemuck::cast_slice(&data);
            for (c, e) in out.iter_mut().enumerate() {
                let lane = |k: usize| u64::from(words[c * 4 + k]);
                e.suspended_bu = lane(0) + (lane(1) << 16);
                let biased = lane(2) + (lane(3) << 16);
                e.pending_bu = biased as i64 - (init as i64) * (1i64 << 31);
            }
        }
        if let Some(sed) = &self.sed {
            sed.exit_staging.unmap();
        }
        Ok(out)
    }

    /// A blocking copy of the sediment state (current half of S and the pending bed).
    pub fn snapshot_sediment(&self) -> Result<SedimentSnapshot, HydroError> {
        self.flush();
        let Some(sed) = &self.sed else {
            return Ok(SedimentSnapshot::default());
        };
        let n2 = (self.n as usize) * (self.n as usize);
        let half = (n2 * 8 * 4) as u64;
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("hydro sediment snapshot"),
            });
        let stage = staging(&self.device, "hydro sediment snapshot staging", 2 * half);
        enc.copy_buffer_to_buffer(&sed.sed, u64::from(sed.cur) * half, &stage, 0, half);
        enc.copy_buffer_to_buffer(&sed.sed, 2 * half, &stage, half, half);
        self.queue.submit([enc.finish()]);
        let slice = stage.slice(..);
        let state = Arc::new(AtomicU8::new(MM_MAPPING));
        let s2 = state.clone();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            s2.store(
                if r.is_ok() { MM_READY } else { MM_IDLE },
                Ordering::Release,
            );
        });
        while state.load(Ordering::Acquire) == MM_MAPPING {
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| HydroError::Readback(format!("{e:?}")))?;
        }
        if state.load(Ordering::Acquire) != MM_READY {
            return Err(HydroError::Readback("buffer mapping failed".into()));
        }
        let data = slice.get_mapped_range();
        let words: &[u32] = bytemuck::cast_slice(&data);
        let snap = SedimentSnapshot {
            suspended_bu: words[..n2 * 8].to_vec(),
            pending_bu: words[n2 * 8..2 * n2 * 8]
                .iter()
                .map(|&w| w as i32)
                .collect(),
        };
        drop(data);
        stage.unmap();
        Ok(snap)
    }

    /// The minimap of a recent tick as packed `0xAABBGGRR` pixels (`minimap_dim` squared), if one
    /// finished since the last call.
    pub fn take_minimap(&mut self) -> Option<Vec<u32>> {
        let _ = self.device.poll(wgpu::PollType::Poll);
        if self.minimap_state.load(Ordering::Acquire) != MM_READY {
            return None;
        }
        let pixels = {
            let data = self.minimap_staging.slice(..).get_mapped_range();
            let words: &[u32] = bytemuck::cast_slice(&data);
            words[..(self.minimap_dim * self.minimap_dim) as usize].to_vec()
        };
        self.minimap_staging.unmap();
        self.minimap_state.store(MM_IDLE, Ordering::Release);
        Some(pixels)
    }

    /// A blocking copy of the whole grid state.
    pub fn snapshot(&self) -> Result<GridSnapshot, HydroError> {
        self.flush();
        snapshot_grid(&self.device, &self.queue, &self.buffers())
    }
}

/// A blocking copy of the whole state of a grid, for tests, hashing and debugging. Ordered after
/// everything submitted to the queue so far.
pub fn snapshot_grid(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    grid: &GridBuffers,
) -> Result<GridSnapshot, HydroError> {
    let n2 = (grid.cells as usize) * (grid.cells as usize);
    let sources = [
        (&grid.ground_depth, n2 * 8),
        (&grid.flux, n2 * 16),
        (&grid.soil_water, n2 * 4),
        (&grid.soil_params, n2 * 16),
    ];
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("hydro snapshot"),
    });
    let stagings: Vec<wgpu::Buffer> = sources
        .iter()
        .map(|(buffer, size)| {
            let s = staging(device, "hydro snapshot staging", *size as u64);
            enc.copy_buffer_to_buffer(buffer, 0, &s, 0, *size as u64);
            s
        })
        .collect();
    queue.submit([enc.finish()]);
    let mut raw: Vec<Vec<u32>> = Vec::new();
    for (s, (_, size)) in stagings.iter().zip(&sources) {
        let slice = s.slice(0..*size as u64);
        let state = Arc::new(AtomicU8::new(MM_MAPPING));
        let s2 = state.clone();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            s2.store(
                if r.is_ok() { MM_READY } else { MM_IDLE },
                Ordering::Release,
            );
        });
        while state.load(Ordering::Acquire) == MM_MAPPING {
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| HydroError::Readback(format!("{e:?}")))?;
        }
        if state.load(Ordering::Acquire) != MM_READY {
            return Err(HydroError::Readback("buffer mapping failed".into()));
        }
        raw.push(bytemuck::cast_slice(&slice.get_mapped_range()).to_vec());
        s.unmap();
    }
    let gd = &raw[0];
    let flux = &raw[1];
    let soilp = &raw[3];
    Ok(GridSnapshot {
        ground_um: (0..n2).map(|i| gd[2 * i] as i32).collect(),
        depth_hu: (0..n2).map(|i| gd[2 * i + 1] as i32).collect(),
        flux: (0..n2)
            .map(|i| {
                [
                    flux[4 * i] as i32,
                    flux[4 * i + 1] as i32,
                    flux[4 * i + 2] as i32,
                    flux[4 * i + 3] as i32,
                ]
            })
            .collect(),
        soil_w_hu: raw[2].clone(),
        soil_params: (0..n2)
            .map(|i| {
                [
                    soilp[4 * i],
                    soilp[4 * i + 1],
                    soilp[4 * i + 2],
                    soilp[4 * i + 3],
                ]
            })
            .collect(),
    })
}
