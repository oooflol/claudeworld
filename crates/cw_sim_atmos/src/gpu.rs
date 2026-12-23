//! The GPU side of the atmosphere window: buffers, pipelines and the per-tick command stream
//! (see `assets/shaders/atmos.wgsl` and ADR 0005).
//!
//! The CPU talks to it in submission order, so results never depend on timing:
//! - [`AtmosGpu::apply_updates`]: cell records (statics, initial states, source terms) scattered
//!   into the grid, optionally with the state they overwrite gathered first,
//! - [`AtmosGpu::step`] + [`AtmosGpu::finish`]: one tick; the results are read back by `finish`,
//!   which the caller calls one tick later,
//! - [`AtmosGpu::snapshot`] and [`AtmosGpu::scan_non_ambient`]: blocking reads (tests, hashing,
//!   checkpoints).

use crate::config::{AtmosConfig, ConfigError};
use crate::gas::{AmbientLevel, GasTables, SLOTS};
use bytemuck::{Pod, Zeroable};
use cw_gpu::{AfterSubmit, LastSubmission, SimSubmitQueue};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

const SHADER: &str = include_str!("../../../assets/shaders/atmos.wgsl");

/// Words of one update record.
pub const RECORD_WORDS: usize = 24;
/// Words of one gathered cell: 8 amounts, the energy, the first static word and the enthalpy of
/// the matter.
pub const GATHER_WORDS: usize = 11;
/// Words of one cell of the checkpoint scan: the slot, 8 amounts and the energy.
const CHECKPOINT_WORDS: usize = 10;
/// Quantities counted by the ledger: the 8 species slots, the energy of the gas and the enthalpy
/// of the matter.
pub const QUANTITIES: usize = SLOTS + 2;
/// Index of the gas energy among the quantities.
pub const GAS_ENERGY: usize = SLOTS;
/// Index of the enthalpy of the matter among the quantities.
pub const MATTER_ENERGY: usize = SLOTS + 1;
/// Entries of the event lists of the heat pass (phase changes due, condensations).
pub const MAX_READY: usize = 256;
/// See [`MAX_READY`].
pub const MAX_CONDENSED: usize = 256;
const EVENT_READY_AT: usize = 4;
const EVENT_COND_AT: usize = EVENT_READY_AT + 2 * MAX_READY;
const EVENT_WORDS: usize = EVENT_COND_AT + 4 * MAX_CONDENSED;
/// Words per tile of the heat section of the tile buffer.
const HEAT_TILE_WORDS: usize = 5;
/// Words per tile of the border counters: `[export, import, deposited][quantity][low, high]`.
const BORDER_WORDS: usize = 3 * QUANTITIES * 2;
/// Cells whose state a tick can read back for fire.
pub const PROBE_CAPACITY: usize = 65_536;
/// Words per tile of the tile sums: `[quantity][low, high]`.
const TSUM_WORDS: usize = QUANTITIES * 2;
/// Scalars at the end of the tile buffer.
const SCALARS: usize = 16;
/// Substeps with their own timestamp pair (the most `AtmosConfig::max_substeps` allows).
const TIMED_SUBSTEPS: u32 = 64;
/// Command buffers per substep: one per axis of the pair exchange (the first also ages the
/// tiles and lists the awake runs).
const SUBSTEP_PARTS: u32 = 3;
/// Timestamp queries: a begin/end pair per part of each substep (part `k` of substep `s` at
/// `2 (3 s + k)`), then the heat pass ([`Q_HEAT`]).
const TIMESTAMP_QUERIES: u32 = 2 * SUBSTEP_PARTS * TIMED_SUBSTEPS + 2;
/// First query of the heat pass.
const Q_HEAT: u32 = 2 * SUBSTEP_PARTS * TIMED_SUBSTEPS;
/// Bytes of the timestamp resolve buffer (the queries are 8 bytes each).
const TIMESTAMP_BYTES: u64 = TIMESTAMP_QUERIES as u64 * 8;
/// GPU time estimate of one substep or the heat pass before the first measurement (ms).
const DEFAULT_PASS_EST_MS: f32 = 1.0;
/// GPU time estimate of the tick's last command buffer (probes, ledger sums, copies; untimed).
const TAIL_EST_MS: f32 = 0.2;
/// Threads per workgroup of the 1D kernels.
const GROUP_1D: u32 = 64;

/// "No vapour species" in the parameters of the kernels.
const NO_SPECIES: u32 = u32::MAX;

const MM_IDLE: u8 = 0;
const MM_MAPPING: u8 = 1;
const MM_READY: u8 = 2;

/// Errors of the atmosphere GPU layer.
#[derive(Debug, thiserror::Error)]
pub enum AtmosError {
    /// Invalid configuration.
    #[error(transparent)]
    Config(#[from] ConfigError),
    /// The window does not fit the device's buffer limits.
    #[error("window of {cells} cells needs a {bytes} byte buffer, the device allows {limit}")]
    TooLarge {
        /// Cells of the window.
        cells: u64,
        /// Size of the biggest buffer.
        bytes: u64,
        /// The device limit.
        limit: u64,
    },
    /// A buffer readback failed.
    #[error("GPU readback failed: {0}")]
    Readback(String),
    /// The heat data of the materials is inconsistent.
    #[error(transparent)]
    Heat(#[from] crate::heat::HeatError),
}

/// One record of the CPU -> GPU update list (16 words, layout shared with the shader).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CellRecord {
    /// Slot of the cell in the toroidal grid (`(z * ny + y) * nx + x`).
    pub slot: u32,
    /// `INIT`, `STATIC` and / or `ADD`.
    pub mode: u32,
    /// First static word (with `STATIC`): gas voxels, open areas of the -x, -y, -z faces.
    pub s0: u32,
    /// Second static word (with `STATIC`): open areas of the +x, +y, +z faces.
    pub s1: u32,
    /// With `INIT` the new amounts in umol; with `ADD` the signed changes (`i32` bits).
    pub n: [u32; SLOTS],
    /// With `INIT` the new energy in mJ; with `ADD` the signed change (`i32` bits).
    pub energy: u32,
    /// With `INIT_MATTER` the new enthalpy of the matter in J; with `ADD` the signed change
    /// (`i32` bits).
    pub matter: u32,
    /// Padding.
    pub pad: [u32; 2],
    /// With `STATIC`: the eight static words of the matter ([`crate::heat::MatterStatics`]).
    pub matter_statics: [u32; 8],
}

impl CellRecord {
    /// Set the state (amounts and energy).
    pub const INIT: u32 = 1;
    /// Set the statics `s0`, `s1`. A cell that becomes solid (no gas voxels) without `INIT`
    /// hands its gas to the reservoir (counted as export).
    pub const STATIC: u32 = 2;
    /// Add the signed amounts and energy (a source term). A removal takes at most what the
    /// cell holds. What moved counts as import / export in the border counters.
    pub const ADD: u32 = 4;
    /// Set the enthalpy of the matter to `matter` (with `STATIC`).
    pub const INIT_MATTER: u32 = 8;
    /// With `STATIC`: keep the enthalpy of the matter instead of its temperature when the heat
    /// capacity or the enthalpy offset changes (a phase change moves no energy).
    pub const KEEP_ENERGY: u32 = 16;

    /// A source term of `deltas` umol per species and `energy_mj` mJ for `slot`.
    pub fn add(slot: u32, deltas: [i32; SLOTS], energy_mj: i32) -> Self {
        Self {
            slot,
            mode: Self::ADD,
            n: deltas.map(|d| d as u32),
            energy: energy_mj as u32,
            ..Self::default()
        }
    }

    /// A source term of `matter_j` joules for the matter of `slot`.
    pub fn add_matter(slot: u32, matter_j: i32) -> Self {
        Self {
            slot,
            mode: Self::ADD,
            matter: matter_j as u32,
            ..Self::default()
        }
    }
}

const _: () = assert!(std::mem::size_of::<CellRecord>() == RECORD_WORDS * 4);

/// A cell as it was before an update overwrote it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GatheredCell {
    /// Amounts in umol.
    pub moles: [u32; SLOTS],
    /// Energy in mJ.
    pub energy: u32,
    /// First static word (gas voxels in bits 0..10).
    pub s0: u32,
    /// Enthalpy of the matter in J.
    pub matter: u32,
}

/// Uniform block shared by all kernels (128 bytes, layout shared with the shader).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuParams {
    dims: [u32; 4],
    oslot: [u32; 4],
    tiles: [u32; 4],
    a: [f32; 4],
    b: [f32; 4],
    c: [u32; 4],
    d: [f32; 4],
    e: [u32; 4],
    f: [f32; 4],
    g: [f32; 4],
    h: [u32; 4],
}

/// A request for the debug slice of this tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MinimapRequest {
    /// 0 = mole fraction of `species`, 1 = temperature in K, 2 = pressure minus the ambient
    /// pressure of the level in Pa, 3 = temperature of the matter in K.
    pub mode: u32,
    /// 0 = horizontal slice (x, z), 1 = vertical slice across z (x, y), 2 = across x (z, y).
    pub axis: u32,
    /// Local level of the slice along its normal axis.
    pub level: u32,
    /// Species slot for mode 0.
    pub species: u32,
    /// Value at the bottom of the colour ramp.
    pub lo: f32,
    /// Value at the top of the colour ramp.
    pub hi: f32,
}

/// Inputs of one tick.
#[derive(Clone, Debug)]
pub struct StepInput {
    /// Tick number.
    pub tick: u32,
    /// Substeps (>= 1).
    pub substeps: u32,
    /// Slot of local cell (0, 0, 0).
    pub origin_slot: [u32; 3],
    /// Read back the sums of the tiles and the border counters (a ledger check).
    pub with_ledger: bool,
    /// Draw a debug slice.
    pub minimap: Option<MinimapRequest>,
    /// Run the heat pass with this step in seconds (`None`: not in this tick).
    pub heat_dt_s: Option<f32>,
    /// Slots of cells whose state is read back at the end of the tick (fire), at most
    /// [`PROBE_CAPACITY`].
    pub probes: Vec<u32>,
}

/// What the ledger readback of a tick holds: exact 64-bit sums.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LedgerSample {
    /// What the window holds now: amounts per species slot, then the energy.
    pub totals: [u64; QUANTITIES],
    /// What went to the reservoir (border faces, cells filled with solid, source term removals)
    /// since the last ledger readback.
    pub exported: [u64; QUANTITIES],
    /// What came from the reservoir (border faces, source term additions) since the last readback.
    pub imported: [u64; QUANTITIES],
    /// Aerosol that settled onto a surface and left the window since the last readback (also
    /// counted in `exported`).
    pub deposited: [u64; QUANTITIES],
}

/// Results of one tick.
#[derive(Clone, Debug, Default)]
pub struct TickOutput {
    /// Largest fraction of a sender's gas that any face wanted in one substep (before the cap).
    pub max_fraction: f32,
    /// Cut fluxes (a receiver would have passed the `u32` range) in the tick.
    pub saturations: u32,
    /// Most tiles awake in one substep.
    pub awake_tiles: u32,
    /// GPU time of the substeps in ms, when the device has timestamp queries.
    pub gpu_ms: Option<f32>,
    /// The ledger sample, when it was asked for.
    pub ledger: Option<LedgerSample>,
    /// Tiles that ran the heat pass (0 when it did not run).
    pub heat_tiles: u32,
    /// GPU time of the heat pass in ms, when it ran and the device has timestamp queries.
    pub heat_gpu_ms: Option<f32>,
    /// The events of the heat pass, when it ran in this tick.
    pub heat_events: Option<HeatEvents>,
    /// The state of the cells asked for in [`StepInput::probes`], in that order, after the tick.
    pub probes: Vec<GatheredCell>,
}

/// A cell whose matter holds the latent heat of its next phase change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhaseDue {
    /// Slot of the cell.
    pub slot: u32,
    /// Enthalpy of the matter in J.
    pub matter_j: u32,
}

/// Vapour that condensed in a cell: the GPU took it from the gas and gave the heat it released
/// to the matter of the cell (to the gas where the cell has none); the voxel world owes the
/// liquid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Condensed {
    /// Slot of the cell.
    pub slot: u32,
    /// Fill steps of liquid.
    pub steps: u32,
    /// Gas energy that left with the vapour in mJ.
    pub gas_mj: u32,
    /// Energy released in J (the latent heat of the steps and the sensible energy of the vapour).
    pub released_j: u32,
    /// Whether the released energy went to the gas (a cell without matter) instead of the
    /// matter.
    pub to_gas: bool,
}

/// What the heat pass reports.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HeatEvents {
    /// Cells whose next phase change is due (at most [`MAX_READY`], the rest next run).
    pub due: Vec<PhaseDue>,
    /// Condensations (at most [`MAX_CONDENSED`]).
    pub condensed: Vec<Condensed>,
}

/// A tick that was submitted and whose results are read by [`AtmosGpu::finish`].
#[derive(Debug)]
pub struct PendingTick {
    small: Arc<AtomicU8>,
    ledger: Option<Arc<AtomicU8>>,
    events: Option<Arc<AtomicU8>>,
    probes: Option<(Arc<AtomicU8>, usize)>,
    has_timer: bool,
    heat_ran: bool,
    substeps: u32,
}

/// A blocking copy of the whole state, for tests and hashing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GridSnapshot {
    /// Amounts, 8 per cell, in slot order.
    pub moles: Vec<u32>,
    /// Energy per cell.
    pub energy: Vec<u32>,
    /// Statics, 2 words per cell.
    pub stat: Vec<u32>,
    /// Enthalpy of the matter per cell in J.
    pub matter: Vec<u32>,
    /// Statics of the matter, 8 words per cell.
    pub matter_stat: Vec<u32>,
}

impl GridSnapshot {
    /// The amounts and energy of `slot`.
    pub fn cell(&self, slot: usize) -> GatheredCell {
        let mut c = GatheredCell {
            energy: self.energy[slot],
            s0: self.stat[2 * slot],
            matter: self.matter[slot],
            ..GatheredCell::default()
        };
        c.moles
            .copy_from_slice(&self.moles[slot * SLOTS..(slot + 1) * SLOTS]);
        c
    }

    /// FNV-1a hash of the state of every cell with gas.
    pub fn hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut feed = |w: u32| {
            for b in w.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        for (slot, &e) in self.energy.iter().enumerate() {
            feed(self.stat[2 * slot]);
            feed(self.stat[2 * slot + 1]);
            feed(e);
            feed(self.matter[slot]);
            for &w in &self.matter_stat[slot * 8..slot * 8 + 8] {
                feed(w);
            }
            for &m in &self.moles[slot * SLOTS..(slot + 1) * SLOTS] {
                feed(m);
            }
        }
        h
    }
}

/// A cell of the checkpoint scan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NonAmbientCell {
    /// Slot of the cell.
    pub slot: u32,
    /// Amounts in umol.
    pub moles: [u32; SLOTS],
    /// Energy in mJ.
    pub energy: u32,
}

struct Buffers {
    moles: wgpu::Buffer,
    energy: wgpu::Buffer,
    stat: wgpu::Buffer,
    /// Enthalpy of the matter per cell (J).
    matter: wgpu::Buffer,
    /// Statics of the matter, 8 words per cell.
    matter_stat: wgpu::Buffer,
    /// Events of the heat pass.
    events: wgpu::Buffer,
    tile: wgpu::Buffer,
    border: wgpu::Buffer,
    amb: wgpu::Buffer,
    updates: wgpu::Buffer,
    gathered: wgpu::Buffer,
    tsum: wgpu::Buffer,
    indirect: wgpu::Buffer,
    nonamb: wgpu::Buffer,
    minimap: wgpu::Buffer,
    /// Slots of the cells to read back, and their state.
    probes: wgpu::Buffer,
    probe_out: wgpu::Buffer,
}

struct Pipelines {
    age: wgpu::ComputePipeline,
    list_run: wgpu::ComputePipeline,
    args: wgpu::ComputePipeline,
    /// `[axis][parity]`.
    pair: [[wgpu::ComputePipeline; 2]; 3],
    gather: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
    tile_stats: wgpu::ComputePipeline,
    scan: wgpu::ComputePipeline,
    minimap: wgpu::ComputePipeline,
    heat_age: wgpu::ComputePipeline,
    heat_list: wgpu::ComputePipeline,
    heat_args: wgpu::ComputePipeline,
    /// `[axis][parity]`.
    heat_pair: [[wgpu::ComputePipeline; 2]; 3],
    heat_cell: wgpu::ComputePipeline,
    probe: wgpu::ComputePipeline,
    /// `[parity]`.
    settle: [wgpu::ComputePipeline; 2],
}

struct Binds {
    age: wgpu::BindGroup,
    list_run: wgpu::BindGroup,
    args: wgpu::BindGroup,
    pair: [[wgpu::BindGroup; 2]; 3],
    gather: wgpu::BindGroup,
    scatter: wgpu::BindGroup,
    tile_stats: wgpu::BindGroup,
    scan: wgpu::BindGroup,
    minimap: wgpu::BindGroup,
    heat_age: wgpu::BindGroup,
    heat_list: wgpu::BindGroup,
    heat_args: wgpu::BindGroup,
    heat_pair: [[wgpu::BindGroup; 2]; 3],
    heat_cell: wgpu::BindGroup,
    probe: wgpu::BindGroup,
    settle: [wgpu::BindGroup; 2],
}

struct Timer {
    query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    period_ns: f32,
}

/// The atmosphere window on the GPU.
pub struct AtmosGpu {
    /// Last submission of atmosphere work (what `wait_for` waits for).
    last_submission: LastSubmission,
    /// Where the tick's command buffers go (immediate unless the application defers them).
    submit: SimSubmitQueue,
    /// Last measured GPU time of one substep part and of the heat pass (ms): the estimates of
    /// their command buffers.
    est_ms: (f32, f32),
    /// Wall time spent waiting in `wait_for` since the last `finish` reported it.
    waited: std::cell::Cell<std::time::Duration>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    dims: [u32; 3],
    tiles: [u32; 3],
    n_tiles: u32,
    cells: u64,
    cfg: AtmosConfig,
    buf: Buffers,
    pipes: Pipelines,
    binds: Binds,
    params_tick: wgpu::Buffer,
    params_upd: wgpu::Buffer,
    timer: Option<Timer>,
    small_staging: wgpu::Buffer,
    ledger_staging: wgpu::Buffer,
    gather_staging: wgpu::Buffer,
    minimap_staging: wgpu::Buffer,
    minimap_state: Arc<AtomicU8>,
    nonamb_staging: wgpu::Buffer,
    events_staging: wgpu::Buffer,
    probe_staging: wgpu::Buffer,
    update_capacity: usize,
    /// Slot of the aerosol that settles (`NO_SPECIES` for none) and its settling rate per
    /// second (velocity over the height of a cell).
    settling: (u32, f32),
    /// Saturation curve of the vapour and its condensation constants for the kernels.
    vapour_params: ([f32; 4], [u32; 4]),
}

/// Bytes of the largest debug slice (horizontal, or vertical across x or z), RGBA8.
fn minimap_bytes(dims: [u32; 3]) -> u64 {
    let d = dims.map(u64::from);
    (d[0] * d[2]).max(d[0] * d[1]).max(d[2] * d[1]) * 4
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

fn staging(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn uniform(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    entry: &str,
    constants: &[(&str, f64)],
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: None,
        module,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants,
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
        label: Some("atmos bind group"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

fn map_read(buffer: &wgpu::Buffer, bytes: u64) -> Arc<AtomicU8> {
    let state = Arc::new(AtomicU8::new(MM_MAPPING));
    map_state(buffer, bytes, state.clone());
    state
}

/// Maps the first `bytes` of `buffer` for reading; `state` turns `MM_READY` (or `MM_IDLE` on
/// failure) when done.
fn map_state(buffer: &wgpu::Buffer, bytes: u64, state: Arc<AtomicU8>) {
    buffer
        .slice(0..bytes)
        .map_async(wgpu::MapMode::Read, move |r| {
            state.store(
                if r.is_ok() { MM_READY } else { MM_IDLE },
                Ordering::Release,
            );
        });
}

// Bindings of the shader.
const B_PARAMS: u32 = 0;
const B_SPECIES: u32 = 1;
const B_MOLES: u32 = 2;
const B_ENERGY: u32 = 3;
const B_STAT: u32 = 4;
const B_TILE: u32 = 5;
const B_BORDER: u32 = 6;
const B_AMB: u32 = 7;
const B_UPDATES: u32 = 8;
const B_GATHERED: u32 = 9;
const B_TSUM: u32 = 10;
const B_INDIRECT: u32 = 11;
const B_NONAMB: u32 = 12;
const B_MINIMAP: u32 = 13;
const B_MATTER: u32 = 14;
const B_MATTER_STAT: u32 = 15;
const B_EVENTS: u32 = 16;
const B_PROBES: u32 = 17;
const B_PROBE_OUT: u32 = 18;

impl AtmosGpu {
    /// Creates the grid on a shared device. The window size, the physical constants and the
    /// species tables come from `cfg` and `gases`.
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        cfg: &AtmosConfig,
        gases: &GasTables,
    ) -> Result<Self, AtmosError> {
        cfg.validate()?;
        let dims = cfg.window_cells;
        let tiles = dims.map(|n| n / 8);
        let n_tiles = tiles[0] * tiles[1] * tiles[2];
        let cells = cfg.cells();
        let limits = device.limits();
        let biggest = cells * 32;
        let limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if biggest > limit {
            return Err(AtmosError::TooLarge {
                cells,
                bytes: biggest,
                limit,
            });
        }
        let update_capacity = (cells as usize).min(32_768);
        let nt = u64::from(n_tiles);
        let ck_words = 1 + u64::from(cfg.max_checkpoint_cells) * CHECKPOINT_WORDS as u64;
        let buf = Buffers {
            moles: storage(&device, "atmos moles", cells * 32),
            energy: storage(&device, "atmos energy", cells * 4),
            stat: storage(&device, "atmos statics", cells * 8),
            matter: storage(&device, "atmos matter enthalpy", cells * 4),
            matter_stat: storage(&device, "atmos matter statics", cells * 32),
            events: storage(&device, "atmos heat events", EVENT_WORDS as u64 * 4),
            tile: storage(
                &device,
                "atmos tiles",
                (5 * nt + SCALARS as u64 + HEAT_TILE_WORDS as u64 * nt + 8) * 4,
            ),
            border: storage(
                &device,
                "atmos border counters",
                nt * BORDER_WORDS as u64 * 4,
            ),
            amb: storage(
                &device,
                "atmos ambient levels (current, coolest recent, warmest recent)",
                (u64::from(dims[1]) + 2) * 64 * 3,
            ),
            updates: storage(
                &device,
                "atmos updates",
                (update_capacity * RECORD_WORDS * 4) as u64,
            ),
            gathered: storage(
                &device,
                "atmos gathered",
                (update_capacity * GATHER_WORDS * 4) as u64,
            ),
            tsum: storage(&device, "atmos tile sums", nt * TSUM_WORDS as u64 * 4),
            indirect: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("atmos indirect"),
                size: 16,
                usage: wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            nonamb: storage(&device, "atmos checkpoint scan", ck_words * 4),
            minimap: storage(&device, "atmos minimap", minimap_bytes(dims)),
            probes: storage(&device, "atmos probes", (PROBE_CAPACITY * 4) as u64),
            probe_out: storage(
                &device,
                "atmos probe states",
                (PROBE_CAPACITY * GATHER_WORDS * 4) as u64,
            ),
        };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("atmos"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pair_pipe = |axis: usize, parity: usize| {
            pipeline(
                &device,
                &module,
                "pair",
                &[("AXIS", axis as f64), ("PARITY", parity as f64)],
            )
        };
        let pipes = Pipelines {
            age: pipeline(&device, &module, "age", &[]),
            list_run: pipeline(&device, &module, "list_run", &[]),
            args: pipeline(&device, &module, "args", &[]),
            pair: std::array::from_fn(|axis| std::array::from_fn(|p| pair_pipe(axis, p))),
            gather: pipeline(&device, &module, "gather", &[]),
            scatter: pipeline(&device, &module, "scatter", &[]),
            tile_stats: pipeline(&device, &module, "tile_stats", &[]),
            scan: pipeline(&device, &module, "scan_nonambient", &[]),
            minimap: pipeline(&device, &module, "minimap_pass", &[]),
            heat_age: pipeline(&device, &module, "hage", &[]),
            heat_list: pipeline(&device, &module, "hlist", &[]),
            heat_args: pipeline(&device, &module, "hargs", &[]),
            heat_pair: std::array::from_fn(|axis| {
                std::array::from_fn(|p| {
                    pipeline(
                        &device,
                        &module,
                        "hpair",
                        &[("AXIS", axis as f64), ("PARITY", p as f64)],
                    )
                })
            }),
            heat_cell: pipeline(&device, &module, "hcell", &[]),
            probe: pipeline(&device, &module, "probe_cells", &[]),
            settle: std::array::from_fn(|p| {
                pipeline(&device, &module, "hsettle", &[("PARITY", p as f64)])
            }),
        };
        let params_tick = uniform(&device, "atmos params (tick)", 192);
        let params_upd = uniform(&device, "atmos params (updates)", 192);
        let species = uniform(&device, "atmos species", 16 * 16);
        queue.write_buffer(&species, 0, bytemuck::cast_slice(&gases.uniform_block()));
        let pair_binds = |pipe: &wgpu::ComputePipeline| {
            bind(
                &device,
                pipe,
                &[
                    (B_PARAMS, &params_tick),
                    (B_SPECIES, &species),
                    (B_MOLES, &buf.moles),
                    (B_ENERGY, &buf.energy),
                    (B_STAT, &buf.stat),
                    (B_TILE, &buf.tile),
                    (B_BORDER, &buf.border),
                    (B_AMB, &buf.amb),
                ],
            )
        };
        let binds = Binds {
            age: bind(
                &device,
                &pipes.age,
                &[(B_PARAMS, &params_tick), (B_TILE, &buf.tile)],
            ),
            list_run: bind(
                &device,
                &pipes.list_run,
                &[(B_PARAMS, &params_tick), (B_TILE, &buf.tile)],
            ),
            args: bind(
                &device,
                &pipes.args,
                &[
                    (B_PARAMS, &params_tick),
                    (B_TILE, &buf.tile),
                    (B_INDIRECT, &buf.indirect),
                ],
            ),
            pair: std::array::from_fn(|a| std::array::from_fn(|p| pair_binds(&pipes.pair[a][p]))),
            gather: bind(
                &device,
                &pipes.gather,
                &[
                    (B_PARAMS, &params_upd),
                    (B_MOLES, &buf.moles),
                    (B_ENERGY, &buf.energy),
                    (B_STAT, &buf.stat),
                    (B_UPDATES, &buf.updates),
                    (B_GATHERED, &buf.gathered),
                    (B_MATTER, &buf.matter),
                ],
            ),
            scatter: bind(
                &device,
                &pipes.scatter,
                &[
                    (B_PARAMS, &params_upd),
                    (B_MOLES, &buf.moles),
                    (B_ENERGY, &buf.energy),
                    (B_STAT, &buf.stat),
                    (B_TILE, &buf.tile),
                    (B_BORDER, &buf.border),
                    (B_UPDATES, &buf.updates),
                    (B_MATTER, &buf.matter),
                    (B_MATTER_STAT, &buf.matter_stat),
                ],
            ),
            tile_stats: bind(
                &device,
                &pipes.tile_stats,
                &[
                    (B_PARAMS, &params_tick),
                    (B_MOLES, &buf.moles),
                    (B_ENERGY, &buf.energy),
                    (B_TILE, &buf.tile),
                    (B_TSUM, &buf.tsum),
                    (B_MATTER, &buf.matter),
                ],
            ),
            scan: bind(
                &device,
                &pipes.scan,
                &[
                    (B_PARAMS, &params_upd),
                    (B_SPECIES, &species),
                    (B_MOLES, &buf.moles),
                    (B_ENERGY, &buf.energy),
                    (B_STAT, &buf.stat),
                    (B_AMB, &buf.amb),
                    (B_NONAMB, &buf.nonamb),
                ],
            ),
            minimap: bind(
                &device,
                &pipes.minimap,
                &[
                    (B_PARAMS, &params_tick),
                    (B_SPECIES, &species),
                    (B_MOLES, &buf.moles),
                    (B_ENERGY, &buf.energy),
                    (B_STAT, &buf.stat),
                    (B_AMB, &buf.amb),
                    (B_MINIMAP, &buf.minimap),
                    (B_MATTER, &buf.matter),
                    (B_MATTER_STAT, &buf.matter_stat),
                ],
            ),
            heat_age: bind(
                &device,
                &pipes.heat_age,
                &[(B_PARAMS, &params_tick), (B_TILE, &buf.tile)],
            ),
            heat_list: bind(
                &device,
                &pipes.heat_list,
                &[(B_PARAMS, &params_tick), (B_TILE, &buf.tile)],
            ),
            heat_args: bind(
                &device,
                &pipes.heat_args,
                &[
                    (B_PARAMS, &params_tick),
                    (B_TILE, &buf.tile),
                    (B_INDIRECT, &buf.indirect),
                ],
            ),
            heat_pair: std::array::from_fn(|a| {
                std::array::from_fn(|p| {
                    bind(
                        &device,
                        &pipes.heat_pair[a][p],
                        &[
                            (B_PARAMS, &params_tick),
                            (B_SPECIES, &species),
                            (B_MOLES, &buf.moles),
                            (B_ENERGY, &buf.energy),
                            (B_STAT, &buf.stat),
                            (B_TILE, &buf.tile),
                            (B_AMB, &buf.amb),
                            (B_MATTER, &buf.matter),
                            (B_MATTER_STAT, &buf.matter_stat),
                        ],
                    )
                })
            }),
            heat_cell: bind(
                &device,
                &pipes.heat_cell,
                &[
                    (B_PARAMS, &params_tick),
                    (B_SPECIES, &species),
                    (B_MOLES, &buf.moles),
                    (B_ENERGY, &buf.energy),
                    (B_STAT, &buf.stat),
                    (B_TILE, &buf.tile),
                    (B_MATTER, &buf.matter),
                    (B_MATTER_STAT, &buf.matter_stat),
                    (B_EVENTS, &buf.events),
                ],
            ),
            probe: bind(
                &device,
                &pipes.probe,
                &[
                    (B_PARAMS, &params_tick),
                    (B_MOLES, &buf.moles),
                    (B_ENERGY, &buf.energy),
                    (B_STAT, &buf.stat),
                    (B_MATTER, &buf.matter),
                    (B_PROBES, &buf.probes),
                    (B_PROBE_OUT, &buf.probe_out),
                ],
            ),
            settle: std::array::from_fn(|p| {
                bind(
                    &device,
                    &pipes.settle[p],
                    &[
                        (B_PARAMS, &params_tick),
                        (B_SPECIES, &species),
                        (B_MOLES, &buf.moles),
                        (B_ENERGY, &buf.energy),
                        (B_STAT, &buf.stat),
                        (B_TILE, &buf.tile),
                        (B_BORDER, &buf.border),
                    ],
                )
            }),
        };
        let timer = device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
            .then(|| Timer {
                query_set: device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("atmos timestamps"),
                    ty: wgpu::QueryType::Timestamp,
                    count: TIMESTAMP_QUERIES,
                }),
                resolve: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("atmos timestamp resolve"),
                    size: TIMESTAMP_BYTES,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                period_ns: queue.get_timestamp_period(),
            });
        let small_staging = staging(
            &device,
            "atmos readback",
            SCALARS as u64 * 4 + TIMESTAMP_BYTES,
        );
        let ledger_staging = staging(
            &device,
            "atmos ledger readback",
            nt * (TSUM_WORDS + BORDER_WORDS) as u64 * 4,
        );
        let gather_staging = staging(
            &device,
            "atmos gather staging",
            (update_capacity * GATHER_WORDS * 4) as u64,
        );
        let minimap_staging = staging(&device, "atmos minimap staging", minimap_bytes(dims));
        let nonamb_staging = staging(&device, "atmos checkpoint staging", ck_words * 4);
        let events_staging = staging(&device, "atmos events staging", EVENT_WORDS as u64 * 4);
        let probe_staging = staging(
            &device,
            "atmos probe staging",
            (PROBE_CAPACITY * GATHER_WORDS * 4) as u64,
        );
        tracing::info!(
            cells,
            tiles = n_tiles,
            timestamps = timer.is_some(),
            "atmosphere grid created ({} MB)",
            (cells * (44 + 36)) >> 20
        );
        Ok(Self {
            last_submission: LastSubmission::default(),
            submit: SimSubmitQueue::immediate(),
            est_ms: (DEFAULT_PASS_EST_MS, DEFAULT_PASS_EST_MS),
            waited: std::cell::Cell::new(std::time::Duration::ZERO),
            device,
            queue,
            dims,
            tiles,
            n_tiles,
            cells,
            cfg: cfg.clone(),
            buf,
            pipes,
            binds,
            params_tick,
            params_upd,
            timer,
            small_staging,
            ledger_staging,
            gather_staging,
            minimap_staging,
            minimap_state: Arc::new(AtomicU8::new(MM_IDLE)),
            nonamb_staging,
            events_staging,
            probe_staging,
            settling: (NO_SPECIES, 0.0),
            update_capacity,
            vapour_params: ([0.0; 4], [NO_SPECIES, 0, 0, crate::heat::HEAT_QUIET_RUNS]),
        })
    }

    /// Cells per axis.
    pub fn dims(&self) -> [u32; 3] {
        self.dims
    }

    /// Cells in the window.
    pub fn cells(&self) -> u64 {
        self.cells
    }

    /// Number of 8 x 8 x 8 tiles.
    pub fn tile_count(&self) -> u32 {
        self.n_tiles
    }

    /// Whether the device gives GPU timings.
    pub fn has_timestamps(&self) -> bool {
        self.timer.is_some()
    }

    /// The shared device.
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// The state buffers for renderers: amounts (8 `u32` per cell), energy and statics (2 `u32`
    /// per cell), in slot order.
    pub fn buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer) {
        (&self.buf.moles, &self.buf.energy, &self.buf.stat)
    }

    /// Slot of the cell at local coordinates `local` for the given slot origin.
    pub fn slot_of_local(&self, local: [u32; 3], origin_slot: [u32; 3]) -> u32 {
        let g = [0, 1, 2].map(|a| (local[a] + origin_slot[a]) % self.dims[a]);
        (g[2] * self.dims[1] + g[1]) * self.dims[0] + g[0]
    }

    /// Uploads the ambient table: one level per local y from -1 to `ny`. The band of the
    /// recent past (see [`AtmosGpu::set_ambient_band`]) is reset to this table.
    pub fn set_ambient(&mut self, levels: &[AmbientLevel]) {
        debug_assert_eq!(levels.len(), self.dims[1] as usize + 2);
        self.flush();
        let table_bytes = (levels.len() * 64) as u64;
        for k in 0..3 {
            self.queue
                .write_buffer(&self.buf.amb, k * table_bytes, bytemuck::cast_slice(levels));
        }
    }

    /// Uploads the ambient air at the coolest and at the warmest of the recent past (same layout
    /// as [`AtmosGpu::set_ambient`]). The checkpoint scan counts air between them as ambient,
    /// like the cells that leave the window.
    pub fn set_ambient_band(&mut self, cool: &[AmbientLevel], warm: &[AmbientLevel]) {
        debug_assert_eq!(cool.len(), self.dims[1] as usize + 2);
        debug_assert_eq!(warm.len(), cool.len());
        self.flush();
        let table_bytes = (cool.len() * 64) as u64;
        self.queue
            .write_buffer(&self.buf.amb, table_bytes, bytemuck::cast_slice(cool));
        self.queue
            .write_buffer(&self.buf.amb, 2 * table_bytes, bytemuck::cast_slice(warm));
    }

    /// Tells the kernels which vapour condenses (`None`: none does).
    pub fn set_vapour(&mut self, vapour: Option<&crate::heat::Vapour>) {
        self.vapour_params = match vapour {
            Some(v) => (
                [v.magnus.a_pa, v.magnus.b, v.magnus.c_k, 0.0],
                [
                    v.species as u32,
                    v.step_umol,
                    v.step_bound_j,
                    crate::heat::HEAT_QUIET_RUNS,
                ],
            ),
            None => ([0.0; 4], [NO_SPECIES, 0, 0, crate::heat::HEAT_QUIET_RUNS]),
        };
    }

    /// Tells the kernels which species settles (an aerosol) and how fast: `velocity_m_s` is its
    /// terminal velocity (`None`: nothing settles).
    pub fn set_settling(&mut self, species: Option<usize>, velocity_m_s: f64) {
        self.settling = match species {
            Some(s) => (s as u32, (velocity_m_s / crate::units::CELL_SIZE_M) as f32),
            None => (NO_SPECIES, 0.0),
        };
    }

    fn params(&self, origin_slot: [u32; 3], tick: u32) -> GpuParams {
        let c = &self.cfg;
        GpuParams {
            dims: [self.dims[0], self.dims[1], self.dims[2], tick],
            oslot: [origin_slot[0], origin_slot[1], origin_slot[2], 0],
            tiles: [self.tiles[0], self.tiles[1], self.tiles[2], self.n_tiles],
            a: [
                0.0,
                c.discharge_coefficient,
                c.pressure_dead_band_pa,
                c.max_phase_fraction,
            ],
            b: [
                c.eddy_diffusivity_m2_s,
                c.thermal_diffusivity_m2_s,
                crate::config::GAMMA_LIMITER,
                crate::config::VIRTUAL_VOLUME_M3,
            ],
            c: [c.quiet_substeps, 0, 0, 0],
            d: [0.0, 0.0, c.store_tolerance, c.equalisation_fraction],
            e: [c.max_checkpoint_cells, 0, self.settling.0, 0],
            f: [
                0.0,
                crate::heat::CONVECTIVE_COEFFICIENT_W_M2K,
                crate::heat::RADIATION_THRESHOLD_K,
                crate::heat::STEFAN_BOLTZMANN_W_M2K4 as f32,
            ],
            g: [
                self.vapour_params.0[0],
                self.vapour_params.0[1],
                self.vapour_params.0[2],
                self.settling.1,
            ],
            h: self.vapour_params.1,
        }
    }

    /// Routes the tick's command buffers through `queue` (see [`SimSubmitQueue`]); the default
    /// submits them at once. Work already waiting in the old queue is submitted first.
    pub fn set_submit_queue(&mut self, queue: SimSubmitQueue) {
        self.flush();
        self.submit = queue;
    }

    /// Submits the atmosphere buffers still waiting in a deferred queue. Everything that must be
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

    fn wait_for(&self, state: &AtomicU8) -> Result<(), AtmosError> {
        // The buffer may still wait in a deferred queue (its `map_async` runs on submit).
        self.flush();
        let started = std::time::Instant::now();
        while state.load(Ordering::Acquire) == MM_MAPPING {
            // Wait for the atmosphere work only: a plain wait would also wait for the render
            // frames the application submitted after it.
            self.device
                .poll(wgpu::PollType::Wait {
                    submission_index: self.last_submission.get(),
                    timeout: None,
                })
                .map_err(|e| AtmosError::Readback(format!("{e:?}")))?;
        }
        self.waited.set(self.waited.get() + started.elapsed());
        if state.load(Ordering::Acquire) == MM_READY {
            Ok(())
        } else {
            Err(AtmosError::Readback("buffer mapping failed".into()))
        }
    }

    /// Scatters the records into the grid, in batches. With `want_gathered` the state each record
    /// overwrote is returned (in record order); then this call waits for the GPU. Slots must be
    /// distinct. Call it while no tick is in flight.
    pub fn apply_updates(
        &mut self,
        records: &[CellRecord],
        origin_slot: [u32; 3],
        want_gathered: bool,
    ) -> Result<Vec<GatheredCell>, AtmosError> {
        self.flush();
        let mut out = Vec::new();
        for batch in records.chunks(self.update_capacity) {
            let mut p = self.params(origin_slot, 0);
            p.c[1] = batch.len() as u32;
            self.queue
                .write_buffer(&self.params_upd, 0, bytemuck::bytes_of(&p));
            self.queue
                .write_buffer(&self.buf.updates, 0, bytemuck::cast_slice(batch));
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("atmos updates"),
                });
            let groups = (batch.len() as u32).div_ceil(GROUP_1D);
            if want_gathered {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("atmos gather"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipes.gather);
                pass.set_bind_group(0, &self.binds.gather, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
                drop(pass);
                enc.copy_buffer_to_buffer(
                    &self.buf.gathered,
                    0,
                    &self.gather_staging,
                    0,
                    (batch.len() * GATHER_WORDS * 4) as u64,
                );
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("atmos scatter"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipes.scatter);
                pass.set_bind_group(0, &self.binds.scatter, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            self.submit_now(enc.finish());
            if want_gathered {
                let bytes = (batch.len() * GATHER_WORDS * 4) as u64;
                let state = map_read(&self.gather_staging, bytes);
                self.wait_for(&state)?;
                {
                    let data = self.gather_staging.slice(0..bytes).get_mapped_range();
                    let words: &[u32] = bytemuck::cast_slice(&data);
                    for k in 0..batch.len() {
                        let w = &words[k * GATHER_WORDS..(k + 1) * GATHER_WORDS];
                        let mut cell = GatheredCell {
                            energy: w[8],
                            s0: w[9],
                            matter: w[10],
                            ..GatheredCell::default()
                        };
                        cell.moles.copy_from_slice(&w[..8]);
                        out.push(cell);
                    }
                }
                self.gather_staging.unmap();
            }
        }
        Ok(out)
    }

    /// Records and submits one tick. Read the results with [`AtmosGpu::finish`].
    ///
    /// The tick is three command buffers per substep (one per axis), one for the heat pass and one for the probes,
    /// ledger sums and readback copies, handed to the [`SimSubmitQueue`] in that order with their
    /// last measured GPU times. The readbacks are mapped when the last one is submitted.
    pub fn step(&mut self, t: &StepInput) -> PendingTick {
        self.flush();
        let substeps = t.substeps.max(1);
        let mut params = self.params(t.origin_slot, t.tick);
        params.a[0] = (crate::units::TICK_DT_S / f64::from(substeps)) as f32;
        // The share of a pressure difference that a face may relieve per phase is a rate: the
        // configured value is per tick and is divided among the substeps, so that the relaxation
        // (and with it the convection speed) does not depend on how many substeps the tick is cut
        // into (ADR 0005).
        params.d[3] =
            (params.d[3] / substeps as f32).min(crate::config::EQUALISATION_MAX_PER_PHASE);
        params.f[0] = t.heat_dt_s.unwrap_or(0.0);
        let n_probes = t.probes.len().min(PROBE_CAPACITY);
        params.c[1] = n_probes as u32;
        if n_probes > 0 {
            self.queue.write_buffer(
                &self.buf.probes,
                0,
                bytemuck::cast_slice(&t.probes[..n_probes]),
            );
        }
        if let Some(m) = &t.minimap {
            params.c[2] = m.mode;
            params.c[3] = m.level;
            params.e[3] = m.axis;
            params.d[0] = m.lo;
            params.d[1] = m.hi;
            params.e[1] = m.species;
        }
        self.queue
            .write_buffer(&self.params_tick, 0, bytemuck::bytes_of(&params));
        let nt = u64::from(self.n_tiles);
        self.queue.write_buffer(
            &self.buf.tile,
            5 * nt * 4,
            bytemuck::cast_slice(&[0u32; SCALARS]),
        );

        let new_encoder = |label| {
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
        };
        let tile_groups = self.n_tiles.div_ceil(GROUP_1D);
        for s in 0..substeps {
            let axes: [usize; 3] = if s % 2 == 0 { [0, 1, 2] } else { [2, 1, 0] };
            for (part, axis) in axes.into_iter().enumerate() {
                let mut enc = new_encoder("atmos substep");
                {
                    let q = 2 * (SUBSTEP_PARTS * s + part as u32);
                    let timestamp_writes =
                        self.timer
                            .as_ref()
                            .filter(|_| s < TIMED_SUBSTEPS)
                            .map(|tm| wgpu::ComputePassTimestampWrites {
                                query_set: &tm.query_set,
                                beginning_of_pass_write_index: Some(q),
                                end_of_pass_write_index: Some(q + 1),
                            });
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("atmos substep"),
                        timestamp_writes,
                    });
                    if part == 0 {
                        pass.set_pipeline(&self.pipes.age);
                        pass.set_bind_group(0, &self.binds.age, &[]);
                        pass.dispatch_workgroups(tile_groups, 1, 1);
                        pass.set_pipeline(&self.pipes.list_run);
                        pass.set_bind_group(0, &self.binds.list_run, &[]);
                        pass.dispatch_workgroups(tile_groups, 1, 1);
                        pass.set_pipeline(&self.pipes.args);
                        pass.set_bind_group(0, &self.binds.args, &[]);
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                    for parity in 0..2 {
                        pass.set_pipeline(&self.pipes.pair[axis][parity]);
                        pass.set_bind_group(0, &self.binds.pair[axis][parity], &[]);
                        pass.dispatch_workgroups_indirect(&self.buf.indirect, 0);
                    }
                }
                self.submit
                    .push(&self.queue, enc.finish(), self.est_ms.0, None);
            }
        }
        let mut enc = new_encoder("atmos tick tail");
        if t.heat_dt_s.is_some() {
            enc.clear_buffer(&self.buf.events, 0, Some(8));
            let heat_stamps = self
                .timer
                .as_ref()
                .map(|tm| wgpu::ComputePassTimestampWrites {
                    query_set: &tm.query_set,
                    beginning_of_pass_write_index: Some(Q_HEAT),
                    end_of_pass_write_index: Some(Q_HEAT + 1),
                });
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("atmos heat"),
                timestamp_writes: heat_stamps,
            });
            pass.set_pipeline(&self.pipes.heat_age);
            pass.set_bind_group(0, &self.binds.heat_age, &[]);
            pass.dispatch_workgroups(tile_groups, 1, 1);
            pass.set_pipeline(&self.pipes.heat_list);
            pass.set_bind_group(0, &self.binds.heat_list, &[]);
            pass.dispatch_workgroups(tile_groups, 1, 1);
            pass.set_pipeline(&self.pipes.heat_args);
            pass.set_bind_group(0, &self.binds.heat_args, &[]);
            pass.dispatch_workgroups(1, 1, 1);
            for axis in 0..3 {
                for parity in 0..2 {
                    pass.set_pipeline(&self.pipes.heat_pair[axis][parity]);
                    pass.set_bind_group(0, &self.binds.heat_pair[axis][parity], &[]);
                    pass.dispatch_workgroups_indirect(&self.buf.indirect, 0);
                }
            }
            if self.settling.0 != NO_SPECIES {
                for parity in 0..2 {
                    pass.set_pipeline(&self.pipes.settle[parity]);
                    pass.set_bind_group(0, &self.binds.settle[parity], &[]);
                    pass.dispatch_workgroups_indirect(&self.buf.indirect, 0);
                }
            }
            pass.set_pipeline(&self.pipes.heat_cell);
            pass.set_bind_group(0, &self.binds.heat_cell, &[]);
            pass.dispatch_workgroups_indirect(&self.buf.indirect, 0);
            drop(pass);
            enc.copy_buffer_to_buffer(
                &self.buf.events,
                0,
                &self.events_staging,
                0,
                (EVENT_WORDS * 4) as u64,
            );
            let heat = std::mem::replace(&mut enc, new_encoder("atmos tick tail"));
            self.submit
                .push(&self.queue, heat.finish(), self.est_ms.1, None);
        }
        if n_probes > 0 {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("atmos probes"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipes.probe);
            pass.set_bind_group(0, &self.binds.probe, &[]);
            pass.dispatch_workgroups((n_probes as u32).div_ceil(GROUP_1D), 1, 1);
            drop(pass);
            enc.copy_buffer_to_buffer(
                &self.buf.probe_out,
                0,
                &self.probe_staging,
                0,
                (n_probes * GATHER_WORDS * 4) as u64,
            );
        }
        if t.with_ledger {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("atmos tile sums"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipes.tile_stats);
            pass.set_bind_group(0, &self.binds.tile_stats, &[]);
            pass.dispatch_workgroups(self.tiles[0], self.tiles[1], self.tiles[2]);
            drop(pass);
            let tsum_bytes = nt * TSUM_WORDS as u64 * 4;
            let border_bytes = nt * BORDER_WORDS as u64 * 4;
            enc.copy_buffer_to_buffer(&self.buf.tsum, 0, &self.ledger_staging, 0, tsum_bytes);
            enc.copy_buffer_to_buffer(
                &self.buf.border,
                0,
                &self.ledger_staging,
                tsum_bytes,
                border_bytes,
            );
            enc.clear_buffer(&self.buf.border, 0, None);
        }
        let want_minimap = t.minimap.is_some()
            && self
                .minimap_state
                .compare_exchange(MM_IDLE, MM_MAPPING, Ordering::AcqRel, Ordering::Acquire)
                .is_ok();
        let mm_bytes = minimap_bytes(self.dims);
        if want_minimap {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("atmos minimap"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipes.minimap);
            pass.set_bind_group(0, &self.binds.minimap, &[]);
            let wide = self.dims[0].max(self.dims[2]);
            let high = self.dims[2].max(self.dims[1]);
            pass.dispatch_workgroups(wide.div_ceil(8), high.div_ceil(8), 1);
            drop(pass);
            enc.copy_buffer_to_buffer(&self.buf.minimap, 0, &self.minimap_staging, 0, mm_bytes);
        }
        enc.copy_buffer_to_buffer(
            &self.buf.tile,
            5 * nt * 4,
            &self.small_staging,
            0,
            (SCALARS * 4) as u64,
        );
        if let Some(tm) = &self.timer {
            enc.resolve_query_set(&tm.query_set, 0..TIMESTAMP_QUERIES, &tm.resolve, 0);
            enc.copy_buffer_to_buffer(
                &tm.resolve,
                0,
                &self.small_staging,
                (SCALARS * 4) as u64,
                TIMESTAMP_BYTES,
            );
        }
        // The readbacks are mapped once the buffer that copies them is submitted.
        let mut reads: Vec<(wgpu::Buffer, u64, Arc<AtomicU8>)> = Vec::new();
        let mut read = |buffer: &wgpu::Buffer, bytes: u64| {
            let state = Arc::new(AtomicU8::new(MM_MAPPING));
            reads.push((buffer.clone(), bytes, state.clone()));
            state
        };
        let ledger = t.with_ledger.then(|| {
            let bytes = nt * (TSUM_WORDS + BORDER_WORDS) as u64 * 4;
            read(&self.ledger_staging, bytes)
        });
        let events = t
            .heat_dt_s
            .map(|_| read(&self.events_staging, (EVENT_WORDS * 4) as u64));
        let probes = (n_probes > 0).then(|| {
            (
                read(&self.probe_staging, (n_probes * GATHER_WORDS * 4) as u64),
                n_probes,
            )
        });
        let small = read(&self.small_staging, SCALARS as u64 * 4 + TIMESTAMP_BYTES);
        if want_minimap {
            reads.push((
                self.minimap_staging.clone(),
                mm_bytes,
                self.minimap_state.clone(),
            ));
        }
        let last = self.last_submission.clone();
        let after: AfterSubmit = Box::new(move |index: &wgpu::SubmissionIndex| {
            last.set(index);
            for (buffer, bytes, state) in reads {
                map_state(&buffer, bytes, state);
            }
        });
        self.submit
            .push(&self.queue, enc.finish(), TAIL_EST_MS, Some(after));
        PendingTick {
            small,
            ledger,
            events,
            probes,
            has_timer: self.timer.is_some(),
            heat_ran: t.heat_dt_s.is_some(),
            substeps,
        }
    }

    /// Waits for a tick's results and decodes them. Call this one tick after [`AtmosGpu::step`].
    pub fn finish(&mut self, pending: PendingTick) -> Result<TickOutput, AtmosError> {
        self.waited.set(std::time::Duration::ZERO);
        let out = self.finish_inner(pending);
        // Tells a deferred queue whether the GPU had the tick ready (see `SimSubmitQueue`).
        self.submit.note_wait(self.waited.get());
        out
    }

    fn finish_inner(&mut self, pending: PendingTick) -> Result<TickOutput, AtmosError> {
        self.wait_for(&pending.small)?;
        let mut out = TickOutput::default();
        {
            let data = self.small_staging.slice(..).get_mapped_range();
            let words: &[u32] = bytemuck::cast_slice(&data);
            out.max_fraction = f32::from_bits(words[0]);
            out.saturations = words[1];
            out.awake_tiles = words[3];
            out.heat_tiles = words[4];
            if let (Some(tm), true) = (&self.timer, pending.has_timer) {
                let stamp = |q: u32| {
                    let at = SCALARS + 2 * q as usize;
                    u64::from(words[at]) | (u64::from(words[at + 1]) << 32)
                };
                let ms =
                    |q: u32| stamp(q + 1).saturating_sub(stamp(q)) as f32 * tm.period_ns * 1.0e-6;
                // The sum of the substep passes: a deferred queue may leave render frames
                // between them, which are not atmosphere time.
                let timed = pending.substeps.min(TIMED_SUBSTEPS);
                let substeps_ms: f32 = (0..SUBSTEP_PARTS * timed).map(|k| ms(2 * k)).sum();
                let gpu_ms = substeps_ms * pending.substeps as f32 / timed.max(1) as f32;
                out.gpu_ms = Some(gpu_ms);
                self.est_ms.0 = gpu_ms / (SUBSTEP_PARTS * pending.substeps.max(1)) as f32;
                if pending.heat_ran {
                    let heat_ms = ms(Q_HEAT);
                    out.heat_gpu_ms = Some(heat_ms);
                    self.est_ms.1 = heat_ms;
                }
            }
        }
        self.small_staging.unmap();
        if let Some(state) = &pending.ledger {
            self.wait_for(state)?;
            let nt = self.n_tiles as usize;
            let mut sample = LedgerSample::default();
            {
                let data = self.ledger_staging.slice(..).get_mapped_range();
                let words: &[u32] = bytemuck::cast_slice(&data);
                for t in 0..nt {
                    for q in 0..QUANTITIES {
                        let lo = u64::from(words[t * TSUM_WORDS + 2 * q]);
                        let hi = u64::from(words[t * TSUM_WORDS + 2 * q + 1]);
                        sample.totals[q] += lo + (hi << 16);
                    }
                }
                let base = nt * TSUM_WORDS;
                for t in 0..nt {
                    for dir in 0..3 {
                        for q in 0..QUANTITIES {
                            let at = base + t * BORDER_WORDS + (dir * QUANTITIES + q) * 2;
                            let v = u64::from(words[at]) + (u64::from(words[at + 1]) << 16);
                            match dir {
                                0 => sample.exported[q] += v,
                                1 => sample.imported[q] += v,
                                _ => sample.deposited[q] += v,
                            }
                        }
                    }
                }
            }
            self.ledger_staging.unmap();
            out.ledger = Some(sample);
        }
        if let Some((state, n)) = &pending.probes {
            self.wait_for(state)?;
            {
                let data = self
                    .probe_staging
                    .slice(0..(n * GATHER_WORDS * 4) as u64)
                    .get_mapped_range();
                let words: &[u32] = bytemuck::cast_slice(&data);
                for k in 0..*n {
                    let w = &words[k * GATHER_WORDS..(k + 1) * GATHER_WORDS];
                    let mut cell = GatheredCell {
                        energy: w[8],
                        s0: w[9],
                        matter: w[10],
                        ..GatheredCell::default()
                    };
                    cell.moles.copy_from_slice(&w[..8]);
                    out.probes.push(cell);
                }
            }
            self.probe_staging.unmap();
        }
        if let Some(state) = &pending.events {
            self.wait_for(state)?;
            let mut events = HeatEvents::default();
            {
                let data = self.events_staging.slice(..).get_mapped_range();
                let words: &[u32] = bytemuck::cast_slice(&data);
                let due = (words[0] as usize).min(MAX_READY);
                for k in 0..due {
                    events.due.push(PhaseDue {
                        slot: words[EVENT_READY_AT + 2 * k],
                        matter_j: words[EVENT_READY_AT + 2 * k + 1],
                    });
                }
                let cond = (words[1] as usize).min(MAX_CONDENSED);
                for k in 0..cond {
                    let w = &words[EVENT_COND_AT + 4 * k..EVENT_COND_AT + 4 * k + 4];
                    events.condensed.push(Condensed {
                        slot: w[0],
                        steps: w[1] & 0x7fff_ffff,
                        gas_mj: w[2],
                        released_j: w[3],
                        to_gas: w[1] >> 31 != 0,
                    });
                }
            }
            self.events_staging.unmap();
            events.due.sort_unstable_by_key(|d| d.slot);
            events.condensed.sort_unstable_by_key(|c| c.slot);
            out.heat_events = Some(events);
        }
        Ok(out)
    }

    /// The debug slice of an earlier tick as RGBA8 pixels (`nx * nz`, x fastest), if ready.
    pub fn take_minimap(&mut self) -> Option<Vec<u32>> {
        let _ = self.device.poll(wgpu::PollType::Poll);
        if self.minimap_state.load(Ordering::Acquire) != MM_READY {
            return None;
        }
        let pixels = {
            let data = self.minimap_staging.slice(..).get_mapped_range();
            let words: &[u32] = bytemuck::cast_slice(&data);
            words[..(minimap_bytes(self.dims) / 4) as usize].to_vec()
        };
        self.minimap_staging.unmap();
        self.minimap_state.store(MM_IDLE, Ordering::Release);
        Some(pixels)
    }

    /// Lists the cells that differ from the ambient air by more than the store tolerance
    /// (blocking; call with no tick in flight). The flag tells that more cells qualified than
    /// `max_checkpoint_cells`.
    pub fn scan_non_ambient(
        &mut self,
        origin_slot: [u32; 3],
    ) -> Result<(Vec<NonAmbientCell>, bool), AtmosError> {
        self.flush();
        let p = self.params(origin_slot, 0);
        self.queue
            .write_buffer(&self.params_upd, 0, bytemuck::bytes_of(&p));
        self.queue
            .write_buffer(&self.buf.nonamb, 0, bytemuck::bytes_of(&0u32));
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("atmos checkpoint scan"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("atmos checkpoint scan"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipes.scan);
            pass.set_bind_group(0, &self.binds.scan, &[]);
            pass.dispatch_workgroups((self.cells as u32).div_ceil(256), 1, 1);
        }
        let bytes = self.nonamb_staging.size();
        enc.copy_buffer_to_buffer(&self.buf.nonamb, 0, &self.nonamb_staging, 0, bytes);
        self.submit_now(enc.finish());
        let state = map_read(&self.nonamb_staging, bytes);
        self.wait_for(&state)?;
        let mut cells = Vec::new();
        let overflow;
        {
            let data = self.nonamb_staging.slice(0..bytes).get_mapped_range();
            let words: &[u32] = bytemuck::cast_slice(&data);
            let count = words[0] as usize;
            let cap = self.cfg.max_checkpoint_cells as usize;
            overflow = count > cap;
            for k in 0..count.min(cap) {
                let w = &words[1 + k * CHECKPOINT_WORDS..1 + (k + 1) * CHECKPOINT_WORDS];
                let mut cell = NonAmbientCell {
                    slot: w[0],
                    moles: [0; SLOTS],
                    energy: w[9],
                };
                cell.moles.copy_from_slice(&w[1..9]);
                cells.push(cell);
            }
        }
        self.nonamb_staging.unmap();
        cells.sort_unstable_by_key(|c| c.slot);
        Ok((cells, overflow))
    }

    /// A blocking copy of the whole grid state, ordered after everything submitted so far.
    pub fn snapshot(&self) -> Result<GridSnapshot, AtmosError> {
        self.snapshot_parts().snapshot()
    }

    /// Clones of the device, queue and state buffers: what a blocking snapshot from another
    /// thread needs.
    pub fn snapshot_parts(&self) -> SnapshotParts {
        SnapshotParts {
            device: self.device.clone(),
            queue: self.queue.clone(),
            submit: self.submit.clone(),
            buffers: [
                self.buf.moles.clone(),
                self.buf.energy.clone(),
                self.buf.stat.clone(),
                self.buf.matter.clone(),
                self.buf.matter_stat.clone(),
            ],
            cells: self.cells,
        }
    }
}

/// What a blocking snapshot of the grid needs; cheap to clone and to hand to other threads.
#[derive(Clone)]
pub struct SnapshotParts {
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// Flushed first, so the snapshot follows the last tick.
    submit: SimSubmitQueue,
    buffers: [wgpu::Buffer; 5],
    cells: u64,
}

impl SnapshotParts {
    /// A blocking copy of the grid state.
    pub fn snapshot(&self) -> Result<GridSnapshot, AtmosError> {
        self.submit.flush(&self.queue);
        snapshot_grid(&self.device, &self.queue, &self.buffers, self.cells)
    }
}

/// A blocking copy of the whole state of a grid, for tests, hashing and debugging. Ordered after
/// everything submitted to the queue so far.
pub fn snapshot_grid(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffers: &[wgpu::Buffer; 5],
    cells: u64,
) -> Result<GridSnapshot, AtmosError> {
    let n = cells as usize;
    let sources = [
        (&buffers[0], n * 32),
        (&buffers[1], n * 4),
        (&buffers[2], n * 8),
        (&buffers[3], n * 4),
        (&buffers[4], n * 32),
    ];
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("atmos snapshot"),
    });
    let stagings: Vec<wgpu::Buffer> = sources
        .iter()
        .map(|(buffer, size)| {
            let s = staging(device, "atmos snapshot staging", *size as u64);
            enc.copy_buffer_to_buffer(buffer, 0, &s, 0, *size as u64);
            s
        })
        .collect();
    queue.submit([enc.finish()]);
    let mut raw: Vec<Vec<u32>> = Vec::new();
    for (s, (_, size)) in stagings.iter().zip(&sources) {
        let state = map_read(s, *size as u64);
        while state.load(Ordering::Acquire) == MM_MAPPING {
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| AtmosError::Readback(format!("{e:?}")))?;
        }
        if state.load(Ordering::Acquire) != MM_READY {
            return Err(AtmosError::Readback("buffer mapping failed".into()));
        }
        raw.push(bytemuck::cast_slice(&s.slice(0..*size as u64).get_mapped_range()).to_vec());
        s.unmap();
    }
    let mut it = raw.into_iter();
    Ok(GridSnapshot {
        moles: it.next().unwrap_or_default(),
        energy: it.next().unwrap_or_default(),
        stat: it.next().unwrap_or_default(),
        matter: it.next().unwrap_or_default(),
        matter_stat: it.next().unwrap_or_default(),
    })
}
