//! The hydro subsystem: the scrolling window over the voxel world, promotion and demotion of
//! water, the per-tick GPU step and the ledger.

use crate::columns::{
    CELLS_PER_COLUMN, ColumnProfile, MaterialTables, apply_bed_debt, pour_cell, remove_runs,
    scan_column,
};
use crate::config::HydroConfig;
use crate::gpu::{
    CellUpdate, GridBuffers, GridSnapshot, HydroError, HydroGpu, PendingTick, SedimentExit,
    TickInput, TickOutput, snapshot_grid,
};
use crate::inflow::{
    Edge, InflowCell, InflowSource, InflowState, NoInflow, RainHistory, RiverCrossing,
};
use crate::moisture::{MoistureField, MoistureGrid, NO_SURFACE_WATER};
use crate::persist::{HydroState, SOIL_UNKNOWN, SoilColumn};
use crate::sediment::{
    MAX_CHANNELS, ROOT_SHIFT, SOIL_DEPTH_SHIFT, SURFACE_CHANNEL_SHIFT, SedimentParams,
    root_flag_bits,
};
use cw_core::coords::ChunkPos;
use cw_core::time::TICK_DT_S;
use cw_sim::climate::{BLOCK_CELLS, BlockFlow, ClimatePort, ClimateWindow, block_of_cell};
use cw_sim::coupling::{CellState, CouplingPort, ExchangeResult, WindowInfo};
use cw_sim::units::{
    CELL_SIZE_M, CELL_VOXELS, CELLS_PER_CHUNK, GRAVITY_M_S2, HU_M3, W_PER_HU, cell_of_m,
};
use cw_sim::{InvariantReport, RootCohesion, SimContext, SoilMoisture, Subsystem, WakePolicy};
use cw_sim_climate::Weather;
use cw_voxel::VoxelWorld;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

/// Ticks between checks whether chunk columns became loaded or were unloaded.
const READINESS_INTERVAL_TICKS: u64 = 5;
/// Mean rain over the window above which the debug display calls it a storm: 0.5 mm/h in m/s.
const STORM_THRESHOLD_M_S: f64 = 0.5e-3 / 3600.0;
/// Ticks between forced rescans of columns that are loaded in part but not ready (the number of
/// loaded chunks, which normally triggers the rescan, may stay the same while chunks swap).
const FORCED_RECHECK_TICKS: u64 = 200;
/// Ticks slower than this get a line with their sections (milliseconds).
const SLOW_TICK_MS: f64 = 25.0;
/// Chunk columns scanned at most per readiness check (nearest to the window centre first), so
/// that the chunks streaming in at start-up do not make one tick scan the whole window.
const MAX_RESCANS_PER_CHECK: usize = 128;
/// Not-ready columns looked at per check: the nearest ones, and a rotating slice of the others.
const WATCH_NEAREST: usize = 256;
/// See `WATCH_NEAREST`.
const WATCH_ROTATING: usize = 512;
/// Chunk columns scanned at most when the window scrolls; the rest is picked up by the readiness
/// checks.
const MAX_SCANS_PER_SCROLL: usize = 1536;
/// Chunk columns rescanned at most per tick; the others wait in `dirty_backlog`.
const MAX_RESCANS_PER_TICK: usize = 48;
/// Chunk columns of water written back into the voxels per tick, plus a tenth of the backlog.
const DEMOTE_BASE_COLUMNS: usize = 6;
/// Ticks between minimap renders when a view asks for one.
const MINIMAP_INTERVAL_TICKS: u64 = 4;
/// Ticks between reads of the soil moisture of the window (2 per second at 20 Hz).
pub const MOISTURE_INTERVAL_TICKS: u64 = 10;
/// Chunks woken per tick for moisture changes (the rest waits in the queue).
const WAKES_PER_TICK: usize = 8;
/// Change of the saturation (of 255) of a cell above which the voxels at its ground are woken
/// for the granular simulation (when the soil is wetter than field capacity).
const SATURATION_WAKE_DELTA: u8 = 26;
/// A fall of the surface water of at least this many um (half a voxel) between two moisture
/// reads wakes the granular chunks of the cell (drawdown, see the bank failure rules).
const DRAWDOWN_WAKE_UM: i32 = 50_000;
/// Height in voxels above the ground that is woken together with it on drawdown (1.6 m).
const DRAWDOWN_WAKE_RISE_VOXELS: i32 = 16;
/// Ticks between two looks at the roots field of the plants, and the blocks of 16 x 16 cells
/// each look covers (8 blocks per tick on average: the whole 960-cell window in 450 ticks).
const ROOT_REFRESH_TICKS: u64 = 5;
const ROOT_BLOCKS_PER_REFRESH: usize = 40;
/// Cells along a block of the root refresh (the blocks of the plants' root snapshot).
const ROOT_BLOCK_CELLS: i32 = 16;
/// Ticks between the rounds in which the voxel debts of the bed are settled. An edit wakes its
/// chunk and the 26 around it for the granular simulation (5 quiet ticks each); settling the
/// debts once a second instead of whenever a cell reaches a voxel keeps those chunks asleep
/// most of the time (a river reach would otherwise hold hundreds of chunks awake all the time).
/// The GPU ground height is continuous, so water and the renderer see no delay.
pub const BED_ROUND_TICKS: u64 = 20;
/// Chunk columns whose bed debts are settled per tick of the round interval (so
/// `BED_BASE_COLUMNS * BED_ROUND_TICKS` per round), plus a tenth of the backlog (a count, not
/// wall time, so results do not depend on timing).
const BED_BASE_COLUMNS: usize = 6;
/// Attempts after which a debt of voxels that cannot be removed (no column of the cell has the
/// material on top) is given up; the voxels stay and the bed returns to them.
const BED_RETRY_LIMIT: u32 = 40;
/// Bulk volume of a voxel in BU (1 um of bed over a cell, 1.6e-7 m^3).
pub const VOXEL_BU: i64 = 6250;
/// Largest violation list kept.
const MAX_VIOLATIONS: usize = 16;
/// How far (in cells, rings of 4-neighbours) water lifted out of a cell by an edit that raised
/// its ground looks for cells below its old surface. Beyond this the water stays in its cell.
const DISPLACE_RADIUS_CELLS: usize = 32;

/// Statistics for the debug UI.
#[derive(Clone, Debug, Default)]
pub struct HydroStats {
    /// Ticks run.
    pub tick: u64,
    /// Absolute cell coordinates of the window's minimum corner, if it exists.
    pub origin_cell: Option<(i32, i32)>,
    /// Surface water in the grid in cubic metres (end of the last applied tick).
    pub surface_m3: f64,
    /// Soil water in cubic metres.
    pub soil_m3: f64,
    /// Water held outside the grid (remainders, water over unloaded chunks) in cubic metres.
    pub store_m3: f64,
    /// Deepest water in metres.
    pub max_depth_m: f64,
    /// Fastest flow in m/s.
    pub max_speed_m_s: f64,
    /// Cells with water.
    pub wet_cells: u64,
    /// Substeps of the last tick.
    pub substeps: u32,
    /// GPU time of the hydro passes of the last measured tick in ms (timestamp queries).
    pub gpu_ms: Option<f32>,
    /// CPU time of the last tick in ms.
    pub cpu_ms: f64,
    /// Rain over the window in mm/h.
    pub rain_mm_h: f64,
    /// A storm is active.
    pub storm_active: bool,
    /// Cumulative rain, evaporation, groundwater drainage and boundary outflow in cubic metres.
    pub rain_m3: f64,
    /// See `rain_m3`.
    pub evaporated_m3: f64,
    /// Cumulative water the plants took from the soil store, in cubic metres.
    pub transpired_m3: f64,
    /// See `rain_m3`.
    pub drained_m3: f64,
    /// See `rain_m3`.
    pub boundary_out_m3: f64,
    /// Cumulative river inflow in cubic metres.
    pub inflow_m3: f64,
    /// Chunk columns in the window and how many of them are blocked (unloaded chunks).
    pub columns: usize,
    /// See `columns`.
    pub blocked_columns: usize,
    /// Rivers entering the window.
    pub river_crossings: usize,
    /// Whether all ledger checks passed so far.
    pub ledger_ok: bool,
    /// First ledger violation, if any.
    pub violation: Option<String>,
}

/// The minimap of the window as RGBA8, one pixel per 4 x 4 cells.
#[derive(Clone, Debug)]
pub struct Minimap {
    /// Pixels per side.
    pub dim: u32,
    /// `dim * dim * 4` bytes, row-major from the north-west corner of the window.
    pub rgba: Vec<u8>,
    /// Tick it was rendered.
    pub tick: u64,
    /// Absolute cell coordinates of its minimum corner.
    pub origin_cell: (i32, i32),
}

/// What a renderer needs to read the grid.
#[derive(Clone, Debug)]
pub struct GridView {
    /// The GPU buffers.
    pub buffers: GridBuffers,
    /// Absolute cell coordinates of the window's minimum corner (local cell (0, 0)).
    pub origin_cell: (i32, i32),
    /// Slot coordinates of local cell (0, 0).
    pub origin_slot: (u32, u32),
    /// Cells per side.
    pub cells: u32,
    /// Cell edge length in metres.
    pub cell_size_m: f64,
}

/// Water per cell (absolute cell coordinates, W) grouped by chunk column.
type ColumnWater = BTreeMap<(i32, i32), Vec<((i32, i32), u64)>>;

/// Water that is outside the grid, for the save file: `(cell x, cell z, W)`.
pub type StoreEntry = (i32, i32, u64);

#[derive(Default)]
struct Shared {
    focus_m: Option<(f64, f64)>,
    storm: Option<(f64, f64)>,
    minimap_mode: Option<u32>,
    minimap: Option<Minimap>,
    stats: HydroStats,
    view: Option<GridView>,
    device: Option<(wgpu::Device, wgpu::Queue)>,
    flush_requested: bool,
    checkpoint_requested: bool,
    checkpoint: Option<Vec<u8>>,
    flushed: bool,
    enabled: bool,
    store: Vec<StoreEntry>,
    rain_override_mm_h: Option<f64>,
    ledger: Ledger,
    sediment: SedimentLedger,
    sediment_totals_requested: bool,
    sediment_ms: Vec<f32>,
    gpu_ms: Vec<f32>,
    cpu_ms: Vec<f32>,
}

/// Distribution of per-tick times in milliseconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct TimingSummary {
    /// Samples.
    pub samples: usize,
    /// Mean.
    pub mean: f32,
    /// Median.
    pub p50: f32,
    /// 95th percentile.
    pub p95: f32,
    /// Largest.
    pub max: f32,
}

impl TimingSummary {
    fn of(samples: &[f32]) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        let mut s = samples.to_vec();
        s.sort_by(f32::total_cmp);
        let at = |p: f32| s[((s.len() - 1) as f32 * p).round() as usize];
        Self {
            samples: s.len(),
            mean: s.iter().sum::<f32>() / s.len() as f32,
            p50: at(0.5),
            p95: at(0.95),
            max: s[s.len() - 1],
        }
    }
}

fn lock(m: &Mutex<Shared>) -> MutexGuard<'_, Shared> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Thread-safe handle to a running [`Hydro`]: focus and commands in, statistics and views out.
#[derive(Clone)]
pub struct HydroHandle {
    shared: Arc<Mutex<Shared>>,
    moisture: Arc<MoistureField>,
}

impl HydroHandle {
    /// Centres the window on a world position (metres). Call every frame.
    pub fn set_focus(&self, x_m: f64, z_m: f64) {
        lock(&self.shared).focus_m = Some((x_m, z_m));
    }

    /// Starts a storm at the next tick (peak mm/h, duration in seconds).
    pub fn trigger_storm(&self, peak_mm_h: f64, duration_s: f64) {
        lock(&self.shared).storm = Some((peak_mm_h, duration_s));
    }

    /// Replaces the weather by constant rain (mm/h) until `None` (tests, debugging).
    pub fn set_rain_override_mm_h(&self, rate: Option<f64>) {
        lock(&self.shared).rain_override_mm_h = rate;
    }

    /// Asks for a minimap every few ticks (0 depth, 1 speed, 2 soil moisture, 3 ground), or
    /// stops them with `None`.
    pub fn set_minimap_mode(&self, mode: Option<u32>) {
        lock(&self.shared).minimap_mode = mode;
    }

    /// The latest minimap, if one was rendered.
    pub fn minimap(&self) -> Option<Minimap> {
        lock(&self.shared).minimap.clone()
    }

    /// Statistics of the last tick.
    pub fn stats(&self) -> HydroStats {
        lock(&self.shared).stats.clone()
    }

    /// The grid buffers and window placement for rendering, once the window exists.
    pub fn grid_view(&self) -> Option<GridView> {
        lock(&self.shared).view.clone()
    }

    /// A blocking copy of the whole grid state as of the last submitted tick.
    pub fn snapshot(&self) -> Result<GridSnapshot, HydroError> {
        let (dev, queue, buffers) = {
            let s = lock(&self.shared);
            match (&s.device, &s.view) {
                (Some((d, q)), Some(v)) => (d.clone(), q.clone(), v.buffers.clone()),
                _ => return Err(HydroError::Readback("the window does not exist yet".into())),
            }
        };
        snapshot_grid(&dev, &queue, &buffers)
    }

    /// Writes every cell of the window back into the voxel world at the next tick and stops the
    /// hydro (call before saving and on exit; the window is empty afterwards).
    pub fn flush_and_stop(&self) {
        lock(&self.shared).flush_requested = true;
    }

    /// Asks for a checkpoint of the hydro state at the next tick (see [`HydroHandle::take_checkpoint`]).
    pub fn request_checkpoint(&self) {
        lock(&self.shared).checkpoint_requested = true;
    }

    /// The latest checkpoint (the serialised [`HydroState`]: water, superseded voxel water and
    /// soil moisture as of the tick it was taken) if one was made since the last call. Written
    /// every `checkpoint_interval_ticks`, on request and by [`HydroHandle::flush_and_stop`]. The
    /// application stores it next to the autosave of the chunks.
    pub fn take_checkpoint(&self) -> Option<Vec<u8>> {
        lock(&self.shared).checkpoint.take()
    }

    /// Whether [`HydroHandle::flush_and_stop`] has been carried out.
    pub fn flushed(&self) -> bool {
        lock(&self.shared).flushed
    }

    /// GPU time of the hydro passes per tick (timestamp queries) over the last 20 000 ticks.
    pub fn gpu_timing(&self) -> TimingSummary {
        TimingSummary::of(&lock(&self.shared).gpu_ms)
    }

    /// CPU time of the hydro tick (excluding the GPU) over the last 20 000 ticks.
    pub fn cpu_timing(&self) -> TimingSummary {
        TimingSummary::of(&lock(&self.shared).cpu_ms)
    }

    /// The cumulative water balance as of the last applied tick.
    pub fn ledger(&self) -> Ledger {
        lock(&self.shared).ledger.clone()
    }

    /// The cumulative sediment balance as of the last tick.
    pub fn sediment(&self) -> SedimentLedger {
        lock(&self.shared).sediment.clone()
    }

    /// GPU time of the sediment kernels in ms per tick (first advection times the substeps,
    /// plus the erosion pass; timestamp queries) over the last 20 000 ticks.
    pub fn sediment_gpu_timing(&self) -> TimingSummary {
        TimingSummary::of(&lock(&self.shared).sediment_ms)
    }

    /// Asks for the sediment totals of the grid at the next tick (see
    /// [`SedimentLedger::grid_suspended_bu`]); they appear in [`HydroHandle::sediment`] after
    /// that tick.
    pub fn request_sediment_totals(&self) {
        lock(&self.shared).sediment_totals_requested = true;
    }

    /// The soil moisture of the window for other subsystems (see [`cw_sim::SoilMoisture`]):
    /// connect it with `GranularHandle::set_soil_moisture`.
    pub fn moisture_source(&self) -> Arc<dyn SoilMoisture> {
        self.moisture.clone()
    }

    /// The latest moisture grid (saturation per cell of the window).
    pub fn moisture_grid(&self) -> Arc<MoistureGrid> {
        self.moisture.grid()
    }

    /// Water held outside the grid (remainders, water over unloaded chunks), as published at
    /// the end of the last tick; this is what goes into the save next to the voxels.
    pub fn store(&self) -> Vec<StoreEntry> {
        lock(&self.shared).store.clone()
    }
}

/// Cumulative water balance in hydro units (HU). All terms are exact integers.
#[derive(Clone, Debug, Default)]
pub struct Ledger {
    /// Ticks whose results were applied.
    pub ticks_applied: u64,
    /// Rain.
    pub rain_hu: u64,
    /// River inflow at the border.
    pub inflow_hu: u64,
    /// Evaporation.
    pub evaporated_hu: u64,
    /// Water the plants took from the soil store (what the plants asked for through the
    /// climate port, as far as the soil held it).
    pub transpired_hu: u64,
    /// Drainage from the soil to the groundwater sink.
    pub drained_hu: u64,
    /// Free outflow through the border.
    pub boundary_out_hu: u64,
    /// Surface water written into the grid by `INIT` records (promotion of voxel water and of
    /// stored water).
    pub entered_surface_hu: u64,
    /// Soil water written by `INIT` records (the baseline moisture of new cells).
    pub entered_soil_hu: u64,
    /// Water added to existing cells (newly exposed voxel water, inflow).
    pub added_hu: u64,
    /// Water added to cells on request of the voxel water simulation ([`CouplingPort`]).
    pub exchange_in_hu: u64,
    /// Water taken from cells on request of the voxel water simulation.
    pub exchange_out_hu: u64,
    /// Surface water that left through `INIT` records (cells leaving the window).
    pub exited_surface_hu: u64,
    /// Soil water that left through `INIT` records.
    pub exited_soil_hu: u64,
    /// Surface plus soil water of the last applied tick.
    pub total_hu: u64,
    /// Broken identities.
    pub violations: Vec<String>,
}

/// Cumulative sediment balance per channel, in BU (1 um of bulk bed over a cell, 1.6e-7 m^3; a
/// voxel is 6250 BU). With `S` and `P` the suspended and pending sediment in the grid (a
/// [`HydroGpu::snapshot_sediment`]), `D` the voxels still owed to the world (`debt_voxels`) and
/// the counters below, every channel obeys the exact identity
///
/// `S + P + 6250 (D + added - removed) + border_out - border_in + exited_suspended +
/// exited_pending + abandoned = 0`
///
/// (nothing is created or lost; what leaves the window is counted).
#[derive(Clone, Debug, Default)]
pub struct SedimentLedger {
    /// Channels in use.
    pub channels: usize,
    /// Voxels removed from the world per channel (erosion).
    pub removed_voxels: [u64; MAX_CHANNELS],
    /// Voxels added to the world per channel (deposition).
    pub added_voxels: [u64; MAX_CHANNELS],
    /// Voxels still owed to the world per channel (positive: to add, negative: to remove).
    pub debt_voxels: [i64; MAX_CHANNELS],
    /// Suspended sediment that left through the window border, in BU.
    pub border_out_bu: [u64; MAX_CHANNELS],
    /// Suspended sediment fed in at the border margin where water flows in (the equilibrium
    /// load of the river), in BU.
    pub border_in_bu: [u64; MAX_CHANNELS],
    /// Suspended sediment of cells that left the window, in BU.
    pub exited_suspended_bu: [u64; MAX_CHANNELS],
    /// Pending bed change of cells that left the window, in BU (signed).
    pub exited_pending_bu: [i64; MAX_CHANNELS],
    /// Voxel debts that were given up, in BU (signed like the debt).
    pub abandoned_bu: [i64; MAX_CHANNELS],
    /// Debts waiting to be settled (cells).
    pub debt_cells: usize,
    /// Suspended sediment in the grid per channel in BU, as of the last
    /// [`HydroHandle::request_sediment_totals`] (otherwise 0).
    pub grid_suspended_bu: [u64; MAX_CHANNELS],
    /// Pending bed change in the grid per channel in BU (signed), as of the same snapshot.
    pub grid_pending_bu: [i64; MAX_CHANNELS],
}

/// The bed edits that follow the erosion: debts of whole voxels per cell and channel, settled by
/// a budgeted queue of chunk columns.
struct BedState {
    params: Arc<SedimentParams>,
    /// Voxels owed per cell (absolute cell coordinates) and channel; positive = deposit.
    debt: BTreeMap<(i32, i32), [i32; MAX_CHANNELS]>,
    /// Chunk columns with debts, FIFO, with the number of attempts that settled nothing.
    queue: VecDeque<((i32, i32), u32)>,
    queued: BTreeSet<(i32, i32)>,
    /// The round in progress (see [`BED_ROUND_TICKS`]): the columns that were queued when it
    /// started, the budget it may take, and how many of them were taken so far.
    round: BedRound,
    ledger: SedimentLedger,
    /// Chunks to wake for the granular simulation (moisture changes).
    wake: BTreeSet<ChunkPos>,
    /// Saturation of the last published moisture grid (slot order) and its origin slot.
    last_saturation: Vec<u8>,
    last_origin_slot: (u32, u32),
    /// Surface water elevation of the last published moisture grid (slot order).
    last_surface: Vec<i32>,
}

/// One round of bed edits, settled in `BED_ROUND_TICKS` slices (one per tick).
#[derive(Clone, Copy, Debug, Default)]
struct BedRound {
    /// Columns queued when the round started: only these are settled in the round.
    first_len: usize,
    /// Budget of the whole round, in columns.
    budget: usize,
    /// Columns taken so far in the round.
    taken: usize,
}

impl BedRound {
    /// Starts a round over a queue of `queued` columns.
    fn start(queued: usize) -> Self {
        Self {
            first_len: queued,
            budget: BED_BASE_COLUMNS * BED_ROUND_TICKS as usize + queued / 10,
            taken: 0,
        }
    }

    /// Columns the slice `k` (0-based, below `BED_ROUND_TICKS`) may take: the slices of a round
    /// add up to the budget exactly.
    fn slice(&self, k: u64) -> usize {
        let n = BED_ROUND_TICKS as usize;
        let k = k as usize;
        self.budget * (k + 1) / n - self.budget * k / n
    }
}

impl BedState {
    /// Cells of chunk column `cc` that owe voxels, in cell order.
    fn column_debts(&self, cc: (i32, i32)) -> Vec<((i32, i32), [i32; MAX_CHANNELS])> {
        let x0 = cc.0 * CELLS_PER_CHUNK;
        self.debt
            .range((x0, i32::MIN)..=(x0 + CELLS_PER_CHUNK - 1, i32::MAX))
            .filter(|entry| entry.0.1.div_euclid(CELLS_PER_CHUNK) == cc.1)
            .map(|(&c, &d)| (c, d))
            .collect()
    }

    fn debt_um(&self, cell: (i32, i32)) -> i32 {
        self.debt.get(&cell).map_or(0, |d| {
            d.iter().map(|&v| i64::from(v)).sum::<i64>() as i32 * VOXEL_BU as i32
        })
    }

    fn add_debt(&mut self, cell: (i32, i32), channel: usize, voxels: i32) {
        let e = self.debt.entry(cell).or_insert([0; MAX_CHANNELS]);
        e[channel] += voxels;
        if e.iter().all(|&v| v == 0) {
            self.debt.remove(&cell);
        }
        let cc = (
            cell.0.div_euclid(CELLS_PER_CHUNK),
            cell.1.div_euclid(CELLS_PER_CHUNK),
        );
        if self.debt.contains_key(&cell) && self.queued.insert(cc) {
            self.queue.push_back((cc, 0));
        }
    }
}

struct ColumnState {
    ready: bool,
    ever_ready: bool,
    lowest_ground_chunk: i32,
    /// Chunks of the column that were loaded when it was last scanned (`u32::MAX`: never
    /// scanned). A column that is not ready is scanned again when this changes.
    loaded_chunks: u32,
}

struct ExitCell {
    /// Index of the cell's record in the update list (and so in the gathered readback).
    index: usize,
    cell: (i32, i32),
}

#[derive(Default)]
struct TickRecord {
    tick: u64,
    /// Origin of the window when the tick was submitted.
    origin: Option<(i32, i32)>,
    /// `INIT` records of the update list.
    init_records: usize,
    entered_surface_hu: u64,
    entered_soil_hu: u64,
    added_hu: u64,
    exchange_in_hu: u64,
    exchange_out_hu: u64,
    inflow_hu: u64,
    gathered: usize,
    exits: Vec<ExitCell>,
}

struct InFlight {
    gpu: PendingTick,
    record: TickRecord,
}

/// Water held outside the grid per cell (absolute cell coordinates), in W, with a cached total
/// and a generation that changes with every mutation (so publishing it can be skipped).
#[derive(Default)]
struct WaterStore {
    map: BTreeMap<(i32, i32), u64>,
    total_w: u64,
    generation: u64,
}

impl WaterStore {
    fn remove(&mut self, cell: &(i32, i32)) -> Option<u64> {
        let v = self.map.remove(cell);
        if let Some(w) = v {
            self.total_w -= w;
            self.generation += 1;
        }
        v
    }

    fn insert(&mut self, cell: (i32, i32), w: u64) {
        if let Some(old) = self.map.insert(cell, w) {
            self.total_w -= old;
        }
        self.total_w += w;
        self.generation += 1;
    }

    fn add(&mut self, cell: (i32, i32), w: u64) {
        *self.map.entry(cell).or_insert(0) += w;
        self.total_w += w;
        self.generation += 1;
    }

    fn contains_key(&self, cell: &(i32, i32)) -> bool {
        self.map.contains_key(cell)
    }

    fn total_w(&self) -> u64 {
        self.total_w
    }

    fn generation(&self) -> u64 {
        self.generation
    }

    fn iter(&self) -> impl Iterator<Item = (&(i32, i32), &u64)> {
        self.map.iter()
    }
}

/// Time per section of the tick (profiling aid, logged at debug level).
#[derive(Default)]
struct Prof {
    last: Option<Instant>,
    /// Sections of the tick in progress.
    cur_ms: [f64; 10],
    sum_ms: [f64; 10],
    max_ms: [f64; 10],
    ticks: u32,
}

impl Prof {
    const NAMES: [&'static str; 10] = [
        "collect", "scroll", "dirty", "rescan", "weather", "upload", "step", "minimap", "publish",
        "other",
    ];

    fn start(&mut self) {
        self.last = Some(Instant::now());
    }

    fn mark(&mut self, section: usize) {
        if let Some(l) = self.last {
            let ms = l.elapsed().as_secs_f64() * 1.0e3;
            self.cur_ms[section] = ms;
            self.sum_ms[section] += ms;
            self.max_ms[section] = self.max_ms[section].max(ms);
        }
        self.last = Some(Instant::now());
    }

    /// Logs the sections of the tick just finished when its CPU time was over `SLOW_TICK_MS`
    /// (the timeline of the spikes in the perf logs).
    fn report_if_slow(&self, tick: u64, cpu_ms: f64) {
        if cpu_ms < SLOW_TICK_MS {
            return;
        }
        let text: Vec<String> = Self::NAMES
            .iter()
            .zip(&self.cur_ms)
            .filter(|(_, ms)| **ms >= 0.5)
            .map(|(name, ms)| format!("{name}={ms:.1}"))
            .collect();
        tracing::info!(
            tick,
            cpu_ms = format!("{cpu_ms:.1}"),
            sections = text.join(" "),
            "hydro slow tick"
        );
    }

    fn report(&mut self) {
        self.ticks += 1;
        if self.ticks < 400 {
            return;
        }
        let n = f64::from(self.ticks);
        let text: Vec<String> = Self::NAMES
            .iter()
            .zip(self.sum_ms.iter().zip(&self.max_ms))
            .map(|(name, (sum, max))| format!("{name} {:.2}/{:.1}", sum / n, max))
            .collect();
        tracing::debug!(
            "hydro cpu ms (mean/max) over {} ticks: {}",
            self.ticks,
            text.join(", ")
        );
        *self = Self::default();
    }
}

/// Which couplings to the climate are on (all by default). Switching one off is a diagnostic
/// (`--set climate_field=0` and friends in the app): the hydro then behaves as without it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClimateSwitches {
    /// Rain, snowmelt and evaporation from the climate's field (off: the uniform rates).
    pub field: bool,
    /// Posting the water that fell and evaporated back per block.
    pub flows: bool,
    /// Aligning the window to 16 cells and the scroll rule that goes with it.
    pub align: bool,
    /// Posting the window to the climate.
    pub window: bool,
}

impl Default for ClimateSwitches {
    fn default() -> Self {
        Self {
            field: true,
            flows: true,
            align: true,
            window: true,
        }
    }
}

/// Hydro window and shallow water as a simulation subsystem.
pub struct Hydro {
    cfg: HydroConfig,
    seed: u64,
    gpu: HydroGpu,
    tables: Option<MaterialTables>,
    weather: Weather,
    /// The climate (rain and snowmelt as a field, evaporation demand, the storm schedule), if
    /// one is attached: it then replaces `weather`.
    climate: Option<ClimatePort>,
    /// Which couplings to the climate are on (all, unless a diagnostic switches some off).
    coupling_switches: ClimateSwitches,
    /// What the GPU holds of the climate's field: its version and the origin it was laid out for.
    climate_applied: Option<(u64, (i32, i32))>,
    /// The window last posted to the climate.
    climate_window: Option<ClimateWindow>,
    /// Whether the transpiration lane of the GPU's source field holds anything (it is then
    /// rewritten every tick until it is all zero again).
    transpiration_applied: bool,
    /// The root cohesion field of the plants (M7a task D), if one is attached.
    roots: Option<Arc<dyn RootCohesion>>,
    /// A lock-free copy of `roots` taken at the start of the tick.
    roots_now: Option<Arc<dyn RootCohesion>>,
    /// The root bits (see `sediment::root_flag_bits`, unshifted) the GPU holds per slot.
    root_bits: Vec<u8>,
    /// Per block of 16 x 16 cells: the signature of the roots at the last refresh.
    root_blocks: BTreeMap<(i32, i32), u64>,
    /// Where the refresh of the roots goes on (an index into the blocks of the window).
    root_cursor: usize,
    shared: Arc<Mutex<Shared>>,
    inflow_source: Arc<dyn InflowSource>,
    inflow: InflowState,
    rain_history: RainHistory,
    /// Cells per side.
    n: i32,
    /// Absolute cell coordinates of local cell (0, 0); a multiple of 8.
    origin: Option<(i32, i32)>,
    columns: BTreeMap<(i32, i32), ColumnState>,
    /// Chunk columns that are not ready, nearest to the window centre first (rebuilt when the
    /// window scrolls).
    watch: Vec<(i32, i32)>,
    watch_cursor: usize,
    /// The grid was never written (all cells are blocked).
    fresh_grid: bool,
    /// Loaded chunks of the world at the last readiness check.
    last_loaded_total: usize,
    /// Ground height per slot in um (CPU mirror of the GPU).
    ground_um: Vec<i32>,
    /// Soil capacity per slot in HU as last sent to the GPU (CPU mirror, includes the hold).
    soil_cap_hu: Vec<u32>,
    /// Cells whose ground an edit raised over soil that held more water than the new top
    /// allows: `(ground um before the raise, soil capacity HU before it)`. While the ground
    /// stays above the base the cell keeps that capacity, so the soil water stays buried
    /// under the block instead of surfacing on it. Entries survive the cell leaving the window
    /// and are part of the checkpoint.
    sealed: BTreeMap<(i32, i32), (i32, u32)>,
    /// Chunk versions at the time their column was scanned.
    versions: FxHashMap<ChunkPos, u64>,
    /// Water outside the grid per cell, in W.
    store: WaterStore,
    /// Chunk columns that left the window with water in the store, waiting to be written into
    /// the voxels, and the set of the same.
    demote_queue: VecDeque<(i32, i32)>,
    demote_queued: BTreeSet<(i32, i32)>,
    /// Changed chunk columns not yet rescanned (see `MAX_RESCANS_PER_TICK`).
    dirty_backlog: BTreeSet<(i32, i32)>,
    ledger: Ledger,
    /// Chunk columns whose sky-exposed voxel water is stale (the checkpoint owns it).
    superseded: BTreeSet<(i32, i32)>,
    /// Soil moisture of columns that left the window or were loaded from a checkpoint.
    soil_store: BTreeMap<(i32, i32), SoilColumn>,
    /// Generation of the store as last published to the handle.
    published_store_generation: u64,
    in_flight: Option<InFlight>,
    /// Mailbox to the voxel water simulation, if any.
    coupling: Option<CouplingPort>,
    /// Fastest wave signal of the cells that moved in the last tick (mm/s).
    last_wave_mm_s: u32,
    last_max_speed_mm_s: u32,
    last_output: TickOutput,
    /// Cells were written this tick: run every tile.
    force_active: bool,
    substeps: u32,
    last_warning_tick: u64,
    stopped: bool,
    summary_gpu_ms_max: f32,
    summary_cpu_ms_max: f64,
    prof: Prof,
    bed: Option<BedState>,
    moisture: Arc<MoistureField>,
}

impl Hydro {
    /// Creates the subsystem on a shared device. `seed` is the world seed (weather and the
    /// dither of fractional rates). Take the handle before boxing.
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        cfg: HydroConfig,
        seed: u64,
    ) -> Result<(Self, HydroHandle), HydroError> {
        cfg.validate()?;
        let gpu = HydroGpu::new(device.clone(), queue.clone(), cfg.window_cells);
        let shared = Arc::new(Mutex::new(Shared {
            enabled: true,
            device: Some((device, queue)),
            ..Shared::default()
        }));
        let n = cfg.window_cells as usize;
        let hydro = Self {
            weather: Weather::new(cfg.weather.clone(), seed),
            climate: None,
            coupling_switches: ClimateSwitches::default(),
            climate_applied: None,
            climate_window: None,
            transpiration_applied: false,
            roots: None,
            roots_now: None,
            root_bits: vec![0; n * n],
            root_blocks: BTreeMap::new(),
            root_cursor: 0,
            cfg,
            seed,
            gpu,
            tables: None,
            shared: shared.clone(),
            inflow_source: Arc::new(NoInflow),
            inflow: InflowState::default(),
            rain_history: RainHistory::new(20_000),
            n: n as i32,
            origin: None,
            columns: BTreeMap::new(),
            watch: Vec::new(),
            watch_cursor: 0,
            fresh_grid: true,
            last_loaded_total: usize::MAX,
            ground_um: vec![0; n * n],
            soil_cap_hu: vec![0; n * n],
            sealed: BTreeMap::new(),
            versions: FxHashMap::default(),
            store: WaterStore::default(),
            demote_queue: VecDeque::new(),
            demote_queued: BTreeSet::new(),
            dirty_backlog: BTreeSet::new(),
            ledger: Ledger::default(),
            superseded: BTreeSet::new(),
            soil_store: BTreeMap::new(),
            published_store_generation: u64::MAX,
            in_flight: None,
            coupling: None,
            last_wave_mm_s: 0,
            last_max_speed_mm_s: 0,
            last_output: TickOutput::default(),
            force_active: true,
            substeps: 1,
            last_warning_tick: 0,
            stopped: false,
            summary_gpu_ms_max: 0.0,
            summary_cpu_ms_max: 0.0,
            prof: Prof::default(),
            bed: None,
            moisture: Arc::new(MoistureField::default()),
        };
        let handle = HydroHandle {
            shared,
            moisture: hydro.moisture.clone(),
        };
        Ok((hydro, handle))
    }

    /// Connects the voxel water simulation (`cw_sim_fluid3d`): the hydro reports the watched
    /// cells and applies the exchange requests at the start of every tick.
    pub fn set_coupling(&mut self, port: CouplingPort) {
        self.coupling = Some(port);
    }

    /// Connects the climate (M7a task A, ADR 0007): the hydro takes rain, snowmelt and the
    /// evaporation demand from its per-block field instead of the built-in storm schedule,
    /// reports what really fell and evaporated per block, and aligns its window to half a block
    /// (16 cells) so that every GPU tile lies in one block.
    pub fn set_climate(&mut self, port: ClimatePort) {
        port.attach_hydro();
        self.climate = Some(port);
    }

    /// Connects the root cohesion of the plants (M7a task D): the roots raise the critical shear
    /// stress of the soil surface of their cells (`sediment::ROOT_TAU_PER_PA` per Pa of
    /// cohesion), for the bed and for bank faces, so vegetated ground erodes less. The field is
    /// sampled when a cell enters the window and later by a walk over the 16 x 16 cell blocks
    /// of the window (8 per tick) that samples those whose `columns_signature` changed; only
    /// the cells whose bits changed are uploaded.
    pub fn set_root_cohesion(&mut self, field: Arc<dyn RootCohesion>) {
        self.roots = Some(field);
        self.root_blocks.clear();
    }

    /// Switches single couplings to the climate off, to find which one costs (diagnostics).
    pub fn set_climate_switches(&mut self, switches: ClimateSwitches) {
        self.coupling_switches = switches;
    }

    /// Sets where the rivers are (call before the first tick).
    pub fn set_inflow_source(&mut self, source: Arc<dyn InflowSource>) {
        self.inflow_source = source;
    }

    /// Loads water that was stored next to the voxels by an earlier run.
    pub fn load_store(&mut self, entries: &[StoreEntry]) {
        for &(x, z, w) in entries {
            self.store.add((x, z), w);
        }
    }

    /// Loads a state written by [`HydroState::encode`] (see [`HydroHandle::take_checkpoint`]).
    /// Call before the first tick; it replaces the water store.
    pub fn load_state(&mut self, bytes: &[u8]) -> Result<(), crate::persist::StateError> {
        let state = HydroState::decode(bytes)?;
        self.store = WaterStore::default();
        for (cell, w) in state.water {
            self.store.add(cell, w);
        }
        self.superseded = state.superseded;
        self.soil_store = state.soil;
        self.sealed = state.sealed;
        Ok(())
    }

    /// Soil water in HU for a cell that enters the window: what it held when it left, or the
    /// baseline saturation.
    fn entry_soil(&self, cell: (i32, i32), cap_hu: u32) -> u32 {
        let col = (
            cell.0.div_euclid(CELLS_PER_CHUNK),
            cell.1.div_euclid(CELLS_PER_CHUNK),
        );
        let idx = (cell.1.rem_euclid(CELLS_PER_CHUNK) * CELLS_PER_CHUNK
            + cell.0.rem_euclid(CELLS_PER_CHUNK)) as usize;
        match self.soil_store.get(&col).map(|c| c[idx]) {
            Some(v) if v != SOIL_UNKNOWN => v,
            _ => (self.cfg.entry_saturation * f64::from(cap_hu)) as u32,
        }
    }

    fn remember_soil(&mut self, cell: (i32, i32), soil_hu: u32) {
        let col = (
            cell.0.div_euclid(CELLS_PER_CHUNK),
            cell.1.div_euclid(CELLS_PER_CHUNK),
        );
        let idx = (cell.1.rem_euclid(CELLS_PER_CHUNK) * CELLS_PER_CHUNK
            + cell.0.rem_euclid(CELLS_PER_CHUNK)) as usize;
        self.soil_store
            .entry(col)
            .or_insert([SOIL_UNKNOWN; crate::columns::CELLS_PER_COLUMN])[idx] = soil_hu;
    }

    /// The state to write next to an autosave: everything held outside the voxels plus the water
    /// and soil moisture of the window as of the last applied tick.
    fn encode_state(&mut self) -> Vec<u8> {
        let mut st = HydroState {
            water: self.store.iter().map(|(&c, &w)| (c, w)).collect(),
            superseded: self.superseded.clone(),
            soil: self.soil_store.clone(),
            sealed: self.sealed.clone(),
        };
        if self.origin.is_some() {
            match self.gpu.snapshot() {
                Ok(snap) => {
                    for (&cc, state) in &self.columns {
                        if !state.ever_ready {
                            continue;
                        }
                        st.superseded.insert(cc);
                        let mut col = st
                            .soil
                            .get(&cc)
                            .copied()
                            .unwrap_or([SOIL_UNKNOWN; crate::columns::CELLS_PER_COLUMN]);
                        for (cx, cz, lx, lz) in Self::column_cells(cc.0, cc.1) {
                            let slot = self.slot(cx, cz) as usize;
                            let depth = snap.depth_hu[slot].max(0) as u64;
                            if depth > 0 {
                                *st.water.entry((cx, cz)).or_insert(0) += depth * W_PER_HU;
                            }
                            col[(lz * CELLS_PER_CHUNK + lx) as usize] = snap.soil_w_hu[slot];
                        }
                        st.soil.insert(cc, col);
                    }
                }
                Err(e) => tracing::error!("hydro checkpoint: {e}"),
            }
        }
        st.encode()
    }

    /// The cumulative water balance.
    pub fn ledger(&self) -> &Ledger {
        &self.ledger
    }

    /// The cumulative sediment balance (all zero when erosion is off or not started).
    pub fn sediment_ledger(&self) -> SedimentLedger {
        self.bed
            .as_ref()
            .map(|b| {
                let mut l = b.ledger.clone();
                l.debt_cells = b.debt.len();
                for d in b.debt.values() {
                    for (c, &v) in d.iter().enumerate() {
                        l.debt_voxels[c] += i64::from(v);
                    }
                }
                l
            })
            .unwrap_or_default()
    }

    /// A blocking copy of the sediment state of the grid (suspended and pending bed per cell
    /// and channel); empty when erosion is off.
    pub fn sediment_snapshot(&self) -> Result<crate::gpu::SedimentSnapshot, HydroError> {
        self.gpu.snapshot_sediment()
    }

    /// Voxel debts per cell (absolute cell coordinates) and channel, for tests.
    pub fn bed_debts(&self) -> Vec<((i32, i32), [i32; MAX_CHANNELS])> {
        self.bed
            .as_ref()
            .map(|b| b.debt.iter().map(|(&c, &d)| (c, d)).collect())
            .unwrap_or_default()
    }

    /// The sediment channels (granular materials), once the first tick has run.
    pub fn sediment_params(&self) -> Option<Arc<SedimentParams>> {
        self.bed.as_ref().map(|b| b.params.clone())
    }

    /// Water held outside the grid in W.
    pub fn store_total_w(&self) -> u64 {
        self.store.total_w()
    }

    fn slot(&self, cx: i32, cz: i32) -> u32 {
        (cz.rem_euclid(self.n) * self.n + cx.rem_euclid(self.n)) as u32
    }

    fn origin_slot(&self) -> (u32, u32) {
        match self.origin {
            Some((ox, oz)) => (ox.rem_euclid(self.n) as u32, oz.rem_euclid(self.n) as u32),
            None => (0, 0),
        }
    }

    fn soil_cap_voxels(&self) -> i32 {
        (self.cfg.soil_depth_cap_m / f64::from(cw_core::consts::VOXEL_SIZE_M)).round() as i32
    }

    /// Puts the climate's field on the GPU laid out for the current window (when the field or
    /// the origin changed, or while the plants' `demand` for transpiration is not zero), or
    /// returns the GPU to the uniform rates. The demand of a block in HU becomes an expected
    /// depth per cell of the block (spread over the cells of the block that lie in the window).
    fn sync_climate_field(&mut self, use_field: bool, demand: &[((i32, i32), u64)]) {
        let Some(port) = &self.climate else { return };
        if !use_field {
            if self.climate_applied.take().is_some() {
                self.gpu.set_source_field(None, &[]);
            }
            self.transpiration_applied = false;
            return;
        }
        let Some(origin) = self.origin else { return };
        let field = port.field();
        let current = self.climate_applied == Some((field.version, origin));
        if current && demand.is_empty() && !self.transpiration_applied {
            return;
        }
        let window = ClimateWindow {
            origin_cell: origin,
            cells: self.n,
        };
        let (first, nb) = (window.first_block(), window.blocks());
        let demand: BTreeMap<(i32, i32), u64> = demand.iter().copied().collect();
        let mut values = Vec::with_capacity((nb.0 * nb.1) as usize);
        for bz in 0..nb.1 {
            for bx in 0..nb.0 {
                let block = (first.0 + bx, first.1 + bz);
                let [liquid, evap] = field
                    .index(block)
                    .map_or([0.0, 0.0], |i| [field.liquid_um[i], field.evap_um[i]]);
                // Cells of the block inside the window.
                let overlap = |b: i32, o: i32| -> i64 {
                    let lo = (b * BLOCK_CELLS).max(o);
                    let hi = ((b + 1) * BLOCK_CELLS).min(o + self.n);
                    i64::from((hi - lo).max(0))
                };
                let cells = overlap(block.0, origin.0) * overlap(block.1, origin.1);
                let transp = match demand.get(&block) {
                    Some(&hu) if cells > 0 => (hu as f64 / cells as f64) as f32,
                    _ => 0.0,
                };
                values.push([liquid, evap, transp]);
            }
        }
        let offset = (
            origin.0.rem_euclid(BLOCK_CELLS) as u32,
            origin.1.rem_euclid(BLOCK_CELLS) as u32,
        );
        self.gpu
            .set_source_field(Some((offset, nb.0 as u32)), &values);
        self.climate_applied = Some((field.version, origin));
        self.transpiration_applied = !demand.is_empty();
    }

    /// Posts the rain and evaporation of a finished tick to the climate, per block, from the
    /// per-tile counters of the GPU (a 16 x 16 tile lies inside one block because the window
    /// origin is a multiple of 16 cells).
    fn post_climate_flows(&mut self, out: &TickOutput, origin: Option<(i32, i32)>) {
        let (Some(port), Some((ox, oz))) = (&self.climate, origin) else {
            return;
        };
        if !self.coupling_switches.flows {
            return;
        }
        if out.tile_sources.is_empty() {
            return;
        }
        let tiles = out.tiles_per_side as i32;
        let mut per_block: BTreeMap<(i32, i32), BlockFlow> = BTreeMap::new();
        let (mut rain, mut evap, mut transp) = (0u64, 0u64, 0u64);
        for (t, s) in out.tile_sources.iter().enumerate() {
            if s[0] == 0 && s[1] == 0 && s[2] == 0 {
                continue;
            }
            let (tx, tz) = (t as i32 % tiles, t as i32 / tiles);
            let block = (block_of_cell(ox + tx * 16), block_of_cell(oz + tz * 16));
            let f = per_block.entry(block).or_insert(BlockFlow {
                block,
                ..BlockFlow::default()
            });
            f.liquid_hu += u64::from(s[0]);
            f.evaporated_hu += u64::from(s[1]);
            f.transpired_hu += u64::from(s[2]);
            rain += u64::from(s[0]);
            evap += u64::from(s[1]);
            transp += u64::from(s[2]);
        }
        port.post_flows(per_block.into_values());
        if rain != out.counters.rain_hu
            || evap != out.counters.evaporated_hu
            || transp != out.counters.transpired_hu
        {
            self.violation(format!(
                "the per-tile source counters ({rain} HU rain, {evap} HU evaporated, {transp} HU transpired) differ from the totals ({}, {}, {})",
                out.counters.rain_hu, out.counters.evaporated_hu, out.counters.transpired_hu
            ));
        }
    }

    fn publish(&mut self, t: u64, rain_m_s: f64, storm: bool) {
        let to_m3 = |hu: u64| hu as f64 * HU_M3;
        let blocked = self.columns.values().filter(|c| !c.ready).count();
        let origin_cell = self.origin;
        let stats = HydroStats {
            tick: t,
            origin_cell,
            surface_m3: to_m3(self.last_output.totals.surface_hu),
            soil_m3: to_m3(self.last_output.totals.soil_hu),
            store_m3: self.store_total_w() as f64 / W_PER_HU as f64 * HU_M3,
            max_depth_m: f64::from(self.last_output.totals.max_depth_um) * 1.0e-6,
            max_speed_m_s: f64::from(self.last_output.totals.max_speed_mm_s) * 1.0e-3,
            wet_cells: self.last_output.totals.wet_cells,
            substeps: self.substeps,
            gpu_ms: self.last_output.gpu_ms,
            cpu_ms: 0.0,
            rain_mm_h: rain_m_s * 3.6e6,
            storm_active: storm,
            rain_m3: to_m3(self.ledger.rain_hu),
            evaporated_m3: to_m3(self.ledger.evaporated_hu),
            transpired_m3: to_m3(self.ledger.transpired_hu),
            drained_m3: to_m3(self.ledger.drained_hu),
            boundary_out_m3: to_m3(self.ledger.boundary_out_hu),
            inflow_m3: to_m3(self.ledger.inflow_hu),
            columns: self.columns.len(),
            blocked_columns: blocked,
            river_crossings: self.inflow.crossings.len(),
            ledger_ok: self.ledger.violations.is_empty(),
            violation: self.ledger.violations.first().cloned(),
        };
        let view = origin_cell.map(|oc| GridView {
            buffers: self.gpu.buffers(),
            origin_cell: oc,
            origin_slot: self.origin_slot(),
            cells: self.n as u32,
            cell_size_m: CELL_SIZE_M,
        });
        let store: Option<Vec<StoreEntry>> = (self.store.generation()
            != self.published_store_generation
            && (self.demote_queue.is_empty() || t.is_multiple_of(20)))
        .then(|| self.store.iter().map(|(&(x, z), &w)| (x, z, w)).collect());
        self.published_store_generation = self.store.generation();
        let ledger = self.ledger.clone();
        let sediment = self.sediment_ledger();
        let mut s = lock(&self.shared);
        s.stats = stats;
        s.view = view;
        let totals = (s.sediment.grid_suspended_bu, s.sediment.grid_pending_bu);
        s.sediment = sediment;
        if s.sediment.grid_suspended_bu == [0; MAX_CHANNELS] {
            (s.sediment.grid_suspended_bu, s.sediment.grid_pending_bu) = totals;
        }
        if let Some(store) = store {
            s.store = store;
        }
        s.ledger = ledger;
    }

    fn violation(&mut self, text: String) {
        tracing::error!("hydro ledger: {text}");
        if self.ledger.violations.len() < MAX_VIOLATIONS {
            self.ledger.violations.push(text);
        }
    }

    /// Applies the results of the tick that is in flight: statistics, ledger and the demotion of
    /// the cells that left the window.
    fn collect_previous(&mut self) {
        let Some(InFlight { gpu, record }) = self.in_flight.take() else {
            return;
        };
        let out = match self.gpu.finish(gpu) {
            Ok(o) => o,
            Err(e) => {
                tracing::error!("hydro readback failed: {e}");
                return;
            }
        };
        self.collect_sediment(&out, &record);
        // Cells that left the window in that tick.
        let mut exited_surface = 0u64;
        let mut exited_soil = 0u64;
        if record.gathered > 0 {
            match self.gpu.read_gathered(record.gathered) {
                Ok(gathered) => {
                    // The water waits in the store (cells are walls for the grid) until
                    // `process_demotions` writes it into the voxels, a few columns per tick.
                    let mut wet: BTreeSet<(i32, i32)> = BTreeSet::new();
                    for e in &record.exits {
                        let (depth, soil) = gathered[e.index];
                        exited_surface += depth.max(0) as u64;
                        exited_soil += u64::from(soil);
                        self.remember_soil(e.cell, soil);
                        if depth > 0 {
                            self.store.add(e.cell, depth as u64 * W_PER_HU);
                        }
                        if self.store.contains_key(&e.cell) {
                            wet.insert((
                                e.cell.0.div_euclid(CELLS_PER_CHUNK),
                                e.cell.1.div_euclid(CELLS_PER_CHUNK),
                            ));
                        }
                    }
                    for cc in wet {
                        if self.demote_queued.insert(cc) {
                            self.demote_queue.push_back(cc);
                        }
                    }
                }
                Err(e) => tracing::error!("hydro gather failed: {e}"),
            }
            self.collect_sediment_exits(record.init_records);
        }
        // Ledger identity of the applied tick.
        let c = out.counters;
        let total = out.totals.surface_hu + out.totals.soil_hu;
        let expected = (self.ledger.total_hu
            + record.entered_surface_hu
            + record.entered_soil_hu
            + record.added_hu
            + record.exchange_in_hu
            + c.rain_hu)
            .checked_sub(
                exited_surface
                    + exited_soil
                    + c.evaporated_hu
                    + c.transpired_hu
                    + c.drained_hu
                    + c.boundary_out_hu
                    + record.exchange_out_hu,
            );
        if expected != Some(total) {
            self.violation(format!(
                "tick {}: grid holds {} HU, ledger expects {:?} (entered {}, added {}, exited {}, rain {}, evaporated {}, transpired {}, drained {}, out {})",
                record.tick,
                total,
                expected,
                record.entered_surface_hu + record.entered_soil_hu,
                record.added_hu,
                exited_surface + exited_soil,
                c.rain_hu,
                c.evaporated_hu,
                c.transpired_hu,
                c.drained_hu,
                c.boundary_out_hu
            ));
        }
        if out.totals.negative_cells > 0 {
            self.violation(format!(
                "tick {}: {} cells with negative depth",
                record.tick, out.totals.negative_cells
            ));
        }
        let l = &mut self.ledger;
        l.ticks_applied += 1;
        l.rain_hu += c.rain_hu;
        l.inflow_hu += record.inflow_hu;
        l.evaporated_hu += c.evaporated_hu;
        l.transpired_hu += c.transpired_hu;
        l.drained_hu += c.drained_hu;
        l.boundary_out_hu += c.boundary_out_hu;
        l.entered_surface_hu += record.entered_surface_hu;
        l.entered_soil_hu += record.entered_soil_hu;
        l.added_hu += record.added_hu;
        l.exchange_in_hu += record.exchange_in_hu;
        l.exchange_out_hu += record.exchange_out_hu;
        l.exited_surface_hu += exited_surface;
        l.exited_soil_hu += exited_soil;
        l.total_hu = total;
        self.post_climate_flows(&out, record.origin);
        self.last_wave_mm_s = out.totals.max_wave_mm_s;
        self.last_max_speed_mm_s = out.totals.max_speed_mm_s;
        if let Some(ms) = out.gpu_ms {
            self.summary_gpu_ms_max = self.summary_gpu_ms_max.max(ms);
        }
        self.last_output = out;
    }

    /// Applies the sediment results of a tick: border outflow, the whole voxels of bed change
    /// the cells reached (they become debts of the world), and the soil moisture mirror.
    fn collect_sediment(&mut self, out: &TickOutput, record: &TickRecord) {
        let Some(bed) = self.bed.as_mut() else {
            return;
        };
        if let Some(sed) = &out.sediment {
            for (c, &b) in sed.border_out_bu.iter().enumerate() {
                bed.ledger.border_out_bu[c] += b;
            }
            for (c, &b) in sed.border_in_bu.iter().enumerate() {
                bed.ledger.border_in_bu[c] += b;
            }
            if let Some((ox, oz)) = record.origin {
                for commit in &sed.commits {
                    let cell = (ox + commit.local.0 as i32, oz + commit.local.1 as i32);
                    for c in 0..bed.params.len() {
                        let v = commit.voxels(c);
                        if v != 0 {
                            bed.add_debt(cell, c, v);
                        }
                    }
                }
            }
        }
        if let (Some(sat), Some((ox, oz))) = (&out.moisture, record.origin) {
            let n = self.n as u32;
            let slot = (ox.rem_euclid(self.n) as u32, oz.rem_euclid(self.n) as u32);
            // Wake the voxels at the ground of cells whose saturation changed a lot while the
            // soil is wetter than field capacity (pore pressure matters there).
            if bed.last_saturation.len() == sat.len() && bed.last_origin_slot == slot {
                let wet = (255.0 * 0.5) as u8;
                for (i, (&new, &old)) in sat.iter().zip(&bed.last_saturation).enumerate() {
                    if new.abs_diff(old) >= SATURATION_WAKE_DELTA && new.max(old) > wet {
                        let (sx, sz) = (i as u32 % n, i as u32 / n);
                        let lx = (sx + n - slot.0) % n;
                        let lz = (sz + n - slot.1) % n;
                        let (cx, cz) = (ox + lx as i32, oz + lz as i32);
                        let y_vox = self.ground_um[i].div_euclid(cw_sim::units::VOXEL_UM);
                        bed.wake.insert(ChunkPos::new(
                            cx.div_euclid(CELLS_PER_CHUNK),
                            y_vox.div_euclid(cw_core::consts::CHUNK_SIZE),
                            cz.div_euclid(CELLS_PER_CHUNK),
                        ));
                    }
                }
            }
            let surface = out.water_surface_um.clone().unwrap_or_default();
            // Drawdown: where the surface water fell (or left) over soil that is wetter than
            // field capacity, the face above it loses the thrust and buoyancy of the water; wake
            // the chunks at the ground and 1.6 m above it (the crest of a bank).
            if surface.len() == sat.len()
                && bed.last_surface.len() == sat.len()
                && bed.last_origin_slot == slot
            {
                let wet = (255.0 * 0.5) as u8;
                for (i, (&new, &old)) in surface.iter().zip(&bed.last_surface).enumerate() {
                    if old != NO_SURFACE_WATER
                        && (new == NO_SURFACE_WATER || old - new >= DRAWDOWN_WAKE_UM)
                        && sat[i] > wet
                    {
                        let (sx, sz) = (i as u32 % n, i as u32 / n);
                        let lx = (sx + n - slot.0) % n;
                        let lz = (sz + n - slot.1) % n;
                        let (cx, cz) = (ox + lx as i32, oz + lz as i32);
                        let y_vox = self.ground_um[i].div_euclid(cw_sim::units::VOXEL_UM);
                        for dy in [0, DRAWDOWN_WAKE_RISE_VOXELS] {
                            bed.wake.insert(ChunkPos::new(
                                cx.div_euclid(CELLS_PER_CHUNK),
                                (y_vox + dy).div_euclid(cw_core::consts::CHUNK_SIZE),
                                cz.div_euclid(CELLS_PER_CHUNK),
                            ));
                        }
                    }
                }
            }
            bed.last_surface.clone_from(&surface);
            bed.last_saturation.clone_from(sat);
            bed.last_origin_slot = slot;
            self.moisture.publish(MoistureGrid {
                water_surface_um: surface,
                origin_cell: (ox, oz),
                origin_slot: slot,
                cells: n,
                saturation: sat.clone(),
                tick: record.tick,
            });
        }
    }

    /// Reads what the cells of the last update batch carried away (suspended sediment and pending
    /// bed of cells that left the window).
    fn collect_sediment_exits(&mut self, init_records: usize) {
        if self.bed.is_none() {
            return;
        }
        match self.gpu.read_sediment_exits(init_records) {
            Ok(exits) => {
                if let Some(bed) = self.bed.as_mut() {
                    let l = &mut bed.ledger;
                    for (c, e) in exits.iter().enumerate() {
                        let SedimentExit {
                            suspended_bu,
                            pending_bu,
                        } = *e;
                        l.exited_suspended_bu[c] += suspended_bu;
                        l.exited_pending_bu[c] += pending_bu;
                    }
                }
            }
            Err(e) => tracing::error!("hydro sediment exits: {e}"),
        }
    }

    /// Settles the voxel debts of queued chunk columns: removes and adds voxels of the sediment
    /// channels in the world. At most `BED_BASE_COLUMNS` plus a tenth of the backlog per call
    /// (all with `all`); the budget depends only on the queue, never on timing. Columns that
    /// are not loaded wait; debts that can never be settled are given up after
    /// `BED_RETRY_LIMIT` attempts.
    fn process_bed_edits(&mut self, world: &mut VoxelWorld, all: bool, tick: u64) {
        let Some(tables) = self.tables.clone() else {
            return;
        };
        let Some(bed) = self.bed.as_mut() else {
            return;
        };
        // A round starts every `BED_ROUND_TICKS` ticks over the columns queued then; its budget
        // is taken in equal slices over the ticks of the round, in queue order, so that the same
        // columns are settled as in one batch, a few per tick (an edit wakes its chunk and the
        // 26 around it for the granular simulation, and a batch of 120 columns woke hundreds of
        // chunks at once).
        let k = tick % BED_ROUND_TICKS;
        if all {
            bed.round = BedRound {
                first_len: bed.queue.len(),
                budget: usize::MAX,
                taken: 0,
            };
        } else if k == 0 {
            bed.round = BedRound::start(bed.queue.len());
        }
        let (budget, first_len) = if all {
            (usize::MAX, bed.queue.len())
        } else {
            (bed.round.slice(k), bed.round.first_len)
        };
        if bed.queue.is_empty() || budget == 0 {
            return;
        }
        let params = bed.params.clone();
        let started = Instant::now();
        let mut taken = 0usize;
        let mut settled_voxels = 0u64;
        while taken < budget && (all && taken < first_len || !all && bed.round.taken < first_len) {
            let Some((cc, tries)) = bed.queue.pop_front() else {
                break;
            };
            bed.queued.remove(&cc);
            taken += 1;
            bed.round.taken += 1;
            let cells = bed.column_debts(cc);
            if cells.is_empty() {
                continue;
            }
            let mut profile = scan_column(world, &tables, cc.0, cc.1, 0);
            let mut progress = false;
            if profile.ready {
                for (cell, debt) in &cells {
                    let applied =
                        apply_bed_debt(world, &tables, &params, &mut profile, cell.0, cell.1, debt);
                    for c in 0..params.len() {
                        let a = applied[c];
                        if a == 0 {
                            continue;
                        }
                        progress = true;
                        settled_voxels += u64::from(a.unsigned_abs());
                        if a > 0 {
                            bed.ledger.added_voxels[c] += u64::from(a.unsigned_abs());
                        } else {
                            bed.ledger.removed_voxels[c] += u64::from(a.unsigned_abs());
                        }
                        // Debt goes down by what was applied (both signs).
                        if let Some(e) = bed.debt.get_mut(cell) {
                            e[c] -= a;
                        }
                    }
                    if bed
                        .debt
                        .get(cell)
                        .is_some_and(|e| e.iter().all(|&v| v == 0))
                    {
                        bed.debt.remove(cell);
                    }
                }
            }
            // Anything left in this chunk column waits for the next round.
            let left = !bed.column_debts(cc).is_empty();
            if left && !all {
                // A column that is not loaded waits without counting against the limit.
                let tries = if progress || !profile.ready {
                    0
                } else {
                    tries + 1
                };
                if tries >= BED_RETRY_LIMIT {
                    // Give up: voxels that cannot be removed stay, the bed returns to them.
                    let keys: Vec<(i32, i32)> =
                        bed.column_debts(cc).into_iter().map(|(c, _)| c).collect();
                    for k in keys {
                        if let Some(d) = bed.debt.remove(&k) {
                            for (c, &v) in d.iter().enumerate() {
                                bed.ledger.abandoned_bu[c] += i64::from(v) * VOXEL_BU;
                            }
                        }
                        // The ground of the cell follows the voxels again at its next rescan.
                        let cellcol = (
                            k.0.div_euclid(CELLS_PER_CHUNK),
                            k.1.div_euclid(CELLS_PER_CHUNK),
                        );
                        self.dirty_backlog.insert(cellcol);
                    }
                } else if bed.queued.insert(cc) {
                    bed.queue.push_back((cc, tries));
                }
            }
        }
        if settled_voxels > 0 {
            tracing::debug!(
                columns = taken,
                voxels = settled_voxels,
                backlog = bed.queue.len(),
                ms = started.elapsed().as_secs_f64() * 1.0e3,
                "hydro bed edits"
            );
        }
    }

    /// Writes the water of queued chunk columns (cells that left the window) into the world.
    /// At most `DEMOTE_BASE_COLUMNS` plus a tenth of the backlog per call, or all of them with
    /// `all`. The budget depends only on the queue, so results do not depend on timing. Columns
    /// that are in the window again are skipped: their water was promoted from the store.
    fn process_demotions(&mut self, world: &mut VoxelWorld, all: bool) {
        let budget = if all {
            usize::MAX
        } else {
            DEMOTE_BASE_COLUMNS + self.demote_queue.len() / 10
        };
        let started = Instant::now();
        let mut by_column: ColumnWater = BTreeMap::new();
        let mut taken = 0usize;
        while taken < budget {
            let Some(cc) = self.demote_queue.pop_front() else {
                break;
            };
            self.demote_queued.remove(&cc);
            if self.columns.contains_key(&cc) {
                continue;
            }
            taken += 1;
            let cells: Vec<((i32, i32), u64)> = Self::column_cells(cc.0, cc.1)
                .filter(|&(cx, cz, _, _)| self.store.contains_key(&(cx, cz)))
                .map(|(cx, cz, _, _)| ((cx, cz), 0))
                .collect();
            if !cells.is_empty() {
                by_column.insert(cc, cells);
            }
        }
        if by_column.is_empty() {
            return;
        }
        let n = by_column.len();
        self.demote_columns(world, by_column);
        tracing::debug!(
            columns = n,
            backlog = self.demote_queue.len(),
            ms = started.elapsed().as_secs_f64() * 1.0e3,
            "hydro demote"
        );
    }

    /// Writes the water of cells that left the window into the world, or into the store.
    fn demote_columns(&mut self, world: &mut VoxelWorld, by_column: ColumnWater) {
        let Some(tables) = self.tables.clone() else {
            return;
        };
        let soil_cap = self.soil_cap_voxels();
        let keys: Vec<(i32, i32)> = by_column.keys().copied().collect();
        let world_ref: &VoxelWorld = world;
        let profiles: Vec<ColumnProfile> = keys
            .par_iter()
            .map(|&(ccx, ccz)| scan_column(world_ref, &tables, ccx, ccz, soil_cap))
            .collect();
        for (profile, key) in profiles.iter().zip(&keys) {
            for &(cell, depth_hu) in &by_column[key] {
                let remainder = self.store.remove(&cell).unwrap_or(0);
                let w = depth_hu * W_PER_HU + remainder;
                if w == 0 {
                    continue;
                }
                match pour_cell(world, &tables, profile, cell.0, cell.1, w) {
                    Some(res) => {
                        let budget = w + res.replaced_w;
                        let left = budget.saturating_sub(res.placed_w);
                        if left > 0 {
                            self.store.insert(cell, left);
                        }
                    }
                    None => {
                        self.store.insert(cell, w);
                    }
                }
            }
        }
    }

    fn column_cells(ccx: i32, ccz: i32) -> impl Iterator<Item = (i32, i32, i32, i32)> {
        (0..CELLS_PER_CHUNK).flat_map(move |lz| {
            (0..CELLS_PER_CHUNK).map(move |lx| {
                (
                    ccx * CELLS_PER_CHUNK + lx,
                    ccz * CELLS_PER_CHUNK + lz,
                    lx,
                    lz,
                )
            })
        })
    }

    /// Removes sky-exposed voxel water found by `profile` from the world, keeping the saved-state
    /// flags of chunks that were not modified before.
    fn remove_water(&mut self, world: &mut VoxelWorld, profile: &ColumnProfile) {
        if profile.runs.is_empty() {
            return;
        }
        let mut touched: BTreeSet<ChunkPos> = BTreeSet::new();
        for r in &profile.runs {
            let cx = r.x.div_euclid(cw_core::consts::CHUNK_SIZE);
            let cz = r.z.div_euclid(cw_core::consts::CHUNK_SIZE);
            for cy in r.y0.div_euclid(cw_core::consts::CHUNK_SIZE)
                ..=(r.y1 - 1).div_euclid(cw_core::consts::CHUNK_SIZE)
            {
                touched.insert(ChunkPos::new(cx, cy, cz));
            }
        }
        let was: Vec<(ChunkPos, bool)> = touched
            .iter()
            .map(|&cp| (cp, world.is_modified(cp)))
            .collect();
        remove_runs(world, &profile.runs);
        for (cp, modified) in was {
            if !modified {
                world.clear_modified(cp);
            }
            if let Some(c) = world.chunk(cp) {
                self.versions.insert(cp, c.version());
            }
        }
    }

    /// The update record of a cell from its scan.
    fn static_record(
        &self,
        slot: u32,
        cell: (i32, i32),
        scan: &crate::columns::CellScan,
        blocked: bool,
    ) -> CellUpdate {
        let ground_um = self.ground_of(cell, scan);
        CellUpdate {
            slot,
            mode: CellUpdate::STATIC,
            ground_um,
            soil_cap_hu: self.held_cap(cell, ground_um, scan.soil_cap_hu),
            ks_bits: scan.ks_um_s.to_bits(),
            kb_bits: scan.kb_um_s.to_bits(),
            flags: self.cell_flags(cell, scan, blocked),
            ..CellUpdate::default()
        }
    }

    /// Soil capacity of a cell in HU: the scanned one, or the held one while an edit keeps the
    /// ground above where it was when it sealed the soil (see `sealed`).
    fn held_cap(&self, cell: (i32, i32), ground_um: i32, scanned_hu: u32) -> u32 {
        match self.sealed.get(&cell) {
            Some(&(base_um, held_hu)) if ground_um > base_um => scanned_hu.max(held_hu),
            _ => scanned_hu,
        }
    }

    /// Ground height of a cell: the voxel mean plus the voxels still owed to the world (the
    /// pending bed of the GPU is added by the kernel).
    fn ground_of(&self, cell: (i32, i32), scan: &crate::columns::CellScan) -> i32 {
        scan.ground_um + self.bed.as_ref().map_or(0, |b| b.debt_um(cell))
    }

    /// The flags of a cell: blocked, the sediment channel of the surface material plus one
    /// (bits 8..12) and the depth of the soil store in mm (bits 16..32, for the lateral seepage).
    fn cell_flags(&self, cell: (i32, i32), scan: &crate::columns::CellScan, blocked: bool) -> u32 {
        if blocked {
            return CellUpdate::FLAG_BLOCKED;
        }
        let channel = match (&self.bed, scan.surface) {
            (Some(b), Some(m)) => b
                .params
                .channel_of(m)
                .map_or(0, |c| (c as u32 + 1) << SURFACE_CHANNEL_SHIFT),
            _ => 0,
        };
        channel
            | ((scan.soil_depth_um / 1000).min(0xFFFF) << SOIL_DEPTH_SHIFT)
            | self.root_bits_of(cell)
    }

    /// The root flag bits (shifted) the roots field gives the cell now.
    fn root_bits_of(&self, cell: (i32, i32)) -> u32 {
        let Some(r) = &self.roots_now else { return 0 };
        let v = CELL_VOXELS;
        root_flag_bits(r.cohesion_pa_at_voxel(cell.0 * v + v / 2, cell.1 * v + v / 2))
    }

    /// Looks at the next [`ROOT_BLOCKS_PER_REFRESH`] blocks of the window every
    /// [`ROOT_REFRESH_TICKS`] ticks (a cursor walks the window, so the cost per tick is bounded
    /// however much changes) and queues a root-bits record for every ready cell whose bits
    /// changed. Only blocks whose signature changed are sampled.
    fn refresh_roots(&mut self, t: u64, updates: &mut BTreeMap<u32, CellUpdate>) {
        let (Some(roots), Some((ox, oz))) = (self.roots_now.clone(), self.origin) else {
            return;
        };
        if !t.is_multiple_of(ROOT_REFRESH_TICKS) {
            return;
        }
        let n = self.n;
        let block = ROOT_BLOCK_CELLS;
        let (bx0, bx1) = (ox.div_euclid(block), (ox + n - 1).div_euclid(block));
        let (bz0, bz1) = (oz.div_euclid(block), (oz + n - 1).div_euclid(block));
        let per_row = (bx1 - bx0 + 1) as usize;
        let total = per_row * (bz1 - bz0 + 1) as usize;
        self.root_blocks
            .retain(|&(bx, bz), _| (bx0..=bx1).contains(&bx) && (bz0..=bz1).contains(&bz));
        let v = CELL_VOXELS * block;
        for _ in 0..ROOT_BLOCKS_PER_REFRESH.min(total) {
            self.root_cursor = (self.root_cursor + 1) % total;
            let bx = bx0 + (self.root_cursor % per_row) as i32;
            let bz = bz0 + (self.root_cursor / per_row) as i32;
            let sig = roots.columns_signature(bx * v, bz * v, (bx + 1) * v, (bz + 1) * v);
            if sig.is_some() && self.root_blocks.get(&(bx, bz)) == sig.as_ref() {
                continue;
            }
            // Readiness is a property of the chunk column: look it up once per run of cells.
            let mut ready = (i32::MIN, i32::MIN, false);
            for cz in (bz * block).max(oz)..((bz + 1) * block).min(oz + n) {
                for cx in (bx * block).max(ox)..((bx + 1) * block).min(ox + n) {
                    let cc = (
                        cx.div_euclid(CELLS_PER_CHUNK),
                        cz.div_euclid(CELLS_PER_CHUNK),
                    );
                    if (ready.0, ready.1) != cc {
                        ready = (cc.0, cc.1, self.columns.get(&cc).is_some_and(|c| c.ready));
                    }
                    if !ready.2 {
                        continue;
                    }
                    let slot = self.slot(cx, cz);
                    let bits = self.root_bits_of((cx, cz));
                    let q = (bits >> ROOT_SHIFT) as u8;
                    if q != self.root_bits[slot as usize] {
                        self.root_bits[slot as usize] = q;
                        updates.entry(slot).or_insert(CellUpdate {
                            slot,
                            mode: CellUpdate::ROOTS,
                            flags: bits,
                            ..CellUpdate::default()
                        });
                    }
                }
            }
            match sig {
                Some(s) => {
                    self.root_blocks.insert((bx, bz), s);
                }
                None => {
                    self.root_blocks.remove(&(bx, bz));
                }
            }
        }
    }

    /// The chunk column at the centre of the window.
    fn centre_chunk_column(&self) -> (i32, i32) {
        let (ox, oz) = self.origin.unwrap_or((0, 0));
        (
            (ox + self.n / 2).div_euclid(CELLS_PER_CHUNK),
            (oz + self.n / 2).div_euclid(CELLS_PER_CHUNK),
        )
    }

    /// Rebuilds the list of columns that are not ready, nearest first.
    fn rebuild_watch(&mut self) {
        let centre = self.centre_chunk_column();
        let mut list: Vec<(i64, (i32, i32))> = self
            .columns
            .iter()
            .filter(|(_, s)| !s.ready)
            .map(|(&cc, _)| {
                let (dx, dz) = (i64::from(cc.0 - centre.0), i64::from(cc.1 - centre.1));
                (dx * dx + dz * dz, cc)
            })
            .collect();
        list.sort_unstable();
        self.watch = list.into_iter().map(|(_, cc)| cc).collect();
        self.watch_cursor = 0;
        self.last_loaded_total = usize::MAX;
    }

    /// Number of loaded chunks of a chunk column.
    fn loaded_chunks(world: &VoxelWorld, cc: (i32, i32)) -> u32 {
        let bounds = world.bounds();
        let cy_lo = bounds.min.0.y.div_euclid(cw_core::consts::CHUNK_SIZE);
        let cy_hi = (bounds.max.0.y - 1).div_euclid(cw_core::consts::CHUNK_SIZE);
        (cy_lo..=cy_hi)
            .filter(|&cy| world.slot(ChunkPos::new(cc.0, cy, cc.1)).is_some())
            .count() as u32
    }

    /// Moves the window to `desired` (absolute cell coordinates of its minimum corner).
    fn scroll_to(
        &mut self,
        desired: (i32, i32),
        world: &mut VoxelWorld,
        updates: &mut BTreeMap<u32, CellUpdate>,
        exits: &mut BTreeMap<u32, (i32, i32)>,
        record: &mut TickRecord,
    ) {
        let Some(tables) = self.tables.clone() else {
            return;
        };
        let width = self.n / CELLS_PER_CHUNK;
        let new_cc = (
            desired.0.div_euclid(CELLS_PER_CHUNK),
            desired.1.div_euclid(CELLS_PER_CHUNK),
        );
        let in_window = |cc: (i32, i32)| {
            cc.0 >= new_cc.0
                && cc.0 < new_cc.0 + width
                && cc.1 >= new_cc.1
                && cc.1 < new_cc.1 + width
        };
        // Leaving columns: every cell's state is gathered and demoted a tick later.
        let leaving: Vec<(i32, i32)> = self
            .columns
            .keys()
            .copied()
            .filter(|&cc| !in_window(cc))
            .collect();
        for cc in &leaving {
            for (cx, cz, _, _) in Self::column_cells(cc.0, cc.1) {
                exits.insert(self.slot(cx, cz), (cx, cz));
            }
            self.columns.remove(cc);
        }
        // Entering columns, scanned in parallel from the read-only world.
        let mut entering: Vec<(i32, i32)> = Vec::new();
        for cz in new_cc.1..new_cc.1 + width {
            for cx in new_cc.0..new_cc.0 + width {
                if !self.columns.contains_key(&(cx, cz)) {
                    entering.push((cx, cz));
                }
            }
        }
        let soil_cap = self.soil_cap_voxels();
        let world_ref: &VoxelWorld = world;
        // Columns without any loaded chunk (or beyond the scan budget) wait as walls until the
        // readiness checks find them loaded.
        let streamed = world_ref.edits_need_loaded();
        let mut to_scan: Vec<((i32, i32), u32)> = Vec::new();
        let mut waiting: Vec<((i32, i32), u32)> = Vec::new();
        for &cc in &entering {
            let loaded = Self::loaded_chunks(world_ref, cc);
            if streamed && (loaded == 0 || to_scan.len() >= MAX_SCANS_PER_SCROLL) {
                waiting.push((cc, loaded));
            } else {
                to_scan.push((cc, loaded));
            }
        }
        let profiles: Vec<ColumnProfile> = to_scan
            .par_iter()
            .map(|&((ccx, ccz), _)| scan_column(world_ref, &tables, ccx, ccz, soil_cap))
            .collect();
        self.origin = Some(desired);
        // The tile state is per local tile; it describes other cells now.
        self.force_active = true;
        // The cells of a window that was never filled are blocked already (see `HydroGpu::new`).
        let fresh = std::mem::take(&mut self.fresh_grid);
        for ((cc, loaded), _) in waiting.iter().map(|w| (*w, ())) {
            for (cx, cz, _, _) in Self::column_cells(cc.0, cc.1) {
                let slot = self.slot(cx, cz);
                self.ground_um[slot as usize] = 0;
                self.soil_cap_hu[slot as usize] = 0;
                self.root_bits[slot as usize] = 0;
                if fresh {
                    continue;
                }
                let mut u =
                    self.static_record(slot, (cx, cz), &crate::columns::CellScan::default(), true);
                u.mode |= CellUpdate::INIT;
                updates.insert(slot, u);
            }
            self.columns.insert(
                cc,
                ColumnState {
                    ready: false,
                    ever_ready: false,
                    lowest_ground_chunk: 0,
                    // Loaded chunks that were not scanned for lack of budget count as new.
                    loaded_chunks: if loaded == 0 { 0 } else { u32::MAX },
                },
            );
        }
        for (profile, &(_, loaded)) in profiles.iter().zip(&to_scan) {
            let cc = (profile.ccx, profile.ccz);
            let stale = profile.ready && self.superseded.remove(&cc);
            for (cx, cz, lx, lz) in Self::column_cells(cc.0, cc.1) {
                let slot = self.slot(cx, cz);
                let scan = profile.cell(lx, lz);
                let blocked = !profile.ready;
                let mut u = self.static_record(slot, (cx, cz), &scan, blocked);
                u.mode |= CellUpdate::INIT;
                if !blocked {
                    let voxel_w = if stale { 0 } else { scan.water_w };
                    let promoted = voxel_w + self.store.remove(&(cx, cz)).unwrap_or(0);
                    let depth = promoted / W_PER_HU;
                    let rem = promoted % W_PER_HU;
                    if rem > 0 {
                        self.store.insert((cx, cz), rem);
                    }
                    u.depth_hu = depth as i32;
                    u.soil_w_hu = self.entry_soil((cx, cz), u.soil_cap_hu);
                    record.entered_surface_hu += depth;
                    record.entered_soil_hu += u64::from(u.soil_w_hu);
                }
                self.ground_um[slot as usize] = u.ground_um;
                self.soil_cap_hu[slot as usize] = u.soil_cap_hu;
                self.root_bits[slot as usize] = (u.flags >> ROOT_SHIFT) as u8 & 0x7F;
                updates.insert(slot, u);
            }
            self.remove_water(world, profile);
            self.columns.insert(
                cc,
                ColumnState {
                    ready: profile.ready,
                    ever_ready: profile.ready,
                    lowest_ground_chunk: profile.lowest_ground_chunk,
                    loaded_chunks: loaded,
                },
            );
            self.note_versions(world, cc);
        }
        self.rebuild_watch();
        self.rebuild_inflow();
    }

    /// Remembers the versions of the chunks of a chunk column that are loaded as mixed.
    fn note_versions(&mut self, world: &VoxelWorld, cc: (i32, i32)) {
        let bounds = world.bounds();
        let cy_lo = bounds.min.0.y.div_euclid(cw_core::consts::CHUNK_SIZE);
        let cy_hi = (bounds.max.0.y - 1).div_euclid(cw_core::consts::CHUNK_SIZE);
        for cy in cy_lo..=cy_hi {
            let cp = ChunkPos::new(cc.0, cy, cc.1);
            if let Some(c) = world.chunk(cp) {
                self.versions.insert(cp, c.version());
            } else {
                self.versions.remove(&cp);
            }
        }
    }

    /// Re-scans the chunk columns whose chunks changed, or whose readiness may have changed.
    ///
    /// Sealed soil: when an edit raises the ground of a cell and the scanned soil capacity
    /// falls (a solid block on soil has no pores), the cell remembers `(ground before, capacity
    /// before)` in `sealed` and keeps that capacity while its ground stays above the base, so
    /// the soil water stays buried instead of being pushed up onto the block by the capacity
    /// clamp of the kernel. Every rescanned cell applies the hold; once the ground is back at
    /// or below the base the entry goes and the scanned capacity is used. Digging (ground
    /// falls) is not held: the water of the removed soil surfaces as before.
    fn rescan(
        &mut self,
        world: &mut VoxelWorld,
        dirty: &BTreeSet<(i32, i32)>,
        updates: &mut BTreeMap<u32, CellUpdate>,
        record: &mut TickRecord,
    ) {
        let Some(tables) = self.tables.clone() else {
            return;
        };
        if dirty.is_empty() {
            return;
        }
        let rescan_started = Instant::now();
        let keys: Vec<(i32, i32)> = dirty.iter().copied().collect();
        let soil_cap = self.soil_cap_voxels();
        let world_ref: &VoxelWorld = world;
        let loaded: Vec<u32> = keys
            .iter()
            .map(|&cc| Self::loaded_chunks(world_ref, cc))
            .collect();
        let profiles: Vec<ColumnProfile> = keys
            .par_iter()
            .map(|&(ccx, ccz)| scan_column(world_ref, &tables, ccx, ccz, soil_cap))
            .collect();
        let scan_ms = rescan_started.elapsed().as_secs_f64() * 1.0e3;
        // Cells of live columns whose ground rose: (cell, slot, old ground um, rise um).
        let mut raised: Vec<((i32, i32), u32, i32, i32)> = Vec::new();
        let (mut water_ms, mut versions_ms) = (0.0f64, 0.0f64);
        for (profile, &loaded) in profiles.iter().zip(&loaded) {
            let cc = (profile.ccx, profile.ccz);
            let Some(state) = self.columns.get(&cc) else {
                continue;
            };
            let was_ready = state.ready;
            let ever_ready = state.ever_ready;
            let stale = profile.ready && !ever_ready && self.superseded.remove(&cc);
            for (cx, cz, lx, lz) in Self::column_cells(cc.0, cc.1) {
                let slot = self.slot(cx, cz);
                let scan = profile.cell(lx, lz);
                if !profile.ready {
                    if was_ready {
                        // Chunks went away: freeze the cell.
                        let mut u = updates
                            .remove(&slot)
                            .unwrap_or_else(|| self.static_record(slot, (cx, cz), &scan, true));
                        u.mode |= CellUpdate::STATIC;
                        u.ground_um = self.ground_um[slot as usize];
                        u.flags = CellUpdate::FLAG_BLOCKED;
                        self.root_bits[slot as usize] = 0;
                        updates.insert(slot, u);
                    }
                    continue;
                }
                let mut u = updates
                    .remove(&slot)
                    .unwrap_or_else(|| self.static_record(slot, (cx, cz), &scan, false));
                u.mode |= CellUpdate::STATIC;
                u.ground_um = self.ground_of((cx, cz), &scan);
                if self
                    .sealed
                    .get(&(cx, cz))
                    .is_some_and(|&(base_um, _)| u.ground_um <= base_um)
                {
                    // The block is gone: the scanned capacity is the truth again.
                    self.sealed.remove(&(cx, cz));
                }
                u.soil_cap_hu = self.held_cap((cx, cz), u.ground_um, scan.soil_cap_hu);
                u.ks_bits = scan.ks_um_s.to_bits();
                u.kb_bits = scan.kb_um_s.to_bits();
                u.flags = self.cell_flags((cx, cz), &scan, false);
                self.root_bits[slot as usize] = (u.flags >> ROOT_SHIFT) as u8 & 0x7F;
                if !ever_ready {
                    u.mode |= CellUpdate::INIT;
                    u.soil_w_hu = self.entry_soil((cx, cz), u.soil_cap_hu);
                    record.entered_soil_hu += u64::from(u.soil_w_hu);
                }
                let voxel_w = if stale { 0 } else { scan.water_w };
                if voxel_w > 0 || (!ever_ready && self.store.contains_key(&(cx, cz))) {
                    let promoted = voxel_w + self.store.remove(&(cx, cz)).unwrap_or(0);
                    let depth = promoted / W_PER_HU;
                    let rem = promoted % W_PER_HU;
                    if rem > 0 {
                        self.store.insert((cx, cz), rem);
                    }
                    if u.mode & CellUpdate::INIT != 0 {
                        u.depth_hu += depth as i32;
                        record.entered_surface_hu += depth;
                    } else {
                        u.add_depth_hu += depth as i32;
                        record.added_hu += depth;
                    }
                }
                let old_ground = self.ground_um[slot as usize];
                if was_ready && u.mode & CellUpdate::INIT == 0 && u.ground_um > old_ground {
                    raised.push(((cx, cz), slot, old_ground, u.ground_um - old_ground));
                    let old_cap = self.soil_cap_hu[slot as usize];
                    if scan.soil_cap_hu < old_cap {
                        // Sealed: the soil keeps its capacity under the new top.
                        let e = self.sealed.entry((cx, cz)).or_insert((old_ground, old_cap));
                        e.0 = e.0.min(old_ground);
                        e.1 = e.1.max(old_cap);
                        u.soil_cap_hu = self.held_cap((cx, cz), u.ground_um, scan.soil_cap_hu);
                    }
                }
                self.ground_um[slot as usize] = u.ground_um;
                self.soil_cap_hu[slot as usize] = u.soil_cap_hu;
                updates.insert(slot, u);
            }
            let t = Instant::now();
            self.remove_water(world, profile);
            water_ms += t.elapsed().as_secs_f64() * 1.0e3;
            if let Some(state) = self.columns.get_mut(&cc) {
                state.ready = profile.ready;
                state.ever_ready |= profile.ready;
                state.lowest_ground_chunk = profile.lowest_ground_chunk;
                state.loaded_chunks = loaded;
            }
            let t = Instant::now();
            self.note_versions(world, cc);
            versions_ms += t.elapsed().as_secs_f64() * 1.0e3;
        }
        let t = Instant::now();
        self.displace(&raised, updates);
        let displace_ms = t.elapsed().as_secs_f64() * 1.0e3;
        // Columns that became ready leave the watch list, columns that were unloaded join it.
        let mut changed = false;
        for profile in &profiles {
            let cc = (profile.ccx, profile.ccz);
            if profile.ready {
                changed = true;
            } else if !self.watch.contains(&cc) {
                self.watch.push(cc);
            }
        }
        if changed {
            let columns = &self.columns;
            self.watch
                .retain(|cc| columns.get(cc).is_some_and(|s| !s.ready));
        }
        tracing::debug!(
            columns = keys.len(),
            scan_ms,
            water_ms,
            versions_ms,
            displace_ms,
            total_ms = rescan_started.elapsed().as_secs_f64() * 1.0e3,
            "hydro rescan"
        );
    }

    /// Keeps the water surface of cells whose ground an edit raised: the water that no longer
    /// fits under the old surface (`min(rise, depth)`) moves to the nearest cells whose ground
    /// is below that surface, split evenly over the nearest ring of them (in cell order, the
    /// remainder one HU each to the first). A block placed under water thus displaces its
    /// volume, and water on ground lifted above its surface (a block on a wet film, a crown
    /// closing over a pond) leaves the cell instead of riding on the new top. The moves are
    /// `add_depth_hu` pairs that sum to zero, so the ledger is untouched. Water that finds no
    /// such cell within [`DISPLACE_RADIUS_CELLS`] stays where it is. The soil store under the
    /// raised ground is not moved: `rescan` holds its capacity (see `sealed`).
    fn displace(
        &mut self,
        raised: &[((i32, i32), u32, i32, i32)],
        updates: &mut BTreeMap<u32, CellUpdate>,
    ) {
        let mut moved_hu: i64 = 0;
        for batch in raised.chunks(crate::gpu::MAX_READ_CELLS) {
            let slots: Vec<u32> = batch.iter().map(|r| r.1).collect();
            let read = match self.gpu.read_cells(&slots) {
                Ok(r) => r,
                Err(e) => {
                    tracing::error!("hydro displacement readback failed: {e}");
                    return;
                }
            };
            for (&(cell, slot, old_ground_um, rise_um), &(_, depth_hu)) in batch.iter().zip(&read) {
                let depth = i64::from(depth_hu.max(0));
                let excess = i64::from(rise_um).min(depth);
                if excess <= 0 {
                    continue;
                }
                let surface_um = i64::from(old_ground_um) + depth;
                let targets = self.displacement_targets(cell, surface_um, updates);
                if targets.is_empty() {
                    continue;
                }
                let k = targets.len() as i64;
                let (share, mut rest) = (excess / k, excess % k);
                for t in targets {
                    let amount = share + i64::from(rest > 0);
                    rest -= i64::from(rest > 0);
                    if amount > 0 {
                        let e = updates.entry(t).or_insert_with(|| CellUpdate {
                            slot: t,
                            ..CellUpdate::default()
                        });
                        e.add_depth_hu += amount as i32;
                    }
                }
                let e = updates.entry(slot).or_insert_with(|| CellUpdate {
                    slot,
                    ..CellUpdate::default()
                });
                e.add_depth_hu -= excess as i32;
                moved_hu += excess;
            }
        }
        if moved_hu > 0 {
            tracing::debug!(cells = raised.len(), moved_hu, "hydro displacement");
        }
    }

    /// The slots of the nearest ring (4-neighbour steps from `from`, at most
    /// [`DISPLACE_RADIUS_CELLS`]) of live window cells whose ground is below `surface_um`, in
    /// cell order. Cells initialised or blocked by this tick's records do not take water.
    fn displacement_targets(
        &self,
        from: (i32, i32),
        surface_um: i64,
        updates: &BTreeMap<u32, CellUpdate>,
    ) -> Vec<u32> {
        let Some((ox, oz)) = self.origin else {
            return Vec::new();
        };
        let n = self.n;
        let live = |c: (i32, i32)| {
            (ox..ox + n).contains(&c.0)
                && (oz..oz + n).contains(&c.1)
                && self
                    .columns
                    .get(&(
                        c.0.div_euclid(CELLS_PER_CHUNK),
                        c.1.div_euclid(CELLS_PER_CHUNK),
                    ))
                    .is_some_and(|s| s.ready)
        };
        let mut seen: BTreeSet<(i32, i32)> = BTreeSet::from([from]);
        let mut ring: BTreeSet<(i32, i32)> = BTreeSet::from([from]);
        for _ in 0..DISPLACE_RADIUS_CELLS {
            let mut next: BTreeSet<(i32, i32)> = BTreeSet::new();
            for &(cx, cz) in &ring {
                for c in [(cx - 1, cz), (cx + 1, cz), (cx, cz - 1), (cx, cz + 1)] {
                    if live(c) && seen.insert(c) {
                        next.insert(c);
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            let targets: Vec<u32> = next
                .iter()
                .map(|&(cx, cz)| self.slot(cx, cz))
                .filter(|&s| {
                    i64::from(self.ground_um[s as usize]) < surface_um
                        && updates.get(&s).is_none_or(|u| {
                            u.mode & CellUpdate::INIT == 0
                                && u.flags & CellUpdate::FLAG_BLOCKED == 0
                        })
                })
                .collect();
            if !targets.is_empty() {
                return targets;
            }
            ring = next;
        }
        Vec::new()
    }

    /// Looks for rivers crossing the border of the current window.
    fn rebuild_inflow(&mut self) {
        let Some((ox, oz)) = self.origin else {
            return;
        };
        let min = (f64::from(ox) * CELL_SIZE_M, f64::from(oz) * CELL_SIZE_M);
        let size = f64::from(self.n) * CELL_SIZE_M;
        let max = (min.0 + size, min.1 + size);
        let crossings = self.inflow_source.crossings(min, max);
        let mut cells = Vec::new();
        let mut kept: Vec<RiverCrossing> = Vec::new();
        for c in crossings {
            let (lo_m, origin_m) = match c.edge {
                Edge::West | Edge::East => (c.along_m - c.half_width_m, min.1),
                Edge::North | Edge::South => (c.along_m - c.half_width_m, min.0),
            };
            let first = ((lo_m - origin_m) / CELL_SIZE_M).floor() as i32;
            let last = ((c.along_m + c.half_width_m - origin_m) / CELL_SIZE_M).floor() as i32;
            let mut candidates: Vec<(u32, i32)> = Vec::new();
            for k in first.max(0)..=last.min(self.n - 1) {
                let (lx, lz) = match c.edge {
                    Edge::West => (0, k),
                    Edge::East => (self.n - 1, k),
                    Edge::North => (k, 0),
                    Edge::South => (k, self.n - 1),
                };
                let slot = self.slot(ox + lx, oz + lz);
                candidates.push((slot, self.ground_um[slot as usize]));
            }
            if candidates.is_empty() {
                continue;
            }
            let surface_um = (c.surface_m * 1.0e6) as i64;
            let mut wet: Vec<u32> = candidates
                .iter()
                .filter(|&&(_, g)| i64::from(g) < surface_um)
                .map(|&(s, _)| s)
                .collect();
            if wet.is_empty()
                && let Some(&(s, _)) = candidates.iter().min_by_key(|&&(_, g)| g)
            {
                wet.push(s);
            }
            let index = kept.len();
            let share = 1.0 / wet.len() as f64;
            for slot in wet {
                cells.push(InflowCell {
                    slot,
                    crossing: index,
                    share,
                    carry_hu: 0.0,
                });
            }
            kept.push(c);
        }
        self.inflow = InflowState::new(kept, cells);
    }

    /// Substeps from the CFL condition on the fastest wave signal of the cells that moved in the
    /// previous tick (see the statistics kernel; water at rest and thin films do not set the step).
    fn choose_substeps(&mut self, t: u64) -> u32 {
        // Floor: 2 cm of water.
        let c_min = (GRAVITY_M_S2 * 0.02).sqrt();
        let c = (f64::from(self.last_wave_mm_s) * 1.0e-3).max(c_min);
        let dt_max = self.cfg.cfl * CELL_SIZE_M / c;
        let needed = (TICK_DT_S / dt_max).ceil().max(1.0) as u32;
        if needed > self.cfg.max_substeps && t >= self.last_warning_tick + 200 {
            self.last_warning_tick = t;
            tracing::warn!(
                needed,
                cap = self.cfg.max_substeps,
                wave_m_s = c,
                "hydro substeps capped: the CFL condition is violated"
            );
        }
        needed.min(self.cfg.max_substeps)
    }

    /// Writes the whole window back into the world (or the store) and empties the grid.
    fn flush(&mut self, world: &mut VoxelWorld) {
        self.collect_previous();
        let Some(tables) = self.tables.clone() else {
            return;
        };
        if self.origin.is_none() {
            return;
        }
        self.process_demotions(world, true);
        self.process_bed_edits(world, true, 0);
        let snap = match self.gpu.snapshot() {
            Ok(s) => s,
            Err(e) => {
                tracing::error!("hydro flush: {e}");
                return;
            }
        };
        let mut by_column: ColumnWater = BTreeMap::new();
        let mut soil_updates: Vec<((i32, i32), u32)> = Vec::new();
        let mut exited_surface = 0u64;
        let mut exited_soil = 0u64;
        for (&cc, state) in &self.columns {
            for (cx, cz, _, _) in Self::column_cells(cc.0, cc.1) {
                let slot = self.slot(cx, cz) as usize;
                let depth = snap.depth_hu[slot].max(0) as u64;
                exited_surface += depth;
                exited_soil += u64::from(snap.soil_w_hu[slot]);
                if state.ever_ready {
                    soil_updates.push(((cx, cz), snap.soil_w_hu[slot]));
                }
                if depth > 0 || self.store.contains_key(&(cx, cz)) {
                    if state.ready {
                        by_column.entry(cc).or_default().push(((cx, cz), depth));
                    } else {
                        self.store.add((cx, cz), depth * W_PER_HU);
                    }
                }
            }
        }
        // Remainders of cells without water in the grid stay in the store as they are.
        let _ = tables;
        self.demote_columns(world, by_column);
        for (cell, soil) in soil_updates {
            self.remember_soil(cell, soil);
        }
        self.ledger.exited_surface_hu += exited_surface;
        self.ledger.exited_soil_hu += exited_soil;
        self.ledger.total_hu = 0;
        self.last_output = TickOutput::default();
        // Empty the grid.
        let zero: Vec<CellUpdate> = (0..self.n * self.n)
            .map(|slot| CellUpdate {
                slot: slot as u32,
                mode: CellUpdate::INIT | CellUpdate::STATIC,
                flags: CellUpdate::FLAG_BLOCKED,
                ..CellUpdate::default()
            })
            .collect();
        self.gpu.set_origin(self.origin_slot());
        self.gpu.apply_updates(&zero);
        self.collect_sediment_exits(zero.len());
        self.columns.clear();
        self.dirty_backlog.clear();
        self.origin = None;
        self.inflow = InflowState::default();
        self.versions.clear();
    }
}

impl Subsystem for Hydro {
    fn name(&self) -> &str {
        "hydro"
    }

    fn wake_policy(&self) -> WakePolicy {
        WakePolicy {
            reach_voxels: 0,
            own_reach_voxels: 0,
            on_value_changes: true,
        }
    }

    fn tick(&mut self, ctx: &mut SimContext<'_>) {
        let started = Instant::now();
        let t = ctx.tick.0;
        if self.stopped {
            let awake: Vec<ChunkPos> = ctx.active_chunks().to_vec();
            for c in awake {
                ctx.settle(c);
            }
            return;
        }
        self.roots_now = self
            .roots
            .as_ref()
            .map(|r| r.frozen().unwrap_or_else(|| Arc::clone(r)));
        if self.tables.is_none() {
            match MaterialTables::new(ctx.registry) {
                Ok(t) => self.tables = Some(t),
                Err(e) => {
                    tracing::error!("hydro disabled: {e}");
                    self.stopped = true;
                    return;
                }
            }
            if self.cfg.erosion {
                match SedimentParams::new(ctx.registry)
                    .and_then(|p| self.gpu.enable_sediment(&p).map(|()| p))
                {
                    Ok(params) => {
                        self.bed = Some(BedState {
                            ledger: SedimentLedger {
                                channels: params.len(),
                                ..SedimentLedger::default()
                            },
                            params: Arc::new(params),
                            debt: BTreeMap::new(),
                            queue: VecDeque::new(),
                            queued: BTreeSet::new(),
                            round: BedRound::default(),
                            wake: BTreeSet::new(),
                            last_saturation: Vec::new(),
                            last_origin_slot: (0, 0),
                            last_surface: Vec::new(),
                        });
                    }
                    Err(e) => tracing::error!("hydro erosion disabled: {e}"),
                }
            }
        }
        let (focus, storm, minimap_mode, flush, rain_override) = {
            let mut s = lock(&self.shared);
            (
                s.focus_m,
                s.storm.take(),
                s.minimap_mode,
                std::mem::take(&mut s.flush_requested),
                s.rain_override_mm_h,
            )
        };
        if flush {
            self.flush(ctx.world);
            self.stopped = true;
            self.publish(t, 0.0, false);
            let bytes = self.encode_state();
            let mut s = lock(&self.shared);
            s.checkpoint = Some(bytes);
            s.flushed = true;
            s.enabled = false;
            return;
        }
        self.prof.start();
        self.collect_previous();
        if std::mem::take(&mut lock(&self.shared).sediment_totals_requested)
            && let Ok(snap) = self.gpu.snapshot_sediment()
        {
            let (s_tot, p_tot) = snap.totals();
            if let Some(bed) = self.bed.as_mut() {
                bed.ledger.grid_suspended_bu = s_tot;
                bed.ledger.grid_pending_bu = p_tot;
            }
            let l = self.sediment_ledger();
            lock(&self.shared).sediment = l;
        }
        if let Some(bed) = self.bed.as_mut() {
            // A storm changes the moisture of thousands of cells at once; the chunks are woken
            // a few per tick (in chunk order, deterministic) so the granular simulation is not
            // handed the whole window in one go.
            for _ in 0..WAKES_PER_TICK {
                let Some(c) = bed.wake.pop_first() else {
                    break;
                };
                ctx.wake(c);
            }
        }
        let interval = self.cfg.checkpoint_interval_ticks;
        let requested = std::mem::take(&mut lock(&self.shared).checkpoint_requested);
        if requested || (interval > 0 && t > 0 && t.is_multiple_of(interval)) {
            let bytes = self.encode_state();
            lock(&self.shared).checkpoint = Some(bytes);
        }
        self.prof.mark(0);
        if let Some((peak, duration)) = storm {
            match &self.climate {
                Some(port) => port.request_storm(peak, duration),
                None => self.weather.trigger(t as f64 * TICK_DT_S, peak, duration),
            }
        }

        let mut record = TickRecord {
            tick: t,
            ..TickRecord::default()
        };
        let mut updates: BTreeMap<u32, CellUpdate> = BTreeMap::new();
        let mut exits: BTreeMap<u32, (i32, i32)> = BTreeMap::new();

        // Window placement.
        if let Some((fx, fz)) = focus {
            let half = self.n / 2;
            let align = if self.climate.is_some() && self.coupling_switches.align {
                cw_sim::climate::WINDOW_ALIGN_CELLS
            } else {
                CELLS_PER_CHUNK
            };
            // Where the window would be centred, unquantised.
            let raw = (cell_of_m(fx) - half, cell_of_m(fz) - half);
            let want = (
                raw.0.div_euclid(align) * align,
                raw.1.div_euclid(align) * align,
            );
            let hysteresis = crate::config::SCROLL_HYSTERESIS_CELLS;
            let move_window = match self.origin {
                None => true,
                // The hysteresis must be larger than the step of the origin, or the window
                // follows every sway across a step boundary (a 16-cell origin with a 16-cell
                // test on the quantised origin scrolled 2.2 times as often on a swaying walk).
                // With a climate the distance is measured on the unquantised centre.
                Some((ox, oz)) if self.climate.is_some() && self.coupling_switches.align => {
                    (raw.0 - ox).abs() >= hysteresis || (raw.1 - oz).abs() >= hysteresis
                }
                Some((ox, oz)) => {
                    (want.0 - ox).abs() >= hysteresis || (want.1 - oz).abs() >= hysteresis
                }
            };
            if move_window {
                self.scroll_to(want, ctx.world, &mut updates, &mut exits, &mut record);
            }
        }
        self.prof.mark(1);
        if let (Some(port), Some(origin)) = (&self.climate, self.origin) {
            let w = ClimateWindow {
                origin_cell: origin,
                cells: self.n,
            };
            if self.coupling_switches.window && self.climate_window != Some(w) {
                port.set_hydro_window(Some(w));
                self.climate_window = Some(w);
            }
        }

        if self.origin.is_some() {
            // Edited chunks and chunks that came or went.
            let mut dirty: BTreeSet<(i32, i32)> = BTreeSet::new();
            for &cp in ctx.active_chunks() {
                let cc = (cp.0.x, cp.0.z);
                if self.columns.contains_key(&cc) {
                    let version = ctx.world.chunk(cp).map_or(0, |c| c.version());
                    if self.versions.get(&cp).copied().unwrap_or(0) != version {
                        dirty.insert(cc);
                    }
                }
            }
            if t.is_multiple_of(READINESS_INTERVAL_TICKS) {
                let streamed = ctx.world.edits_need_loaded();
                // Ready columns whose ground chunk was unloaded.
                let mut candidates: Vec<(i64, (i32, i32))> = Vec::new();
                let centre = self.centre_chunk_column();
                let dist = |cc: (i32, i32)| {
                    let (dx, dz) = (i64::from(cc.0 - centre.0), i64::from(cc.1 - centre.1));
                    dx * dx + dz * dz
                };
                if streamed {
                    for (&cc, state) in &self.columns {
                        if state.ready
                            && !ctx.world.is_loaded(ChunkPos::new(
                                cc.0,
                                state.lowest_ground_chunk,
                                cc.1,
                            ))
                        {
                            candidates.push((dist(cc), cc));
                        }
                    }
                }
                // Columns that are not ready: look again when more (or other) chunks are
                // loaded. Only the nearest ones and a rotating slice of the rest are looked at
                // per check, and only while the number of loaded chunks changes (or every
                // FORCED_RECHECK_TICKS).
                let total = ctx.world.loaded_chunk_count();
                let forced = t.is_multiple_of(FORCED_RECHECK_TICKS);
                if (total != self.last_loaded_total || forced) && !self.watch.is_empty() {
                    self.last_loaded_total = total;
                    let len = self.watch.len();
                    let near = len.min(WATCH_NEAREST);
                    let mut indices: Vec<usize> = (0..near).collect();
                    if len > near {
                        let rest = len - near;
                        let take = rest.min(WATCH_ROTATING);
                        for k in 0..take {
                            indices.push(near + (self.watch_cursor + k) % rest);
                        }
                        self.watch_cursor = (self.watch_cursor + take) % rest;
                    }
                    for i in indices {
                        let cc = self.watch[i];
                        let Some(state) = self.columns.get_mut(&cc) else {
                            continue;
                        };
                        if state.ready {
                            continue;
                        }
                        let loaded = Self::loaded_chunks(ctx.world, cc);
                        if loaded == 0 {
                            state.loaded_chunks = 0;
                        } else if loaded != state.loaded_chunks || forced {
                            candidates.push((dist(cc), cc));
                        }
                    }
                }
                candidates.sort_unstable();
                for &(_, cc) in candidates.iter().take(MAX_RESCANS_PER_CHECK) {
                    dirty.insert(cc);
                }
            }
            // Bounded work per tick: the nearest columns now, the rest on the next ticks.
            dirty.append(&mut self.dirty_backlog);
            if dirty.len() > MAX_RESCANS_PER_TICK {
                let centre = self.centre_chunk_column();
                let mut order: Vec<(i64, (i32, i32))> = dirty
                    .iter()
                    .map(|&cc| {
                        let (dx, dz) = (i64::from(cc.0 - centre.0), i64::from(cc.1 - centre.1));
                        (dx * dx + dz * dz, cc)
                    })
                    .collect();
                order.sort_unstable();
                for &(_, cc) in &order[MAX_RESCANS_PER_TICK..] {
                    dirty.remove(&cc);
                    self.dirty_backlog.insert(cc);
                }
            }
            self.prof.mark(2);
            self.rescan(ctx.world, &dirty, &mut updates, &mut record);
            self.prof.mark(3);
            self.process_demotions(ctx.world, false);
            self.process_bed_edits(ctx.world, false, t);
            self.prof.mark(9);
        }
        let awake: Vec<ChunkPos> = ctx.active_chunks().to_vec();
        for c in awake {
            ctx.settle(c);
        }

        // Weather: the climate's field, a constant override, or the built-in storm schedule.
        let t_mid = (t as f64 + 0.5) * TICK_DT_S;
        let use_field = self.climate.is_some()
            && self.coupling_switches.field
            && rain_override.is_none()
            && self.origin.is_some();
        let rain_m_s = match (rain_override, &self.climate) {
            (Some(mm_h), _) => mm_h / 3.6e6,
            (None, Some(port)) => {
                let field = port.field();
                self.origin
                    .map(|(ox, oz)| ClimateWindow {
                        origin_cell: (ox, oz),
                        cells: self.n,
                    })
                    .map_or(0.0, |w| field.mean_liquid_m_s(&w, TICK_DT_S))
            }
            (None, None) => self.weather.rain_rate_m_s(t_mid),
        };
        let storm_active = match &self.climate {
            Some(_) => rain_override.is_none() && rain_m_s > STORM_THRESHOLD_M_S,
            None => rain_override.is_none() && self.weather.storm_active(t_mid),
        };
        if self
            .rain_history
            .add((t as f64 + 1.0) * TICK_DT_S, rain_m_s * TICK_DT_S)
        {
            self.inflow.update_storm(&self.rain_history);
        }

        // River inflow at the border.
        if self.origin.is_some() {
            for (slot, hu) in self.inflow.inject(TICK_DT_S) {
                if updates
                    .get(&slot)
                    .is_none_or(|u| u.flags & CellUpdate::FLAG_BLOCKED == 0)
                {
                    let blocked = !self.slot_ready(slot);
                    if blocked {
                        continue;
                    }
                    let e = updates.entry(slot).or_insert_with(|| CellUpdate {
                        slot,
                        ..CellUpdate::default()
                    });
                    e.add_depth_hu += hu as i32;
                    record.added_hu += u64::from(hu);
                    record.inflow_hu += u64::from(hu);
                }
            }
        }

        self.exchange_with_voxels(t, &mut updates, &exits, &mut record);
        self.refresh_roots(t, &mut updates);
        self.prof.mark(4);
        // Upload (gather first, scatter second) and remember who left.
        let list: Vec<CellUpdate> = updates.values().copied().collect();
        if !list.is_empty() {
            for (index, u) in list.iter().enumerate() {
                if let Some(&cell) = exits.get(&u.slot) {
                    record.exits.push(ExitCell { index, cell });
                }
            }
            record.gathered = list.len();
            record.init_records = list
                .iter()
                .filter(|u| u.mode & CellUpdate::INIT != 0)
                .count();
            self.gpu.set_origin(self.origin_slot());
            self.gpu.apply_updates(&list);
        }

        self.prof.mark(5);
        // The tick itself.
        if self.origin.is_some() {
            let substeps = self.choose_substeps(t);
            self.substeps = substeps;
            if t.is_multiple_of(100) {
                tracing::debug!(
                    t,
                    substeps,
                    wet = self.last_output.totals.wet_cells,
                    wave_m_s = f64::from(self.last_wave_mm_s) * 1.0e-3,
                    speed_m_s = f64::from(self.last_max_speed_mm_s) * 1.0e-3,
                    gpu_ms = ?self.last_output.gpu_ms,
                    pass_ms = ?self.last_output.pass_ms,
                    "hydro tick"
                );
            }
            record.origin = self.origin;
            if self.bed.is_some() && t.is_multiple_of(MOISTURE_INTERVAL_TICKS) {
                self.gpu.request_moisture();
            }
            // What the plants want to transpire: taken every tick (it must not pile up in the
            // port), put on the GPU when the field is in use and the flows are reported (the
            // vapour of the climate must gain what the soil loses, nothing else).
            let demand = self
                .climate
                .as_ref()
                .map(ClimatePort::take_transpiration_demand)
                .unwrap_or_default();
            let demand = if use_field && self.coupling_switches.flows {
                demand
            } else {
                Vec::new()
            };
            self.sync_climate_field(use_field, &demand);
            let evap_um = self.cfg.evaporation_mm_per_day * 1.0e3 / 86_400.0 * TICK_DT_S;
            let want_minimap = minimap_mode.filter(|_| t.is_multiple_of(MINIMAP_INTERVAL_TICKS));
            let pending = self.gpu.step(&TickInput {
                tick: t as u32,
                seed: (self.seed ^ (self.seed >> 32)) as u32,
                origin: self.origin_slot(),
                substeps,
                tick_dt_s: TICK_DT_S as f32,
                rain_um: (rain_m_s * TICK_DT_S * 1.0e6) as f32,
                evap_um: evap_um as f32,
                manning_n: self.cfg.manning_n_s_m13,
                min_flow_depth_um: self.cfg.min_flow_depth_um,
                minimap_mode: want_minimap,
                all_tiles_active: std::mem::take(&mut self.force_active),
                wave_depth_cap_m: self.cfg.wave_depth_cap_m,
            });
            self.in_flight = Some(InFlight {
                gpu: pending,
                record,
            });
        }
        self.prof.mark(6);
        if let (Some(pixels), Some((ox, oz))) = (self.gpu.take_minimap(), self.origin) {
            let dim = self.gpu.minimap_dim();
            let rgba: Vec<u8> = pixels.iter().flat_map(|p| p.to_le_bytes()).collect();
            lock(&self.shared).minimap = Some(Minimap {
                dim,
                rgba,
                tick: t,
                origin_cell: (ox, oz),
            });
        }
        self.prof.mark(7);
        self.publish(t, rain_m_s, storm_active);
        self.prof.mark(8);
        self.prof.report();
        let cpu_ms = started.elapsed().as_secs_f64() * 1.0e3;
        self.prof.report_if_slow(t, cpu_ms);
        self.summary_cpu_ms_max = self.summary_cpu_ms_max.max(cpu_ms);
        let mut s = lock(&self.shared);
        s.stats.cpu_ms = cpu_ms;
        if s.cpu_ms.len() >= 20_000 {
            s.cpu_ms.remove(0);
        }
        s.cpu_ms.push(cpu_ms as f32);
        if let Some(ms) = self.last_output.gpu_ms {
            if s.gpu_ms.len() >= 20_000 {
                s.gpu_ms.remove(0);
            }
            s.gpu_ms.push(ms);
        }
        if let Some([advect, erode]) = self.last_output.sediment_ms {
            if s.sediment_ms.len() >= 20_000 {
                s.sediment_ms.remove(0);
            }
            s.sediment_ms.push(advect * self.substeps as f32 + erode);
        }
    }

    fn invariants(&self, _world: &VoxelWorld) -> InvariantReport {
        InvariantReport {
            violations: self.ledger.violations.clone(),
        }
    }

    fn state_hash(&self) -> u64 {
        let grid = self.gpu.snapshot().map_or(0, |s| s.hash());
        let mut h = grid ^ 0x9E37_79B9_7F4A_7C15;
        if let Some(bed) = &self.bed {
            h = h.rotate_left(11) ^ self.gpu.snapshot_sediment().map_or(0, |s| s.hash());
            for (&(x, z), d) in &bed.debt {
                h = h.rotate_left(5) ^ (x as u64) ^ ((z as u64) << 24);
                for &v in d {
                    h = h.rotate_left(3) ^ (v as u64);
                }
            }
        }
        for (&(x, z), &w) in self.store.iter() {
            h = h.rotate_left(7) ^ (x as u64) ^ ((z as u64) << 20) ^ w.wrapping_mul(31);
        }
        h
    }

    fn summary(&self) -> Option<String> {
        let l = &self.ledger;
        Some(format!(
            "{} ticks, surface {:.3} m3 soil {:.3} m3 store {:.4} m3, rain {:.3} m3 inflow {:.3} m3 evaporated {:.4} m3 drained {:.4} m3 out {:.3} m3, gpu max {:.3} ms, cpu max {:.2} ms, ledger {}",
            l.ticks_applied,
            self.last_output.totals.surface_hu as f64 * HU_M3,
            self.last_output.totals.soil_hu as f64 * HU_M3,
            self.store_total_w() as f64 / W_PER_HU as f64 * HU_M3,
            l.rain_hu as f64 * HU_M3,
            l.inflow_hu as f64 * HU_M3,
            l.evaporated_hu as f64 * HU_M3,
            l.drained_hu as f64 * HU_M3,
            l.boundary_out_hu as f64 * HU_M3,
            self.summary_gpu_ms_max,
            self.summary_cpu_ms_max,
            if l.violations.is_empty() {
                "exact".to_owned()
            } else {
                format!("{} VIOLATIONS", l.violations.len())
            }
        ))
    }
}

impl Hydro {
    /// Whether the window cell is over a chunk column that is ready.
    fn cell_ready(&self, cell: (i32, i32)) -> bool {
        self.columns
            .get(&(
                cell.0.div_euclid(CELLS_PER_CHUNK),
                cell.1.div_euclid(CELLS_PER_CHUNK),
            ))
            .is_some_and(|c| c.ready)
    }

    /// Applies the exchange requests of the voxel water simulation and publishes the states of
    /// the watched cells. Runs after the tick's cell records are built and before they are
    /// uploaded; the GPU is idle (the previous tick was collected), so one small readback gives
    /// the exact depths. Requests for cells outside the window, over unready columns or being
    /// rewritten by this tick's records are rejected (applied 0).
    fn exchange_with_voxels(
        &mut self,
        tick: u64,
        updates: &mut BTreeMap<u32, CellUpdate>,
        exits: &BTreeMap<u32, (i32, i32)>,
        record: &mut TickRecord,
    ) {
        let Some(port) = self.coupling.clone() else {
            return;
        };
        let (watch, requests) = port.drain_for_tick();
        let window = self.origin.map(|(ox, oz)| WindowInfo {
            origin_cell: (ox, oz),
            cells: self.n,
        });
        let mut results: Vec<ExchangeResult> = Vec::with_capacity(requests.len());
        let eligible = |h: &Self, cell: (i32, i32)| -> Option<u32> {
            let w = window?;
            if !w.contains(cell) || !h.cell_ready(cell) {
                return None;
            }
            let slot = h.slot(cell.0, cell.1);
            if exits.contains_key(&slot) {
                return None;
            }
            match updates.get(&slot) {
                Some(u)
                    if u.mode & CellUpdate::INIT != 0
                        || u.flags & CellUpdate::FLAG_BLOCKED != 0 =>
                {
                    None
                }
                _ => Some(slot),
            }
        };
        // Cells to read: the watched ones and those with requests, in a fixed order.
        let mut cells: Vec<(i32, i32)> = watch;
        cells.extend(requests.iter().map(|r| r.cell));
        cells.sort_unstable();
        cells.dedup();
        let cells: Vec<((i32, i32), u32)> = cells
            .into_iter()
            .filter_map(|c| eligible(self, c).map(|s| (c, s)))
            .take(crate::gpu::MAX_READ_CELLS)
            .collect();
        let slots: Vec<u32> = cells.iter().map(|&(_, s)| s).collect();
        let read = match self.gpu.read_cells(&slots) {
            Ok(r) => r,
            Err(e) => {
                tracing::error!("hydro cell readback failed: {e}");
                for r in requests {
                    results.push(ExchangeResult {
                        cell: r.cell,
                        requested_hu: r.delta_hu,
                        applied_hu: 0,
                    });
                }
                port.publish(tick, window, Vec::new(), results);
                return;
            }
        };
        // Depth the cell will have once this tick's records are applied.
        let mut depth: BTreeMap<(i32, i32), (u32, i64)> = BTreeMap::new();
        for (&(cell, slot), &(_, d)) in cells.iter().zip(&read) {
            let pending = updates.get(&slot).map_or(0, |u| i64::from(u.add_depth_hu));
            depth.insert(cell, (slot, i64::from(d) + pending));
        }
        for r in requests {
            let applied = match depth.get_mut(&r.cell) {
                None => 0,
                Some((slot, d)) => {
                    let applied = if r.delta_hu >= 0 {
                        r.delta_hu
                    } else {
                        -(-r.delta_hu).min((*d).max(0))
                    };
                    if applied != 0 {
                        *d += applied;
                        let u = updates.entry(*slot).or_insert_with(|| CellUpdate {
                            slot: *slot,
                            ..CellUpdate::default()
                        });
                        u.add_depth_hu += applied as i32;
                        if applied > 0 {
                            record.exchange_in_hu += applied as u64;
                        } else {
                            record.exchange_out_hu += (-applied) as u64;
                        }
                    }
                    applied
                }
            };
            results.push(ExchangeResult {
                cell: r.cell,
                requested_hu: r.delta_hu,
                applied_hu: applied,
            });
        }
        let states: Vec<CellState> = cells
            .iter()
            .filter_map(|&(cell, slot)| {
                let (_, d) = *depth.get(&cell)?;
                Some(CellState {
                    cell,
                    ground_um: self.ground_um[slot as usize],
                    depth_hu: d,
                })
            })
            .collect();
        port.publish(tick, window, states, results);
    }

    /// Whether the chunk column of `slot` is ready (not blocked). Slots are unique per cell of
    /// the window, so the owning cell is found from the origin.
    fn slot_ready(&self, slot: u32) -> bool {
        let Some((ox, oz)) = self.origin else {
            return false;
        };
        let n = self.n;
        let sx = (slot as i32) % n;
        let sz = (slot as i32) / n;
        let lx = (sx - ox).rem_euclid(n);
        let lz = (sz - oz).rem_euclid(n);
        let cc = (
            (ox + lx).div_euclid(CELLS_PER_CHUNK),
            (oz + lz).div_euclid(CELLS_PER_CHUNK),
        );
        self.columns.get(&cc).is_some_and(|c| c.ready)
    }
}

const _: () = assert!(CELLS_PER_COLUMN == 64);

#[cfg(test)]
mod tests {
    use super::*;

    /// Settles a queue the way `process_bed_edits` takes columns from it, round after round, and
    /// returns the columns in the order they were taken, with the tick each was taken on.
    fn run_rounds(queue_len: usize, rounds: u64, spread: bool) -> Vec<(i32, u64)> {
        let mut queue: VecDeque<i32> = (0..queue_len as i32).collect();
        let mut taken_log = Vec::new();
        let mut round = BedRound::default();
        for tick in 0..rounds * BED_ROUND_TICKS {
            let k = tick % BED_ROUND_TICKS;
            if k == 0 {
                round = BedRound::start(queue.len());
            }
            // The batch takes the whole budget on the first tick of the round, the spread the
            // slices of it.
            let budget = match (spread, k) {
                (true, _) => round.slice(k),
                (false, 0) => round.budget,
                (false, _) => 0,
            };
            let mut taken = 0;
            while taken < budget && round.taken < round.first_len {
                let Some(c) = queue.pop_front() else { break };
                taken += 1;
                round.taken += 1;
                taken_log.push((c, tick));
            }
        }
        taken_log
    }

    /// The spread bed round settles the same columns in the same order as the batch it replaced,
    /// only on different ticks: the slices add up to the round budget, and a hash of the order
    /// of the columns agrees.
    #[test]
    fn spread_bed_round_takes_the_columns_of_the_batch() {
        let hash = |log: &[(i32, u64)]| {
            log.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &(c, _)| {
                (h ^ u64::from(c as u32)).wrapping_mul(0x0000_0100_0000_01b3)
            })
        };
        for queue_len in [0, 1, 7, 119, 120, 121, 500, 2400] {
            let round = BedRound::start(queue_len);
            let sum: usize = (0..BED_ROUND_TICKS).map(|k| round.slice(k)).sum();
            assert_eq!(sum, round.budget);
            let batch = run_rounds(queue_len, 3, false);
            let spread = run_rounds(queue_len, 3, true);
            assert_eq!(batch.len(), spread.len(), "queue of {queue_len}");
            assert_eq!(hash(&batch), hash(&spread), "queue of {queue_len}");
            // The spread version takes at most a slice per tick (a few, not all at once).
            let mut per_tick = std::collections::BTreeMap::new();
            for &(_, t) in &spread {
                *per_tick.entry(t).or_insert(0usize) += 1;
            }
            let most = per_tick.values().copied().max().unwrap_or(0);
            assert!(most <= round.slice(0) + 1, "{most}");
        }
    }
}
