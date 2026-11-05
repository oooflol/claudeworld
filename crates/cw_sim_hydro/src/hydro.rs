//! The hydro subsystem: the scrolling window over the voxel world, promotion and demotion of
//! water, the per-tick GPU step and the ledger.

use crate::columns::{
    CELLS_PER_COLUMN, ColumnProfile, MaterialTables, pour_cell, remove_runs, scan_column,
};
use crate::config::HydroConfig;
use crate::coupling::{CellState, CouplingPort, ExchangeResult, WindowInfo};
use crate::gpu::{
    CellUpdate, GridBuffers, GridSnapshot, HydroError, HydroGpu, PendingTick, TickInput,
    TickOutput, snapshot_grid,
};
use crate::inflow::{
    Edge, InflowCell, InflowSource, InflowState, NoInflow, RainHistory, RiverCrossing,
};
use crate::persist::{HydroState, SOIL_UNKNOWN, SoilColumn};
use crate::units::{CELL_SIZE_M, CELLS_PER_CHUNK, GRAVITY_M_S2, HU_M3, W_PER_HU, cell_of_m};
use crate::weather::Weather;
use cw_core::coords::ChunkPos;
use cw_core::time::TICK_DT_S;
use cw_sim::{InvariantReport, SimContext, Subsystem};
use cw_voxel::VoxelWorld;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

/// Ticks between checks whether chunk columns became loaded or were unloaded.
const READINESS_INTERVAL_TICKS: u64 = 5;
/// Ticks between forced rescans of columns that are loaded in part but not ready (the number of
/// loaded chunks, which normally triggers the rescan, may stay the same while chunks swap).
const FORCED_RECHECK_TICKS: u64 = 200;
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
/// Largest violation list kept.
const MAX_VIOLATIONS: usize = 16;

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
            self.sum_ms[section] += ms;
            self.max_ms[section] = self.max_ms[section].max(ms);
        }
        self.last = Some(Instant::now());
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

/// Hydro window and shallow water as a simulation subsystem.
pub struct Hydro {
    cfg: HydroConfig,
    seed: u64,
    gpu: HydroGpu,
    tables: Option<MaterialTables>,
    weather: Weather,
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
        };
        Ok((hydro, HydroHandle { shared }))
    }

    /// Connects the voxel water simulation (`cw_sim_fluid3d`): the hydro reports the watched
    /// cells and applies the exchange requests at the start of every tick.
    pub fn set_coupling(&mut self, port: CouplingPort) {
        self.coupling = Some(port);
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
        let mut s = lock(&self.shared);
        s.stats = stats;
        s.view = view;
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
                    + c.drained_hu
                    + c.boundary_out_hu
                    + record.exchange_out_hu,
            );
        if expected != Some(total) {
            self.violation(format!(
                "tick {}: grid holds {} HU, ledger expects {:?} (entered {}, added {}, exited {}, rain {}, evaporated {}, drained {}, out {})",
                record.tick,
                total,
                expected,
                record.entered_surface_hu + record.entered_soil_hu,
                record.added_hu,
                exited_surface + exited_soil,
                c.rain_hu,
                c.evaporated_hu,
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
        self.last_wave_mm_s = out.totals.max_wave_mm_s;
        self.last_max_speed_mm_s = out.totals.max_speed_mm_s;
        if let Some(ms) = out.gpu_ms {
            self.summary_gpu_ms_max = self.summary_gpu_ms_max.max(ms);
        }
        self.last_output = out;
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
        scan: &crate::columns::CellScan,
        blocked: bool,
    ) -> CellUpdate {
        CellUpdate {
            slot,
            mode: CellUpdate::STATIC,
            ground_um: scan.ground_um,
            soil_cap_hu: scan.soil_cap_hu,
            ks_bits: scan.ks_um_s.to_bits(),
            kb_bits: scan.kb_um_s.to_bits(),
            flags: if blocked { CellUpdate::FLAG_BLOCKED } else { 0 },
            ..CellUpdate::default()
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
                if fresh {
                    continue;
                }
                let mut u = self.static_record(slot, &crate::columns::CellScan::default(), true);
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
                let mut u = self.static_record(slot, &scan, blocked);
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
                    u.soil_w_hu = self.entry_soil((cx, cz), scan.soil_cap_hu);
                    record.entered_surface_hu += depth;
                    record.entered_soil_hu += u64::from(u.soil_w_hu);
                }
                self.ground_um[slot as usize] = scan.ground_um;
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
                            .unwrap_or_else(|| self.static_record(slot, &scan, true));
                        u.mode |= CellUpdate::STATIC;
                        u.ground_um = self.ground_um[slot as usize];
                        u.flags = CellUpdate::FLAG_BLOCKED;
                        updates.insert(slot, u);
                    }
                    continue;
                }
                let mut u = updates
                    .remove(&slot)
                    .unwrap_or_else(|| self.static_record(slot, &scan, false));
                u.mode |= CellUpdate::STATIC;
                u.ground_um = scan.ground_um;
                u.soil_cap_hu = scan.soil_cap_hu;
                u.ks_bits = scan.ks_um_s.to_bits();
                u.kb_bits = scan.kb_um_s.to_bits();
                u.flags = 0;
                if !ever_ready {
                    u.mode |= CellUpdate::INIT;
                    u.soil_w_hu = self.entry_soil((cx, cz), scan.soil_cap_hu);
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
                self.ground_um[slot as usize] = scan.ground_um;
                updates.insert(slot, u);
            }
            self.remove_water(world, profile);
            if let Some(state) = self.columns.get_mut(&cc) {
                state.ready = profile.ready;
                state.ever_ready |= profile.ready;
                state.lowest_ground_chunk = profile.lowest_ground_chunk;
                state.loaded_chunks = loaded;
            }
            self.note_versions(world, cc);
        }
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
            total_ms = rescan_started.elapsed().as_secs_f64() * 1.0e3,
            "hydro rescan"
        );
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
        if self.tables.is_none() {
            match MaterialTables::new(ctx.registry) {
                Ok(t) => self.tables = Some(t),
                Err(e) => {
                    tracing::error!("hydro disabled: {e}");
                    self.stopped = true;
                    return;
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
        let interval = self.cfg.checkpoint_interval_ticks;
        let requested = std::mem::take(&mut lock(&self.shared).checkpoint_requested);
        if requested || (interval > 0 && t > 0 && t.is_multiple_of(interval)) {
            let bytes = self.encode_state();
            lock(&self.shared).checkpoint = Some(bytes);
        }
        self.prof.mark(0);
        if let Some((peak, duration)) = storm {
            self.weather.trigger(t as f64 * TICK_DT_S, peak, duration);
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
            let want = (
                (cell_of_m(fx) - half).div_euclid(CELLS_PER_CHUNK) * CELLS_PER_CHUNK,
                (cell_of_m(fz) - half).div_euclid(CELLS_PER_CHUNK) * CELLS_PER_CHUNK,
            );
            let move_window = match self.origin {
                None => true,
                Some((ox, oz)) => {
                    (want.0 - ox).abs() >= crate::config::SCROLL_HYSTERESIS_CELLS
                        || (want.1 - oz).abs() >= crate::config::SCROLL_HYSTERESIS_CELLS
                }
            };
            if move_window {
                self.scroll_to(want, ctx.world, &mut updates, &mut exits, &mut record);
            }
        }
        self.prof.mark(1);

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
            self.prof.mark(9);
        }
        let awake: Vec<ChunkPos> = ctx.active_chunks().to_vec();
        for c in awake {
            ctx.settle(c);
        }

        // Weather.
        let t_mid = (t as f64 + 0.5) * TICK_DT_S;
        let rain_m_s = match rain_override {
            Some(mm_h) => mm_h / 3.6e6,
            None => self.weather.rain_rate_m_s(t_mid),
        };
        let storm_active = rain_override.is_none() && self.weather.storm_active(t_mid);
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
    }

    fn invariants(&self, _world: &VoxelWorld) -> InvariantReport {
        InvariantReport {
            violations: self.ledger.violations.clone(),
        }
    }

    fn state_hash(&self) -> u64 {
        let grid = self.gpu.snapshot().map_or(0, |s| s.hash());
        let mut h = grid ^ 0x9E37_79B9_7F4A_7C15;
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
