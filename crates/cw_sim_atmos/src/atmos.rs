//! The atmosphere subsystem: window placement and scrolling, statics from the voxels, the sparse
//! store of the air outside the window, the exact ledger and the handle for the application.

use crate::config::{AtmosConfig, SCROLL_HYSTERESIS_CELLS};
use crate::gas::{Ambient, CellState, GasTables, SLOTS};
use crate::gpu::{
    AtmosError, AtmosGpu, CellRecord, GatheredCell, GridSnapshot, MinimapRequest, PendingTick,
    QUANTITIES, SnapshotParts, StepInput, TickOutput,
};
use crate::persist::{AtmosState, CellKey, StateError};
use crate::scan::{CELLS_PER_CHUNK_VOLUME, CellScan, GasMaterials, chunk_loaded, scan_chunk};
use crate::units::{CELL_SIZE_M, CELLS_PER_CHUNK, cell_of_m};
use cw_core::coords::ChunkPos;
use cw_core::ids::MaterialId;
use cw_data::{GasRegistry, MaterialRegistry};
use cw_sim::{InvariantReport, SimContext, Subsystem, WakePolicy};
use cw_voxel::{ChunkSlot, VoxelWorld};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

/// Ticks between looks at the chunks of the window that were not loaded.
const READINESS_INTERVAL_TICKS: u64 = 5;
/// Chunks of the watch list looked at per check.
const WATCH_PER_CHECK: usize = 2048;
/// Chunks rescanned per tick at least once the window exists (the rest waits in the backlog, in
/// round-robin order: a lag of a second in the statics of a busy chunk costs nothing, a scan
/// costs 10 us).
const MIN_SCANS_PER_TICK: usize = 3;
/// A backlog drains faster: this many more chunks per tick for every this many waiting.
const BACKLOG_DRAIN_DIVISOR: usize = 8;
/// Ticks between debug slices.
const MINIMAP_INTERVAL_TICKS: u64 = 4;
/// Largest violation list kept.
const MAX_VIOLATIONS: usize = 16;
/// Records per batch when the first window is built.
const INIT_BATCH: usize = 32_768;

/// Statistics for the debug UI.
#[derive(Clone, Debug, Default)]
pub struct AtmosStats {
    /// Ticks run.
    pub tick: u64,
    /// Absolute cell coordinates of the window's minimum corner, if it exists.
    pub origin_cell: Option<[i32; 3]>,
    /// Substeps of the last tick.
    pub substeps: u32,
    /// Tiles awake in the busiest substep of the last tick, and tiles in the window.
    pub awake_tiles: u32,
    /// Tiles in the window.
    pub tiles: u32,
    /// GPU time of the last measured tick in ms (timestamp queries).
    pub gpu_ms: Option<f32>,
    /// CPU time of the last tick in ms.
    pub cpu_ms: f64,
    /// Largest fraction of a sender's gas that a face wanted per substep.
    pub max_fraction: f32,
    /// The ledger holds exactly.
    pub ledger_ok: bool,
    /// Non-ambient cells held outside the window.
    pub store_cells: usize,
    /// Fluxes cut at the `u32` range, cumulative.
    pub saturations: u64,
    /// Ticks that wanted more substeps than allowed, cumulative.
    pub capped_substeps: u64,
    /// What the window holds in moles per species slot (as of the last ledger check).
    pub window_moles: [f64; SLOTS],
    /// Internal energy of the window gas in J (as of the last ledger check).
    pub window_energy_j: f64,
    /// Chunks waiting for a scan.
    pub backlog_chunks: usize,
    /// Chunks of the window that are not loaded.
    pub unloaded_chunks: usize,
}

/// Exact accounting of everything that crosses the window: per species slot and for the energy
/// (index [`SLOTS`]), in units of 1 umol and 1 mJ.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AtmosLedger {
    /// What the window held at the last check.
    pub window: [u64; QUANTITIES],
    /// What the store (outside the window) holds now.
    pub store: [u64; QUANTITIES],
    /// Cumulative: from the reservoir into the window (border faces, ambient fill of cells that
    /// became gas, source term additions).
    pub imported: [u64; QUANTITIES],
    /// Cumulative: from the window to the reservoir (border faces, cells filled with solid, cells
    /// that left the window at ambient, source term removals).
    pub exported: [u64; QUANTITIES],
    /// Tick of the last check.
    pub checked_tick: u64,
    /// Checks made.
    pub checks: u64,
    /// What went wrong (the window plus the store plus the exports must equal the imports).
    pub violations: Vec<String>,
}

impl AtmosLedger {
    /// Whether every check held.
    pub fn is_exact(&self) -> bool {
        self.violations.is_empty()
    }
}

/// A debug slice of the window as RGBA pixels, `dim.0 x dim.1` (x right, z down).
#[derive(Clone, Debug)]
pub struct Minimap {
    /// Width and height in cells.
    pub dim: (u32, u32),
    /// RGBA8 pixels.
    pub rgba: Vec<u8>,
    /// Tick it was taken at.
    pub tick: u64,
    /// Origin of the window then.
    pub origin_cell: [i32; 3],
    /// Local y level of the slice.
    pub level: u32,
}

/// What the debug slice shows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MinimapSetting {
    /// 0 = mole fraction of the species `species`, 1 = temperature in K, 2 = pressure minus the
    /// ambient pressure in Pa.
    pub mode: u32,
    /// Species slot for mode 0.
    pub species: u32,
    /// World height of the slice in metres.
    pub slice_y_m: f64,
    /// Value at the bottom of the colour ramp.
    pub lo: f32,
    /// Value at the top.
    pub hi: f32,
}

/// Summary of a series of timings in ms.
#[derive(Clone, Debug, Default)]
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

/// A copy of the window state with its placement.
#[derive(Clone, Debug)]
pub struct WindowSnapshot {
    /// Absolute cell of the window's minimum corner.
    pub origin_cell: [i32; 3],
    /// Window size in cells.
    pub dims: [u32; 3],
    /// The grid state in slot order.
    pub grid: GridSnapshot,
}

impl WindowSnapshot {
    /// The state and gas voxels of the cell at the absolute cell coordinates `c`, `None` outside
    /// the window.
    pub fn cell(&self, c: [i32; 3]) -> Option<(CellState, u32)> {
        let mut local = [0usize; 3];
        for a in 0..3 {
            let l = c[a] - self.origin_cell[a];
            if l < 0 || l >= self.dims[a] as i32 {
                return None;
            }
            local[a] = c[a].rem_euclid(self.dims[a] as i32) as usize;
        }
        let slot = (local[2] * self.dims[1] as usize + local[1]) * self.dims[0] as usize + local[0];
        let g = self.grid.cell(slot);
        Some((
            CellState {
                moles: g.moles,
                energy: g.energy,
            },
            g.s0 & 1023,
        ))
    }
}

struct SourceTerm {
    cell: [i32; 3],
    delta: [i32; SLOTS],
    energy_mj: i32,
}

/// Origin cell and size of the window.
type Placement = ([i32; 3], [u32; 3]);

struct Shared {
    focus_m: Option<[f64; 3]>,
    minimap_setting: Option<MinimapSetting>,
    minimap: Option<Minimap>,
    stats: AtmosStats,
    ledger: AtmosLedger,
    sources: Vec<SourceTerm>,
    checkpoint_requested: bool,
    checkpoint: Option<Vec<u8>>,
    flush_requested: bool,
    flushed: bool,
    snapshot: Option<(SnapshotParts, Option<Placement>)>,
    gpu_ms: Vec<f32>,
    cpu_ms: Vec<f32>,
}

fn lock(m: &Mutex<Shared>) -> MutexGuard<'_, Shared> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Thread-safe handle to a running [`Atmos`]: focus and commands in, statistics and views out.
#[derive(Clone)]
pub struct AtmosHandle {
    shared: Arc<Mutex<Shared>>,
}

impl AtmosHandle {
    /// Where the window should be centred, in world metres. Call every frame.
    pub fn set_focus(&self, x_m: f64, y_m: f64, z_m: f64) {
        lock(&self.shared).focus_m = Some([x_m, y_m, z_m]);
    }

    /// Chooses the debug slice (`None` = none).
    pub fn set_minimap(&self, setting: Option<MinimapSetting>) {
        lock(&self.shared).minimap_setting = setting;
    }

    /// The latest debug slice.
    pub fn minimap(&self) -> Option<Minimap> {
        lock(&self.shared).minimap.clone()
    }

    /// Statistics.
    pub fn stats(&self) -> AtmosStats {
        lock(&self.shared).stats.clone()
    }

    /// The ledger.
    pub fn ledger(&self) -> AtmosLedger {
        lock(&self.shared).ledger.clone()
    }

    /// GPU timing summary (ms).
    pub fn gpu_timing(&self) -> TimingSummary {
        TimingSummary::of(&lock(&self.shared).gpu_ms)
    }

    /// CPU timing summary (ms).
    pub fn cpu_timing(&self) -> TimingSummary {
        TimingSummary::of(&lock(&self.shared).cpu_ms)
    }

    /// Queues a source term for the cell at the absolute cell coordinates `cell`: signed changes
    /// of the amounts in umol and of the energy in mJ, applied once (a removal takes at most what
    /// the cell holds). What moves counts in the ledger as import / export. This is the interface
    /// of fire and machines (M5 task C, M8).
    pub fn add_source(&self, cell: [i32; 3], delta_umol: [i32; SLOTS], energy_mj: i32) {
        lock(&self.shared).sources.push(SourceTerm {
            cell,
            delta: delta_umol,
            energy_mj,
        });
    }

    /// Asks for a checkpoint of the air outside the window (and of the non-ambient cells in it);
    /// fetch it with [`AtmosHandle::take_checkpoint`] after the next tick.
    pub fn request_checkpoint(&self) {
        lock(&self.shared).checkpoint_requested = true;
    }

    /// The serialised state produced by the last checkpoint, once (`atmos_state.bin`).
    pub fn take_checkpoint(&self) -> Option<Vec<u8>> {
        lock(&self.shared).checkpoint.take()
    }

    /// Writes the final checkpoint at the next tick and stops the subsystem; call before saving.
    pub fn flush_and_stop(&self) {
        lock(&self.shared).flush_requested = true;
    }

    /// Whether [`AtmosHandle::flush_and_stop`] has been carried out.
    pub fn flushed(&self) -> bool {
        lock(&self.shared).flushed
    }

    /// A blocking copy of the window state (tests, debugging). `None` before the first tick.
    pub fn snapshot(&self) -> Result<Option<WindowSnapshot>, AtmosError> {
        let (parts, window) = {
            let s = lock(&self.shared);
            match &s.snapshot {
                Some((p, Some(w))) => (p.clone(), *w),
                _ => return Ok(None),
            }
        };
        Ok(Some(WindowSnapshot {
            origin_cell: window.0,
            dims: window.1,
            grid: parts.snapshot()?,
        }))
    }
}

/// A fingerprint of the voxels a scan of `cp` reads: the chunk and its +x, +y, +z neighbours, and
/// the count of whole-chunk replacements (streaming).
fn chunk_key(world: &VoxelWorld, cp: ChunkPos) -> [u64; 5] {
    let part = |p: ChunkPos| match world.slot(p) {
        None => 0,
        Some(ChunkSlot::Uniform(v)) => (1 << 40) | v.material().index() as u64,
        Some(ChunkSlot::Mixed(c)) => (2 << 40) | c.version(),
    };
    let at = |d: [i32; 3]| ChunkPos::new(cp.0.x + d[0], cp.0.y + d[1], cp.0.z + d[2]);
    [
        part(cp),
        part(at([1, 0, 0])),
        part(at([0, 1, 0])),
        part(at([0, 0, 1])),
        world.slot_epoch(),
    ]
}

/// An update waiting for the end of the tick.
struct Update {
    rec: CellRecord,
    /// The cell replaces one that leaves the window.
    leaving: bool,
}

/// The records of a tick, one per slot.
struct Updates {
    list: Vec<Update>,
    index: Vec<u32>,
}

impl Updates {
    fn new(cells: usize) -> Self {
        Self {
            list: Vec::new(),
            index: vec![u32::MAX; cells],
        }
    }

    fn entry(&mut self, slot: u32) -> &mut Update {
        let at = self.index[slot as usize];
        if at == u32::MAX {
            self.index[slot as usize] = self.list.len() as u32;
            self.list.push(Update {
                rec: CellRecord {
                    slot,
                    ..CellRecord::default()
                },
                leaving: false,
            });
            let last = self.list.len() - 1;
            &mut self.list[last]
        } else {
            &mut self.list[at as usize]
        }
    }

    fn contains(&self, slot: u32) -> bool {
        self.index[slot as usize] != u32::MAX
    }

    fn take(&mut self) -> Vec<Update> {
        for u in &self.list {
            self.index[u.rec.slot as usize] = u32::MAX;
        }
        std::mem::take(&mut self.list)
    }
}

struct InFlight {
    pending: PendingTick,
    substeps: u32,
}

/// Adds a state to a per-quantity total.
fn add_state(total: &mut [u64; QUANTITIES], s: &CellState) {
    for (t, &m) in total.iter_mut().zip(&s.moles) {
        *t += u64::from(m);
    }
    total[SLOTS] += u64::from(s.energy);
}

/// Subtracts a state from a per-quantity total (never below zero).
fn sub_state(total: &mut [u64; QUANTITIES], s: &CellState) {
    for (t, &m) in total.iter_mut().zip(&s.moles) {
        *t = t.saturating_sub(u64::from(m));
    }
    total[SLOTS] = total[SLOTS].saturating_sub(u64::from(s.energy));
}

fn state_of(g: &GatheredCell) -> CellState {
    CellState {
        moles: g.moles,
        energy: g.energy,
    }
}

/// The atmosphere subsystem: register it after the other subsystems (it only reads the voxels).
pub struct Atmos {
    cfg: AtmosConfig,
    gpu: AtmosGpu,
    tables: GasTables,
    ambient: Ambient,
    gas_materials: GasMaterials,
    shared: Arc<Mutex<Shared>>,
    /// Absolute cell coordinates of local cell (0, 0, 0), multiples of 8.
    origin: Option<[i32; 3]>,
    /// Static words per slot as the GPU holds them.
    statics: Vec<[u32; 2]>,
    updates: Updates,
    /// Air outside the window (cells that differ from ambient).
    store: BTreeMap<CellKey, CellState>,
    ledger: AtmosLedger,
    in_flight: Option<InFlight>,
    substeps: u32,
    /// Chunks of the window whose statics are stale or unknown.
    backlog: BTreeSet<ChunkPos>,
    /// Chunks of the window that were not loaded at their last scan.
    watch: BTreeSet<ChunkPos>,
    watch_cursor: Option<ChunkPos>,
    /// Where the round robin of the rescans stopped.
    scan_cursor: Option<ChunkPos>,
    /// What the voxels of a chunk and of its +x, +y, +z neighbours looked like at its last scan.
    keys: FxHashMap<ChunkPos, [u64; 5]>,
    /// Sums of the CPU phases of the current 100 ticks (ms).
    prof: [f64; 6],
    /// Origin of the window before the scroll of this tick (to name the cells that leave).
    prev_origin_for_gather: Option<[i32; 3]>,
    last_loaded_total: usize,
    stopped: bool,
    saturations: u64,
    capped: u64,
    gpu_ms_max: f32,
    cpu_ms_max: f64,
    ticks: u64,
    window_moles: [f64; SLOTS],
    window_energy_j: f64,
}

impl Atmos {
    /// Creates the subsystem on a shared device. `gases` and the composition of the `air`
    /// material of `registry` define the ambient air.
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        cfg: AtmosConfig,
        gases: &GasRegistry,
        registry: &MaterialRegistry,
    ) -> Result<(Self, AtmosHandle), AtmosError> {
        let tables = GasTables::new(gases);
        let air = registry
            .get(MaterialId::AIR)
            .ok_or_else(|| AtmosError::Readback("the material registry has no air".into()))?;
        let fractions = gases
            .mole_fractions(air)
            .map_err(|e| AtmosError::Readback(e.to_string()))?;
        let ambient = Ambient::new(cfg.ambient.clone(), &tables, &fractions);
        let gpu = AtmosGpu::new(device, queue, &cfg, &tables)?;
        let cells = cfg.cells() as usize;
        let shared = Arc::new(Mutex::new(Shared {
            focus_m: None,
            minimap_setting: None,
            minimap: None,
            stats: AtmosStats {
                tiles: gpu.tile_count(),
                ledger_ok: true,
                ..AtmosStats::default()
            },
            ledger: AtmosLedger::default(),
            sources: Vec::new(),
            checkpoint_requested: false,
            checkpoint: None,
            flush_requested: false,
            flushed: false,
            snapshot: Some((gpu.snapshot_parts(), None)),
            gpu_ms: Vec::new(),
            cpu_ms: Vec::new(),
        }));
        let handle = AtmosHandle {
            shared: shared.clone(),
        };
        Ok((
            Self {
                cfg,
                gpu,
                tables,
                ambient,
                gas_materials: GasMaterials::new(registry),
                shared,
                origin: None,
                statics: vec![[0, 0]; cells],
                updates: Updates::new(cells),
                store: BTreeMap::new(),
                ledger: AtmosLedger::default(),
                in_flight: None,
                substeps: 1,
                backlog: BTreeSet::new(),
                watch: BTreeSet::new(),
                watch_cursor: None,
                scan_cursor: None,
                keys: FxHashMap::default(),
                prof: [0.0; 6],
                prev_origin_for_gather: None,
                last_loaded_total: 0,
                stopped: false,
                saturations: 0,
                capped: 0,
                gpu_ms_max: 0.0,
                cpu_ms_max: 0.0,
                ticks: 0,
                window_moles: [0.0; SLOTS],
                window_energy_j: 0.0,
            },
            handle,
        ))
    }

    /// Loads the air held outside the window from a state file (before the first tick).
    pub fn load_state(&mut self, bytes: &[u8]) -> Result<(), StateError> {
        let state = AtmosState::decode(bytes)?;
        for (key, cell) in state.cells {
            // The air of the file comes from outside the ledger's world: it counts as imported.
            if let Some(old) = self.store.insert(key, cell) {
                sub_state(&mut self.ledger.store, &old);
                sub_state(&mut self.ledger.imported, &old);
            }
            add_state(&mut self.ledger.store, &cell);
            add_state(&mut self.ledger.imported, &cell);
        }
        Ok(())
    }

    /// The gas tables (species names for the debug UI).
    pub fn tables(&self) -> &GasTables {
        &self.tables
    }

    /// The ambient atmosphere.
    pub fn ambient(&self) -> &Ambient {
        &self.ambient
    }

    /// The ledger.
    pub fn ledger(&self) -> &AtmosLedger {
        &self.ledger
    }

    fn dims_i32(&self) -> [i32; 3] {
        self.cfg.window_cells.map(|n| n as i32)
    }

    fn slot_of_abs(&self, c: [i32; 3]) -> u32 {
        let d = self.dims_i32();
        let g = [0, 1, 2].map(|a| c[a].rem_euclid(d[a]) as u32);
        (g[2] * d[1] as u32 + g[1]) * d[0] as u32 + g[0]
    }

    fn origin_slot(&self) -> [u32; 3] {
        let d = self.dims_i32();
        let o = self.origin.unwrap_or([0; 3]);
        [0, 1, 2].map(|a| o[a].rem_euclid(d[a]) as u32)
    }

    fn in_window(&self, origin: [i32; 3], c: [i32; 3]) -> bool {
        let d = self.dims_i32();
        (0..3).all(|a| c[a] >= origin[a] && c[a] < origin[a] + d[a])
    }

    /// The absolute cell that sat in slot `slot` in the window with the given origin.
    fn abs_of_slot(&self, origin: [i32; 3], slot: u32) -> [i32; 3] {
        let d = self.dims_i32();
        let s = [
            (slot % d[0] as u32) as i32,
            ((slot / d[0] as u32) % d[1] as u32) as i32,
            (slot / (d[0] as u32 * d[1] as u32)) as i32,
        ];
        [0, 1, 2].map(|a| origin[a] + (s[a] - origin[a]).rem_euclid(d[a]))
    }

    fn cell_centre_y_m(&self, cy: i32) -> f64 {
        (f64::from(cy) + 0.5) * CELL_SIZE_M
    }

    /// The origin the window should have for a focus in world metres.
    fn wanted_origin(&self, focus_m: [f64; 3], world: &VoxelWorld) -> [i32; 3] {
        let d = self.dims_i32();
        let b = world.bounds();
        let y_lo = b.min.0.y.div_euclid(8);
        let y_hi = (b.max.0.y + 7).div_euclid(8);
        let mut want = [0i32; 3];
        for a in 0..3 {
            want[a] = cell_of_m(focus_m[a]) - d[a] / 2;
        }
        want[1] = if y_hi - y_lo >= d[1] {
            want[1].clamp(y_lo, y_hi - d[1])
        } else {
            y_lo
        };
        want.map(|v| v.div_euclid(8) * 8)
    }

    fn upload_ambient(&mut self) {
        let Some(o) = self.origin else { return };
        let ny = self.cfg.window_cells[1] as i32;
        let levels: Vec<_> = (-1..=ny)
            .map(|l| self.ambient.level(self.cell_centre_y_m(o[1] + l)))
            .collect();
        self.gpu.set_ambient(&levels);
    }

    /// The state of a cell that becomes gas: what the store holds for it, else ambient air.
    fn new_cell_state(&mut self, cell: [i32; 3], vox: u32) -> CellState {
        let key = (cell[0], cell[1], cell[2]);
        if let Some(s) = self.store.remove(&key) {
            sub_state(&mut self.ledger.store, &s);
            return s;
        }
        let s = self.ambient.fill(self.cell_centre_y_m(cell[1]), vox);
        add_state(&mut self.ledger.imported, &s);
        s
    }

    /// Whether `s` differs from ambient air in a cell of `vox` gas voxels by more than the store
    /// tolerance.
    fn differs_from_ambient(&self, cell: [i32; 3], vox: u32, s: &CellState) -> bool {
        let a = self.ambient.fill(self.cell_centre_y_m(cell[1]), vox);
        let total: f64 = a.moles.iter().map(|&m| f64::from(m)).sum();
        let tol = f64::from(self.cfg.store_tolerance);
        (0..SLOTS).any(|i| (f64::from(s.moles[i]) - f64::from(a.moles[i])).abs() > tol * total)
            || (f64::from(s.energy) - f64::from(a.energy)).abs() > tol * f64::from(a.energy)
    }

    /// Writes the statics of a scanned chunk into the pending updates.
    fn apply_scan(
        &mut self,
        origin: [i32; 3],
        cp: ChunkPos,
        scans: &[CellScan; CELLS_PER_CHUNK_VOLUME],
    ) {
        let d = self.dims_i32();
        for (i, scan) in scans.iter().enumerate() {
            let (x, y, z) = ((i & 3) as i32, ((i >> 2) & 3) as i32, (i >> 4) as i32);
            let abs = [
                cp.0.x * CELLS_PER_CHUNK + x,
                cp.0.y * CELLS_PER_CHUNK + y,
                cp.0.z * CELLS_PER_CHUNK + z,
            ];
            if !self.in_window(origin, abs) {
                continue;
            }
            let border = [0, 1, 2].map(|a| abs[a] - origin[a] == d[a] - 1);
            let words = scan.words(border);
            let slot = self.slot_of_abs(abs);
            let old = self.statics[slot as usize];
            if words == old {
                continue;
            }
            self.statics[slot as usize] = words;
            let new_vox = words[0] & 1023;
            let old_vox = old[0] & 1023;
            let init = if old_vox == 0 && new_vox > 0 {
                Some(self.new_cell_state(abs, new_vox))
            } else {
                None
            };
            let u = self.updates.entry(slot);
            u.rec.mode |= CellRecord::STATIC;
            u.rec.s0 = words[0];
            u.rec.s1 = words[1];
            if let Some(s) = init {
                u.rec.mode |= CellRecord::INIT;
                u.rec.n = s.moles;
                u.rec.energy = s.energy;
            }
        }
    }

    /// Scans chunks (in parallel) and applies the results.
    fn rescan(&mut self, world: &VoxelWorld, origin: [i32; 3], chunks: &[ChunkPos]) {
        let gas = &self.gas_materials;
        // A handful of chunks is faster on this thread than handed to the pool.
        let scans: Vec<(ChunkPos, [CellScan; CELLS_PER_CHUNK_VOLUME])> = if chunks.len() < 48 {
            chunks
                .iter()
                .map(|&cp| (cp, scan_chunk(world, gas, cp)))
                .collect()
        } else {
            chunks
                .par_iter()
                .map(|&cp| (cp, scan_chunk(world, gas, cp)))
                .collect()
        };
        for (cp, s) in &scans {
            self.keys.insert(*cp, chunk_key(world, *cp));
            if chunk_loaded(world, *cp) {
                self.watch.remove(cp);
            } else {
                self.watch.insert(*cp);
            }
            self.apply_scan(origin, *cp, s);
        }
    }

    /// Chunks that cover the cells of the window.
    fn window_chunks(&self, origin: [i32; 3]) -> impl Iterator<Item = ChunkPos> + use<> {
        let d = self.dims_i32();
        let lo = origin.map(|v| v.div_euclid(CELLS_PER_CHUNK));
        let hi = [0, 1, 2].map(|a| (origin[a] + d[a] - 1).div_euclid(CELLS_PER_CHUNK));
        (lo[2]..=hi[2]).flat_map(move |z| {
            (lo[1]..=hi[1]).flat_map(move |y| (lo[0]..=hi[0]).map(move |x| ChunkPos::new(x, y, z)))
        })
    }

    /// Builds the first window: scans everything, then writes the cells in batches.
    fn build_window(&mut self, world: &VoxelWorld, origin: [i32; 3]) -> Result<(), AtmosError> {
        self.origin = Some(origin);
        self.upload_ambient();
        let chunks: Vec<ChunkPos> = self.window_chunks(origin).collect();
        let gas = &self.gas_materials;
        let scans: Vec<(ChunkPos, [CellScan; CELLS_PER_CHUNK_VOLUME])> = chunks
            .par_iter()
            .map(|&cp| (cp, scan_chunk(world, gas, cp)))
            .collect();
        let d = self.dims_i32();
        for (cp, s) in &scans {
            self.keys.insert(*cp, chunk_key(world, *cp));
            if !chunk_loaded(world, *cp) {
                self.watch.insert(*cp);
            }
            for (i, scan) in s.iter().enumerate() {
                let abs = [
                    cp.0.x * CELLS_PER_CHUNK + (i & 3) as i32,
                    cp.0.y * CELLS_PER_CHUNK + ((i >> 2) & 3) as i32,
                    cp.0.z * CELLS_PER_CHUNK + (i >> 4) as i32,
                ];
                let border = [0, 1, 2].map(|a| abs[a] - origin[a] == d[a] - 1);
                let slot = self.slot_of_abs(abs);
                self.statics[slot as usize] = scan.words(border);
            }
        }
        drop(scans);
        let mut batch: Vec<CellRecord> = Vec::with_capacity(INIT_BATCH);
        let origin_slot = self.origin_slot();
        for z in 0..d[2] {
            for y in 0..d[1] {
                for x in 0..d[0] {
                    let abs = [origin[0] + x, origin[1] + y, origin[2] + z];
                    let slot = self.slot_of_abs(abs);
                    let words = self.statics[slot as usize];
                    let vox = words[0] & 1023;
                    let mut rec = CellRecord {
                        slot,
                        mode: CellRecord::STATIC,
                        s0: words[0],
                        s1: words[1],
                        ..CellRecord::default()
                    };
                    if vox > 0 {
                        let s = self.new_cell_state(abs, vox);
                        rec.mode |= CellRecord::INIT;
                        rec.n = s.moles;
                        rec.energy = s.energy;
                    }
                    batch.push(rec);
                    if batch.len() == INIT_BATCH {
                        self.gpu.apply_updates(&batch, origin_slot, false)?;
                        batch.clear();
                    }
                }
            }
        }
        if !batch.is_empty() {
            self.gpu.apply_updates(&batch, origin_slot, false)?;
        }
        Ok(())
    }

    /// Moves the window to `new_origin`: the cells that leave are handed to the store (or the
    /// reservoir), the cells that enter start as unknown and are filled by the rescans.
    fn scroll_to(&mut self, new_origin: [i32; 3]) {
        let Some(old) = self.origin else { return };
        let d = self.dims_i32();
        self.origin = Some(new_origin);
        // Entering cells: those of the new window that were not in the old one.
        let mut entering = 0usize;
        for z in new_origin[2]..new_origin[2] + d[2] {
            for y in new_origin[1]..new_origin[1] + d[1] {
                for x in new_origin[0]..new_origin[0] + d[0] {
                    let abs = [x, y, z];
                    if self.in_window(old, abs) {
                        continue;
                    }
                    let slot = self.slot_of_abs(abs);
                    self.statics[slot as usize] = [0, 0];
                    let u = self.updates.entry(slot);
                    u.rec.mode = CellRecord::INIT | CellRecord::STATIC;
                    u.rec.s0 = 0;
                    u.rec.s1 = 0;
                    u.rec.n = [0; SLOTS];
                    u.rec.energy = 0;
                    u.leaving = true;
                    entering += 1;
                }
            }
        }
        self.prev_origin_for_gather = Some(old);
        self.upload_ambient();
        // Chunks to scan: the ones that hold entering cells, and the layers of cells whose
        // meaning as a border changed (the last cell of an axis in the old and in the new window).
        let in_new = |cp: &ChunkPos| {
            let lo = [cp.0.x, cp.0.y, cp.0.z].map(|v| v * CELLS_PER_CHUNK);
            (0..3).all(|a| lo[a] + CELLS_PER_CHUNK > new_origin[a] && lo[a] < new_origin[a] + d[a])
        };
        let old_chunks = |cp: &ChunkPos| {
            let lo = [cp.0.x, cp.0.y, cp.0.z].map(|v| v * CELLS_PER_CHUNK);
            (0..3).all(|a| lo[a] >= old[a] && lo[a] + CELLS_PER_CHUNK <= old[a] + d[a])
        };
        for cp in self.window_chunks(new_origin) {
            let inside_old = old_chunks(&cp);
            let c = [cp.0.x, cp.0.y, cp.0.z].map(|v| v * CELLS_PER_CHUNK);
            let last_layer = (0..3).any(|a| {
                let new_last = new_origin[a] + d[a] - 1;
                let old_last = old[a] + d[a] - 1;
                (c[a]..c[a] + CELLS_PER_CHUNK).contains(&new_last)
                    || (c[a]..c[a] + CELLS_PER_CHUNK).contains(&old_last)
            });
            if !inside_old || last_layer {
                self.backlog.insert(cp);
                self.keys.remove(&cp);
            }
        }
        self.backlog.retain(in_new);
        self.keys.retain(|cp, _| in_new(cp));
        self.watch.retain(in_new);
        tracing::debug!(?old, ?new_origin, entering, "atmosphere window scrolled");
    }

    /// Hands the state that cells leaving the window overwrote to the store or the reservoir.
    fn settle_leavers(&mut self, records: &[Update], gathered: &[GatheredCell]) {
        let prev = self.prev_origin_for_gather.take();
        for (u, g) in records.iter().zip(gathered) {
            // Only records that set the state overwrite anything.
            if u.rec.mode & CellRecord::INIT == 0 {
                continue;
            }
            let old = state_of(g);
            let vox = g.s0 & 1023;
            let is_empty = old.moles.iter().all(|&m| m == 0) && old.energy == 0;
            if is_empty {
                continue;
            }
            match (u.leaving, prev) {
                (true, Some(prev)) if vox > 0 => {
                    let cell = self.abs_of_slot(prev, u.rec.slot);
                    if self.differs_from_ambient(cell, vox, &old) {
                        self.store.insert((cell[0], cell[1], cell[2]), old);
                        add_state(&mut self.ledger.store, &old);
                    } else {
                        add_state(&mut self.ledger.exported, &old);
                    }
                }
                _ => add_state(&mut self.ledger.exported, &old),
            }
        }
    }

    fn choose_substeps(&mut self, out: &TickOutput, used: u32) {
        let per_tick = out.max_fraction * used as f32;
        let want = (per_tick / self.cfg.cfl_fraction).ceil().max(1.0) as u32;
        if want > self.cfg.max_substeps {
            self.capped += 1;
            if self.capped == 1 || self.capped.is_multiple_of(500) {
                tracing::warn!(
                    want,
                    cap = self.cfg.max_substeps,
                    capped_ticks = self.capped,
                    "atmosphere CFL condition violated: substeps capped"
                );
            }
        }
        self.substeps = want.min(self.cfg.max_substeps);
    }

    fn collect_previous(&mut self, t: u64) {
        let Some(f) = self.in_flight.take() else {
            return;
        };
        let out = match self.gpu.finish(f.pending) {
            Ok(o) => o,
            Err(e) => {
                tracing::error!("atmosphere disabled: {e}");
                self.stopped = true;
                return;
            }
        };
        self.choose_substeps(&out, f.substeps);
        if out.saturations > 0 {
            self.saturations += u64::from(out.saturations);
            tracing::warn!(
                cut = out.saturations,
                "atmosphere flux saturated at the u32 range (conservation holds, flow is cut)"
            );
        }
        if let Some(l) = &out.ledger {
            for q in 0..QUANTITIES {
                self.ledger.imported[q] += l.imported[q];
                self.ledger.exported[q] += l.exported[q];
            }
            self.ledger.window = l.totals;
            self.ledger.checks += 1;
            self.ledger.checked_tick = t.saturating_sub(1);
            for q in 0..QUANTITIES {
                let balance = i128::from(self.ledger.window[q])
                    + i128::from(self.ledger.store[q])
                    + i128::from(self.ledger.exported[q])
                    - i128::from(self.ledger.imported[q]);
                if balance != 0 && self.ledger.violations.len() < MAX_VIOLATIONS {
                    self.ledger.violations.push(format!(
                        "quantity {q} at tick {}: window {} + store {} + exported {} - imported {} = {balance}",
                        self.ledger.checked_tick,
                        self.ledger.window[q],
                        self.ledger.store[q],
                        self.ledger.exported[q],
                        self.ledger.imported[q]
                    ));
                }
            }
            for i in 0..SLOTS {
                self.window_moles[i] = self.ledger.window[i] as f64 * crate::units::MOLE_UNIT_MOL;
            }
            self.window_energy_j = self.ledger.window[SLOTS] as f64 * crate::units::ENERGY_UNIT_J;
        }
        let mut s = lock(&self.shared);
        s.stats.awake_tiles = out.awake_tiles;
        s.stats.max_fraction = out.max_fraction;
        s.stats.gpu_ms = out.gpu_ms;
        if let Some(ms) = out.gpu_ms {
            self.gpu_ms_max = self.gpu_ms_max.max(ms);
            if s.gpu_ms.len() >= 20_000 {
                s.gpu_ms.remove(0);
            }
            s.gpu_ms.push(ms);
        }
    }

    /// The state of the air outside the window and of the non-ambient cells in it, serialised.
    fn encode_state(&mut self) -> Vec<u8> {
        let mut state = AtmosState {
            cells: self.store.clone(),
        };
        if let Some(origin) = self.origin {
            match self.gpu.scan_non_ambient(self.origin_slot()) {
                Ok((cells, overflow)) => {
                    if overflow {
                        tracing::warn!(
                            max = self.cfg.max_checkpoint_cells,
                            "atmosphere checkpoint: more non-ambient cells than fit, the rest is lost"
                        );
                    }
                    for c in cells {
                        let abs = self.abs_of_slot(origin, c.slot);
                        state.cells.insert(
                            (abs[0], abs[1], abs[2]),
                            CellState {
                                moles: c.moles,
                                energy: c.energy,
                            },
                        );
                    }
                }
                Err(e) => tracing::error!("atmosphere checkpoint failed: {e}"),
            }
        }
        state.encode()
    }

    fn publish(&mut self, t: u64) {
        let mut s = lock(&self.shared);
        s.stats.tick = t;
        s.stats.origin_cell = self.origin;
        s.stats.substeps = self.substeps;
        s.stats.ledger_ok = self.ledger.is_exact();
        s.stats.store_cells = self.store.len();
        s.stats.saturations = self.saturations;
        s.stats.capped_substeps = self.capped;
        s.stats.window_moles = self.window_moles;
        s.stats.window_energy_j = self.window_energy_j;
        s.stats.backlog_chunks = self.backlog.len();
        s.stats.unloaded_chunks = self.watch.len();
        s.ledger = self.ledger.clone();
        let dims = self.cfg.window_cells;
        if let (Some((_, w)), Some(o)) = (s.snapshot.as_mut(), self.origin) {
            *w = Some((o, dims));
        }
    }
}

impl Subsystem for Atmos {
    fn name(&self) -> &str {
        "atmos"
    }

    fn wake_policy(&self) -> WakePolicy {
        // Only edits that change a material matter (gas volume, open faces), and only the chunk
        // they land in is woken. The work of a tick is the chunks woken for this subsystem
        // (`SimContext::pending_chunks`), not every chunk that is awake for someone: that is a
        // few chunks instead of hundreds. The face areas of a chunk's cells read its +x, +y, +z
        // neighbours; the fingerprint of the chunks (below) tells whether those changed.
        WakePolicy {
            reach_voxels: 0,
            own_reach_voxels: 0,
            on_value_changes: false,
        }
    }

    fn tick(&mut self, ctx: &mut SimContext<'_>) {
        let started = Instant::now();
        let t = ctx.tick.0;
        let awake: Vec<ChunkPos> = ctx.pending_chunks();
        for &c in &awake {
            ctx.settle(c);
        }
        let t_settle = started.elapsed().as_secs_f64() * 1.0e3;
        if self.stopped {
            return;
        }
        self.ticks = t + 1;
        let (focus, minimap_setting, flush, checkpoint_req, sources) = {
            let mut s = lock(&self.shared);
            (
                s.focus_m,
                s.minimap_setting,
                std::mem::take(&mut s.flush_requested),
                std::mem::take(&mut s.checkpoint_requested),
                std::mem::take(&mut s.sources),
            )
        };
        self.collect_previous(t);
        let t_collect = started.elapsed().as_secs_f64() * 1.0e3;
        let mut scanned = 0usize;
        if self.stopped {
            return;
        }
        if flush {
            let bytes = self.encode_state();
            let mut s = lock(&self.shared);
            s.checkpoint = Some(bytes);
            s.flushed = true;
            drop(s);
            self.stopped = true;
            self.publish(t);
            return;
        }
        let interval = self.cfg.checkpoint_interval_ticks;
        if checkpoint_req || (interval > 0 && t > 0 && t.is_multiple_of(interval)) {
            let bytes = self.encode_state();
            lock(&self.shared).checkpoint = Some(bytes);
        }

        let world: &VoxelWorld = ctx.world;
        // Window placement.
        let mut first = false;
        if let Some(f) = focus {
            let want = self.wanted_origin(f, world);
            match self.origin {
                None => {
                    if let Err(e) = self.build_window(world, want) {
                        tracing::error!("atmosphere disabled: {e}");
                        self.stopped = true;
                        return;
                    }
                    first = true;
                }
                Some(o) => {
                    let far = (0..3).any(|a| (want[a] - o[a]).abs() >= SCROLL_HYSTERESIS_CELLS);
                    if far {
                        self.scroll_to(want);
                    }
                }
            }
        }
        let Some(origin) = self.origin else {
            self.publish(t);
            return;
        };

        // Rescans: edited chunks, the backlog and chunks that finished loading.
        for &cp in &awake {
            let lo = [cp.0.x, cp.0.y, cp.0.z].map(|v| v * CELLS_PER_CHUNK);
            if (0..3).all(|a| {
                lo[a] + CELLS_PER_CHUNK > origin[a]
                    && lo[a] < origin[a] + self.cfg.window_cells[a] as i32
            }) {
                // The face areas of a chunk's cells depend on the +x, +y, +z neighbours: when
                // `cp` changed, so may the chunks that read it (their fingerprint tells).
                for d in [[0, 0, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1]] {
                    self.backlog
                        .insert(ChunkPos::new(cp.0.x + d[0], cp.0.y + d[1], cp.0.z + d[2]));
                }
            }
        }
        let t_wake = started.elapsed().as_secs_f64() * 1.0e3;
        let loaded_total = world.loaded_chunk_count();
        if t.is_multiple_of(READINESS_INTERVAL_TICKS)
            && (loaded_total != self.last_loaded_total || t.is_multiple_of(200))
            && !self.watch.is_empty()
        {
            self.last_loaded_total = loaded_total;
            let from = self.watch_cursor.unwrap_or(ChunkPos::new(i32::MIN, 0, 0));
            let mut checked = 0usize;
            let mut last = None;
            let batch: Vec<ChunkPos> = self
                .watch
                .range(from..)
                .chain(self.watch.range(..from))
                .take(WATCH_PER_CHECK)
                .copied()
                .collect();
            for cp in batch {
                checked += 1;
                last = Some(cp);
                if chunk_loaded(world, cp) {
                    self.backlog.insert(cp);
                }
            }
            self.watch_cursor = last.filter(|_| checked == WATCH_PER_CHECK);
        }
        if !self.backlog.is_empty() && !first {
            let mut todo: Vec<ChunkPos> = Vec::new();
            let cap = MIN_SCANS_PER_TICK + self.backlog.len() / BACKLOG_DRAIN_DIVISOR;
            while todo.len() < cap {
                let next = match self.scan_cursor {
                    Some(c) => self.backlog.range(c..).next().copied(),
                    None => None,
                }
                .or_else(|| self.backlog.first().copied());
                let Some(cp) = next else {
                    break;
                };
                self.backlog.remove(&cp);
                self.scan_cursor = Some(cp);
                // A chunk whose voxels are as they were at its last scan needs no new one.
                if self.keys.get(&cp) != Some(&chunk_key(world, cp)) {
                    todo.push(cp);
                }
            }
            scanned = todo.len();
            self.rescan(world, origin, &todo);
        } else if first {
            self.backlog.clear();
        }

        // Source terms (a cell with a pending write waits for the next tick).
        let mut deferred = Vec::new();
        for src in sources {
            let live = self.in_window(origin, src.cell) && {
                let slot = self.slot_of_abs(src.cell);
                self.statics[slot as usize][0] & 1023 > 0 && !self.updates.contains(slot)
            };
            if live {
                let slot = self.slot_of_abs(src.cell);
                let r = CellRecord::add(slot, src.delta, src.energy_mj);
                self.updates.entry(slot).rec = r;
            } else if self.in_window(origin, src.cell) {
                deferred.push(src);
            }
        }
        if !deferred.is_empty() {
            lock(&self.shared).sources.extend(deferred);
        }

        // Upload (gathering what is overwritten first).
        let t_scan = started.elapsed().as_secs_f64() * 1.0e3;
        let records = self.updates.take();
        let n_records = records.len();
        if !records.is_empty() {
            let list: Vec<CellRecord> = records.iter().map(|u| u.rec).collect();
            let want_gathered = records.iter().any(|u| u.leaving);
            match self
                .gpu
                .apply_updates(&list, self.origin_slot(), want_gathered)
            {
                Ok(gathered) => {
                    if want_gathered {
                        self.settle_leavers(&records, &gathered);
                    }
                }
                Err(e) => {
                    tracing::error!("atmosphere disabled: {e}");
                    self.stopped = true;
                    return;
                }
            }
        }

        let t_apply = started.elapsed().as_secs_f64() * 1.0e3;
        // The tick itself.
        let with_ledger = self.cfg.ledger_interval_ticks > 0
            && (t.is_multiple_of(self.cfg.ledger_interval_ticks) || checkpoint_req);
        let minimap = minimap_setting
            .filter(|_| t.is_multiple_of(MINIMAP_INTERVAL_TICKS))
            .map(|m| MinimapRequest {
                mode: m.mode,
                level: (cell_of_m(m.slice_y_m) - origin[1])
                    .clamp(0, self.cfg.window_cells[1] as i32 - 1) as u32,
                species: m.species,
                lo: m.lo,
                hi: m.hi,
            });
        let substeps = self.substeps;
        let pending = self.gpu.step(&StepInput {
            tick: t as u32,
            substeps,
            origin_slot: self.origin_slot(),
            with_ledger,
            minimap,
        });

        self.in_flight = Some(InFlight { pending, substeps });
        if let (Some(pixels), Some(o)) = (self.gpu.take_minimap(), self.origin) {
            let dims = self.cfg.window_cells;
            let rgba: Vec<u8> = pixels.iter().flat_map(|p| p.to_le_bytes()).collect();
            let level = minimap_setting.map_or(0, |m| {
                (cell_of_m(m.slice_y_m) - o[1]).clamp(0, dims[1] as i32 - 1) as u32
            });
            lock(&self.shared).minimap = Some(Minimap {
                dim: (dims[0], dims[2]),
                rgba,
                tick: t,
                origin_cell: o,
                level,
            });
        }
        self.publish(t);
        let cpu_ms = started.elapsed().as_secs_f64() * 1.0e3;
        let marks = [
            t_settle,
            t_collect - t_settle,
            t_wake - t_collect,
            t_scan - t_wake,
            t_apply - t_scan,
            cpu_ms - t_apply,
        ];
        for (acc, m) in self.prof.iter_mut().zip(marks) {
            *acc += m;
        }
        if t.is_multiple_of(100) {
            let mean = self.prof.map(|v| v / 100.0);
            self.prof = [0.0; 6];
            tracing::debug!(
                t,
                substeps,
                awake_tiles = lock(&self.shared).stats.awake_tiles,
                scanned,
                records = n_records,
                backlog = self.backlog.len(),
                settle_ms = mean[0],
                collect_ms = mean[1],
                placement_and_awake_ms = mean[2],
                rescan_ms = mean[3],
                upload_ms = mean[4],
                step_and_publish_ms = mean[5],
                "atmosphere CPU per tick (mean of the last 100)"
            );
        }
        self.cpu_ms_max = self.cpu_ms_max.max(cpu_ms);
        let mut s = lock(&self.shared);
        s.stats.cpu_ms = cpu_ms;
        if s.cpu_ms.len() >= 20_000 {
            s.cpu_ms.remove(0);
        }
        s.cpu_ms.push(cpu_ms as f32);
    }

    fn invariants(&self, _world: &VoxelWorld) -> InvariantReport {
        InvariantReport {
            violations: self.ledger.violations.clone(),
        }
    }

    fn state_hash(&self) -> u64 {
        let mut h: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut mix = |x: u64| h = (h.rotate_left(5) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95);
        for v in self.origin.unwrap_or([0; 3]) {
            mix(v as u64);
        }
        for q in 0..QUANTITIES {
            mix(self.ledger.window[q]);
            mix(self.ledger.imported[q]);
            mix(self.ledger.exported[q]);
            mix(self.ledger.store[q]);
        }
        for (&(x, y, z), c) in &self.store {
            mix(x as u64 ^ ((y as u64) << 20) ^ ((z as u64) << 40));
            for m in c.moles {
                mix(u64::from(m));
            }
            mix(u64::from(c.energy));
        }
        mix(u64::from(self.substeps));
        h
    }

    fn summary(&self) -> Option<String> {
        let l = &self.ledger;
        Some(format!(
            "{} ticks, window {:.1} mol of gas, {} stored cells, gpu max {:.3} ms, cpu max {:.2} ms, substeps {}, {} capped, {} saturated, ledger {}",
            self.ticks,
            self.window_moles.iter().sum::<f64>(),
            self.store.len(),
            self.gpu_ms_max,
            self.cpu_ms_max,
            self.substeps,
            self.capped,
            self.saturations,
            if l.violations.is_empty() {
                "exact".to_owned()
            } else {
                format!("{} VIOLATIONS", l.violations.len())
            }
        ))
    }
}
