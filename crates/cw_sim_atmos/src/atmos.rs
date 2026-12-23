//! The atmosphere subsystem: window placement and scrolling, statics from the voxels, the sparse
//! store of the air outside the window, the exact ledger and the handle for the application.

use crate::config::{AtmosConfig, SCROLL_HYSTERESIS_CELLS};
use crate::fire::{CellDelta, CellView, CellViews, Fire, FireBooks, FireError, FireTables};
use crate::gas::{Ambient, CellState, GasTables, SLOTS};
use crate::gpu::{
    AtmosError, AtmosGpu, CellRecord, Condensed, GatheredCell, GridSnapshot, MATTER_ENERGY,
    MinimapRequest, PendingTick, QUANTITIES, SnapshotParts, StepInput, TickOutput,
};
use crate::heat::{HeatTables, MatterStatics, TransitionKind};
use crate::persist::{AtmosState, CellKey, StateError};
use crate::phase;
use crate::plume::{PlumeEnv, Statics};
use crate::scan::{
    CELLS_PER_CHUNK_VOLUME, CellScan, GasMaterials, ScanTables, chunk_loaded, scan_chunk,
};
use crate::units::{CELL_SIZE_M, CELLS_PER_CHUNK, TICK_DT_S, cell_of_m};
use cw_core::coords::ChunkPos;
use cw_core::ids::MaterialId;
use cw_data::{GasKind, GasRegistry, MaterialRegistry, ReactionRegistry};
use cw_sim::{
    AirOutcome, AirPort, AirRequest, AirView, ClimatePort, InvariantReport, SimContext, Subsystem,
    WakePolicy,
};
use cw_voxel::{ChunkSlot, VoxelWorld};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

/// Ticks between looks at the chunks of the window that were not loaded.
const READINESS_INTERVAL_TICKS: u64 = 5;
/// Ticks slower than this get a line with their sections (milliseconds).
const SLOW_TICK_MS: f64 = 25.0;
/// Chunks of the watch list looked at per check.
const WATCH_PER_CHECK: usize = 2048;
/// Chunks rescanned per tick at least once the window exists (the rest waits in the backlog, in
/// round-robin order: a lag of a second in the statics of a busy chunk costs nothing, a scan
/// costs 20 to 60 us now that it also sums the matter). A chunk that is edited again while it
/// waits is scanned once: a longer backlog is cheaper.
const MIN_SCANS_PER_TICK: usize = 2;
/// A backlog drains faster: this many more chunks per tick for every this many waiting. With the
/// 15 or so chunks that other subsystems edit per tick in a storm the backlog settles near 200
/// chunks, a lag of about a second.
const BACKLOG_DRAIN_DIVISOR: usize = 32;
/// Most chunks rescanned in one tick, however long the backlog. A burst (chunks streamed in as
/// the player walks, a wake storm after the bed edits) used to be scanned in one or two ticks of
/// 300 to 500 chunks, 30 to 60 ms of upload; this spreads it over the next ticks, in the same
/// order.
const MAX_SCANS_PER_TICK: usize = 48;
/// Chunks to rescan this tick with `backlog` waiting.
fn scans_this_tick(backlog: usize) -> usize {
    (MIN_SCANS_PER_TICK + backlog / BACKLOG_DRAIN_DIVISOR).min(MAX_SCANS_PER_TICK)
}

/// Ticks between debug slices.
const MINIMAP_INTERVAL_TICKS: u64 = 4;
/// Largest violation list kept.
const MAX_VIOLATIONS: usize = 16;
/// Records per batch when the first window is built.
const INIT_BATCH: usize = 32_768;
/// Cells per tick of which the voxel world owes condensed liquid that are settled at most.
const DEBTS_PER_TICK: usize = 64;
/// Ticks between looks at the chunks that hold liquid (the voxel water changes fill levels
/// without waking anything for the atmosphere).
const WET_INTERVAL_TICKS: u64 = 20;
/// Chunks with liquid looked at per check.
const WET_PER_CHECK: usize = 64;
/// Ticks between the scans for fuel that touches hot gas (a tool's ignition is immediate).
const IGNITION_INTERVAL_TICKS: u64 = 4;

/// Ticks between looks at the climate's ambient air (once a second).
pub const AMBIENT_POLL_TICKS: u64 = 20;
/// How far back the ambient air counts as ambient for the cells that leave the window: five
/// minutes, longer than air takes to cross the window.
pub const AMBIENT_MEMORY_TICKS: u64 = 6_000;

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
    /// Tiles that ran the heat pass in the last run.
    pub heat_tiles: u32,
    /// GPU time of the last heat pass in ms (timestamp queries).
    pub heat_gpu_ms: Option<f32>,
    /// Fill steps of condensed liquid that the voxel world still owes.
    pub water_debt_steps: u64,
    /// Sea-level temperature of the ambient air in K now, and its water vapour as a mole
    /// fraction (they follow the climate when one is attached).
    pub ambient_sea_level_k: f64,
    /// See above.
    pub ambient_vapour_fraction: f64,
    /// Voxels melted, fill steps boiled and fill steps condensed since the start.
    pub melted_voxels: u64,
    /// See above.
    pub boiled_steps: u64,
    /// See above.
    pub condensed_steps: u64,
    /// Energy held by vapour as latent heat, in mJ (the bound account: boiling adds, condensing
    /// returns; gas + matter + bound is conserved).
    pub latent_bound_mj: i128,
    /// Voxels burning now, and cells that hold them.
    pub burning_voxels: usize,
    /// See above.
    pub burning_cells: usize,
    /// Cells the fire reads back each tick.
    pub fire_probes: usize,
    /// Fuel voxels used up, ignitions and voxels that starved since the start.
    pub burnt_voxels: u64,
    /// See above.
    pub ignitions: u64,
    /// See above.
    pub starved_voxels: u64,
    /// Fuel burnt since the start in kg, and the heat released by the last tick in W.
    pub fuel_burnt_kg: f64,
    /// See above.
    pub fire_power_w: f64,
    /// CPU time of the fire in the last tick in ms.
    pub fire_ms: f64,
    /// Columns with a fire plume, cells the plume wrote to in the last tick, the highest top
    /// above its base in m, and the CPU time of the plume in ms.
    pub plume_columns: u32,
    /// See above.
    pub plume_cells: u32,
    /// See above.
    pub plume_top_m: f32,
    /// See above.
    pub plume_ms: f64,
    /// Smoke that settled onto surfaces since the start, in mol.
    pub deposited_mol: f64,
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
    /// Cumulative: aerosol (smoke) that settled onto a surface; it is also counted in
    /// `exported` (it left the gas), the element ledger counts it as deposited carbon.
    pub deposited: [u64; QUANTITIES],
    /// Energy bound in vapour as latent heat, in mJ: what boiling took from the matter and did
    /// not give to the gas as sensible energy, less what condensing gave back. Gas energy plus
    /// 1000 times the matter enthalpy plus this is conserved (apart from the exports and
    /// imports).
    pub latent_bound_mj: i128,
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
    /// Local level of the slice along its normal axis (y for a horizontal slice, else z or x).
    pub level: u32,
    /// The slice plane, see [`MinimapSetting::axis`].
    pub axis: u32,
}

/// What a renderer needs to read the grid: the GPU buffers of the shared device (nothing is
/// copied) and the placement of the window. Layout of the buffers (ADR 0005, `units.rs`): cells
/// in slot order (`(z * ny + y) * nx + x`, toroidal: local cell `l` is in slot `(l + origin_slot)
/// mod dims`); `moles` has 8 `u32` per cell (umol of each species slot), `energy` one `u32` (mJ),
/// `stat` two `u32` of which the low `gas_voxel_mask` bits of the first are the gas voxels.
#[derive(Clone, Debug)]
pub struct GridView {
    /// Amounts per species, 8 `u32` per cell.
    pub moles: wgpu::Buffer,
    /// Gas energy, one `u32` per cell.
    pub energy: wgpu::Buffer,
    /// Statics of the cells, two `u32` per cell.
    pub stat: wgpu::Buffer,
    /// Cells along x, y and z.
    pub dims: [u32; 3],
    /// Absolute cell coordinates of local cell (0, 0, 0).
    pub origin_cell: [i32; 3],
    /// Slot coordinates of local cell (0, 0, 0).
    pub origin_slot: [u32; 3],
    /// Cell edge in metres.
    pub cell_size_m: f64,
    /// Volume of one voxel in m3 (the unit of the gas voxel count).
    pub voxel_volume_m3: f64,
    /// Mask of the gas voxel count in the first statics word.
    pub gas_voxel_mask: u32,
}

/// What the debug slice shows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MinimapSetting {
    /// 0 = mole fraction of the species `species`, 1 = temperature in K, 2 = pressure minus the
    /// ambient pressure in Pa, 3 = temperature of the matter in K.
    pub mode: u32,
    /// Species slot for mode 0.
    pub species: u32,
    /// World coordinate in metres of the slice plane along its normal: y for a horizontal slice,
    /// z or x for a vertical one (see `axis`).
    pub slice_m: f64,
    /// 0 = horizontal slice (x right, z down), 1 = vertical slice across z (x right, y up),
    /// 2 = vertical slice across x (z right, y up).
    pub axis: u32,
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
    /// The slot (index into the grid arrays of [`WindowSnapshot::grid`]) of the cell at the
    /// absolute cell coordinates `c`, `None` outside the window.
    pub fn slot(&self, c: [i32; 3]) -> Option<usize> {
        let mut local = [0usize; 3];
        for a in 0..3 {
            let l = c[a] - self.origin_cell[a];
            if l < 0 || l >= self.dims[a] as i32 {
                return None;
            }
            local[a] = c[a].rem_euclid(self.dims[a] as i32) as usize;
        }
        Some((local[2] * self.dims[1] as usize + local[1]) * self.dims[0] as usize + local[0])
    }

    /// The state and gas voxels of the cell at the absolute cell coordinates `c`, `None` outside
    /// the window.
    pub fn cell(&self, c: [i32; 3]) -> Option<(CellState, u32)> {
        let g = self.grid.cell(self.slot(c)?);
        Some((
            CellState {
                moles: g.moles,
                energy: g.energy,
            },
            g.s0 & 1023,
        ))
    }
}

/// What fire looks like from outside: books and the list of voxels that burn.
#[derive(Clone, Debug, Default)]
pub struct FireSummary {
    /// Cumulative books.
    pub books: FireBooks,
    /// Burning voxels with the progress of each in micro steps of a whole voxel (reaction index,
    /// voxel coordinates).
    pub burning: Vec<([i32; 3], usize, u32)>,
}

struct SourceTerm {
    cell: [i32; 3],
    delta: [i32; SLOTS],
    energy_mj: i32,
    matter_j: i32,
}

/// Origin cell and size of the window.
type Placement = ([i32; 3], [u32; 3]);

struct Shared {
    focus_m: Option<[f64; 3]>,
    minimap_setting: Option<MinimapSetting>,
    minimap: Option<Minimap>,
    view: Option<GridView>,
    stats: AtmosStats,
    ledger: AtmosLedger,
    sources: Vec<SourceTerm>,
    /// Voxels the tool wants lit (centre and radius in voxels).
    ignitions: Vec<([i32; 3], i32)>,
    fire: FireSummary,
    fire_wanted_summary: bool,
    /// Clustered active fire positions `(world_m, burning_voxel_count)` for local point lights.
    fire_lights: Vec<([f64; 3], u32)>,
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

    /// The grid buffers and the window placement for rendering, once the window exists (as of
    /// the last tick).
    pub fn grid_view(&self) -> Option<GridView> {
        lock(&self.shared).view.clone()
    }

    /// Clustered active fire positions `(world_m, burning_voxel_count)` for local point lights.
    pub fn fire_lights(&self) -> Vec<([f64; 3], u32)> {
        lock(&self.shared).fire_lights.clone()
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
            matter_j: 0,
        });
    }

    /// Queues heat for the matter of the cell at the absolute cell coordinates `cell`: a signed
    /// change of its enthalpy in joules, applied once (a removal takes at most what the matter
    /// holds). It counts in the ledger as import / export. The interface of hot sources (a
    /// furnace, lava) and of tests.
    pub fn add_heat(&self, cell: [i32; 3], joules: i32) {
        lock(&self.shared).sources.push(SourceTerm {
            cell,
            delta: [0; SLOTS],
            energy_mj: 0,
            matter_j: joules,
        });
    }

    /// Lights the fuel within `radius_voxels` of the voxel (absolute voxel coordinates): the
    /// debug tool of the application and of scripts. Nothing happens where there is no fuel.
    pub fn ignite_at(&self, voxel: [i32; 3], radius_voxels: i32) {
        lock(&self.shared).ignitions.push((voxel, radius_voxels));
    }

    /// The books of the fire and its burning voxels (tests); asking makes the next ticks copy
    /// them.
    pub fn fire_summary(&self) -> FireSummary {
        let mut s = lock(&self.shared);
        s.fire_wanted_summary = true;
        s.fire.clone()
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

    fn get(&self, slot: u32) -> Option<&Update> {
        match self.index[slot as usize] {
            u32::MAX => None,
            at => self.list.get(at as usize),
        }
    }

    fn take(&mut self) -> Vec<Update> {
        for u in &self.list {
            self.index[u.rec.slot as usize] = u32::MAX;
        }
        std::mem::take(&mut self.list)
    }
}

struct InFlight {
    /// The cells (absolute) whose state the tick reads back for fire, in order.
    probe_cells: Vec<[i32; 3]>,
    /// The cell of the player's head, read back after the fire's cells (the last probe).
    body_cell: Option<[i32; 3]>,
    pending: PendingTick,
    substeps: u32,
    /// Origin of the window when the tick was submitted (to name the cells of its events).
    origin: [i32; 3],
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
    /// The climate that sets the ambient air, if one is attached.
    climate: Option<ClimatePort>,
    /// Version of the climate's ambient air last applied.
    climate_version: u64,
    /// Sea-level temperature of the ambient air at the last updates, with the tick.
    ambient_history: VecDeque<(u64, f64)>,
    /// The ambient air at the coolest and the warmest of the recent past: air that matches one
    /// of them or lies between them is not stored when it leaves the window.
    ambient_band: Option<(Ambient, Ambient)>,
    scan_tables: ScanTables,
    shared: Arc<Mutex<Shared>>,
    /// Absolute cell coordinates of local cell (0, 0, 0), multiples of 8.
    origin: Option<[i32; 3]>,
    /// Static words per slot as the GPU holds them.
    statics: Vec<[u32; 2]>,
    /// Hash of the eight static words of the matter per slot, and its heat capacity.
    matter_hash: Vec<u32>,
    matter_capacity: Vec<u32>,
    /// Cells whose next upload keeps the enthalpy of the matter (a phase change moved no energy).
    keep_energy: BTreeSet<u32>,
    /// Events of the heat pass waiting for the next tick, with the origin of the window then.
    heat_due: Vec<(u32, [i32; 3], u32)>,
    /// Liquid that condensed in the gas and that the voxel world still owes: fill steps per
    /// absolute cell.
    water_debt: BTreeMap<[i32; 3], u32>,
    /// Chunks that hold liquid (their fill levels change without waking anything).
    wet: BTreeSet<ChunkPos>,
    wet_cursor: Option<ChunkPos>,
    melted_voxels: u64,
    boiled_steps: u64,
    condensed_steps: u64,
    heat_tiles: u32,
    heat_gpu_ms: Option<f32>,
    fire: Option<Fire>,
    fire_views: CellViews,
    /// The player's air port (M6 task C), the state of the head cell as the last probe read it,
    /// and the number of requests applied.
    air_port: Option<AirPort>,
    body_view: Option<AirView>,
    body_exchanges: u64,
    fire_power_w: f64,
    fire_ms: f64,
    plume_stats: (crate::plume::PlumeStats, f64),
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
    /// Routes the GPU tick through `queue` (see [`cw_gpu::SimSubmitQueue`]): with a deferred
    /// queue the render thread submits the tick's command buffers between its frames. The
    /// default (headless, tests) submits them at once. Results are unchanged either way.
    pub fn set_submit_queue(&mut self, queue: cw_gpu::SimSubmitQueue) {
        self.gpu.set_submit_queue(queue);
        if let Some((parts, _)) = lock(&self.shared).snapshot.as_mut() {
            *parts = self.gpu.snapshot_parts();
        }
    }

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
        let heat = HeatTables::new(registry, gases)?;
        let mut gpu = AtmosGpu::new(device, queue, &cfg, &tables)?;
        gpu.set_vapour(heat.vapour.as_ref());
        // The first aerosol with particles settles (smoke).
        if let Some((id, v)) = gases
            .iter()
            .find(|(_, g)| g.kind == GasKind::Aerosol)
            .and_then(|(id, g)| g.settling_velocity_m_s().map(|v| (id, v)))
        {
            gpu.set_settling(Some(id.index()), v);
        }
        let cells = cfg.cells() as usize;
        let shared = Arc::new(Mutex::new(Shared {
            focus_m: None,
            minimap_setting: None,
            minimap: None,
            view: None,
            stats: AtmosStats {
                tiles: gpu.tile_count(),
                ledger_ok: true,
                ..AtmosStats::default()
            },
            ledger: AtmosLedger::default(),
            sources: Vec::new(),
            ignitions: Vec::new(),
            fire: FireSummary::default(),
            fire_wanted_summary: false,
            fire_lights: Vec::new(),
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
                climate: None,
                climate_version: 0,
                ambient_history: VecDeque::new(),
                ambient_band: None,
                scan_tables: ScanTables {
                    gas: GasMaterials::new(registry),
                    heat,
                },
                shared,
                origin: None,
                statics: vec![[0, 0]; cells],
                matter_hash: vec![0; cells],
                matter_capacity: vec![0; cells],
                keep_energy: BTreeSet::new(),
                heat_due: Vec::new(),
                water_debt: BTreeMap::new(),
                wet: BTreeSet::new(),
                wet_cursor: None,
                melted_voxels: 0,
                boiled_steps: 0,
                condensed_steps: 0,
                heat_tiles: 0,
                heat_gpu_ms: None,
                fire: None,
                fire_views: CellViews::default(),
                air_port: None,
                body_view: None,
                body_exchanges: 0,
                fire_power_w: 0.0,
                fire_ms: 0.0,
                plume_stats: Default::default(),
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

    /// Gives the atmosphere the reactions of the data: fuel then burns, ignites and spreads.
    pub fn set_reactions(
        &mut self,
        reactions: &ReactionRegistry,
        gases: &GasRegistry,
        materials: &MaterialRegistry,
    ) -> Result<(), FireError> {
        let tables = FireTables::new(reactions, gases, materials, &self.tables)?;
        self.fire = (!tables.reactions.is_empty()).then(|| Fire::new(tables));
        Ok(())
    }

    /// Connects the player's air port (M6 task C): the head cell is read back with the probes of
    /// the fire (one more cell, no new readback), its state is published through the port and
    /// the requests of the body are applied to it exactly, in integers, booked in the ledger.
    pub fn set_air_port(&mut self, port: AirPort) {
        port.attach();
        self.air_port = Some(port);
    }

    /// Lets the ambient air follow the climate (M7a task A, ADR 0007): the temperature and the
    /// humidity of the reservoir outside the window become those of the climate's block air,
    /// polled every [`AMBIENT_POLL_TICKS`] ticks.
    pub fn set_climate(&mut self, port: ClimatePort) {
        self.climate = Some(port);
    }

    /// Mole fraction of the water vapour in the ambient air (0 without a vapour species).
    fn vapour_fraction(&self) -> f64 {
        self.scan_tables
            .heat
            .vapour
            .as_ref()
            .map_or(0.0, |v| self.ambient.mole_fraction(v.species))
    }

    /// Takes the climate's ambient air if it changed.
    fn follow_climate(&mut self, t: u64) {
        let Some(a) = self.climate.as_ref().and_then(ClimatePort::ambient) else {
            return;
        };
        if a.version == self.climate_version {
            return;
        }
        // Follow in steps: a change of the reservoir every second keeps the tiles awake.
        let applied = self.cfg.ambient.sea_level_temperature_k;
        if self.climate_version != 0
            && (a.sea_level_temperature_k - applied).abs() < self.cfg.ambient_step_k
        {
            return;
        }
        self.climate_version = a.version;
        let vapour = self.scan_tables.heat.vapour.as_ref().map(|v| {
            // Relative humidity times the saturation pressure over the sea-level pressure.
            let p_sat = v.magnus.pressure_pa(a.sea_level_temperature_k);
            (
                v.species,
                a.relative_humidity * p_sat / self.cfg.ambient.sea_level_pressure_pa,
            )
        });
        self.ambient
            .set_conditions(a.sea_level_temperature_k, vapour);
        self.cfg.ambient.sea_level_temperature_k = a.sea_level_temperature_k;
        // The coolest and the warmest air of the recent past.
        self.ambient_history
            .push_back((t, a.sea_level_temperature_k));
        while self
            .ambient_history
            .front()
            .is_some_and(|&(at, _)| t.saturating_sub(at) > AMBIENT_MEMORY_TICKS)
        {
            self.ambient_history.pop_front();
        }
        let lo = self
            .ambient_history
            .iter()
            .map(|&(_, k)| k)
            .fold(f64::MAX, f64::min);
        let hi = self
            .ambient_history
            .iter()
            .map(|&(_, k)| k)
            .fold(f64::MIN, f64::max);
        let (mut cool, mut warm) = (self.ambient.clone(), self.ambient.clone());
        cool.set_conditions(lo, vapour);
        warm.set_conditions(hi, vapour);
        self.ambient_band = Some((cool, warm));
        if self.origin.is_some() {
            self.upload_ambient();
        }
    }

    /// Applies a request of the body to the head cell as the last probe read it. The state that
    /// the read gave is the state the update lands on (this tick's uploads come before the next
    /// step), so what a take removes is really there. Merges with an add record that fire or a
    /// source term wrote to the same cell this tick, and refuses (nothing happens, `applied`
    /// false) when the cell is outside the window, holds no gas, has other pending writes or
    /// would overflow its range.
    fn apply_body_request(&mut self, req: &AirRequest, t: u64, origin: [i32; 3]) -> AirOutcome {
        let mut out = AirOutcome {
            tick: t,
            ..AirOutcome::default()
        };
        let Some(view) = self.body_view else {
            return out;
        };
        if !self.in_window(origin, view.cell) {
            return out;
        }
        let slot = self.slot_of_abs(view.cell);
        if self.statics[slot as usize][0] & 1023 == 0 {
            return out;
        }
        let mut base = CellRecord::add(slot, [0; SLOTS], 0);
        match self.updates.get(slot) {
            None => {}
            Some(u) if u.rec.mode == CellRecord::ADD && !u.leaving => base = u.rec,
            Some(_) => return out,
        }
        let base_n: [i64; SLOTS] = base.n.map(|w| i64::from(w as i32));
        let base_energy = i64::from(base.energy as i32);
        let mut delta = [0i64; SLOTS];
        let mut taken = [0u32; SLOTS];
        for i in 0..SLOTS {
            let available = (i64::from(view.umol[i]) + base_n[i]).max(0);
            let take = i64::from(req.take_umol[i]).min(available);
            taken[i] = take as u32;
            delta[i] = base_n[i] - take + i64::from(req.give_umol[i]);
            let after = i64::from(view.umol[i]) + delta[i];
            if !(0..=i64::from(u32::MAX)).contains(&after) || delta[i].abs() > i64::from(i32::MAX) {
                return out;
            }
        }
        // Every mole taken carries its sensible energy cv T out of the cell.
        let cv_total: f64 = (0..SLOTS)
            .map(|i| f64::from(view.umol[i]) * 1.0e-6 * self.tables.cv_j_molk[i])
            .sum();
        let taken_energy_mj = if cv_total > 0.0 {
            let t_k = f64::from(view.energy_mj) * 1.0e-3 / cv_total;
            let j: f64 = (0..SLOTS)
                .map(|i| f64::from(taken[i]) * 1.0e-6 * self.tables.cv_j_molk[i] * t_k)
                .sum();
            ((j * 1.0e3).round() as i64).clamp(0, i64::from(view.energy_mj))
        } else {
            0
        };
        let held = i64::from(view.energy_mj) + base_energy - taken_energy_mj;
        let energy = i64::from(req.energy_mj).max(-held.max(0));
        let total_energy = base_energy + energy - taken_energy_mj;
        if !(0..=i64::from(i32::MAX)).contains(&(i64::from(view.energy_mj) + total_energy))
            || total_energy.abs() > i64::from(i32::MAX)
        {
            return out;
        }
        base.n = delta.map(|d| d as i32 as u32);
        base.energy = total_energy as i32 as u32;
        base.mode |= CellRecord::ADD;
        self.updates.entry(slot).rec = base;
        out.applied = true;
        out.cell = view.cell;
        out.taken_umol = taken;
        out.given_umol = req.give_umol;
        out.energy_mj = energy as i32;
        out.taken_energy_mj = taken_energy_mj as u32;
        out
    }

    /// The fire, if reactions were set.
    pub fn fire(&self) -> Option<&Fire> {
        self.fire.as_ref()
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

    /// The heat tables derived from the materials.
    pub fn heat(&self) -> &HeatTables {
        &self.scan_tables.heat
    }

    /// The ledger.
    pub fn ledger(&self) -> &AtmosLedger {
        &self.ledger
    }

    fn dims_i32(&self) -> [i32; 3] {
        self.cfg.window_cells.map(|n| n as i32)
    }

    /// The local level of a slice plane: y of a horizontal slice, z or x of a vertical one.
    fn slice_level(&self, m: &MinimapSetting, origin: [i32; 3]) -> u32 {
        let axis = match m.axis.min(2) {
            0 => 1,
            1 => 2,
            _ => 0,
        };
        (cell_of_m(m.slice_m) - origin[axis]).clamp(0, self.cfg.window_cells[axis] as i32 - 1)
            as u32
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
        if let Some((cool, warm)) = &self.ambient_band {
            let band = |a: &Ambient| -> Vec<_> {
                (-1..=ny)
                    .map(|l| a.level(self.cell_centre_y_m(o[1] + l)))
                    .collect()
            };
            self.gpu.set_ambient_band(&band(cool), &band(warm));
        }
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

    /// The enthalpy of the matter of a new cell: at the ambient temperature of its height, or at
    /// the start of its plateau when its next phase change lies below (ice does not start above
    /// its melting point). Counted as imported.
    fn new_matter(&mut self, cell: [i32; 3], statics: &MatterStatics) -> u32 {
        let t_amb = self.ambient.temperature_k(self.cell_centre_y_m(cell[1]));
        let t = if statics.l_up_j > 0 {
            t_amb.min(f64::from(statics.t_up_k))
        } else {
            t_amb
        };
        let e = statics
            .enthalpy_j(t)
            .round()
            .clamp(0.0, f64::from(u32::MAX)) as u32;
        self.ledger.imported[MATTER_ENERGY] += u64::from(e);
        e
    }

    /// Whether `s` differs from ambient air in a cell of `vox` gas voxels by more than the store
    /// tolerance.
    fn differs_from_ambient(&self, cell: [i32; 3], vox: u32, s: &CellState) -> bool {
        let y = self.cell_centre_y_m(cell[1]);
        let a = self.ambient.fill(y, vox);
        let total: f64 = a.moles.iter().map(|&m| f64::from(m)).sum();
        let tol = f64::from(self.cfg.store_tolerance);
        let near = |lo: f64, hi: f64, v: f64, slack: f64| {
            v >= lo.min(hi) - slack && v <= lo.max(hi) + slack
        };
        // The air of the window follows the ambient air with a lag: air that matches the ambient
        // of the recent past (between its coolest and its warmest) is ambient too.
        let (cool, warm) = match &self.ambient_band {
            Some((c, w)) => (c.fill(y, vox), w.fill(y, vox)),
            None => (a, a),
        };
        let species_differ = (0..SLOTS).any(|i| {
            let (c, w, m) = (
                f64::from(cool.moles[i]),
                f64::from(warm.moles[i]),
                f64::from(a.moles[i]),
            );
            !near(
                c.min(w).min(m),
                c.max(w).max(m),
                f64::from(s.moles[i]),
                tol * total,
            )
        });
        let (ce, we, ae) = (
            f64::from(cool.energy),
            f64::from(warm.energy),
            f64::from(a.energy),
        );
        let energy_differs = !near(
            ce.min(we).min(ae),
            ce.max(we).max(ae),
            f64::from(s.energy),
            tol * ae,
        );
        species_differ || energy_differs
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
            let mwords = scan.matter.words();
            let mhash = hash_words(&mwords);
            let slot = self.slot_of_abs(abs);
            let old = self.statics[slot as usize];
            if words == old && mhash == self.matter_hash[slot as usize] {
                continue;
            }
            self.statics[slot as usize] = words;
            let old_capacity = self.matter_capacity[slot as usize];
            self.matter_hash[slot as usize] = mhash;
            self.matter_capacity[slot as usize] = mwords[0];
            let new_vox = words[0] & 1023;
            let old_vox = old[0] & 1023;
            let init = if old_vox == 0 && new_vox > 0 {
                Some(self.new_cell_state(abs, new_vox))
            } else {
                None
            };
            let init_matter =
                (old_capacity == 0 && mwords[0] > 0).then(|| self.new_matter(abs, &scan.matter));
            let keep = self.keep_energy.remove(&slot);
            let u = self.updates.entry(slot);
            u.rec.mode |= CellRecord::STATIC;
            u.rec.s0 = words[0];
            u.rec.s1 = words[1];
            u.rec.matter_statics = mwords;
            if let Some(s) = init {
                u.rec.mode |= CellRecord::INIT;
                u.rec.n = s.moles;
                u.rec.energy = s.energy;
            }
            if let Some(e) = init_matter {
                u.rec.mode |= CellRecord::INIT_MATTER;
                u.rec.matter = e;
            } else if keep {
                u.rec.mode |= CellRecord::KEEP_ENERGY;
            }
        }
    }

    /// Scans chunks (in parallel) and applies the results.
    fn rescan(&mut self, world: &VoxelWorld, origin: [i32; 3], chunks: &[ChunkPos]) {
        let tables = &self.scan_tables;
        // A handful of chunks is faster on this thread than handed to the pool.
        let scans: Vec<(ChunkPos, [CellScan; CELLS_PER_CHUNK_VOLUME])> = if chunks.len() < 48 {
            chunks
                .iter()
                .map(|&cp| (cp, scan_chunk(world, tables, cp)))
                .collect()
        } else {
            chunks
                .par_iter()
                .map(|&cp| (cp, scan_chunk(world, tables, cp)))
                .collect()
        };
        for (cp, s) in &scans {
            self.keys.insert(*cp, chunk_key(world, *cp));
            if chunk_loaded(world, *cp) {
                self.watch.remove(cp);
            } else {
                self.watch.insert(*cp);
            }
            if s.iter().any(|c| c.liquid) {
                self.wet.insert(*cp);
            } else {
                self.wet.remove(cp);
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
        let tables = &self.scan_tables;
        let scans: Vec<(ChunkPos, [CellScan; CELLS_PER_CHUNK_VOLUME])> = chunks
            .par_iter()
            .map(|&cp| (cp, scan_chunk(world, tables, cp)))
            .collect();
        let d = self.dims_i32();
        let mut matter_words: Vec<[u32; 8]> = vec![[0; 8]; self.statics.len()];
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
                let mw = scan.matter.words();
                matter_words[slot as usize] = mw;
                self.matter_hash[slot as usize] = hash_words(&mw);
                self.matter_capacity[slot as usize] = mw[0];
                if scan.liquid {
                    self.wet.insert(*cp);
                }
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
                    let mw = matter_words[slot as usize];
                    let mut rec = CellRecord {
                        slot,
                        mode: CellRecord::STATIC,
                        s0: words[0],
                        s1: words[1],
                        matter_statics: mw,
                        ..CellRecord::default()
                    };
                    if mw[0] > 0 {
                        let e = self.new_matter(abs, &MatterStatics::from_words(&mw));
                        rec.mode |= CellRecord::INIT_MATTER;
                        rec.matter = e;
                    }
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
                    self.matter_hash[slot as usize] = 0;
                    self.matter_capacity[slot as usize] = 0;
                    self.keep_energy.remove(&slot);
                    let u = self.updates.entry(slot);
                    u.rec.mode = CellRecord::INIT | CellRecord::STATIC | CellRecord::INIT_MATTER;
                    u.rec.matter = 0;
                    u.rec.matter_statics = [0; 8];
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
        self.wet.retain(in_new);
        tracing::debug!(?old, ?new_origin, entering, "atmosphere window scrolled");
    }

    /// Hands the state that cells leaving the window overwrote to the store or the reservoir.
    fn settle_leavers(&mut self, records: &[Update], gathered: &[GatheredCell]) {
        let prev = self.prev_origin_for_gather.take();
        for (u, g) in records.iter().zip(gathered) {
            // The enthalpy of the matter that a record overwrote leaves with it.
            if u.rec.mode & CellRecord::INIT_MATTER != 0 {
                self.ledger.exported[MATTER_ENERGY] += u64::from(g.matter);
            }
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
        let n_body = usize::from(f.body_cell.is_some());
        self.body_view = None;
        if let Some(cell) = f.body_cell
            && out.probes.len() == f.probe_cells.len() + n_body
            && let Some(g) = out.probes.last()
        {
            let cv: f64 = (0..SLOTS)
                .map(|i| f64::from(g.moles[i]) * 1.0e-6 * self.tables.cv_j_molk[i])
                .sum();
            let temperature_k = if cv > 0.0 {
                f64::from(g.energy) * 1.0e-3 / cv
            } else {
                0.0
            };
            self.body_view = Some(AirView {
                tick: t,
                cell,
                gas_voxels: g.s0 & 1023,
                umol: g.moles,
                energy_mj: g.energy,
                temperature_k: temperature_k as f32,
            });
        }
        if let Some(port) = &self.air_port {
            port.publish_view(self.body_view);
        }
        if let Some(fire) = &self.fire {
            if out.probes.is_empty() || out.probes.len() != f.probe_cells.len() + n_body {
                self.fire_views = CellViews::default();
            } else {
                let list: Vec<CellView> = f
                    .probe_cells
                    .iter()
                    .zip(&out.probes)
                    .map(|(cell, g)| {
                        CellView::new(
                            fire.tables(),
                            *cell,
                            self.slot_of_abs(*cell),
                            g.s0 & 1023,
                            g.moles,
                            g.energy,
                        )
                    })
                    .collect();
                self.fire_views = CellViews::new(list);
            }
        }
        if out.heat_events.is_some() {
            self.heat_tiles = out.heat_tiles;
            self.heat_gpu_ms = out.heat_gpu_ms;
        }
        if let Some(events) = &out.heat_events {
            self.book_condensation(f.origin, &events.condensed);
            self.heat_due = events
                .due
                .iter()
                .map(|d| (d.slot, f.origin, d.matter_j))
                .collect();
        }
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
                self.ledger.deposited[q] += l.deposited[q];
            }
            self.ledger.window = l.totals;
            self.ledger.checks += 1;
            self.ledger.checked_tick = t.saturating_sub(1);
            // Every species on its own; the energy of the gas (mJ) and the enthalpy of the matter
            // (J) as one quantity, because heat moves between them inside the window.
            let l = &self.ledger;
            let mut checks: Vec<(String, i128)> = (0..SLOTS)
                .map(|q| {
                    (
                        format!("species {q}"),
                        i128::from(l.window[q])
                            + i128::from(l.store[q])
                            + i128::from(l.exported[q])
                            - i128::from(l.imported[q]),
                    )
                })
                .collect();
            let energy_mj =
                |a: &[u64; QUANTITIES]| i128::from(a[SLOTS]) + 1000 * i128::from(a[MATTER_ENERGY]);
            checks.push((
                "energy".to_owned(),
                energy_mj(&l.window) + energy_mj(&l.store) + energy_mj(&l.exported)
                    - energy_mj(&l.imported),
            ));
            let tick = l.checked_tick;
            for (name, balance) in checks {
                if balance != 0 && self.ledger.violations.len() < MAX_VIOLATIONS {
                    self.ledger.violations.push(format!(
                        "{name} at tick {tick}: window + store + exported - imported = {balance}"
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
        s.view = self.origin.map(|origin_cell| {
            let (moles, energy, stat) = self.gpu.buffers();
            GridView {
                moles: moles.clone(),
                energy: energy.clone(),
                stat: stat.clone(),
                dims: self.cfg.window_cells,
                origin_cell,
                origin_slot: self.origin_slot(),
                cell_size_m: crate::units::CELL_SIZE_M,
                voxel_volume_m3: crate::units::VOXEL_VOLUME_M3,
                gas_voxel_mask: 1023,
            }
        });
        s.stats.substeps = self.substeps;
        s.stats.ledger_ok = self.ledger.is_exact();
        s.stats.store_cells = self.store.len();
        s.stats.saturations = self.saturations;
        s.stats.capped_substeps = self.capped;
        s.stats.window_moles = self.window_moles;
        s.stats.window_energy_j = self.window_energy_j;
        s.stats.backlog_chunks = self.backlog.len();
        s.stats.unloaded_chunks = self.watch.len();
        s.stats.heat_tiles = self.heat_tiles;
        s.stats.heat_gpu_ms = self.heat_gpu_ms;
        s.stats.water_debt_steps = self.water_debt.values().map(|&v| u64::from(v)).sum();
        s.stats.ambient_sea_level_k = self.cfg.ambient.sea_level_temperature_k;
        s.stats.ambient_vapour_fraction = self.vapour_fraction();
        s.stats.melted_voxels = self.melted_voxels;
        s.stats.boiled_steps = self.boiled_steps;
        s.stats.condensed_steps = self.condensed_steps;
        s.stats.latent_bound_mj = self.ledger.latent_bound_mj;
        if let Some(fire) = &self.fire {
            let b = fire.books();
            s.stats.burning_voxels = fire.burning_voxels();
            s.stats.burning_cells = fire.burning_cells();
            s.stats.burnt_voxels = b.burnt_voxels;
            s.stats.ignitions = b.ignitions;
            s.stats.starved_voxels = b.extinguished;
            s.stats.fuel_burnt_kg = b.fuel_kg;
            s.stats.fire_power_w = self.fire_power_w;
            s.stats.fire_ms = self.fire_ms;
            s.stats.plume_columns = self.plume_stats.0.columns;
            s.stats.plume_cells = self.plume_stats.0.cells;
            s.stats.plume_top_m = self.plume_stats.0.top_m;
            s.stats.plume_ms = self.plume_stats.1;
            s.stats.fire_probes = self.fire_views.len();
            if s.fire_wanted_summary {
                s.fire = FireSummary {
                    books: b.clone(),
                    burning: fire.progress().collect(),
                };
            }
            s.fire_lights.clear();
            if fire.burning_voxels() > 0 {
                // Cluster burning voxels into 1.6 m (16-voxel) cubes and keep the 32 brightest.
                let mut clusters: std::collections::BTreeMap<[i32; 3], ([f64; 3], u32)> =
                    std::collections::BTreeMap::new();
                for p in fire.burning_positions() {
                    let key = [
                        p[0].div_euclid(16),
                        p[1].div_euclid(16),
                        p[2].div_euclid(16),
                    ];
                    let e = clusters.entry(key).or_insert(([0.0; 3], 0));
                    let v_m = f64::from(cw_core::consts::VOXEL_SIZE_M);
                    e.0[0] += (f64::from(p[0]) + 0.5) * v_m;
                    e.0[1] += (f64::from(p[1]) + 0.5) * v_m;
                    e.0[2] += (f64::from(p[2]) + 0.5) * v_m;
                    e.1 += 1;
                }
                let mut list: Vec<([f64; 3], u32)> = clusters
                    .into_values()
                    .map(|(sum, n)| {
                        let inv = 1.0 / f64::from(n);
                        ([sum[0] * inv, sum[1] * inv, sum[2] * inv], n)
                    })
                    .collect();
                list.sort_by(|a, b| b.1.cmp(&a.1));
                list.truncate(32);
                s.fire_lights = list;
            }
        } else {
            s.fire_lights.clear();
        }
        s.stats.deposited_mol =
            self.ledger.deposited.iter().sum::<u64>() as f64 * crate::units::MOLE_UNIT_MOL;
        s.ledger = self.ledger.clone();
        let dims = self.cfg.window_cells;
        if let (Some((_, w)), Some(o)) = (s.snapshot.as_mut(), self.origin) {
            *w = Some((o, dims));
        }
    }
}

/// A 32-bit hash of the static words of a cell (to tell whether they changed).
fn hash_words(words: &[u32; 8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &w in words {
        h = (h ^ w).wrapping_mul(0x0100_0193);
        h ^= h >> 15;
    }
    h
}

impl Atmos {
    /// Books what condensation did on the GPU (it took vapour from the gas and gave the released
    /// heat to the matter or the gas of the cell): the vapour and its energy left the window for
    /// the voxel world, the released heat came from the account of latent heat. The voxel world
    /// owes the liquid.
    fn book_condensation(&mut self, origin: [i32; 3], events: &[Condensed]) {
        let Some(v) = self.scan_tables.heat.vapour.clone() else {
            return;
        };
        for c in events {
            let cell = self.abs_of_slot(origin, c.slot);
            let released_mj = u64::from(c.released_j) * 1000;
            self.ledger.exported[v.species] += u64::from(c.steps) * u64::from(v.step_umol);
            self.ledger.exported[SLOTS] += u64::from(c.gas_mj);
            if c.to_gas {
                self.ledger.imported[SLOTS] += released_mj;
            } else {
                self.ledger.imported[MATTER_ENERGY] += u64::from(c.released_j);
            }
            self.ledger.latent_bound_mj -= i128::from(released_mj) - i128::from(c.gas_mj);
            *self.water_debt.entry(cell).or_insert(0) += c.steps;
            self.condensed_steps += u64::from(c.steps);
        }
    }

    /// Carries out the phase changes that the heat pass found due, settles liquid owed to the
    /// world, and rescans the chunks it edited right away (the statics of a converted cell must
    /// be in the same upload as the energy it moved).
    fn process_heat(&mut self, world: &mut VoxelWorld, origin: [i32; 3]) {
        let due = std::mem::take(&mut self.heat_due);
        let mut touched: BTreeSet<ChunkPos> = BTreeSet::new();
        for (slot, event_origin, matter_j) in due {
            let cell = self.abs_of_slot(event_origin, slot);
            if !self.in_window(origin, cell) {
                continue;
            }
            let now = self.slot_of_abs(cell);
            if self.updates.contains(now) {
                continue;
            }
            let cp = ChunkPos::new(
                cell[0].div_euclid(CELLS_PER_CHUNK),
                cell[1].div_euclid(CELLS_PER_CHUNK),
                cell[2].div_euclid(CELLS_PER_CHUNK),
            );
            let local = [0, 1, 2].map(|a| cell[a].rem_euclid(CELLS_PER_CHUNK) as usize);
            let scan = scan_chunk(world, &self.scan_tables, cp);
            let ms = scan[(local[2] * 4 + local[1]) * 4 + local[0]].matter;
            let heat = &self.scan_tables.heat;
            let Some(tr) = heat.transitions.iter().find(|tr| {
                tr.temp_k == ms.t_up_k && tr.latent_event_j.round().max(1.0) as u32 == ms.l_up_j
            }) else {
                continue;
            };
            let excess = f64::from(matter_j) - ms.plateau_start_j();
            if ms.l_up_j == 0 || excess < f64::from(ms.l_up_j) {
                continue;
            }
            match tr.kind {
                TransitionKind::Melt => {
                    if phase::melt_voxel(world, heat, tr, cell) {
                        self.keep_energy.insert(now);
                        touched.insert(cp);
                        self.melted_voxels += 1;
                    }
                }
                TransitionKind::Boil => {
                    let Some(v) = heat
                        .vapour
                        .clone()
                        .filter(|v| v.liquid_material == tr.material)
                    else {
                        continue;
                    };
                    let want = ((excess / f64::from(ms.l_up_j)).floor() as u32).clamp(1, 255);
                    let taken = phase::boil_steps(world, heat, tr.material, cell, want);
                    if taken == 0 {
                        continue;
                    }
                    let matter = u64::from(taken) * u64::from(v.step_matter_j);
                    let gas_mj = u64::from(taken) * u64::from(v.step_gas_mj);
                    let umol = u64::from(taken) * u64::from(v.step_umol);
                    let (Ok(matter_i), Ok(gas_i), Ok(umol_i)) = (
                        i32::try_from(matter),
                        i32::try_from(gas_mj),
                        i32::try_from(umol),
                    ) else {
                        continue;
                    };
                    let u = self.updates.entry(now);
                    u.rec.mode |= CellRecord::ADD;
                    u.rec.n[v.species] = umol_i as u32;
                    u.rec.energy = gas_i as u32;
                    u.rec.matter = (-matter_i) as u32;
                    self.keep_energy.insert(now);
                    touched.insert(cp);
                    self.boiled_steps += u64::from(taken);
                    self.ledger.latent_bound_mj += i128::from(matter) * 1000 - i128::from(gas_mj);
                }
            }
        }
        // Liquid owed by condensation.
        if let Some(v) = self.scan_tables.heat.vapour.clone() {
            let cells: Vec<[i32; 3]> = self
                .water_debt
                .keys()
                .take(DEBTS_PER_TICK)
                .copied()
                .collect();
            for cell in cells {
                let steps = self.water_debt.get(&cell).copied().unwrap_or(0);
                let placed = phase::place_liquid(
                    world,
                    &self.scan_tables.heat,
                    v.liquid_material,
                    cell,
                    steps,
                );
                if placed >= steps {
                    self.water_debt.remove(&cell);
                } else if placed > 0 {
                    self.water_debt.insert(cell, steps - placed);
                }
            }
        }
        if !touched.is_empty() {
            for cp in &touched {
                self.backlog.remove(cp);
            }
            let list: Vec<ChunkPos> = touched.into_iter().collect();
            self.rescan(world, origin, &list);
            self.keep_energy.clear();
        }
    }

    /// Looks at the chunks that hold liquid: the fill levels of the voxel water change without
    /// waking the atmosphere, so a changed chunk is queued for a rescan of its heat capacity.
    fn poll_wet(&mut self, world: &VoxelWorld) {
        let from = self.wet_cursor.unwrap_or(ChunkPos::new(i32::MIN, 0, 0));
        let batch: Vec<ChunkPos> = self
            .wet
            .range(from..)
            .chain(self.wet.range(..from))
            .take(WET_PER_CHECK)
            .copied()
            .collect();
        for cp in &batch {
            if self.keys.get(cp) != Some(&chunk_key(world, *cp)) {
                self.backlog.insert(*cp);
            }
        }
        self.wet_cursor = (batch.len() == WET_PER_CHECK)
            .then(|| batch.last().copied())
            .flatten();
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
        // The ambient air is taken before the window is built (every tick until the climate has
        // given one): a window built at the default ambient and then met by a climate that is 9 K
        // warmer has all its air out of equilibrium for minutes: tiles awake, every cell that
        // leaves stored (M7a review: 3600 of 6000 tiles awake, 8 to 15 ms of GPU).
        let waiting_for_climate =
            self.climate.is_some() && self.climate_version == 0 && t < AMBIENT_POLL_TICKS;
        if t.is_multiple_of(AMBIENT_POLL_TICKS) || waiting_for_climate {
            self.follow_climate(t);
        }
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
        let waiting_for_climate = waiting_for_climate && self.climate_version == 0;
        if let Some(f) = focus.filter(|_| !waiting_for_climate) {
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

        // Phase changes that are due, and liquid that the voxel world owes.
        if !first {
            self.process_heat(ctx.world, origin);
        }
        let world: &VoxelWorld = ctx.world;
        if t.is_multiple_of(WET_INTERVAL_TICKS) {
            self.poll_wet(world);
        }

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
            let cap = scans_this_tick(self.backlog.len());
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
            // Heat for matter that is not there is dropped; a gas term for a cell without gas
            // waits (the cell may get gas), as does anything for a cell with a pending write.
            let slot = self.slot_of_abs(src.cell);
            let in_window = self.in_window(origin, src.cell);
            let wants_gas = src.delta.iter().any(|&d| d != 0) || src.energy_mj != 0;
            if in_window && src.matter_j != 0 && self.matter_capacity[slot as usize] == 0 {
                tracing::debug!(cell = ?src.cell, "heat for a cell without matter dropped");
                continue;
            }
            let live = in_window && {
                let gas = self.statics[slot as usize][0] & 1023 > 0;
                (gas || !wants_gas) && !self.updates.contains(slot)
            };
            if live {
                let slot = self.slot_of_abs(src.cell);
                let mut r = CellRecord::add(slot, src.delta, src.energy_mj);
                r.matter = src.matter_j as u32;
                self.updates.entry(slot).rec = r;
            } else if self.in_window(origin, src.cell) {
                deferred.push(src);
            }
        }
        if !deferred.is_empty() {
            lock(&self.shared).sources.extend(deferred);
        }

        // Fire: ignition, burning, and the source terms of the cells it touches. The state of the
        // cells is what the GPU read back at the end of the last tick, and nothing has changed
        // it since except the updates in the list (those cells are left alone this tick), so the
        // oxidiser that fire takes is always there.
        let fire_started = Instant::now();
        let mut probe_cells: Vec<[i32; 3]> = Vec::new();
        let mut probe_slots: Vec<u32> = Vec::new();
        if self.fire.is_some() {
            let requests = std::mem::take(&mut lock(&self.shared).ignitions);
            let dims = self.dims_i32();
            let slot_of = |c: [i32; 3]| {
                let g = [0, 1, 2].map(|a| c[a].rem_euclid(dims[a]) as u32);
                (g[2] * dims[1] as u32 + g[1]) * dims[0] as u32 + g[0]
            };
            let updates = &self.updates;
            self.fire_views.mark_usable(|v| {
                (0..3).all(|a| v.cell[a] >= origin[a] && v.cell[a] < origin[a] + dims[a])
                    && v.gas_voxels > 0
                    && !updates.contains(slot_of(v.cell))
            });
            let mut deltas: Vec<CellDelta> = Vec::new();
            if let Some(fire) = self.fire.as_mut() {
                for (c, r) in requests {
                    fire.request_ignition(c, r);
                }
                if !self.fire_views.is_empty() || fire.ignition_pending() {
                    if fire.ignition_pending() || t.is_multiple_of(IGNITION_INTERVAL_TICKS) {
                        fire.ignite_scan(ctx.world, &self.fire_views);
                    }
                    let pending = |c: [i32; 3]| updates.contains(slot_of(c));
                    let env = self.cfg.fire_plume.then(|| PlumeEnv {
                        statics: Statics {
                            words: &self.statics,
                            dims,
                            origin,
                        },
                        pending: &pending,
                        ambient: &self.cfg.ambient,
                    });
                    let out = fire.burn(ctx.world, &self.fire_views, env.as_ref());
                    self.fire_power_w = out.heat_j / TICK_DT_S;
                    self.plume_stats = (out.plume, out.plume_ms);
                    deltas = out.deltas;
                } else {
                    self.fire_power_w = 0.0;
                }
                for cell in fire.probe_cells() {
                    if (0..3).all(|a| cell[a] >= origin[a] && cell[a] < origin[a] + dims[a]) {
                        probe_cells.push(*cell);
                        probe_slots.push(slot_of(*cell));
                    }
                }
            }
            for d in deltas {
                let slot = slot_of(d.cell);
                self.updates.entry(slot).rec = CellRecord::add(slot, d.delta_umol, d.energy_mj);
            }
        }
        self.fire_ms = fire_started.elapsed().as_secs_f64() * 1.0e3;

        // The player's body: its request is applied to the head cell as this tick's probe read
        // it (after the fire, which may have written to the cell: the two merge), and the head
        // cell of the player is read back with this tick's step.
        let mut body_cell: Option<[i32; 3]> = None;
        if let Some(port) = self.air_port.clone() {
            if let Some(request) = port.take_request() {
                let outcome = self.apply_body_request(&request, t, origin);
                if outcome.applied {
                    self.body_exchanges += 1;
                }
                port.publish_outcome(outcome);
            }
            if let Some(h) = port.head_voxel() {
                let cell = h.map(|v| v.div_euclid(crate::units::CELL_VOXELS));
                if self.in_window(origin, cell) {
                    probe_slots.push(self.slot_of_abs(cell));
                    body_cell = Some(cell);
                }
            }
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
                axis: m.axis.min(2),
                level: self.slice_level(&m, origin),
                species: m.species,
                lo: m.lo,
                hi: m.hi,
            });
        let substeps = self.substeps;
        let interval = u64::from(self.cfg.heat_interval_ticks);
        let heat_dt_s = (interval > 0 && t.is_multiple_of(interval))
            .then_some((interval as f64 * TICK_DT_S) as f32);
        let pending = self.gpu.step(&StepInput {
            tick: t as u32,
            substeps,
            origin_slot: self.origin_slot(),
            with_ledger,
            minimap,
            heat_dt_s,
            probes: probe_slots,
        });

        self.in_flight = Some(InFlight {
            probe_cells,
            body_cell,
            pending,
            substeps,
            origin,
        });
        if let (Some(pixels), Some(o)) = (self.gpu.take_minimap(), self.origin) {
            let dims = self.cfg.window_cells;
            let level = minimap_setting.map_or(0, |m| self.slice_level(&m, o));
            let axis = minimap_setting.map_or(0, |m| m.axis.min(2));
            let dim = match axis {
                0 => (dims[0], dims[2]),
                1 => (dims[0], dims[1]),
                _ => (dims[2], dims[1]),
            };
            let rgba: Vec<u8> = pixels
                .iter()
                .take((dim.0 * dim.1) as usize)
                .flat_map(|p| p.to_le_bytes())
                .collect();
            lock(&self.shared).minimap = Some(Minimap {
                dim,
                rgba,
                tick: t,
                origin_cell: o,
                level,
                axis,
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
        if cpu_ms >= SLOW_TICK_MS {
            tracing::info!(
                t,
                cpu_ms = format!("{cpu_ms:.1}"),
                settle = format!("{:.1}", marks[0]),
                collect = format!("{:.1}", marks[1]),
                window_heat_wet = format!("{:.1}", marks[2]),
                readiness_rescan_fire = format!("{:.1}", marks[3]),
                fire = format!("{:.1}", self.fire_ms),
                upload = format!("{:.1}", marks[4]),
                step_publish = format!("{:.1}", marks[5]),
                scanned,
                "atmos slow tick"
            );
        }
        if t.is_multiple_of(100) {
            let mean = self.prof.map(|v| v / 100.0);
            self.prof = [0.0; 6];
            tracing::debug!(
                t,
                substeps,
                awake_tiles = lock(&self.shared).stats.awake_tiles,
                heat_tiles = self.heat_tiles,
                heat_gpu_ms = ?self.heat_gpu_ms,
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
        mix(self.ledger.latent_bound_mj as u64);
        mix(self.melted_voxels);
        if let Some(fire) = &self.fire {
            let b = fire.books();
            mix(fire.burning_voxels() as u64);
            mix(b.burnt_voxels);
            mix(b.ignitions);
            for q in 0..SLOTS {
                mix(b.released_umol[q]);
                mix(b.consumed_umol[q]);
            }
        }
        for q in 0..QUANTITIES {
            mix(self.ledger.deposited[q]);
        }
        mix(self.boiled_steps);
        mix(self.condensed_steps);
        for (c, steps) in &self.water_debt {
            mix(c[0] as u64 ^ ((c[1] as u64) << 20) ^ ((c[2] as u64) << 40));
            mix(u64::from(*steps));
        }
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

#[cfg(test)]
mod scan_cap_tests {
    use super::*;

    /// A burst of chunks (streamed in as the player walks) is rescanned over several ticks, none
    /// of them with more than the cap, and every chunk once, in order: the same work as one big
    /// batch, split.
    #[test]
    fn a_backlog_is_drained_in_bounded_slices_in_order() {
        let mut backlog: std::collections::VecDeque<u32> = (0..5000).collect();
        let mut done = Vec::new();
        let mut ticks = 0;
        while !backlog.is_empty() {
            let n = scans_this_tick(backlog.len());
            assert!(n <= MAX_SCANS_PER_TICK);
            for _ in 0..n.min(backlog.len()) {
                done.extend(backlog.pop_front());
            }
            ticks += 1;
        }
        assert_eq!(done, (0..5000).collect::<Vec<u32>>());
        assert!(ticks >= 5000 / MAX_SCANS_PER_TICK);
        assert!(scans_this_tick(0) >= MIN_SCANS_PER_TICK);
    }
}
