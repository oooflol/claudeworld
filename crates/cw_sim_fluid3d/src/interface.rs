//! The interface between the voxel water and the hydro grid.
//!
//! A *face* joins a cave voxel (open, below the ground of its column: voxel water) with the
//! sky-exposed column next to it (grid water, owned by a hydro cell). Every tick each face moves
//! the voxel towards the level of the grid cell:
//!
//! - target fill `t = clamp((eta - y0) / voxel * 255, 0, 255)` with `eta` the cell's surface
//!   (mean ground + depth) and `y0` the voxel's bottom; a dry cell gives `t = 0`;
//! - voxel below target: water flows in, above: it flows out, by at most the orifice discharge
//!   `Q = Cd * (0.1 m * min(0.1 m, dh)) * sqrt(2 g dh)` over one tick (Torricelli, Cd = 0.6),
//!   at least one fill step.
//!
//! Water is counted in `W` = 1/255 HU (a fill step is 6250 W). Each cell has an *account*: a
//! pool of W that belongs to neither side yet. Outflow moves fill into the pool at once; the
//! pool is handed to the grid as whole HU (`Exchange` with a positive delta) when nothing wants
//! it. Inflow takes water out of the grid with a request (negative delta); the hydro answers
//! one tick later with what it really took and the pool is turned into fill steps. Every W is
//! in a voxel, a pool, an add in flight, or the grid: nothing is rounded away.

use crate::ground::{GroundCache, GroundMap, chunk_stamp};
use crate::props::{FULL, LIQUID, Props, WALL, fill_of, liquid};
use cw_core::consts::CHUNK_SIZE;
use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::{IVec3, UVec3};
use cw_sim::units::{
    CELL_VOXELS, CELLS_PER_CHUNK, GRAVITY_M_S2, VOXEL_SIZE_M64, VOXEL_UM, W_PER_FILL, W_PER_HU,
};
use cw_sim::{CellState, CouplingPort, Exchange, ExchangeResult, WindowInfo};
use cw_voxel::{ChunkSlot, VoxelWorld};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Discharge coefficient of a sharp-edged opening (Munson et al., Fundamentals of Fluid
/// Mechanics: 0.6 to 0.64).
pub const DISCHARGE_COEFFICIENT: f64 = 0.6;
/// Fill steps (1/255 voxel, 0.4 mm) by which a face voxel may differ from the grid level before
/// water moves: the river surface ripples, and without a dead band every face would move a
/// step or two every tick and keep the chunks awake and re-uploaded forever.
const DEADBAND_STEPS: u32 = 16;
/// Weight of the newest sample in the smoothed water level of a cell (time constant 4 ticks =
/// 0.2 s): ripples of the river do not move the water in a cave, a flood does.
const LEVEL_SMOOTHING: f64 = 0.25;
/// Ticks between two looks at a cell that has no water on either side (a dormant cell). Natural
/// terrain has thousands of undercuts (cliff notches) next to dry ground; only cells that are
/// wet, or whose notch holds water, are followed every tick.
const POLL_INTERVAL_TICKS: u64 = 20;
/// Faces kept per chunk column (a bound for pathological terrain).
const MAX_FACES_PER_COLUMN: usize = 4096;

/// A cave voxel next to a sky column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Face {
    /// The cave voxel.
    pub pos: IVec3,
    /// The hydro cell of the neighbouring sky column.
    pub cell: (i32, i32),
}

/// Water of one grid cell that is between the two sides.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Account {
    /// Water held here, in W.
    pub pool_w: u64,
    /// HU of the take request that the hydro has not answered yet.
    pub take_outstanding_hu: u64,
    /// HU of add requests that the hydro has not answered yet.
    pub add_in_flight_hu: u64,
}

/// Counters of the interface.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InterfaceStats {
    /// Faces known.
    pub faces: usize,
    /// Cells with faces.
    pub cells: usize,
    /// Fill steps moved from voxels to the grid side (cumulative).
    pub fill_out: u64,
    /// Fill steps moved from the grid side into voxels (cumulative).
    pub fill_in: u64,
    /// HU the hydro took from cells for us (cumulative).
    pub taken_hu: u64,
    /// HU the hydro added to cells for us (cumulative).
    pub given_hu: u64,
    /// HU of requests the hydro rejected or cut (cumulative).
    pub refused_hu: u64,
}

/// Whether the chunk column lies entirely inside the window.
pub(crate) fn column_in_window(w: &WindowInfo, cc: (i32, i32)) -> bool {
    let (x0, z0) = (cc.0 * CELLS_PER_CHUNK, cc.1 * CELLS_PER_CHUNK);
    x0 >= w.origin_cell.0
        && z0 >= w.origin_cell.1
        && x0 + CELLS_PER_CHUNK <= w.origin_cell.0 + w.cells
        && z0 + CELLS_PER_CHUNK <= w.origin_cell.1 + w.cells
}

/// Finds the faces of a chunk column: cave voxels (below the ground of their column) next to a
/// column whose ground is lower. `own` is the ground of the column, `nb` those of the columns at
/// -x, +x, -z, +z (`None`: outside the window).
fn compute_faces(
    world: &VoxelWorld,
    props: &Props,
    cc: (i32, i32),
    own: &GroundMap,
    nb: &[Option<Arc<GroundMap>>; 4],
) -> Vec<Face> {
    let mut faces = Vec::new();
    let (x0, z0) = (cc.0 * CHUNK_SIZE, cc.1 * CHUNK_SIZE);
    let s = CHUNK_SIZE as usize;
    for lz in 0..s {
        for lx in 0..s {
            let g1 = own.y[lz * s + lx];
            for (dx, dz) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                let (nx, nz) = (lx as i32 + dx, lz as i32 + dz);
                let g2 = if (0..CHUNK_SIZE).contains(&nx) && (0..CHUNK_SIZE).contains(&nz) {
                    own.y[nz as usize * s + nx as usize]
                } else {
                    let k = if nx < 0 {
                        0
                    } else if nx >= CHUNK_SIZE {
                        1
                    } else if nz < 0 {
                        2
                    } else {
                        3
                    };
                    match &nb[k] {
                        Some(m) => {
                            let (mx, mz) = (nx.rem_euclid(CHUNK_SIZE), nz.rem_euclid(CHUNK_SIZE));
                            m.y[mz as usize * s + mx as usize]
                        }
                        None => continue,
                    }
                };
                if g2 >= g1 {
                    continue;
                }
                let (x, z) = (x0 + lx as i32, z0 + lz as i32);
                let cell = (
                    (x + dx).div_euclid(CELL_VOXELS),
                    (z + dz).div_euclid(CELL_VOXELS),
                );
                push_open_voxels(world, props, x, z, g2, g1, cell, &mut faces);
                if faces.len() >= MAX_FACES_PER_COLUMN {
                    return faces;
                }
            }
        }
    }
    faces
}

/// Pushes a face for every open voxel `(x, y, z)` with `y0 <= y < y1`.
#[allow(clippy::too_many_arguments)]
fn push_open_voxels(
    world: &VoxelWorld,
    props: &Props,
    x: i32,
    z: i32,
    y0: i32,
    y1: i32,
    cell: (i32, i32),
    out: &mut Vec<Face>,
) {
    let mut y = y0;
    while y < y1 {
        let cp = VoxelPos::new(x, y, z).chunk();
        let chunk_end = (cp.0.y + 1) * CHUNK_SIZE;
        let top = y1.min(chunk_end);
        match world.slot(cp) {
            Some(ChunkSlot::Uniform(v)) => {
                if props.class_of(*v) != WALL {
                    for yy in y..top {
                        out.push(Face {
                            pos: IVec3::new(x, yy, z),
                            cell,
                        });
                    }
                }
            }
            Some(ChunkSlot::Mixed(c)) => {
                let lx = x.rem_euclid(CHUNK_SIZE) as u32;
                let lz = z.rem_euclid(CHUNK_SIZE) as u32;
                for yy in y..top {
                    let v = c.get(UVec3::new(lx, yy.rem_euclid(CHUNK_SIZE) as u32, lz));
                    if props.class_of(v) != WALL {
                        out.push(Face {
                            pos: IVec3::new(x, yy, z),
                            cell,
                        });
                    }
                }
            }
            None => {}
        }
        y = top;
    }
}

/// Water surface in um over a cell whose 16 columns have the ground heights `ground_um` when the
/// cell holds `depth_hu` um of depth (16 `depth_hu` of column depth): the water fills the
/// columns from the lowest up, so a cell that straddles a cliff edge has the level of its
/// wet part, not that of the mean ground.
#[cfg(test)]
fn water_level_um(ground_um: &[i64; 16], depth_hu: i64) -> i64 {
    let mut g = *ground_um;
    g.sort_unstable();
    water_level_sorted_um(&g, depth_hu)
}

/// [`water_level_um`] for ground heights that are sorted already.
fn water_level_sorted_um(g: &[i64; 16], depth_hu: i64) -> i64 {
    let total = depth_hu * 16;
    let mut acc = 0i64;
    for k in 0..16 {
        acc += g[k];
        let level = (total + acc).div_euclid(k as i64 + 1);
        if k == 15 || level <= g[k + 1] {
            return level;
        }
    }
    g[15]
}

/// Fill steps a face may move in one tick for a head difference of `dh_um` micrometres.
fn rate_steps(dh_um: i64, tick_dt_s: f64) -> u32 {
    if dh_um <= 0 {
        return 0;
    }
    let dh = dh_um as f64 * 1.0e-6;
    let area = VOXEL_SIZE_M64 * dh.min(VOXEL_SIZE_M64);
    let q = DISCHARGE_COEFFICIENT * area * (2.0 * GRAVITY_M_S2 * dh).sqrt();
    let step_m3 = VOXEL_SIZE_M64.powi(3) / f64::from(FULL);
    ((q * tick_dt_s / step_m3).floor() as u32).max(1)
}

/// The faces, the accounts and their per-tick exchange.
#[derive(Default)]
pub struct Interface {
    /// Faces per chunk column.
    faces: BTreeMap<(i32, i32), Vec<Face>>,
    accounts: BTreeMap<(i32, i32), Account>,
    stats: InterfaceStats,
    /// What the faces of a column were computed from.
    cache: FxHashMap<(i32, i32), FaceEntry>,
    /// Face voxels per grid cell (rebuilt when the faces change).
    /// Looked up per reported cell and never iterated in an order that reaches the results.
    by_cell: FxHashMap<(i32, i32), CellFaces>,
    by_cell_dirty: bool,
    /// Ground height in um of the 16 columns of every cell that has faces, sorted ascending.
    cell_grounds: BTreeMap<(i32, i32), [i64; 16]>,
    /// Smoothed water level in um of the cells that were wet in their last look.
    smoothed_level: FxHashMap<(i32, i32), i64>,
    /// Cells that are wet, hold water in their face voxels or have an account: reported every
    /// tick. The others are polled every [`POLL_INTERVAL_TICKS`] ticks.
    active_cells: FxHashSet<(i32, i32)>,
}

/// The face voxels of one grid cell (in face order) and the sorted ground of its columns.
struct CellFaces {
    positions: Vec<IVec3>,
    ground_sorted_um: Option<[i64; 16]>,
}

/// The inputs of a column's faces, to tell whether they are still valid.
struct FaceEntry {
    own: Arc<GroundMap>,
    nb: [Option<Arc<GroundMap>>; 4],
    stamps: Vec<(ChunkPos, u64)>,
    last_used: u64,
}

/// A planned inflow of a face.
struct Inflow {
    pos: IVec3,
    cell: (i32, i32),
    steps: u32,
}

impl Interface {
    /// Replaces (or removes, when empty) the faces of a chunk column.
    pub(crate) fn set_faces(&mut self, cc: (i32, i32), faces: Vec<Face>) {
        self.by_cell_dirty = true;
        if faces.is_empty() {
            self.faces.remove(&cc);
        } else {
            self.faces.insert(cc, faces);
        }
    }

    /// Forgets the faces of a chunk column.
    pub(crate) fn forget(&mut self, cc: (i32, i32)) {
        self.by_cell_dirty = true;
        self.faces.remove(&cc);
        self.cache.remove(&cc);
    }

    /// Brings the faces of chunk column `cc` up to date: they are computed again only when the
    /// ground maps they were computed from, or a chunk in the height range they span, changed.
    pub(crate) fn refresh_column(
        &mut self,
        world: &VoxelWorld,
        props: &Props,
        grounds: &mut GroundCache,
        window: &WindowInfo,
        cc: (i32, i32),
        tick: u64,
    ) {
        let Some(own) = grounds.get(world, props, cc, tick) else {
            self.forget(cc);
            return;
        };
        let nb_cc = [
            (cc.0 - 1, cc.1),
            (cc.0 + 1, cc.1),
            (cc.0, cc.1 - 1),
            (cc.0, cc.1 + 1),
        ];
        let mut nb: [Option<Arc<GroundMap>>; 4] = [None, None, None, None];
        for (k, &n) in nb_cc.iter().enumerate() {
            if column_in_window(window, n) {
                nb[k] = grounds.get(world, props, n, tick);
            }
        }
        if let Some(e) = self.cache.get_mut(&cc) {
            e.last_used = tick;
            let same_maps = Arc::ptr_eq(&e.own, &own)
                && e.nb.iter().zip(&nb).all(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                    (None, None) => true,
                    _ => false,
                });
            if same_maps && e.stamps.iter().all(|&(cp, s)| chunk_stamp(world, cp) == s) {
                return;
            }
        }
        let faces = compute_faces(world, props, cc, &own, &nb);
        // The faces depend on the voxels between the lowest neighbouring ground and the highest
        // own ground.
        let lowest = own
            .y
            .iter()
            .chain(nb.iter().flatten().flat_map(|m| m.y.iter()))
            .copied()
            .min()
            .unwrap_or(0);
        let highest = own.y.iter().copied().max().unwrap_or(0);
        let stamps: Vec<(ChunkPos, u64)> = (lowest.div_euclid(CHUNK_SIZE)
            ..=highest.div_euclid(CHUNK_SIZE))
            .map(|cy| {
                let cp = ChunkPos::new(cc.0, cy, cc.1);
                (cp, chunk_stamp(world, cp))
            })
            .collect();
        // The 16 ground heights of every cell with a face (a cell lies inside one chunk column).
        let own_cc = cc;
        for cell in faces.iter().map(|f| f.cell).collect::<BTreeSet<_>>() {
            let cell_cc = (
                cell.0.div_euclid(CELLS_PER_CHUNK),
                cell.1.div_euclid(CELLS_PER_CHUNK),
            );
            let map = if cell_cc == own_cc {
                Some(&own)
            } else {
                nb_cc
                    .iter()
                    .position(|&n| n == cell_cc)
                    .and_then(|k| nb[k].as_ref())
            };
            let Some(map) = map else { continue };
            let mut g = [0i64; 16];
            for j in 0..CELL_VOXELS {
                for i in 0..CELL_VOXELS {
                    let lx = (cell.0 * CELL_VOXELS + i).rem_euclid(CHUNK_SIZE) as usize;
                    let lz = (cell.1 * CELL_VOXELS + j).rem_euclid(CHUNK_SIZE) as usize;
                    g[(j * CELL_VOXELS + i) as usize] =
                        i64::from(map.y[lz * CHUNK_SIZE as usize + lx]) * i64::from(VOXEL_UM);
                }
            }
            g.sort_unstable();
            self.cell_grounds.insert(cell, g);
        }
        self.cache.insert(
            cc,
            FaceEntry {
                own,
                nb,
                stamps,
                last_used: tick,
            },
        );
        self.set_faces(cc, faces);
    }

    /// Records that this crate changed liquid voxels of `cp` (see `GroundCache::guard`).
    pub(crate) fn guard(&mut self, world: &VoxelWorld, cp: ChunkPos, before: u64) {
        if let Some(e) = self.cache.get_mut(&(cp.0.x, cp.0.z)) {
            let now = chunk_stamp(world, cp);
            for s in e.stamps.iter_mut().filter(|s| s.0 == cp && s.1 == before) {
                s.1 = now;
            }
        }
    }

    /// Drops cache entries unused for `max_age` ticks.
    pub(crate) fn evict(&mut self, tick: u64, max_age: u64) {
        self.cache
            .retain(|_, e| tick.saturating_sub(e.last_used) <= max_age);
    }

    /// Chunk columns that have faces.
    pub(crate) fn columns(&self) -> Vec<(i32, i32)> {
        self.faces.keys().copied().collect()
    }

    /// Statistics.
    pub fn stats(&self) -> InterfaceStats {
        let mut s = self.stats;
        s.faces = self.faces.values().map(Vec::len).sum();
        let mut cells: Vec<(i32, i32)> = self
            .faces
            .values()
            .flat_map(|f| f.iter().map(|f| f.cell))
            .collect();
        cells.sort_unstable();
        cells.dedup();
        s.cells = cells.len();
        s
    }

    /// Water in the pools in W.
    pub fn pool_total_w(&self) -> u64 {
        self.accounts.values().map(|a| a.pool_w).sum()
    }

    /// Water in add requests the hydro has not answered yet, in HU.
    pub fn in_flight_hu(&self) -> u64 {
        self.accounts.values().map(|a| a.add_in_flight_hu).sum()
    }

    /// The accounts (for hashing and tests).
    pub fn accounts(&self) -> &BTreeMap<(i32, i32), Account> {
        &self.accounts
    }

    fn handle_results(&mut self, results: Vec<ExchangeResult>) {
        for r in results {
            let a = self.accounts.entry(r.cell).or_default();
            if r.requested_hu > 0 {
                let req = r.requested_hu as u64;
                a.add_in_flight_hu = a.add_in_flight_hu.saturating_sub(req);
                let applied = r.applied_hu.max(0) as u64;
                a.pool_w += (req - applied.min(req)) * W_PER_HU;
                self.stats.given_hu += applied;
                self.stats.refused_hu += req - applied.min(req);
            } else if r.requested_hu < 0 {
                let req = (-r.requested_hu) as u64;
                a.take_outstanding_hu = a.take_outstanding_hu.saturating_sub(req);
                let applied = (-r.applied_hu).max(0) as u64;
                a.pool_w += applied * W_PER_HU;
                self.stats.taken_hu += applied;
                self.stats.refused_hu += req - applied.min(req);
            }
        }
    }

    /// One tick of the exchange. `edit` writes a voxel (and records the edit for the ground
    /// cache); it returns whether the voxel could be written.
    pub(crate) fn exchange(
        &mut self,
        world: &VoxelWorld,
        props: &Props,
        port: &CouplingPort,
        tick: u64,
        tick_dt_s: f64,
        edits: &mut Vec<(IVec3, cw_voxel::Voxel)>,
    ) {
        self.handle_results(port.take_results());
        if self.by_cell_dirty {
            self.by_cell.clear();
            for faces in self.faces.values() {
                for f in faces {
                    self.by_cell
                        .entry(f.cell)
                        .or_insert_with(|| CellFaces {
                            positions: Vec::new(),
                            ground_sorted_um: self.cell_grounds.get(&f.cell).copied(),
                        })
                        .positions
                        .push(f.pos);
                }
            }
            self.by_cell_dirty = false;
        }
        let (_, states) = port.states();
        let lookup = |cell: (i32, i32)| -> Option<CellState> {
            states
                .binary_search_by(|s| s.cell.cmp(&cell))
                .ok()
                .map(|i| states[i])
        };
        let streamed = world.edits_need_loaded();
        let water = props.water();
        // Voxels written this tick (face voxels may be shared by two faces): the pending value.
        // Only looked up, never iterated, so the hash order cannot reach the results.
        let mut written: FxHashMap<IVec3, cw_voxel::Voxel> = FxHashMap::default();
        let read = |written: &FxHashMap<IVec3, cw_voxel::Voxel>, p: IVec3| {
            written
                .get(&p)
                .copied()
                .unwrap_or_else(|| world.get(VoxelPos(p)))
        };
        let mut inflows: Vec<Inflow> = Vec::new();
        let mut wet_cells: FxHashSet<(i32, i32)> = FxHashSet::default();
        for state in states.iter() {
            let Some(cell_faces) = self.by_cell.get(&state.cell) else {
                continue;
            };
            let positions = &cell_faces.positions;
            if state.depth_hu > 0 {
                wet_cells.insert(state.cell);
            }
            // The level of the cell's water over its 16 columns, smoothed over a few ticks.
            let raw_level_um = match &cell_faces.ground_sorted_um {
                Some(g) => water_level_sorted_um(g, state.depth_hu),
                None => i64::from(state.ground_um) + state.depth_hu,
            };
            let cell_level_um = if state.depth_hu > 0 {
                let e = self
                    .smoothed_level
                    .entry(state.cell)
                    .or_insert(raw_level_um);
                *e += ((raw_level_um - *e) as f64 * LEVEL_SMOOTHING).round() as i64;
                *e
            } else {
                self.smoothed_level.remove(&state.cell);
                raw_level_um
            };
            // The positions of a cell come in runs inside one chunk: the chunk is looked up
            // once per run, not once per face.
            let mut cur: Option<(ChunkPos, Option<&ChunkSlot>)> = None;
            for &pos in positions {
                let face = Face {
                    pos,
                    cell: state.cell,
                };
                let cp = VoxelPos(pos).chunk();
                let slot = match cur {
                    Some((c, s)) if c == cp => s,
                    _ => {
                        let s = world.slot(cp);
                        cur = Some((cp, s));
                        s
                    }
                };
                if streamed && slot.is_none() {
                    continue;
                }
                let stored = match slot {
                    Some(ChunkSlot::Mixed(c)) => c.get(UVec3::new(
                        pos.x.rem_euclid(CHUNK_SIZE) as u32,
                        pos.y.rem_euclid(CHUNK_SIZE) as u32,
                        pos.z.rem_euclid(CHUNK_SIZE) as u32,
                    )),
                    Some(ChunkSlot::Uniform(v)) => *v,
                    None => cw_voxel::Voxel::AIR,
                };
                let v = if written.is_empty() {
                    stored
                } else {
                    written.get(&pos).copied().unwrap_or(stored)
                };
                let class = props.class_of(v);
                if class == WALL || (class == LIQUID && v.material() != water) {
                    continue;
                }
                let f = if class == LIQUID { fill_of(v) } else { 0 };
                if f > 0 {
                    wet_cells.insert(state.cell);
                }
                let y0 = i64::from(face.pos.y) * i64::from(VOXEL_UM);
                if f == 0 && (state.depth_hu <= 0 || cell_level_um <= y0) {
                    // A dry voxel above the water (target 0): nothing to move.
                    continue;
                }
                let level_v = y0 + i64::from(f) * i64::from(VOXEL_UM) / i64::from(FULL);
                let (t, level_g) = if state.depth_hu > 0 {
                    let level_g = cell_level_um;
                    let t = ((level_g - y0) * i64::from(FULL) / i64::from(VOXEL_UM))
                        .clamp(0, i64::from(FULL)) as u32;
                    (t, level_g)
                } else {
                    (0, y0)
                };
                if t > f + DEADBAND_STEPS {
                    let steps = rate_steps(level_g - level_v, tick_dt_s).min(t - f);
                    inflows.push(Inflow {
                        pos: face.pos,
                        cell: face.cell,
                        steps,
                    });
                } else if f > t + DEADBAND_STEPS {
                    let steps = rate_steps(level_v - level_g, tick_dt_s).min(f - t);
                    let new_fill = f - steps;
                    let nv = if new_fill == 0 {
                        cw_voxel::Voxel::AIR
                    } else {
                        liquid(water, new_fill)
                    };
                    written.insert(face.pos, nv);
                    edits.push((face.pos, nv));
                    self.accounts.entry(face.cell).or_default().pool_w +=
                        u64::from(steps) * W_PER_FILL;
                    self.stats.fill_out += u64::from(steps);
                }
            }
        }
        // Inflows from the pools, in face order.
        let mut unmet_w: BTreeMap<(i32, i32), u64> = BTreeMap::new();
        for inflow in &inflows {
            let acct = self.accounts.entry(inflow.cell).or_default();
            let v = read(&written, inflow.pos);
            let class = props.class_of(v);
            if class == WALL || (class == LIQUID && v.material() != water) {
                continue;
            }
            let f = if class == LIQUID { fill_of(v) } else { 0 };
            let want = inflow.steps.min(FULL - f);
            let have = (acct.pool_w / W_PER_FILL).min(u64::from(want)) as u32;
            if have > 0 {
                let nv = liquid(water, f + have);
                written.insert(inflow.pos, nv);
                edits.push((inflow.pos, nv));
                acct.pool_w -= u64::from(have) * W_PER_FILL;
                self.stats.fill_in += u64::from(have);
            }
            if want > have {
                *unmet_w.entry(inflow.cell).or_insert(0) += u64::from(want - have) * W_PER_FILL;
            }
        }
        // Requests: take what the faces still want, hand back what nobody wants.
        let mut requests: Vec<Exchange> = Vec::new();
        for (&cell, acct) in &mut self.accounts {
            let unmet = unmet_w.get(&cell).copied().unwrap_or(0);
            if unmet > 0 {
                if acct.take_outstanding_hu == 0 && unmet > acct.pool_w {
                    let need_hu = (unmet - acct.pool_w).div_ceil(W_PER_HU);
                    let avail = lookup(cell).map_or(0, |s| s.depth_hu.max(0) as u64);
                    let take = need_hu.min(avail);
                    if take > 0 {
                        requests.push(Exchange {
                            cell,
                            delta_hu: -(take as i64),
                        });
                        acct.take_outstanding_hu = take;
                    }
                }
            } else if acct.take_outstanding_hu == 0 && acct.pool_w >= W_PER_HU {
                let give = acct.pool_w / W_PER_HU;
                requests.push(Exchange {
                    cell,
                    delta_hu: give as i64,
                });
                acct.pool_w -= give * W_PER_HU;
                acct.add_in_flight_hu += give;
            }
        }
        // Accounts that are empty and idle are dropped.
        self.accounts
            .retain(|_, a| a.pool_w > 0 || a.take_outstanding_hu > 0 || a.add_in_flight_hu > 0);
        port.submit(requests);
        // Cells to report next tick: the active ones every tick, the dormant ones in turn.
        wet_cells.extend(self.accounts.keys().copied());
        self.active_cells = wet_cells;
        let mut watch: Vec<(i32, i32)> = Vec::new();
        for &cell in self.by_cell.keys() {
            let h = (cell.0 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ (cell.1 as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
            if self.active_cells.contains(&cell)
                || (tick + (h >> 40)).is_multiple_of(POLL_INTERVAL_TICKS)
            {
                watch.push(cell);
            }
        }
        port.set_watch(watch);
    }

    /// Shutdown: hands the queued requests back to the pools and returns everything that can be
    /// given to the grid as requests. The sub-HU remainder of a pool (below 255 W, 1.6e-7 m^3)
    /// stays and is returned as the second value (it cannot be represented in the grid).
    pub(crate) fn flush(&mut self, port: &CouplingPort) -> (Vec<Exchange>, u64) {
        self.handle_results(port.take_results());
        for e in port.cancel_requests() {
            let a = self.accounts.entry(e.cell).or_default();
            if e.delta_hu > 0 {
                let h = e.delta_hu as u64;
                a.add_in_flight_hu = a.add_in_flight_hu.saturating_sub(h);
                a.pool_w += h * W_PER_HU;
            } else {
                a.take_outstanding_hu = a.take_outstanding_hu.saturating_sub((-e.delta_hu) as u64);
            }
        }
        let mut requests = Vec::new();
        let mut lost_w = 0;
        for (&cell, a) in &mut self.accounts {
            let give = a.pool_w / W_PER_HU;
            if give > 0 {
                requests.push(Exchange {
                    cell,
                    delta_hu: give as i64,
                });
                a.pool_w -= give * W_PER_HU;
                a.add_in_flight_hu += give;
            }
            lost_w += a.pool_w;
        }
        (requests, lost_w)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_fills_the_low_columns_first() {
        // Flat ground: the level is the ground plus the depth.
        let flat = [5_000_000i64; 16];
        assert_eq!(water_level_um(&flat, 1234), 5_001_234);
        // Half of the cell is a cliff top 3 m higher: 1 mm of cell depth is 2 mm over the low
        // half, the level is that of the low part, not of the mean ground.
        let mut g = [0i64; 16];
        for v in g.iter_mut().skip(8) {
            *v = 3_000_000;
        }
        assert_eq!(water_level_um(&g, 1000), 2000);
        // Enough water to cover the high half as well.
        let deep = water_level_um(&g, 3_000_000);
        assert!(deep > 3_000_000, "{deep}");
        // The volume is exact when everything is submerged: sum (L - g) = 16 depth.
        let total: i64 = g.iter().map(|&x| (deep - x).max(0)).sum();
        assert!((total - 16 * 3_000_000).abs() < 16);
    }

    #[test]
    fn a_face_moves_at_least_one_step_and_more_for_a_higher_head() {
        let a = rate_steps(1_000, 0.05);
        let b = rate_steps(100_000, 0.05);
        assert!(a >= 1);
        assert!(b > a);
        assert_eq!(rate_steps(0, 0.05), 0);
    }
}
