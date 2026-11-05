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

use crate::ground::{GroundCache, GroundMap};
use crate::props::{FULL, LIQUID, Props, WALL, fill_of, liquid};
use cw_core::consts::CHUNK_SIZE;
use cw_core::coords::VoxelPos;
use cw_core::glam::{IVec3, UVec3};
use cw_sim_hydro::units::{
    CELL_VOXELS, CELLS_PER_CHUNK, GRAVITY_M_S2, VOXEL_SIZE_M64, VOXEL_UM, W_PER_FILL, W_PER_HU,
};
use cw_sim_hydro::{CellState, CouplingPort, Exchange, ExchangeResult, WindowInfo};
use cw_voxel::{ChunkSlot, VoxelWorld};
use std::collections::BTreeMap;

/// Discharge coefficient of a sharp-edged opening (Munson et al., Fundamentals of Fluid
/// Mechanics: 0.6 to 0.64).
pub const DISCHARGE_COEFFICIENT: f64 = 0.6;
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

/// Finds the faces of the chunk column `cc`: cave voxels (below the ground of their column) next
/// to a column whose ground is lower. `None` when the column or a neighbour cannot be resolved.
pub(crate) fn faces_of_column(
    world: &VoxelWorld,
    props: &Props,
    grounds: &mut GroundCache,
    window: &WindowInfo,
    cc: (i32, i32),
    tick: u64,
) -> Option<Vec<Face>> {
    let own = grounds.get(world, props, cc, tick)?;
    let nb_cc = [
        (cc.0 - 1, cc.1),
        (cc.0 + 1, cc.1),
        (cc.0, cc.1 - 1),
        (cc.0, cc.1 + 1),
    ];
    let mut nb: [Option<std::sync::Arc<GroundMap>>; 4] = [None, None, None, None];
    for (k, &n) in nb_cc.iter().enumerate() {
        if column_in_window(window, n) {
            nb[k] = grounds.get(world, props, n, tick);
        }
    }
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
                    return Some(faces);
                }
            }
        }
    }
    Some(faces)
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
        if faces.is_empty() {
            self.faces.remove(&cc);
        } else {
            self.faces.insert(cc, faces);
        }
    }

    /// Forgets the faces of a chunk column.
    pub(crate) fn forget(&mut self, cc: (i32, i32)) {
        self.faces.remove(&cc);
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
        tick_dt_s: f64,
        edits: &mut Vec<(IVec3, cw_voxel::Voxel)>,
    ) {
        self.handle_results(port.take_results());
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
        let mut written: BTreeMap<(i32, i32, i32), cw_voxel::Voxel> = BTreeMap::new();
        let read = |written: &BTreeMap<(i32, i32, i32), cw_voxel::Voxel>, p: IVec3| {
            written
                .get(&(p.x, p.y, p.z))
                .copied()
                .unwrap_or_else(|| world.get(VoxelPos(p)))
        };
        let mut inflows: Vec<Inflow> = Vec::new();
        for faces in self.faces.values() {
            for face in faces {
                let Some(state) = lookup(face.cell) else {
                    continue;
                };
                if streamed && !world.is_loaded(VoxelPos(face.pos).chunk()) {
                    continue;
                }
                let v = read(&written, face.pos);
                let class = props.class_of(v);
                if class == WALL || (class == LIQUID && v.material() != water) {
                    continue;
                }
                let f = if class == LIQUID { fill_of(v) } else { 0 };
                let y0 = i64::from(face.pos.y) * i64::from(VOXEL_UM);
                let level_v = y0 + i64::from(f) * i64::from(VOXEL_UM) / i64::from(FULL);
                let (t, level_g) = if state.depth_hu > 0 {
                    let level_g = i64::from(state.ground_um) + state.depth_hu;
                    let t = ((level_g - y0) * i64::from(FULL) / i64::from(VOXEL_UM))
                        .clamp(0, i64::from(FULL)) as u32;
                    (t, level_g)
                } else {
                    (0, y0)
                };
                if t > f {
                    let steps = rate_steps(level_g - level_v, tick_dt_s).min(t - f);
                    inflows.push(Inflow {
                        pos: face.pos,
                        cell: face.cell,
                        steps,
                    });
                } else if t < f {
                    let steps = rate_steps(level_v - level_g, tick_dt_s).min(f - t);
                    let new_fill = f - steps;
                    let nv = if new_fill == 0 {
                        cw_voxel::Voxel::AIR
                    } else {
                        liquid(water, new_fill)
                    };
                    written.insert((face.pos.x, face.pos.y, face.pos.z), nv);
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
                written.insert((inflow.pos.x, inflow.pos.y, inflow.pos.z), nv);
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
        let mut watch: Vec<(i32, i32)> = self
            .faces
            .values()
            .flat_map(|f| f.iter().map(|f| f.cell))
            .collect();
        watch.sort_unstable();
        watch.dedup();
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
