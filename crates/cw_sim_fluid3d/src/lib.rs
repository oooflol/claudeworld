//! Voxel water (PLAN section 5, subsystem 4; ADR 0003): a cellular automaton on liquid voxels
//! with fill levels, and its exchange with the hydro grid at cave mouths.
//!
//! [`Fluid3d`] is a [`cw_sim::Subsystem`]. Register it **before** the hydro: the exchange
//! requests it posts are then applied by the hydro in the same tick, and shutting down
//! ([`Fluid3dHandle::flush`]) never leaves a request unanswered.
//!
//! - Liquid voxels carry their fill level (1..=255, 0 = full) in `aux`. Each tick, per awake
//!   chunk that holds liquid, [`sweeps_per_tick`](Fluid3dConfig::sweeps_per_tick) sweeps of the
//!   rules in [`ca`] run on a padded copy of the chunk; checkerboard phases run in parallel and
//!   are applied serially in chunk order (same result for any thread count). Settled chunks
//!   sleep. Fill is conserved exactly.
//! - With a [`CouplingPort`] (a hydro grid exists) only chunk columns inside the hydro window
//!   run, and the sky-exposed part of every column (above its first solid voxel) is a wall for
//!   the automaton: that water belongs to the grid, and voxel water that becomes sky-exposed is
//!   promoted by the hydro's own rescan. Cave water meets the grid at *faces*
//!   (see [`interface`]). Without a port every liquid voxel is simulated.
//! - Not modelled: hydrostatic pressure (communicating vessels, U-tubes), liquids outside the
//!   hydro window when a hydro exists (they stay as generated), caves from an earlier session
//!   are found when one of their chunks is edited or woken.

pub mod ca;
mod ground;
pub mod interface;
#[cfg(test)]
mod interface_bench;
mod props;

pub use ground::{GroundCache, GroundMap};
pub use interface::{Account, DISCHARGE_COEFFICIENT, Face, Interface, InterfaceStats};
pub use props::{FULL, FluidError, Props};

use crate::ca::{ChunkResult, Local, Params, SkyWalls, simulate_chunk};
use crate::ground::chunk_stamp;
use crate::props::LIQUID;
use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::IVec3;
use cw_core::time::TICK_DT_S;
use cw_sim::{CouplingPort, WindowInfo};
use cw_sim::{InvariantReport, SimContext, Subsystem, WakePolicy, checkerboard_phases};
use cw_voxel::{Brick, ChunkSlot, Voxel, VoxelWorld};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

/// Ground scans per tick at most (the rest of the columns waits for the next tick).
const MAX_GROUND_SCANS_PER_TICK: u64 = 24;
/// Ticks after which an unused ground map is dropped.
const GROUND_MAX_AGE_TICKS: u64 = 400;

/// Settings of the voxel water.
#[derive(Clone, Copy, Debug)]
pub struct Fluid3dConfig {
    /// Sweeps of the rules per tick (a falling drop moves this many voxels per tick).
    pub sweeps_per_tick: u32,
    /// Above this many liquid voxels in the simulated chunks (of the previous tick) a tick runs
    /// one sweep instead of `sweeps_per_tick`: the cost per tick stays within the budget when a
    /// whole lake is in motion (M4 napkin bound: 1 M voxels in about 3 ms per sweep).
    pub full_sweeps_below_voxels: u64,
    /// Verify after every chunk that the fill of the chunk and its halo did not change.
    pub check_conservation: bool,
}

impl Default for Fluid3dConfig {
    fn default() -> Self {
        Self {
            sweeps_per_tick: 2,
            full_sweeps_below_voxels: 400_000,
            check_conservation: false,
        }
    }
}

/// Counters of the last tick and cumulative totals.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fluid3dStats {
    /// Tick of these numbers.
    pub tick: u64,
    /// Chunks simulated.
    pub chunks: usize,
    /// Chunks that changed.
    pub changed_chunks: usize,
    /// Liquid voxels in the simulated chunks.
    pub liquid_voxels: u64,
    /// Interface counters.
    pub interface: InterfaceStats,
    /// Water in the interface pools, in W.
    pub pool_w: u64,
    /// Water in add requests in flight, in HU.
    pub in_flight_hu: u64,
    /// Chunks whose fill changed in a simulation step (conservation violations, must stay 0).
    pub conservation_violations: u64,
    /// Ground scans so far.
    pub ground_scans: u64,
    /// Time of the interface (faces + exchange) in ms.
    pub interface_ms: f64,
    /// Time of the chunk simulation in ms.
    pub ca_ms: f64,
    /// Time of applying the results in ms.
    pub apply_ms: f64,
    /// Whole tick in ms.
    pub tick_ms: f64,
}

#[derive(Default)]
struct Shared {
    stats: Fluid3dStats,
    flush_requested: bool,
    flushed: bool,
    flush_lost_w: u64,
    port: Option<CouplingPort>,
    tick_ms: Vec<f32>,
}

fn lock(m: &Mutex<Shared>) -> MutexGuard<'_, Shared> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Thread-safe view of a [`Fluid3d`].
#[derive(Clone)]
pub struct Fluid3dHandle {
    shared: Arc<Mutex<Shared>>,
}

impl Fluid3dHandle {
    /// Statistics of the last tick.
    pub fn stats(&self) -> Fluid3dStats {
        lock(&self.shared).stats
    }

    /// Asks the subsystem to hand its interface water back to the grid at the next tick (call
    /// before the hydro is flushed, run one tick in between).
    pub fn flush(&self) {
        lock(&self.shared).flush_requested = true;
    }

    /// Water that belongs to neither the voxels nor the grid right now, in W (interface pools,
    /// requests on their way, results not read yet). Voxel water + this + the grid's water (and
    /// the hydro's store and border outflow) is constant; read it after a whole tick, when
    /// both subsystems have run.
    pub fn water_in_transit_w(&self) -> u64 {
        let s = lock(&self.shared);
        transit_w(s.stats.pool_w, s.port.as_ref())
    }

    /// Whether the flush ran.
    pub fn flushed(&self) -> bool {
        lock(&self.shared).flushed
    }

    /// W that could not be given back at the flush (below one HU per cell).
    pub fn flush_lost_w(&self) -> u64 {
        lock(&self.shared).flush_lost_w
    }

    /// Distribution of the tick time in ms: `(p50, p95, max)`.
    pub fn tick_timing_ms(&self) -> (f32, f32, f32) {
        let s = lock(&self.shared);
        if s.tick_ms.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let mut v = s.tick_ms.clone();
        v.sort_by(f32::total_cmp);
        let at = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
        (at(0.5), at(0.95), v[v.len() - 1])
    }
}

/// The voxel water subsystem.
pub struct Fluid3d {
    cfg: Fluid3dConfig,
    props: Option<Props>,
    port: Option<CouplingPort>,
    grounds: GroundCache,
    interface: Interface,
    shared: Arc<Mutex<Shared>>,
    conservation_violations: u64,
    /// Chunk columns whose faces still have to be computed (scan cap).
    pending_columns: BTreeSet<(i32, i32)>,
    /// Liquid voxels in the simulated chunks of the last tick.
    last_liquid_voxels: u64,
    disabled: bool,
    flushed: bool,
}

/// Water that belongs to neither the voxels nor the grid, in W: the pools, adds queued for the
/// hydro, and the effect of results the hydro has produced but this subsystem has not read yet
/// (taken water, refused adds).
fn transit_w(pool_w: u64, port: Option<&CouplingPort>) -> u64 {
    use cw_sim::units::W_PER_HU;
    let mut w = pool_w;
    if let Some(port) = port {
        let (requests, results) = port.pending();
        for r in requests {
            if r.delta_hu > 0 {
                w += r.delta_hu as u64 * W_PER_HU;
            }
        }
        for r in results {
            if r.requested_hu > 0 {
                w += (r.requested_hu - r.applied_hu.max(0)).max(0) as u64 * W_PER_HU;
            } else {
                w += (-r.applied_hu).max(0) as u64 * W_PER_HU;
            }
        }
    }
    w
}

/// Whether a brick holds any liquid voxel.
fn brick_has_liquid(b: &Brick, props: &Props) -> bool {
    match b {
        Brick::Uniform(v) => props.class_of(*v) == LIQUID,
        Brick::Palette(p) => p.entries().iter().any(|v| props.class_of(*v) == LIQUID),
        Brick::Dense(d) => d.iter().any(|v| props.class_of(*v) == LIQUID),
    }
}

/// Whether a loaded chunk holds any liquid voxel.
fn chunk_has_liquid(world: &VoxelWorld, props: &Props, cp: ChunkPos) -> bool {
    match world.slot(cp) {
        None => false,
        Some(ChunkSlot::Uniform(v)) => props.class_of(*v) == LIQUID,
        Some(ChunkSlot::Mixed(c)) => c.bricks().any(|(_, b)| brick_has_liquid(b, props)),
    }
}

impl Fluid3d {
    /// A voxel water simulation without a hydro grid (all liquid is simulated).
    pub fn new(cfg: Fluid3dConfig) -> (Self, Fluid3dHandle) {
        let shared = Arc::new(Mutex::new(Shared::default()));
        (
            Self {
                cfg,
                props: None,
                port: None,
                grounds: GroundCache::default(),
                interface: Interface::default(),
                shared: shared.clone(),
                conservation_violations: 0,
                pending_columns: BTreeSet::new(),
                last_liquid_voxels: 0,
                disabled: false,
                flushed: false,
            },
            Fluid3dHandle { shared },
        )
    }

    /// Connects the hydro grid: give the same port to `Hydro::set_coupling`.
    pub fn with_port(mut self, port: CouplingPort) -> Self {
        lock(&self.shared).port = Some(port.clone());
        self.port = Some(port);
        self
    }

    /// The interface (faces and accounts), for tests and tools.
    pub fn interface(&self) -> &Interface {
        &self.interface
    }

    /// Writes voxels and records the edits for the ground cache.
    fn write(
        grounds: &mut GroundCache,
        interface: &mut Interface,
        world: &mut VoxelWorld,
        edits: &[(IVec3, Voxel)],
        bricks: Vec<(cw_core::coords::BrickPos, Brick)>,
    ) {
        let mut chunks: BTreeSet<ChunkPos> = edits
            .iter()
            .map(|(p, _)| VoxelPos(*p).chunk())
            .chain(bricks.iter().map(|(b, _)| b.chunk()))
            .collect();
        let before: Vec<(ChunkPos, u64)> = std::mem::take(&mut chunks)
            .into_iter()
            .map(|cp| (cp, chunk_stamp(world, cp)))
            .collect();
        for (b, brick) in bricks {
            world.set_brick(b, brick);
        }
        for &(p, v) in edits {
            world.set(VoxelPos(p), v);
        }
        for (cp, stamp) in before {
            grounds.guard(world, cp, stamp);
            interface.guard(world, cp, stamp);
        }
    }

    fn flush(&mut self, ctx: &mut SimContext<'_>) {
        if let Some(port) = &self.port {
            let (requests, lost_w) = self.interface.flush(port);
            port.submit(requests);
            let mut shared = lock(&self.shared);
            shared.flush_lost_w = lost_w;
            shared.stats.pool_w = self.interface.pool_total_w();
        }
        let awake: Vec<ChunkPos> = ctx.active_chunks().to_vec();
        for c in awake {
            ctx.settle(c);
        }
        self.flushed = true;
        lock(&self.shared).flushed = true;
    }
}

impl Subsystem for Fluid3d {
    fn name(&self) -> &str {
        "fluid3d"
    }

    fn wake_policy(&self) -> WakePolicy {
        // The automaton reads a one-voxel halo; fill-level changes of neighbours matter.
        WakePolicy {
            reach_voxels: 1,
            own_reach_voxels: 1,
            on_value_changes: true,
        }
    }

    fn tick(&mut self, ctx: &mut SimContext<'_>) {
        let started = Instant::now();
        let tick = ctx.tick.0;
        if self.disabled || self.flushed {
            let awake: Vec<ChunkPos> = ctx.active_chunks().to_vec();
            for c in awake {
                ctx.settle(c);
            }
            return;
        }
        if self.props.is_none() {
            match Props::new(ctx.registry) {
                Ok(p) => self.props = Some(p),
                Err(e) => {
                    tracing::error!("fluid3d disabled: {e}");
                    self.disabled = true;
                    return;
                }
            }
        }
        let flush = std::mem::take(&mut lock(&self.shared).flush_requested);
        if flush {
            self.flush(ctx);
            return;
        }
        let Some(props) = self.props.clone() else {
            return;
        };
        // With a hydro grid the automaton waits for its window.
        let window: Option<WindowInfo> = match &self.port {
            Some(p) => match p.window() {
                Some(w) => Some(w),
                None => return,
            },
            None => None,
        };
        let active: Vec<ChunkPos> = ctx.active_chunks().to_vec();
        let mut stats = Fluid3dStats {
            tick,
            ..Fluid3dStats::default()
        };

        // Interface: faces of the active chunk columns, then the exchange.
        let t_if = Instant::now();
        let scans_at_start = self.grounds.scans;
        if let (Some(w), Some(port)) = (window, self.port.clone()) {
            // Columns whose scan was deferred by the cap come first (their chunks may sleep).
            let mut cols: BTreeSet<(i32, i32)> = std::mem::take(&mut self.pending_columns);
            cols.extend(
                active
                    .iter()
                    .map(|c| (c.0.x, c.0.z))
                    .filter(|&cc| interface::column_in_window(&w, cc)),
            );
            for cc in cols {
                if self.grounds.scans - scans_at_start >= MAX_GROUND_SCANS_PER_TICK {
                    self.pending_columns.insert(cc);
                    continue;
                }
                self.interface
                    .refresh_column(ctx.world, &props, &mut self.grounds, &w, cc, tick);
            }
            for cc in self.interface.columns() {
                if !interface::column_in_window(&w, cc) {
                    self.interface.forget(cc);
                }
            }
            let mut edits = Vec::new();
            self.interface
                .exchange(ctx.world, &props, &port, tick, TICK_DT_S, &mut edits);
            Self::write(
                &mut self.grounds,
                &mut self.interface,
                ctx.world,
                &edits,
                Vec::new(),
            );
        }
        stats.interface_ms = t_if.elapsed().as_secs_f64() * 1e3;

        // Chunks to simulate.
        let t_ca = Instant::now();
        let mut todo: Vec<ChunkPos> = Vec::new();
        let mut maps: FxHashMap<(i32, i32), Option<Arc<GroundMap>>> = FxHashMap::default();
        let mut deferred: BTreeSet<ChunkPos> = BTreeSet::new();
        for &cp in &active {
            if !chunk_has_liquid(ctx.world, &props, cp) {
                continue;
            }
            if let Some(w) = &window {
                let cc = (cp.0.x, cp.0.z);
                if !interface::column_in_window(w, cc) {
                    continue;
                }
                let mut ok = true;
                for k in [
                    cc,
                    (cc.0 - 1, cc.1),
                    (cc.0 + 1, cc.1),
                    (cc.0, cc.1 - 1),
                    (cc.0, cc.1 + 1),
                ] {
                    if maps.contains_key(&k) {
                        continue;
                    }
                    if !interface::column_in_window(w, k) {
                        maps.insert(k, None);
                        continue;
                    }
                    if self.grounds.scans - scans_at_start >= MAX_GROUND_SCANS_PER_TICK {
                        ok = false;
                        break;
                    }
                    maps.insert(k, self.grounds.get(ctx.world, &props, k, tick));
                }
                if !ok || maps.get(&cc).is_none_or(Option::is_none) {
                    deferred.insert(cp);
                    continue;
                }
            }
            todo.push(cp);
        }
        let sweeps = if self.last_liquid_voxels > self.cfg.full_sweeps_below_voxels {
            1
        } else {
            self.cfg.sweeps_per_tick.max(1)
        };
        let check = self.cfg.check_conservation;
        let params = Params {
            sweeps,
            tick,
            check,
        };
        let mut changed_chunks: BTreeSet<ChunkPos> = BTreeSet::new();
        let phases = checkerboard_phases(&todo);
        let mut apply_s = 0.0;
        for phase in &phases {
            if phase.is_empty() {
                continue;
            }
            let world_ref: &VoxelWorld = ctx.world;
            let results: Vec<ChunkResult> = phase
                .par_iter()
                .map_init(Local::default, |local, &cp| {
                    let cc = (cp.0.x, cp.0.z);
                    let walls = window.as_ref().and_then(|_| {
                        let own = maps.get(&cc)?.as_ref()?;
                        let side =
                            |k: (i32, i32)| maps.get(&k).and_then(|m| m.as_ref()).map(|m| &m.y[..]);
                        Some(SkyWalls {
                            own: &own.y,
                            side: [
                                side((cc.0 - 1, cc.1)),
                                side((cc.0 + 1, cc.1)),
                                side((cc.0, cc.1 - 1)),
                                side((cc.0, cc.1 + 1)),
                            ],
                        })
                    });
                    simulate_chunk(local, world_ref, &props, cp, walls.as_ref(), params)
                })
                .collect();
            let t_apply = Instant::now();
            for r in results {
                stats.chunks += 1;
                stats.liquid_voxels += u64::from(r.liquid_cells);
                if check && r.fill_before != r.fill_after {
                    self.conservation_violations += 1;
                }
                if !r.changed {
                    continue;
                }
                changed_chunks.insert(r.cp);
                Self::write(
                    &mut self.grounds,
                    &mut self.interface,
                    ctx.world,
                    &r.halo,
                    r.bricks,
                );
            }
            apply_s += t_apply.elapsed().as_secs_f64();
        }
        stats.changed_chunks = changed_chunks.len();
        stats.ca_ms = t_ca.elapsed().as_secs_f64() * 1e3 - apply_s * 1e3;
        stats.apply_ms = apply_s * 1e3;

        // Chunks with nothing to do sleep.
        for &cp in &active {
            if !changed_chunks.contains(&cp) && !deferred.contains(&cp) {
                ctx.settle(cp);
            }
        }
        self.grounds.evict(tick, GROUND_MAX_AGE_TICKS);
        self.interface.evict(tick, GROUND_MAX_AGE_TICKS);

        self.last_liquid_voxels = stats.liquid_voxels;
        stats.interface = self.interface.stats();
        stats.pool_w = self.interface.pool_total_w();
        stats.in_flight_hu = self.interface.in_flight_hu();
        stats.conservation_violations = self.conservation_violations;
        stats.ground_scans = self.grounds.scans;
        stats.tick_ms = started.elapsed().as_secs_f64() * 1e3;
        let mut s = lock(&self.shared);
        s.stats = stats;
        if s.tick_ms.len() >= 20_000 {
            s.tick_ms.remove(0);
        }
        s.tick_ms.push(stats.tick_ms as f32);
    }

    fn invariants(&self, _world: &VoxelWorld) -> InvariantReport {
        let mut report = InvariantReport::ok();
        if self.conservation_violations > 0 {
            report.violations.push(format!(
                "{} chunk steps changed the total fill",
                self.conservation_violations
            ));
        }
        report
    }

    fn state_hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |x: u64| {
            h = (h.rotate_left(5) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95);
        };
        for (cell, a) in self.interface.accounts() {
            mix(cell.0 as u64);
            mix(cell.1 as u64);
            mix(a.pool_w);
            mix(a.take_outstanding_hu);
            mix(a.add_in_flight_hu);
        }
        let st = self.interface.stats();
        mix(st.fill_in);
        mix(st.fill_out);
        mix(st.faces as u64);
        h
    }

    fn summary(&self) -> Option<String> {
        let s = lock(&self.shared).stats;
        Some(format!(
            "fluid3d: {} chunks, {} liquid voxels, {} faces, pool {} W, ca {:.2} ms, apply {:.2} ms, interface {:.2} ms, violations {}",
            s.chunks,
            s.liquid_voxels,
            s.interface.faces,
            s.pool_w,
            s.ca_ms,
            s.apply_ms,
            s.interface_ms,
            s.conservation_violations
        ))
    }
}
