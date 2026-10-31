//! The scheduler: owns subsystems, the active set and the event queue, and runs ticks.

use crate::active::ActiveSet;
use crate::context::{InvariantReport, SimContext, Subsystem, SubsystemId};
use crate::events::SimEvent;
use cw_core::time::{SimTick, TICK_DT_S};
use cw_data::MaterialRegistry;
use cw_voxel::VoxelWorld;
use std::time::Instant;

/// Maximum number of subsystems (one bit each in the active set).
const MAX_SUBSYSTEMS: usize = 64;
/// Smoothing factor of the exponential moving average of per-subsystem tick times.
const AVERAGE_ALPHA: f64 = 0.1;

/// One step of a multiply-rotate mixer shared by the hashes of this crate.
#[inline]
pub(crate) fn mix(h: u64, x: u64) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    (h.rotate_left(5) ^ x).wrapping_mul(K)
}

/// FNV-1a 64-bit hash of a name (stable: it seeds RNG streams).
fn name_hash(name: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in name.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Timing of one subsystem, in milliseconds.
#[derive(Clone, Debug, Default)]
pub struct SubsystemStats {
    /// The subsystem's name.
    pub name: String,
    /// Duration of its most recent run.
    pub last_ms: f64,
    /// Exponential moving average over its runs.
    pub avg_ms: f64,
    /// Slowest run since the start.
    pub max_ms: f64,
}

/// Counters for the debug UI.
#[derive(Clone, Debug, Default)]
pub struct SimStats {
    /// Ticks executed since creation.
    pub ticks: u64,
    /// Wall time of the whole last tick (framework + subsystems).
    pub last_tick_ms: f64,
    /// Part of the last tick spent outside subsystems (wake log, snapshot, bookkeeping).
    pub last_overhead_ms: f64,
    /// Awake chunks during the last tick.
    pub active_chunks: usize,
    /// Events delivered during the last tick.
    pub events_in: usize,
    /// Events emitted during the last tick.
    pub events_out: usize,
    /// Per-subsystem timings in registration order.
    pub subsystems: Vec<SubsystemStats>,
}

struct Entry {
    subsystem: Box<dyn Subsystem>,
    id: SubsystemId,
    name_hash: u64,
    rate_divisor: u64,
}

/// The simulation scheduler. One per world; the application calls [`Sim::tick`] at
/// `TICK_RATE_HZ`.
pub struct Sim {
    world_seed: u64,
    tick: SimTick,
    entries: Vec<Entry>,
    active: ActiveSet,
    /// Events delivered during the tick being executed.
    inbox: Vec<SimEvent>,
    /// Events collected for the next tick.
    pending: Vec<SimEvent>,
    stats: SimStats,
}

impl Sim {
    /// A scheduler without subsystems. `world_seed` roots every random stream.
    pub fn new(world_seed: u64) -> Self {
        Self {
            world_seed,
            tick: SimTick::default(),
            entries: Vec::new(),
            active: ActiveSet::new(),
            inbox: Vec::new(),
            pending: Vec::new(),
            stats: SimStats::default(),
        }
    }

    /// Registers a subsystem. Subsystems run in registration order. It runs on every
    /// `rate_divisor`-th tick (1 = every tick; 0 is treated as 1).
    ///
    /// # Panics
    /// Panics (startup misconfiguration) when more than 64 subsystems are registered.
    #[allow(clippy::panic)]
    pub fn add_subsystem(
        &mut self,
        subsystem: Box<dyn Subsystem>,
        rate_divisor: u32,
    ) -> SubsystemId {
        assert!(
            self.entries.len() < MAX_SUBSYSTEMS,
            "at most {MAX_SUBSYSTEMS} subsystems"
        );
        let id = SubsystemId(self.entries.len() as u8);
        self.active.register(id);
        self.stats.subsystems.push(SubsystemStats {
            name: subsystem.name().to_owned(),
            ..SubsystemStats::default()
        });
        self.entries.push(Entry {
            name_hash: name_hash(subsystem.name()),
            subsystem,
            id,
            rate_divisor: u64::from(rate_divisor.max(1)),
        });
        id
    }

    /// The next tick to be executed.
    pub fn tick_index(&self) -> SimTick {
        self.tick
    }

    /// The root seed of the random streams.
    pub fn world_seed(&self) -> u64 {
        self.world_seed
    }

    /// The awake chunks (read-only).
    pub fn active(&self) -> &ActiveSet {
        &self.active
    }

    /// Statistics of the most recent tick.
    pub fn stats(&self) -> &SimStats {
        &self.stats
    }

    /// Queues an event for delivery during the next tick (used by the application for player
    /// edits and by tests).
    pub fn emit(&mut self, event: SimEvent) {
        self.pending.push(event);
    }

    /// Wakes a chunk and its 26 neighbours (the world's edit log does this automatically; this
    /// is for state changes that are not voxel edits).
    pub fn wake_around(&mut self, chunk: cw_core::coords::ChunkPos) {
        self.active.wake_around(chunk);
    }

    /// Executes one tick: drains the world's edit log into the active set, delivers the pending
    /// events and runs every due subsystem in registration order.
    pub fn tick(&mut self, world: &mut VoxelWorld, registry: &MaterialRegistry) {
        let start = Instant::now();

        for chunk in world.take_edited_chunks() {
            self.active.wake_around(chunk);
        }
        let mut chunks = self.active.sorted();
        chunks.retain(|&c| {
            let loaded = world.is_loaded(c);
            if !loaded {
                self.active.remove(c);
            }
            loaded
        });

        self.inbox = std::mem::take(&mut self.pending);
        let events_in = self.inbox.len();
        let mut subsystem_ms = 0.0;

        for entry in &mut self.entries {
            if !self.tick.0.is_multiple_of(entry.rate_divisor) {
                continue;
            }
            let t0 = Instant::now();
            let mut ctx = SimContext {
                world,
                registry,
                tick: self.tick,
                dt_s: TICK_DT_S * entry.rate_divisor as f64,
                world_seed: self.world_seed,
                subsystem: entry.id,
                name_hash: entry.name_hash,
                active_chunks: &chunks,
                active: &mut self.active,
                events_in: &self.inbox,
                events_out: &mut self.pending,
            };
            entry.subsystem.tick(&mut ctx);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            subsystem_ms += ms;
            if let Some(s) = self.stats.subsystems.get_mut(usize::from(entry.id.0)) {
                s.last_ms = ms;
                s.avg_ms = if s.avg_ms == 0.0 {
                    ms
                } else {
                    s.avg_ms + AVERAGE_ALPHA * (ms - s.avg_ms)
                };
                s.max_ms = s.max_ms.max(ms);
            }
        }

        self.tick = self.tick.next();
        let total_ms = start.elapsed().as_secs_f64() * 1e3;
        self.stats.ticks += 1;
        self.stats.last_tick_ms = total_ms;
        self.stats.last_overhead_ms = (total_ms - subsystem_ms).max(0.0);
        self.stats.active_chunks = chunks.len();
        self.stats.events_in = events_in;
        self.stats.events_out = self.pending.len();
    }

    /// Hash of the whole simulation state: voxel contents, tick counter, activity and every
    /// subsystem's own state, in registration order. Equal inputs give equal hashes regardless
    /// of thread count; used by determinism tests and printed by `cw_headless`.
    pub fn state_hash(&self, world: &VoxelWorld) -> u64 {
        let mut h = mix(world.content_hash(), self.tick.0);
        h = mix(h, self.active.hash());
        for e in &self.entries {
            h = mix(h, e.name_hash);
            h = mix(h, e.subsystem.state_hash());
        }
        h
    }

    /// The statistics lines of the subsystems that provide one (`Subsystem::summary`), with the
    /// subsystem name, in registration order.
    pub fn summaries(&self) -> Vec<(String, String)> {
        self.entries
            .iter()
            .filter_map(|e| Some((e.subsystem.name().to_owned(), e.subsystem.summary()?)))
            .collect()
    }

    /// Runs every subsystem's invariant check and returns the reports that found violations,
    /// with the subsystem name.
    pub fn check_invariants(&self, world: &VoxelWorld) -> Vec<(String, InvariantReport)> {
        self.entries
            .iter()
            .map(|e| (e.subsystem.name().to_owned(), e.subsystem.invariants(world)))
            .filter(|(_, r)| !r.is_ok())
            .collect()
    }
}
