//! The scheduler: owns subsystems, the active set and the event queue, and runs ticks.

use crate::active::ActiveSet;
use crate::context::{InvariantReport, SimContext, Subsystem, SubsystemId, WakePolicy};
use crate::events::SimEvent;
use cw_core::coords::ChunkPos;
use cw_core::time::{SimTick, TICK_DT_S};
use cw_data::MaterialRegistry;
use cw_voxel::{ChunkEdit, VoxelWorld};
use std::collections::BTreeMap;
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

/// Adds the wakes that one edit log entry causes to `pending` (bits of the subsystems to wake
/// per chunk), following each subsystem's [`WakePolicy`]. Returns the number of distinct chunks
/// woken. `source` is 0 for the application, else the subsystem index plus one.
fn wake_edit(
    pending: &mut BTreeMap<ChunkPos, u64>,
    entries: &[Entry],
    source: usize,
    chunk: ChunkPos,
    edit: &ChunkEdit,
) -> u64 {
    let mut touched: Vec<ChunkPos> = Vec::new();
    for entry in entries {
        let p = &entry.policy;
        let region = if p.on_value_changes {
            Some(edit.changed)
        } else {
            edit.material_changed
        };
        let Some(region) = region else {
            continue;
        };
        let own = usize::from(entry.id.0) + 1 == source;
        let reach = if own {
            p.own_reach_voxels
        } else {
            p.reach_voxels
        };
        if reach < 0 {
            continue;
        }
        for o in region.neighbour_offsets(reach) {
            let c = ChunkPos::new(chunk.0.x + o.x, chunk.0.y + o.y, chunk.0.z + o.z);
            *pending.entry(c).or_insert(0) |= 1 << entry.id.0;
            touched.push(c);
        }
    }
    touched.sort_unstable();
    touched.dedup();
    touched.len() as u64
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
    /// Sum of all runs in milliseconds (a true mean is `total_ms / runs`).
    pub total_ms: f64,
    /// Number of runs.
    pub runs: u64,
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
    /// Edit-log statistics per source: the application's own edits (name `external`) first,
    /// then one per subsystem in registration order.
    pub wake_sources: Vec<WakeSourceStats>,
}

/// Edit-log statistics of one source of voxel edits (a subsystem, or `external` for edits made
/// between ticks by the application), cumulative.
#[derive(Clone, Debug, Default)]
pub struct WakeSourceStats {
    /// The source's name.
    pub name: String,
    /// Chunk entries in the edit log (a chunk edited in several ticks counts once per tick).
    pub chunks: u64,
    /// Of those, chunks where a material changed (the rest only changed state/aux/temperature).
    pub material_chunks: u64,
    /// Chunks woken for at least one subsystem by those entries (summed per entry, so a chunk
    /// woken by several entries counts several times).
    pub wake_targets: u64,
    /// Chunks the subsystem woke directly (`SimContext::wake`; not edits).
    pub direct_wakes: u64,
}

struct Entry {
    subsystem: Box<dyn Subsystem>,
    id: SubsystemId,
    name_hash: u64,
    rate_divisor: u64,
    policy: WakePolicy,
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
    /// Edit log entries drained from the world since the last tick start, merged per chunk.
    pending_wakes: BTreeMap<ChunkPos, u64>,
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
            stats: SimStats {
                wake_sources: vec![WakeSourceStats {
                    name: "external".to_owned(),
                    ..WakeSourceStats::default()
                }],
                ..SimStats::default()
            },
            pending_wakes: BTreeMap::new(),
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
        self.stats.wake_sources.push(WakeSourceStats {
            name: subsystem.name().to_owned(),
            ..WakeSourceStats::default()
        });
        self.stats.subsystems.push(SubsystemStats {
            name: subsystem.name().to_owned(),
            ..SubsystemStats::default()
        });
        self.entries.push(Entry {
            name_hash: name_hash(subsystem.name()),
            policy: subsystem.wake_policy(),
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

        self.drain_edit_log(world, 0);
        for (chunk, mask) in std::mem::take(&mut self.pending_wakes) {
            self.active.wake_mask(chunk, mask);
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

        for index in 0..self.entries.len() {
            let entry = &mut self.entries[index];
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
            let id = entry.id;
            let source = usize::from(id.0) + 1;
            if let Some(st) = self.stats.wake_sources.get_mut(source) {
                st.direct_wakes = self.active.direct_wakes(id);
            }
            self.drain_edit_log(world, source);
            if let Some(s) = self.stats.subsystems.get_mut(usize::from(id.0)) {
                s.last_ms = ms;
                s.avg_ms = if s.avg_ms == 0.0 {
                    ms
                } else {
                    s.avg_ms + AVERAGE_ALPHA * (ms - s.avg_ms)
                };
                s.max_ms = s.max_ms.max(ms);
                s.total_ms += ms;
                s.runs += 1;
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

    /// Moves the world's edit log into the pending wakes, attributed to `source` (0 = the
    /// application, then subsystems in registration order).
    fn drain_edit_log(&mut self, world: &mut VoxelWorld, source: usize) {
        let log = world.take_edit_log();
        if log.is_empty() {
            return;
        }
        let mut stats = self.stats.wake_sources.get_mut(source);
        for (chunk, edit) in log {
            let targets = wake_edit(&mut self.pending_wakes, &self.entries, source, chunk, &edit);
            if let Some(st) = stats.as_deref_mut() {
                st.chunks += 1;
                st.material_chunks += u64::from(edit.material_changed.is_some());
                st.wake_targets += targets;
            }
        }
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
