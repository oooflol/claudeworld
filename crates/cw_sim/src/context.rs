//! The [`Subsystem`] trait and the per-tick [`SimContext`] handed to it.

use crate::active::ActiveSet;
use crate::events::SimEvent;
use cw_core::coords::ChunkPos;
use cw_core::rng::{Pcg32, derive_seed};
use cw_core::time::SimTick;
use cw_data::MaterialRegistry;
use cw_voxel::VoxelWorld;

/// Index of a registered subsystem (registration order, at most 64).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SubsystemId(pub u8);

/// How voxel edits wake chunks for one subsystem (see [`Subsystem::wake_policy`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WakePolicy {
    /// How far (in voxels) across a chunk border the subsystem's work on a chunk depends on
    /// voxels of its neighbours. An edit wakes the neighbouring chunks that lie within this
    /// distance of an edited voxel: 0 wakes only the edited chunk, `CHUNK_SIZE` (32) or more
    /// wakes all 26 neighbours of an edit at any position. A negative reach wakes nothing (not even
    /// the edited chunk): the subsystem finds its work from the chunks other subsystems keep awake.
    pub reach_voxels: i32,
    /// Same, for edits made by the subsystem itself. A subsystem whose edits can only influence
    /// its own decisions nearby (matter moving downhill, say) may declare less than for edits
    /// of other subsystems and of the player.
    pub own_reach_voxels: i32,
    /// Whether edits that leave the material unchanged (only state, aux or temperature bits)
    /// wake the subsystem. When `false`, such edits wake nothing for it.
    pub on_value_changes: bool,
}

impl WakePolicy {
    /// The conservative default: every edit wakes the chunk and all 26 neighbours.
    pub const ALL: WakePolicy = WakePolicy {
        reach_voxels: cw_core::consts::CHUNK_SIZE,
        own_reach_voxels: cw_core::consts::CHUNK_SIZE,
        on_value_changes: true,
    };
}

/// What a subsystem found wrong when checking its conservation and consistency rules.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InvariantReport {
    /// Human-readable descriptions of every violated invariant; empty when all hold.
    pub violations: Vec<String>,
}

impl InvariantReport {
    /// A report without violations.
    pub fn ok() -> Self {
        Self::default()
    }

    /// Whether every invariant holds.
    pub fn is_ok(&self) -> bool {
        self.violations.is_empty()
    }
}

/// One simulation system (granular matter, structural integrity, ...). Subsystems read material
/// properties from the registry and never match on specific materials.
pub trait Subsystem {
    /// Stable snake_case name. Seeds the RNG streams and keys the debug timings, so it must
    /// not change between versions.
    fn name(&self) -> &str;

    /// Advances the subsystem by one of its ticks (`ctx.dt_s` seconds).
    fn tick(&mut self, ctx: &mut SimContext<'_>);

    /// Which edits wake chunks for this subsystem. Default: [`WakePolicy::ALL`]. Read once, when
    /// the subsystem is registered.
    fn wake_policy(&self) -> WakePolicy {
        WakePolicy::ALL
    }

    /// Checks conservation and consistency (mass per material, no lost particles, ...).
    /// Called by tests and the debug UI, never on the hot path.
    fn invariants(&self, _world: &VoxelWorld) -> InvariantReport {
        InvariantReport::ok()
    }

    /// Hash of the subsystem's own state (particles, bodies, wake counters...) for determinism
    /// tests. Voxel contents are hashed by the framework. Default: stateless.
    fn state_hash(&self) -> u64 {
        0
    }

    /// A short human-readable statistics line (counters, cumulative timings) printed by
    /// `cw_headless` after a run. Default: none.
    fn summary(&self) -> Option<String> {
        None
    }
}

/// Everything a subsystem may use during one tick.
pub struct SimContext<'a> {
    /// The world. Edit it through its edit APIs only (see the crate docs on unloaded chunks).
    pub world: &'a mut VoxelWorld,
    /// Material properties.
    pub registry: &'a MaterialRegistry,
    /// The tick being executed.
    pub tick: SimTick,
    /// Simulated seconds this call covers: one tick times the subsystem's
    /// rate divisor (a subsystem that runs every 4th tick gets `4 / TICK_RATE_HZ`).
    pub dt_s: f64,
    pub(crate) world_seed: u64,
    pub(crate) subsystem: SubsystemId,
    pub(crate) name_hash: u64,
    pub(crate) active_chunks: &'a [ChunkPos],
    pub(crate) active: &'a mut ActiveSet,
    pub(crate) events_in: &'a [SimEvent],
    pub(crate) events_out: &'a mut Vec<SimEvent>,
}

impl SimContext<'_> {
    /// This subsystem's id.
    pub fn subsystem(&self) -> SubsystemId {
        self.subsystem
    }

    /// The awake chunks at the start of the tick, loaded ones only, in ascending order. This is
    /// a snapshot: waking and settling during the tick do not change it.
    pub fn active_chunks(&self) -> &[ChunkPos] {
        self.active_chunks
    }

    /// The chunks that were woken for *this* subsystem and that it has not settled yet (a subset
    /// of [`SimContext::active_chunks`], plus chunks woken during this tick by earlier
    /// subsystems): edits its wake policy asks for and direct wakes. A subsystem whose policy only
    /// asks for the changes it cares about can restrict its work to these.
    pub fn pending_chunks(&self) -> Vec<ChunkPos> {
        self.active.pending_for(self.subsystem)
    }

    /// Reports that this subsystem has nothing left to do in `chunk` (it sleeps once all
    /// subsystems settled it, until an edit wakes it again).
    pub fn settle(&mut self, chunk: ChunkPos) {
        self.active.settle(self.subsystem, chunk);
    }

    /// Wakes `chunk` for every subsystem (takes effect from the next tick).
    pub fn wake(&mut self, chunk: ChunkPos) {
        self.active.wake_from(self.subsystem, chunk);
    }

    /// The events emitted during the previous tick and by the application since, in order.
    pub fn events(&self) -> &[SimEvent] {
        self.events_in
    }

    /// Emits an event, delivered to all subsystems during the next tick.
    pub fn emit(&mut self, event: SimEvent) {
        self.events_out.push(event);
    }

    /// A deterministic random stream for this subsystem, this tick and the given key parts
    /// (for example a particle id). Same world seed, subsystem name, tick and parts always give
    /// the same sequence, regardless of thread scheduling.
    pub fn rng(&self, parts: &[u64]) -> Pcg32 {
        let mut all = Vec::with_capacity(parts.len() + 2);
        all.push(self.name_hash);
        all.push(self.tick.0);
        all.extend_from_slice(parts);
        Pcg32::from_seed(derive_seed(self.world_seed, &all))
    }

    /// The random stream of one chunk for this subsystem and tick.
    pub fn chunk_rng(&self, chunk: ChunkPos) -> Pcg32 {
        self.rng(&[
            u64::from(chunk.0.x as u32),
            u64::from(chunk.0.y as u32),
            u64::from(chunk.0.z as u32),
        ])
    }
}
