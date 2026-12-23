//! Typed events for cross-system reactions without direct dependencies.

use cw_core::coords::VoxelPos;
use cw_core::glam::IVec3;

/// An axis-aligned box of voxels, `min` inclusive and `max` exclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoxelBox {
    /// Smallest corner (inclusive).
    pub min: VoxelPos,
    /// Largest corner (exclusive).
    pub max: VoxelPos,
}

impl VoxelBox {
    /// A box from corners (inclusive min, exclusive max).
    pub fn new(min: VoxelPos, max: VoxelPos) -> Self {
        Self { min, max }
    }

    /// The box covering exactly one voxel.
    pub fn single(p: VoxelPos) -> Self {
        Self {
            min: p,
            max: VoxelPos(p.0 + IVec3::ONE),
        }
    }

    /// The smallest box containing both.
    pub fn union(self, other: Self) -> Self {
        Self {
            min: VoxelPos(self.min.0.min(other.min.0)),
            max: VoxelPos(self.max.0.max(other.max.0)),
        }
    }
}

/// Something that happened in the world that other subsystems may care about.
///
/// Events emitted during tick `t` (or by the application between ticks) are delivered, in
/// emission order, to every subsystem during tick `t + 1` through
/// [`SimContext::events`](crate::SimContext::events). Order is therefore a pure function of
/// subsystem registration order and their deterministic behaviour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimEvent {
    /// Solid or granular voxels in the region were removed (dug, detached, turned into
    /// particles). The box bounds the changed voxels; not all of them need to have changed.
    VoxelsRemoved {
        /// The affected region.
        region: VoxelBox,
    },
    /// Voxels were added or deposited in the region.
    VoxelsAdded {
        /// The affected region.
        region: VoxelBox,
    },
    /// A stream of loose granular material is poured from a point for a number of ticks (the
    /// player's pour tool or a script). Integer units keep the event `Eq`. Subsystems that do
    /// not handle granular matter ignore it.
    PourStream {
        /// Release point, x in millimetres.
        x_mm: i32,
        /// Release point, y (up) in millimetres.
        y_mm: i32,
        /// Release point, z in millimetres.
        z_mm: i32,
        /// Material to pour (must be granular).
        material: cw_core::ids::MaterialId,
        /// Mass flow in grams per second.
        rate_g_s: u32,
        /// Number of ticks the stream runs, starting with the tick that receives the event.
        duration_ticks: u16,
    },
    /// The player (or a script) digs a sphere out of a moving rigid body. Applied by the
    /// structural subsystem at the start of the next tick. Integer units keep the event `Eq`.
    DigBody {
        /// Id of the body (`cw_physics::BodyId`), as shown by the structural view.
        body: u32,
        /// Sphere centre in body-local space (origin at the body's pivot), x in millimetres.
        x_mm: i32,
        /// Sphere centre, y in millimetres.
        y_mm: i32,
        /// Sphere centre, z in millimetres.
        z_mm: i32,
        /// Sphere radius in millimetres.
        radius_mm: u32,
        /// Id under which the removed voxels are reported back (0: no report). The structural
        /// subsystem publishes them so the digger's inventory receives exactly that mass.
        request: u32,
    },
    /// A connected rigid cluster lost its support and was cut out of the world.
    ClusterDetached {
        /// Bounds of the cluster at the moment it was detached.
        region: VoxelBox,
        /// Number of voxels in the cluster.
        voxel_count: u32,
    },
    /// A detached cluster became a rigid body (emitted right after `ClusterDetached`). Render
    /// proxies map bodies to what they stood for through it (ADR 0009); no subsystem needs to
    /// know what the voxels were.
    BodyDetached {
        /// Id of the new body (`cw_physics::BodyId`).
        body: u32,
        /// The world cells the body's voxels came from (its bounds at detach time).
        source_cells: VoxelBox,
    },
    /// The body is an object, not debris: it is not written back into the voxel grid when it
    /// comes to rest (a felled log). Pieces of it split by a dig stay kept. The structural
    /// subsystem keeps a bounded number of such bodies; the oldest beyond it return to the grid.
    KeepBody {
        /// Id of the body.
        body: u32,
    },
    /// Takes a whole body out of the simulation (the player picks up a log) if its mass is at
    /// most `max_mass_g`. The voxels taken are reported under `request` so the taker receives
    /// exactly their mass.
    TakeBody {
        /// Id of the body.
        body: u32,
        /// Id of the report.
        request: u32,
        /// Heaviest body that may be taken, grams.
        max_mass_g: u32,
    },
}
