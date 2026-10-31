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
    /// A connected rigid cluster lost its support and was cut out of the world.
    ClusterDetached {
        /// Bounds of the cluster at the moment it was detached.
        region: VoxelBox,
        /// Number of voxels in the cluster.
        voxel_count: u32,
    },
}
