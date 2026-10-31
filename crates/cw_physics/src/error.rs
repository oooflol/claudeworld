//! Errors of the physics wrapper.

use thiserror::Error;

/// Why a body could not be created.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum PhysicsError {
    /// A body needs at least one voxel.
    #[error("a body needs at least one voxel")]
    EmptyBody,
    /// The cluster is larger than [`crate::MAX_BODY_VOXELS`] or its bounding box is too large.
    #[error("body too large: {voxels} voxels in a {dims:?} bounding box")]
    TooLarge {
        /// Voxel count.
        voxels: usize,
        /// Bounding box size in voxels.
        dims: [i32; 3],
    },
    /// A voxel's material is not in the registry.
    #[error("unknown material id {0}")]
    UnknownMaterial(u16),
}
