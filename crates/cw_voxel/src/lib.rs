//! Sparse voxel storage for Claudeworld: packed [`Voxel`]s, adaptive [`Brick`]s (8^3), [`Chunk`]s
//! (4^3 bricks), the [`VoxelWorld`] with edits and per-brick dirty tracking, and [`raycast`].
//!
//! Depends only on `cw_core`. No GPU code and no knowledge of material properties.

pub mod brick;
pub mod chunk;
pub mod raycast;
pub mod read;
pub mod source;
pub mod voxel;
pub mod world;

pub use brick::{Brick, BrickArray, PALETTE_CAPACITY, PaletteBrick};
pub use chunk::Chunk;
pub use raycast::{RayHit, raycast, raycast_with};
pub use read::VoxelRead;
pub use source::ChunkSource;
pub use voxel::{BURNING_STATE_BIT, PLACED_STATE_BIT, Voxel};
pub use world::{
    BrickRef, ChunkDelta, ChunkEdit, ChunkSlot, EditBox, UnloadedPolicy, VoxelBounds, VoxelWorld,
    WorldStats,
};
