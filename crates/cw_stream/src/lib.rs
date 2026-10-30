//! Chunk streaming: keeps the chunks around the camera loaded in a `cw_voxel::VoxelWorld`.
//!
//! Chunks come from a `cw_persist::WorldSave` (edited chunks) or a `cw_voxel::ChunkSource`
//! (generated terrain), are produced on worker threads and inserted on the main thread within a
//! per-frame time budget. Chunks that fall out of range are unloaded; modified ones are stored
//! first. See [`Streamer`].

mod config;
mod streamer;
mod surface;

pub use config::{StreamConfig, TierRanges};
pub use streamer::{SaveStatus, StreamError, StreamStats, Streamer, UpdateReport};
pub use surface::{ColumnSurface, SurfaceQuery};
