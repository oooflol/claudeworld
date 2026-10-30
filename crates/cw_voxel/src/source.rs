//! Chunk sources: where the initial contents of a chunk come from.

use crate::chunk::Chunk;
use cw_core::coords::ChunkPos;

/// Produces the initial contents of any chunk. Must be deterministic and thread-safe.
///
/// Implementations are pure functions of the chunk position (and whatever immutable state they
/// hold, for example a world plan): generating the same chunk twice, in any order and from any
/// thread, yields identical voxels.
pub trait ChunkSource: Send + Sync {
    /// Generates the chunk at `pos`. `None` means all air (no allocation).
    fn generate_chunk(&self, pos: ChunkPos) -> Option<Chunk>;
}
