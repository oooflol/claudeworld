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

    /// Generates the chunks `(cx, y, cz)` for every `y` in `ys` (given top to bottom or in any
    /// order), calling `sink(pos, chunk)` for each as soon as it is ready. Must give exactly the
    /// chunks [`generate_chunk`](Self::generate_chunk) gives; sources override it to share the
    /// per-column work between the chunks of a column.
    fn generate_column_chunks(
        &self,
        cx: i32,
        cz: i32,
        ys: &[i32],
        sink: &mut dyn FnMut(ChunkPos, Option<Chunk>),
    ) {
        for &y in ys {
            let pos = ChunkPos::new(cx, y, cz);
            sink(pos, self.generate_chunk(pos));
        }
    }
}
