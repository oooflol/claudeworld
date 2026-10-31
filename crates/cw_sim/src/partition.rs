//! Checkerboard partitioning of chunks for parallel passes.

use cw_core::coords::ChunkPos;

/// How far (in voxels) beyond its own chunk a task may read or write while tasks of the same
/// checkerboard phase run in parallel. Two chunks of one phase are at least one whole chunk
/// (32 voxels) apart, so reaches of up to 15 voxels from each side can never overlap.
pub const CHECKERBOARD_MAX_REACH_VOXELS: i32 = 15;

/// Splits `chunks` into 8 phases by coordinate parity (`x & 1`, `y & 1`, `z & 1`). Chunks of
/// one phase never touch each other, so a phase can run in parallel with every chunk writing
/// within [`CHECKERBOARD_MAX_REACH_VOXELS`] of itself. Phases are processed one after the
/// other in index order. The relative order of the input is kept inside each phase.
pub fn checkerboard_phases(chunks: &[ChunkPos]) -> [Vec<ChunkPos>; 8] {
    let mut phases: [Vec<ChunkPos>; 8] = Default::default();
    for &c in chunks {
        let i = ((c.0.x & 1) | ((c.0.y & 1) << 1) | ((c.0.z & 1) << 2)) as usize;
        phases[i].push(c);
    }
    phases
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_phase_chunks_are_never_adjacent() {
        let mut chunks = Vec::new();
        for x in -3..3 {
            for y in -2..2 {
                for z in -3..3 {
                    chunks.push(ChunkPos::new(x, y, z));
                }
            }
        }
        let phases = checkerboard_phases(&chunks);
        assert_eq!(phases.iter().map(Vec::len).sum::<usize>(), chunks.len());
        for phase in &phases {
            for a in phase {
                for b in phase {
                    if a != b {
                        let d = (a.0 - b.0).abs().max_element();
                        assert!(d >= 2, "{a:?} {b:?}");
                    }
                }
            }
        }
    }
}
