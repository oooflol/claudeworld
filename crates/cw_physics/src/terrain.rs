//! Static colliders for the voxel terrain: one greedy-merged compound per chunk.

use crate::greedy::{CellBox, greedy_boxes};
use cw_core::consts::CHUNK_SIZE;
use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::{IVec3, UVec3};
use cw_voxel::{ChunkSlot, Voxel, VoxelWorld};

/// A cheap fingerprint of a chunk's content used to detect edits: changes whenever the chunk
/// changes (uniform value, or the chunk's edit version). `None` for an unloaded chunk.
pub fn chunk_signature(world: &VoxelWorld, chunk: ChunkPos) -> Option<u64> {
    match world.slot(chunk)? {
        ChunkSlot::Uniform(v) => Some(u64::from(v.raw()) | (1 << 62)),
        ChunkSlot::Mixed(c) => Some(c.version()),
    }
}

/// The collision boxes of one chunk, in chunk-local voxel cells: every voxel for which
/// `is_solid` holds, greedy-merged (labels ignored, so boxes may span materials).
pub fn chunk_boxes(
    world: &VoxelWorld,
    chunk: ChunkPos,
    is_solid: &dyn Fn(Voxel) -> bool,
) -> Vec<CellBox> {
    let Some(slot) = world.slot(chunk) else {
        return Vec::new();
    };
    if let Some(v) = slot.uniform_value() {
        return if is_solid(v) {
            vec![CellBox {
                min: IVec3::ZERO,
                max: IVec3::splat(CHUNK_SIZE),
                label: 1,
            }]
        } else {
            Vec::new()
        };
    }
    let origin = chunk.origin().0;
    let n = CHUNK_SIZE as usize;
    let mut labels = vec![0u16; n * n * n];
    let mut any = false;
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let p = origin + IVec3::new(x as i32, y as i32, z as i32);
                if is_solid(world.get(VoxelPos(p))) {
                    labels[x + n * (y + n * z)] = 1;
                    any = true;
                }
            }
        }
    }
    if !any {
        return Vec::new();
    }
    greedy_boxes(UVec3::splat(CHUNK_SIZE as u32), &labels)
}
