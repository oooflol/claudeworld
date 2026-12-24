//! [`DirtyQueue`]: chunks waiting to be meshed, nearest to the camera first, without sorting the
//! whole backlog every frame.
//!
//! Keys are `(distance bucket, chunk)` in a `BTreeSet`, with a `chunk -> (bucket, flags)` index.
//! Buckets are [`BUCKET_M`] wide, so popping is nearest-first to within one bucket (ties in chunk
//! order: deterministic). The distance is the 3D one ([`chunk_distance_3d_m`]): the ground around
//! the camera comes before the rock deep under it (the level of detail uses the horizontal one). The buckets are recomputed only when the camera crossed a bucket-sized
//! cell since they were last computed, and then in slices ([`DirtyQueue::rebucket_some`]) so a
//! large backlog never costs one frame `O(D log D)`.

use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::ChunkPos;
use cw_core::glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound;

/// Width of a distance bucket in metres.
pub const BUCKET_M: f64 = 8.0;
/// The chunk's voxels (or a neighbour's) changed: mesh it.
pub const DIRTY_DATA: u8 = 1;
/// The camera moved: mesh it if its level of detail changed.
pub const DIRTY_LOD: u8 = 2;

/// Centre of chunk `pos` in world metres.
fn chunk_centre_m(pos: ChunkPos) -> DVec3 {
    let chunk_m = f64::from(CHUNK_SIZE as f32 * VOXEL_SIZE_M);
    (pos.0.as_dvec3() + DVec3::splat(0.5)) * chunk_m
}

/// Horizontal distance from `cam` to the centre of chunk `pos` in metres (what the level of
/// detail is chosen by).
pub fn chunk_distance_m(pos: ChunkPos, cam: DVec3) -> f64 {
    let c = chunk_centre_m(pos);
    ((c.x - cam.x).powi(2) + (c.z - cam.z).powi(2)).sqrt()
}

/// Distance from `cam` to the centre of chunk `pos` in metres (what the queue is ordered by).
pub fn chunk_distance_3d_m(pos: ChunkPos, cam: DVec3) -> f64 {
    chunk_centre_m(pos).distance(cam)
}

/// Chunks waiting to be meshed with their [`DIRTY_DATA`] / [`DIRTY_LOD`] flags.
#[derive(Debug, Default)]
pub struct DirtyQueue {
    order: BTreeSet<(u32, ChunkPos)>,
    index: BTreeMap<ChunkPos, (u32, u8)>,
    /// Camera the buckets are computed for.
    cam: DVec3,
    /// Bucket-sized camera cell of the last full re-bucket.
    cell: Option<(i64, i64, i64)>,
    /// A re-bucket in progress: the next chunk to recompute (`None`: none in progress).
    rebucket_cursor: Option<ChunkPos>,
}

impl DirtyQueue {
    /// Chunks waiting.
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// The waiting chunks in chunk order.
    pub fn positions(&self) -> impl Iterator<Item = ChunkPos> + '_ {
        self.index.keys().copied()
    }

    /// Whether nothing waits.
    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// The flags of `pos` if it waits.
    #[cfg(test)]
    pub fn flags(&self, pos: ChunkPos) -> Option<u8> {
        self.index.get(&pos).map(|&(_, f)| f)
    }

    fn bucket(&self, pos: ChunkPos) -> u32 {
        (chunk_distance_3d_m(pos, self.cam) / BUCKET_M) as u32
    }

    /// Queues `pos` (or adds `flags` to its flags).
    pub fn insert(&mut self, pos: ChunkPos, flags: u8) {
        if let Some(e) = self.index.get_mut(&pos) {
            e.1 |= flags;
            return;
        }
        let b = self.bucket(pos);
        self.index.insert(pos, (b, flags));
        self.order.insert((b, pos));
    }

    /// Takes `pos` out of the queue; returns its flags.
    pub fn remove(&mut self, pos: ChunkPos) -> Option<u8> {
        let (b, f) = self.index.remove(&pos)?;
        self.order.remove(&(b, pos));
        Some(f)
    }

    /// The nearest waiting chunk (to within a bucket) and its flags.
    pub fn pop_nearest(&mut self) -> Option<(ChunkPos, u8)> {
        let (_, pos) = self.order.pop_first()?;
        let (_, f) = self.index.remove(&pos)?;
        Some((pos, f))
    }

    /// Moves the camera. Starts a re-bucket when it left the bucket-sized cell of the last one
    /// (the buckets are then up to a bucket off until [`DirtyQueue::rebucket_some`] is done).
    pub fn set_camera(&mut self, cam: DVec3) {
        self.cam = cam;
        let cell = (
            (cam.x / BUCKET_M).floor() as i64,
            (cam.y / BUCKET_M).floor() as i64,
            (cam.z / BUCKET_M).floor() as i64,
        );
        if self.cell != Some(cell) {
            self.cell = Some(cell);
            if !self.index.is_empty() {
                // A re-bucket in progress restarts from the first chunk with the new camera.
                self.rebucket_cursor = self.index.keys().next().copied();
            }
        }
    }

    /// Whether a re-bucket is in progress.
    pub fn rebucketing(&self) -> bool {
        self.rebucket_cursor.is_some()
    }

    /// Recomputes the buckets of up to `max` chunks of a re-bucket in progress (in chunk order);
    /// returns how many it did.
    pub fn rebucket_some(&mut self, max: usize) -> usize {
        let Some(from) = self.rebucket_cursor else {
            return 0;
        };
        let keys: Vec<ChunkPos> = self
            .index
            .range((Bound::Included(from), Bound::Unbounded))
            .take(max + 1)
            .map(|(&p, _)| p)
            .collect();
        let done = keys.len().min(max);
        for &pos in &keys[..done] {
            let b = self.bucket(pos);
            if let Some(e) = self.index.get_mut(&pos)
                && e.0 != b
            {
                self.order.remove(&(e.0, pos));
                e.0 = b;
                self.order.insert((b, pos));
            }
        }
        self.rebucket_cursor = keys.get(max).copied();
        done
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::glam::IVec3;

    /// Deterministic pseudo-random chunk positions.
    fn positions(n: usize, seed: u32) -> Vec<ChunkPos> {
        let mut h = seed.wrapping_mul(2_654_435_761) | 1;
        (0..n)
            .map(|_| {
                let mut next = || {
                    h ^= h << 13;
                    h ^= h >> 17;
                    h ^= h << 5;
                    (h % 400) as i32 - 200
                };
                ChunkPos(IVec3::new(next(), next() % 8, next()))
            })
            .collect()
    }

    /// Against the old full sort: popping everything yields the chunks in bucket order, and each
    /// chunk's bucket is that of its exact distance (after the camera moved and re-bucketing).
    #[test]
    fn pops_nearest_first_like_the_full_sort() {
        for seed in 1..20 {
            let mut q = DirtyQueue::default();
            q.set_camera(DVec3::new(3.0, 0.0, -7.0));
            let pos = positions(2000, seed);
            for &p in &pos {
                q.insert(p, DIRTY_DATA);
            }
            let cam = DVec3::new(41.0 + seed as f64, 9.0, 17.0);
            q.set_camera(cam);
            while q.rebucketing() {
                q.rebucket_some(97);
            }
            let mut want: Vec<(u32, ChunkPos)> = pos
                .iter()
                .map(|&p| ((chunk_distance_3d_m(p, cam) / BUCKET_M) as u32, p))
                .collect();
            want.sort();
            want.dedup();
            let mut got = Vec::new();
            while let Some((p, f)) = q.pop_nearest() {
                assert_eq!(f, DIRTY_DATA);
                got.push(((chunk_distance_3d_m(p, cam) / BUCKET_M) as u32, p));
            }
            assert_eq!(got, want, "seed {seed}");
        }
    }

    #[test]
    fn flags_merge_and_remove_takes_the_entry_out() {
        let mut q = DirtyQueue::default();
        let p = ChunkPos(IVec3::new(1, 2, 3));
        q.insert(p, DIRTY_LOD);
        q.insert(p, DIRTY_DATA);
        assert_eq!(q.len(), 1);
        assert_eq!(q.flags(p), Some(DIRTY_LOD | DIRTY_DATA));
        assert_eq!(q.remove(p), Some(DIRTY_LOD | DIRTY_DATA));
        assert!(q.is_empty() && q.pop_nearest().is_none());
    }

    #[test]
    fn small_camera_moves_do_not_rebucket() {
        let mut q = DirtyQueue::default();
        q.set_camera(DVec3::new(1.0, 0.0, 1.0));
        q.insert(ChunkPos(IVec3::new(5, 0, 5)), DIRTY_DATA);
        q.set_camera(DVec3::new(6.0, 7.0, 6.0));
        assert!(!q.rebucketing());
        q.set_camera(DVec3::new(6.0, 9.0, 6.0));
        assert!(q.rebucketing());
    }
}
