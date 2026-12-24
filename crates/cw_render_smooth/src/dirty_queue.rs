//! [`DirtyQueue`]: chunks waiting to be meshed, the ones the player is about to see first,
//! without sorting the whole backlog every frame.
//!
//! Keys are `(priority bucket, chunk)` in a `BTreeSet`, with a `chunk -> (bucket, flags)` index.
//! The priority ([`priority_m`]) is the 3D distance from the camera (the ground around the camera
//! comes before the rock deep under it; the level of detail uses the horizontal one), except that
//! beyond [`NEAR_RADIUS_M`] a chunk in the view cone counts only [`IN_VIEW_SCALE`] of the distance
//! past that radius: what the camera looks at fills in before what lies behind it, and the ground
//! under the player's feet comes first whatever the camera looks at. Buckets are [`BUCKET_M`] of
//! priority wide, so popping is in priority order to within one bucket (ties in chunk order:
//! deterministic). They are recomputed only when the camera crossed a bucket-sized cell or turned
//! by more than about 23 degrees ([`REBUCKET_TURN_COS`]) since they were last computed, and then
//! in slices ([`DirtyQueue::rebucket_some`]) so a large backlog never costs one frame `O(D log D)`.

use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::ChunkPos;
use cw_core::glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound;

/// Width of a priority bucket in metres.
pub const BUCKET_M: f64 = 8.0;
/// Chunks closer than this to the camera (3D, centre) come first whatever it looks at, m.
pub const NEAR_RADIUS_M: f64 = 12.0;
/// Share of the distance beyond [`NEAR_RADIUS_M`] that counts for a chunk in the view cone.
pub const IN_VIEW_SCALE: f64 = 0.3;
/// Half angle of the view cone, radians (60 degrees: the corners of a 16:9 view at the default
/// field of view, plus a margin for turning).
pub const VIEW_CONE_HALF_ANGLE_RAD: f64 = std::f64::consts::FRAC_PI_3;
/// The buckets are recomputed when the view direction turned this far since (cosine; about
/// 23 degrees).
pub const REBUCKET_TURN_COS: f64 = 0.92;
/// Radius of the sphere around a chunk (half its diagonal), m.
const CHUNK_RADIUS_M: f64 = 0.5 * 1.732_050_807_568_877_2 * CHUNK_SIZE as f64 * VOXEL_SIZE_M as f64;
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

/// Distance from `cam` to the centre of chunk `pos` in metres.
#[cfg(test)]
pub fn chunk_distance_3d_m(pos: ChunkPos, cam: DVec3) -> f64 {
    chunk_centre_m(pos).distance(cam)
}

/// Whether a sphere of `radius_m` at `offset` from the camera reaches into the view cone around
/// the unit vector `forward`.
fn in_view(offset: DVec3, distance_m: f64, forward: DVec3, radius_m: f64) -> bool {
    if distance_m <= radius_m {
        return true;
    }
    let cos = (offset.dot(forward) / distance_m).clamp(-1.0, 1.0);
    cos.acos() <= VIEW_CONE_HALF_ANGLE_RAD + (radius_m / distance_m).asin()
}

/// Priority of a sphere of `radius_m` around `centre` in metres (lower first): the distance from
/// `cam`, with the part beyond [`NEAR_RADIUS_M`] scaled by [`IN_VIEW_SCALE`] if the sphere reaches
/// into the view cone around `forward` (unit; `None`: no view yet, plain distance).
pub fn priority_m(centre: DVec3, radius_m: f64, cam: DVec3, forward: Option<DVec3>) -> f64 {
    let offset = centre - cam;
    let d = offset.length();
    match forward {
        Some(f) if d > NEAR_RADIUS_M && in_view(offset, d, f, radius_m) => {
            NEAR_RADIUS_M + (d - NEAR_RADIUS_M) * IN_VIEW_SCALE
        }
        _ => d,
    }
}

/// Priority of chunk `pos` (see [`priority_m`]).
pub fn chunk_priority_m(pos: ChunkPos, cam: DVec3, forward: Option<DVec3>) -> f64 {
    priority_m(chunk_centre_m(pos), CHUNK_RADIUS_M, cam, forward)
}

/// Chunks waiting to be meshed with their [`DIRTY_DATA`] / [`DIRTY_LOD`] flags.
#[derive(Debug, Default)]
pub struct DirtyQueue {
    order: BTreeSet<(u32, ChunkPos)>,
    index: BTreeMap<ChunkPos, (u32, u8)>,
    /// Camera the buckets are computed for, and its view direction (unit).
    cam: DVec3,
    forward: Option<DVec3>,
    /// Bucket-sized camera cell and view direction of the last full re-bucket.
    cell: Option<(i64, i64, i64)>,
    cell_forward: Option<DVec3>,
    /// A re-bucket in progress: the next chunk to recompute (`None`: none in progress).
    rebucket_cursor: Option<ChunkPos>,
}

impl DirtyQueue {
    /// Chunks waiting.
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// Whether `pos` waits.
    pub fn contains(&self, pos: ChunkPos) -> bool {
        self.index.contains_key(&pos)
    }

    /// The waiting chunks in chunk order.
    pub fn positions(&self) -> impl Iterator<Item = ChunkPos> + '_ {
        self.index.keys().copied()
    }

    /// Whether nothing waits.
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// The flags of `pos` if it waits.
    #[cfg(test)]
    pub fn flags(&self, pos: ChunkPos) -> Option<u8> {
        self.index.get(&pos).map(|&(_, f)| f)
    }

    fn bucket(&self, pos: ChunkPos) -> u32 {
        (chunk_priority_m(pos, self.cam, self.forward) / BUCKET_M) as u32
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

    /// The first waiting chunk by priority (to within a bucket) and its flags.
    pub fn pop_nearest(&mut self) -> Option<(ChunkPos, u8)> {
        let (_, pos) = self.order.pop_first()?;
        let (_, f) = self.index.remove(&pos)?;
        Some((pos, f))
    }

    /// Moves the camera (`forward`: its unit view direction, `None` before the first view).
    /// Starts a re-bucket when it left the bucket-sized cell of the last one or turned by more
    /// than [`REBUCKET_TURN_COS`] (the buckets are then up to a bucket off until
    /// [`DirtyQueue::rebucket_some`] is done).
    pub fn set_camera(&mut self, cam: DVec3, forward: Option<DVec3>) {
        self.cam = cam;
        self.forward = forward;
        let cell = (
            (cam.x / BUCKET_M).floor() as i64,
            (cam.y / BUCKET_M).floor() as i64,
            (cam.z / BUCKET_M).floor() as i64,
        );
        let turned = match (self.cell_forward, forward) {
            (Some(a), Some(b)) => a.dot(b) < REBUCKET_TURN_COS,
            (a, b) => a.is_some() != b.is_some(),
        };
        if self.cell != Some(cell) || turned {
            self.cell = Some(cell);
            self.cell_forward = forward;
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
            q.set_camera(DVec3::new(3.0, 0.0, -7.0), None);
            let pos = positions(2000, seed);
            for &p in &pos {
                q.insert(p, DIRTY_DATA);
            }
            let cam = DVec3::new(41.0 + seed as f64, 9.0, 17.0);
            q.set_camera(cam, None);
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
        q.set_camera(DVec3::new(1.0, 0.0, 1.0), None);
        q.insert(ChunkPos(IVec3::new(5, 0, 5)), DIRTY_DATA);
        q.set_camera(DVec3::new(6.0, 7.0, 6.0), None);
        assert!(!q.rebucketing());
        q.set_camera(DVec3::new(6.0, 9.0, 6.0), None);
        assert!(q.rebucketing());
    }

    /// Chunk whose centre lies `d` metres from the origin along `dir` (rounded to a chunk).
    fn at(dir: DVec3, d: f64) -> ChunkPos {
        let chunk_m = f64::from(CHUNK_SIZE as f32 * VOXEL_SIZE_M);
        ChunkPos(
            (dir.normalize() * d / chunk_m - DVec3::splat(0.5))
                .round()
                .as_ivec3(),
        )
    }

    fn drain(q: &mut DirtyQueue) -> Vec<ChunkPos> {
        std::iter::from_fn(|| q.pop_nearest().map(|(p, _)| p)).collect()
    }

    #[test]
    fn what_the_camera_looks_at_comes_before_what_lies_behind() {
        let mut q = DirtyQueue::default();
        q.set_camera(DVec3::ZERO, Some(DVec3::X));
        let ahead = at(DVec3::X, 45.0);
        let ahead_far = at(DVec3::new(1.0, 0.0, 0.3), 60.0);
        let behind_closer = at(-DVec3::X, 33.0);
        let behind = at(DVec3::new(-1.0, 0.0, 0.2), 45.0);
        let side = at(DVec3::Z, 45.0);
        for p in [behind, side, behind_closer, ahead_far, ahead] {
            q.insert(p, DIRTY_DATA);
        }
        // 60 m ahead beats 33 m behind; behind and to the side tie and go in chunk order.
        let order = drain(&mut q);
        assert_eq!(order, vec![ahead, ahead_far, behind_closer, behind, side]);
    }

    #[test]
    fn the_ground_under_the_feet_comes_first_whatever_the_camera_looks_at() {
        let feet = ChunkPos::new(0, -2, 0);
        let mut ahead: Vec<ChunkPos> = (4..30).map(|d| at(DVec3::Y, f64::from(d) * 3.2)).collect();
        ahead.dedup();
        for forward in [DVec3::Y, -DVec3::Y, DVec3::X, DVec3::new(0.0, 0.6, 0.8)] {
            let mut q = DirtyQueue::default();
            q.set_camera(DVec3::new(1.6, 0.0, 1.6), Some(forward));
            for &p in &ahead {
                q.insert(p, DIRTY_DATA);
            }
            q.insert(feet, DIRTY_DATA);
            assert_eq!(q.pop_nearest(), Some((feet, DIRTY_DATA)), "{forward:?}");
            // In view or not, nearer chunks of the same column never fall behind farther ones.
            let rest = drain(&mut q);
            assert_eq!(rest, ahead, "{forward:?}");
        }
    }

    #[test]
    fn turning_the_camera_rebuckets_and_ties_stay_in_chunk_order() {
        let mut q = DirtyQueue::default();
        q.set_camera(DVec3::ZERO, Some(DVec3::X));
        let positions = positions(500, 3);
        for &p in &positions {
            q.insert(p, DIRTY_DATA);
        }
        // A small turn keeps the buckets, a large one recomputes them (sliced).
        q.set_camera(DVec3::ZERO, Some(DVec3::new(1.0, 0.0, 0.2).normalize()));
        assert!(!q.rebucketing());
        let turned = DVec3::new(0.0, -0.3, 1.0).normalize();
        q.set_camera(DVec3::ZERO, Some(turned));
        assert!(q.rebucketing());
        while q.rebucketing() {
            q.rebucket_some(37);
        }
        let mut want: Vec<(u32, ChunkPos)> = positions
            .iter()
            .map(|&p| {
                (
                    (chunk_priority_m(p, DVec3::ZERO, Some(turned)) / BUCKET_M) as u32,
                    p,
                )
            })
            .collect();
        want.sort();
        want.dedup();
        let want: Vec<ChunkPos> = want.into_iter().map(|(_, p)| p).collect();
        assert_eq!(drain(&mut q), want);
        // The same inserts in another order pop identically.
        let mut q2 = DirtyQueue::default();
        q2.set_camera(DVec3::ZERO, Some(turned));
        for &p in positions.iter().rev() {
            q2.insert(p, DIRTY_DATA);
        }
        assert_eq!(drain(&mut q2), want);
    }
}
