//! Voxel raycasting (Amanatides-Woo DDA with empty-brick skipping).

use crate::brick::Brick;
use crate::voxel::Voxel;
use crate::world::{UnloadedPolicy, VoxelWorld};
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::coords::{BrickPos, VoxelPos};
use cw_core::glam::{DVec3, IVec3, Vec3};

/// Result of a successful [`raycast`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit {
    /// The voxel that satisfied the hit predicate.
    pub voxel: VoxelPos,
    /// Outward normal of the face the ray entered through (each component in `-1..=1`, exactly
    /// one non-zero). [`IVec3::ZERO`] if the ray started inside the hit voxel.
    pub normal: IVec3,
    /// Distance from the origin to the entry point on that face, in metres (0 if the ray
    /// started inside the hit voxel).
    pub distance_m: f32,
    /// The voxel the ray was in just before the hit (`voxel + normal`), i.e. where a block would
    /// be placed. Equal to `voxel` if the ray started inside it.
    pub previous: VoxelPos,
}

/// Casts a ray through the world and returns the first voxel for which `is_hit` is true.
///
/// `origin` is in metres, `dir` need not be normalised (a zero or non-finite direction yields
/// `None`). The ray covers distances `0..=max_dist_m`. Voxels outside the world bounds read as
/// air, so a predicate that matches air will hit there. Uniform bricks whose value does not
/// satisfy `is_hit` are crossed without per-voxel lookups.
pub fn raycast(
    world: &VoxelWorld,
    origin: Vec3,
    dir: Vec3,
    max_dist_m: f32,
    is_hit: impl Fn(Voxel) -> bool,
) -> Option<RayHit> {
    raycast_with(world, origin, dir, max_dist_m, is_hit, UnloadedPolicy::Air)
}

/// [`raycast`] with an explicit policy for chunks that are not loaded: with
/// [`UnloadedPolicy::Hit`] the ray stops at the first in-bounds voxel of an unloaded chunk
/// (the returned [`RayHit::voxel`] is that voxel), so nothing can be dug or placed through
/// terrain that has not been streamed in yet.
pub fn raycast_with(
    world: &VoxelWorld,
    origin: Vec3,
    dir: Vec3,
    max_dist_m: f32,
    is_hit: impl Fn(Voxel) -> bool,
    unloaded: UnloadedPolicy,
) -> Option<RayHit> {
    let dir = dir.as_dvec3();
    let len = dir.length();
    let valid = len.is_finite() && len > 0.0 && origin.is_finite() && max_dist_m.is_finite();
    if !valid {
        return None;
    }
    let dir = dir / len;
    let origin = origin.as_dvec3();
    let max_dist = f64::from(max_dist_m);
    let size = f64::from(VOXEL_SIZE_M);

    let mut pos = (origin / size).floor().as_ivec3();
    let step = IVec3::new(
        dir.x.signum() as i32 * i32::from(dir.x != 0.0),
        dir.y.signum() as i32 * i32::from(dir.y != 0.0),
        dir.z.signum() as i32 * i32::from(dir.z != 0.0),
    );
    // Distance along the ray (metres) between successive voxel boundaries per axis, and the
    // distance to the next boundary per axis.
    let inv = DVec3::new(1.0 / dir.x, 1.0 / dir.y, 1.0 / dir.z);
    let t_delta = (inv * size).abs();
    let next_boundary = |p: i32, s: i32| f64::from(if s > 0 { p + 1 } else { p }) * size;
    let mut t_max = DVec3::new(
        if step.x == 0 {
            f64::INFINITY
        } else {
            ((next_boundary(pos.x, step.x) - origin.x) * inv.x).max(0.0)
        },
        if step.y == 0 {
            f64::INFINITY
        } else {
            ((next_boundary(pos.y, step.y) - origin.y) * inv.y).max(0.0)
        },
        if step.z == 0 {
            f64::INFINITY
        } else {
            ((next_boundary(pos.z, step.z) - origin.z) * inv.z).max(0.0)
        },
    );

    let bounds = world.bounds();
    let mut normal = IVec3::ZERO;
    let mut t_entry = 0.0f64;
    let mut cur_brick = BrickPos::new(i32::MIN, 0, 0);
    let air = Brick::Uniform(Voxel::AIR);
    let mut brick_ref = std::borrow::Cow::Borrowed(&air);
    let mut skip = false;

    loop {
        if t_entry > max_dist {
            return None;
        }
        // Leaving the bounds for good: outside on an axis and not moving back towards it.
        let p = pos;
        if (p.x < bounds.min.0.x && step.x <= 0)
            || (p.x >= bounds.max.0.x && step.x >= 0)
            || (p.y < bounds.min.0.y && step.y <= 0)
            || (p.y >= bounds.max.0.y && step.y >= 0)
            || (p.z < bounds.min.0.z && step.z <= 0)
            || (p.z >= bounds.max.0.z && step.z >= 0)
        {
            // Out-of-bounds voxels are air; only a predicate matching air can hit.
            return is_hit(Voxel::AIR).then(|| hit(pos, normal, t_entry));
        }

        let vp = VoxelPos(pos);
        let bp = vp.brick();
        if bp != cur_brick {
            cur_brick = bp;
            brick_ref = match world.brick_loaded(bp) {
                Some(b) => b,
                None => {
                    if unloaded == UnloadedPolicy::Hit && bounds.contains(vp) {
                        return Some(hit(pos, normal, t_entry));
                    }
                    std::borrow::Cow::Borrowed(&air)
                }
            };
            skip = match &*brick_ref {
                Brick::Uniform(v) => {
                    if is_hit(*v) {
                        return Some(hit(pos, normal, t_entry));
                    }
                    true
                }
                _ => false,
            };
        }
        if !skip {
            let local = vp.local_in_brick();
            let v = if bounds.contains(vp) {
                brick_ref.get(local)
            } else {
                Voxel::AIR
            };
            if is_hit(v) {
                return Some(hit(pos, normal, t_entry));
            }
        }

        // Advance to the next voxel along the axis with the nearest boundary.
        let axis = if t_max.x < t_max.y {
            if t_max.x < t_max.z { 0 } else { 2 }
        } else if t_max.y < t_max.z {
            1
        } else {
            2
        };
        t_entry = t_max[axis];
        if !t_entry.is_finite() {
            return None;
        }
        pos[axis] += step[axis];
        t_max[axis] += t_delta[axis];
        normal = IVec3::ZERO;
        normal[axis] = -step[axis];
    }
}

fn hit(pos: IVec3, normal: IVec3, t: f64) -> RayHit {
    RayHit {
        voxel: VoxelPos(pos),
        normal,
        distance_m: t as f32,
        previous: VoxelPos(pos + normal),
    }
}
