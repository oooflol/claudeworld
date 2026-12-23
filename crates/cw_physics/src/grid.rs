//! Occupancy grid of a body and ray picking against it.

use crate::world::{BodyPose, BodyVoxel};
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::glam::{DVec3, IVec3, Vec3};

/// Where a ray hit a body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyRayHit {
    /// Distance along the (normalised) ray in metres.
    pub distance_m: f32,
    /// The entry point on the body in body-local metres (origin at the body's pivot).
    pub local_point_m: Vec3,
    /// The ray direction in body-local space (unit length).
    pub local_dir: Vec3,
}

/// Which cells of a body's bounding box hold a voxel, with the geometry to cast rays in body
/// space. Cheap to share (`Arc`) with the application for picking.
#[derive(Clone, Debug)]
pub struct BodyGrid {
    dims: IVec3,
    pivot_cells: Vec3,
    bits: Vec<u64>,
}

impl BodyGrid {
    pub(crate) fn new(dims: IVec3, pivot_cells: Vec3, voxels: &[BodyVoxel]) -> Self {
        let n = (dims.x as usize) * (dims.y as usize) * (dims.z as usize);
        let mut g = Self {
            dims,
            pivot_cells,
            bits: vec![0; n.div_ceil(64)],
        };
        for v in voxels {
            let i = g.index(v.cell);
            g.bits[i / 64] |= 1 << (i % 64);
        }
        g
    }

    fn index(&self, c: IVec3) -> usize {
        (c.x as usize)
            + (self.dims.x as usize) * ((c.y as usize) + (self.dims.y as usize) * (c.z as usize))
    }

    /// Whether the cell holds a voxel (false outside the bounding box).
    pub fn contains(&self, c: IVec3) -> bool {
        if c.cmplt(IVec3::ZERO).any() || c.cmpge(self.dims).any() {
            return false;
        }
        let i = self.index(c);
        self.bits[i / 64] >> (i % 64) & 1 == 1
    }

    /// Size of the bounding box in voxels.
    pub fn dims(&self) -> IVec3 {
        self.dims
    }

    /// The body's pivot (origin of body-local metres) in cells of the bounding box.
    pub fn pivot_cells(&self) -> Vec3 {
        self.pivot_cells
    }

    /// Casts a ray given in body-local metres (origin at the pivot, unit `dir`) and returns the
    /// first voxel it enters within `max_m`.
    pub fn raycast_local(&self, origin_m: Vec3, dir: Vec3, max_m: f32) -> Option<BodyRayHit> {
        let o = origin_m / VOXEL_SIZE_M + self.pivot_cells; // cell units
        let dims = self.dims.as_vec3();
        // Slab test against the bounding box.
        let (mut t0, mut t1) = (0.0f32, max_m / VOXEL_SIZE_M);
        for a in 0..3 {
            let (oa, da, ha) = (o[a], dir[a], dims[a]);
            if da.abs() < 1e-9 {
                if oa < 0.0 || oa > ha {
                    return None;
                }
            } else {
                let (ta, tb) = ((0.0 - oa) / da, (ha - oa) / da);
                t0 = t0.max(ta.min(tb));
                t1 = t1.min(ta.max(tb));
            }
        }
        if t0 > t1 {
            return None;
        }
        let start = o + dir * t0;
        let mut cell = start
            .floor()
            .as_ivec3()
            .clamp(IVec3::ZERO, self.dims - IVec3::ONE);
        let step = IVec3::new(
            if dir.x >= 0.0 { 1 } else { -1 },
            if dir.y >= 0.0 { 1 } else { -1 },
            if dir.z >= 0.0 { 1 } else { -1 },
        );
        let mut t_max = Vec3::ZERO;
        let mut t_delta = Vec3::ZERO;
        for a in 0..3 {
            if dir[a].abs() < 1e-9 {
                t_max[a] = f32::INFINITY;
                t_delta[a] = f32::INFINITY;
            } else {
                let next = if step[a] > 0 {
                    cell[a] as f32 + 1.0
                } else {
                    cell[a] as f32
                };
                t_max[a] = (next - o[a]) / dir[a];
                t_delta[a] = 1.0 / dir[a].abs();
            }
        }
        let mut t = t0;
        loop {
            if self.contains(cell) {
                let local_point_m = (o + dir * t - self.pivot_cells) * VOXEL_SIZE_M;
                return Some(BodyRayHit {
                    distance_m: t * VOXEL_SIZE_M,
                    local_point_m,
                    local_dir: dir,
                });
            }
            let a = if t_max.x <= t_max.y && t_max.x <= t_max.z {
                0
            } else if t_max.y <= t_max.z {
                1
            } else {
                2
            };
            t = t_max[a];
            if t > t1 {
                return None;
            }
            t_max[a] += t_delta[a];
            cell[a] += step[a];
            if cell[a] < 0 || cell[a] >= self.dims[a] {
                return None;
            }
        }
    }

    /// Casts a world-space ray against the body in the given pose. `dir` need not be unit
    /// length. Distances are along the normalised direction.
    pub fn raycast(
        &self,
        pose: &BodyPose,
        origin_m: DVec3,
        dir: Vec3,
        max_m: f32,
    ) -> Option<BodyRayHit> {
        let inv = pose.rotation.inverse();
        let local_origin = inv * (origin_m - pose.translation_m).as_vec3();
        let local_dir = inv * dir.normalize_or_zero();
        if local_dir == Vec3::ZERO {
            return None;
        }
        self.raycast_local(local_origin, local_dir, max_m)
    }
}
