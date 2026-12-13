//! Terrain-following movement: a deterministic ground probe in the `VoxelWorld`.
//!
//! Ground is any solid or granular voxel that is not `canopy_permeable`, so animals walk
//! through grass and foliage and under tree crowns, but not through trunks or rock. An animal
//! steps up or down at most `step_voxels`, needs free space above its feet, stays out of deep
//! water and never leaves the loaded part of the world.

use cw_core::consts::VOXEL_SIZE_M;
use cw_core::coords::VoxelPos;
use cw_data::{MaterialRegistry, Phase};
use cw_sim::SoilMoisture;
use cw_voxel::{Voxel, VoxelWorld};
use glam::{DVec2, DVec3};

const VOXEL_M: f64 = VOXEL_SIZE_M as f64;
/// Longest distance probed in one go, m.
const SUBSTEP_M: f64 = 0.2;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Air,
    Ground,
    Liquid,
}

/// Where an animal stands in a column.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Footing {
    /// Voxel y of the ground; the feet are at the top face, `(ground_y + 1)` voxels.
    pub ground_y: i32,
    /// Depth of the water over the ground, m.
    pub water_depth_m: f32,
}

/// The outcome of a walk.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moved {
    /// New position of the feet.
    pub pos_m: DVec3,
    /// Distance covered, m.
    pub moved_m: f64,
    /// Whether something stopped it before the full distance.
    pub blocked: bool,
}

/// Read-only view of the ground for one tick.
pub struct Terrain<'a> {
    /// The world.
    pub world: &'a VoxelWorld,
    /// Material properties.
    pub registry: &'a MaterialRegistry,
    /// Surface water of the hydro window, if attached.
    pub moisture: Option<&'a dyn SoilMoisture>,
    /// Longest step up or down in voxels.
    pub step_voxels: i32,
    /// Deepest water that can be waded, m.
    pub max_wade_depth_m: f32,
}

/// Voxel index of a coordinate in metres.
pub fn voxel_of(m: f64) -> i32 {
    (m / VOXEL_M).floor() as i32
}

/// Voxel y of the ground under feet at height `y_m`.
pub fn ground_of(y_m: f64) -> i32 {
    (y_m / VOXEL_M).round() as i32 - 1
}

impl Terrain<'_> {
    fn class(&self, vx: i32, y: i32, vz: i32) -> Class {
        let v: Voxel = self.world.get(VoxelPos::new(vx, y, vz));
        if v == Voxel::AIR {
            return Class::Air;
        }
        match self.registry.get(v.material()) {
            None => Class::Air,
            Some(m) => match m.phase {
                Phase::Liquid => Class::Liquid,
                Phase::Solid | Phase::Granular if !m.canopy_permeable => Class::Ground,
                _ => Class::Air,
            },
        }
    }

    fn free_above(&self, vx: i32, gy: i32, vz: i32, clearance: i32) -> bool {
        (1..=clearance).all(|k| self.class(vx, gy + k, vz) != Class::Ground)
    }

    /// Where an animal at ground level `ref_ground_y` can stand in the column, if anywhere:
    /// the highest ground within a step whose space above is free, supported without gaps when
    /// it is a step up, and not under water deeper than the animal wades.
    pub fn footing(&self, vx: i32, vz: i32, ref_ground_y: i32, clearance: i32) -> Option<Footing> {
        let s = self.step_voxels;
        for gy in (ref_ground_y - s..=ref_ground_y + s).rev() {
            if self.class(vx, gy, vz) != Class::Ground || !self.free_above(vx, gy, vz, clearance) {
                continue;
            }
            if gy > ref_ground_y
                && (ref_ground_y..gy).any(|y| self.class(vx, y, vz) != Class::Ground)
            {
                continue;
            }
            let mut wet = 0;
            while wet < 5 && self.class(vx, gy + 1 + wet, vz) == Class::Liquid {
                wet += 1;
            }
            let mut depth = wet as f32 * VOXEL_SIZE_M;
            if let Some(surface) = self.moisture.and_then(|m| m.water_surface_at_voxel(vx, vz)) {
                depth = depth.max((surface - (gy + 1) as f32) * VOXEL_SIZE_M);
            }
            if depth > self.max_wade_depth_m {
                return None;
            }
            return Some(Footing {
                ground_y: gy,
                water_depth_m: depth,
            });
        }
        None
    }

    /// Whether the column holds standing water near the ground level `ref_ground_y`.
    pub fn has_water(&self, vx: i32, vz: i32, ref_ground_y: i32) -> bool {
        if self
            .moisture
            .is_some_and(|m| m.water_surface_at_voxel(vx, vz).is_some())
        {
            return true;
        }
        for y in (ref_ground_y - 8..=ref_ground_y + 4).rev() {
            match self.class(vx, y, vz) {
                Class::Liquid => return true,
                Class::Ground => return false,
                Class::Air => {}
            }
        }
        false
    }

    /// Puts a position on the ground: the highest standable ground within 3 m above to 12 m
    /// below it. `None` where there is none (outside the world, unloaded chunks).
    pub fn snap(&self, pos: DVec3, clearance: i32) -> Option<DVec3> {
        let (vx, vz) = (voxel_of(pos.x), voxel_of(pos.z));
        let top = ground_of(pos.y) + 30;
        for gy in (top - 150..=top).rev() {
            if self.class(vx, gy, vz) == Class::Ground && self.free_above(vx, gy, vz, clearance) {
                return Some(DVec3::new(pos.x, f64::from(gy + 1) * VOXEL_M, pos.z));
            }
        }
        None
    }

    /// Walks `dist_m` along the unit direction `dir` (x, z). Slides along an axis when the
    /// diagonal is blocked and stops at walls, cliffs, deep water and the edge of the world.
    pub fn advance(&self, from: DVec3, dir: DVec2, dist_m: f64, clearance: i32) -> Moved {
        let n = (dist_m / SUBSTEP_M).ceil().max(1.0) as u32;
        let step = dist_m / f64::from(n);
        let mut pos = from;
        let mut gy = ground_of(pos.y);
        let mut moved = 0.0;
        for _ in 0..n {
            let cand = DVec2::new(pos.x, pos.z) + dir * step;
            // Straight on, else slide along the axis that still makes headway.
            let tries = [
                Some(cand),
                (dir.x.abs() > 0.3).then(|| DVec2::new(cand.x, pos.z)),
                (dir.y.abs() > 0.3).then(|| DVec2::new(pos.x, cand.y)),
            ];
            let hit = tries.into_iter().flatten().find_map(|c| {
                self.footing(voxel_of(c.x), voxel_of(c.y), gy, clearance)
                    .map(|f| (c, f))
            });
            let Some((c, f)) = hit else {
                return Moved {
                    pos_m: pos,
                    moved_m: moved,
                    blocked: true,
                };
            };
            moved += (c - DVec2::new(pos.x, pos.z)).length();
            gy = f.ground_y;
            pos = DVec3::new(c.x, f64::from(gy + 1) * VOXEL_M, c.y);
        }
        Moved {
            pos_m: pos,
            moved_m: moved,
            blocked: false,
        }
    }
}
