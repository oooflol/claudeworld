//! Trees and bushes of the lab, written into the world after the terrain.

use super::Mats;
use super::terrain::LabTerrain;
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::coords::VoxelPos;
use cw_core::rng::Pcg32;
use cw_voxel::{Voxel, VoxelWorld};

/// Tree positions `(x, z, trunk height)` in metres.
const TREES: [(f32, f32, f32); 3] = [(9.0, 36.0, 5.5), (15.0, 41.0, 4.2), (6.0, 24.0, 6.5)];
/// Bush positions `(x, z, radius)` in metres.
const BUSHES: [(f32, f32, f32); 4] = [
    (13.0, 30.0, 0.8),
    (19.0, 33.0, 0.6),
    (11.0, 14.0, 0.9),
    (20.0, 8.0, 0.7),
];

fn vox(m: f32) -> i32 {
    (m / VOXEL_SIZE_M).round() as i32
}

/// Sets a voxel unless it is outside the world.
fn put(world: &mut VoxelWorld, p: VoxelPos, v: Voxel) {
    if world.bounds().contains(p) {
        world.set(p, v);
    }
}

/// Fills the ball of `radius_vox` around `c`; `pick` chooses the voxel (or none) per position.
fn ball(
    world: &mut VoxelWorld,
    c: (i32, i32, i32),
    radius_vox: i32,
    squash: f32,
    mut pick: impl FnMut() -> Option<Voxel>,
) {
    let r = radius_vox as f32;
    for dy in -radius_vox..=radius_vox {
        for dz in -radius_vox..=radius_vox {
            for dx in -radius_vox..=radius_vox {
                let d2 = (dx * dx + dz * dz) as f32 + (dy as f32 / squash).powi(2);
                if d2 <= r * r
                    && let Some(v) = pick()
                {
                    put(world, VoxelPos::new(c.0 + dx, c.1 + dy, c.2 + dz), v);
                }
            }
        }
    }
}

/// Plants the trees (oak trunk, foliage canopy) and berry bushes of the lab.
pub(super) fn plant(world: &mut VoxelWorld, terrain: &LabTerrain, mats: &Mats) {
    let mut rng = Pcg32::from_seed(0x7EEE);
    for (x, z, height_m) in TREES {
        let (bx, bz) = (vox(x), vox(z));
        let base = vox(terrain.ground_m(x, z));
        let top = base + vox(height_m);
        for y in base - 2..top {
            // The trunk tapers from 5 to 3 voxels across.
            let r = if y < base + vox(height_m * 0.5) { 2 } else { 1 };
            for dz in -r..=r {
                for dx in -r..=r {
                    if dx * dx + dz * dz <= r * r + 1 {
                        put(world, VoxelPos::new(bx + dx, y, bz + dz), mats.wood);
                    }
                }
            }
        }
        let canopy_r = vox(height_m * 0.42);
        // Foliage with about one voxel in six missing, so the crown is not a solid ball.
        ball(world, (bx, top + canopy_r / 2, bz), canopy_r, 0.8, || {
            (!rng.next_u32().is_multiple_of(6)).then_some(mats.foliage)
        });
    }
    for (x, z, radius_m) in BUSHES {
        let (bx, bz) = (vox(x), vox(z));
        let y = vox(terrain.ground_m(x, z)) + vox(radius_m) / 2;
        ball(world, (bx, y, bz), vox(radius_m), 0.7, || {
            Some(if rng.next_u32().is_multiple_of(8) {
                mats.berries
            } else {
                mats.foliage
            })
        });
    }
}
