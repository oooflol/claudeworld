//! Trees, bushes, grass and flowers of the lab, written into the world after the terrain.

use super::Mats;
use super::terrain::{LabTerrain, WATER_LEVEL_M, Zone};
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::coords::VoxelPos;
use cw_core::rng::Pcg32;
use cw_voxel::{Voxel, VoxelWorld};
use fastnoise_lite::{FastNoiseLite, NoiseType};

/// Edge of the lab in voxels (x and z).
const SIZE_VOX: i32 = super::SIZE_VOX;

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
            Some(if rng.next_u32().is_multiple_of(3) {
                mats.berries
            } else {
                mats.foliage
            })
        });
    }
}

fn patch_noise(seed: i32, frequency: f32) -> FastNoiseLite {
    let mut n = FastNoiseLite::with_seed(seed);
    n.set_noise_type(Some(NoiseType::OpenSimplex2));
    n.set_frequency(Some(frequency));
    n
}

/// Covers the meadow with clumps of grass (some two voxels tall), flower patches and a few
/// single flowers. Only air above the ground is filled, so trunks and bushes stay as planted.
pub(super) fn meadow(world: &mut VoxelWorld, terrain: &LabTerrain, mats: &Mats) {
    let mut rng = Pcg32::from_seed(0x6A55);
    let clumps = patch_noise(0x51, 0.35);
    let tall = patch_noise(0x52, 0.8);
    let flowers = patch_noise(0x53, 0.45);
    let ground = |x: i32, z: i32| {
        terrain.ground_m(
            (x as f32 + 0.5) * VOXEL_SIZE_M,
            (z as f32 + 0.5) * VOXEL_SIZE_M,
        )
    };
    for z in 0..SIZE_VOX {
        for x in 0..SIZE_VOX {
            // Always draw the same numbers per column so the result does not depend on the filters.
            let (r_grass, r_flower, r_tall) = (
                rng.next_u32() % 100,
                rng.next_u32() % 100,
                rng.next_u32() % 100,
            );
            let (xm, zm) = (
                (x as f32 + 0.5) * VOXEL_SIZE_M,
                (z as f32 + 0.5) * VOXEL_SIZE_M,
            );
            let h = ground(x, z);
            let slope = ((ground(x + 1, z) - ground(x - 1, z)).abs()
                + (ground(x, z + 1) - ground(x, z - 1)).abs())
                / (2.0 * VOXEL_SIZE_M);
            let dry = LabTerrain::stream_edge_m(xm, zm) > 0.8 && h > WATER_LEVEL_M + 0.5;
            if !dry || slope > 0.5 || terrain.zone(xm, zm, slope) != Zone::Meadow {
                continue;
            }
            let density = clumps.get_noise_2d(xm, zm);
            let p = VoxelPos::new(x, (h / VOXEL_SIZE_M).floor() as i32, z);
            let patch = flowers.get_noise_2d(xm, zm) > 0.42;
            let v = if patch && r_flower < 55 {
                mats.wildflower
            } else if density > -0.3 && r_grass < 62 + (density.max(0.0) * 70.0) as u32 {
                mats.grass
            } else if r_flower < 2 {
                mats.wildflower
            } else {
                continue;
            };
            if world.get(p) != Voxel::AIR {
                continue;
            }
            put(world, p, v);
            if v == mats.grass && tall.get_noise_2d(xm, zm) > 0.35 && r_tall < 60 {
                put(world, VoxelPos::new(p.0.x, p.0.y + 1, p.0.z), v);
            }
        }
    }
}
