//! Plants of the lab (the `cw_flora` showcase), grass and flowers, written into the world after
//! the terrain.

use super::Mats;
use super::terrain::{LabTerrain, WATER_LEVEL_M, Zone};
use crate::error::WorldgenError;
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::coords::VoxelPos;
use cw_core::rng::{Pcg32, derive_seed};
use cw_data::{MaterialRegistry, PlantRegistry};
use cw_flora::{EnvFactors, PlantMaterials, generate_skeleton, stamp_into_world, voxelize};
use cw_voxel::{Voxel, VoxelWorld};
use fastnoise_lite::{FastNoiseLite, NoiseType};

/// Edge of the lab in voxels (x and z).
const SIZE_VOX: i32 = super::SIZE_VOX;

/// Sets a voxel unless it is outside the world.
fn put(world: &mut VoxelWorld, p: VoxelPos, v: Voxel) {
    if world.bounds().contains(p) {
        world.set(p, v);
    }
}

/// One plant of the botanical showcase.
struct Specimen {
    species: &'static str,
    /// Position of the base on the ground, metres.
    at_m: (f32, f32),
    /// Growth stage, 0..=1.
    growth_t: f32,
    /// Crowding by neighbours, 0..=1.
    crowding: f32,
}

const fn spec(species: &'static str, x: f32, z: f32, growth_t: f32, crowding: f32) -> Specimen {
    Specimen {
        species,
        at_m: (x, z),
        growth_t,
        crowding,
    }
}

/// The showcase: three oaks (open, forest-crowded, sapling), a spruce, a willow on the stream
/// bank, a birch on the meadow, berry bushes and ferns in the understory. It keeps clear of the
/// stream, the outcrop and the industrial pad (x 17 to 25 m, z 4 to 8 m).
const SHOWCASE: [Specimen; 17] = [
    spec("oak", 9.0, 36.0, 0.95, 0.0),
    spec("oak", 6.0, 24.0, 0.95, 0.85),
    spec("oak", 15.0, 41.0, 0.35, 0.0),
    spec("conifer", 4.0, 9.0, 0.95, 0.0),
    spec("willow", 23.5, 26.5, 0.9, 0.0),
    spec("birch", 22.0, 15.0, 0.9, 0.0),
    spec("berry_bush", 13.0, 30.0, 0.9, 0.0),
    spec("berry_bush", 19.0, 33.0, 0.9, 0.0),
    spec("berry_bush", 11.0, 14.0, 0.9, 0.0),
    spec("berry_bush", 3.0, 17.0, 0.9, 0.0),
    spec("fern", 21.0, 23.0, 0.9, 0.0),
    spec("fern", 22.5, 22.0, 0.8, 0.0),
    spec("fern", 20.5, 28.5, 0.9, 0.0),
    spec("fern", 24.0, 29.5, 0.7, 0.0),
    spec("fern", 12.0, 39.0, 0.9, 0.0),
    spec("fern", 13.5, 38.0, 0.8, 0.0),
    spec("fern", 5.0, 32.0, 0.9, 0.0),
];

/// A showcase plant as the smooth renderer draws it (no voxels involved).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LabPlantSite {
    /// Index of the species in the plant registry.
    pub species_index: u16,
    /// Ground contact point in world metres.
    pub anchor_m: [f32; 3],
    /// Height of the grown plant, m.
    pub height_m: f32,
    /// Fraction of the height where the live crown starts.
    pub crown_start_frac: f32,
    /// Horizontal reach of the crown, m.
    pub crown_radius_m: f32,
    /// Trunk radius at the base, m.
    pub trunk_radius_m: f32,
    /// Per-plant seed.
    pub seed: u32,
}

/// The sites of the showcase plants, grown exactly like [`plant`] does (same seeds and
/// environment), so the smooth renderer can stand its botanical meshes where the voxel plants are.
pub fn showcase_sites(plants: &PlantRegistry) -> Vec<LabPlantSite> {
    let terrain = LabTerrain::new();
    let mut out = Vec::new();
    for (i, s) in SHOWCASE.iter().enumerate() {
        let Some(id) = plants.id_of(s.species) else {
            continue;
        };
        let Some(morph) = plants.get(id).and_then(|sp| sp.morphology.as_ref()) else {
            continue;
        };
        let (x, z) = s.at_m;
        let ground = |dx: f32, dz: f32| terrain.ground_m(x + dx, z + dz);
        let env = EnvFactors {
            crowding: s.crowding,
            slope: [
                ground(0.5, 0.0) - ground(-0.5, 0.0),
                ground(0.0, 0.5) - ground(0.0, -0.5),
            ],
            ..EnvFactors::default()
        };
        let seed = derive_seed(0x7EEE, &[i as u64]);
        let sk = generate_skeleton(morph, seed, s.growth_t, env);
        let height_m = sk.height_m.max(0.05);
        let reach = sk
            .segments
            .iter()
            .map(|g| g.end_m.x.hypot(g.end_m.z))
            .fold(0.1, f32::max);
        out.push(LabPlantSite {
            species_index: id.0,
            anchor_m: [x, ground(0.0, 0.0), z],
            height_m,
            crown_start_frac: (sk.crown_base_m / height_m).clamp(0.0, 0.95),
            crown_radius_m: reach,
            trunk_radius_m: sk.segments.first().map_or(0.1, |g| g.r0_m),
            seed: seed as u32,
        });
    }
    out
}

/// Grows and stamps the botanical showcase (`cw_flora`) onto the terrain.
pub(super) fn plant(
    world: &mut VoxelWorld,
    terrain: &LabTerrain,
    plants: &PlantRegistry,
    materials: &MaterialRegistry,
) -> Result<(), WorldgenError> {
    for (i, s) in SHOWCASE.iter().enumerate() {
        let species = plants
            .id_of(s.species)
            .and_then(|id| plants.get(id))
            .ok_or_else(|| WorldgenError::InvalidConfig(format!("no species `{}`", s.species)))?;
        let (morph, mats) = species
            .morphology
            .as_ref()
            .zip(PlantMaterials::resolve(species, materials))
            .ok_or_else(|| {
                WorldgenError::InvalidConfig(format!("`{}` cannot be drawn", s.species))
            })?;
        let (x, z) = s.at_m;
        let ground = |dx: f32, dz: f32| terrain.ground_m(x + dx, z + dz);
        let env = EnvFactors {
            crowding: s.crowding,
            slope: [
                ground(0.5, 0.0) - ground(-0.5, 0.0),
                ground(0.0, 0.5) - ground(0.0, -0.5),
            ],
            ..EnvFactors::default()
        };
        let seed = derive_seed(0x7EEE, &[i as u64]);
        let skeleton = generate_skeleton(morph, seed, s.growth_t, env);
        let voxels = voxelize(morph, &skeleton, mats, seed, s.growth_t);
        let anchor = VoxelPos::new(
            (x / VOXEL_SIZE_M).round() as i32,
            (ground(0.0, 0.0) / VOXEL_SIZE_M).floor() as i32,
            (z / VOXEL_SIZE_M).round() as i32,
        );
        stamp_into_world(world, anchor, &voxels);
    }
    Ok(())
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
