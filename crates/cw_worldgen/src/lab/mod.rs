//! The flora and fauna lab scene: a 48 x 48 x 32 m diorama that generates in a fraction of a
//! second (meadow, stream and basin, rock outcrop, the `cw_flora` plant showcase) for fast visual and
//! simulation iteration. Deterministic: every voxel is a pure function of its position.

mod flora;
pub use flora::{LabPlantSite, showcase_sites};
pub mod terrain;

use crate::error::WorldgenError;
use cw_core::consts::{BRICK_SIZE, BRICK_VOLUME, CHUNK_BRICKS, CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::{BrickPos, VoxelPos};
use cw_core::glam::IVec3;
use cw_data::{MaterialRegistry, PlantRegistry};
use cw_voxel::{Brick, BrickArray, Voxel, VoxelBounds, VoxelWorld};
use rayon::prelude::*;
use terrain::{LabTerrain, WATER_LEVEL_M, Zone};

/// Chunks along x and z.
pub const LAB_CHUNKS_XZ: i32 = 15;
/// Chunks along y.
pub const LAB_CHUNKS_Y: i32 = 10;
/// Edge of the lab in x and z, metres.
pub const LAB_SIZE_M: f32 = LAB_CHUNKS_XZ as f32 * CHUNK_SIZE as f32 * VOXEL_SIZE_M;
/// Height of the lab, metres.
pub const LAB_HEIGHT_M: f32 = LAB_CHUNKS_Y as f32 * CHUNK_SIZE as f32 * VOXEL_SIZE_M;
/// Bricks below this height (voxels) are solid granite everywhere.
const GRANITE_BELOW_VOX: i32 = 72;
/// Strata band thickness in metres, and the height where the bands start.
const BAND_M: f32 = 2.5;
const BANDS_START_M: f32 = 11.5;

/// Material voxels of the lab.
pub(crate) struct Mats {
    water: Voxel,
    topsoil: Voxel,
    loam: Voxel,
    sand: Voxel,
    gravel: Voxel,
    granite: Voxel,
    strata: [Voxel; 2],
    pub(crate) grass: Voxel,
    pub(crate) wildflower: Voxel,
}

impl Mats {
    /// Looks each material up by name, falling back to the first material with `tag`.
    fn lookup(reg: &MaterialRegistry) -> Result<Self, WorldgenError> {
        let get = |name: &'static str, tag: &str| -> Result<Voxel, WorldgenError> {
            reg.id_of(name)
                .or_else(|| {
                    reg.iter()
                        .find(|(_, m)| m.tags.iter().any(|t| t == tag))
                        .map(|(id, _)| id)
                })
                .map(Voxel::from_material)
                .ok_or(WorldgenError::MissingMaterial(name))
        };
        Ok(Self {
            water: get("water", "water")?,
            topsoil: get("topsoil", "soil")?,
            loam: get("loam", "soil")?,
            sand: get("sand", "sand")?,
            gravel: get("gravel", "gravel")?,
            granite: get("granite", "rock")?,
            strata: [get("sandstone", "rock")?, get("limestone", "rock")?],
            grass: get("grass", "grass")?,
            wildflower: get("wildflower", "flower")?,
        })
    }

    /// Rock at height `y_m` (strata bands over a granite base, gently warped).
    fn rock(&self, x_m: f32, y_m: f32, z_m: f32) -> Voxel {
        let y = y_m + 0.6 * (x_m / 6.0 + z_m / 9.0).sin();
        if y < BANDS_START_M {
            return self.granite;
        }
        self.strata[(((y - BANDS_START_M) / BAND_M) as usize) % 2]
    }
}

/// Per-column facts shared by the voxels of the column.
#[derive(Clone, Copy)]
struct Column {
    height_vox: i32,
    zone: Zone,
}

const SIZE_VOX: i32 = LAB_CHUNKS_XZ * CHUNK_SIZE;

fn column_grid(terrain: &LabTerrain) -> Vec<Column> {
    let h_m = |x: i32, z: i32| {
        let (x, z) = (x.clamp(0, SIZE_VOX - 1), z.clamp(0, SIZE_VOX - 1));
        terrain.ground_m(
            (x as f32 + 0.5) * VOXEL_SIZE_M,
            (z as f32 + 0.5) * VOXEL_SIZE_M,
        )
    };
    (0..SIZE_VOX * SIZE_VOX)
        .into_par_iter()
        .map(|i| {
            let (x, z) = (i % SIZE_VOX, i / SIZE_VOX);
            let h = h_m(x, z);
            let slope = ((h_m(x + 1, z) - h_m(x - 1, z)).abs()
                + (h_m(x, z + 1) - h_m(x, z - 1)).abs())
                / (2.0 * VOXEL_SIZE_M);
            Column {
                height_vox: (h / VOXEL_SIZE_M).floor() as i32,
                zone: terrain.zone(
                    (x as f32 + 0.5) * VOXEL_SIZE_M,
                    (z as f32 + 0.5) * VOXEL_SIZE_M,
                    slope,
                ),
            }
        })
        .collect()
}

fn solid_voxel(m: &Mats, col: Column, x: i32, y: i32, z: i32) -> Voxel {
    let depth = col.height_vox - 1 - y;
    let (xm, ym, zm) = (
        (x as f32 + 0.5) * VOXEL_SIZE_M,
        (y as f32 + 0.5) * VOXEL_SIZE_M,
        (z as f32 + 0.5) * VOXEL_SIZE_M,
    );
    match col.zone {
        Zone::Rock => m.rock(xm, ym, zm),
        Zone::Bank if depth < 3 => m.gravel,
        Zone::Bank if depth < 8 => m.sand,
        Zone::Meadow if depth < 3 => m.topsoil,
        Zone::Meadow if depth < 15 => m.loam,
        _ => m.rock(xm, ym, zm),
    }
}

fn generate_brick(m: &Mats, cols: &[Column], bx: i32, by: i32, bz: i32) -> Brick {
    let water_vox = (WATER_LEVEL_M / VOXEL_SIZE_M).round() as i32;
    let mut a: BrickArray = [Voxel::AIR; BRICK_VOLUME];
    for lz in 0..BRICK_SIZE {
        for lx in 0..BRICK_SIZE {
            let (x, z) = (bx * BRICK_SIZE + lx, bz * BRICK_SIZE + lz);
            let col = cols[(x + SIZE_VOX * z) as usize];
            for ly in 0..BRICK_SIZE {
                let y = by * BRICK_SIZE + ly;
                a[(lx + BRICK_SIZE * (ly + BRICK_SIZE * lz)) as usize] = if y < col.height_vox {
                    solid_voxel(m, col, x, y, z)
                } else if y < water_vox {
                    m.water
                } else {
                    Voxel::AIR
                };
            }
        }
    }
    Brick::from_array(&a)
}

/// Generates the lab world: the terrain by bricks (in parallel), then the plants.
///
/// Requires the materials `water`, `topsoil`, `loam`, `sand`, `gravel`, `granite`, `sandstone`,
/// `limestone`, `grass` and `wildflower` (each falls back to a material with a matching tag),
/// the bundled `plants.ron` and the materials its species name; a missing one is an error, never
/// a panic.
pub fn generate_lab(registry: &MaterialRegistry) -> Result<VoxelWorld, WorldgenError> {
    let started = std::time::Instant::now();
    let mats = Mats::lookup(registry)?;
    let terrain = LabTerrain::new();
    let cols = column_grid(&terrain);
    let size = IVec3::new(SIZE_VOX, LAB_CHUNKS_Y * CHUNK_SIZE, SIZE_VOX);
    let mut world = VoxelWorld::new(VoxelBounds::new(VoxelPos::new(0, 0, 0), VoxelPos(size)));
    let bricks_xz = SIZE_VOX / BRICK_SIZE;
    let max_h = cols.iter().map(|c| c.height_vox).max().unwrap_or(0);
    let top_by = ((max_h.max((WATER_LEVEL_M / VOXEL_SIZE_M) as i32) + BRICK_SIZE) / BRICK_SIZE)
        .min(LAB_CHUNKS_Y * CHUNK_BRICKS);
    let first_by = GRANITE_BELOW_VOX / BRICK_SIZE;
    let granite_bricks = (0..first_by).flat_map(|by| {
        (0..bricks_xz).flat_map(move |bz| (0..bricks_xz).map(move |bx| (bx, by, bz)))
    });
    for (bx, by, bz) in granite_bricks {
        world.set_brick(BrickPos::new(bx, by, bz), Brick::Uniform(mats.granite));
    }
    let coords: Vec<(i32, i32, i32)> = (first_by..top_by)
        .flat_map(|by| {
            (0..bricks_xz).flat_map(move |bz| (0..bricks_xz).map(move |bx| (bx, by, bz)))
        })
        .collect();
    // Indexed parallel iterator: `collect` keeps the order whatever the thread schedule.
    let bricks: Vec<Brick> = coords
        .par_iter()
        .map(|&(bx, by, bz)| generate_brick(&mats, &cols, bx, by, bz))
        .collect();
    for (&(bx, by, bz), brick) in coords.iter().zip(bricks) {
        if !brick.is_all_air() {
            world.set_brick(BrickPos::new(bx, by, bz), brick);
        }
    }
    let plants = PlantRegistry::load_bundled(registry)
        .map_err(|e| WorldgenError::InvalidConfig(e.to_string()))?;
    flora::plant(&mut world, &terrain, &plants, registry)?;
    flora::meadow(&mut world, &terrain, &mats);
    tracing::info!(
        elapsed_ms = started.elapsed().as_millis() as u64,
        "generated the lab scene"
    );
    Ok(world)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn registry() -> MaterialRegistry {
        MaterialRegistry::load_bundled().expect("bundled materials")
    }

    #[test]
    fn lab_is_deterministic_and_has_every_feature() {
        let reg = registry();
        let a = generate_lab(&reg).expect("lab");
        let b = generate_lab(&reg).expect("lab");
        assert_eq!(a.content_hash(), b.content_hash());
        let mut seen = std::collections::BTreeSet::new();
        for z in (0..SIZE_VOX).step_by(3) {
            for x in (0..SIZE_VOX).step_by(3) {
                for y in (60..220).step_by(2) {
                    seen.insert(a.get(VoxelPos::new(x, y, z)).material());
                }
            }
        }
        for name in [
            "water",
            "topsoil",
            "loam",
            "sand",
            "gravel",
            "granite",
            "sandstone",
            "limestone",
            "oak_wood",
            "foliage",
            "berries",
            "grass",
            "wildflower",
        ] {
            let id = reg.id_of(name).expect(name);
            assert!(seen.contains(&id), "{name} missing from the lab");
        }
    }

    #[test]
    fn missing_material_is_an_error() {
        let dir = std::env::temp_dir().join("cw_lab_empty_materials");
        std::fs::create_dir_all(&dir).expect("dir");
        std::fs::write(dir.join("a.ron"), "[]").expect("write");
        let Ok(reg) = MaterialRegistry::load_dir(&dir) else {
            return;
        };
        assert!(generate_lab(&reg).is_err());
    }

    #[test]
    fn size_is_48_by_48_by_32_m() {
        assert_eq!((LAB_SIZE_M, LAB_HEIGHT_M), (48.0, 32.0));
    }
}
