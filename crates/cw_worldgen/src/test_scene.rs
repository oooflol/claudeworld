//! M1 test scene: fractal hills, a valley with a lake, strata, near-surface carve-outs and a
//! small structure. **Throwaway:** M2 replaces this with the real generator.
//!
//! Layout (x east, y up, z south; the world spans `0..size` in x and z, 0 to 102.4 m in y):
//!
//! - The surface is a fractal-noise heightfield (hills, 25 to 60 m) with sheer terrace cliffs
//!   (up to 14 m) and a meandering valley (floor about 22 m) that is flooded up to 26 m.
//! - Below the surface: topsoil (0.3 m), loam (1.5 m), then wavy sandstone/limestone bands, then
//!   granite from 10 to 18 m depth. The valley floor is covered by sand or gravel instead.
//! - 3D noise carves pockets into the first ~9 m below the surface in some regions, producing
//!   overhangs and cave mouths in cliffs.
//! - A flattened pad holds an `oak_wood` frame and a `granite` arch (scenes of 64 m or more).
//!
//! Generation is parallel over chunk columns but every voxel is a pure function of
//! `(seed, position)`, so the result is bit-identical for any thread count.

use cw_core::consts::{BRICK_SIZE, BRICK_VOLUME, CHUNK_BRICKS, CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::{BrickPos, VoxelPos};
use cw_core::glam::IVec3;
use cw_core::rng::derive_seed;
use cw_data::MaterialRegistry;
use cw_voxel::{Brick, BrickArray, Voxel, VoxelBounds, VoxelWorld};
use fastnoise_lite::{FastNoiseLite, FractalType, NoiseType};
use rayon::prelude::*;
use std::time::Instant;

/// Default scene size in metres (x, z).
pub const DEFAULT_SIZE_M: (f32, f32) = (256.0, 256.0);

/// World height in voxels (102.4 m).
const HEIGHT_VOX: i32 = 1024;
/// Largest supported edge length in metres.
const MAX_SIZE_M: f32 = 4096.0;
/// Water surface height in metres.
const WATER_LEVEL_M: f32 = 26.0;
/// Minimum scene edge (m) for which the structure is placed.
const STRUCTURE_MIN_SIZE_M: f32 = 64.0;

/// Stratigraphic cycle (material key, thickness in metres) repeated with elevation.
const STRATA: [(usize, f32); 6] = [(0, 2.2), (1, 1.4), (0, 3.1), (1, 2.0), (0, 1.1), (1, 3.4)];

/// Errors from scene generation.
#[derive(Debug, thiserror::Error)]
pub enum WorldgenError {
    /// A material the scene needs is not in the registry.
    #[error("material `{0}` required by the test scene is missing from the registry")]
    MissingMaterial(&'static str),
    /// The requested size is not a finite value in `(0, 4096]` metres.
    #[error("invalid scene size {0} x {1} m (each edge must be in 0..=4096)")]
    InvalidSize(f32, f32),
}

/// Material ids the scene uses.
#[derive(Clone, Copy)]
struct Mats {
    water: Voxel,
    topsoil: Voxel,
    loam: Voxel,
    sand: Voxel,
    gravel: Voxel,
    granite: Voxel,
    oak: Voxel,
    /// Sedimentary bands, indexed by `STRATA` entries (sandstone, limestone).
    strata: [Voxel; 2],
}

impl Mats {
    fn lookup(reg: &MaterialRegistry) -> Result<Self, WorldgenError> {
        let get = |name: &'static str| -> Result<Voxel, WorldgenError> {
            reg.id_of(name)
                .map(Voxel::from_material)
                .ok_or(WorldgenError::MissingMaterial(name))
        };
        Ok(Self {
            water: get("water")?,
            topsoil: get("topsoil")?,
            loam: get("loam")?,
            sand: get("sand")?,
            gravel: get("gravel")?,
            granite: get("granite")?,
            oak: get("oak_wood")?,
            strata: [get("sandstone")?, get("limestone")?],
        })
    }
}

/// All noise sources. Every field is a pure function of the scene seed.
struct Noises {
    hills: FastNoiseLite,
    cliff_a: FastNoiseLite,
    cliff_b: FastNoiseLite,
    valley_floor: FastNoiseLite,
    valley_wobble: FastNoiseLite,
    granite_depth: FastNoiseLite,
    strata_warp: FastNoiseLite,
    carve_mask: FastNoiseLite,
    carve: FastNoiseLite,
    surface_mix: FastNoiseLite,
}

fn noise(seed: u64, stream: u64, freq: f32, octaves: i32) -> FastNoiseLite {
    // Truncating to i32 is fine: the seed only needs to differ per stream.
    let mut n = FastNoiseLite::with_seed(derive_seed(seed, &[0x5CE1E, stream]) as i32);
    n.set_noise_type(Some(NoiseType::OpenSimplex2));
    n.set_frequency(Some(freq));
    if octaves > 1 {
        n.set_fractal_type(Some(FractalType::FBm));
        n.set_fractal_octaves(Some(octaves));
    }
    n
}

impl Noises {
    fn new(seed: u64) -> Self {
        Self {
            hills: noise(seed, 1, 0.006, 5),
            cliff_a: noise(seed, 2, 0.0065, 1),
            cliff_b: noise(seed, 3, 0.011, 1),
            valley_floor: noise(seed, 4, 0.02, 3),
            valley_wobble: noise(seed, 5, 0.012, 1),
            granite_depth: noise(seed, 6, 0.02, 1),
            strata_warp: noise(seed, 7, 0.011, 2),
            carve_mask: noise(seed, 8, 0.014, 1),
            carve: noise(seed, 9, 0.16, 2),
            surface_mix: noise(seed, 10, 0.25, 1),
        }
    }
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Scene geometry derived from the requested size.
struct Scene {
    mats: Mats,
    noises: Noises,
    size_vox: IVec3,
    size_m: (f32, f32),
    water_vox: i32,
    /// Flattened building pad: centre (m), flat height (voxels), radii (m).
    pad: Option<Pad>,
}

#[derive(Clone, Copy)]
struct Pad {
    x_m: f32,
    z_m: f32,
    height_vox: i32,
    r_flat_m: f32,
    r_end_m: f32,
}

/// Per-column (x, z) data shared by all voxels of the column.
#[derive(Clone, Copy, Default)]
struct Column {
    /// Surface height: voxels `y < height` are solid (or water above terrain).
    height: i32,
    /// Voxels with `y < granite_top` are granite regardless of strata.
    granite_top: i32,
    surface: Voxel,
    /// Strata band offset in metres.
    warp_m: f32,
    carve: bool,
}

impl Scene {
    /// Terrain height in metres before the building pad is applied.
    fn base_height_m(&self, x: f32, z: f32) -> f32 {
        let n = &self.noises;
        let (sx, sz) = self.size_m;
        let mut h = 42.0 + 24.0 * n.hills.get_noise_2d(x, z);
        // Sheer terraces: nearly step-like transitions across noise iso-lines.
        h += 14.0 * smoothstep(0.50, 0.508, n.cliff_a.get_noise_2d(x, z));
        h += 9.0 * smoothstep(0.35, 0.357, n.cliff_b.get_noise_2d(x, z));
        // Meandering valley, proportional to the scene size.
        let centre_z = sz * 0.5
            + sz * 0.12 * (std::f32::consts::TAU * x / (sx * 0.9) + 0.7).sin()
            + sz * 0.05 * n.valley_wobble.get_noise_2d(x, 0.0);
        let dist = (z - centre_z).abs();
        let w = 1.0 - smoothstep(sz * 0.07, sz * 0.30, dist);
        let floor = 22.0 + 4.0 * n.valley_floor.get_noise_2d(x, z);
        h += (floor - h) * w;
        h.clamp(6.0, 95.0)
    }

    fn height_m(&self, x: f32, z: f32) -> f32 {
        let h = self.base_height_m(x, z);
        match self.pad {
            Some(p) => {
                let d = ((x - p.x_m).powi(2) + (z - p.z_m).powi(2)).sqrt();
                let w = 1.0 - smoothstep(p.r_flat_m, p.r_end_m, d);
                let flat = p.height_vox as f32 * VOXEL_SIZE_M;
                h + (flat - h) * w
            }
            None => h,
        }
    }

    fn column(&self, vx: i32, vz: i32) -> Column {
        let (x, z) = (
            (vx as f32 + 0.5) * VOXEL_SIZE_M,
            (vz as f32 + 0.5) * VOXEL_SIZE_M,
        );
        let m = &self.mats;
        let n = &self.noises;
        let height = (self.height_m(x, z) * 10.0).round() as i32;
        let granite_depth_m = 14.0 + 4.0 * n.granite_depth.get_noise_2d(x, z);
        let granite_top = height - (granite_depth_m * 10.0) as i32;
        // Valley floor and banks: sand with gravel patches instead of soil.
        let surface = if height <= self.water_vox + 15 {
            if n.surface_mix.get_noise_2d(x, z) > 0.25 {
                m.gravel
            } else {
                m.sand
            }
        } else {
            m.topsoil
        };
        let carve = height > self.water_vox + 30 && n.carve_mask.get_noise_2d(x, z) > 0.05;
        Column {
            height,
            granite_top,
            surface,
            warp_m: 2.5 * n.strata_warp.get_noise_2d(x, z),
            carve,
        }
    }

    /// Material of a solid terrain voxel at height `y` in a column (below `col.height`).
    fn solid_voxel(&self, col: &Column, vx: i32, y: i32, vz: i32) -> Voxel {
        let m = &self.mats;
        let depth = col.height - 1 - y; // 0 at the top voxel
        let sand_like = col.surface != m.topsoil;
        let (soil, loam) = if sand_like { (15, 15) } else { (3, 15) };
        if depth < soil {
            return col.surface;
        }
        if depth < soil + loam {
            return if sand_like { col.surface } else { m.loam };
        }
        if col.carve && (3..90).contains(&depth) {
            let (x, yy, z) = (
                (vx as f32 + 0.5) * VOXEL_SIZE_M,
                (y as f32 + 0.5) * VOXEL_SIZE_M,
                (vz as f32 + 0.5) * VOXEL_SIZE_M,
            );
            // Fade the carve out towards its lower limit so pockets end smoothly.
            let thr = 0.22 + 0.5 * smoothstep(45.0, 90.0, depth as f32);
            if self.noises.carve.get_noise_3d(x, yy * 1.5, z) > thr {
                return Voxel::AIR;
            }
        }
        if y < col.granite_top {
            return m.granite;
        }
        let cycle: f32 = STRATA.iter().map(|s| s.1).sum();
        let mut s = ((y as f32 + 0.5) * VOXEL_SIZE_M + col.warp_m).rem_euclid(cycle);
        for (kind, thickness) in STRATA {
            if s < thickness {
                return m.strata[kind];
            }
            s -= thickness;
        }
        m.strata[0]
    }

    /// Structure voxel (frame or arch) at world voxel coordinates, if any.
    fn structure_voxel(&self, vx: i32, y: i32, vz: i32) -> Option<Voxel> {
        let p = self.pad?;
        let cx = (p.x_m / VOXEL_SIZE_M).round() as i32;
        let cz = (p.z_m / VOXEL_SIZE_M).round() as i32;
        let (dx, dy, dz) = (vx - cx, y - p.height_vox, vz - cz);
        if dy < 0 {
            return None;
        }
        // Timber frame: 6 m square, 4 m posts at corners and edge midpoints, top ring + ridge.
        if (-30..30).contains(&dx) && (-30..30).contains(&dz) && dy < 45 {
            let edge = |c: i32| !(-26..26).contains(&c);
            let mid = |c: i32| (-2..2).contains(&c);
            let post = (edge(dx) && (edge(dz) || mid(dz))) || (edge(dz) && mid(dx));
            let ring = dy >= 41 && (edge(dx) || edge(dz));
            let ridge = dy >= 41 && mid(dz);
            if post || ring || ridge {
                return Some(self.mats.oak);
            }
        }
        // Granite arch next to it: semicircle, 0.8 m thick, 1.6 m deep.
        let ax = dx - 70;
        if (-8..8).contains(&dz) {
            let r2 = ax * ax + dy * dy;
            if (22 * 22..30 * 30).contains(&r2) {
                return Some(self.mats.granite);
            }
        }
        None
    }

    /// Structure bounding box as voxel `(min, max)` (max exclusive).
    fn structure_bounds(&self) -> Option<(IVec3, IVec3)> {
        let p = self.pad?;
        let cx = (p.x_m / VOXEL_SIZE_M).round() as i32;
        let cz = (p.z_m / VOXEL_SIZE_M).round() as i32;
        Some((
            IVec3::new(cx - 30, p.height_vox, cz - 30),
            IVec3::new(cx + 100, p.height_vox + 46, cz + 30),
        ))
    }
}

/// Aggregated column data of one 8x8 brick footprint.
#[derive(Clone, Copy)]
struct Footprint {
    h_min: i32,
    h_max: i32,
    granite_min: i32,
}

/// Generates the bricks of one chunk column (32 x 32 voxels, full height).
fn generate_column(scene: &Scene, cx: i32, cz: i32) -> Vec<(BrickPos, Brick)> {
    let n = CHUNK_SIZE as usize;
    let mut cols = vec![Column::default(); n * n];
    for lz in 0..n {
        for lx in 0..n {
            cols[lx + n * lz] =
                scene.column(cx * CHUNK_SIZE + lx as i32, cz * CHUNK_SIZE + lz as i32);
        }
    }
    let m = &scene.mats;
    let structure = scene.structure_bounds();
    let mut out = Vec::new();
    for bcz in 0..CHUNK_BRICKS {
        for bcx in 0..CHUNK_BRICKS {
            let mut fp = Footprint {
                h_min: i32::MAX,
                h_max: i32::MIN,
                granite_min: i32::MAX,
            };
            for z in 0..BRICK_SIZE {
                for x in 0..BRICK_SIZE {
                    let c = &cols
                        [((bcx * BRICK_SIZE + x) + CHUNK_SIZE * (bcz * BRICK_SIZE + z)) as usize];
                    fp.h_min = fp.h_min.min(c.height);
                    fp.h_max = fp.h_max.max(c.height);
                    fp.granite_min = fp.granite_min.min(c.granite_top);
                }
            }
            let brick_x = cx * CHUNK_BRICKS + bcx;
            let brick_z = cz * CHUNK_BRICKS + bcz;
            let (wx, wz) = (brick_x * BRICK_SIZE, brick_z * BRICK_SIZE);
            let mut top = fp.h_max.max(scene.water_vox);
            let mut struct_here = false;
            if let Some((smin, smax)) = structure
                && wx < smax.x
                && wx + BRICK_SIZE > smin.x
                && wz < smax.z
                && wz + BRICK_SIZE > smin.z
            {
                struct_here = true;
                top = top.max(smax.y);
            }
            let top_brick = (top.min(HEIGHT_VOX) + BRICK_SIZE - 1) / BRICK_SIZE;
            for by in 0..top_brick {
                let (y0, y1) = (by * BRICK_SIZE, (by + 1) * BRICK_SIZE);
                let overlaps_structure =
                    struct_here && structure.is_some_and(|(smin, smax)| y0 < smax.y && y1 > smin.y);
                let brick = if !overlaps_structure && y1 <= fp.granite_min {
                    Brick::Uniform(m.granite)
                } else if !overlaps_structure && y0 >= fp.h_max && y1 <= scene.water_vox {
                    Brick::Uniform(m.water)
                } else if !overlaps_structure && y0 >= fp.h_max && y0 >= scene.water_vox {
                    continue; // all air
                } else {
                    fill_brick(scene, &cols, bcx, bcz, wx, wz, y0, overlaps_structure)
                };
                if brick.is_all_air() {
                    continue;
                }
                out.push((BrickPos::new(brick_x, by, brick_z), brick));
            }
        }
    }
    out
}

/// Generic per-voxel brick generation, compacted.
#[allow(clippy::too_many_arguments)]
fn fill_brick(
    scene: &Scene,
    cols: &[Column],
    bcx: i32,
    bcz: i32,
    wx: i32,
    wz: i32,
    y0: i32,
    with_structure: bool,
) -> Brick {
    let mut a: BrickArray = [Voxel::AIR; BRICK_VOLUME];
    for z in 0..BRICK_SIZE {
        for x in 0..BRICK_SIZE {
            let col =
                &cols[((bcx * BRICK_SIZE + x) + CHUNK_SIZE * (bcz * BRICK_SIZE + z)) as usize];
            let (vx, vz) = (wx + x, wz + z);
            for ly in 0..BRICK_SIZE {
                let y = y0 + ly;
                let mut v = if y < col.height {
                    scene.solid_voxel(col, vx, y, vz)
                } else if y < scene.water_vox {
                    scene.mats.water
                } else {
                    Voxel::AIR
                };
                if with_structure && let Some(s) = scene.structure_voxel(vx, y, vz) {
                    v = s;
                }
                a[(x + BRICK_SIZE * (ly + BRICK_SIZE * z)) as usize] = v;
            }
        }
    }
    Brick::from_array(&a)
}

/// Generates the M1 test scene.
///
/// `size_m` is the (x, z) extent in metres, rounded up to whole chunks (3.2 m); the height is
/// fixed at 102.4 m. The result depends only on `(registry material ids, seed, size_m)` and is
/// identical for any rayon thread count. Logs generation time and storage statistics.
///
/// Requires the materials `water`, `topsoil`, `loam`, `sand`, `gravel`, `sandstone`,
/// `limestone`, `granite` and `oak_wood`.
pub fn generate(
    registry: &MaterialRegistry,
    seed: u64,
    size_m: (f32, f32),
) -> Result<VoxelWorld, WorldgenError> {
    let valid = |v: f32| v.is_finite() && v > 0.0 && v <= MAX_SIZE_M;
    if !valid(size_m.0) || !valid(size_m.1) {
        return Err(WorldgenError::InvalidSize(size_m.0, size_m.1));
    }
    let started = Instant::now();
    let mats = Mats::lookup(registry)?;
    let chunks_x = ((size_m.0 / VOXEL_SIZE_M / CHUNK_SIZE as f32).ceil() as i32).max(1);
    let chunks_z = ((size_m.1 / VOXEL_SIZE_M / CHUNK_SIZE as f32).ceil() as i32).max(1);
    let size_vox = IVec3::new(chunks_x * CHUNK_SIZE, HEIGHT_VOX, chunks_z * CHUNK_SIZE);
    let size_m = (
        size_vox.x as f32 * VOXEL_SIZE_M,
        size_vox.z as f32 * VOXEL_SIZE_M,
    );

    let mut scene = Scene {
        mats,
        noises: Noises::new(seed),
        size_vox,
        size_m,
        water_vox: (WATER_LEVEL_M * 10.0) as i32,
        pad: None,
    };
    if size_m.0.min(size_m.1) >= STRUCTURE_MIN_SIZE_M {
        let (x_m, z_m) = (size_m.0 * 0.25, size_m.1 * 0.25);
        let ground = scene.base_height_m(x_m, z_m).max(WATER_LEVEL_M + 3.0);
        scene.pad = Some(Pad {
            x_m,
            z_m,
            height_vox: (ground * 10.0).round() as i32,
            r_flat_m: 14.0,
            r_end_m: 20.0,
        });
    }

    let bounds = VoxelBounds::new(VoxelPos::new(0, 0, 0), VoxelPos(scene.size_vox));
    let mut world = VoxelWorld::new(bounds);
    let columns: Vec<(i32, i32)> = (0..chunks_z)
        .flat_map(|cz| (0..chunks_x).map(move |cx| (cx, cz)))
        .collect();
    // Indexed parallel iterator: `collect` keeps column order regardless of scheduling.
    let generated: Vec<Vec<(BrickPos, Brick)>> = columns
        .par_iter()
        .map(|&(cx, cz)| generate_column(&scene, cx, cz))
        .collect();
    for bricks in generated {
        for (pos, brick) in bricks {
            let inserted = world.set_brick(pos, brick);
            debug_assert!(inserted, "generated brick {pos:?} outside the world bounds");
        }
    }

    let stats = world.stats();
    tracing::info!(
        elapsed_ms = started.elapsed().as_millis() as u64,
        chunks = stats.chunks,
        uniform_bricks = stats.bricks_by_kind[0],
        palette_bricks = stats.bricks_by_kind[1],
        dense_bricks = stats.bricks_by_kind[2],
        memory_mib = stats.memory_bytes / (1024 * 1024),
        "generated test scene"
    );
    Ok(world)
}
