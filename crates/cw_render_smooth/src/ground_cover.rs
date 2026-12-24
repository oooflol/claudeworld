//! Instanced, wind-swaying ground cover: grass tufts, wildflowers, ferns and shoreline reeds.
//!
//! While a chunk within reach is meshed, [`collect_cover`] looks for herbaceous cover voxels
//! (`MicroShape::Grass`, `Flower`, `Frond`) standing on solid ground and keeps one deterministic
//! spawn point per 0.4 m cell. Three tiny procedural meshes (18, 20 and 24 triangles) are drawn
//! with one instanced draw call each. The vertex shader sways them with the animation time and
//! thins and scales them between [`FADE_START_M`] and [`FADE_END_M`], so nothing pops: from
//! [`THIN_START_M`] only about a quarter of the tufts stay, grown by 1.3x into sparse mid-distance
//! clumps that hand over to the terrain's grass-carpet shading.
//!
//! Closer in, the plants themselves lose detail: every grass blade and flower leaf carries a rank, and
//! past [`LOD_HALF_M`] only the better half of them, past [`LOD_QUARTER_M`] the best quarter are
//! drawn (the rest shrink to their base over each band, the survivors widen to keep the
//! coverage). The index buffers are sorted by rank, so the instances that are surely past a band
//! are drawn with a shorter index range.

use crate::mesher::MaterialTable;
use crate::trees::{Bucket, GpuMesh, draw_instanced_prefix, upload_mesh};
use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::{DVec3, Vec3};
use cw_voxel::{Brick, ChunkSlot, VoxelRead};
use std::collections::BTreeMap;

const COVER_WGSL: &str = include_str!("../assets/shaders/smooth_cover.wgsl");

/// Cover thins out from this distance, m.
pub const FADE_START_M: f32 = 45.0;
/// Cover is gone beyond this distance, m.
pub const FADE_END_M: f32 = 80.0;
/// Share of the tufts that survive the thinning between 50 m and the end of the fade.
pub const THIN_KEEP: f32 = 0.25;
/// Beyond this distance a tuft the shader has already thinned away is not even uploaded, m.
const CULL_THINNED_M: f32 = 58.0;
const _: () = assert!(FADE_START_M < CULL_THINNED_M && CULL_THINNED_M < FADE_END_M);
/// Distance band (m) over which a plant drops to half of its blades (keep in sync with
/// `smooth_cover.wgsl`).
pub const LOD_HALF_M: (f32, f32) = (8.0, 10.0);
/// Distance band (m) over which a plant drops to a quarter of its blades.
pub const LOD_QUARTER_M: (f32, f32) = (16.0, 18.0);
/// Shares of the blades drawn at the three levels of detail.
const LOD_SHARE: [f32; 3] = [1.0, 0.5, 0.25];
/// Largest widening of the surviving blades.
const LOD_MAX_GAIN: f32 = 2.0;
/// Most tufts alive at once.
pub const MAX_COVER_INSTANCES: usize = 40_000;
/// Edge of the spawn cell in voxels (0.4 m).
const CELL_VOXELS: i32 = 4;
/// The instance set is rebuilt when the camera moved this far, m.
const REBUILD_MOVE_M: f64 = 6.0;
/// Instances are gathered this far out so the set stays valid between rebuilds, m.
const GATHER_M: f64 = FADE_END_M as f64 + REBUILD_MOVE_M + 1.0;

/// The three kinds of ground cover.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoverKind {
    /// Grass tuft.
    Grass = 0,
    /// Wildflower.
    Flower = 1,
    /// Fern.
    Fern = 2,
    /// Tall wetland reed with cattail heads (placed on wet shorelines, see [`collect_cover`]).
    Reed = 3,
}

/// Kinds of cover.
pub const COVER_KINDS: usize = 4;

/// Level of detail an instance at distance `d_m` (when the set is built) is drawn with: the
/// shorter index ranges only once the camera cannot get back inside the band before the next
/// rebuild.
fn lod_level(d_m: f32) -> usize {
    let slack = REBUILD_MOVE_M as f32;
    if d_m >= LOD_QUARTER_M.1 + slack {
        2
    } else if d_m >= LOD_HALF_M.1 + slack {
        1
    } else {
        0
    }
}

/// The thinning rank of a tuft in `[0, 1)`, derived from its yaw (the shader computes the same).
fn thin_rank(yaw: f32) -> f32 {
    (yaw * 17.31).fract()
}

/// One spawn point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoverPoint {
    /// Base of the plant in world metres.
    pub pos_m: [f32; 3],
    /// Size factor (1 is a 0.35 m tuft).
    pub scale: f32,
    /// Rotation about the vertical axis, radians.
    pub yaw: f32,
    /// Linear RGB of the material, lightly varied.
    pub color: [f32; 3],
    /// Which mesh.
    pub kind: CoverKind,
}

fn hash(x: i32, y: i32, z: i32, salt: u32) -> u32 {
    let mut h = (x as u32).wrapping_mul(0x9E37_79B1)
        ^ (y as u32).wrapping_mul(0x85EB_CA6B)
        ^ (z as u32).wrapping_mul(0xC2B2_AE35)
        ^ salt.wrapping_mul(0x27D4_EB2F);
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
    h ^ (h >> 15)
}

fn unit(h: u32) -> f32 {
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// Spawn points of the cover voxels of chunk `pos`: one per 0.4 m cell, deterministic.
pub fn collect_cover<W: VoxelRead + ?Sized>(
    world: &W,
    table: &MaterialTable,
    pos: ChunkPos,
) -> Vec<CoverPoint> {
    let Some(ChunkSlot::Mixed(chunk)) = world.slot(pos) else {
        return Vec::new();
    };
    let is_cover = |v: cw_voxel::Voxel| table.cover_kind(v.material().index()).is_some();
    let mut best: BTreeMap<(i32, i32), (u32, CoverPoint)> = BTreeMap::new();
    for (bi, brick) in chunk.bricks() {
        let any = match brick {
            Brick::Uniform(v) => is_cover(*v),
            Brick::Palette(p) => p.entries().iter().any(|&v| is_cover(v)),
            Brick::Dense(_) => true,
        };
        if !any {
            continue;
        }
        let bo = cw_core::coords::chunk_brick_coords(bi).as_ivec3() * 8;
        for (local, v) in brick.iter() {
            let Some(kind) = table.cover_kind(v.material().index()) else {
                continue;
            };
            let p = pos.0 * CHUNK_SIZE + bo + local.as_ivec3();
            let below = world.get(VoxelPos::new(p.x, p.y - 1, p.z));
            if !table.entry(below.material().index()).solid {
                continue;
            }
            let above_same = world.get(VoxelPos::new(p.x, p.y + 1, p.z)).material() == v.material();
            let h = hash(p.x, p.y, p.z, 7);
            // Flowers and ferns win their cell more often than grass.
            let rank = if kind == CoverKind::Grass { h } else { h / 3 };
            let cell = (p.x.div_euclid(CELL_VOXELS), p.z.div_euclid(CELL_VOXELS));
            if best.get(&cell).is_some_and(|(r, _)| *r <= rank) {
                continue;
            }
            let c = table.entry(v.material().index()).color;
            let var = 0.88 + 0.24 * unit(hash(p.x, p.y, p.z, 11));
            let jitter = |salt| (unit(hash(p.x, p.y, p.z, salt)) - 0.5) * 0.28;
            let size =
                (0.8 + 0.5 * unit(hash(p.x, p.y, p.z, 13))) * if above_same { 1.5 } else { 1.0 };
            best.insert(
                cell,
                (
                    rank,
                    CoverPoint {
                        pos_m: [
                            (p.x as f32 + 0.5) * VOXEL_SIZE_M + jitter(17),
                            p.y as f32 * VOXEL_SIZE_M,
                            (p.z as f32 + 0.5) * VOXEL_SIZE_M + jitter(19),
                        ],
                        scale: size,
                        yaw: unit(hash(p.x, p.y, p.z, 23)) * std::f32::consts::TAU,
                        color: [c[0] * var, c[1] * var, c[2] * var],
                        kind,
                    },
                ),
            );
        }
    }
    let mut points: Vec<CoverPoint> = best.into_values().map(|(_, p)| p).collect();
    collect_reeds(world, table, pos, &mut points);
    points
}

/// Reeds and cattails on wet shorelines: loose-ground voxels (soil, sand, gravel; the granular
/// phase, never a material name) of this chunk with open air above, within two voxels of the open
/// surface of water. Like every cover point they are collected while the chunk meshes, so digging
/// the bank away re-meshes the chunk and the reeds go with it. One reed clump per 0.4 m cell at
/// most, thinned to about half, preferring the water's edge.
fn collect_reeds<W: VoxelRead + ?Sized>(
    world: &W,
    table: &MaterialTable,
    pos: ChunkPos,
    out: &mut Vec<CoverPoint>,
) {
    let Some(ChunkSlot::Mixed(chunk)) = world.slot(pos) else {
        return;
    };
    let liquid = |v: cw_voxel::Voxel| table.entry(v.material().index()).liquid;
    let mut best: BTreeMap<(i32, i32), (u32, CoverPoint)> = BTreeMap::new();
    for (bi, brick) in chunk.bricks() {
        let any = match brick {
            Brick::Uniform(v) => liquid(*v),
            Brick::Palette(p) => p.entries().iter().any(|&v| liquid(v)),
            Brick::Dense(_) => true,
        };
        if !any {
            continue;
        }
        let bo = cw_core::coords::chunk_brick_coords(bi).as_ivec3() * 8;
        for (local, v) in brick.iter() {
            if !liquid(v) {
                continue;
            }
            let w = pos.0 * CHUNK_SIZE + bo + local.as_ivec3();
            // Only the open surface of the water: air (neither ground nor water) above.
            let above = world.get(VoxelPos::new(w.x, w.y + 1, w.z));
            if liquid(above) || table.entry(above.material().index()).solid {
                continue;
            }
            for dz in -2i32..=2 {
                for dx in -2i32..=2 {
                    let dist = dx.abs().max(dz.abs());
                    if dist == 0 {
                        continue;
                    }
                    for dy in -1i32..=1 {
                        let q = w + cw_core::glam::IVec3::new(dx, dy, dz);
                        // The ground voxel must belong to this chunk (it owns its reeds).
                        if q.x.div_euclid(CHUNK_SIZE) != pos.0.x
                            || q.y.div_euclid(CHUNK_SIZE) != pos.0.y
                            || q.z.div_euclid(CHUNK_SIZE) != pos.0.z
                        {
                            continue;
                        }
                        let ground = world.get(VoxelPos::new(q.x, q.y, q.z)).material().index();
                        if !table.entry(ground).solid || !table.is_granular(ground) {
                            continue;
                        }
                        let up = world.get(VoxelPos::new(q.x, q.y + 1, q.z));
                        if table.entry(up.material().index()).solid || liquid(up) {
                            continue;
                        }
                        if unit(hash(q.x, q.y, q.z, 33)) >= 0.55 {
                            continue;
                        }
                        // Closer to the water wins the cell.
                        let rank = (hash(q.x, q.y, q.z, 31) >> 2) + ((dist as u32) << 29);
                        let cell = (q.x.div_euclid(CELL_VOXELS), q.z.div_euclid(CELL_VOXELS));
                        if best.get(&cell).is_some_and(|(r, _)| *r <= rank) {
                            continue;
                        }
                        let var = 0.85 + 0.3 * unit(hash(q.x, q.y, q.z, 35));
                        let jitter = |salt| (unit(hash(q.x, q.y, q.z, salt)) - 0.5) * 0.3;
                        best.insert(
                            cell,
                            (
                                rank,
                                CoverPoint {
                                    pos_m: [
                                        (q.x as f32 + 0.5) * VOXEL_SIZE_M + jitter(37),
                                        (q.y + 1) as f32 * VOXEL_SIZE_M,
                                        (q.z as f32 + 0.5) * VOXEL_SIZE_M + jitter(39),
                                    ],
                                    scale: 0.85 + 0.5 * unit(hash(q.x, q.y, q.z, 41)),
                                    yaw: unit(hash(q.x, q.y, q.z, 43)) * std::f32::consts::TAU,
                                    color: [0.17 * var, 0.27 * var, 0.07 * var],
                                    kind: CoverKind::Reed,
                                },
                            ),
                        );
                    }
                }
            }
        }
    }
    out.extend(best.into_values().map(|(_, p)| p));
}

/// One vertex of a cover mesh.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CoverVertex {
    /// Position, metres, base at the origin, y up.
    pub pos: [f32; 3],
    /// Unit normal.
    pub normal: [f32; 3],
    /// x: height fraction (0 base, 1 tip), y: part (0 blade or stem, 1 blossom card), z: position
    /// across the blade width (-1 left edge .. 1 right edge), w: unused for blades; for blossom
    /// cards z and w are the card coordinates in `[-1, 1]`.
    pub data: [f32; 4],
    /// Level of detail: x: rank in `[0, 1)` (the part is drawn while the share of blades kept at
    /// the distance exceeds it), y: half width of the strip here (m, 0 for cards), z and w: width
    /// gain of the survivors at the half and the quarter level.
    pub lod: [f32; 4],
}

/// A cover mesh.
#[derive(Clone, Debug, Default)]
pub struct CoverMesh {
    /// Vertices.
    pub vertices: Vec<CoverVertex>,
    /// Triangle list, sorted by rank (see [`CoverVertex::lod`]).
    pub indices: Vec<u32>,
    /// Indices drawn at each level of detail (all, half, quarter of the blades): prefixes of
    /// `indices`.
    pub lod_indices: [usize; 3],
    /// Rank given to the vertices being added.
    rank: f32,
}

impl CoverMesh {
    /// Number of triangles.
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    fn vert(&mut self, p: Vec3, n: Vec3, h: f32, part: f32, uv: [f32; 2], half_w: f32) -> u32 {
        self.vertices.push(CoverVertex {
            pos: p.to_array(),
            normal: n.normalize_or(Vec3::Y).to_array(),
            data: [h, part, uv[0], uv[1]],
            lod: [self.rank, half_w, 1.0, 1.0],
        });
        (self.vertices.len() - 1) as u32
    }

    /// Sorts the triangles by rank (stable) and fills in the level-of-detail index counts and the
    /// width gains: the survivors of a level widen by the square root of the area lost, at most
    /// [`LOD_MAX_GAIN`], which keeps most of the coverage without turning blades into ribbons.
    fn finish_lod(mut self) -> Self {
        let mut tris: Vec<[u32; 3]> = self
            .indices
            .chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]])
            .collect();
        let rank = |t: &[u32; 3]| self.vertices[t[0] as usize].lod[0];
        tris.sort_by(|a, b| rank(a).total_cmp(&rank(b)));
        let area = |t: &[u32; 3]| {
            let p = |i: u32| Vec3::from_array(self.vertices[i as usize].pos);
            0.5 * (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).length()
        };
        let total: f32 = tris.iter().map(area).sum();
        let mut gains = [1.0f32; 3];
        for (level, &share) in LOD_SHARE.iter().enumerate() {
            let kept: Vec<&[u32; 3]> = tris.iter().filter(|t| rank(t) < share).collect();
            self.lod_indices[level] = kept.len() * 3;
            let kept_area: f32 = kept.iter().map(|t| area(t)).sum();
            gains[level] = (total / kept_area.max(1.0e-9))
                .sqrt()
                .clamp(1.0, LOD_MAX_GAIN);
        }
        for v in &mut self.vertices {
            v.lod[2] = gains[1];
            v.lod[3] = gains[2];
        }
        self.indices = tris.into_iter().flatten().collect();
        self
    }

    /// A strip along `path` (points, half widths) in the plane spanned by `side`.
    fn strip(&mut self, path: &[(Vec3, f32)], side: Vec3, part: f32, top: f32) {
        self.strip_h(path, side, part, 0.0, top);
    }

    /// Like [`Self::strip`] with the height fraction running from `h0` to `h1` along the path.
    fn strip_h(&mut self, path: &[(Vec3, f32)], side: Vec3, part: f32, h0: f32, h1: f32) {
        let n = side.cross(Vec3::Y).normalize_or(Vec3::X);
        let last = path.len() - 1;
        let mut prev: Option<(u32, u32)> = None;
        for (k, &(p, w)) in path.iter().enumerate() {
            let h = h0 + k as f32 / last as f32 * (h1 - h0);
            let l = self.vert(p - side * w, n, h, part, [-1.0, 0.0], w);
            let r = self.vert(p + side * w, n, h, part, [1.0, 0.0], w);
            if let Some((pl, pr)) = prev {
                self.indices.extend([pl, pr, l, pr, r, l]);
            }
            prev = Some((l, r));
        }
    }
}

/// A grass tuft: eight slender, curved blades in three height tiers (short dense base blades,
/// mid blades, two tall arching blades), 32 triangles. The level of detail keeps the tall blades
/// longest (16 triangles at half, 8 at a quarter).
pub fn grass_mesh() -> CoverMesh {
    let mut m = CoverMesh::default();
    // Blades from the tallest down: the rank order of the level of detail.
    const RANK_ORDER: [usize; 8] = [7, 6, 4, 5, 3, 1, 0, 2];
    // (height, lean) per blade; the yaw spreads the blades with the golden angle.
    const BLADES: [(f32, f32); 8] = [
        (0.13, 0.04),
        (0.16, 0.05),
        (0.12, 0.04),
        (0.25, 0.09),
        (0.29, 0.11),
        (0.27, 0.10),
        (0.40, 0.17),
        (0.46, 0.20),
    ];
    for (k, &(height, lean)) in BLADES.iter().enumerate() {
        m.rank = RANK_ORDER.iter().position(|&r| r == k).unwrap_or(0) as f32 / BLADES.len() as f32;
        let a = k as f32 * 2.399_963;
        let (dir, side) = (
            Vec3::new(a.cos(), 0.0, a.sin()),
            Vec3::new(-a.sin(), 0.0, a.cos()),
        );
        // A little base offset so the blades do not all start from one point.
        let base = dir * (0.012 * (k % 3) as f32);
        let path: Vec<(Vec3, f32)> = (0..3)
            .map(|i| {
                let t = i as f32 / 2.0;
                (
                    base + dir * (lean * t * t) + Vec3::Y * (height * t),
                    0.0065 * (1.0 - 0.85 * t * t) + 0.0007,
                )
            })
            .collect();
        m.strip(&path, side, 0.0, 1.0);
    }
    m.finish_lod()
}

/// A wildflower: stem, two leaves and a petal-card blossom (16 triangles). The level of detail
/// drops the leaves (one at half, both at a quarter); the stem and the blossom stay.
pub fn flower_mesh() -> CoverMesh {
    let mut m = CoverMesh::default();
    let stem: Vec<(Vec3, f32)> = (0..4)
        .map(|i| {
            let t = i as f32 / 3.0;
            (Vec3::new(0.02 * t * t, 0.34 * t, 0.0), 0.006)
        })
        .collect();
    m.strip(&stem, Vec3::Z, 0.0, 0.9);
    for (a, h, rank) in [
        (0.0f32, 0.09f32, 0.5f32),
        (std::f32::consts::PI, 0.15, 0.25),
    ] {
        m.rank = rank;
        let dir = Vec3::new(a.cos(), 0.0, a.sin());
        let side = Vec3::new(-a.sin(), 0.0, a.cos());
        let path = [
            (Vec3::new(0.0, h, 0.0), 0.004),
            (dir * 0.05 + Vec3::Y * (h + 0.04), 0.016),
            (dir * 0.10 + Vec3::Y * (h + 0.05), 0.002),
        ];
        m.strip(&path, side, 0.0, 0.4);
    }
    // Blossom: an alpha-tested petal card (the shader cuts 5 to 8 radial petals and a pollen
    // centre out of it), tilted outward on top of the stem.
    m.rank = 0.0;
    let c = Vec3::new(0.02, 0.35, 0.0);
    let tilt = 0.55f32;
    let right = Vec3::Z;
    let up = Vec3::new(tilt.sin(), tilt.cos(), 0.0).normalize();
    // Card plane spanned by `right` and the tilted forward axis.
    let fwd = right.cross(up).normalize();
    let normal = up;
    let r = 0.062;
    let quad: Vec<u32> = [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
        .into_iter()
        .map(|(u, v)| {
            m.vert(
                c + right * (u * r) + fwd * (v * r) + up * 0.01,
                normal,
                1.0,
                1.0,
                [u, v],
                0.0,
            )
        })
        .collect();
    m.indices
        .extend([quad[0], quad[1], quad[2], quad[0], quad[2], quad[3]]);
    m.finish_lod()
}

/// A fern: four arched, radiating fronds (24 triangles). It keeps all of them at every level of
/// detail: a two-frond fern no longer reads as a rosette.
pub fn fern_mesh() -> CoverMesh {
    let mut m = CoverMesh::default();
    for k in 0..4 {
        let a = k as f32 * std::f32::consts::FRAC_PI_2 + 0.4;
        let (dir, side) = (
            Vec3::new(a.cos(), 0.0, a.sin()),
            Vec3::new(-a.sin(), 0.0, a.cos()),
        );
        let path: Vec<(Vec3, f32)> = (0..4)
            .map(|i| {
                let t = i as f32 / 3.0;
                let arch = (std::f32::consts::PI * 0.62 * t).sin();
                (
                    dir * (0.30 * t) + Vec3::Y * (0.06 + 0.26 * arch - 0.08 * t * t * t),
                    0.012 + 0.05 * (std::f32::consts::PI * t.powf(0.8)).sin(),
                )
            })
            .collect();
        m.strip(&path, side, 0.0, 1.0);
    }
    m.finish_lod()
}

/// A reed clump: nine slender arching blades 0.9 to 1.5 m tall (two to three times the meadow
/// grass) and three straight stalks that end in dark brown cattail heads (crossed strips, part 2).
pub fn reed_mesh() -> CoverMesh {
    let mut m = CoverMesh::default();
    // (height, lean) per blade.
    const BLADES: [(f32, f32); 9] = [
        (0.95, 0.18),
        (1.05, 0.24),
        (0.9, 0.16),
        (1.2, 0.3),
        (1.1, 0.26),
        (1.35, 0.34),
        (1.25, 0.3),
        (1.5, 0.4),
        (1.0, 0.2),
    ];
    for (k, &(height, lean)) in BLADES.iter().enumerate() {
        let a = k as f32 * 2.399_963;
        let (dir, side) = (
            Vec3::new(a.cos(), 0.0, a.sin()),
            Vec3::new(-a.sin(), 0.0, a.cos()),
        );
        let base = dir * (0.02 * (k % 3) as f32);
        let path: Vec<(Vec3, f32)> = (0..4)
            .map(|i| {
                let t = i as f32 / 3.0;
                (
                    base + dir * (lean * t * t * t) + Vec3::Y * (height * t),
                    0.0075 * (1.0 - 0.9 * t * t) + 0.0006,
                )
            })
            .collect();
        m.strip(&path, side, 0.0, 1.0);
    }
    // Cattails: a stiff stalk with a sausage-shaped head near the top.
    for (k, &(height, a)) in [(1.35f32, 0.5f32), (1.5, 2.4), (1.25, 4.3)]
        .iter()
        .enumerate()
    {
        let lean = Vec3::new(a.cos(), 0.0, a.sin()) * (0.05 + 0.03 * k as f32);
        let at = |t: f32| lean * t * t + Vec3::Y * (height * t);
        let stalk: Vec<(Vec3, f32)> = (0..4)
            .map(|i| (at(i as f32 / 3.0), 0.0055 - 0.0025 * i as f32 / 3.0))
            .collect();
        m.strip(&stalk, Vec3::new(-a.sin(), 0.0, a.cos()), 0.0, 0.9);
        // Head: two crossed strips from 66 % to 88 % of the stalk, fattest in the middle.
        let head: Vec<(Vec3, f32)> = [
            (0.66f32, 0.012f32),
            (0.72, 0.019),
            (0.8, 0.019),
            (0.88, 0.008),
        ]
        .iter()
        .map(|&(t, w)| (at(t), w))
        .collect();
        for side in [Vec3::X, Vec3::Z] {
            m.strip_h(&head, side, 2.0, 0.66, 0.88);
        }
    }
    // Reeds are few and tall: every part is kept at every level.
    m.finish_lod()
}

/// Per-instance data: position and scale, colour and yaw.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CoverInstGpu {
    pos_scale: [f32; 4],
    color_yaw: [f32; 4],
}

const VERTEX_ATTRS: [wgpu::VertexAttribute; 4] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x4, 5 => Float32x4];
const INSTANCE_ATTRS: [wgpu::VertexAttribute; 2] =
    wgpu::vertex_attr_array![3 => Float32x4, 4 => Float32x4];

/// What the last prepared frame holds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct CoverStats {
    /// Instances alive per kind.
    pub instances: [usize; COVER_KINDS],
    /// Triangles of all instances.
    pub triangles: u64,
    /// GPU bytes.
    pub bytes: u64,
}

/// The ground cover renderer.
pub(crate) struct CoverGpu {
    meshes: Vec<GpuMesh>,
    /// Indices of each kind's mesh at the three levels of detail.
    lod_indices: [[u32; 3]; COVER_KINDS],
    buckets: [Bucket; COVER_KINDS],
    /// Instances of each kind at each level of detail (consecutive ranges of its bucket).
    lod_instances: [[u32; 3]; COVER_KINDS],
    pipeline: wgpu::RenderPipeline,
    points: BTreeMap<ChunkPos, Vec<CoverPoint>>,
    dirty: bool,
    built_at: Option<DVec3>,
    stats: CoverStats,
}

/// WGSL of the cover pass: the terrain and tree helpers plus the cover entry points.
pub(crate) fn cover_wgsl(trees_main: &str) -> String {
    format!("{trees_main}\n{COVER_WGSL}")
}

impl CoverGpu {
    pub(crate) fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        samples: u32,
        trees_main_wgsl: &str,
        frame_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth cover"),
            source: wgpu::ShaderSource::Wgsl(cover_wgsl(trees_main_wgsl).into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth cover"),
            bind_group_layouts: &[Some(frame_bgl)],
            immediate_size: 0,
        });
        let layouts = [
            wgpu::VertexBufferLayout {
                array_stride: size_of::<CoverVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &VERTEX_ATTRS,
            },
            wgpu::VertexBufferLayout {
                array_stride: size_of::<CoverInstGpu>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &INSTANCE_ATTRS,
            },
        ];
        let color_target = crate::renderer::opaque_targets(format);
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth cover"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_cover"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &layouts,
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: samples,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_cover"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &color_target,
            }),
            multiview_mask: None,
            cache: None,
        });
        let built = [grass_mesh(), flower_mesh(), fern_mesh(), reed_mesh()];
        let lod_indices = [0, 1, 2, 3].map(|i| built[i].lod_indices.map(|n| n as u32));
        let meshes = built
            .iter()
            .map(|m| {
                upload_mesh(
                    device,
                    bytemuck::cast_slice(&m.vertices),
                    bytemuck::cast_slice(&m.indices),
                    m.indices.len() as u32,
                    m.triangle_count() as u64,
                    (m.vertices.len() * size_of::<CoverVertex>() + m.indices.len() * 4) as u64,
                )
            })
            .collect();
        Self {
            meshes,
            lod_indices,
            buckets: Default::default(),
            lod_instances: [[0; 3]; COVER_KINDS],
            pipeline,
            points: BTreeMap::new(),
            dirty: false,
            built_at: None,
            stats: CoverStats::default(),
        }
    }

    /// Sets the spawn points of a chunk (empty removes it).
    pub(crate) fn set_chunk(&mut self, pos: ChunkPos, points: Vec<CoverPoint>) {
        if points.is_empty() {
            self.dirty |= self.points.remove(&pos).is_some();
        } else {
            self.points.insert(pos, points);
            self.dirty = true;
        }
    }

    pub(crate) fn clear(&mut self) {
        if !self.points.is_empty() {
            self.points.clear();
            self.dirty = true;
        }
    }

    /// Rebuilds the instance buffers when the points changed or the camera moved far enough.
    pub(crate) fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, cam: DVec3) {
        let moved = self
            .built_at
            .is_none_or(|at| (at - cam).length() > REBUILD_MOVE_M);
        if !self.dirty && !moved {
            return;
        }
        self.dirty = false;
        self.built_at = Some(cam);
        let chunk_m = f64::from(CHUNK_SIZE as f32 * VOXEL_SIZE_M);
        let mut found: Vec<(f32, CoverPoint)> = Vec::new();
        for (pos, points) in &self.points {
            let c = (pos.0.as_dvec3() + DVec3::splat(0.5)) * chunk_m;
            if (c - cam).length() > GATHER_M + chunk_m {
                continue;
            }
            for p in points {
                let d = (DVec3::new(
                    f64::from(p.pos_m[0]),
                    f64::from(p.pos_m[1]),
                    f64::from(p.pos_m[2]),
                ) - cam)
                    .length();
                // Tufts the shader has thinned to nothing at this distance are not uploaded.
                let thinned = d > f64::from(CULL_THINNED_M) && thin_rank(p.yaw) >= THIN_KEEP + 0.06;
                if d <= GATHER_M && !thinned {
                    found.push((d as f32, *p));
                }
            }
        }
        if found.len() > MAX_COVER_INSTANCES {
            found.select_nth_unstable_by(MAX_COVER_INSTANCES, |a, b| a.0.total_cmp(&b.0));
            found.truncate(MAX_COVER_INSTANCES);
        }
        // Group by level of detail, then sort for a deterministic order (the select above is not
        // stable).
        found.sort_by(|a, b| {
            lod_level(a.0).cmp(&lod_level(b.0)).then(
                a.1.pos_m
                    .partial_cmp(&b.1.pos_m)
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
        });
        let mut lists: [Vec<CoverInstGpu>; COVER_KINDS] = Default::default();
        let mut lod_instances = [[0u32; 3]; COVER_KINDS];
        for (d, p) in &found {
            lists[p.kind as usize].push(CoverInstGpu {
                pos_scale: [p.pos_m[0], p.pos_m[1], p.pos_m[2], p.scale],
                color_yaw: [p.color[0], p.color[1], p.color[2], p.yaw],
            });
            lod_instances[p.kind as usize][lod_level(*d)] += 1;
        }
        self.lod_instances = lod_instances;
        let mut stats = CoverStats::default();
        for (k, list) in lists.iter().enumerate() {
            self.upload(device, queue, k, list);
            stats.instances[k] = list.len();
            for (&n, &indices) in lod_instances[k].iter().zip(&self.lod_indices[k]) {
                stats.triangles += u64::from(n) * u64::from(indices / 3);
            }
        }
        stats.bytes = self.meshes.iter().map(|m| m.bytes).sum::<u64>()
            + self.buckets.iter().map(Bucket::bytes).sum::<u64>();
        self.stats = stats;
    }

    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        k: usize,
        list: &[CoverInstGpu],
    ) {
        let bucket = &mut self.buckets[k];
        bucket.upload_bytes(
            device,
            queue,
            bytemuck::cast_slice(list),
            list.len(),
            size_of::<CoverInstGpu>(),
        );
    }

    pub(crate) fn stats(&self) -> CoverStats {
        self.stats
    }

    pub(crate) fn draw(&self, pass: &mut wgpu::RenderPass<'_>, frame_bind: &wgpu::BindGroup) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, frame_bind, &[]);
        for (k, bucket) in self.buckets.iter().enumerate() {
            let mut start = 0;
            for level in 0..3 {
                let n = self.lod_instances[k][level];
                let indices = self.lod_indices[k][level];
                draw_instanced_prefix(pass, &self.meshes[k], indices, bucket, start..start + n);
                start += n;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_data::MaterialRegistry;
    use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};

    #[test]
    fn mesh_budgets_and_validity() {
        for (m, lo, hi) in [
            (grass_mesh(), 30, 40),
            (flower_mesh(), 12, 16),
            (fern_mesh(), 20, 26),
            (reed_mesh(), 90, 120),
        ] {
            let t = m.triangle_count();
            assert!((lo..=hi).contains(&t), "{t}");
            let n = m.vertices.len() as u32;
            assert!(m.indices.iter().all(|&i| i < n));
            assert!(
                m.vertices
                    .iter()
                    .all(|v| v.pos.iter().all(|c| c.is_finite()))
            );
        }
    }

    #[test]
    fn cover_voxels_on_ground_spawn_one_tuft_per_cell() {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let table = MaterialTable::from_registry(&reg);
        let find = |shape| {
            reg.iter()
                .find(|(_, m)| m.detail.micro_shape == shape)
                .map(|(id, _)| id)
                .expect("material")
        };
        let grass = find(cw_data::MicroShape::Grass);
        let rock = reg
            .iter()
            .find(|(_, m)| {
                matches!(m.phase, cw_data::Phase::Solid)
                    && m.detail.micro_shape == cw_data::MicroShape::None
            })
            .map(|(id, _)| id)
            .expect("rock");
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(64, 64, 64),
        ));
        world.mark_loaded_air(ChunkPos::new(0, 0, 0));
        // Rock floor at y = 9, grass on every voxel of an 8 x 8 patch above it.
        for x in 0..32 {
            for z in 0..32 {
                world.set(VoxelPos::new(x, 9, z), Voxel::from_material(rock));
            }
        }
        for x in 0..8 {
            for z in 0..8 {
                world.set(VoxelPos::new(x, 10, z), Voxel::from_material(grass));
            }
        }
        let points = collect_cover(&world, &table, ChunkPos::new(0, 0, 0));
        // 8 x 8 voxels = 2 x 2 cells of 4 x 4 voxels.
        assert_eq!(points.len(), 4, "{points:?}");
        assert!(points.iter().all(|p| (p.pos_m[1] - 1.0).abs() < 1.0e-4));
        assert_eq!(
            points,
            collect_cover(&world, &table, ChunkPos::new(0, 0, 0))
        );
        // Grass floating over air spawns nothing.
        world.set(VoxelPos::new(0, 9, 0), Voxel::AIR);
        world.set(VoxelPos::new(1, 9, 0), Voxel::AIR);
        world.set(VoxelPos::new(0, 9, 1), Voxel::AIR);
        world.set(VoxelPos::new(1, 9, 1), Voxel::AIR);
        let fewer = collect_cover(&world, &table, ChunkPos::new(0, 0, 0));
        assert!(fewer.len() <= 4);
    }

    #[test]
    fn reeds_grow_on_wet_shores_and_vanish_with_the_bank() {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let table = MaterialTable::from_registry(&reg);
        let (sand, water) = (
            reg.id_of("sand").expect("sand"),
            reg.id_of("water").expect("water"),
        );
        let rock = reg.id_of("granite").expect("granite");
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(64, 64, 64),
        ));
        world.mark_loaded_air(ChunkPos::new(0, 0, 0));
        // Sand to y = 9; the left half (x < 16) is a pond filled to y = 9 (water at row 9 over
        // a sand bed at 8), the right half dry sand. Granite strip at x = 22..26 for contrast.
        for x in 0..32 {
            for z in 0..32 {
                let ground = if (22..26).contains(&x) { rock } else { sand };
                for y in 0..9 {
                    world.set(VoxelPos::new(x, y, z), Voxel::from_material(ground));
                }
                if x < 16 {
                    world.set(VoxelPos::new(x, 9, z), Voxel::from_material(water));
                } else if !(22..26).contains(&x) {
                    world.set(VoxelPos::new(x, 9, z), Voxel::from_material(sand));
                }
            }
        }
        let reeds = |w: &VoxelWorld| -> Vec<CoverPoint> {
            collect_cover(w, &table, ChunkPos::new(0, 0, 0))
                .into_iter()
                .filter(|p| p.kind == CoverKind::Reed)
                .collect()
        };
        let found = reeds(&world);
        assert!(!found.is_empty(), "no reeds on the shore");
        // Deterministic, and only on the first two sand voxels of the shore (x = 1.6 to 1.8 m,
        // jitter included); none over the granite or far inland.
        assert_eq!(found, reeds(&world));
        for p in &found {
            assert!((1.45..=1.95).contains(&p.pos_m[0]), "{p:?}");
        }
        // Dig the whole shore strip away: the reeds go with it.
        for x in 0..32 {
            for z in 0..32 {
                if x >= 16 {
                    for y in 5..10 {
                        world.set(VoxelPos::new(x, y, z), Voxel::AIR);
                    }
                }
            }
        }
        for p in reeds(&world) {
            // Whatever remains must stand on ground that still exists.
            let (vx, vz) = (
                (p.pos_m[0] / VOXEL_SIZE_M) as i32,
                (p.pos_m[2] / VOXEL_SIZE_M) as i32,
            );
            let top = (0..16).rev().find(|&y| {
                table
                    .entry(world.get(VoxelPos::new(vx, y, vz)).material().index())
                    .solid
            });
            assert!(
                top.is_some_and(|y| p.pos_m[1] < (y + 1) as f32 * VOXEL_SIZE_M + 0.15),
                "{p:?}"
            );
        }
    }

    #[test]
    fn levels_of_detail_are_rank_sorted_prefixes() {
        for (m, half, quarter) in [
            (grass_mesh(), 16, 8),
            (flower_mesh(), 12, 8),
            (fern_mesh(), 24, 24),
        ] {
            let tris = m.triangle_count();
            assert_eq!(m.lod_indices, [tris * 3, half * 3, quarter * 3]);
            // Ranks never decrease along the index buffer, so every level is a prefix.
            let ranks: Vec<f32> = m
                .indices
                .chunks_exact(3)
                .map(|t| m.vertices[t[0] as usize].lod[0])
                .collect();
            assert!(ranks.windows(2).all(|w| w[0] <= w[1]), "{ranks:?}");
            for v in &m.vertices {
                assert!((1.0..=LOD_MAX_GAIN).contains(&v.lod[2]) && v.lod[2] <= v.lod[3]);
            }
        }
        // The tufts keep their tallest blades longest.
        let g = grass_mesh();
        let tallest = |n: usize| {
            g.indices[..n]
                .iter()
                .map(|&i| g.vertices[i as usize].pos[1])
                .fold(0.0f32, f32::max)
        };
        assert!(tallest(g.lod_indices[2]) > 0.4);
        // Ferns and reeds keep everything.
        for r in [fern_mesh(), reed_mesh()] {
            assert_eq!(r.lod_indices, [r.indices.len(); 3]);
            assert!(
                r.vertices
                    .iter()
                    .all(|v| v.lod[2] == 1.0 && v.lod[3] == 1.0)
            );
        }
        // Instances switch to the short ranges only beyond the band plus the rebuild slack.
        assert_eq!(lod_level(LOD_HALF_M.1 + REBUILD_MOVE_M as f32 - 0.1), 0);
        assert_eq!(lod_level(LOD_HALF_M.1 + REBUILD_MOVE_M as f32), 1);
        assert_eq!(lod_level(LOD_QUARTER_M.1 + REBUILD_MOVE_M as f32), 2);
    }

    #[test]
    fn thinning_keeps_about_a_quarter() {
        let kept = (0..10_000)
            .filter(|&i| thin_rank(i as f32 * 0.000_628) < THIN_KEEP + 0.06)
            .count();
        assert!((2700..3600).contains(&kept), "{kept}");
    }

    #[test]
    fn the_cover_shader_validates() {
        let terrain = include_str!("../assets/shaders/smooth_terrain.wgsl");
        let src = cover_wgsl(&crate::trees::main_wgsl(terrain));
        let module = naga::front::wgsl::parse_str(&src).expect("parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validate");
    }
}
