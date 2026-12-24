//! Landscape scatter: angular boulders, cliff-foot talus, fallen logs, snags and woody shrubs
//! that stand on the live voxel surface.
//!
//! * **Rules** are data (`assets/data/scatter.ron`, [`cw_data::ScatterRegistry`]); nothing here
//!   names a material or a rule.
//! * **Placement** ([`collect_scatter`]) runs next to `collect_cover` whenever a chunk meshes. Each
//!   chunk is split into 0.4 m cells; per rule a cell rolls a hash of its jittered column *and the
//!   height of the surface voxel in it*, so digging the supporting voxel changes the roll and the
//!   item is gone after the re-mesh (it never floats). Suitability (surface material, slope, water
//!   and steep faces nearby) is read from the voxels.
//! * **Meshes** are procedural: boulders are icospheres cut by random planes (flat faces, crisp
//!   edges, crevice shading) in three variants with two levels of detail; logs, snags and shrubs
//!   reuse the botanical tube and leaf-card builder.
//! * **Drawing** is one instanced draw per mesh with the shader in `smooth_scatter.wgsl`;
//!   boulders, logs and snags also cast shadows into the two nearest cascades. Instances are
//!   gathered each frame: distance culled past [`CULL_DISTANCE_M`] and frustum culled per chunk.

use crate::botanical::{BotMesh, Mesher};
use crate::frustum::Frustum;
use crate::mesher::MaterialTable;
use crate::trees::{Bucket, GpuMesh, draw_instanced, upload_mesh};
use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::{DVec3, Mat4, Quat, Vec2, Vec3};
use cw_core::rng::Pcg32;
use cw_data::{ResolvedScatterRule, ScatterKind};
use cw_voxel::{ChunkSlot, VoxelWorld};
use std::collections::BTreeMap;
use std::f32::consts::TAU;

const SCATTER_WGSL: &str = include_str!("../assets/shaders/smooth_scatter.wgsl");
const SHADOW_WGSL: &str = include_str!("../assets/shaders/smooth_scatter_shadow.wgsl");

/// Items are culled (and shrunk away) beyond this distance, m.
pub const CULL_DISTANCE_M: f32 = 120.0;
/// Items cast shadows into the near cascades only within this distance, m.
const SHADOW_DISTANCE_M: f32 = 90.0;
/// Boulders switch to their coarse mesh beyond this distance, m.
const LOD1_START_M: f32 = 40.0;
/// Most instances drawn at once.
const MAX_INSTANCES: usize = 30_000;
/// Edge of a placement cell in voxels (0.4 m).
const CELL_VOXELS: i32 = 4;
/// Cells per chunk edge.
const CELLS: i32 = CHUNK_SIZE / CELL_VOXELS;
/// Area of one placement cell, m^2.
const CELL_AREA_M2: f32 = (CELL_VOXELS as f32 * VOXEL_SIZE_M) * (CELL_VOXELS as f32 * VOXEL_SIZE_M);
/// Slopes steeper than this count as a steep face for `near_steep_m` (degrees).
const STEEP_DEG: f32 = 50.0;
/// Number of boulder variants.
pub const BOULDER_VARIANTS: usize = 3;
/// Mesh slots: boulders (3 variants at LOD 0, then at LOD 1), log, snag, shrub.
const MESH_COUNT: usize = 2 * BOULDER_VARIANTS + 3;
const MESH_LOG: usize = 2 * BOULDER_VARIANTS;
const MESH_SNAG: usize = MESH_LOG + 1;
const MESH_SHRUB: usize = MESH_SNAG + 1;

/// Vertex part: bare rock.
pub const PART_ROCK: f32 = 0.0;
/// Vertex part: bark (wood tube).
pub const PART_BARK: f32 = 1.0;
/// Vertex part: alpha-tested leaf card.
pub const PART_LEAF: f32 = 2.0;
/// Vertex part: broken wood end.
pub const PART_CUT: f32 = 3.0;

// ---- Meshes ----

/// One vertex of a scatter mesh (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ScatterVertex {
    /// Position in metres, base of the prop at the origin, y up.
    pub pos: [f32; 3],
    /// Unit normal.
    pub normal: [f32; 3],
    /// Bark (u around, v metres along), leaf-card or cut-face coordinates.
    pub uv: [f32; 2],
    /// x: part (`PART_*`), y: ambient factor (crevice AO of rock, tint of leaves), z: leaf style
    /// layer, w: unused.
    pub data: [f32; 4],
}

/// A scatter mesh.
#[derive(Clone, Debug, Default)]
pub struct ScatterMesh {
    /// Vertices.
    pub vertices: Vec<ScatterVertex>,
    /// Triangle list.
    pub indices: Vec<u32>,
}

impl ScatterMesh {
    /// Number of triangles.
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Lowest and highest point.
    pub fn bounds(&self) -> (Vec3, Vec3) {
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        for v in &self.vertices {
            lo = lo.min(Vec3::from(v.pos));
            hi = hi.max(Vec3::from(v.pos));
        }
        (lo, hi)
    }

    /// A flat triangle (three own vertices).
    fn flat_tri(&mut self, p: [Vec3; 3], uv: [Vec2; 3], part: f32, aux: [f32; 3]) {
        let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or(Vec3::Y);
        let base = self.vertices.len() as u32;
        for k in 0..3 {
            self.vertices.push(ScatterVertex {
                pos: p[k].to_array(),
                normal: n.to_array(),
                uv: uv[k].to_array(),
                data: [part, aux[k], 0.0, 0.0],
            });
        }
        self.indices.extend([base, base + 1, base + 2]);
    }

    /// Appends a botanical mesh (positions already in metres).
    fn append_bot(&mut self, m: &BotMesh) {
        let base = self.vertices.len() as u32;
        for v in &m.vertices {
            let n = Vec3::new(
                f32::from(v.normal[0]),
                f32::from(v.normal[1]),
                f32::from(v.normal[2]),
            )
            .normalize_or(Vec3::Y);
            let leaf = v.extra[0] > 128;
            self.vertices.push(ScatterVertex {
                pos: v.pos,
                normal: n.to_array(),
                uv: v.uv,
                data: [
                    if leaf { PART_LEAF } else { PART_BARK },
                    f32::from(v.extra[2]) / 255.0 * 1.25,
                    f32::from(v.extra[1]),
                    0.0,
                ],
            });
        }
        self.indices.extend(m.indices.iter().map(|&i| i + base));
    }

    /// A broken wood end: a rim ring (`rim`, the end ring of a tube) closed by a splintered
    /// two-ring cap that bulges along `axis` by up to `splinter` metres.
    fn cut_end(
        &mut self,
        centre: Vec3,
        axis: Vec3,
        radius: f32,
        sides: usize,
        splinter: f32,
        seed: u32,
    ) {
        let u = axis.any_orthonormal_vector();
        let w = axis.cross(u);
        let ring = |k: usize, r: f32| {
            let a = k as f32 / sides as f32 * TAU;
            centre + (u * a.cos() + w * a.sin()) * r
        };
        let jag = |k: usize| unit(hash(k as i32, seed as i32, 3, 9));
        let inner = |k: usize| ring(k, radius * 0.5) + axis * (splinter * (0.15 + 0.85 * jag(k)));
        let tip = centre + axis * (splinter * 1.1);
        let uv =
            |p: Vec3| Vec2::new(p.dot(u), p.dot(w)) / radius.max(1.0e-3) * 0.5 + Vec2::splat(0.5);
        for k in 0..sides {
            let k1 = (k + 1) % sides;
            let (r0, r1) = (ring(k, radius), ring(k1, radius));
            let (i0, i1) = (inner(k), inner(k1));
            let c = |p: Vec3| uv(p - centre);
            self.flat_tri([r0, r1, i1], [c(r0), c(r1), c(i1)], PART_CUT, [1.0; 3]);
            self.flat_tri([r0, i1, i0], [c(r0), c(i1), c(i0)], PART_CUT, [1.0; 3]);
            self.flat_tri([i0, i1, tip], [c(i0), c(i1), c(tip)], PART_CUT, [1.0; 3]);
        }
        // Face the triangles outwards (away from the tube).
        let n = self.indices.len();
        for t in (n - sides * 9..n).step_by(3) {
            let (a, b, c) = (
                Vec3::from(self.vertices[self.indices[t] as usize].pos),
                Vec3::from(self.vertices[self.indices[t + 1] as usize].pos),
                Vec3::from(self.vertices[self.indices[t + 2] as usize].pos),
            );
            if (b - a).cross(c - a).dot(axis) < 0.0 {
                self.indices.swap(t + 1, t + 2);
                for k in 0..3 {
                    let v = &mut self.vertices[self.indices[t + k] as usize];
                    v.normal = (-Vec3::from(v.normal)).to_array();
                }
            }
        }
    }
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

/// A unit icosphere subdivided `level` times: positions and triangles.
fn icosphere(level: u32) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let t = (1.0 + 5.0f32.sqrt()) * 0.5;
    let mut v: Vec<Vec3> = [
        (-1.0, t, 0.0),
        (1.0, t, 0.0),
        (-1.0, -t, 0.0),
        (1.0, -t, 0.0),
        (0.0, -1.0, t),
        (0.0, 1.0, t),
        (0.0, -1.0, -t),
        (0.0, 1.0, -t),
        (t, 0.0, -1.0),
        (t, 0.0, 1.0),
        (-t, 0.0, -1.0),
        (-t, 0.0, 1.0),
    ]
    .iter()
    .map(|&(x, y, z)| Vec3::new(x, y, z).normalize())
    .collect();
    let mut f: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for _ in 0..level {
        let mut mid: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut next = Vec::with_capacity(f.len() * 4);
        let mut midpoint = |a: u32, b: u32, v: &mut Vec<Vec3>| -> u32 {
            let key = (a.min(b), a.max(b));
            *mid.entry(key).or_insert_with(|| {
                v.push(((v[a as usize] + v[b as usize]) * 0.5).normalize());
                (v.len() - 1) as u32
            })
        };
        for &[a, b, c] in &f {
            let (ab, bc, ca) = (
                midpoint(a, b, &mut v),
                midpoint(b, c, &mut v),
                midpoint(c, a, &mut v),
            );
            next.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        f = next;
    }
    (v, f)
}

/// One boulder: an icosphere shrunk onto the convex polytope of [`cw_data::FacetedRock`] (flat
/// rock faces, sharp edges), with a little chip noise and crevice shading at the edges between
/// faces. `variant` picks the rock; the base rests on y = 0, about 1 m wide. The same polytope is
/// what worldgen stamps for physical boulders (ADR 0009), so proxy and voxels agree.
pub fn boulder_mesh(variant: usize, lod: u32) -> ScatterMesh {
    let rock = cw_data::FacetedRock::variant(variant);
    let (squash, seed) = (rock.squash(), rock.seed());
    let (dirs, faces) = icosphere(if lod == 0 { 3 } else { 1 });
    // Radius along each direction, and the gap to the second-nearest plane (small at edges).
    let shaped: Vec<(Vec3, f32)> = dirs
        .iter()
        .map(|&p| {
            let (r, gap) = rock.radial(p);
            let chip = 1.0
                + 0.012
                    * (unit(hash(
                        (p.x * 977.0) as i32,
                        (p.y * 977.0) as i32,
                        (p.z * 977.0) as i32,
                        seed,
                    )) - 0.5);
            (p * r * chip * squash * 0.5, gap)
        })
        .collect();
    // Both levels rest on the polytope's own lowest point, so they sit where the stamp sits.
    let min_y = -rock.lift_m();
    let mut m = ScatterMesh::default();
    for [a, b, c] in faces {
        let lift = Vec3::new(0.0, -min_y, 0.0);
        let p = [a, b, c].map(|i| shaped[i as usize].0 + lift);
        let ao = [a, b, c].map(|i| {
            let (pos, gap) = shaped[i as usize];
            let edge = 0.7 + 0.3 * smooth01(0.0, 0.05, gap);
            let foot = 0.72 + 0.28 * smooth01(0.0, 0.25, pos.y - min_y);
            edge * foot
        });
        // Face the triangle outwards (the icosphere winding is counter-clockwise from outside).
        m.flat_tri(p, [Vec2::ZERO; 3], PART_ROCK, ao);
    }
    m
}

fn smooth01(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A fallen log about 4 m long lying along +x, tapered, with broken ends and a few branch stubs.
pub fn log_mesh() -> ScatterMesh {
    let mut m = Mesher::for_props(0, Vec3::ZERO, 1.0, 1.0);
    let (length, r0, r1, y) = (4.0f32, 0.23f32, 0.15f32, 0.2f32);
    let segments = 8usize;
    let radius = |t: f32| r0 + (r1 - r0) * t;
    for i in 0..segments {
        let (t0, t1) = (i as f32 / segments as f32, (i + 1) as f32 / segments as f32);
        // The last metre chews down to a splintered end.
        let rb = if i + 1 == segments {
            radius(t1) * 0.7
        } else {
            radius(t1)
        };
        m.tube(
            Vec3::new(length * t0, y, 0.0),
            Vec3::new(length * t1, y, 0.0),
            radius(t0),
            rb,
            9,
            0,
            false,
        );
    }
    // Branch stubs.
    let mut rng = Pcg32::from_seed(0x10C5);
    for (t, side) in [(0.22f32, 1.0f32), (0.45, -1.0), (0.63, 1.0), (0.8, -1.0)] {
        let base = Vec3::new(length * t, y + radius(t) * 0.4, 0.0);
        let dir = Vec3::new(
            0.25 * (rng.next_f32() - 0.5),
            0.55 + 0.35 * rng.next_f32(),
            side * (0.6 + 0.3 * rng.next_f32()),
        )
        .normalize();
        let len = 0.22 + 0.3 * rng.next_f32();
        m.tube(base, base + dir * len, 0.05, 0.022, 5, 1, false);
    }
    let mut mesh = ScatterMesh::default();
    mesh.append_bot(&m.into_mesh());
    mesh.cut_end(Vec3::new(0.0, y, 0.0), -Vec3::X, r0, 9, 0.12, 1);
    mesh.cut_end(
        Vec3::new(length, y, 0.0),
        Vec3::X,
        radius(1.0) * 0.7,
        9,
        0.2,
        2,
    );
    mesh
}

/// A dead standing trunk about 5 m tall: slight lean, flared foot, broken-off top and dead
/// branch stubs.
pub fn snag_mesh() -> ScatterMesh {
    let mut m = Mesher::for_props(0, Vec3::ZERO, 1.0, 5.0);
    let height = 5.0f32;
    let segments = 7usize;
    let centre = |t: f32| Vec3::new(0.18 * t * t, height * t, -0.1 * t);
    let radius = |t: f32| 0.2 - 0.1 * t + 0.09 * (1.0 - t / 0.08).max(0.0);
    for i in 0..segments {
        let (t0, t1) = (i as f32 / segments as f32, (i + 1) as f32 / segments as f32);
        let rb = if i + 1 == segments {
            radius(t1) * 0.8
        } else {
            radius(t1)
        };
        m.tube(centre(t0), centre(t1), radius(t0), rb, 9, 0, false);
    }
    let mut rng = Pcg32::from_seed(0x5A6);
    for (t, a) in [(0.45f32, 0.4f32), (0.62, 2.6), (0.78, 4.5), (0.9, 1.6)] {
        let base = centre(t);
        let dir = Vec3::new(a.cos() * 0.8, 0.55 + 0.3 * rng.next_f32(), a.sin() * 0.8).normalize();
        let len = 0.45 + 0.5 * rng.next_f32();
        m.tube(base, base + dir * len, 0.05, 0.02, 5, 1, false);
    }
    let mut mesh = ScatterMesh::default();
    mesh.append_bot(&m.into_mesh());
    let top = centre(1.0);
    let axis = (centre(1.0) - centre(1.0 - 1.0 / segments as f32)).normalize();
    mesh.cut_end(top, axis, radius(1.0) * 0.8, 9, 0.45, 3);
    mesh
}

/// A compact woody shrub about 1.1 m tall: six thin stems, each with arched leaf cards at the
/// tip and half way up.
pub fn shrub_mesh() -> ScatterMesh {
    let crown = Vec3::new(0.0, 0.62, 0.0);
    let mut m = Mesher::for_props(0, crown, 0.7, 1.1);
    let mut rng = Pcg32::from_seed(0x5B2);
    let stems = 6usize;
    for k in 0..stems {
        let a = k as f32 / stems as f32 * TAU + (rng.next_f32() - 0.5) * 0.5;
        let lean = 0.25 + 0.3 * rng.next_f32();
        let height = 0.75 + 0.35 * rng.next_f32();
        let dir = Vec3::new(a.cos() * lean, 1.0, a.sin() * lean).normalize();
        let base = Vec3::new(a.cos() * 0.03, 0.0, a.sin() * 0.03);
        let mid = base + dir * (height * 0.5);
        let bend = Vec3::new(a.cos(), 0.0, a.sin()) * 0.06;
        let tip = mid + bend + (dir + Vec3::Y * 0.4).normalize() * (height * 0.5);
        m.tube(base, mid, 0.017, 0.012, 4, 1, false);
        m.tube(mid, mid + bend, 0.012, 0.011, 4, 1, false);
        m.tube(mid + bend, tip, 0.011, 0.006, 4, 1, false);
        let tip_dir = (tip - mid - bend).normalize();
        m.cluster(tip, tip_dir, 3, 0.36, &mut rng, true);
        m.cluster(
            mid + bend,
            (dir + Vec3::new(a.cos(), 0.0, a.sin()) * 0.6).normalize(),
            2,
            0.3,
            &mut rng,
            true,
        );
    }
    let mut mesh = ScatterMesh::default();
    mesh.append_bot(&m.into_mesh());
    mesh
}

// ---- Placement ----

/// One placed item.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScatterPoint {
    /// Where the base of the item sits, world metres (already sunk into the ground).
    pub pos_m: [f32; 3],
    /// Size multiplier of the nominal mesh.
    pub scale: f32,
    /// Orientation: local up to the (blended) ground normal, then the yaw.
    pub rot: [f32; 4],
    /// Linear RGB tint.
    pub color: [f32; 3],
    /// Perceptual roughness.
    pub roughness: f32,
    /// Mesh slot (`0..BOULDER_VARIANTS` boulder variants, then log, snag, shrub).
    pub mesh: u8,
}

fn srgb_to_linear(c: u8) -> f32 {
    let c = f32::from(c) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Reads the voxel columns around a point.
struct Ground<'a> {
    world: &'a VoxelWorld,
    table: &'a MaterialTable,
}

impl Ground<'_> {
    fn solid(&self, p: VoxelPos) -> bool {
        self.table.entry(self.world.get(p).material().index()).solid
    }

    fn liquid(&self, p: VoxelPos) -> bool {
        self.table
            .entry(self.world.get(p).material().index())
            .liquid
    }

    /// Top of the ground in column (`x`, `z`): the first solid voxel with a non-solid voxel
    /// above it, searched outwards from `y_hint` within `range` voxels (nearest first).
    fn top(&self, x: i32, z: i32, y_hint: i32, range: i32) -> Option<i32> {
        for d in 0..=range {
            for y in [y_hint + d, y_hint - d] {
                if self.solid(VoxelPos::new(x, y, z)) && !self.solid(VoxelPos::new(x, y + 1, z)) {
                    return Some(y);
                }
                if d == 0 {
                    break;
                }
            }
        }
        None
    }

    /// Whether a liquid voxel stands near the ground level in column (`x`, `z`).
    fn water_near_level(&self, x: i32, z: i32, y: i32) -> bool {
        (-10..=3).any(|d| self.liquid(VoxelPos::new(x, y + d, z)))
    }
}

/// Chunk-local scan from the top: the surface voxel row of column (`x`, `z`) inside chunk `pos`.
fn surface_in_chunk(g: &Ground, pos: ChunkPos, x: i32, z: i32) -> Option<i32> {
    let y0 = pos.0.y * CHUNK_SIZE;
    for y in (y0..y0 + CHUNK_SIZE).rev() {
        if g.solid(VoxelPos::new(x, y, z)) {
            return (!g.solid(VoxelPos::new(x, y + 1, z))).then_some(y);
        }
    }
    None
}

/// Scatter items of chunk `pos`: deterministic, one roll per rule and 0.4 m cell. A cell's roll
/// depends on its column and the height of the surface voxel, so removing the supporting voxel
/// re-rolls (and almost always removes) the item.
pub fn collect_scatter(
    world: &VoxelWorld,
    table: &MaterialTable,
    rules: &[ResolvedScatterRule],
    pos: ChunkPos,
) -> Vec<ScatterPoint> {
    if rules.is_empty() || !matches!(world.slot(pos), Some(ChunkSlot::Mixed(_))) {
        return Vec::new();
    }
    let g = Ground { world, table };
    let mut out = Vec::new();
    let mut surface_cache: BTreeMap<(i32, i32), Option<i32>> = BTreeMap::new();
    for (ri, resolved) in rules.iter().enumerate() {
        // Physical props are voxels placed by worldgen; their proxies come from the plan. Rules
        // this renderer cannot honour yet are skipped in place, so the indices (and the rolls)
        // of the others stay put.
        if resolved.is_physical() || !renders_rule(&resolved.rule) {
            continue;
        }
        let rule = &resolved.rule;
        let chance = (rule.density_per_100m2 * CELL_AREA_M2 / 100.0).min(1.0);
        let salt = 0x5CA7 + ri as u32 * 131;
        for cz in 0..CELLS {
            for cx in 0..CELLS {
                let cell = (pos.0.x * CELLS + cx, pos.0.z * CELLS + cz);
                let column = |salt2: u32| {
                    (
                        cell.0 * CELL_VOXELS
                            + (hash(cell.0, cell.1, ri as i32, salt ^ salt2) % CELL_VOXELS as u32)
                                as i32,
                        cell.1 * CELL_VOXELS
                            + (hash(cell.1, cell.0, ri as i32, salt ^ salt2 ^ 0x77)
                                % CELL_VOXELS as u32) as i32,
                    )
                };
                let (wx, wz) = column(1);
                let Some(wy) = *surface_cache
                    .entry((wx, wz))
                    .or_insert_with(|| surface_in_chunk(&g, pos, wx, wz))
                else {
                    continue;
                };
                // The roll includes the surface height: dig the support away and it re-rolls.
                if unit(hash(wx, wz, wy, salt)) >= chance {
                    continue;
                }
                let ground = world.get(VoxelPos::new(wx, wy, wz)).material();
                if resolved
                    .surfaces
                    .binary_search_by_key(&ground.index(), |id| id.index())
                    .is_err()
                {
                    continue;
                }
                if let Some(p) = place(&g, rule, wx, wy, wz, ri, salt) {
                    out.push(p);
                }
            }
        }
    }
    out
}

/// Checks the terrain rules of one candidate and builds the item.
fn place(
    g: &Ground,
    rule: &cw_data::ScatterRule,
    wx: i32,
    wy: i32,
    wz: i32,
    ri: usize,
    salt: u32,
) -> Option<ScatterPoint> {
    // Local slope from the surface at +-4 voxels (0.4 m).
    const S: i32 = 4;
    let h = |x: i32, z: i32| g.top(x, z, wy, 12).map(|y| (y + 1) as f32 * VOXEL_SIZE_M);
    let (hxp, hxm, hzp, hzm) = (
        h(wx + S, wz)?,
        h(wx - S, wz)?,
        h(wx, wz + S)?,
        h(wx, wz - S)?,
    );
    let span = 2.0 * S as f32 * VOXEL_SIZE_M;
    let (dhdx, dhdz) = ((hxp - hxm) / span, (hzp - hzm) / span);
    let normal = Vec3::new(-dhdx, 1.0, -dhdz).normalize();
    let slope_deg = normal.y.clamp(-1.0, 1.0).acos().to_degrees();
    if slope_deg < rule.slope_range_deg.0 || slope_deg > rule.slope_range_deg.1 {
        return None;
    }
    if let Some(r) = rule.near_water_m
        && !ring_any(wx, wz, r, 8, |x, z| g.water_near_level(x, z, wy))
    {
        return None;
    }
    if let Some(r) = rule.near_steep_m {
        let h0 = (wy + 1) as f32 * VOXEL_SIZE_M;
        let tan_steep = STEEP_DEG.to_radians().tan();
        let steep_near = ring_any(wx, wz, r, 12, |x, z| {
            // Beyond the search range there is no ground at this level at all: a wall.
            let d = (((x - wx).pow(2) + (z - wz).pow(2)) as f32).sqrt() * VOXEL_SIZE_M;
            match g.top(x, z, wy, 40) {
                None => true,
                Some(y) => (y + 1) as f32 * VOXEL_SIZE_M - h0 > (d * tan_steep).max(1.5),
            }
        });
        if !steep_near {
            return None;
        }
    }
    // Position within the 0.4 m cell, orientation, size and colour.
    let u = |s: u32| unit(hash(wx, wy, wz, salt ^ s));
    let (jx, jz) = ((u(2) - 0.5) * 0.3, (u(3) - 0.5) * 0.3);
    let scale = rule.scale_range.0 + (rule.scale_range.1 - rule.scale_range.0) * u(4);
    let up = Vec3::Y.lerp(normal, rule.align_to_normal).normalize();
    let rot = Quat::from_rotation_arc(Vec3::Y, up) * Quat::from_rotation_y(u(5) * TAU);
    let top_y = (wy + 1) as f32 * VOXEL_SIZE_M + dhdx * jx + dhdz * jz;
    let base = Vec3::new(
        (wx as f32 + 0.5) * VOXEL_SIZE_M + jx,
        top_y,
        (wz as f32 + 0.5) * VOXEL_SIZE_M + jz,
    ) - up * (rule.sink_m * scale);
    let var = 0.85 + 0.3 * u(6);
    let color = rule.tint_srgb.map(|c| srgb_to_linear(c) * var);
    let mesh = match rule.kind {
        ScatterKind::Boulder => (hash(wx, wz, ri as i32, 0xB0) % BOULDER_VARIANTS as u32) as u8,
        kind => mesh_slot(kind)? as u8,
    };
    Some(ScatterPoint {
        pos_m: base.to_array(),
        scale,
        rot: rot.to_array(),
        color,
        roughness: rule.roughness,
        mesh,
    })
}

/// Mesh slot of a non-boulder kind, or `None` for kinds without a mesh yet. The woody
/// mid-story kinds stand in with the generic shrub until they get their own meshes; ferns,
/// sedges and floor clutter are not drawn yet.
fn mesh_slot(kind: ScatterKind) -> Option<usize> {
    match kind {
        ScatterKind::Boulder => None,
        ScatterKind::FallenLog => Some(MESH_LOG),
        ScatterKind::Snag => Some(MESH_SNAG),
        ScatterKind::Shrub
        | ScatterKind::HazelShrub
        | ScatterKind::JuniperShrub
        | ScatterKind::BerryBush
        | ScatterKind::Sapling => Some(MESH_SHRUB),
        ScatterKind::Bracken
        | ScatterKind::MossCushion
        | ScatterKind::FloorFungi
        | ScatterKind::LeafLitter
        | ScatterKind::SedgeClump => None,
    }
}

/// Whether this renderer can place a render-only rule: its kind has a mesh and it uses none of
/// the understory predicates (wood or rock nearby, canopy, elevation band, clustering), which
/// are not evaluated yet. `style_layer` is only a hint and is ignored for now.
pub(crate) fn renders_rule(rule: &cw_data::ScatterRule) -> bool {
    (rule.kind == ScatterKind::Boulder || mesh_slot(rule.kind).is_some())
        && !rule.has_understory_predicates()
}

/// Whether `f(x, z)` holds on a ring of `dirs` columns at one third, two thirds and the full
/// radius `radius_m` around (`cx`, `cz`).
fn ring_any(cx: i32, cz: i32, radius_m: f32, dirs: usize, f: impl Fn(i32, i32) -> bool) -> bool {
    let r_vox = radius_m / VOXEL_SIZE_M;
    (1..=3).any(|ring| {
        let r = r_vox * ring as f32 / 3.0;
        (0..dirs).any(|k| {
            let a = k as f32 / dirs as f32 * TAU;
            f(
                cx + (a.cos() * r).round() as i32,
                cz + (a.sin() * r).round() as i32,
            )
        })
    })
}

// ---- GPU ----

/// Per-instance data: camera-relative position and scale, orientation, colour and roughness.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ScatterInstGpu {
    pos_scale: [f32; 4],
    rot: [f32; 4],
    color_rough: [f32; 4],
}

const VERTEX_ATTRS: [wgpu::VertexAttribute; 4] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Float32x4];
const INSTANCE_ATTRS: [wgpu::VertexAttribute; 3] =
    wgpu::vertex_attr_array![4 => Float32x4, 5 => Float32x4, 6 => Float32x4];

/// What the last prepared frame holds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ScatterStats {
    /// Instances drawn by the main pass.
    pub instances: usize,
    /// Triangles of those instances.
    pub triangles: u64,
    /// GPU bytes (meshes and instance buffers).
    pub bytes: u64,
}

/// WGSL of the main pass: the terrain and tree helpers plus the scatter entry points.
pub(crate) fn scatter_wgsl(trees_main: &str) -> String {
    format!("{trees_main}\n{SCATTER_WGSL}")
}

/// WGSL of the shadow pass.
pub(crate) fn shadow_wgsl() -> &'static str {
    SHADOW_WGSL
}

/// The scatter renderer.
pub(crate) struct ScatterGpu {
    meshes: Vec<GpuMesh>,
    tri_counts: [u64; MESH_COUNT],
    main: [Bucket; MESH_COUNT],
    shadow: [Bucket; MESH_COUNT],
    main_pipeline: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::RenderPipeline,
    chunks: BTreeMap<ChunkPos, Vec<ScatterPoint>>,
    /// Proxies of the intact physical props (ADR 0009).
    physical: Vec<ScatterPoint>,
    dirty: bool,
    built_for: Option<(Mat4, DVec3)>,
    stats: ScatterStats,
}

impl ScatterGpu {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        samples: u32,
        trees_main_wgsl: &str,
        frame_bgl: &wgpu::BindGroupLayout,
        cascade_bgl: &wgpu::BindGroupLayout,
        leaf_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let layouts = [
            wgpu::VertexBufferLayout {
                array_stride: size_of::<ScatterVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &VERTEX_ATTRS,
            },
            wgpu::VertexBufferLayout {
                array_stride: size_of::<ScatterInstGpu>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &INSTANCE_ATTRS,
            },
        ];
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth scatter"),
            source: wgpu::ShaderSource::Wgsl(scatter_wgsl(trees_main_wgsl).into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth scatter"),
            bind_group_layouts: &[Some(frame_bgl), Some(leaf_bgl)],
            immediate_size: 0,
        });
        let color_target = crate::renderer::opaque_targets(format);
        let main_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth scatter"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_scatter"),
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
                entry_point: Some("fs_scatter"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &color_target,
            }),
            multiview_mask: None,
            cache: None,
        });
        let shadow_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth scatter shadow"),
            source: wgpu::ShaderSource::Wgsl(shadow_wgsl().into()),
        });
        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth scatter shadow"),
            bind_group_layouts: &[Some(cascade_bgl)],
            immediate_size: 0,
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth scatter shadow"),
            layout: Some(&shadow_layout),
            vertex: wgpu::VertexState {
                module: &shadow_module,
                entry_point: Some("vs_scatter_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &layouts,
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });
        let built = scatter_meshes();
        let tri_counts = std::array::from_fn(|i| built[i].triangle_count() as u64);
        let meshes = built
            .iter()
            .map(|m| {
                upload_mesh(
                    device,
                    bytemuck::cast_slice(&m.vertices),
                    bytemuck::cast_slice(&m.indices),
                    m.indices.len() as u32,
                    m.triangle_count() as u64,
                    (m.vertices.len() * size_of::<ScatterVertex>() + m.indices.len() * 4) as u64,
                )
            })
            .collect();
        Self {
            meshes,
            tri_counts,
            main: Default::default(),
            shadow: Default::default(),
            main_pipeline,
            shadow_pipeline,
            chunks: BTreeMap::new(),
            physical: Vec::new(),
            dirty: false,
            built_for: None,
            stats: ScatterStats::default(),
        }
    }

    /// Sets the proxies of the intact physical props (ADR 0009), drawn like boulder items.
    pub(crate) fn set_physical(&mut self, points: Vec<ScatterPoint>) {
        if points != self.physical {
            self.physical = points;
            self.dirty = true;
        }
    }

    /// Sets the items of a chunk (empty removes it).
    pub(crate) fn set_chunk(&mut self, pos: ChunkPos, points: Vec<ScatterPoint>) {
        if points.is_empty() {
            self.dirty |= self.chunks.remove(&pos).is_some();
        } else {
            self.chunks.insert(pos, points);
            self.dirty = true;
        }
    }

    pub(crate) fn clear(&mut self) {
        if !self.chunks.is_empty() {
            self.chunks.clear();
            self.dirty = true;
        }
    }

    /// Gathers this frame's instances: distance culled, frustum culled per chunk (the shadow
    /// lists only by distance, so casters just outside the view still shadow it).
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cam: DVec3,
        view_proj: Mat4,
        frustum: &Frustum,
    ) {
        let unchanged = self
            .built_for
            .is_some_and(|(m, c)| m == view_proj && (c - cam).length_squared() < 1.0e-6);
        if !self.dirty && unchanged {
            return;
        }
        self.dirty = false;
        self.built_for = Some((view_proj, cam));
        let chunk_m = f64::from(CHUNK_SIZE as f32 * VOXEL_SIZE_M);
        // An item may stand a little beyond its chunk (a log is 4 m long).
        let reach = 5.0f32;
        let mut main: [Vec<ScatterInstGpu>; MESH_COUNT] = Default::default();
        let mut shadow: [Vec<ScatterInstGpu>; MESH_COUNT] = Default::default();
        let mut total = 0usize;
        let groups = self
            .chunks
            .iter()
            .map(|(pos, points)| (Some(*pos), points.as_slice()))
            .chain(std::iter::once((None, self.physical.as_slice())));
        for (pos, points) in groups {
            // A chunk is culled as a whole; physical proxies one by one.
            let mut visible = true;
            if let Some(pos) = pos {
                let lo = pos.0.as_dvec3() * chunk_m - cam;
                let hi = lo + DVec3::splat(chunk_m);
                let nearest = DVec3::new(
                    0.0f64.clamp(lo.x, hi.x),
                    0.0f64.clamp(lo.y, hi.y),
                    0.0f64.clamp(lo.z, hi.z),
                )
                .length() as f32;
                if nearest > CULL_DISTANCE_M + reach {
                    continue;
                }
                let (min, max) = (
                    lo.as_vec3() - Vec3::splat(reach),
                    hi.as_vec3() + Vec3::splat(reach),
                );
                visible = frustum.intersects_aabb(min, max);
            }
            for p in points {
                let visible = visible
                    && (pos.is_some() || {
                        let c = (DVec3::new(
                            f64::from(p.pos_m[0]),
                            f64::from(p.pos_m[1]),
                            f64::from(p.pos_m[2]),
                        ) - cam)
                            .as_vec3();
                        let r = Vec3::splat(p.scale * 1.2 + 0.2);
                        frustum.intersects_aabb(c - r, c + r)
                    });
                let d = (DVec3::new(
                    f64::from(p.pos_m[0]),
                    f64::from(p.pos_m[1]),
                    f64::from(p.pos_m[2]),
                ) - cam)
                    .length() as f32;
                if d > CULL_DISTANCE_M {
                    continue;
                }
                let rel = (DVec3::new(
                    f64::from(p.pos_m[0]),
                    f64::from(p.pos_m[1]),
                    f64::from(p.pos_m[2]),
                ) - cam)
                    .as_vec3();
                let inst = ScatterInstGpu {
                    pos_scale: [rel.x, rel.y, rel.z, p.scale],
                    rot: p.rot,
                    color_rough: [p.color[0], p.color[1], p.color[2], p.roughness],
                };
                let kind = usize::from(p.mesh);
                let boulder = kind < BOULDER_VARIANTS;
                // Boulders have a coarse twin that main and shadow draws use farther out.
                if visible && total < MAX_INSTANCES {
                    let slot = if boulder && d >= LOD1_START_M {
                        kind + BOULDER_VARIANTS
                    } else {
                        kind
                    };
                    main[slot].push(inst);
                    total += 1;
                }
                if d <= SHADOW_DISTANCE_M && kind != MESH_SHRUB {
                    let slot = if boulder {
                        kind + BOULDER_VARIANTS
                    } else {
                        kind
                    };
                    shadow[slot].push(inst);
                }
            }
        }
        let mut stats = ScatterStats::default();
        for k in 0..MESH_COUNT {
            self.main[k].upload_bytes(
                device,
                queue,
                bytemuck::cast_slice(&main[k]),
                main[k].len(),
                size_of::<ScatterInstGpu>(),
            );
            self.shadow[k].upload_bytes(
                device,
                queue,
                bytemuck::cast_slice(&shadow[k]),
                shadow[k].len(),
                size_of::<ScatterInstGpu>(),
            );
            stats.instances += main[k].len();
            stats.triangles += main[k].len() as u64 * self.tri_counts[k];
        }
        stats.bytes = self.meshes.iter().map(|m| m.bytes).sum::<u64>()
            + self
                .main
                .iter()
                .chain(&self.shadow)
                .map(Bucket::bytes)
                .sum::<u64>();
        self.stats = stats;
    }

    pub(crate) fn stats(&self) -> ScatterStats {
        self.stats
    }

    /// Draws the items into the main pass (`leaf_group`: the bark and leaf textures).
    pub(crate) fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        frame_bind: &wgpu::BindGroup,
        leaf_group: &wgpu::BindGroup,
    ) {
        if self.stats.instances == 0 {
            return;
        }
        pass.set_pipeline(&self.main_pipeline);
        pass.set_bind_group(0, frame_bind, &[]);
        pass.set_bind_group(1, leaf_group, &[]);
        for (k, bucket) in self.main.iter().enumerate() {
            draw_instanced(pass, &self.meshes[k], bucket, 0..bucket.len);
        }
    }

    /// Draws the casters into one of the two nearest shadow cascades.
    pub(crate) fn draw_shadow(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        cascade: usize,
        cascade_bind: &wgpu::BindGroup,
    ) {
        if cascade > 1 {
            return;
        }
        pass.set_pipeline(&self.shadow_pipeline);
        pass.set_bind_group(0, cascade_bind, &[]);
        for (k, bucket) in self.shadow.iter().enumerate() {
            if bucket.len > 0 {
                draw_instanced(pass, &self.meshes[k], bucket, 0..bucket.len);
            }
        }
    }
}

/// All meshes in slot order: boulders at LOD 0, boulders at LOD 1, log, snag, shrub.
pub fn scatter_meshes() -> Vec<ScatterMesh> {
    let mut v: Vec<ScatterMesh> = (0..BOULDER_VARIANTS).map(|i| boulder_mesh(i, 0)).collect();
    v.extend((0..BOULDER_VARIANTS).map(|i| boulder_mesh(i, 1)));
    v.extend([log_mesh(), snag_mesh(), shrub_mesh()]);
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_data::{MaterialRegistry, ScatterRegistry};
    use cw_voxel::{Voxel, VoxelBounds};

    fn valid(m: &ScatterMesh) -> bool {
        let n = m.vertices.len() as u32;
        m.indices.len().is_multiple_of(3)
            && m.indices.iter().all(|&i| i < n)
            && m.vertices.iter().all(|v| {
                v.pos
                    .iter()
                    .chain(&v.normal)
                    .chain(&v.uv)
                    .all(|c| c.is_finite())
                    && (Vec3::from(v.normal).length() - 1.0).abs() < 0.02
            })
    }

    #[test]
    fn meshes_are_valid_grounded_and_within_budget() {
        let all = scatter_meshes();
        assert_eq!(all.len(), MESH_COUNT);
        for (i, m) in all.iter().enumerate() {
            assert!(valid(m), "mesh {i}");
            let (lo, hi) = m.bounds();
            // Sits on the ground plane (a log or snag has its feet at y = 0 within a hand).
            assert!(lo.y > -0.05 && lo.y < 0.25, "mesh {i}: lowest {}", lo.y);
            let t = m.triangle_count();
            let (min_t, max_t) = match i {
                0..=2 => (800, 1500),
                3..=5 => (60, 100),
                MESH_SHRUB => (150, 700),
                _ => (150, 1500),
            };
            assert!((min_t..=max_t).contains(&t), "mesh {i}: {t} triangles");
            assert!(hi.y > 0.2, "mesh {i} is flat");
        }
    }

    #[test]
    fn boulders_are_distinct_faceted_and_about_a_metre_wide() {
        let a = boulder_mesh(0, 0);
        let b = boulder_mesh(1, 0);
        let c = boulder_mesh(2, 0);
        assert_ne!(a.vertices, b.vertices);
        assert_ne!(b.vertices, c.vertices);
        for m in [&a, &b, &c] {
            let (lo, hi) = m.bounds();
            let size = hi - lo;
            assert!((0.5..1.3).contains(&size.x.max(size.z)), "{size:?}");
            // Flat faces: many neighbouring triangles share one normal, unlike a sphere.
            let mut normals: Vec<[i32; 3]> = m
                .vertices
                .iter()
                .map(|v| v.normal.map(|n| (n * 20.0).round() as i32))
                .collect();
            normals.sort_unstable();
            normals.dedup();
            assert!(
                normals.len() < m.vertices.len() / 8,
                "{} unique normals",
                normals.len()
            );
        }
        // Coarse and fine variants cover the same footprint.
        let (alo, ahi) = a.bounds();
        let (flo, fhi) = boulder_mesh(0, 1).bounds();
        assert!(((ahi - alo) - (fhi - flo)).abs().max_element() < 0.25);
    }

    #[test]
    fn logs_and_snags_have_broken_ends_and_bark() {
        for m in [log_mesh(), snag_mesh()] {
            let parts = |p: f32| m.vertices.iter().filter(|v| v.data[0] == p).count();
            assert!(parts(PART_CUT) > 20 && parts(PART_BARK) > 100);
        }
        let shrub = shrub_mesh();
        assert!(shrub.vertices.iter().any(|v| v.data[0] == PART_LEAF));
        assert!(shrub.vertices.iter().any(|v| v.data[0] == PART_BARK));
    }

    /// A rock floor with a grass-free soil layer on top at y = 9 (voxel rows), 64 x 64 voxels.
    fn test_world(reg: &MaterialRegistry) -> (VoxelWorld, MaterialTable, Vec<ResolvedScatterRule>) {
        let table = MaterialTable::from_registry(reg);
        let rules = ScatterRegistry::load_bundled()
            .expect("scatter")
            .resolve(reg)
            .expect("resolve");
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(128, 64, 128),
        ));
        for cx in 0..4 {
            for cz in 0..4 {
                world.mark_loaded_air(ChunkPos::new(cx, 0, cz));
            }
        }
        let soil = reg.id_of("topsoil").expect("topsoil");
        for x in 0..128 {
            for z in 0..128 {
                for y in 0..10 {
                    world.set(VoxelPos::new(x, y, z), Voxel::from_material(soil));
                }
            }
        }
        (world, table, rules)
    }

    #[test]
    fn placement_is_deterministic_and_on_the_surface() {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let (world, table, rules) = test_world(&reg);
        let mut all = Vec::new();
        for cx in 0..4 {
            for cz in 0..4 {
                let pos = ChunkPos::new(cx, 0, cz);
                let a = collect_scatter(&world, &table, &rules, pos);
                assert_eq!(a, collect_scatter(&world, &table, &rules, pos));
                all.extend(a);
            }
        }
        // 12.8 m x 12.8 m of flat soil: some boulders and shrubs, none of the talus or cobbles
        // (no steep face, no water), and every item rests on the ground (y = 1.0 m, minus sink).
        assert!(!all.is_empty(), "no scatter on 164 m2 of soil");
        for p in &all {
            assert!(p.pos_m[1] > 0.7 && p.pos_m[1] < 1.1, "{p:?}");
            assert!(p.scale > 0.0 && (Quat::from_array(p.rot).length() - 1.0).abs() < 1.0e-3);
        }
        let kinds: std::collections::BTreeSet<u8> = all.iter().map(|p| p.mesh).collect();
        assert!(kinds.iter().all(|&k| usize::from(k) < MESH_COUNT));
    }

    #[test]
    fn understory_rules_do_not_disturb_the_existing_ones() {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let (world, table, rules) = test_world(&reg);
        let base = "surface_materials: [\"topsoil\"], slope_range_deg: (0.0, 30.0), density_per_100m2: 50.0, scale_range: (0.5, 1.0), align_to_normal: 0.5, sink_m: 0.1, tint_srgb: (100, 100, 100), roughness: 0.9";
        let extra = cw_data::ScatterRegistry::parse(
            &format!(
                "(rules: [(name: \"a\", kind: Bracken, {base}), (name: \"b\", kind: HazelShrub, {base}), (name: \"c\", kind: BerryBush, {base}, cluster_count: Some((2, 4)), cluster_radius_m: Some(1.0))])"
            ),
            std::path::Path::new("test.ron"),
        )
        .expect("parse")
        .resolve(&reg)
        .expect("resolve");
        let mut with = rules.clone();
        with.extend(extra);
        let (mut before, mut after) = (Vec::new(), Vec::new());
        for cx in 0..4 {
            for cz in 0..4 {
                let pos = ChunkPos::new(cx, 0, cz);
                before.extend(collect_scatter(&world, &table, &rules, pos));
                after.extend(collect_scatter(&world, &table, &with, pos));
            }
        }
        // Bracken has no mesh yet and the clumping rule is not evaluated yet: neither places
        // anything. The hazel stands in with the shrub mesh; the bundled rules are unchanged.
        let shrubs = |v: &[ScatterPoint]| {
            v.iter()
                .filter(|p| usize::from(p.mesh) == MESH_SHRUB)
                .count()
        };
        assert!(shrubs(&after) > shrubs(&before) + 20);
        let old: Vec<_> = after.iter().filter(|p| before.contains(p)).collect();
        assert_eq!(old.len(), before.len());
        assert!(!renders_rule(&with[with.len() - 3].rule));
        assert!(renders_rule(&with[with.len() - 2].rule));
        assert!(!renders_rule(&with[with.len() - 1].rule));
    }

    #[test]
    fn digging_the_ground_removes_the_item() {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let (mut world, table, rules) = test_world(&reg);
        // The chunk with the most items.
        let mut best: Option<(ChunkPos, Vec<ScatterPoint>)> = None;
        for cx in 0..4 {
            for cz in 0..4 {
                let p = ChunkPos::new(cx, 0, cz);
                let items = collect_scatter(&world, &table, &rules, p);
                if best.as_ref().is_none_or(|(_, b)| items.len() > b.len()) {
                    best = Some((p, items));
                }
            }
        }
        let (pos, items) = best.expect("chunks");
        assert!(!items.is_empty());
        let before = items.len();
        // Dig a 3 voxel deep pit under every item (they stand on voxel row 9).
        for p in &items {
            let (vx, vz) = (
                (p.pos_m[0] / VOXEL_SIZE_M).floor() as i32,
                (p.pos_m[2] / VOXEL_SIZE_M).floor() as i32,
            );
            for dx in -6..=6 {
                for dz in -6..=6 {
                    for y in 7..10 {
                        world.set(VoxelPos::new(vx + dx, y, vz + dz), Voxel::AIR);
                    }
                }
            }
        }
        let after = collect_scatter(&world, &table, &rules, pos);
        // Nothing floats: every remaining item stands on the new (lower or untouched) surface.
        for p in &after {
            let (vx, vz) = (
                (p.pos_m[0] / VOXEL_SIZE_M).floor() as i32,
                (p.pos_m[2] / VOXEL_SIZE_M).floor() as i32,
            );
            let top = (0..40)
                .rev()
                .find(|&y| {
                    table
                        .entry(world.get(VoxelPos::new(vx, y, vz)).material().index())
                        .solid
                })
                .expect("ground");
            let surface = (top + 1) as f32 * VOXEL_SIZE_M;
            assert!(p.pos_m[1] < surface + 0.3, "floating: {p:?} over {surface}");
        }
        assert!(after.len() < before, "{} -> {}", before, after.len());
    }

    #[test]
    fn the_scatter_shaders_validate() {
        let terrain = include_str!("../assets/shaders/smooth_terrain.wgsl");
        for (name, src) in [
            ("scatter", scatter_wgsl(&crate::trees::main_wgsl(terrain))),
            ("scatter shadow", shadow_wgsl().to_string()),
        ] {
            let module =
                naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{name}: {e}"));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        }
    }
}
