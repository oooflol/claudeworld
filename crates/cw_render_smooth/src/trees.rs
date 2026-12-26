//! Instanced multi-LOD smooth trees.
//!
//! Two archetypes (broadleaf, conifer) times three levels of detail are built once at startup as
//! unit meshes (no external assets) and drawn instanced, so a whole forest costs at most six
//! draw calls in the main pass and four per shadow cascade. The vertex shader deforms the unit
//! mesh per instance (height, crown radius and start, trunk radius), see `smooth_trees_deform.wgsl`.
//!
//! Mesh space: a vertex stores `pos`, `offset`, `part` and `tint`.
//! * `part = 0` trunk: `pos = (0, y, 0)` with `y` in `[0, 1]` along the trunk, `offset` the ring
//!   offset in trunk radii.
//! * `part = 0.25` limb: `pos` is on the limb axis in crown space (`x`, `z` in crown radii, `y` in
//!   `[0, 1]` from crown start to the top), `offset` the ring offset in trunk radii.
//! * `part = 1` foliage: `pos` in crown space, `offset = 0`.

use crate::botanical::{BotanicalGpu, TreeSpecies};
use crate::foliage_season::SEASON_WGSL;
use crate::frustum::Frustum;
use crate::impostors::{ImpostorGpu, SHADOW_CASCADE};
use cw_core::glam::{DVec3, Vec3};
use cw_core::rng::Pcg32;

pub(crate) const DEFORM_WGSL: &str = include_str!("../assets/shaders/smooth_trees_deform.wgsl");
const TREES_WGSL: &str = include_str!("../assets/shaders/smooth_trees.wgsl");
const TREES_SHADOW_WGSL: &str = include_str!("../assets/shaders/smooth_trees_shadow.wgsl");

/// Distance where level of detail 1 starts, in metres.
pub const LOD1_START_M: f32 = 50.0;
/// Distance where level of detail 2 (the octahedral impostors of [`crate::impostors`] for
/// species trees, the silhouette meshes for the rest) starts, in metres.
pub const LOD2_START_M: f32 = 140.0;
/// Farthest distance a tree is drawn at, in metres.
pub const MAX_TREE_DISTANCE_M: f32 = 900.0;
/// Levels of detail per archetype.
pub const TREE_LODS: usize = 3;
/// Levels of detail that cast shadows (the lowest ones).
const SHADOW_LODS: usize = 2;
const CASCADES: usize = 3;
/// Share of the crown height the trunk reaches into the crown, per archetype.
const TRUNK_INTO_CROWN: [f32; 2] = [0.55, 0.92];

/// How detailed the botanical (`cw_flora` skeleton) trees are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TreeDetailTier {
    /// Tier B: 2 000 to 5 000 triangles per tree at level 0, 256 x 256 leaf sprigs.
    #[default]
    Game,
    /// Tier C: 25 000 to 50 000 triangles per tree at level 0, 512 x 512 leaf sprigs, bark ridges.
    Hero,
}

impl TreeDetailTier {
    /// Name for the command line and the panels.
    pub fn label(self) -> &'static str {
        match self {
            Self::Game => "game",
            Self::Hero => "hero",
        }
    }

    /// Parses `game` or `hero`.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "game" => Some(Self::Game),
            "hero" => Some(Self::Hero),
            _ => None,
        }
    }
}

/// Which tree shape an instance uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreeArchetype {
    /// Rounded crown of foliage tufts on limbs.
    Broadleaf,
    /// Conical crown of drooping needle tiers.
    Conifer,
}

impl TreeArchetype {
    fn index(self) -> usize {
        match self {
            Self::Broadleaf => 0,
            Self::Conifer => 1,
        }
    }
}

/// One tree to draw, all lengths in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SmoothTreeInstance {
    /// Ground contact point in world metres.
    pub anchor_m: [f32; 3],
    /// Rotation about the vertical axis in radians.
    pub yaw: f32,
    /// Total height.
    pub height_m: f32,
    /// Fraction of the height where the crown starts.
    pub crown_start_frac: f32,
    /// Horizontal crown radius.
    pub crown_radius_m: f32,
    /// Trunk radius at the base.
    pub trunk_radius_m: f32,
    /// Linear RGB of the trunk.
    pub trunk_color: [f32; 3],
    /// Linear RGB of the foliage.
    pub foliage_color: [f32; 3],
    /// Conifer instead of broadleaf.
    pub conical: bool,
    /// Per-tree seed for the colour variation.
    pub seed: u32,
    /// Index of the species in the plant registry: picks its botanical mesh.
    pub species_index: u16,
}

impl SmoothTreeInstance {
    fn archetype(&self) -> TreeArchetype {
        if self.conical {
            TreeArchetype::Conifer
        } else {
            TreeArchetype::Broadleaf
        }
    }
}

/// One vertex of a unit tree mesh.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TreeVertex {
    /// Position (see the module docs for the meaning per `part`).
    pub pos: [f32; 3],
    /// Unit normal.
    pub normal: [f32; 3],
    /// Ring offset in trunk radii (trunk and limbs).
    pub offset: [f32; 3],
    /// 0 trunk, 0.25 limb, 1 foliage.
    pub part: f32,
    /// Ambient shade weight, darker deep inside the crown.
    pub tint: f32,
}

/// A unit tree mesh.
#[derive(Clone, Debug, Default)]
pub struct TreeMesh {
    /// Vertices.
    pub vertices: Vec<TreeVertex>,
    /// Triangle list.
    pub indices: Vec<u32>,
}

impl TreeMesh {
    /// Number of triangles.
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    fn bytes(&self) -> u64 {
        (self.vertices.len() * size_of::<TreeVertex>() + self.indices.len() * 4) as u64
    }
}

// ---- procedural meshes ----

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Mesh builder working in "crown units": `x`, `z` in crown radii and `y` in half crown
/// heights (a crown of aspect 2:1 is then a round ball), converted when finished.
#[derive(Default)]
struct Builder {
    v: Vec<TreeVertex>,
    i: Vec<u32>,
}

impl Builder {
    fn push(&mut self, pos: Vec3, normal: Vec3, offset: Vec3, part: f32, tint: f32) -> u32 {
        self.v.push(TreeVertex {
            pos: pos.to_array(),
            normal: normal.normalize_or(Vec3::Y).to_array(),
            offset: offset.to_array(),
            part,
            tint,
        });
        (self.v.len() - 1) as u32
    }

    /// Where a vertex is for the purpose of deciding which way a triangle faces.
    fn probe(&self, i: u32) -> Vec3 {
        let v = &self.v[i as usize];
        Vec3::from(v.pos) + Vec3::from(v.offset) * 0.03
    }

    /// Adds a triangle wound counter-clockwise seen from the side its vertex normals face.
    fn tri(&mut self, a: u32, b: u32, c: u32) {
        let (pa, pb, pc) = (self.probe(a), self.probe(b), self.probe(c));
        let face = (pb - pa).cross(pc - pa);
        if face.length_squared() < 1.0e-12 {
            return;
        }
        let n: Vec3 = [a, b, c]
            .iter()
            .map(|&i| Vec3::from(self.v[i as usize].normal))
            .sum();
        if face.dot(n) >= 0.0 {
            self.i.extend([a, b, c]);
        } else {
            self.i.extend([a, c, b]);
        }
    }

    /// A tube along `rings` (axis point, radius in trunk radii) with `sides` sides.
    fn tube(&mut self, rings: &[(Vec3, f32)], sides: usize, part: f32, u: Vec3, w: Vec3) {
        let mut rows: Vec<Vec<u32>> = Vec::new();
        for &(c, r) in rings {
            let row = (0..sides)
                .map(|k| {
                    let a = k as f32 / sides as f32 * std::f32::consts::TAU;
                    let dir = u * a.cos() + w * a.sin();
                    self.push(c, dir, dir * r, part, 1.0)
                })
                .collect();
            rows.push(row);
        }
        for pair in rows.windows(2) {
            for k in 0..sides {
                let k1 = (k + 1) % sides;
                self.tri(pair[0][k], pair[0][k1], pair[1][k]);
                self.tri(pair[0][k1], pair[1][k1], pair[1][k]);
            }
        }
    }

    fn trunk(&mut self, sides: usize, profile: &[(f32, f32)]) {
        let rings: Vec<(Vec3, f32)> = profile
            .iter()
            .map(|&(y, r)| (Vec3::new(0.0, y, 0.0), r))
            .collect();
        self.tube(&rings, sides, 0.0, Vec3::X, Vec3::Z);
    }

    /// A limb from `s` to `e` (crown units) with a slight upward bend.
    fn limb(&mut self, s: Vec3, e: Vec3, radius0: f32, sides: usize) {
        let mid = (s + e) * 0.5 + Vec3::Y * 0.12;
        let dir = (e - s).normalize_or(Vec3::X);
        let u = dir.cross(Vec3::Y).normalize_or(Vec3::X);
        let w = dir.cross(u).normalize_or(Vec3::Y);
        let rings = [(s, radius0), (mid, radius0 * 0.62), (e, radius0 * 0.32)];
        self.tube(&rings, sides, 0.25, u, w);
    }

    /// One flat-shaded foliage triangle. The normal blends the outward direction at every
    /// vertex (`blend`) with the face normal, so the crown reads as one lit volume.
    fn foliage_tri(&mut self, p: [Vec3; 3], outward: [Vec3; 3], blend: f32, tint: [f32; 3]) {
        let face = (p[1] - p[0]).cross(p[2] - p[0]);
        if face.length_squared() < 1.0e-12 {
            return;
        }
        let mut face = face.normalize();
        let flip = face.dot(outward[0] + outward[1] + outward[2]) < 0.0;
        if flip {
            face = -face;
        }
        let ids: Vec<u32> = (0..3)
            .map(|k| {
                let n = outward[k].normalize_or(Vec3::Y) * blend + face * (1.0 - blend);
                self.push(p[k], n, Vec3::ZERO, 1.0, tint[k])
            })
            .collect();
        if flip {
            self.i.extend([ids[0], ids[2], ids[1]]);
        } else {
            self.i.extend([ids[0], ids[1], ids[2]]);
        }
    }

    /// A faceted foliage tuft: a bipyramid (`2 * sides` triangles) or, with `two_ring`, an
    /// icosahedron-like antiprism (`4 * sides`). Ambient shade darkens towards `crown_c`.
    fn tuft(&mut self, c: Vec3, r: f32, sides: usize, two_ring: bool, rot: f32, crown_c: Vec3) {
        let ring = |y: f32, rad: f32, phase: f32, k: usize| {
            let a = rot + phase + k as f32 / sides as f32 * std::f32::consts::TAU;
            c + Vec3::new(a.cos() * rad * r, y * r * 0.85, a.sin() * rad * r)
        };
        let top = c + Vec3::Y * r;
        let bottom = c - Vec3::Y * r * 0.7;
        let mut tris: Vec<[Vec3; 3]> = Vec::new();
        for k in 0..sides {
            let k1 = (k + 1) % sides;
            if two_ring {
                let half = std::f32::consts::PI / sides as f32;
                let (u0, u1) = (ring(0.5, 0.866, 0.0, k), ring(0.5, 0.866, 0.0, k1));
                let (l0, l1) = (ring(-0.5, 0.866, half, k), ring(-0.5, 0.866, half, k1));
                tris.push([top, u0, u1]);
                tris.push([u0, l0, u1]);
                tris.push([l0, l1, u1]);
                tris.push([bottom, l1, l0]);
            } else {
                let (e0, e1) = (ring(0.0, 1.0, 0.0, k), ring(0.0, 1.0, 0.0, k1));
                tris.push([top, e0, e1]);
                tris.push([bottom, e1, e0]);
            }
        }
        for t in tris {
            let out = t.map(|p| (p - crown_c).normalize_or(Vec3::Y));
            let tint = t.map(|p| {
                let d = (p - crown_c).length();
                (0.42 + 0.58 * smoothstep(0.15, 0.95, d) + 0.12 * (p.y - 1.0).max(0.0)).min(1.12)
            });
            self.foliage_tri(t, out, 0.6, tint);
        }
    }

    /// One drooping needle tier: apex, a middle ring, and a scalloped outer ring.
    fn needle_tier(&mut self, y_base: f32, y_apex: f32, radius: f32, sides: usize, rot: f32) {
        let ring = |rad: f32, y: f32, k: usize| {
            let a = rot + k as f32 / sides as f32 * std::f32::consts::TAU;
            Vec3::new(a.cos() * rad, y, a.sin() * rad)
        };
        let apex = Vec3::new(0.0, y_apex, 0.0);
        let h = y_apex - y_base;
        let mid = |k: usize| ring(radius * 0.58, y_base + 0.42 * h, k);
        let outer = |k: usize| {
            let scallop = if k.is_multiple_of(2) { 1.0 } else { 0.8 };
            ring(radius * scallop, y_base - 0.25 * h * (1.0 - scallop), k)
        };
        let up =
            |p: Vec3| (Vec3::new(p.x, 0.0, p.z).normalize_or(Vec3::Y) + Vec3::Y * 0.55).normalize();
        let tint_of = |p: Vec3| {
            let r = Vec3::new(p.x, 0.0, p.z).length() / radius.max(1.0e-3);
            ((0.55 + 0.5 * r) * (0.85 + 0.17 * p.y)).min(1.12)
        };
        for k in 0..sides {
            let k1 = (k + 1) % sides;
            let tris = [
                [apex, mid(k), mid(k1)],
                [mid(k), outer(k), mid(k1)],
                [outer(k), outer(k1), mid(k1)],
            ];
            for t in tris {
                self.foliage_tri(t, t.map(up), 0.55, t.map(tint_of));
            }
        }
    }

    fn finish(mut self) -> TreeMesh {
        // Crown units to mesh space: `y` from half crown heights to `[0, 1]`.
        for v in &mut self.v {
            if v.part > 0.1 {
                v.pos[1] *= 0.5;
            }
        }
        TreeMesh {
            vertices: self.v,
            indices: self.i,
        }
    }
}

/// Positions of `n` broadleaf crown tufts in crown units (a ball of radius 1 centred at
/// `(0, 1, 0)`), as `(centre, radius)`.
fn broadleaf_tufts(n: usize, rng: &mut Pcg32) -> Vec<(Vec3, f32)> {
    if n <= 4 {
        let mut out = vec![(Vec3::new(0.0, 1.35, 0.0), 0.6)];
        for k in 0..n - 1 {
            let a = k as f32 / (n - 1) as f32 * std::f32::consts::TAU + 0.4;
            out.push((Vec3::new(0.42 * a.cos(), 0.85, 0.42 * a.sin()), 0.6));
        }
        return out;
    }
    let k = 1.0 / (n as f32).cbrt();
    (0..n)
        .map(|i| {
            let u = (i as f32 + 0.5) / n as f32;
            let y = (1.0 - 2.0 * u).max(-0.72);
            let a = i as f32 * 2.399_963 + rng.next_f32() * 0.3;
            let s = (1.0 - y * y).sqrt();
            let rho = if n >= 16 && !i.is_multiple_of(2) {
                0.3
            } else {
                0.58
            } * (0.92 + 0.16 * rng.next_f32());
            let dir = Vec3::new(s * a.cos(), y, s * a.sin());
            (
                Vec3::new(0.0, 1.0, 0.0) + dir * rho,
                k * (0.9 + 0.2 * rng.next_f32()),
            )
        })
        .collect()
}

fn build_broadleaf(lod: usize) -> TreeMesh {
    let mut rng = Pcg32::from_seed(0xB10A_D1EF + lod as u64);
    let mut b = Builder::default();
    let crown_c = Vec3::new(0.0, 1.0, 0.0);
    match lod {
        0 => {
            b.trunk(
                8,
                &[
                    (0.0, 1.5),
                    (0.03, 1.2),
                    (0.35, 0.85),
                    (0.7, 0.6),
                    (1.0, 0.45),
                ],
            );
            for i in 0..5 {
                let a = i as f32 * 1.256_637 + rng.next_f32() * 0.5;
                let s = Vec3::new(0.0, 0.25 + 0.12 * i as f32, 0.0);
                let e = Vec3::new(0.6 * a.cos(), 0.95 + 0.45 * rng.next_f32(), 0.6 * a.sin());
                b.limb(s, e, 0.8, 5);
            }
            for (c, r) in broadleaf_tufts(24, &mut rng) {
                let rot = rng.next_f32() * std::f32::consts::TAU;
                b.tuft(c, r, 5, true, rot, crown_c);
            }
        }
        1 => {
            b.trunk(6, &[(0.0, 1.4), (0.5, 0.75), (1.0, 0.5)]);
            for (c, r) in broadleaf_tufts(10, &mut rng) {
                let rot = rng.next_f32() * std::f32::consts::TAU;
                b.tuft(c, r, 6, false, rot, crown_c);
            }
        }
        _ => {
            b.trunk(4, &[(0.0, 1.3), (1.0, 0.55)]);
            for (c, r) in broadleaf_tufts(4, &mut rng) {
                b.tuft(c, r, 4, false, 0.3, crown_c);
            }
        }
    }
    b.finish()
}

fn build_conifer(lod: usize) -> TreeMesh {
    let mut b = Builder::default();
    let (tiers, sides) = [(6usize, 12usize), (4, 8), (2, 8)][lod];
    match lod {
        0 => b.trunk(8, &[(0.0, 1.5), (0.03, 1.2), (0.4, 0.8), (1.0, 0.4)]),
        1 => b.trunk(6, &[(0.0, 1.4), (0.5, 0.75), (1.0, 0.45)]),
        _ => b.trunk(4, &[(0.0, 1.3), (1.0, 0.45)]),
    }
    let spacing = 1.45 / tiers as f32;
    for j in 0..tiers {
        let t = j as f32 / tiers as f32;
        let y_base = 0.05 + t * 1.45;
        let y_apex = if j + 1 == tiers {
            2.0
        } else {
            (y_base + 2.6 * spacing + 0.1).min(2.0)
        };
        b.needle_tier(y_base, y_apex, 1.0 - 0.82 * t, sides, 0.5 * j as f32);
    }
    b.finish()
}

/// The unit mesh of `archetype` at level of detail `lod` (0 finest).
pub fn build_tree_mesh(archetype: TreeArchetype, lod: usize) -> TreeMesh {
    let lod = lod.min(TREE_LODS - 1);
    match archetype {
        TreeArchetype::Broadleaf => build_broadleaf(lod),
        TreeArchetype::Conifer => build_conifer(lod),
    }
}

// ---- GPU ----

/// Per-instance data, mirrors the instance attributes of `smooth_trees_deform.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct TreeInstGpu {
    /// Camera-relative anchor and yaw.
    a: [f32; 4],
    /// Height, crown start, crown radius, trunk radius. The species meshes and impostors have
    /// their own shape: for them the last three are the autumn code, the blossom code and unused
    /// ([`Self::with_season`]).
    b: [f32; 4],
    /// Trunk colour and the share of the height the trunk reaches.
    c: [f32; 4],
    /// Foliage colour and the seed (bits).
    d: [f32; 4],
}

impl TreeInstGpu {
    /// The instance of an impostor: the unused `c.w` carries the species slot.
    pub(crate) fn with_slot(mut self, slot: usize) -> Self {
        self.c[3] = slot as f32;
        self
    }

    /// The instance of a species mesh or impostor with the season codes of its species.
    fn with_season(mut self, codes: [f32; 2]) -> Self {
        self.b[1..3].copy_from_slice(&codes);
        self
    }

    fn new(t: &SmoothTreeInstance, rel: Vec3) -> Self {
        let cs = t.crown_start_frac.clamp(0.0, 0.95);
        let top = cs + TRUNK_INTO_CROWN[t.archetype().index()] * (1.0 - cs);
        Self {
            a: [rel.x, rel.y, rel.z, t.yaw],
            b: [t.height_m, cs, t.crown_radius_m, t.trunk_radius_m],
            c: [t.trunk_color[0], t.trunk_color[1], t.trunk_color[2], top],
            d: [
                t.foliage_color[0],
                t.foliage_color[1],
                t.foliage_color[2],
                f32::from_bits(t.seed),
            ],
        }
    }
}

const VERTEX_ATTRS: [wgpu::VertexAttribute; 4] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 3 => Float32x2];
pub(crate) const INSTANCE_ATTRS: [wgpu::VertexAttribute; 4] =
    wgpu::vertex_attr_array![4 => Float32x4, 5 => Float32x4, 6 => Float32x4, 7 => Float32x4];

fn layouts() -> [wgpu::VertexBufferLayout<'static>; 2] {
    [
        wgpu::VertexBufferLayout {
            array_stride: size_of::<TreeVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &VERTEX_ATTRS,
        },
        wgpu::VertexBufferLayout {
            array_stride: size_of::<TreeInstGpu>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &INSTANCE_ATTRS,
        },
    ]
}

/// WGSL of the main pass: the terrain shader's lighting helpers plus the tree entry points.
pub(crate) fn main_wgsl(terrain: &str) -> String {
    let leaves = crate::foliage_tex::translucency_wgsl();
    let seasons = crate::foliage_tex::season_wgsl();
    let bark = crate::foliage_tex::bark_wgsl();
    format!("{terrain}\n{DEFORM_WGSL}\n{leaves}\n{seasons}\n{bark}\n{SEASON_WGSL}\n{TREES_WGSL}")
}

/// WGSL of the shadow pass.
pub(crate) fn shadow_wgsl() -> String {
    format!("{DEFORM_WGSL}\n{TREES_SHADOW_WGSL}")
}

pub(crate) struct GpuMesh {
    vertex: wgpu::Buffer,
    index: wgpu::Buffer,
    index_count: u32,
    pub(crate) triangles: u64,
    pub(crate) bytes: u64,
}

/// Uploads vertex and index bytes as a [`GpuMesh`].
pub(crate) fn upload_mesh(
    device: &wgpu::Device,
    vertices: &[u8],
    indices: &[u8],
    index_count: u32,
    triangles: u64,
    bytes: u64,
) -> GpuMesh {
    let make = |data: &[u8], usage| {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smooth tree mesh"),
            size: data.len() as u64,
            usage,
            mapped_at_creation: true,
        });
        buffer
            .slice(..)
            .get_mapped_range_mut()
            .copy_from_slice(data);
        buffer.unmap();
        buffer
    };
    GpuMesh {
        vertex: make(vertices, wgpu::BufferUsages::VERTEX),
        index: make(indices, wgpu::BufferUsages::INDEX),
        index_count,
        triangles,
        bytes,
    }
}

impl GpuMesh {
    /// Draws `range` of the instances in `instances` (slot 1) with this mesh (slot 0).
    pub(crate) fn draw_with(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        instances: &wgpu::Buffer,
        range: std::ops::Range<u32>,
    ) {
        if range.is_empty() || self.index_count == 0 {
            return;
        }
        pass.set_vertex_buffer(0, self.vertex.slice(..));
        pass.set_vertex_buffer(1, instances.slice(..));
        pass.set_index_buffer(self.index.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.index_count, 0, range);
    }

    /// Draws the mesh once, with the vertex buffer in slot 0 and no instance buffer.
    pub(crate) fn draw_single(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_vertex_buffer(0, self.vertex.slice(..));
        pass.set_index_buffer(self.index.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.index_count, 0, 0..1);
    }
}

/// Draws `range` of the instances in `bucket` with `mesh`.
pub(crate) fn draw_instanced(
    pass: &mut wgpu::RenderPass<'_>,
    mesh: &GpuMesh,
    bucket: &Bucket,
    range: std::ops::Range<u32>,
) {
    draw_instanced_prefix(pass, mesh, mesh.index_count, bucket, range);
}

/// Like [`draw_instanced`], drawing only the first `index_count` indices of the mesh (a level of
/// detail whose index buffer is sorted by importance).
pub(crate) fn draw_instanced_prefix(
    pass: &mut wgpu::RenderPass<'_>,
    mesh: &GpuMesh,
    index_count: u32,
    bucket: &Bucket,
    range: std::ops::Range<u32>,
) {
    let Some(buffer) = &bucket.buffer else {
        return;
    };
    if range.is_empty() || index_count == 0 {
        return;
    }
    pass.set_vertex_buffer(0, mesh.vertex.slice(..));
    pass.set_vertex_buffer(1, buffer.slice(..));
    pass.set_index_buffer(mesh.index.slice(..), wgpu::IndexFormat::Uint32);
    pass.draw_indexed(0..index_count.min(mesh.index_count), 0, range);
}

/// A growable instance buffer.
#[derive(Default)]
pub(crate) struct Bucket {
    pub(crate) buffer: Option<wgpu::Buffer>,
    capacity: usize,
    stride: usize,
    pub(crate) len: u32,
}

impl Bucket {
    pub(crate) fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &[TreeInstGpu],
    ) {
        self.len = data.len() as u32;
        if data.is_empty() {
            return;
        }
        if self.capacity < data.len() || self.buffer.is_none() {
            self.capacity = data.len().next_power_of_two().max(64);
            self.stride = size_of::<TreeInstGpu>();
            self.buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("smooth tree instances"),
                size: (self.capacity * size_of::<TreeInstGpu>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if let Some(b) = &self.buffer {
            queue.write_buffer(b, 0, bytemuck::cast_slice(data));
        }
    }

    /// Uploads raw instance data of `count` items of `stride` bytes.
    pub(crate) fn upload_bytes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &[u8],
        count: usize,
        stride: usize,
    ) {
        self.len = count as u32;
        if count == 0 {
            return;
        }
        if self.capacity * self.stride < data.len() || self.buffer.is_none() {
            self.capacity = count.next_power_of_two().max(64);
            self.stride = stride;
            self.buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("smooth instances"),
                size: (self.capacity * stride) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if let Some(b) = &self.buffer {
            queue.write_buffer(b, 0, data);
        }
    }

    pub(crate) fn bytes(&self) -> u64 {
        (self.capacity * self.stride) as u64
    }
}

/// What the last prepared frame draws.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct TreeStats {
    /// Trees handed to the renderer.
    pub total: usize,
    /// Trees drawn per level of detail by the main pass.
    pub drawn: [usize; TREE_LODS],
    /// Triangles drawn by the main pass.
    pub triangles: u64,
    /// GPU bytes of meshes and instance buffers.
    pub bytes: u64,
}

/// The instanced tree renderer: meshes, pipelines and per-frame instance buckets.
pub(crate) struct TreeGpu {
    meshes: Vec<GpuMesh>,
    /// `archetype * 3 + lod`.
    main: Vec<Bucket>,
    /// `archetype * 2 + lod`; the three cascades' lists back to back.
    shadow: Vec<Bucket>,
    shadow_ranges: [[(u32, u32); CASCADES]; 2 * SHADOW_LODS],
    main_pipeline: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::RenderPipeline,
    botanical: BotanicalGpu,
    pub(crate) impostors: ImpostorGpu,
    trees: Vec<SmoothTreeInstance>,
    stats: TreeStats,
}

impl TreeGpu {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        samples: u32,
        terrain_wgsl: &str,
        frame_bgl: &wgpu::BindGroupLayout,
        cascade_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let mut meshes = Vec::new();
        for archetype in [TreeArchetype::Broadleaf, TreeArchetype::Conifer] {
            for lod in 0..TREE_LODS {
                let mesh = build_tree_mesh(archetype, lod);
                meshes.push(upload_mesh(
                    device,
                    bytemuck::cast_slice(&mesh.vertices),
                    bytemuck::cast_slice(&mesh.indices),
                    mesh.indices.len() as u32,
                    mesh.triangle_count() as u64,
                    mesh.bytes(),
                ));
            }
        }
        let main_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth trees"),
            source: wgpu::ShaderSource::Wgsl(main_wgsl(terrain_wgsl).into()),
        });
        let shadow_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth trees shadow"),
            source: wgpu::ShaderSource::Wgsl(shadow_wgsl().into()),
        });
        let main_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth trees main"),
            bind_group_layouts: &[Some(frame_bgl)],
            immediate_size: 0,
        });
        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth trees shadow"),
            bind_group_layouts: &[Some(cascade_bgl)],
            immediate_size: 0,
        });
        let color_target = crate::renderer::opaque_targets(format);
        let main_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth trees"),
            layout: Some(&main_layout),
            vertex: wgpu::VertexState {
                module: &main_module,
                entry_point: Some("vs_tree"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &layouts(),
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
                module: &main_module,
                entry_point: Some("fs_tree"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &color_target,
            }),
            multiview_mask: None,
            cache: None,
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth trees shadow"),
            layout: Some(&shadow_layout),
            vertex: wgpu::VertexState {
                module: &shadow_module,
                entry_point: Some("vs_tree_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &layouts(),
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
        let botanical = BotanicalGpu::new(
            device,
            queue,
            format,
            depth_format,
            samples,
            &main_module,
            &shadow_module,
            frame_bgl,
            cascade_bgl,
        );
        let impostors = ImpostorGpu::new(
            device,
            format,
            depth_format,
            samples,
            &main_wgsl(terrain_wgsl),
            frame_bgl,
            cascade_bgl,
            botanical.leaf_layout(),
        );
        Self {
            meshes,
            botanical,
            impostors,
            main: (0..2 * TREE_LODS).map(|_| Bucket::default()).collect(),
            shadow: (0..2 * SHADOW_LODS).map(|_| Bucket::default()).collect(),
            shadow_ranges: [[(0, 0); CASCADES]; 2 * SHADOW_LODS],
            main_pipeline,
            shadow_pipeline,
            trees: Vec::new(),
            stats: TreeStats::default(),
        }
    }

    pub(crate) fn set_trees(&mut self, trees: &[SmoothTreeInstance]) {
        self.trees = trees.to_vec();
        self.stats.total = trees.len();
    }

    /// Grows and meshes the botanical trees of `species` for `tier`.
    pub(crate) fn init_species(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        species: Vec<TreeSpecies>,
        tier: TreeDetailTier,
    ) {
        self.botanical.build(device, queue, species, tier);
        self.impostors.reset(device, queue, &self.botanical);
    }

    pub(crate) fn set_tier(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tier: TreeDetailTier,
    ) {
        let before = self.botanical.tier();
        self.botanical.set_tier(device, queue, tier);
        if before != tier {
            self.impostors.reset(device, queue, &self.botanical);
        }
    }

    /// Bind group layout of the leaf and bark textures (group 1 of the tree-like pipelines).
    /// The species meshes (for the felled-tree bodies, ADR 0009).
    pub(crate) fn botanical(&self) -> &BotanicalGpu {
        &self.botanical
    }

    pub(crate) fn leaf_layout(&self) -> &wgpu::BindGroupLayout {
        self.botanical.leaf_layout()
    }

    /// Bind group of the leaf and bark textures.
    pub(crate) fn leaf_group(&self) -> &wgpu::BindGroup {
        self.botanical.leaf_group()
    }

    /// Bakes the impostor of botanical species `slot` now (tests).
    #[cfg(test)]
    pub(crate) fn bake_impostor(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot: usize,
    ) -> bool {
        self.impostors
            .ensure_resident(device, queue, &self.botanical, slot)
            .is_some()
    }

    /// Number of species with botanical meshes (and impostors).
    #[cfg(test)]
    pub(crate) fn species_count(&self) -> usize {
        self.botanical.slot_count()
    }

    pub(crate) fn tier(&self) -> TreeDetailTier {
        self.botanical.tier()
    }

    pub(crate) fn stats(&self) -> TreeStats {
        let mut s = self.stats;
        s.bytes = self.botanical.bytes()
            + self.impostors.bytes()
            + self.meshes.iter().map(|m| m.bytes).sum::<u64>()
            + self
                .main
                .iter()
                .chain(&self.shadow)
                .map(Bucket::bytes)
                .sum::<u64>();
        s
    }

    /// Culls every tree against the camera and the cascades and fills the instance buckets.
    /// Anchors are made camera relative with an `f64` subtraction.
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cam: DVec3,
        main: &Frustum,
        cascades: &[Frustum; CASCADES],
    ) {
        self.impostors.begin_frame();
        let mut main_lists: Vec<Vec<TreeInstGpu>> = vec![Vec::new(); 2 * TREE_LODS];
        let mut shadow_lists: Vec<[Vec<TreeInstGpu>; CASCADES]> =
            (0..2 * SHADOW_LODS).map(|_| Default::default()).collect();
        let bot_n = self.botanical.bucket_count();
        let mut bot_main: Vec<Vec<TreeInstGpu>> = vec![Vec::new(); bot_n];
        let mut bot_shadow: Vec<[Vec<TreeInstGpu>; CASCADES]> =
            (0..bot_n).map(|_| Default::default()).collect();
        let (mut imp_main, mut imp_shadow) = (Vec::new(), Vec::new());
        for t in &self.trees {
            let rel = (DVec3::new(
                f64::from(t.anchor_m[0]),
                f64::from(t.anchor_m[1]),
                f64::from(t.anchor_m[2]),
            ) - cam)
                .as_vec3();
            let dist = rel.length();
            if dist > MAX_TREE_DISTANCE_M {
                continue;
            }
            let lod = usize::from(dist >= LOD1_START_M) + usize::from(dist >= LOD2_START_M);
            let species_slot = self.botanical.slot(t.species_index);
            // Far species trees are impostors; the rest keep the silhouette meshes.
            if lod == 2
                && let Some(slot) = species_slot.filter(|&s| self.impostors.request(s))
            {
                let (min, max) = self.impostors.bounds(slot, rel, t.height_m);
                let inst = TreeInstGpu::new(t, rel)
                    .with_season(self.botanical.season_codes(slot))
                    .with_slot(slot);
                if main.intersects_aabb(min, max) {
                    imp_main.push(inst);
                }
                if cascades[SHADOW_CASCADE].intersects_aabb(min, max) {
                    imp_shadow.push(inst);
                }
                continue;
            }
            let slot = species_slot.filter(|_| lod < 2);
            let reach = if slot.is_some() {
                (t.crown_radius_m * 1.3).max(t.height_m * 0.25) + 0.8
            } else {
                t.crown_radius_m * 1.15 + 0.6
            };
            let min = Vec3::new(rel.x - reach, rel.y - 0.6, rel.z - reach);
            let max = Vec3::new(rel.x + reach, rel.y + t.height_m * 1.03, rel.z + reach);
            let inst = TreeInstGpu::new(t, rel);
            if let Some(slot) = slot {
                let inst = inst.with_season(self.botanical.season_codes(slot));
                let b = BotanicalGpu::bucket(slot, t.seed, lod);
                if main.intersects_aabb(min, max) {
                    bot_main[b].push(inst);
                }
                for (c, f) in cascades.iter().enumerate() {
                    if f.intersects_aabb(min, max) {
                        bot_shadow[b][c].push(inst);
                    }
                }
                continue;
            }
            let a = t.archetype().index();
            if main.intersects_aabb(min, max) {
                main_lists[a * TREE_LODS + lod].push(inst);
            }
            if lod < SHADOW_LODS {
                for (c, f) in cascades.iter().enumerate() {
                    if f.intersects_aabb(min, max) {
                        shadow_lists[a * SHADOW_LODS + lod][c].push(inst);
                    }
                }
            }
        }
        let mut stats = TreeStats {
            total: self.trees.len(),
            ..TreeStats::default()
        };
        for (i, list) in main_lists.iter().enumerate() {
            self.main[i].upload(device, queue, list);
            stats.drawn[i % TREE_LODS] += list.len();
            stats.triangles += list.len() as u64 * self.meshes[i].triangles;
        }
        for (i, lists) in shadow_lists.iter().enumerate() {
            let mut all = Vec::new();
            for (c, l) in lists.iter().enumerate() {
                self.shadow_ranges[i][c] = (all.len() as u32, (all.len() + l.len()) as u32);
                all.extend_from_slice(l);
            }
            self.shadow[i].upload(device, queue, &all);
        }
        self.impostors.bake_pending(device, queue, &self.botanical);
        self.botanical.upload(device, queue, &bot_main, &bot_shadow);
        self.impostors.upload(device, queue, &imp_main, &imp_shadow);
        stats.drawn[2] += self.impostors.drawn();
        stats.triangles += 2 * self.impostors.drawn() as u64;
        let bs = self.botanical.stats();
        stats.triangles += bs.triangles;
        for (d, n) in stats.drawn.iter_mut().zip(bs.drawn) {
            *d += n;
        }
        self.stats = stats;
    }

    pub(crate) fn draw_main(&self, pass: &mut wgpu::RenderPass<'_>, frame_bind: &wgpu::BindGroup) {
        self.botanical.draw_main(pass, frame_bind);
        self.impostors.draw_main(pass, frame_bind);
        pass.set_pipeline(&self.main_pipeline);
        pass.set_bind_group(0, frame_bind, &[]);
        for (i, bucket) in self.main.iter().enumerate() {
            Self::draw(pass, &self.meshes[i], bucket, 0..bucket.len);
        }
    }

    pub(crate) fn draw_shadow(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        cascade: usize,
        cascade_bind: &wgpu::BindGroup,
    ) {
        self.botanical.draw_shadow(pass, cascade, cascade_bind);
        self.impostors.draw_shadow(pass, cascade, cascade_bind);
        pass.set_pipeline(&self.shadow_pipeline);
        pass.set_bind_group(0, cascade_bind, &[]);
        for (i, bucket) in self.shadow.iter().enumerate() {
            let (a, lod) = (i / SHADOW_LODS, i % SHADOW_LODS);
            let (start, end) = self.shadow_ranges[i][cascade];
            Self::draw(pass, &self.meshes[a * TREE_LODS + lod], bucket, start..end);
        }
    }

    fn draw(
        pass: &mut wgpu::RenderPass<'_>,
        mesh: &GpuMesh,
        bucket: &Bucket,
        range: std::ops::Range<u32>,
    ) {
        let Some(buffer) = &bucket.buffer else {
            return;
        };
        if range.is_empty() {
            return;
        }
        pass.set_vertex_buffer(0, mesh.vertex.slice(..));
        pass.set_vertex_buffer(1, buffer.slice(..));
        pass.set_index_buffer(mesh.index.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..mesh.index_count, 0, range);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [TreeArchetype; 2] = [TreeArchetype::Broadleaf, TreeArchetype::Conifer];

    #[test]
    fn meshes_are_valid_and_lods_shrink() {
        for arch in ALL {
            let mut prev = usize::MAX;
            for lod in 0..TREE_LODS {
                let m = build_tree_mesh(arch, lod);
                let n = m.vertices.len() as u32;
                assert!(!m.indices.is_empty() && m.indices.len().is_multiple_of(3));
                assert!(m.indices.iter().all(|&i| i < n), "{arch:?} {lod}");
                assert!(
                    m.indices
                        .chunks_exact(3)
                        .all(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
                );
                for v in &m.vertices {
                    let all = v
                        .pos
                        .iter()
                        .chain(&v.normal)
                        .chain(&v.offset)
                        .chain([&v.part, &v.tint]);
                    assert!(all.into_iter().all(|c| c.is_finite()));
                    let len = Vec3::from(v.normal).length();
                    assert!((len - 1.0).abs() < 1.0e-3, "normal length {len}");
                    assert!((-0.15..=1.2).contains(&v.pos[1]), "y {:?}", v.pos);
                    assert!(v.tint > 0.2 && v.tint < 1.3);
                }
                let tris = m.triangle_count();
                assert!(tris < prev, "{arch:?} LOD {lod}: {tris} !< {prev}");
                prev = tris;
            }
        }
    }

    #[test]
    fn triangle_budgets_match_the_spec() {
        let t = |a, l| build_tree_mesh(a, l).triangle_count();
        assert!((36..=60).contains(&t(TreeArchetype::Broadleaf, 2)));
        assert!((36..=60).contains(&t(TreeArchetype::Conifer, 2)));
        assert!((120..=180).contains(&t(TreeArchetype::Broadleaf, 1)));
        assert!((120..=180).contains(&t(TreeArchetype::Conifer, 1)));
        assert!(t(TreeArchetype::Broadleaf, 0) > 400);
        assert!(t(TreeArchetype::Conifer, 0) > 200);
    }

    #[test]
    fn triangles_face_their_normals() {
        for arch in ALL {
            for lod in 0..TREE_LODS {
                let m = build_tree_mesh(arch, lod);
                for t in m.indices.chunks_exact(3) {
                    let p = |i: u32| {
                        let v = &m.vertices[i as usize];
                        Vec3::from(v.pos) + Vec3::from(v.offset) * 0.03
                    };
                    let face = (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0]));
                    let n: Vec3 = t
                        .iter()
                        .map(|&i| Vec3::from(m.vertices[i as usize].normal))
                        .sum();
                    assert!(face.dot(n) >= 0.0, "{arch:?} {lod}");
                }
            }
        }
    }

    #[test]
    fn meshes_are_deterministic() {
        for arch in ALL {
            let (a, b) = (build_tree_mesh(arch, 0), build_tree_mesh(arch, 0));
            assert_eq!(a.vertices, b.vertices);
            assert_eq!(a.indices, b.indices);
        }
    }

    #[test]
    fn tree_shaders_validate() {
        let terrain = include_str!("../assets/shaders/smooth_terrain.wgsl");
        for (name, src) in [
            ("trees", main_wgsl(terrain)),
            ("trees shadow", shadow_wgsl()),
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
