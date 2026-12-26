//! Landscape scatter: angular boulders, cliff-foot talus, fallen logs, snags, woody shrubs and
//! the understory (hazel, juniper, berry bushes, bracken, saplings, sedges, moss, fungi and leaf
//! litter) that stand on the live voxel surface, and vines that hang over its edges.
//!
//! * **Rules** are data (`assets/data/scatter.ron`, [`cw_data::ScatterRegistry`]); nothing here
//!   names a material, a species or a rule.
//! * **Placement** ([`collect_scatter`], `place`) runs next to `collect_cover` whenever a chunk
//!   meshes: one roll per rule and 0.4 m cell, keyed on the column and the height of its surface
//!   voxel, so digging the support away re-rolls the item. Suitability (surface material, slope,
//!   water, steep faces, rock and wood nearby, shade under a crown, elevation) is read from the
//!   voxels and the tree grid ([`ScatterCanopy`]); a rule may grow a clump around each item.
//! * **Meshes** are procedural: faceted boulders and deadwood in `props`, the understory in
//!   `understory`, all reusing the botanical tube and leaf-card builder.
//! * **Drawing** (`gpu`) is one instanced draw per mesh with `smooth_scatter.wgsl`. Each item
//!   shrinks away towards its own fade distance (closer for floor clutter, thinned with a per-item
//!   share for the understory). Rock and deadwood cast shadows into the two nearest cascades, the
//!   woody mid-story casts alpha-tested ones closer in.
//! * **Motion** (`smooth_scatter.wgsl`): each mesh has a flexibility ([`motion`]) that scales the
//!   coherent wind gusts and the push of bend actors (player, animals); rock, deadwood and floor
//!   clutter stand still. A dark contact band at the foot grounds every item.
//! * **Edits** (`edits`): picked berries, cleared shrubs and loose items picked up, keyed per item ([`ScatterKey`]).

mod canopy;
mod edits;
mod gpu;
mod place;
mod props;
mod understory;

pub use canopy::{ScatterCanopy, chunks_in_areas};
pub use edits::{
    EDITS_VERSION, EditsError, SavedKey, SavedPick, ScatterEdits, ScatterKey, UnderstoryEditsSave,
};
pub(crate) use gpu::ScatterGpu;
pub use gpu::{ScatterHit, UnderstoryCover};
#[cfg(test)]
pub(crate) use gpu::{scatter_wgsl, shadow_wgsl};
pub use place::collect_scatter;
pub use props::{boulder_mesh, log_mesh, shrub_mesh, snag_mesh};
pub use understory::{
    berry_bush_meshes, bracken_mesh, fungi_mesh, hazel_mesh, juniper_mesh, litter_mesh, moss_mesh,
    sapling_mesh, sedge_mesh, vine_mesh,
};

use crate::botanical::BotMesh;
use crate::foliage_season::SeasonLook;
use cw_core::glam::{Vec2, Vec3};
use cw_data::{BarkStyle, ScatterKind};
use std::f32::consts::TAU;

/// Items are culled (and shrunk away) beyond this distance at most, m.
pub const CULL_DISTANCE_M: f32 = 120.0;
/// Number of boulder variants.
pub const BOULDER_VARIANTS: usize = 3;
/// Mesh slots: boulders (3 variants at LOD 0, then at LOD 1), then one per kind below.
const MESH_LOG: usize = 2 * BOULDER_VARIANTS;
const MESH_SNAG: usize = MESH_LOG + 1;
const MESH_SHRUB: usize = MESH_SNAG + 1;
const MESH_HAZEL: usize = MESH_SHRUB + 1;
const MESH_JUNIPER: usize = MESH_HAZEL + 1;
const MESH_BERRY: usize = MESH_JUNIPER + 1;
/// The fruit of a berry bush: drawn with the bush's transform while it carries fruit.
const MESH_BERRY_FRUIT: usize = MESH_BERRY + 1;
const MESH_BRACKEN: usize = MESH_BERRY_FRUIT + 1;
const MESH_SAPLING: usize = MESH_BRACKEN + 1;
const MESH_SEDGE: usize = MESH_SAPLING + 1;
const MESH_MOSS: usize = MESH_SEDGE + 1;
const MESH_FUNGI: usize = MESH_MOSS + 1;
const MESH_LITTER: usize = MESH_FUNGI + 1;
const MESH_VINE: usize = MESH_LITTER + 1;
const MESH_COUNT: usize = MESH_VINE + 1;

/// Vertex part: bare rock.
pub const PART_ROCK: f32 = 0.0;
/// Vertex part: bark (wood tube).
pub const PART_BARK: f32 = 1.0;
/// Vertex part: alpha-tested leaf card.
pub const PART_LEAF: f32 = 2.0;
/// Vertex part: broken wood end.
pub const PART_CUT: f32 = 3.0;
/// Vertex part: soft organic surface (moss, fungi) in the tint or the accent colour.
pub const PART_SOFT: f32 = 4.0;

/// How the items of a kind are drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Look {
    /// Mesh slot (for boulders the first variant; the variant is rolled per item).
    mesh: usize,
    /// Farthest fade distance, m.
    cull_m: f32,
    /// Whether the fade distance is thinned per item (60 to 100 % of `cull_m`), so the layer
    /// gets sparser with distance instead of ending at one ring.
    thin: bool,
}

fn look(kind: ScatterKind) -> Look {
    let (mesh, cull_m, thin) = match kind {
        ScatterKind::Boulder => (0, CULL_DISTANCE_M, false),
        ScatterKind::FallenLog => (MESH_LOG, CULL_DISTANCE_M, false),
        ScatterKind::Snag => (MESH_SNAG, CULL_DISTANCE_M, false),
        ScatterKind::Shrub => (MESH_SHRUB, CULL_DISTANCE_M, false),
        ScatterKind::HazelShrub => (MESH_HAZEL, CULL_DISTANCE_M, true),
        ScatterKind::Sapling => (MESH_SAPLING, CULL_DISTANCE_M, true),
        ScatterKind::JuniperShrub => (MESH_JUNIPER, 100.0, true),
        ScatterKind::BerryBush => (MESH_BERRY, 100.0, true),
        ScatterKind::Bracken => (MESH_BRACKEN, 75.0, true),
        ScatterKind::SedgeClump => (MESH_SEDGE, 75.0, true),
        ScatterKind::MossCushion => (MESH_MOSS, 45.0, true),
        ScatterKind::FloorFungi => (MESH_FUNGI, 40.0, true),
        ScatterKind::LeafLitter => (MESH_LITTER, 45.0, true),
        ScatterKind::HangingVine => (MESH_VINE, 100.0, true),
    };
    Look { mesh, cull_m, thin }
}

/// What a mesh slot casts into the near shadow cascades.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cast {
    None,
    /// Solid (rock, deadwood): the depth-only pipeline.
    Opaque,
    /// Woody shrubs: alpha-tested leaf cards.
    Leafy,
}

fn cast(slot: usize) -> Cast {
    match slot {
        s if s < BOULDER_VARIANTS => Cast::None,
        s if s < 2 * BOULDER_VARIANTS => Cast::Opaque,
        MESH_LOG | MESH_SNAG => Cast::Opaque,
        MESH_SHRUB | MESH_HAZEL | MESH_JUNIPER | MESH_BERRY | MESH_SAPLING | MESH_VINE => {
            Cast::Leafy
        }
        _ => Cast::None,
    }
}

/// How a mesh slot moves and meets the ground.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Motion {
    /// 0 rigid .. 1 soft: scales the wind sway and the push of bend actors.
    flex: f32,
    /// Height of the dark contact band at the foot, m of the nominal mesh (0: none).
    contact_m: f32,
    /// Whether it hangs down from its anchor (its free end is below, and its local +z faces away
    /// from the wall it must not swing into).
    hangs: bool,
}

fn motion(slot: usize) -> Motion {
    let (flex, contact_m) = match slot {
        s if s < 2 * BOULDER_VARIANTS => (0.0, 0.25),
        MESH_LOG => (0.0, 0.18),
        MESH_SNAG => (0.0, 0.35),
        MESH_SHRUB | MESH_HAZEL => (0.35, 0.40),
        MESH_JUNIPER => (0.15, 0.25),
        MESH_BERRY | MESH_BERRY_FRUIT => (0.35, 0.30),
        MESH_BRACKEN => (0.9, 0.20),
        MESH_SAPLING => (0.5, 0.30),
        MESH_SEDGE => (1.0, 0.15),
        MESH_MOSS => (0.0, 0.06),
        MESH_FUNGI => (0.0, 0.04),
        MESH_VINE => (0.5, 0.0),
        _ => (0.0, 0.0),
    };
    Motion {
        flex,
        contact_m,
        hangs: slot == MESH_VINE,
    }
}

/// Whether the items of a mesh slot can be cleared away by the player (the woody mid-story and
/// ferns; never rock or deadwood).
pub(crate) fn clearable(mesh: u8) -> bool {
    matches!(
        usize::from(mesh),
        MESH_SHRUB | MESH_HAZEL | MESH_JUNIPER | MESH_BERRY | MESH_BRACKEN | MESH_SAPLING
    )
}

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
    /// layer (bark: the bark style layer), w: accent share of a soft part (0 the rule's tint, 1 its accent colour), or 1 on the
    /// bark of living stems (twig bark colour instead of the tint).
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

    /// A smooth vertex of a soft part (moss, fungi): `accent` 0 takes the tint, 1 the accent.
    fn soft_vertex(&mut self, p: Vec3, n: Vec3, uv: Vec2, ambient: f32, accent: f32) -> u32 {
        self.vertices.push(ScatterVertex {
            pos: p.to_array(),
            normal: n.normalize_or(Vec3::Y).to_array(),
            uv: uv.to_array(),
            data: [PART_SOFT, ambient, 0.0, accent],
        });
        (self.vertices.len() - 1) as u32
    }

    /// A triangle of existing vertices, wound so that it faces the way its vertex normals point.
    fn tri_facing(&mut self, t: [u32; 3]) {
        let p = t.map(|i| Vec3::from(self.vertices[i as usize].pos));
        let n: Vec3 = t
            .iter()
            .map(|&i| Vec3::from(self.vertices[i as usize].normal))
            .sum();
        if (p[1] - p[0]).cross(p[2] - p[0]).dot(n) < 0.0 {
            self.indices.extend([t[0], t[2], t[1]]);
        } else {
            self.indices.extend(t);
        }
    }

    /// A soft surface of revolution around the vertical through `foot`, leaning by `lean` per
    /// metre of height. `profile` lists `(radius, height, ambient)` from one end to the other,
    /// with the outside on the right of the direction of travel in the (radius, height) plane.
    fn lathe(
        &mut self,
        foot: Vec3,
        lean: Vec3,
        profile: &[(f32, f32, f32)],
        segs: usize,
        accent: f32,
    ) {
        let n = profile.len();
        let mut rows = Vec::with_capacity(n);
        for (i, &(r, y, ambient)) in profile.iter().enumerate() {
            let (a, b) = (profile[i.saturating_sub(1)], profile[(i + 1).min(n - 1)]);
            let normal2 = Vec2::new(b.1 - a.1, -(b.0 - a.0)).normalize_or(Vec2::Y);
            let row: Vec<u32> = (0..segs)
                .map(|k| {
                    let ang = k as f32 / segs as f32 * TAU;
                    let radial = Vec3::new(ang.cos(), 0.0, ang.sin());
                    let p = foot + lean * y + radial * r + Vec3::Y * y;
                    let nrm = radial * normal2.x + Vec3::Y * normal2.y;
                    let uv = Vec2::new(k as f32 / segs as f32, i as f32 / n as f32);
                    self.soft_vertex(p, nrm, uv, ambient, accent)
                })
                .collect();
            rows.push(row);
        }
        for i in 0..n - 1 {
            for k in 0..segs {
                let k1 = (k + 1) % segs;
                let (a0, a1, b0, b1) = (rows[i][k], rows[i][k1], rows[i + 1][k], rows[i + 1][k1]);
                self.tri_facing([a0, b0, b1]);
                self.tri_facing([a0, b1, a1]);
            }
        }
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

    /// Appends a botanical mesh (positions already in metres). `twig_bark` marks its wood as
    /// living stems, drawn in the shared twig bark colour instead of the rule's tint (which is
    /// the leaf colour of a shrub but the wood colour of a log).
    fn append_bot(&mut self, m: &BotMesh, twig_bark: bool) {
        let base = self.vertices.len() as u32;
        for v in &m.vertices {
            let n = Vec3::new(
                f32::from(v.normal[0]),
                f32::from(v.normal[1]),
                f32::from(v.normal[2]),
            )
            .normalize_or(Vec3::Y);
            let leaf = v.extra[0] > 128;
            // Living stems are young wood in smooth bark, whatever the mesher's bark.
            let layer = if twig_bark && !leaf {
                BarkStyle::Smooth.layer()
            } else {
                v.extra[1]
            };
            self.vertices.push(ScatterVertex {
                pos: v.pos,
                normal: n.to_array(),
                uv: v.uv,
                data: [
                    if leaf { PART_LEAF } else { PART_BARK },
                    f32::from(v.extra[2]) / 255.0 * 1.25,
                    f32::from(layer),
                    if twig_bark && !leaf { 1.0 } else { 0.0 },
                ],
            });
        }
        self.indices.extend(m.indices.iter().map(|&i| i + base));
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

fn smooth01(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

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
    /// Linear RGB of the accent parts (berries, florets, fungus stems).
    pub accent: [f32; 3],
    /// Perceptual roughness.
    pub roughness: f32,
    /// Mesh slot (`0..BOULDER_VARIANTS` boulder variants, then deadwood, shrubs, understory).
    pub mesh: u8,
    /// Leaf-card layer replacing the mesh's own, if the rule names one.
    pub style: Option<u8>,
    /// Autumn and blossom colours of the leaf cards.
    pub season: SeasonLook,
    /// Distance at which the item has shrunk away, m.
    pub fade_m: f32,
    /// Whether the companion fruit mesh is drawn with it (berry bushes until harvested).
    pub fruit: bool,
    /// Animals may hide in it (the rule's `animal_cover`).
    pub animal_cover: bool,
    /// Browsers may feed at it (the rule's `browse`).
    pub browse: bool,
    /// Index of the rule whose [`cw_data::ResolvedPickup`] picking it up by hand gives (`None`:
    /// it cannot be picked up).
    pub pickup: Option<u16>,
}

impl ScatterPoint {
    /// Whether the player can take the whole item away: a shrub to clear or a loose item.
    pub(crate) fn removable(&self) -> bool {
        self.pickup.is_some() || clearable(self.mesh)
    }

    /// A rock proxy (physical boulders, ADR 0009): no accent, no card style, the full distance.
    pub fn rock(
        pos_m: [f32; 3],
        scale: f32,
        rot: [f32; 4],
        color: [f32; 3],
        roughness: f32,
        variant: u8,
    ) -> Self {
        Self {
            pos_m,
            scale,
            rot,
            color,
            accent: color,
            roughness,
            mesh: variant,
            style: None,
            season: SeasonLook::default(),
            fade_m: CULL_DISTANCE_M,
            fruit: false,
            animal_cover: false,
            browse: false,
            pickup: None,
        }
    }
}

/// All meshes in slot order: boulders at LOD 0 and 1, log, snag, shrub, hazel, juniper, berry
/// bush and its fruit, bracken, sapling, sedge, moss, fungi, litter, hanging vine.
pub fn scatter_meshes() -> Vec<ScatterMesh> {
    let mut v: Vec<ScatterMesh> = (0..BOULDER_VARIANTS).map(|i| boulder_mesh(i, 0)).collect();
    v.extend((0..BOULDER_VARIANTS).map(|i| boulder_mesh(i, 1)));
    let (bush, fruit) = berry_bush_meshes();
    v.extend([
        log_mesh(),
        snag_mesh(),
        shrub_mesh(),
        hazel_mesh(),
        juniper_mesh(),
        bush,
        fruit,
        bracken_mesh(),
        sapling_mesh(),
        sedge_mesh(),
        moss_mesh(),
        fungi_mesh(),
        litter_mesh(),
        vine_mesh(),
    ]);
    v
}

#[cfg(test)]
mod tests {
    use super::*;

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
            // Sits on the ground plane (a log or snag has its feet at y = 0 within a hand); a vine
            // hangs from it.
            if i == MESH_VINE {
                assert!(hi.y < 0.35 && lo.y < -2.0, "mesh {i}: {lo} {hi}");
            } else {
                assert!(lo.y > -0.15 && lo.y < 0.25, "mesh {i}: lowest {}", lo.y);
            }
            let t = m.triangle_count();
            let (min_t, max_t) = match i {
                0..=2 => (800, 1500),
                3..=5 => (60, 100),
                MESH_SHRUB => (150, 700),
                _ => (20, 1500),
            };
            assert!((min_t..=max_t).contains(&t), "mesh {i}: {t} triangles");
            assert!(hi.y > 0.02, "mesh {i} is flat");
        }
    }

    #[test]
    fn every_kind_has_a_mesh_and_a_sane_distance() {
        use ScatterKind::*;
        for kind in [
            Boulder,
            FallenLog,
            Snag,
            Shrub,
            HazelShrub,
            JuniperShrub,
            BerryBush,
            Bracken,
            Sapling,
            MossCushion,
            FloorFungi,
            LeafLitter,
            SedgeClump,
            HangingVine,
        ] {
            let l = look(kind);
            assert!(l.mesh < MESH_COUNT && l.mesh != MESH_BERRY_FRUIT);
            assert!(l.cull_m > 30.0 && l.cull_m <= CULL_DISTANCE_M);
        }
        // Floor clutter fades well before the shrubs; the woody mid-story casts shadows.
        assert!(look(MossCushion).cull_m < 50.0 && look(HazelShrub).cull_m >= 90.0);
        for kind in [HazelShrub, JuniperShrub, BerryBush, Sapling, HangingVine] {
            assert_eq!(cast(look(kind).mesh), Cast::Leafy);
        }
        assert_eq!(cast(MESH_BERRY_FRUIT), Cast::None);
        assert_eq!(cast(MESH_LOG), Cast::Opaque);
    }

    #[test]
    fn soft_plants_sway_and_rigid_items_stand_still() {
        use ScatterKind::*;
        for kind in [
            Boulder,
            FallenLog,
            Snag,
            MossCushion,
            FloorFungi,
            LeafLitter,
        ] {
            assert_eq!(motion(look(kind).mesh).flex, 0.0, "{kind:?}");
            assert!(!clearable(look(kind).mesh as u8), "{kind:?}");
        }
        let flex = |k| motion(look(k).mesh).flex;
        assert!(flex(SedgeClump) > flex(HazelShrub) && flex(Bracken) > flex(Sapling));
        assert!(flex(HazelShrub) > flex(JuniperShrub) && flex(JuniperShrub) > 0.0);
        // The fruit moves exactly with its bush.
        assert_eq!(motion(MESH_BERRY), motion(MESH_BERRY_FRUIT));
        for kind in [HazelShrub, JuniperShrub, BerryBush, Bracken, Sapling] {
            assert!(clearable(look(kind).mesh as u8), "{kind:?}");
        }
        assert!(flex(HangingVine) > 0.0 && motion(MESH_VINE).hangs);
        for slot in 0..MESH_COUNT {
            let m = motion(slot);
            assert_eq!(m.hangs, slot == MESH_VINE);
            assert!((0.0..=1.0).contains(&m.flex) && (0.0..0.5).contains(&m.contact_m));
        }
    }
}
