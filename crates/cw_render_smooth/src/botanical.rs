//! Species-accurate tree meshes grown from `cw_flora` skeletons (Tier B "game" and Tier C "hero").
//!
//! For every species with a morphology, two seeded skeletons are grown at [`GROWTH_T`] and
//! meshed at two levels of detail (LOD 0 under 50 m, LOD 1 to 140 m; farther trees are the
//! octahedral impostors of [`crate::impostors`], baked from the LOD 0 mesh). Meshes are normalised by the skeleton height, so an
//! instance scales them to its own `height_m`. Wood is tapered tubes in the bark of the species
//! ([`cw_data::BarkStyle`]); foliage is alpha-tested leaf-sprig cards (texture layer chosen by
//! [`crate::foliage_tex::leaf_style`]) with canopy normals blended 60 % outward from the crown
//! centre and inner-crown ambient darkening. Trees also get buttress roots, flared limb collars
//! and dead branch stubs (`detail`), paid for out of the same wood triangle budget.

mod detail;

use crate::foliage_season::SeasonLook;
use crate::foliage_tex::{is_needle_style, leaf_style};
use crate::trees::TreeDetailTier;
use cw_core::glam::Vec3;
use cw_core::rng::Pcg32;
use cw_data::{BarkStyle, GrowthForm, PlantMorphology, PlantSpecies, SpeciesId};
use cw_flora::{BranchSegment, EnvFactors, PlantSkeleton, generate_skeleton};
use std::f32::consts::TAU;

/// Growth stage the skeletons are grown at.
pub const GROWTH_T: f32 = 0.85;
/// Seeded skeleton variations per species.
pub const VARIATIONS: usize = 2;
/// Levels of detail built per variation (the third level is the Stage 2B silhouette).
pub const BOT_LODS: usize = 2;
/// How far below the base the trunk root flare reaches, m.
const ROOT_DEPTH_M: f32 = 0.65;
/// Tint multiplier at the buried end of the root flare (ambient-occlusion look).
const ROOT_BASE_TINT: f32 = 0.72;
/// Triangle budget of the wood at LOD 0 of the game tier.
const GAME_WOOD_TRIS: usize = 2400;
/// Arched frond cards (8 triangles each) aimed at for LOD 0 of the game tier.
const GAME_CARDS: usize = 410;
/// Wood triangle budget at LOD 1.
const LOD1_WOOD_TRIS: usize = 220;
/// Card count aimed at for LOD 1.
const LOD1_CARDS: usize = 200;
/// Ridges of the hero bark displacement around the trunk.
const BARK_RIDGES: f32 = 5.0;
/// How far the tip of an arched frond sags below its base, as a share of its size.
const ARCH_DROOP: f32 = 0.22;
/// How far the side edges of an arched frond lift off its midline, as a share of its size.
const ARCH_CUP: f32 = 0.1;

/// One vertex of a botanical mesh (28 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BotVertex {
    /// Position in tree space: metres divided by the skeleton height, y up, base at 0.
    pub pos: [f32; 3],
    /// Unit normal, snorm8; the fourth byte is 127 on dead weathered wood, else 0.
    pub normal: [i8; 4],
    /// Texture coordinates (cards: sprig texture; wood: around, along in metres).
    pub uv: [f32; 2],
    /// unorm8: part (0 wood, 255 leaf card), texture layer (the leaf style of a card, the bark
    /// style of wood; the byte is the layer index, so shaders decode `round(extra.y * 255)`),
    /// ambient tint, wind weight.
    pub extra: [u8; 4],
}

/// A botanical tree mesh.
#[derive(Clone, Debug, Default)]
pub struct BotMesh {
    /// Vertices.
    pub vertices: Vec<BotVertex>,
    /// Triangle list.
    pub indices: Vec<u32>,
}

impl BotMesh {
    /// Number of triangles.
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Bytes of vertex and index data.
    pub fn bytes(&self) -> u64 {
        (self.vertices.len() * size_of::<BotVertex>() + self.indices.len() * 4) as u64
    }
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub(crate) struct Mesher {
    v: Vec<BotVertex>,
    i: Vec<u32>,
    inv_h: f32,
    height_m: f32,
    crown_base_m: f32,
    crown_c: Vec3,
    crown_r: f32,
    style: u8,
    /// Bark texture layer of the wood.
    bark: u8,
    /// Whether the wood being added is dead and weathered.
    dead: bool,
    /// End rings of the tubes so far by position (mm): a tube that starts there continues it.
    joints: std::collections::BTreeMap<[i32; 3], Joint>,
}

/// The end ring of a tube, kept so a tube that starts at the same point shares its vertices and
/// carries the ring frame on (parallel transport), which hides the step between segments.
struct Joint {
    end: Vec3,
    u: Vec3,
    sides: usize,
    radius: f32,
    ring: Vec<u32>,
    /// Bark `v` (metres along the branch) at the end ring.
    v: f32,
}

impl Mesher {
    /// A mesher for landscape props (logs, snags, shrubs): positions stay in metres, wood tubes
    /// take no crown tint, leaf cards are tinted by their distance from `crown_c` (radius
    /// `crown_r`) with the leaf texture layer `style`.
    pub(crate) fn for_props(style: u8, crown_c: Vec3, crown_r: f32, height_m: f32) -> Self {
        Self {
            v: Vec::new(),
            i: Vec::new(),
            inv_h: 1.0,
            height_m,
            crown_base_m: f32::MAX,
            crown_c,
            crown_r,
            style,
            bark: BarkStyle::Furrowed.layer(),
            dead: false,
            joints: std::collections::BTreeMap::new(),
        }
    }

    /// The finished mesh.
    pub(crate) fn into_mesh(self) -> BotMesh {
        BotMesh {
            vertices: self.v,
            indices: self.i,
        }
    }

    fn push(&mut self, p: Vec3, n: Vec3, uv: [f32; 2], leaf: bool, tint: f32, wind: f32) -> u32 {
        let n = n.normalize_or(Vec3::Y);
        let q = |x: f32| (x.clamp(-1.0, 1.0) * 127.0).round() as i8;
        let u = |x: f32| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
        self.v.push(BotVertex {
            pos: (p * self.inv_h).to_array(),
            normal: [q(n.x), q(n.y), q(n.z), if self.dead { 127 } else { 0 }],
            uv,
            extra: [
                if leaf { 255 } else { 0 },
                if leaf { self.style } else { self.bark },
                u(tint / 1.25),
                u(wind),
            ],
        });
        (self.v.len() - 1) as u32
    }

    fn crown_tint(&self, p: Vec3) -> f32 {
        let d = (p - self.crown_c).length() / self.crown_r.max(1.0e-3);
        (0.30 + 0.70 * smoothstep(0.1, 1.0, d) + 0.06 * (p.y / self.height_m)).min(1.2)
    }

    fn wind_at(&self, p: Vec3, order: u8, tip: f32) -> f32 {
        let hn = (p.y / self.height_m).clamp(0.0, 1.0);
        let base = if order == 0 {
            0.18 * hn * hn
        } else {
            0.12 + 0.35 * hn
        };
        (base + tip * 0.4).clamp(0.0, 1.0)
    }

    /// A tapered tube from `a` to `b`. `ridged` displaces the surface radially (hero bark). A
    /// tube that starts where the previous one ended (same side count, similar radius) reuses
    /// that end ring and keeps its angular frame, so chained segments read as one continuous
    /// organic cylinder instead of stepping at every joint.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn tube(
        &mut self,
        a: Vec3,
        b: Vec3,
        ra: f32,
        rb: f32,
        sides: usize,
        order: u8,
        ridged: bool,
    ) {
        let dir = (b - a).normalize_or(Vec3::Y);
        let key = |p: Vec3| [0, 1, 2].map(|k| (p[k] * 1000.0).round() as i32);
        let prev = self.joints.get(&key(a)).filter(|j| {
            j.sides == sides
                && (j.end - a).length() < 1.0e-3
                && (j.radius - ra).abs() <= 0.25 * ra.max(j.radius)
        });
        // Frame at the start (carried over from the previous ring) and at the end (transported
        // along the change of direction).
        let u0 = match &prev {
            Some(j) => (j.u - dir * j.u.dot(dir)).normalize_or(dir.any_orthonormal_vector()),
            None => dir.any_orthonormal_vector(),
        };
        let u1 = u0;
        let w0 = dir.cross(u0);
        let w1 = dir.cross(u1);
        // Bark texture coordinates: `u` around the circumference (repeated so the texture keeps
        // its scale on thick trunks), `v` along the branch in metres, continued across joints.
        let repeat = if order == 0 { 2.0 } else { 1.0 };
        let v0 = prev.as_ref().map_or(0.0, |j| j.v);
        let v1 = v0 + (b - a).length();
        let ring = |m: &mut Self, c: Vec3, r: f32, u: Vec3, w: Vec3, v: f32| -> Vec<u32> {
            let mut row = Vec::with_capacity(sides + 1);
            for k in 0..=sides {
                let ang = k as f32 / sides as f32 * TAU;
                let radial = u * ang.cos() + w * ang.sin();
                let (mut rr, mut n) = (r, radial);
                if ridged {
                    let ph = ang * BARK_RIDGES + c.y * 2.3;
                    rr = r * (1.0 + 0.06 * ph.sin());
                    let tang = -u * ang.sin() + w * ang.cos();
                    n = radial - tang * (0.06 * BARK_RIDGES * ph.cos());
                }
                let p = c + radial * rr;
                let tint = if order == 0 && p.y < m.crown_base_m {
                    1.0
                } else {
                    m.crown_tint(p).max(0.55)
                };
                let wind = m.wind_at(p, order, 0.0);
                let id = m.push(
                    p,
                    n,
                    [k as f32 / sides as f32 * repeat, v],
                    false,
                    tint,
                    wind,
                );
                row.push(id);
            }
            row
        };
        let start = match prev {
            Some(j) => j.ring.clone(),
            None => ring(self, a, ra, u0, w0, v0),
        };
        let end = ring(self, b, rb, u1, w1, v1);
        for k in 0..sides {
            let (a0, a1, b0, b1) = (start[k], start[k + 1], end[k], end[k + 1]);
            self.i.extend([a0, a1, b0, a1, b1, b0]);
        }
        self.joints.insert(
            key(b),
            Joint {
                end: b,
                u: u1,
                sides,
                radius: rb,
                ring: end,
                v: v1,
            },
        );
    }

    /// One leaf-sprig card: base at `base`, pointing along `axis`, `side` across, square `size`.
    /// `arched` makes a 2 x 2 quad frond (9 vertices, 8 triangles) that droops along its length
    /// like a weighted branchlet and cups across its width; otherwise a flat quad (LOD 1).
    pub(crate) fn card(&mut self, base: Vec3, axis: Vec3, side: Vec3, size: f32, arched: bool) {
        let centre = base + axis * (size * 0.5);
        let outward = (centre - self.crown_c).normalize_or(Vec3::Y);
        let mut face = axis.cross(side).normalize_or(Vec3::Y);
        if face.dot(outward) < 0.0 {
            face = -face;
        }
        if !arched {
            let n = (outward * 0.6 + face * 0.4).normalize_or(Vec3::Y);
            let hs = side * (size * 0.5);
            let corners = [
                (base - hs, [0.0, 1.0], 0.0),
                (base + hs, [1.0, 1.0], 0.0),
                (base + axis * size - hs, [0.0, 0.0], 1.0),
                (base + axis * size + hs, [1.0, 0.0], 1.0),
            ];
            let ids: Vec<u32> = corners
                .iter()
                .map(|&(p, uv, tip)| {
                    let tint = self.crown_tint(p);
                    let wind = self.wind_at(p, 1, tip);
                    self.push(p, n, uv, true, tint, wind)
                })
                .collect();
            self.i
                .extend([ids[0], ids[1], ids[2], ids[1], ids[3], ids[2]]);
            return;
        }
        // Surface over `(u, t)` in `0..1`: `t` along the axis (sags with t^2), `u` across (the
        // edges lift towards the viewer side, so the card is a shallow trough).
        let surf = |u: f32, t: f32| -> Vec3 {
            let x = u * 2.0 - 1.0;
            base + axis * (size * t) + side * (size * 0.5 * x)
                - Vec3::Y * (size * ARCH_DROOP * t * t)
                + face * (size * ARCH_CUP * x * x)
        };
        let e = 0.02;
        let mut ids = [0u32; 9];
        for (iv, t) in [0.0f32, 0.5, 1.0].into_iter().enumerate() {
            for (iu, u) in [0.0f32, 0.5, 1.0].into_iter().enumerate() {
                let p = surf(u, t);
                let du = surf((u + e).min(1.0), t) - surf((u - e).max(0.0), t);
                let dt = surf(u, (t + e).min(1.0)) - surf(u, (t - e).max(0.0));
                let mut fv = du.cross(dt).normalize_or(face);
                if fv.dot(face) < 0.0 {
                    fv = -fv;
                }
                let n = (outward * 0.6 + fv * 0.4).normalize_or(Vec3::Y);
                let tint = self.crown_tint(p);
                let wind = self.wind_at(p, 1, t);
                ids[iv * 3 + iu] = self.push(p, n, [u, 1.0 - t], true, tint, wind);
            }
        }
        for iv in 0..2 {
            for iu in 0..2 {
                let (a, b) = (ids[iv * 3 + iu], ids[iv * 3 + iu + 1]);
                let (c, d) = (ids[(iv + 1) * 3 + iu], ids[(iv + 1) * 3 + iu + 1]);
                self.i.extend([a, b, c, b, d, c]);
            }
        }
    }

    /// `count` crossed, tilted cards around the sprig end `end` growing along `dir`.
    pub(crate) fn cluster(
        &mut self,
        end: Vec3,
        dir: Vec3,
        count: usize,
        size: f32,
        rng: &mut Pcg32,
        arched: bool,
    ) {
        let u = dir.any_orthonormal_vector();
        let w = dir.cross(u);
        let phase = rng.next_f32() * TAU;
        for k in 0..count {
            let az = phase + k as f32 / count as f32 * TAU + (rng.next_f32() - 0.5) * 0.5;
            let tilt = 0.25 + 0.75 * rng.next_f32();
            let perp = u * az.cos() + w * az.sin();
            let axis = (dir * (1.0 - tilt * 0.5) + perp * tilt).normalize_or(dir);
            let roll = rng.next_f32() * TAU;
            let s0 = perp - axis * perp.dot(axis);
            let s0 = s0.normalize_or(axis.any_orthonormal_vector());
            let s1 = axis.cross(s0);
            let side = s0 * roll.cos() + s1 * roll.sin();
            let sz = size * (0.85 + 0.3 * rng.next_f32());
            self.card(
                end - dir * (sz * 0.35) + perp * (size * 0.12),
                axis,
                side,
                sz,
                arched,
            );
        }
    }
}

/// The last segment of `list[p..p + n]` that continues the chain started by `list[p]` (each segment
/// beginning where the previous one ends): the end of a decimated tube that stands in for them all.
fn covered_end(segs: &[BranchSegment], list: &[usize], p: usize, n: usize) -> usize {
    let mut j = p;
    while j + 1 < (p + n).min(list.len())
        && (segs[list[j + 1]].start_m - segs[list[j]].end_m).length() < 1.0e-3
    {
        j += 1;
    }
    list[j]
}

/// Builds the mesh of `skeleton` in `bark` for the tier and level of detail (`lod` 0 or 1).
pub fn build_botanical_mesh(
    skeleton: &PlantSkeleton,
    morph: &PlantMorphology,
    bark: BarkStyle,
    tier: TreeDetailTier,
    lod: usize,
    seed: u32,
) -> BotMesh {
    let height_m = skeleton.height_m.max(0.05);
    let segs = &skeleton.segments;
    let terminals: Vec<usize> = (0..segs.len()).filter(|&i| segs[i].is_terminal).collect();
    let centre = if terminals.is_empty() {
        Vec3::new(0.0, height_m * 0.6, 0.0)
    } else {
        terminals.iter().map(|&i| segs[i].end_m).sum::<Vec3>() / terminals.len() as f32
    };
    let crown_r = terminals
        .iter()
        .map(|&i| (segs[i].end_m - centre).length())
        .fold(0.3, f32::max);
    let mut m = Mesher {
        v: Vec::new(),
        i: Vec::new(),
        inv_h: 1.0 / height_m,
        height_m,
        crown_base_m: skeleton.crown_base_m,
        crown_c: centre,
        crown_r,
        style: leaf_style(morph) as u8,
        bark: bark.layer(),
        dead: false,
        joints: std::collections::BTreeMap::new(),
    };
    let hero = tier == TreeDetailTier::Hero && lod == 0;
    let mut rng = Pcg32::from_seed(u64::from(seed) ^ 0xC0DE_CAFE);
    let sides_of = |order: u8| -> usize {
        match (hero, lod, order) {
            (true, _, 0) => 12,
            (true, _, _) => 8,
            (_, 0, 0) => 8,
            (_, 0, 1) => 6,
            (_, 0, _) => 5,
            _ => 5,
        }
    };

    // Roots and stubs of a tree first: the branches share what is left of the wood budget.
    let quality = match (hero, lod) {
        (true, _) => detail::Quality::Hero,
        (_, 0) => detail::Quality::Game,
        _ => detail::Quality::Far,
    };
    let collars = if morph.form == GrowthForm::Tree {
        detail::add_roots(&mut m, skeleton, quality, seed);
        detail::add_stubs(&mut m, skeleton, quality, seed);
        detail::limb_collars(skeleton, quality)
    } else {
        detail::Collars::default()
    };
    // The buried flare of the trunk below counts too.
    let detail_tris = m.i.len() / 3 + 2 * sides_of(0) + collars.extra_segments() * 2 * sides_of(1);

    // Wood: segments to draw, each with the last segment its tube covers (itself unless decimated).
    let mut wood: Vec<(usize, usize)> = Vec::new();
    // Decimated LODs keep every `n`-th segment of `list` and end its tube at the last *covered* segment
    // of the same chain, so radii keep tapering monotonically instead of telescoping.
    let covered_end = |list: &[usize], p: usize, n: usize| covered_end(segs, list, p, n);
    if hero {
        wood.extend((0..segs.len()).map(|i| (i, i)));
    } else if lod == 0 {
        let mut idx: Vec<usize> = (0..segs.len()).filter(|&i| segs[i].order <= 3).collect();
        idx.sort_by(|&a, &b| segs[b].r0_m.total_cmp(&segs[a].r0_m).then(a.cmp(&b)));
        let mut tris = detail_tris;
        for i in idx {
            let t = sides_of(segs[i].order) * 2;
            if tris + t > GAME_WOOD_TRIS {
                break;
            }
            tris += t;
            wood.push((i, i));
        }
        wood.sort_by_key(|&(i, _)| i);
    } else {
        let trunk: Vec<usize> = (0..segs.len()).filter(|&i| segs[i].order == 0).collect();
        let step = trunk.len().div_ceil(6).max(1);
        wood.extend(
            (0..trunk.len())
                .step_by(step)
                .map(|p| (trunk[p], covered_end(&trunk, p, step))),
        );
        let limbs: Vec<usize> = (0..segs.len()).filter(|&i| segs[i].order == 1).collect();
        let budget = (LOD1_WOOD_TRIS / 10).saturating_sub(wood.len());
        let k = limbs.len().div_ceil(budget.max(1)).max(1);
        let reach = k.min(2);
        wood.extend(
            (0..limbs.len())
                .step_by(k)
                .map(|p| (limbs[p], covered_end(&limbs, p, reach))),
        );
    }
    for &(i, last) in &wood {
        let s = &segs[i];
        let sides = sides_of(s.order);
        let mut a = s.start_m;
        let mut b = segs[last].end_m;
        let (ra, rb) = (s.r0_m, segs[last].r1_m);
        if lod == 0 && s.order == 0 && s.start_m.y < 0.05 {
            // Root flare continues the trunk axis below ground (biased towards -Y so it enters
            // the soil cleanly on slopes), widening and darkening towards its buried end.
            let axis = (s.end_m - s.start_m).normalize_or(Vec3::Y);
            let dir = (-axis - Vec3::Y * 0.5).normalize_or(-Vec3::Y);
            let down = a + dir * (ROOT_DEPTH_M / dir.y.abs().max(0.3));
            let first = m.v.len();
            m.tube(down, a, ra * 1.25, ra, sides, 0, hero);
            for v in &mut m.v[first..first + sides + 1] {
                v.extra[2] = (f32::from(v.extra[2]) * ROOT_BASE_TINT).round() as u8;
            }
        }
        if hero {
            let pieces = (((b - a).length() / 0.18).ceil() as usize).clamp(1, 5);
            let (a0, b0) = (a, b);
            for p in 0..pieces {
                let (t0, t1) = (p as f32 / pieces as f32, (p + 1) as f32 / pieces as f32);
                a = a0.lerp(b0, t0);
                b = a0.lerp(b0, t1);
                m.tube(
                    a,
                    b,
                    (ra + (rb - ra) * t0) * collars.flare(i, t0),
                    (ra + (rb - ra) * t1) * collars.flare(i, t1),
                    sides,
                    s.order,
                    true,
                );
            }
        } else {
            // The limb leaves the trunk in a flared collar (none on most segments).
            let flare = |t: f32| collars.flare(i, t);
            let cuts = collars.cuts(i);
            let mut t0 = 0.0;
            for t1 in cuts.iter().copied().chain([1.0]) {
                m.tube(
                    a.lerp(b, t0),
                    a.lerp(b, t1),
                    (ra + (rb - ra) * t0) * flare(t0),
                    (ra + (rb - ra) * t1) * flare(t1),
                    sides,
                    s.order,
                    false,
                );
                t0 = t1;
            }
        }
    }

    // Foliage cards at terminals (and, for the hero tier, along outer twigs).
    let cluster_m = morph.foliage_cluster_radius_m.max(0.08);
    let dir_of = |i: usize| (segs[i].end_m - segs[i].start_m).normalize_or(Vec3::Y);
    if hero {
        for &i in &terminals {
            let count = 3 + (rng.next_u32() % 2) as usize;
            m.cluster(
                segs[i].end_m,
                dir_of(i),
                count,
                cluster_m * 1.6,
                &mut rng,
                true,
            );
        }
        for (i, s) in segs.iter().enumerate() {
            if s.order >= 2 && !s.is_terminal {
                m.cluster(s.end_m, dir_of(i), 1, cluster_m * 1.2, &mut rng, true);
            }
        }
    } else if lod == 0 {
        let n = terminals.len().max(1);
        // Conifers get denser tiered needle fronds.
        let per = if is_needle_style(u32::from(m.style)) {
            (GAME_CARDS / n + 2).clamp(3, 6)
        } else {
            (GAME_CARDS / n).clamp(1, 4)
        };
        let stride = n.div_ceil(GAME_CARDS).max(1);
        for &i in terminals.iter().step_by(stride) {
            m.cluster(
                segs[i].end_m,
                dir_of(i),
                per,
                cluster_m * 2.0,
                &mut rng,
                true,
            );
        }
    } else {
        let stride = terminals.len().div_ceil(LOD1_CARDS / 2).max(1);
        let needles = if is_needle_style(u32::from(m.style)) {
            1.7
        } else {
            1.0
        };
        let size = cluster_m * 1.5 * needles * (stride as f32).sqrt().clamp(1.0, 2.4);
        for &i in terminals.iter().step_by(stride) {
            m.cluster(segs[i].end_m, dir_of(i), 2, size, &mut rng, false);
        }
    }
    BotMesh {
        vertices: m.v,
        indices: m.i,
    }
}

/// What the renderer needs to know of one species to grow and shade its trees.
#[derive(Clone, Debug, PartialEq)]
pub struct TreeSpecies {
    /// Index of the species in the plant registry.
    pub index: u16,
    /// Architecture of the skeletons.
    pub morph: PlantMorphology,
    /// Bark of the wood.
    pub bark: BarkStyle,
    /// Season colours of the foliage.
    pub season: SeasonLook,
}

impl TreeSpecies {
    /// The tree of a plant species, `None` for one without a morphology.
    pub fn of(id: SpeciesId, s: &PlantSpecies) -> Option<Self> {
        Some(Self {
            index: id.0,
            morph: s.morphology.clone()?,
            bark: s.bark_style,
            season: SeasonLook::of_species(s),
        })
    }
}

/// The meshes of one species: `[variation][lod]`.
pub struct SpeciesMeshes {
    /// Index of the species in the plant registry.
    pub species_index: u16,
    /// Leaf style layer.
    pub style: u32,
    /// Meshes per variation and level of detail.
    pub meshes: [[BotMesh; BOT_LODS]; VARIATIONS],
    /// Trunk profile per variation (ADR 0009 end-grain caps): `(y, x, z, radius)` in mesh space
    /// (metres over the skeleton height) at the ends of the trunk segments, ascending in `y`.
    pub trunks: [Vec<[f32; 4]>; VARIATIONS],
}

/// The trunk (order 0) of a skeleton as `(y, x, z, radius)` samples in mesh space, ascending.
pub fn trunk_profile(skeleton: &PlantSkeleton) -> Vec<[f32; 4]> {
    let inv_h = 1.0 / skeleton.height_m.max(0.05);
    let mut out: Vec<[f32; 4]> = Vec::new();
    for s in skeleton.segments.iter().filter(|s| s.order == 0) {
        for (p, r) in [(s.start_m, s.r0_m), (s.end_m, s.r1_m)] {
            out.push([p.y * inv_h, p.x * inv_h, p.z * inv_h, r * inv_h]);
        }
    }
    out.sort_by(|a, b| a[0].total_cmp(&b[0]));
    out.dedup_by(|a, b| (a[0] - b[0]).abs() < 1.0e-6);
    out
}

/// The trunk's centre `(x, z)` and radius at mesh height `y` (clamped to the profile), by
/// linear interpolation; `None` for an empty profile.
pub fn trunk_at(profile: &[[f32; 4]], y: f32) -> Option<([f32; 2], f32)> {
    let first = profile.first()?;
    let last = profile.last()?;
    if y <= first[0] {
        return Some(([first[1], first[2]], first[3]));
    }
    if y >= last[0] {
        return Some(([last[1], last[2]], last[3]));
    }
    let k = profile.partition_point(|p| p[0] <= y).max(1);
    let (a, b) = (profile[k - 1], profile[k]);
    let t = ((y - a[0]) / (b[0] - a[0]).max(1.0e-6)).clamp(0.0, 1.0);
    let l = |i: usize| a[i] + (b[i] - a[i]) * t;
    Some(([l(1), l(2)], l(3)))
}

/// Grows [`VARIATIONS`] skeletons of the species and meshes them.
pub fn build_species(species: &TreeSpecies, tier: TreeDetailTier) -> SpeciesMeshes {
    let (species_index, morph, bark) = (species.index, &species.morph, species.bark);
    let built: [_; VARIATIONS] = std::array::from_fn(|var| {
        let seed = 0xB07A_0000u64 ^ (u64::from(species_index) << 8) ^ var as u64;
        let sk = generate_skeleton(morph, seed, GROWTH_T, EnvFactors::default());
        let meshes: [BotMesh; BOT_LODS] =
            std::array::from_fn(|l| build_botanical_mesh(&sk, morph, bark, tier, l, seed as u32));
        (meshes, trunk_profile(&sk))
    });
    let [(m0, t0), (m1, t1)] = built;
    SpeciesMeshes {
        species_index,
        style: leaf_style(morph),
        meshes: [m0, m1],
        trunks: [t0, t1],
    }
}

// ---- GPU ----

use crate::foliage_tex::{
    BarkTextures, GAME_TEX_SIZE, HERO_TEX_SIZE, LeafAtlas, STYLE_COUNT, build_atlas, build_bark,
};
use crate::trees::{Bucket, GpuMesh, TreeInstGpu, upload_mesh};
use rayon::prelude::*;

const BOT_ATTRS: [wgpu::VertexAttribute; 4] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Snorm8x4,
        offset: 12,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x2,
        offset: 16,
        shader_location: 2,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Unorm8x4,
        offset: 24,
        shader_location: 3,
    },
];

/// The vertex layout of a botanical mesh alone (no instance buffer), for the impostor bake.
pub(crate) fn bot_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: size_of::<BotVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &BOT_ATTRS,
    }
}

fn bot_layouts() -> [wgpu::VertexBufferLayout<'static>; 2] {
    [
        wgpu::VertexBufferLayout {
            array_stride: size_of::<BotVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &BOT_ATTRS,
        },
        wgpu::VertexBufferLayout {
            array_stride: size_of::<TreeInstGpu>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &crate::trees::INSTANCE_ATTRS,
        },
    ]
}

/// Buckets per species: variation x level of detail.
const PER_SPECIES: usize = VARIATIONS * BOT_LODS;

/// What the botanical trees drew in the last prepared frame.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct BotStats {
    /// Trees drawn per level of detail (0 and 1).
    pub drawn: [usize; BOT_LODS],
    /// Triangles drawn.
    pub triangles: u64,
}

/// Species meshes, leaf texture, pipelines and the instance buckets of the botanical trees.
pub(crate) struct BotanicalGpu {
    /// `species_index` to slot.
    slots: Vec<Option<usize>>,
    /// `[slot][variation * BOT_LODS + lod]`.
    meshes: Vec<Vec<GpuMesh>>,
    /// Bounding box (min, max) of the variation 0, level 0 mesh per slot, in tree space.
    bounds: Vec<([f32; 3], [f32; 3])>,
    /// Trunk profiles `[slot][variation]` (see [`SpeciesMeshes::trunks`]).
    trunks: Vec<[Vec<[f32; 4]>; VARIATIONS]>,
    main: Vec<Bucket>,
    shadow: Vec<Bucket>,
    shadow_ranges: Vec<[(u32, u32); 3]>,
    main_pipeline: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::RenderPipeline,
    leaf_bgl: wgpu::BindGroupLayout,
    leaf_bind: wgpu::BindGroup,
    _tree_textures: TreeTextures,
    leaf_bytes: u64,
    sampler: wgpu::Sampler,
    bark_sampler: wgpu::Sampler,
    tier: TreeDetailTier,
    sources: Vec<TreeSpecies>,
    /// Triangles of the last build, per tier-level mesh (for the benchmark log).
    pub(crate) build_ms: f32,
    stats: BotStats,
}

/// The textures bound for tree shading: leaf albedo + normal arrays, bark albedo + normal.
struct TreeTextures {
    leaf: wgpu::Texture,
    leaf_normal: wgpu::Texture,
    bark: wgpu::Texture,
    bark_normal: wgpu::Texture,
}

/// Creates an RGBA8 texture with `layers` layers and uploads every mip level; `mips[level]`
/// holds the layers of that level back to back.
fn upload_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    size: u32,
    layers: usize,
    mips: &[Vec<u8>],
) -> wgpu::Texture {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: layers as u32,
        },
        mip_level_count: mips.len() as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (level, data) in mips.iter().enumerate() {
        let s = (size >> level).max(1);
        let layer_bytes = (s * s * 4) as usize;
        for layer in 0..layers {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: level as u32,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer as u32,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                &data[layer * layer_bytes..(layer + 1) * layer_bytes],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * s),
                    rows_per_image: Some(s),
                },
                wgpu::Extent3d {
                    width: s,
                    height: s,
                    depth_or_array_layers: 1,
                },
            );
        }
    }
    tex
}

fn tree_textures(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    atlas: &LeafAtlas,
    bark: &BarkTextures,
) -> TreeTextures {
    TreeTextures {
        leaf: upload_rgba(
            device,
            queue,
            "smooth leaf sprigs",
            atlas.size,
            STYLE_COUNT,
            &atlas.mips,
        ),
        leaf_normal: upload_rgba(
            device,
            queue,
            "smooth leaf normals",
            atlas.size,
            STYLE_COUNT,
            &atlas.normal_mips,
        ),
        bark: upload_rgba(
            device,
            queue,
            "smooth bark",
            bark.size,
            BarkTextures::LAYERS,
            &bark.albedo_mips,
        ),
        bark_normal: upload_rgba(
            device,
            queue,
            "smooth bark normal",
            bark.size,
            BarkTextures::LAYERS,
            &bark.normal_mips,
        ),
    }
}

fn view_entry(binding: u32, v: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(v),
    }
}

fn tex_entry(binding: u32, dim: wgpu::TextureViewDimension) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: dim,
            multisampled: false,
        },
        count: None,
    }
}

impl BotanicalGpu {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        samples: u32,
        main_module: &wgpu::ShaderModule,
        shadow_module: &wgpu::ShaderModule,
        frame_bgl: &wgpu::BindGroupLayout,
        cascade_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let leaf_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth leaf bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                tex_entry(2, wgpu::TextureViewDimension::D2Array),
                tex_entry(3, wgpu::TextureViewDimension::D2Array),
                tex_entry(4, wgpu::TextureViewDimension::D2Array),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("smooth leaf sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 4,
            ..Default::default()
        });
        let bark_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("smooth bark sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        let main_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth botanical main"),
            bind_group_layouts: &[Some(frame_bgl), Some(&leaf_bgl)],
            immediate_size: 0,
        });
        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth botanical shadow"),
            bind_group_layouts: &[Some(cascade_bgl), Some(&leaf_bgl)],
            immediate_size: 0,
        });
        let color_target = crate::renderer::opaque_targets(format);
        let main_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth botanical"),
            layout: Some(&main_layout),
            vertex: wgpu::VertexState {
                module: main_module,
                entry_point: Some("vs_bot"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &bot_layouts(),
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
                module: main_module,
                entry_point: Some("fs_bot"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &color_target,
            }),
            multiview_mask: None,
            cache: None,
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth botanical shadow"),
            layout: Some(&shadow_layout),
            vertex: wgpu::VertexState {
                module: shadow_module,
                entry_point: Some("vs_bot_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &bot_layouts(),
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
            fragment: Some(wgpu::FragmentState {
                module: shadow_module,
                entry_point: Some("fs_bot_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[],
            }),
            multiview_mask: None,
            cache: None,
        });
        let atlas = build_atlas(GAME_TEX_SIZE);
        let bark = build_bark(GAME_TEX_SIZE);
        let textures = tree_textures(device, queue, &atlas, &bark);
        let leaf_bind = Self::bind(device, &leaf_bgl, &textures, &sampler, &bark_sampler);
        Self {
            slots: Vec::new(),
            meshes: Vec::new(),
            bounds: Vec::new(),
            trunks: Vec::new(),
            main: Vec::new(),
            shadow: Vec::new(),
            shadow_ranges: Vec::new(),
            main_pipeline,
            shadow_pipeline,
            leaf_bgl,
            leaf_bind,
            _tree_textures: textures,
            leaf_bytes: atlas.bytes() + bark.bytes(),
            sampler,
            bark_sampler,
            tier: TreeDetailTier::Game,
            sources: Vec::new(),
            build_ms: 0.0,
            stats: BotStats::default(),
        }
    }

    fn bind(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        t: &TreeTextures,
        sampler: &wgpu::Sampler,
        bark_sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        let array = |tex: &wgpu::Texture| {
            tex.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            })
        };
        let (leaf, leaf_n, bark, bark_n) = (
            array(&t.leaf),
            array(&t.leaf_normal),
            array(&t.bark),
            array(&t.bark_normal),
        );
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smooth leaf bind"),
            layout: bgl,
            entries: &[
                view_entry(0, &leaf),
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                view_entry(2, &leaf_n),
                view_entry(3, &bark),
                view_entry(4, &bark_n),
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(bark_sampler),
                },
            ],
        })
    }

    pub(crate) fn tier(&self) -> TreeDetailTier {
        self.tier
    }

    /// Slot of a species, if it has meshes.
    pub(crate) fn slot(&self, species_index: u16) -> Option<usize> {
        self.slots
            .get(usize::from(species_index))
            .copied()
            .flatten()
    }

    /// Builds the meshes of `species` for `tier` and the matching texture.
    pub(crate) fn build(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        species: Vec<TreeSpecies>,
        tier: TreeDetailTier,
    ) {
        let started = std::time::Instant::now();
        let built: Vec<SpeciesMeshes> =
            species.par_iter().map(|s| build_species(s, tier)).collect();
        self.slots.clear();
        self.meshes.clear();
        self.bounds.clear();
        self.trunks = built.iter().map(|sm| sm.trunks.clone()).collect();
        for (slot, sm) in built.iter().enumerate() {
            let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
            for v in &sm.meshes[0][0].vertices {
                for k in 0..3 {
                    lo[k] = lo[k].min(v.pos[k]);
                    hi[k] = hi[k].max(v.pos[k]);
                }
            }
            self.bounds.push((lo, hi));
            let at = usize::from(sm.species_index);
            if self.slots.len() <= at {
                self.slots.resize(at + 1, None);
            }
            self.slots[at] = Some(slot);
            let mut gpu = Vec::with_capacity(PER_SPECIES);
            for var in 0..VARIATIONS {
                for lod in 0..BOT_LODS {
                    let mesh = &sm.meshes[var][lod];
                    gpu.push(upload_mesh(
                        device,
                        bytemuck::cast_slice(&mesh.vertices),
                        bytemuck::cast_slice(&mesh.indices),
                        mesh.indices.len() as u32,
                        mesh.triangle_count() as u64,
                        mesh.bytes(),
                    ));
                }
            }
            self.meshes.push(gpu);
        }
        let n = built.len() * PER_SPECIES;
        self.main = (0..n).map(|_| Bucket::default()).collect();
        self.shadow = (0..n).map(|_| Bucket::default()).collect();
        self.shadow_ranges = vec![[(0, 0); 3]; n];
        if tier != self.tier || self.leaf_bytes == 0 {
            let size = match tier {
                TreeDetailTier::Game => GAME_TEX_SIZE,
                TreeDetailTier::Hero => HERO_TEX_SIZE,
            };
            let atlas = build_atlas(size);
            let bark = build_bark(size);
            let tex = tree_textures(device, queue, &atlas, &bark);
            self.leaf_bind = Self::bind(
                device,
                &self.leaf_bgl,
                &tex,
                &self.sampler,
                &self.bark_sampler,
            );
            self._tree_textures = tex;
            self.leaf_bytes = atlas.bytes() + bark.bytes();
        }
        self.tier = tier;
        self.sources = species;
        self.build_ms = started.elapsed().as_secs_f32() * 1000.0;
    }

    /// Rebuilds everything for another tier.
    pub(crate) fn set_tier(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tier: TreeDetailTier,
    ) {
        if tier == self.tier && !self.sources.is_empty() {
            return;
        }
        let sources = std::mem::take(&mut self.sources);
        self.build(device, queue, sources, tier);
    }

    /// Season class (`foliage_tex::SEASON_*`) of the foliage of `slot`, from its leaf style
    /// (evergreen for an unknown slot).
    pub(crate) fn season(&self, slot: usize) -> u32 {
        self.sources
            .get(slot)
            .map_or(crate::foliage_tex::SEASON_EVERGREEN, |s| {
                crate::foliage_tex::style_season(leaf_style(&s.morph))
            })
    }

    /// The season codes ([`SeasonLook::codes`]) of the species of `slot`.
    pub(crate) fn season_codes(&self, slot: usize) -> [f32; 2] {
        self.sources
            .get(slot)
            .map_or(SeasonLook::default(), |s| s.season)
            .codes()
    }

    /// Number of species with meshes (slots are `0..slot_count()`).
    pub(crate) fn slot_count(&self) -> usize {
        self.meshes.len()
    }

    /// The level 0 mesh of the first variation of `slot`, which the impostors are baked from.
    pub(crate) fn bake_mesh(&self, slot: usize) -> Option<&GpuMesh> {
        self.meshes.get(slot).and_then(|m| m.first())
    }

    /// Bounding box (min, max) of that mesh in tree space (unit height).
    pub(crate) fn bounds(&self, slot: usize) -> ([f32; 3], [f32; 3]) {
        self.bounds[slot]
    }

    /// The mesh of `slot` for the variation picked by `seed` and level `lod` (0 or 1).
    pub(crate) fn mesh(&self, slot: usize, seed: u32, lod: usize) -> Option<&GpuMesh> {
        self.meshes
            .get(slot)?
            .get((seed as usize & (VARIATIONS - 1)) * BOT_LODS + lod.min(BOT_LODS - 1))
    }

    /// The trunk profile of `slot` for the variation picked by `seed`.
    pub(crate) fn trunk(&self, slot: usize, seed: u32) -> &[[f32; 4]] {
        self.trunks
            .get(slot)
            .map_or(&[], |t| t[seed as usize & (VARIATIONS - 1)].as_slice())
    }

    /// Layout and bind group of the leaf and bark textures.
    pub(crate) fn leaf_layout(&self) -> &wgpu::BindGroupLayout {
        &self.leaf_bgl
    }

    pub(crate) fn leaf_group(&self) -> &wgpu::BindGroup {
        &self.leaf_bind
    }

    /// Bucket index of a tree.
    pub(crate) fn bucket(slot: usize, seed: u32, lod: usize) -> usize {
        slot * PER_SPECIES + (seed as usize & (VARIATIONS - 1)) * BOT_LODS + lod
    }

    pub(crate) fn bucket_count(&self) -> usize {
        self.main.len()
    }

    /// Uploads the per-frame lists (indexed by [`Self::bucket`]).
    pub(crate) fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        main: &[Vec<TreeInstGpu>],
        shadow: &[[Vec<TreeInstGpu>; 3]],
    ) {
        let mut stats = BotStats::default();
        for (i, list) in main.iter().enumerate() {
            self.main[i].upload(device, queue, list);
            let lod = i % BOT_LODS;
            stats.drawn[lod] += list.len();
            let (slot, k) = (i / PER_SPECIES, i % PER_SPECIES);
            stats.triangles += list.len() as u64 * self.meshes[slot][k].triangles;
        }
        for (i, lists) in shadow.iter().enumerate() {
            let mut all = Vec::new();
            for (c, l) in lists.iter().enumerate() {
                self.shadow_ranges[i][c] = (all.len() as u32, (all.len() + l.len()) as u32);
                all.extend_from_slice(l);
            }
            self.shadow[i].upload(device, queue, &all);
        }
        self.stats = stats;
    }

    pub(crate) fn stats(&self) -> BotStats {
        self.stats
    }

    /// GPU bytes of meshes, instance buffers and the leaf texture.
    pub(crate) fn bytes(&self) -> u64 {
        self.meshes.iter().flatten().map(|m| m.bytes).sum::<u64>()
            + self
                .main
                .iter()
                .chain(&self.shadow)
                .map(Bucket::bytes)
                .sum::<u64>()
            + self.leaf_bytes
    }

    pub(crate) fn draw_main(&self, pass: &mut wgpu::RenderPass<'_>, frame_bind: &wgpu::BindGroup) {
        pass.set_pipeline(&self.main_pipeline);
        pass.set_bind_group(0, frame_bind, &[]);
        pass.set_bind_group(1, &self.leaf_bind, &[]);
        for (i, bucket) in self.main.iter().enumerate() {
            let mesh = &self.meshes[i / PER_SPECIES][i % PER_SPECIES];
            crate::trees::draw_instanced(pass, mesh, bucket, 0..bucket.len);
        }
    }

    pub(crate) fn draw_shadow(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        cascade: usize,
        cascade_bind: &wgpu::BindGroup,
    ) {
        pass.set_pipeline(&self.shadow_pipeline);
        pass.set_bind_group(0, cascade_bind, &[]);
        pass.set_bind_group(1, &self.leaf_bind, &[]);
        for (i, bucket) in self.shadow.iter().enumerate() {
            let mesh = &self.meshes[i / PER_SPECIES][i % PER_SPECIES];
            let (start, end) = self.shadow_ranges[i][cascade];
            crate::trees::draw_instanced(pass, mesh, bucket, start..end);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_data::{MaterialRegistry, PlantRegistry};

    fn plants() -> PlantRegistry {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        PlantRegistry::load_bundled(&reg).expect("plants")
    }

    fn species(plants: &PlantRegistry, name: &str) -> TreeSpecies {
        let id = plants.id_of(name).expect("species");
        TreeSpecies::of(id, plants.get(id).expect("species")).expect("morphology")
    }

    #[test]
    fn leaf_vertices_store_the_style_layer_index_itself() {
        // Shaders decode `round(unorm * 255)`, exact for every layer of the atlas.
        for style in 0..crate::foliage_tex::STYLE_COUNT as u32 {
            let byte = u8::try_from(style).expect("fits a byte");
            assert_eq!((f32::from(byte) / 255.0 * 255.0).round() as u32, style);
        }
        let plants = plants();
        for name in ["oak", "birch", "conifer", "willow"] {
            let sp = species(&plants, name);
            let s = build_species(&sp, TreeDetailTier::Game);
            let leaf = s.meshes[0][0].vertices.iter().filter(|v| v.extra[0] == 255);
            assert!(leaf.clone().count() > 0, "{name}: no leaf cards");
            assert!(
                leaf.clone().all(|v| u32::from(v.extra[1]) == s.style),
                "{name}: style byte differs from layer {}",
                s.style
            );
            // Wood carries the bark layer of the species in the same byte.
            let mut wood = s.meshes[0][0].vertices.iter().filter(|v| v.extra[0] == 0);
            assert!(wood.all(|v| v.extra[1] == sp.bark.layer()), "{name}");
        }
    }

    #[test]
    fn meshes_are_valid_and_tiers_and_lods_order() {
        let plants = plants();
        for name in ["oak", "conifer", "willow", "birch"] {
            let sp = species(&plants, name);
            let game = build_species(&sp, TreeDetailTier::Game);
            let hero = build_species(&sp, TreeDetailTier::Hero);
            let g = |l: usize| game.meshes[0][l].triangle_count();
            println!(
                "{name}: game LOD0/1 {}/{} tris, hero LOD0 {} tris",
                g(0),
                g(1),
                hero.meshes[0][0].triangle_count()
            );
            assert!(g(0) > g(1) && g(1) > 40, "{name}: {} {}", g(0), g(1));
            assert!(
                hero.meshes[0][0].triangle_count() > g(0) * 3 / 2,
                "{name}: hero {} game {}",
                hero.meshes[0][0].triangle_count(),
                g(0)
            );
            for mesh in game
                .meshes
                .iter()
                .flatten()
                .chain(hero.meshes.iter().flatten())
            {
                let n = mesh.vertices.len() as u32;
                assert!(!mesh.indices.is_empty() && mesh.indices.len() % 3 == 0);
                assert!(mesh.indices.iter().all(|&i| i < n));
                for v in &mesh.vertices {
                    assert!(v.pos.iter().all(|c| c.is_finite()));
                    assert!((-0.2..=1.6).contains(&v.pos[1]), "{name} y {}", v.pos[1]);
                }
            }
        }
    }

    #[test]
    fn lod1_trunk_tubes_chain_without_telescoping() {
        let plants = plants();
        for name in ["oak", "conifer", "willow", "birch"] {
            let sp = species(&plants, name);
            for var in 0..4u64 {
                let seed = 0xB07A_0000u64 ^ (u64::from(sp.index) << 8) ^ var;
                let sk = generate_skeleton(&sp.morph, seed, GROWTH_T, EnvFactors::default());
                let segs = &sk.segments;
                let trunk: Vec<usize> = (0..segs.len()).filter(|&i| segs[i].order == 0).collect();
                let step = trunk.len().div_ceil(6).max(1);
                let runs: Vec<(usize, usize)> = (0..trunk.len())
                    .step_by(step)
                    .map(|p| (trunk[p], covered_end(segs, &trunk, p, step)))
                    .collect();
                for &(i, last) in &runs {
                    // A tube never widens, and ends where its covered segments end.
                    assert!(
                        segs[last].r1_m <= segs[i].r0_m + 1.0e-5,
                        "{name}: widening tube"
                    );
                }
                for w in runs.windows(2) {
                    let (ra, rb) = (segs[w[0].1].r1_m, segs[w[1].0].r0_m);
                    // Consecutive tubes never grow up the trunk (a joint keeps the skeleton's own step, no flat rim).
                    assert!(
                        rb <= ra * 1.001 + 1.0e-5,
                        "{name}: radius grows up the trunk {ra} -> {rb}"
                    );
                }
            }
        }
    }

    #[test]
    fn game_lod0_stays_in_the_triangle_budget() {
        let plants = plants();
        let sp = species(&plants, "oak");
        let s = build_species(&sp, TreeDetailTier::Game);
        let t0 = s.meshes[0][0].triangle_count();
        let t1 = s.meshes[0][1].triangle_count();
        assert!((3500..=6000).contains(&t0), "lod0 {t0}");
        assert!((200..=800).contains(&t1), "lod1 {t1}");
    }

    #[test]
    fn meshing_is_deterministic() {
        let plants = plants();
        let sp = species(&plants, "birch");
        let a = build_species(&sp, TreeDetailTier::Game);
        let b = build_species(&sp, TreeDetailTier::Game);
        assert_eq!(a.meshes[1][0].vertices, b.meshes[1][0].vertices);
        assert_eq!(a.meshes[1][0].indices, b.meshes[1][0].indices);
    }

    #[test]
    fn lod0_cards_are_arched_9_vertex_fronds_and_lod1_stays_flat() {
        let plants = plants();
        let sp = species(&plants, "oak");
        let s = build_species(&sp, TreeDetailTier::Game);
        let leaves = |m: &BotMesh| -> Vec<Vec3> {
            m.vertices
                .iter()
                .filter(|v| v.extra[0] == 255)
                .map(|v| Vec3::from(v.pos))
                .collect()
        };
        let l0 = leaves(&s.meshes[0][0]);
        assert!(
            !l0.is_empty() && l0.len() % 9 == 0,
            "{} leaf verts",
            l0.len()
        );
        let (mut curved, mut total) = (0, 0);
        for card in l0.chunks_exact(9) {
            let (a, b, c) = (card[0], card[2], card[6]);
            let nrm = (b - a).cross(c - a).normalize_or_zero();
            let width = (b - a).length();
            let off = card[1..]
                .iter()
                .map(|p| (*p - a).dot(nrm).abs())
                .fold(0.0, f32::max);
            total += 1;
            if off > 0.04 * width {
                curved += 1;
            }
        }
        assert_eq!(curved, total, "every LOD 0 card must be non-planar");
        let l1 = leaves(&s.meshes[0][1]);
        assert!(l1.len() % 4 == 0, "LOD 1 keeps flat 4-vertex cards");
    }
}
