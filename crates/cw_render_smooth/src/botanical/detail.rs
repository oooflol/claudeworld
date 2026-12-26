//! What makes a trunk look grown: buttress roots, flared limb collars and dead branch stubs.
//!
//! * **Roots** ([`add_roots`]): four to six fins leave the lower trunk, spread and dive into the
//!   ground. Their cross-section is open below and its flanks reach [`ROOT_DEPTH_M`] under the
//!   surface everywhere, so on a slope the downhill roots stand out of the soil without a gap and
//!   the uphill ones sink into it. They darken where they meet the soil.
//! * **Collars** ([`limb_collars`]): the thickest limbs widen where they leave the trunk. This
//!   only changes the radii of the limb's own tubes, so nothing overlaps.
//! * **Stubs** ([`add_stubs`]): two to four short crooked remains of self-pruned branches below
//!   the live crown, marked as dead wood.
//!
//! Everything is seeded from the mesh seed, apart from the foliage's own random stream.

use super::{Mesher, ROOT_DEPTH_M, smoothstep};
use cw_core::glam::Vec3;
use cw_core::rng::Pcg32;
use cw_flora::PlantSkeleton;
use std::collections::{BTreeMap, BTreeSet};
use std::f32::consts::{FRAC_PI_2, TAU};

/// How finely the details are modelled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Quality {
    /// Level 0 of the hero tier.
    Hero,
    /// Level 0 of the game tier.
    Game,
    /// Level 1: coarse roots only.
    Far,
}

/// Trunks thinner than this at the base are too young for roots and stubs, m.
const MATURE_RADIUS_M: f32 = 0.06;
/// Ambient tint of a root where it meets the soil.
const SOIL_TINT: f32 = 0.55;
/// Extra width of a limb inside its collar, share of its radius.
const COLLAR_FLARE: f32 = 0.85;
/// Limb segments thinner than this share of the trunk get no collar.
const COLLAR_MIN_SHARE: f32 = 0.06;

/// Centre and radius of the trunk at height `y`, m.
fn trunk_at_m(sk: &PlantSkeleton, y: f32) -> Option<(Vec3, f32)> {
    let mut last = None;
    for s in sk.segments.iter().filter(|s| s.order == 0) {
        let t = (y - s.start_m.y) / (s.end_m.y - s.start_m.y).max(1.0e-4);
        let c = t.clamp(0.0, 1.0);
        last = Some((s.start_m.lerp(s.end_m, c), s.r0_m + (s.r1_m - s.r0_m) * c));
        if t <= 1.0 {
            break;
        }
    }
    last
}

/// Adds the buttress roots of a mature trunk.
pub(super) fn add_roots(m: &mut Mesher, sk: &PlantSkeleton, quality: Quality, seed: u32) {
    let Some((base, r)) = trunk_at_m(sk, 0.0).filter(|t| t.1 >= MATURE_RADIUS_M) else {
        return;
    };
    let mut rng = Pcg32::from_seed(u64::from(seed) ^ 0x0B07_7E55);
    let roots = 4 + (rng.next_u32() % 3) as usize;
    // (stations along the root, points across it)
    let (stations, across) = match quality {
        Quality::Hero => (9usize, 9usize),
        Quality::Game => (5, 5),
        Quality::Far => (3, 3),
    };
    // Bark repeats per metre around: as on the trunk, which has two.
    let per_m = 2.0 / (TAU * r);
    let phase = rng.next_f32() * TAU;
    for k in 0..roots {
        let mut roll = |lo: f32, hi: f32| lo + (hi - lo) * rng.next_f32();
        let a = phase + (k as f32 + roll(-0.22, 0.22)) / roots as f32 * TAU;
        let reach = r * roll(2.3, 3.4);
        let top = r * roll(1.7, 2.6);
        let half_width = r * roll(0.26, 0.36);
        let swerve = roll(-0.5, 0.5);
        // The crest at `t` in 0..1: down the flank of the trunk, out over the ground, into it (at
        // about the slope a tree stands on at most, so a downhill root does not end in the air).
        let crest = |t: f32| -> Vec3 {
            let y = top * (1.0 - t).powf(2.4)
                - 0.10 * r
                - 0.35 * r * t * t
                - 0.6 * reach.min(1.1) * t.powi(4);
            let (centre, trunk_r) = trunk_at_m(sk, y.max(0.0)).unwrap_or((base, r));
            let ang = a + swerve * t * t;
            let dir = Vec3::new(ang.cos(), 0.0, ang.sin());
            let out = 0.72 * trunk_r * (1.0 - t) + reach * t.powf(1.25);
            Vec3::new(centre.x, y, centre.z) + dir * out.max(0.72 * trunk_r)
        };
        let mut rows: Vec<Vec<u32>> = Vec::with_capacity(stations);
        let mut along = 0.0;
        for i in 0..stations {
            let t = i as f32 / (stations - 1) as f32;
            let p = crest(t);
            if i > 0 {
                along += (p - crest((i - 1) as f32 / (stations - 1) as f32)).length();
            }
            let e = 0.02;
            let tangent = (crest((t + e).min(1.0)) - crest((t - e).max(0.0))).normalize_or(Vec3::X);
            // Straight out where the crest runs down the trunk (its own heading is undefined
            // there), along the root further out.
            let radial = Vec3::new(a.cos(), 0.0, a.sin());
            let heading = Vec3::new(tangent.x, 0.0, tangent.z).normalize_or(radial);
            let side = radial.lerp(heading, t).cross(Vec3::Y).normalize_or(Vec3::X);
            let up = side.cross(tangent).normalize_or(Vec3::Y);
            let w = half_width * (1.0 - 0.45 * t - 0.45 * t * t);
            // Across: a round back whose last point on each flank drops under the ground.
            // Bark coordinates follow the surface: around by arc length from the crest, which on
            // the flanks includes the way down.
            let skirt = ROOT_DEPTH_M + p.y.max(0.0);
            let row = (0..across)
                .map(|j| {
                    let s = j as f32 / (across - 1) as f32 * 2.0 - 1.0;
                    let ang = s * FRAC_PI_2;
                    let mut q = p + side * (w * ang.sin()) + up * (w * (ang.cos() - 1.0));
                    let n = side * ang.sin() + up * ang.cos().max(0.12);
                    let edge = j == 0 || j + 1 == across;
                    if edge {
                        q.y = q.y.min(0.0) - ROOT_DEPTH_M * (1.0 - 0.3 * t);
                        q += side * (0.35 * w * s);
                    }
                    let lit = smoothstep(-0.02, 0.9 * r, q.y);
                    let uv = [
                        k as f32 * 0.37
                            + s.signum() * per_m * (ang.abs() * w + if edge { skirt } else { 0.0 }),
                        along,
                    ];
                    m.push(q, n, uv, false, SOIL_TINT + (1.0 - SOIL_TINT) * lit, 0.0)
                })
                .collect();
            rows.push(row);
        }
        for pair in rows.windows(2) {
            for j in 0..across - 1 {
                let (a0, a1, b0, b1) = (pair[0][j], pair[0][j + 1], pair[1][j], pair[1][j + 1]);
                m.i.extend([a0, a1, b0, a1, b1, b0]);
            }
        }
    }
}

/// Adds the dead stubs on the lower trunk of a mature tree (none at [`Quality::Far`], where they
/// are thinner than a pixel).
pub(super) fn add_stubs(m: &mut Mesher, sk: &PlantSkeleton, quality: Quality, seed: u32) {
    let sides = match quality {
        Quality::Hero => 7,
        Quality::Game => 5,
        Quality::Far => return,
    };
    // Below the live crown, in the lower third of the trunk.
    let hi = 0.95 * sk.crown_base_m.min(sk.height_m / 3.0);
    let lo = 0.4 * hi;
    let mature = trunk_at_m(sk, 0.0).is_some_and(|t| t.1 >= MATURE_RADIUS_M);
    if !mature || hi < 0.8 {
        return;
    }
    let mut rng = Pcg32::from_seed(u64::from(seed) ^ 0xDEAD_57B5);
    let count = 2 + (rng.next_u32() % 3) as usize;
    let mut a = rng.next_f32() * TAU;
    m.dead = true;
    for k in 0..count {
        let mut roll = |lo: f32, hi: f32| lo + (hi - lo) * rng.next_f32();
        let y = lo + (hi - lo) * (k as f32 + roll(0.1, 0.9)) / count as f32;
        a += roll(1.6, 3.2);
        let Some((centre, trunk_r)) = trunk_at_m(sk, y) else {
            continue;
        };
        let out = Vec3::new(a.cos(), 0.0, a.sin());
        let across = out.cross(Vec3::Y);
        let r0 = (trunk_r * roll(0.15, 0.24)).clamp(0.018, 0.075);
        let len = r0 * roll(7.0, 13.0);
        let d0 = (out + Vec3::Y * roll(-0.15, 0.45)).normalize_or(out);
        let d1 = (d0 + across * roll(-0.6, 0.6) + Vec3::Y * roll(-0.6, 0.3)).normalize_or(d0);
        let p0 = centre + out * (0.7 * trunk_r);
        let p1 = p0 + d0 * (0.3 * trunk_r + 0.5 * len);
        let p2 = p1 + d1 * (0.5 * len);
        // Thick at the collar, crooked in the middle, broken off to a splinter.
        m.tube(p0, p1, r0 * 1.35, r0 * 0.75, sides, 1, false);
        m.tube(p1, p2, r0 * 0.75, r0 * 0.5, sides, 1, false);
        m.tube(
            p2,
            p2 + d1 * (1.6 * r0),
            r0 * 0.5,
            r0 * 0.05,
            sides,
            1,
            false,
        );
    }
    m.dead = false;
}

/// The part of one limb segment that lies in the collar.
#[derive(Clone, Copy, Debug)]
struct CollarSpan {
    /// Distance from the start of the limb to the start of the segment, m.
    from_m: f32,
    /// Length of the segment, m.
    len_m: f32,
    /// Where the limb leaves the trunk's surface, m from its start.
    surface_m: f32,
    /// Where the flare has faded out, m from the limb's start.
    end_m: f32,
}

/// The flared limb collars of one mesh, by skeleton segment.
#[derive(Debug, Default)]
pub(super) struct Collars {
    spans: BTreeMap<usize, CollarSpan>,
}

impl Collars {
    /// How much wider segment `seg` is at `t` (0..1 along it): 1 outside a collar.
    pub(super) fn flare(&self, seg: usize, t: f32) -> f32 {
        self.spans.get(&seg).map_or(1.0, |c| {
            let d = c.from_m + c.len_m * t;
            let x = ((d - c.surface_m) / (c.end_m - c.surface_m)).clamp(0.0, 1.0);
            1.0 + COLLAR_FLARE * (1.0 - x) * (1.0 - x)
        })
    }

    /// Where to split segment `seg` so its tubes follow the flare (positions in 0..1, ascending).
    pub(super) fn cuts(&self, seg: usize) -> Vec<f32> {
        self.spans.get(&seg).map_or(Vec::new(), |c| {
            [c.surface_m, 0.6 * c.surface_m + 0.4 * c.end_m, c.end_m]
                .into_iter()
                .map(|d| (d - c.from_m) / c.len_m)
                .filter(|t| (0.05..0.95).contains(t))
                .collect()
        })
    }

    /// Tubes the splits add to the mesh.
    pub(super) fn extra_segments(&self) -> usize {
        self.spans.keys().map(|&s| self.cuts(s).len()).sum()
    }
}

/// The collars of the thickest limbs of `sk`.
pub(super) fn limb_collars(sk: &PlantSkeleton, quality: Quality) -> Collars {
    let most = match quality {
        Quality::Hero => 48,
        Quality::Game => 14,
        Quality::Far => return Collars::default(),
    };
    let segs = &sk.segments;
    // The segments of a limb are not consecutive (its side branches lie between them): find the
    // next one by where it starts. A limb starts where no other order 1 segment ends.
    let key = |p: Vec3| [0, 1, 2].map(|k| (p[k] * 1000.0).round() as i32);
    let primary = || (0..segs.len()).filter(|&i| segs[i].order == 1);
    let ends: BTreeSet<[i32; 3]> = primary().map(|i| key(segs[i].end_m)).collect();
    // The first one in the skeleton continues the axis (reversed: later entries win).
    let starts: BTreeMap<[i32; 3], usize> =
        primary().rev().map(|i| (key(segs[i].start_m), i)).collect();
    let mut limbs: Vec<usize> = primary()
        .filter(|&i| !ends.contains(&key(segs[i].start_m)))
        .collect();
    limbs.sort_by(|&a, &b| segs[b].r0_m.total_cmp(&segs[a].r0_m).then(a.cmp(&b)));
    let mut out = Collars::default();
    for &i in limbs.iter().take(most) {
        let s = &segs[i];
        let Some((_, trunk_r)) = trunk_at_m(sk, s.start_m.y) else {
            break;
        };
        // A limb as thick as the trunk is a fork, not a branch.
        if s.r0_m < COLLAR_MIN_SHARE * trunk_r || s.r0_m * (1.0 + COLLAR_FLARE) > 1.1 * trunk_r {
            continue;
        }
        let dir = (s.end_m - s.start_m).normalize_or(Vec3::X);
        let surface_m = trunk_r / (1.0 - dir.y * dir.y).max(0.09).sqrt();
        let end_m = surface_m + 3.5 * s.r0_m;
        let (mut from_m, mut j) = (0.0, i);
        while from_m < end_m {
            let len_m = (segs[j].end_m - segs[j].start_m).length().max(1.0e-4);
            out.spans.insert(
                j,
                CollarSpan {
                    from_m,
                    len_m,
                    surface_m,
                    end_m,
                },
            );
            from_m += len_m;
            let Some(&next) = starts.get(&key(segs[j].end_m)).filter(|&&n| n > j) else {
                break;
            };
            j = next;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::{
        BotMesh, BotVertex, GAME_WOOD_TRIS, GROWTH_T, LOD1_WOOD_TRIS, TreeSpecies, VARIATIONS,
        build_botanical_mesh, build_species,
    };
    use super::*;
    use crate::foliage_tex::leaf_style;
    use crate::trees::TreeDetailTier;
    use cw_data::{GrowthForm, MaterialRegistry, PlantRegistry};
    use cw_flora::{EnvFactors, generate_skeleton};

    /// Every bundled tree, with one skeleton per variation.
    fn trees() -> Vec<(String, TreeSpecies, Vec<PlantSkeleton>)> {
        let mats = MaterialRegistry::load_bundled().expect("materials");
        let plants = PlantRegistry::load_bundled(&mats).expect("plants");
        plants
            .iter()
            .filter_map(|(id, s)| Some((s.name.clone(), TreeSpecies::of(id, s)?)))
            .filter(|(_, t)| t.morph.form == GrowthForm::Tree)
            .map(|(name, t)| {
                let sk = (0..VARIATIONS as u64)
                    .map(|v| generate_skeleton(&t.morph, v, GROWTH_T, EnvFactors::default()))
                    .collect();
                (name, t, sk)
            })
            .collect()
    }

    /// An empty mesher in metres for the tree.
    fn mesher(t: &TreeSpecies, sk: &PlantSkeleton) -> Mesher {
        Mesher::for_props(leaf_style(&t.morph) as u8, Vec3::Y, 1.0, sk.height_m)
    }

    fn check(name: &str, mesh: &BotMesh) {
        let n = mesh.vertices.len() as u32;
        assert!(mesh.indices.iter().all(|&i| i < n), "{name}");
        for v in &mesh.vertices {
            assert!(v.pos.iter().chain(&v.uv).all(|c| c.is_finite()), "{name}");
            let len = normal(v).length();
            assert!((len - 1.0).abs() < 0.03, "{name}: normal length {len}");
        }
    }

    fn normal(v: &BotVertex) -> Vec3 {
        Vec3::from([0, 1, 2].map(|k| f32::from(v.normal[k]) / 127.0))
    }

    #[test]
    fn roots_spread_into_the_ground_and_darken_at_the_soil() {
        for (name, t, sks) in trees() {
            for (sk, q) in sks
                .iter()
                .flat_map(|s| [(s, Quality::Hero), (s, Quality::Game), (s, Quality::Far)])
            {
                let (base, r) = trunk_at_m(sk, 0.0).expect("trunk");
                let mut m = mesher(&t, sk);
                add_roots(&mut m, sk, q, 7);
                let mesh = m.into_mesh();
                assert!(!mesh.indices.is_empty(), "{name}: no roots");
                check(&name, &mesh);
                let per_root = match q {
                    Quality::Hero => 128,
                    Quality::Game => 32,
                    Quality::Far => 8,
                };
                assert!(mesh.triangle_count().is_multiple_of(per_root));
                assert!(
                    (4..=6).contains(&(mesh.triangle_count() / per_root)),
                    "{name}"
                );
                let p = |v: &BotVertex| Vec3::from(v.pos);
                let out = |v: &BotVertex| ((p(v) - base) * Vec3::new(1.0, 0.0, 1.0)).length();
                // They reach well past the trunk, start on it and end under the ground.
                let reach = mesh.vertices.iter().map(out).fold(0.0, f32::max);
                assert!(reach > 1.9 * r && reach < 4.5 * r, "{name}: {reach} of {r}");
                assert!(mesh.vertices.iter().any(|v| p(v).y > r), "{name}");
                for v in mesh.vertices.iter().filter(|v| out(v) > 2.0 * r) {
                    assert!(p(v).y < 0.5 * r, "{name}: a root tip in the air");
                }
                let lowest = mesh.vertices.iter().map(|v| p(v).y).fold(0.0, f32::min);
                assert!(lowest < -0.4, "{name}: flanks end at {lowest}");
                let tint = |lo: f32, hi: f32| {
                    mesh.vertices
                        .iter()
                        .filter(|v| (lo..hi).contains(&p(v).y))
                        .map(|v| v.extra[2])
                        .max()
                };
                if let (Some(soil), Some(high)) = (tint(-9.0, 0.0), tint(r, 9.0)) {
                    assert!(soil < high, "{name}: {soil} {high}");
                }
                // Triangles face the way their normals point (but for slivers where the root of
                // a leaning trunk twists into it).
                let (mut good, mut bad) = (0.0, 0.0);
                for tri in mesh.indices.chunks_exact(3) {
                    let v = [0, 1, 2].map(|k| &mesh.vertices[tri[k] as usize]);
                    let face = (p(v[1]) - p(v[0])).cross(p(v[2]) - p(v[0]));
                    let n = normal(v[0]) + normal(v[1]) + normal(v[2]);
                    let side = if face.dot(n) > 0.0 {
                        &mut good
                    } else {
                        &mut bad
                    };
                    *side += face.length();
                }
                assert!(
                    bad < 0.03 * good,
                    "{name} {q:?}: inside out {bad} of {good}"
                );
            }
        }
    }

    #[test]
    fn stubs_are_dead_wood_below_the_live_crown() {
        let mut with_stubs = 0;
        for (name, t, sks) in trees() {
            for sk in &sks {
                let mut m = mesher(&t, sk);
                add_stubs(&mut m, sk, Quality::Game, 3);
                assert!(!m.dead);
                let mesh = m.into_mesh();
                check(&name, &mesh);
                if mesh.indices.is_empty() {
                    continue;
                }
                with_stubs += 1;
                assert_eq!(mesh.triangle_count() % 30, 0);
                assert!((2..=4).contains(&(mesh.triangle_count() / 30)), "{name}");
                let top = sk.crown_base_m.min(sk.height_m / 3.0);
                for v in &mesh.vertices {
                    assert_eq!((v.extra[0], v.normal[3]), (0, 127), "{name}: dead wood");
                    assert!(
                        v.pos[1] > 0.0 && v.pos[1] < top + 0.6,
                        "{name}: {}",
                        v.pos[1]
                    );
                }
                let mut far = mesher(&t, sk);
                add_stubs(&mut far, sk, Quality::Far, 3);
                assert!(far.into_mesh().indices.is_empty());
            }
        }
        assert!(with_stubs >= 10, "{with_stubs} trees with stubs");
    }

    #[test]
    fn collars_widen_the_limb_at_the_trunk_and_fade_out() {
        let mut total = 0;
        for (name, _, sks) in trees() {
            for sk in &sks {
                let c = limb_collars(sk, Quality::Game);
                total += c.spans.len();
                for (&seg, span) in &c.spans {
                    assert_eq!(sk.segments[seg].order, 1, "{name}");
                    let f: Vec<f32> = (0..=20).map(|k| c.flare(seg, k as f32 / 20.0)).collect();
                    assert!(f.windows(2).all(|w| w[1] <= w[0] + 1.0e-6), "{name}: {f:?}");
                    assert!(f.iter().all(|x| (1.0..=1.0 + COLLAR_FLARE).contains(x)));
                    if span.from_m == 0.0 {
                        assert_eq!(f[0], 1.0 + COLLAR_FLARE, "{name}");
                    }
                    let cuts = c.cuts(seg);
                    assert!(cuts.windows(2).all(|w| w[0] < w[1]), "{name}: {cuts:?}");
                    // A flare starts at the trunk; along the limb each segment takes over the
                    // width of the one before it.
                    let s = &sk.segments[seg];
                    let before = (0..seg).rev().find(|&b| {
                        let b = &sk.segments[b];
                        b.order == 1 && (b.end_m - s.start_m).length() < 1.0e-3
                    });
                    assert_eq!(before.is_none(), span.from_m == 0.0, "{name}");
                    if let Some(b) = before {
                        assert!((c.flare(b, 1.0) - f[0]).abs() < 1.0e-3, "{name}");
                    }
                }
                assert_eq!(limb_collars(sk, Quality::Far).extra_segments(), 0);
            }
        }
        assert!(total > 40, "{total} collar segments");
    }

    #[test]
    fn every_tree_stays_in_its_triangle_budget_and_is_deterministic() {
        for (name, t, sks) in trees() {
            for (tier, lod, most) in [
                (TreeDetailTier::Game, 0, GAME_WOOD_TRIS),
                (TreeDetailTier::Game, 1, LOD1_WOOD_TRIS + 6 * 8),
            ] {
                for sk in &sks {
                    let build = || build_botanical_mesh(sk, &t.morph, t.bark, tier, lod, 5);
                    let mesh = build();
                    check(&name, &mesh);
                    // Roots, collars and stubs are paid for by the branches.
                    let wood = |t: &&[u32]| mesh.vertices[t[0] as usize].extra[0] == 0;
                    let tris = mesh.indices.chunks_exact(3).filter(wood).count();
                    println!(
                        "{name} level {lod}: {tris} wood, {} all",
                        mesh.triangle_count()
                    );
                    assert!(tris <= most, "{name} level {lod}: {tris} wood triangles");
                    let again = build();
                    assert_eq!(mesh.vertices, again.vertices);
                    assert_eq!(mesh.indices, again.indices);
                    let dead = mesh.vertices.iter().filter(|v| v.normal[3] != 0).count();
                    assert!(lod == 0 || dead == 0);
                }
            }
            let hero = build_species(&t, TreeDetailTier::Hero);
            let tris = hero.meshes[0][0].triangle_count();
            println!("{name}: hero {tris} triangles");
            check(&name, &hero.meshes[0][0]);
        }
    }
}
