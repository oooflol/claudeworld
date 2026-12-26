//! Mid-story and forest-floor meshes: hazel, juniper, berry bush (with a separate fruit mesh),
//! bracken, sapling, sedge tussock, moss cushion, fungi, leaf litter and hanging vine.
//!
//! Woody parts are botanical tubes and leaves are the arched cards of [`Mesher`], each mesh with
//! the card layer of its kind (a rule may swap it through `style_layer`). Moss and fungi are
//! smooth lathed or domed surfaces of part [`PART_SOFT`] whose vertices pick the rule's tint
//! (`accent = 0`) or accent colour (`accent = 1`). Sizes are nominal (scale 1); the base rests on
//! y = 0. Everything is seeded, so the meshes are identical on every run.

use super::ScatterMesh;
use crate::botanical::Mesher;
use crate::foliage_tex::{
    STYLE_BERRY_CANE, STYLE_BERRY_FRUIT, STYLE_BRACKEN, STYLE_BROADLEAF, STYLE_HAZEL,
    STYLE_JUNIPER, STYLE_MEADOW_PLUME,
};
use cw_core::glam::{Vec2, Vec3};
use cw_core::rng::Pcg32;
use std::f32::consts::{FRAC_PI_2, TAU};

/// Golden angle, radians: spreads stems evenly around a crown.
const GOLDEN: f32 = 2.399_963;

/// Point `t` of the quadratic Bezier `a`, `c`, `b`.
fn bez(a: Vec3, c: Vec3, b: Vec3, t: f32) -> Vec3 {
    a * ((1.0 - t) * (1.0 - t)) + c * (2.0 * t * (1.0 - t)) + b * (t * t)
}

/// Unit tangent at `t` of the quadratic Bezier `a`, `c`, `b`.
fn bez_dir(a: Vec3, c: Vec3, b: Vec3, t: f32) -> Vec3 {
    ((c - a) * (1.0 - t) + (b - c) * t).normalize_or(Vec3::Y)
}

/// A woody stem along the Bezier `a`, `c`, `b` in `segs` chained tubes tapering `r0` to `r1`.
fn stem(m: &mut Mesher, [a, c, b]: [Vec3; 3], segs: usize, r0: f32, r1: f32, sides: usize) {
    for i in 0..segs {
        let (t0, t1) = (i as f32 / segs as f32, (i + 1) as f32 / segs as f32);
        m.tube(
            bez(a, c, b, t0),
            bez(a, c, b, t1),
            r0 + (r1 - r0) * t0,
            r0 + (r1 - r0) * t1,
            sides,
            1,
            false,
        );
    }
}

/// Horizontal unit vector at angle `a`.
fn compass(a: f32) -> Vec3 {
    Vec3::new(a.cos(), 0.0, a.sin())
}

fn finish(m: Mesher) -> ScatterMesh {
    let mut mesh = ScatterMesh::default();
    mesh.append_bot(&m.into_mesh(), true);
    mesh
}

/// A hazel about 2.2 m tall: five slender stems spreading like a vase from one root crown, with
/// side twigs and broad leaf cards towards the outside, so the dark forks show through inside.
pub fn hazel_mesh() -> ScatterMesh {
    let mut m = Mesher::for_props(STYLE_HAZEL as u8, Vec3::new(0.0, 1.2, 0.0), 1.5, 2.2);
    let mut rng = Pcg32::from_seed(0x4A2E);
    for k in 0..5 {
        let a = k as f32 * TAU / 5.0 + (rng.next_f32() - 0.5) * 0.6;
        let out = compass(a);
        let lean = 0.3 + 0.25 * rng.next_f32();
        let len = 1.85 + 0.45 * rng.next_f32();
        let base = out * 0.05;
        let tip = base + (Vec3::Y + out * (lean * 1.5)).normalize() * len;
        let ctrl = base + Vec3::Y * (len * 0.55) + out * (lean * 0.25);
        let curve = [base, ctrl, tip];
        stem(&mut m, curve, 4, 0.032, 0.009, 5);
        m.cluster(tip, bez_dir(base, ctrl, tip, 1.0), 4, 0.55, &mut rng, true);
        for (t, side) in [(0.48f32, 1.0f32), (0.72, -1.0)] {
            let p = bez(base, ctrl, tip, t);
            let across = out.cross(Vec3::Y) * side;
            let dir = (out * 0.7 + across * 0.6 + Vec3::Y * 0.5).normalize();
            let end = p + dir * (0.38 + 0.2 * rng.next_f32());
            m.tube(p, end, 0.012, 0.005, 4, 2, false);
            m.cluster(end, dir, 3, 0.46, &mut rng, true);
        }
        let p = bez(base, ctrl, tip, 0.62);
        m.cluster(
            p,
            (out + Vec3::Y * 0.3).normalize(),
            2,
            0.42,
            &mut rng,
            true,
        );
    }
    finish(m)
}

/// A juniper mound about 0.85 m tall and 1.8 m across: seven gnarled branches crawl outwards
/// close to the ground, each sending a branchlet up, all wrapped in dense needle cards that
/// follow the dome.
pub fn juniper_mesh() -> ScatterMesh {
    let mut m = Mesher::for_props(STYLE_JUNIPER as u8, Vec3::new(0.0, 0.1, 0.0), 0.95, 0.85);
    let mut rng = Pcg32::from_seed(0x7E41);
    let dome = |r: f32| 0.8 * (1.0 - r * r).max(0.0).powf(0.7);
    for k in 0..7 {
        let a = k as f32 * GOLDEN + (rng.next_f32() - 0.5) * 0.4;
        let out = compass(a);
        let across = out.cross(Vec3::Y);
        let reach = 0.65 + 0.3 * rng.next_f32();
        let twist = 0.06 + 0.05 * rng.next_f32();
        let pts = [
            out * 0.03,
            out * (reach * 0.35) + across * twist + Vec3::Y * 0.12,
            out * (reach * 0.65) - across * twist + Vec3::Y * 0.16,
            out * reach + across * (twist * 0.6) + Vec3::Y * 0.1,
        ];
        let radius = [0.045f32, 0.034, 0.024, 0.013];
        for i in 0..3 {
            m.tube(pts[i], pts[i + 1], radius[i], radius[i + 1], 5, 0, false);
        }
        let top = out * 0.25 + Vec3::Y * (dome(0.25) * 0.9);
        m.tube(pts[1], top, 0.02, 0.008, 4, 1, false);
        for f in [0.3f32, 0.55, 0.8, 1.0] {
            let r = reach * f;
            let p = out * r + Vec3::Y * (dome(r) * 0.85).max(0.14);
            let n = (out * r + Vec3::Y * 1.2).normalize();
            m.cluster(p, n, 3, 0.4, &mut rng, true);
        }
    }
    m.cluster(Vec3::Y * 0.72, Vec3::Y, 4, 0.42, &mut rng, true);
    finish(m)
}

/// A berry bush about 1.1 m tall and 1.5 m across: seven thorny canes rise and arch back down
/// with trifoliate leaf cards, and its fruit as a second mesh: berry cards hung on the same
/// canes (drawn as their own instance, so a harvested bush keeps its leaves and loses its fruit).
pub fn berry_bush_meshes() -> (ScatterMesh, ScatterMesh) {
    let crown = Vec3::new(0.0, 0.55, 0.0);
    let mut canes = Mesher::for_props(STYLE_BERRY_CANE as u8, crown, 0.8, 1.1);
    let mut fruit = Mesher::for_props(STYLE_BERRY_FRUIT as u8, crown, 0.8, 1.1);
    let mut rng = Pcg32::from_seed(0xB3B);
    let mut fruit_rng = Pcg32::from_seed(0xF7);
    for k in 0..7 {
        let a = k as f32 * GOLDEN + (rng.next_f32() - 0.5) * 0.5;
        let out = compass(a);
        let height = 0.95 + 0.3 * rng.next_f32();
        let reach = 0.55 + 0.3 * rng.next_f32();
        let base = out * 0.04;
        let ctrl = out * 0.18 + Vec3::Y * (height * 1.35);
        let tip = out * reach + Vec3::Y * (0.3 + 0.2 * rng.next_f32());
        stem(&mut canes, [base, ctrl, tip], 5, 0.016, 0.006, 4);
        for t in [0.35f32, 0.55, 0.72, 0.88] {
            let p = bez(base, ctrl, tip, t);
            let d = (bez_dir(base, ctrl, tip, t) + out * 0.5 + Vec3::Y * 0.4).normalize();
            canes.cluster(p, d, 2, 0.34, &mut rng, true);
        }
        for t in [0.6f32, 0.8, 0.95] {
            let p = bez(base, ctrl, tip, t) + out * 0.03;
            let d = (out * 0.8 + Vec3::Y * 0.35).normalize();
            fruit.cluster(p, d, 1, 0.26, &mut fruit_rng, true);
        }
    }
    (finish(canes), finish(fruit))
}

/// A bracken clump about 0.9 m tall and 1.5 m across: eight fronds arch outwards from short
/// stalks around the crown and droop at their tips, three young ones stand up in the middle.
pub fn bracken_mesh() -> ScatterMesh {
    let mut m = Mesher::for_props(STYLE_BRACKEN as u8, Vec3::new(0.0, -0.3, 0.0), 1.0, 0.9);
    let mut rng = Pcg32::from_seed(0xB4AC);
    for k in 0..8 {
        let a = k as f32 * TAU / 8.0 + (rng.next_f32() - 0.5) * 0.5;
        let out = compass(a);
        let top = out * 0.12 + Vec3::Y * (0.3 + 0.2 * rng.next_f32());
        m.tube(out * 0.02, top, 0.007, 0.005, 3, 1, false);
        let axis = (out * 0.85 + Vec3::Y * (0.5 + 0.3 * rng.next_f32())).normalize();
        let side = out.cross(Vec3::Y).normalize();
        m.card(top, axis, side, 0.6 + 0.25 * rng.next_f32(), true);
    }
    for k in 0..3 {
        let out = compass(k as f32 * TAU / 3.0 + 0.4);
        let axis = (out * 0.3 + Vec3::Y).normalize();
        m.card(out * 0.03, axis, out.cross(Vec3::Y), 0.42, true);
    }
    finish(m)
}

/// A sapling about 2.6 m tall: a thin, slightly leaning, tapered stem with four light lateral
/// branches and an airy crown of broadleaf cards (a rule may swap the card layer).
pub fn sapling_mesh() -> ScatterMesh {
    let height = 2.6f32;
    let mut m = Mesher::for_props(
        STYLE_BROADLEAF as u8,
        Vec3::new(0.0, 1.9, 0.0),
        0.75,
        height,
    );
    let mut rng = Pcg32::from_seed(0x5A9);
    let lean = Vec3::new(0.09, 0.0, 0.05);
    let trunk = |t: f32| Vec3::Y * (height * t) + lean * (t * t);
    for i in 0..5 {
        let (t0, t1) = (i as f32 / 5.0, (i + 1) as f32 / 5.0);
        let r = |t: f32| 0.04 - 0.032 * t;
        m.tube(trunk(t0), trunk(t1), r(t0), r(t1), 6, 0, false);
    }
    for (k, t) in [0.42f32, 0.55, 0.68, 0.8].into_iter().enumerate() {
        let out = compass(k as f32 * GOLDEN + (rng.next_f32() - 0.5) * 0.4);
        let base = trunk(t);
        let len = 0.6 - 0.3 * (t - 0.42) / 0.38 + 0.1 * rng.next_f32();
        let dir = (out + Vec3::Y * 0.7).normalize();
        let mid = base + dir * (len * 0.5) + Vec3::Y * 0.04;
        let end = base + dir * len;
        m.tube(base, mid, 0.013, 0.009, 4, 1, false);
        m.tube(mid, end, 0.009, 0.004, 4, 1, false);
        m.cluster(end, dir, 3, 0.42, &mut rng, true);
        m.cluster(
            mid,
            (out + Vec3::Y * 0.2).normalize(),
            1,
            0.36,
            &mut rng,
            true,
        );
    }
    m.cluster(trunk(1.0), Vec3::Y, 4, 0.45, &mut rng, true);
    m.cluster(trunk(0.9), Vec3::Y, 2, 0.4, &mut rng, true);
    finish(m)
}

/// A tussock about 0.8 m tall: six crossed, outward-leaning cards of arching blades with their
/// seed heads (layer [`STYLE_MEADOW_PLUME`]; with a cream or lilac accent tint the heads read as
/// meadow plumes and umbels, with a brown one as sedge spikes).
pub fn sedge_mesh() -> ScatterMesh {
    let mut m = Mesher::for_props(
        STYLE_MEADOW_PLUME as u8,
        Vec3::new(0.0, -0.4, 0.0),
        0.9,
        0.8,
    );
    let mut rng = Pcg32::from_seed(0x5ED6);
    for k in 0..6 {
        let out = compass(k as f32 * GOLDEN + (rng.next_f32() - 0.5) * 0.3);
        let lean = 0.15 + 0.35 * rng.next_f32();
        let axis = (Vec3::Y + out * lean).normalize();
        let base = out * (0.03 + 0.04 * rng.next_f32());
        m.card(
            base,
            axis,
            out.cross(Vec3::Y).normalize(),
            0.7 + 0.2 * rng.next_f32(),
            true,
        );
    }
    finish(m)
}

/// A moss cushion about 0.5 m across and 0.12 m high: a lobed dome with soft bumps whose rim
/// tucks just under the ground, darker towards the rim.
pub fn moss_mesh() -> ScatterMesh {
    let (rings, segs) = (5usize, 14usize);
    let (radius, height) = (0.25f32, 0.12f32);
    let pos = |a: f32, r: f32| -> Vec3 {
        let lobe = 1.0 + 0.12 * (3.0 * a + 0.7).sin() + 0.08 * (5.0 * a + 2.1).sin();
        let bump = 1.0 + 0.1 * (7.0 * a + 9.0 * r).sin() * r;
        let rr = r * radius * lobe;
        let y = height * (1.0 - r * r).max(0.0).sqrt() * bump - 0.015 * r.powi(4);
        Vec3::new(a.cos() * rr, y, a.sin() * rr)
    };
    let mut mesh = ScatterMesh::default();
    let top = mesh.soft_vertex(pos(0.0, 0.0), Vec3::Y, Vec2::splat(0.5), 1.0, 0.0);
    let mut grid = Vec::with_capacity(rings * segs);
    for i in 1..=rings {
        let r = i as f32 / rings as f32;
        for k in 0..segs {
            let a = k as f32 / segs as f32 * TAU;
            let e = 1.0e-3;
            let da = pos(a + e, r) - pos(a - e, r);
            let dr = pos(a, (r + e).min(1.0)) - pos(a, r - e);
            let n = dr.cross(da).normalize_or(Vec3::Y);
            let n = if n.y < 0.0 { -n } else { n };
            let uv = Vec2::new(a.cos(), a.sin()) * (r * 0.5) + Vec2::splat(0.5);
            grid.push(mesh.soft_vertex(pos(a, r), n, uv, 1.0 - 0.35 * r * r, 0.0));
        }
    }
    let at = |i: usize, k: usize| grid[i * segs + k % segs];
    for k in 0..segs {
        mesh.tri_facing([top, at(0, k), at(0, k + 1)]);
        for i in 0..rings - 1 {
            mesh.tri_facing([at(i, k), at(i + 1, k), at(i + 1, k + 1)]);
            mesh.tri_facing([at(i, k), at(i + 1, k + 1), at(i, k + 1)]);
        }
    }
    mesh
}

/// A cluster of four woodland mushrooms about 0.25 m across: tapered stems and gills in the
/// accent colour, domed caps in the tint.
pub fn fungi_mesh() -> ScatterMesh {
    let mut mesh = ScatterMesh::default();
    let mut rng = Pcg32::from_seed(0xF0461);
    for k in 0..4 {
        let a = k as f32 * GOLDEN;
        let off = if k == 0 {
            0.0
        } else {
            0.05 + 0.05 * rng.next_f32()
        };
        let foot = compass(a) * off;
        let h = 0.06 + 0.08 * rng.next_f32() - 0.012 * k as f32;
        let cap_r = 0.028 + 0.035 * rng.next_f32();
        let lean = compass(a) * (0.15 * off / 0.1);
        // Stem: slightly thicker at the foot.
        let sr = cap_r * 0.26;
        mesh.lathe(
            foot,
            lean,
            &[
                (sr * 1.25, -0.01, 0.75),
                (sr * 1.05, h * 0.5, 0.85),
                (sr, h, 0.8),
            ],
            8,
            1.0,
        );
        // Gills: a shallow funnel from the stem out to the rim, facing down.
        let rim_y = h + cap_r * 0.08;
        mesh.lathe(
            foot,
            lean,
            &[(sr, h, 0.45), (cap_r * 0.98, rim_y, 0.55)],
            10,
            1.0,
        );
        // Cap: rim up to the apex.
        let dome = cap_r * 0.62;
        let cap: Vec<(f32, f32, f32)> = (0..=4)
            .map(|i| {
                let phi = FRAC_PI_2 * (1.0 - i as f32 / 4.0);
                let r = (cap_r * phi.sin()).max(1.0e-4);
                (r, rim_y + dome * phi.cos(), 0.8 + 0.2 * i as f32 / 4.0)
            })
            .collect();
        mesh.lathe(foot, lean, &cap, 10, 0.0);
    }
    mesh
}

/// A patch of leaf litter about 0.8 m across: sixteen fallen leaf cards lying 1 to 3 cm above the
/// ground at slight tilts, and three thin fallen twigs.
pub fn litter_mesh() -> ScatterMesh {
    let mut m = Mesher::for_props(STYLE_BROADLEAF as u8, Vec3::new(0.0, -2.0, 0.0), 2.5, 0.05);
    let mut rng = Pcg32::from_seed(0x1177);
    for _ in 0..16 {
        let r = 0.38 * rng.next_f32().sqrt();
        let p = compass(rng.next_f32() * TAU) * r + Vec3::Y * (0.012 + 0.015 * rng.next_f32());
        let yaw = rng.next_f32() * TAU;
        let axis = (compass(yaw) + Vec3::Y * (0.12 * (rng.next_f32() - 0.5))).normalize();
        let side = Vec3::Y.cross(axis).normalize_or(Vec3::X);
        let size = 0.16 + 0.1 * rng.next_f32();
        m.card(p - axis * (size * 0.5), axis, side, size, false);
    }
    for _ in 0..3 {
        let c = compass(rng.next_f32() * TAU) * (0.25 * rng.next_f32());
        let d = compass(rng.next_f32() * TAU) * (0.12 + 0.08 * rng.next_f32());
        let y = Vec3::Y * 0.012;
        m.tube(c - d + y, c + d + y, 0.007, 0.004, 3, 1, false);
    }
    finish(m)
}

/// Length of the longest tendril of [`vine_mesh`], m.
pub(super) const VINE_LENGTH_M: f32 = 2.5;

/// A curtain of four vine tendrils 1.5 to 2.5 m long. The origin is the lip they hang from: they
/// creep over the ledge from behind (-z), bend over it and hang down in front (+z), winding
/// a little, with paired leaf cards that shrink towards the tips.
pub fn vine_mesh() -> ScatterMesh {
    let mut m = Mesher::for_props(STYLE_HAZEL as u8, Vec3::new(0.0, -1.0, -0.9), 1.3, 2.5);
    let mut rng = Pcg32::from_seed(0x71E5);
    let strands = [
        (-0.20f32, VINE_LENGTH_M * 0.80),
        (-0.06, VINE_LENGTH_M),
        (0.08, VINE_LENGTH_M * 0.60),
        (0.20, VINE_LENGTH_M * 0.72),
    ];
    for (x0, length) in strands {
        let phase = rng.next_f32() * TAU;
        let out = 0.13 + 0.07 * rng.next_f32();
        // `s` metres along the free part; the first two points lie on the ledge.
        let at = |s: f32| -> Vec3 {
            let sway = 0.05 * (s * 3.1 + phase).sin() * (s / 0.4).min(1.0);
            let depth = 0.03 * (s * 2.3 + 1.7 * phase).sin();
            Vec3::new(x0 + sway, 0.03 - s, out + depth * (s / 0.4).min(1.0))
        };
        let segs = 8;
        let mut pts = vec![
            Vec3::new(x0 * 0.8, 0.0, -0.22),
            Vec3::new(x0 * 0.9, 0.05, 0.02),
        ];
        pts.extend(
            (0..=segs).map(|i| at((length + 0.03) * (0.04 + 0.96 * i as f32 / segs as f32))),
        );
        let n = pts.len() - 1;
        for i in 0..n {
            let r = |i: usize| 0.013 - 0.009 * i as f32 / n as f32;
            m.tube(pts[i], pts[i + 1], r(i), r(i + 1), 3, 1, false);
        }
        // Leaves on the ledge break up the top edge of the curtain.
        for side in [-1.0f32, 1.0] {
            let axis = Vec3::new(side * 0.6, 0.25 + 0.3 * rng.next_f32(), 0.35).normalize();
            let across = axis.cross(Vec3::new(0.0, 0.6, 0.8)).normalize_or(Vec3::X);
            let size = 0.22 + 0.08 * rng.next_f32();
            m.card(pts[0].lerp(pts[1], 0.8), axis, across, size, true);
        }
        for (i, w) in pts.windows(2).enumerate().skip(1) {
            let t = i as f32 / n as f32;
            let size = (0.36 - 0.14 * t) * (0.9 + 0.2 * rng.next_f32());
            for side in [-1.0f32, 1.0] {
                let p = w[0].lerp(w[1], 0.35 + 0.3 * rng.next_f32());
                let axis = Vec3::new(side * (0.45 + 0.35 * rng.next_f32()), -0.8, 0.25).normalize();
                // The card's face looks out from the wall. It must not reach out of the space the
                // placement checked, sideways or below.
                let across = axis.cross(Vec3::Z).normalize_or(Vec3::X);
                let room = (0.27 - side * p.x) / (side * axis.x);
                let size = size.min(room).min((p.y + length) * 0.8).max(0.12);
                m.card(p, axis, across, size, true);
            }
        }
    }
    finish(m)
}

#[cfg(test)]
mod tests {
    use super::super::{PART_BARK, PART_LEAF, PART_SOFT};
    use super::*;
    use crate::foliage_tex::STYLE_COUNT;

    fn check(name: &str, m: &ScatterMesh, tris: (usize, usize), height: (f32, f32), width: f32) {
        let n = m.vertices.len() as u32;
        assert!(m.indices.len().is_multiple_of(3) && m.indices.iter().all(|&i| i < n));
        for v in &m.vertices {
            assert!(
                v.pos
                    .iter()
                    .chain(&v.normal)
                    .chain(&v.uv)
                    .all(|c| c.is_finite()),
                "{name}: {v:?}"
            );
            assert!(
                (Vec3::from(v.normal).length() - 1.0).abs() < 0.02,
                "{name}: normal {:?}",
                v.normal
            );
            if v.data[0] == PART_LEAF {
                assert!(
                    (v.data[2] as usize) < STYLE_COUNT,
                    "{name}: style {}",
                    v.data[2]
                );
            }
        }
        let t = m.triangle_count();
        assert!((tris.0..=tris.1).contains(&t), "{name}: {t} triangles");
        let (lo, hi) = m.bounds();
        assert!(lo.y > -0.15, "{name}: lowest {}", lo.y);
        assert!(
            (height.0..=height.1).contains(&hi.y),
            "{name}: height {}",
            hi.y
        );
        let w = (hi.x - lo.x).max(hi.z - lo.z);
        assert!(w > width * 0.6 && w < width * 1.6, "{name}: width {w}");
    }

    fn style_of(m: &ScatterMesh) -> f32 {
        m.vertices
            .iter()
            .find(|v| v.data[0] == PART_LEAF)
            .map_or(-1.0, |v| v.data[2])
    }

    #[test]
    fn the_vine_hangs_inside_the_space_its_placement_checks() {
        let m = vine_mesh();
        assert!((20..=1500).contains(&(m.indices.len() / 3)));
        let lowest = m.vertices.iter().map(|v| v.pos[1]).fold(0.0, f32::min);
        assert!((-VINE_LENGTH_M - 0.05..-2.3).contains(&lowest), "{lowest}");
        for v in m.vertices.iter().filter(|v| v.pos[1] < -0.15) {
            let [x, _, z] = v.pos;
            assert!(x.abs() < 0.42 && (0.05..0.34).contains(&z), "{:?}", v.pos);
        }
    }

    #[test]
    fn understory_meshes_are_valid_sized_and_lean() {
        let (bush, fruit) = berry_bush_meshes();
        check("hazel", &hazel_mesh(), (300, 900), (1.6, 2.9), 2.0);
        check("juniper", &juniper_mesh(), (400, 1200), (0.6, 1.2), 1.8);
        check("berry", &bush, (300, 900), (0.8, 1.4), 1.4);
        check("fruit", &fruit, (60, 300), (0.4, 1.4), 1.2);
        check("bracken", &bracken_mesh(), (80, 400), (0.5, 1.2), 1.4);
        check("sapling", &sapling_mesh(), (150, 600), (2.4, 3.2), 1.2);
        check("sedge", &sedge_mesh(), (24, 200), (0.5, 1.1), 0.7);
        check("moss", &moss_mesh(), (60, 300), (0.08, 0.18), 0.5);
        check("fungi", &fungi_mesh(), (150, 700), (0.06, 0.25), 0.22);
        check("litter", &litter_mesh(), (20, 200), (0.02, 0.12), 0.8);
    }

    #[test]
    fn each_mesh_uses_its_own_card_layer_and_parts() {
        let (bush, fruit) = berry_bush_meshes();
        for (m, style) in [
            (hazel_mesh(), STYLE_HAZEL),
            (juniper_mesh(), STYLE_JUNIPER),
            (bush, STYLE_BERRY_CANE),
            (fruit, STYLE_BERRY_FRUIT),
            (bracken_mesh(), STYLE_BRACKEN),
            (sapling_mesh(), STYLE_BROADLEAF),
            (sedge_mesh(), STYLE_MEADOW_PLUME),
            (litter_mesh(), STYLE_BROADLEAF),
        ] {
            assert_eq!(style_of(&m), style as f32);
        }
        // The woody kinds show bark among their cards.
        // ... in the twig bark colour, not the leaf tint of the rule.
        for m in [hazel_mesh(), juniper_mesh(), sapling_mesh()] {
            let bark: Vec<_> = m
                .vertices
                .iter()
                .filter(|v| v.data[0] == PART_BARK)
                .collect();
            assert!(!bark.is_empty() && bark.iter().all(|v| v.data[3] == 1.0));
        }
        // Moss and fungi are soft surfaces; fungi use both the tint (caps) and accent (stems).
        assert!(moss_mesh().vertices.iter().all(|v| v.data[0] == PART_SOFT));
        let f = fungi_mesh();
        assert!(f.vertices.iter().all(|v| v.data[0] == PART_SOFT));
        assert!(f.vertices.iter().any(|v| v.data[3] == 0.0));
        assert!(f.vertices.iter().any(|v| v.data[3] == 1.0));
    }

    #[test]
    fn soft_surfaces_face_outwards() {
        // Every triangle's winding agrees with its vertex normals (the shader flips back faces).
        for m in [moss_mesh(), fungi_mesh()] {
            for t in m.indices.chunks_exact(3) {
                let p = [0, 1, 2].map(|k| Vec3::from(m.vertices[t[k] as usize].pos));
                let n: Vec3 = t
                    .iter()
                    .map(|&i| Vec3::from(m.vertices[i as usize].normal))
                    .sum();
                let g = (p[1] - p[0]).cross(p[2] - p[0]);
                assert!(g.dot(n) >= 0.0, "triangle {t:?} faces inwards");
            }
        }
    }
}
