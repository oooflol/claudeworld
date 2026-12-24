//! Understory card layers: bracken, hazel, juniper, berry cane, berry fruit and meadow plume.
//!
//! Painted with the primitives of the tree sprigs (tapered lines, twigs, leaf blades) plus a
//! domed bead for berries and florets. Like every layer, leaves are neutral, twigs brown and
//! fruit or flowers cool accent texels (see the module docs of `foliage_tex`). Layout is in uv
//! units, `y` down; every card grows from the bottom edge.

use super::{
    Blade, Canvas, Frond, accent_color, bez, bez_dir, hash01, slope_normal, smooth01, wood_color,
};
use cw_core::glam::Vec2;
use std::f32::consts::PI;

/// Neutral green-stem shade: darker along the edges like a round stalk.
fn stem_color(tone: f32) -> impl Fn(f32, f32) -> [f32; 3] + Copy {
    move |t, side| {
        let v = tone * (1.0 - 0.28 * side) * (0.92 + 0.08 * t);
        [v, v * 1.02, v * 0.98]
    }
}

/// Direction of angle `a` (radians, image space).
fn dir(a: f32) -> Vec2 {
    Vec2::new(a.cos(), a.sin())
}

/// Angle of a direction vector.
fn angle(d: Vec2) -> f32 {
    d.y.atan2(d.x)
}

impl Canvas {
    /// A curve through the quadratic Bezier `a`, `ctrl`, `b` in `steps` tapered segments with a
    /// half width of `w(t)` and the colour `color` (as for [`Canvas::line`]).
    fn curve(
        &mut self,
        [a, ctrl, b]: [Vec2; 3],
        steps: usize,
        w: impl Fn(f32) -> f32,
        color: impl Fn(f32, f32) -> [f32; 3] + Copy,
    ) {
        let mut prev = a;
        for k in 1..=steps {
            let (t0, t1) = ((k - 1) as f32 / steps as f32, k as f32 / steps as f32);
            let p = bez(a, ctrl, b, t1);
            self.line(prev, p, w(t0), w(t1), color);
            prev = p;
        }
    }

    /// A domed bead of radius `r` (uv units) at `centre` in accent texels: a berry (`gloss`
    /// near 1, sharp highlight and a calyx scar) or a floret (`gloss` 0, matt and flat).
    fn bead(&mut self, centre: Vec2, r: f32, gloss: f32) {
        let id = self.seq;
        self.seq += 1;
        let key = self.style * 8192 + id;
        let tone = 0.82 + 0.18 * hash01(key, 300);
        let scar = Vec2::new(hash01(key, 301) - 0.5, hash01(key, 302) - 0.5) * 0.5;
        // Light from the upper left, towards the viewer (tangent space: +u, +v down, out).
        let light = [-0.45f32, -0.55, 0.70];
        let n = self.n as f32;
        let lo = ((centre - Vec2::splat(r)) * n).floor().max(Vec2::ZERO);
        let hi = ((centre + Vec2::splat(r)) * n).ceil();
        let (x1, y1) = (
            (hi.x.max(0.0) as usize).min(self.n),
            (hi.y.max(0.0) as usize).min(self.n),
        );
        for y in lo.y as usize..y1 {
            for x in lo.x as usize..x1 {
                let p = Vec2::new((x as f32 + 0.5) / n, (y as f32 + 0.5) / n);
                let d = (p - centre) / r;
                let d2 = d.length_squared();
                if d2 > 1.0 {
                    continue;
                }
                let z = (1.0 - d2).sqrt();
                let lambert = (d.x * light[0] + d.y * light[1] + z * light[2]).max(0.0);
                let mut v = tone * (0.45 + 0.45 * lambert) * (0.8 + 0.2 * z);
                // Specular highlight and the darker calyx scar of a berry.
                let spot = (d - Vec2::new(-0.36, -0.42)).length();
                v += gloss * 0.6 * (1.0 - smooth01(0.08, 0.26, spot));
                let ring = ((d - scar).length() - 0.2).abs();
                v *= 1.0 - gloss * 0.35 * (1.0 - smooth01(0.02, 0.07, ring));
                let tilt = 0.85 * (1.0 - 0.6 * (1.0 - gloss));
                self.put(x, y, accent_color(v), slope_normal(d * tilt));
            }
        }
    }
}

/// Bracken: a brown stipe, a green rachis tapering to the tip and 12 sub-opposite pairs of
/// lobed pinnae in a lanceolate outline (longest a third of the way up).
pub(super) fn paint_bracken(c: &mut Canvas) {
    let (a, ctrl, b) = (
        Vec2::new(0.5, 0.995),
        Vec2::new(0.43, 0.52),
        Vec2::new(0.56, 0.035),
    );
    let stipe_t = 0.2;
    let width = |t: f32| 0.0085 * (1.0 - t) + 0.0014 * t;
    let steps = 28;
    let mut prev = a;
    for k in 1..=steps {
        let (t0, t1) = ((k - 1) as f32 / steps as f32, k as f32 / steps as f32);
        let p = bez(a, ctrl, b, t1);
        if t1 <= stipe_t {
            c.line(prev, p, width(t0), width(t1), wood_color);
        } else {
            c.line(prev, p, width(t0), width(t1), stem_color(0.62));
        }
        prev = p;
    }
    let pairs = 12;
    for i in 0..pairs {
        let f = i as f32 / (pairs - 1) as f32;
        let t = stipe_t + 0.03 + (0.95 - stipe_t - 0.03) * f;
        let outline = ((0.15 + 0.85 * f) * PI).sin().max(0.0).powf(0.8);
        let len = 0.035 + 0.25 * outline;
        for side in [-1.0f32, 1.0] {
            // Sub-opposite: one pinna of the pair sits a little higher.
            let ts = (t + side * 0.008).min(0.99);
            let ang = angle(bez_dir(a, ctrl, b, ts)) + side * (1.2 - 0.45 * f);
            c.leaf(bez(a, ctrl, b, ts), ang, len, len * 0.15, Blade::Pinnatifid);
        }
    }
}

/// Hazel: a forked dark woody shoot with three laterals carrying large rounded, doubly serrated
/// leaves on short stalks.
pub(super) fn hazel_frond() -> Frond {
    Frond {
        shoot: [
            Vec2::new(0.48, 0.99),
            Vec2::new(0.56, 0.56),
            Vec2::new(0.47, 0.23),
        ],
        shoot_w: (0.012, 0.006),
        lat_t0: 0.24,
        lat_dt: 0.22,
        lat_count: 3,
        lat_angle: 0.8,
        lat_len: 0.31,
        curl: Vec2::new(0.0, -0.12),
        lat_leaf_t: &[0.38, 0.72],
        shoot_leaf_t: &[0.16, 0.42, 0.68],
        leaf_len: 0.175,
        leaf_w: 0.082,
        leaf_angle: 1.0,
        blades: [Blade::DoublySerrated, Blade::DoublySerrated],
        needles: false,
    }
}

/// A gnarled polyline from `a` in the direction `ang` of length `len`: `segs` segments, each
/// turning by a hashed kink. Returns the points.
fn gnarled(a: Vec2, ang: f32, len: f32, segs: usize, kink: f32, seed: u32) -> Vec<Vec2> {
    let mut pts = vec![a];
    let mut p = a;
    let mut ang = ang;
    for k in 0..segs {
        ang += (hash01(seed, 400 + k as u32) - 0.5) * 2.0 * kink;
        p += dir(ang) * (len / segs as f32);
        pts.push(p);
    }
    pts
}

/// Juniper: a gnarled main stem with alternating kinked branchlets (some forked), all covered in
/// whorls of three short, sharp needles with a pale glaucous band along the middle.
pub(super) fn paint_juniper(c: &mut Canvas, hs: &dyn Fn(u32, u32) -> f32) {
    let stem = gnarled(Vec2::new(0.5, 0.995), -PI / 2.0, 0.9, 9, 0.16, 7_001);
    let mut twigs: Vec<(Vec<Vec2>, f32)> = Vec::new();
    for (k, w) in stem.windows(2).enumerate() {
        let t = k as f32 / (stem.len() - 1) as f32;
        let wd = |t: f32| 0.012 * (1.0 - t) + 0.004 * t;
        c.line(w[0], w[1], wd(t), wd(t + 0.11), wood_color);
    }
    twigs.push((stem.clone(), 0.0));
    let laterals = 12usize;
    for i in 0..laterals {
        let t = 0.12 + 0.8 * i as f32 / (laterals - 1) as f32;
        let k = ((stem.len() - 1) as f32 * t) as usize;
        let base = stem[k];
        let up = angle(stem[k + 1] - stem[k]);
        let side = if i % 2 == 0 { 1.0f32 } else { -1.0 };
        let ang = up + side * (0.75 + 0.3 * hs(i as u32, 80));
        let len = (0.36 - 0.2 * t) * (0.9 + 0.2 * hs(i as u32, 81));
        let pts = gnarled(base, ang, len, 4, 0.22, 7_100 + i as u32);
        for w in pts.windows(2) {
            c.line(w[0], w[1], 0.0055, 0.0035, wood_color);
        }
        // Every other branchlet forks once.
        if i % 2 == 1 {
            let fork = gnarled(
                pts[2],
                ang - side * 0.6,
                len * 0.5,
                3,
                0.2,
                7_200 + i as u32,
            );
            for w in fork.windows(2) {
                c.line(w[0], w[1], 0.0038, 0.0026, wood_color);
            }
            twigs.push((fork, 0.4));
        }
        twigs.push((pts, 0.2));
    }
    // Needle whorls along every twig: one needle to each side and one swept forward.
    let mut n = 0u32;
    for (pts, start) in &twigs {
        let total: f32 = pts.windows(2).map(|w| (w[1] - w[0]).length()).sum();
        let whorls = (total / 0.011).ceil() as usize;
        for j in 0..whorls {
            let s = (j as f32 + 0.5) / whorls as f32;
            if s < *start {
                continue;
            }
            let (p, d) = along(pts, s * total);
            let a0 = angle(d);
            let tipward = 1.0 - 0.35 * s;
            for (m, off) in [-0.62f32, 0.62, 0.12].into_iter().enumerate() {
                n += 1;
                let jit = (hash01(n, 410) - 0.5) * 0.3;
                let len =
                    (0.052 + 0.018 * hash01(n, 411)) * tipward * if m == 2 { 0.7 } else { 1.0 };
                let tone = 0.66 + 0.3 * hash01(n, 412);
                let tip = p + dir(a0 + off + jit) * len;
                c.line(p, tip, 0.0068, 0.0008, move |t, side| {
                    // Glaucous stomatal band along the middle, darker green flanks.
                    let v = tone * (0.86 + 0.14 * t) * (1.0 - 0.2 * side);
                    let g = (1.0 - side / 0.45).max(0.0) * 0.04;
                    [v * (1.0 - g), v * 1.01, v * (1.0 + g * 0.8)]
                });
            }
        }
    }
}

/// The point and unit direction at arc length `s` along a polyline.
fn along(pts: &[Vec2], s: f32) -> (Vec2, Vec2) {
    let mut rest = s;
    for w in pts.windows(2) {
        let seg = w[1] - w[0];
        let l = seg.length();
        if rest <= l || l <= 0.0 {
            let d = seg.normalize_or(Vec2::new(0.0, -1.0));
            return (w[0] + d * rest.min(l), d);
        }
        rest -= l;
    }
    let n = pts.len();
    let d = (pts[n - 1] - pts[n - 2]).normalize_or(Vec2::new(0.0, -1.0));
    (pts[n - 1], d)
}

/// A trifoliate leaf (bramble): a short stalk from `p` along `ang`, a terminal leaflet and two
/// smaller lateral ones.
fn trifoliate(c: &mut Canvas, p: Vec2, ang: f32, len: f32) {
    let end = p + dir(ang) * (len * 0.45);
    c.line(p, end, 0.0034, 0.0024, stem_color(0.6));
    c.leaf(end, ang, len, len * 0.36, Blade::Serrated);
    for side in [-1.0f32, 1.0] {
        c.leaf(
            end,
            ang + side * 1.05,
            len * 0.78,
            len * 0.33,
            Blade::Serrated,
        );
    }
}

/// Berry cane: one long thorny cane arching across the card and a short side shoot, with
/// trifoliate serrated leaves and no fruit.
pub(super) fn paint_berry_cane(c: &mut Canvas, hs: &dyn Fn(u32, u32) -> f32) {
    let cane = [
        Vec2::new(0.2, 0.995),
        Vec2::new(0.22, 0.08),
        Vec2::new(0.93, 0.4),
    ];
    c.curve(cane, 20, |t| 0.011 * (1.0 - t) + 0.0045 * t, wood_color);
    let [a, ctrl, b] = cane;
    // Hooked thorns, swept back towards the base.
    for k in 0..20 {
        let t = 0.05 + 0.9 * k as f32 / 19.0;
        let p = bez(a, ctrl, b, t);
        let d = bez_dir(a, ctrl, b, t);
        let side = if k % 2 == 0 { 1.0 } else { -1.0 };
        let out = (Vec2::new(-d.y, d.x) * side * 0.8 - d * 0.6).normalize_or_zero();
        let w = 0.011 * (1.0 - t) + 0.0045 * t;
        c.line(p, p + out * (w + 0.016), 0.0042, 0.0004, wood_color);
    }
    // Side shoot from low on the cane.
    let sb = bez(a, ctrl, b, 0.28);
    let side_shoot = [sb, sb + Vec2::new(0.16, -0.06), sb + Vec2::new(0.3, 0.12)];
    c.curve(
        side_shoot,
        10,
        |t| 0.006 * (1.0 - t) + 0.0035 * t,
        wood_color,
    );
    for k in 0..8 {
        let t = 0.12 + 0.8 * k as f32 / 7.0;
        let side = if k % 2 == 0 { 1.0f32 } else { -1.0 };
        let ang = angle(bez_dir(a, ctrl, b, t)) + side * (0.95 + 0.25 * hs(k, 90));
        trifoliate(c, bez(a, ctrl, b, t), ang, 0.165 * (1.0 - 0.3 * t));
    }
    for k in 0..2 {
        let t = 0.45 + 0.5 * k as f32;
        let [sa, sc, sb] = side_shoot;
        let ang = angle(bez_dir(sa, sc, sb, t)) + if k == 0 { 1.0 } else { 0.0 };
        trifoliate(c, bez(sa, sc, sb, t), ang, 0.14);
    }
}

/// Berry fruit: a short arched woody spur with three small leaves and three clusters of glossy
/// berries hanging on fine pedicels.
pub(super) fn paint_berry_fruit(c: &mut Canvas, hs: &dyn Fn(u32, u32) -> f32) {
    let spur = [
        Vec2::new(0.5, 0.995),
        Vec2::new(0.4, 0.6),
        Vec2::new(0.56, 0.24),
    ];
    let [a, ctrl, b] = spur;
    c.curve(spur, 14, |t| 0.011 * (1.0 - t) + 0.005 * t, wood_color);
    for (t, side) in [(0.2f32, -1.0f32), (0.68, -1.0), (1.0, 0.0)] {
        let p = bez(a, ctrl, b, t);
        let ang = angle(bez_dir(a, ctrl, b, t)) + side * 0.9;
        c.line(p, p + dir(ang) * 0.02, 0.004, 0.003, wood_color);
        c.leaf(p + dir(ang) * 0.02, ang, 0.21, 0.075, Blade::Serrated);
    }
    // Clusters: attachment on the spur, berries hanging below and to the side.
    let mut berries: Vec<(Vec2, Vec2, f32)> = Vec::new();
    for (ci, (t, side)) in [(0.3f32, 1.0f32), (0.55, -1.0), (0.82, 1.0)]
        .into_iter()
        .enumerate()
    {
        let att = bez(a, ctrl, b, t);
        let d = bez_dir(a, ctrl, b, t);
        let out = Vec2::new(-d.y, d.x) * side;
        let centre = att + out * 0.13 + Vec2::new(0.0, 0.07);
        let count = 4 + (hs(ci as u32, 95) * 2.0) as usize;
        for k in 0..count {
            let key = ci as u32 * 16 + k as u32;
            let ang = k as f32 / count as f32 * std::f32::consts::TAU + hs(key, 96) * 0.8;
            let rad = 0.04 + 0.03 * hs(key, 97);
            let r = 0.04 + 0.014 * hs(key, 98);
            let pos = centre + dir(ang) * rad;
            let pos = pos.clamp(Vec2::splat(r + 0.01), Vec2::splat(0.99 - r));
            berries.push((att, pos, r));
        }
    }
    for &(att, pos, _) in &berries {
        let mid = (att + pos) * 0.5 + Vec2::new(0.0, -0.02);
        c.curve([att, mid, pos], 6, |_| 0.0022, stem_color(0.55));
    }
    // Back to front: the lower berries overlap the upper ones.
    berries.sort_by(|p, q| p.1.y.total_cmp(&q.1.y));
    for (_, pos, r) in berries {
        c.bead(pos, r, 1.0);
    }
}

/// Meadow plume: a tuft of tall arching grass blades, two oat-like stems with drooping
/// spikelets, an umbel of tiny florets and a round clover head.
pub(super) fn paint_meadow_plume(c: &mut Canvas, hs: &dyn Fn(u32, u32) -> f32) {
    let blades = 15u32;
    for k in 0..blades {
        let f = k as f32 / (blades - 1) as f32 - 0.5;
        let base = Vec2::new(0.5 + f * 0.14, 0.998);
        let h = 0.5 + 0.42 * hs(k, 100);
        let lean = f * 1.1 + (hs(k, 101) - 0.5) * 0.35;
        let ctrl = base + Vec2::new(lean * 0.12, -h * 0.85);
        let tip =
            (base + Vec2::new(lean * 0.55, -h * 0.82)).clamp(Vec2::splat(0.02), Vec2::splat(0.98));
        let tone = 0.68 + 0.28 * hs(k, 102);
        let w0 = 0.012 + 0.004 * hs(k, 103);
        c.curve(
            [base, ctrl, tip],
            16,
            move |t| w0 * (1.0 - t).powf(0.7) + 0.0007,
            move |t, side| {
                let v = tone * (0.84 + 0.16 * side) * (0.9 + 0.1 * t);
                [v, v * 1.02, v * 0.97]
            },
        );
    }
    // Oat-like plumes: pale stems, drooping spikelets on hair-fine pedicels.
    for (p, (bx, tx)) in [(0.45f32, 0.3f32), (0.56, 0.74)].into_iter().enumerate() {
        let (a, b) = (Vec2::new(bx, 0.995), Vec2::new(tx, 0.06 + 0.04 * p as f32));
        let ctrl = Vec2::new((bx + tx) * 0.5 + 0.04, 0.4);
        c.curve(
            [a, ctrl, b],
            16,
            |t| 0.0034 * (1.0 - t) + 0.0013 * t,
            stem_color(0.82),
        );
        for node in 0..6 {
            let t = 0.6 + 0.38 * node as f32 / 5.0;
            let q = bez(a, ctrl, b, t);
            let up = angle(bez_dir(a, ctrl, b, t));
            for side in [-1.0f32, 1.0] {
                let key = p as u32 * 64 + node * 2 + u32::from(side > 0.0);
                let pang = up + side * (1.9 + 0.4 * hs(key, 104));
                let end = q + dir(pang) * (0.035 + 0.02 * hs(key, 105));
                c.line(q, end, 0.0012, 0.0009, stem_color(0.8));
                let sang = pang + side * 0.5;
                c.leaf(end, sang, 0.05, 0.012, Blade::Narrow);
            }
        }
    }
    // Umbel: rays fanning out of one point into a shallow dome of floret clusters.
    let (ua, ub) = (Vec2::new(0.4, 0.995), Vec2::new(0.2, 0.3));
    c.curve(
        [ua, Vec2::new(0.33, 0.6), ub],
        12,
        |_| 0.0028,
        stem_color(0.7),
    );
    for r in 0..9 {
        let f = r as f32 / 8.0 - 0.5;
        let end = ub + Vec2::new(f * 0.2, -0.07 + 0.09 * f * f * 4.0 * 0.5);
        c.line(ub, end, 0.0016, 0.0012, stem_color(0.7));
        for k in 0..3 {
            let key = r * 4 + k;
            let off = Vec2::new(hs(key, 106) - 0.5, hs(key, 107) - 0.5) * 0.024;
            c.bead(end + off, 0.0105, 0.0);
        }
    }
    // Clover head: a dense round head of small florets.
    let (ca, cb) = (Vec2::new(0.6, 0.995), Vec2::new(0.84, 0.44));
    c.curve(
        [ca, Vec2::new(0.75, 0.75), cb],
        10,
        |_| 0.003,
        stem_color(0.7),
    );
    for k in 0..22u32 {
        let ang = k as f32 * 2.39996;
        let rad = 0.034 * (k as f32 / 22.0).sqrt();
        c.bead(cb + dir(ang) * rad, 0.013, 0.0);
    }
}
