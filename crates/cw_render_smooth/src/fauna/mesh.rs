//! Procedural quadruped meshes: closed, smoothly shaded lofts (torso, neck, head, ears, tail,
//! legs, feet, eyes and optional antlers) built from a [`Rig`] in its bind pose.
//!
//! Every part is a closed tube of elliptical rings with rounded caps, so each is watertight on
//! its own; parts interpenetrate where they join (legs sink into the torso, the neck into the
//! chest and head) and a baked crease occlusion hides the seams. Normals are area-weighted
//! averages of the part's own faces, and each part's winding is checked against its signed
//! volume, so no part can come out inside-out. Vertices carry linear colour (countershading and
//! markings), baked occlusion and two bone indices with a blend weight.

use super::{BONES, Rig, bone, is_front, side};
use cw_core::glam::{Mat3, Vec3};

/// One vertex of a fauna mesh (mirrors the vertex attributes of `smooth_fauna.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FaunaVertex {
    /// Bind-pose position of an adult, m (`+z` forward, `+y` up, origin on the ground).
    pub pos: [f32; 3],
    /// Unit smooth normal.
    pub normal: [f32; 3],
    /// Linear albedo and baked occlusion in `w`.
    pub color: [f32; 4],
    /// Skinning and surface: bits 0..8 first bone, 8..16 second bone, 16..24 weight of the
    /// second bone (0..255), 24..32 fur amount (0 = glossy eye or hoof, 255 = full coat).
    pub skin: u32,
}

/// A fauna mesh: vertices, triangle indices and the index range of each closed part.
#[derive(Clone, Debug, Default)]
pub struct FaunaMesh {
    /// Vertices.
    pub vertices: Vec<FaunaVertex>,
    /// Counter-clockwise triangles (seen from outside).
    pub indices: Vec<u32>,
    /// Index ranges (`start..end` into `indices`) of the closed parts.
    pub parts: Vec<(u32, u32)>,
}

/// Mesh resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Detail {
    /// Close-ups: about five thousand triangles.
    Near,
    /// Distant animals and shadows: about a fifth of that.
    Far,
}

impl Detail {
    /// Ring segments for a part whose full resolution is `n`.
    fn segs(self, n: usize) -> usize {
        match self {
            Self::Near => n,
            Self::Far => (n / 2).max(6),
        }
    }

    /// Spline samples between two stations.
    fn per(self, n: usize) -> usize {
        match self {
            Self::Near => n,
            Self::Far => (n / 2).max(1),
        }
    }
}

/// Packs the skin word of a vertex.
pub fn pack_skin(b0: usize, b1: usize, w1: f32, fur: f32) -> u32 {
    debug_assert!(b0 < BONES && b1 < BONES);
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u32;
    (b0 as u32) | ((b1 as u32) << 8) | (q(w1) << 16) | (q(fur) << 24)
}

/// Unpacks a skin word into (first bone, second bone, weight of the second, fur).
pub fn unpack_skin(s: u32) -> (usize, usize, f32, f32) {
    (
        (s & 255) as usize,
        ((s >> 8) & 255) as usize,
        ((s >> 16) & 255) as f32 / 255.0,
        (s >> 24) as f32 / 255.0,
    )
}

/// Smooth step from `e0` to `e1` (either order).
pub(crate) fn ss(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A cross-section station: centre and the two half axes.
#[derive(Clone, Copy, Debug)]
struct St {
    c: Vec3,
    a: f32,
    b: f32,
}

fn st(c: Vec3, a: f32, b: f32) -> St {
    St { c, a, b }
}

/// A ring of the loft: centre, its two unit axes and half axes along them.
#[derive(Clone, Copy, Debug)]
struct Ring {
    c: Vec3,
    x: Vec3,
    y: Vec3,
    a: f32,
    b: f32,
    /// Position along the part, 0 at the start and 1 at the end.
    t: f32,
}

/// What a vertex looks like.
#[derive(Clone, Copy, Debug)]
struct Shade {
    color: Vec3,
    ao: f32,
    b0: usize,
    b1: usize,
    w1: f32,
    fur: f32,
}

fn rigid(color: Vec3, ao: f32, b: usize, fur: f32) -> Shade {
    Shade {
        color,
        ao,
        b0: b,
        b1: b,
        w1: 0.0,
        fur,
    }
}

/// Where a vertex sits on its ring: position, the part parameter and the ring angle.
#[derive(Clone, Copy, Debug)]
struct Spot {
    p: Vec3,
    t: f32,
    cos: f32,
    sin: f32,
}

fn catmull(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    0.5 * (2.0 * p1
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t * t
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t * t * t)
}

/// Catmull-Rom resampling of the stations, `per` samples per span.
fn spline(stations: &[St], per: usize) -> Vec<St> {
    let n = stations.len();
    if n < 2 {
        return stations.to_vec();
    }
    let at = |i: isize| stations[i.clamp(0, n as isize - 1) as usize];
    let mut out = Vec::with_capacity((n - 1) * per + 1);
    for i in 0..n - 1 {
        let (p0, p1, p2, p3) = (
            at(i as isize - 1),
            at(i as isize),
            at(i as isize + 1),
            at(i as isize + 2),
        );
        for k in 0..per {
            let t = k as f32 / per as f32;
            let v = |f: fn(&St) -> f32| catmull(f(&p0), f(&p1), f(&p2), f(&p3), t);
            out.push(St {
                c: Vec3::new(v(|s| s.c.x), v(|s| s.c.y), v(|s| s.c.z)),
                a: v(|s| s.a).max(1.0e-4),
                b: v(|s| s.b).max(1.0e-4),
            });
        }
    }
    out.push(stations[n - 1]);
    out
}

/// Rings along the stations: the tangent from neighbouring centres, `x` the reference `side`
/// made perpendicular to it and `y = tangent x x`.
fn frames(stations: &[St], side: Vec3) -> Vec<Ring> {
    let n = stations.len();
    (0..n)
        .map(|i| {
            let prev = stations[i.saturating_sub(1)].c;
            let next = stations[(i + 1).min(n - 1)].c;
            let t = (next - prev).normalize_or(Vec3::Z);
            let x = (side - t * side.dot(t)).normalize_or(t.any_orthonormal_vector());
            let y = t.cross(x);
            Ring {
                c: stations[i].c,
                x,
                y,
                a: stations[i].a,
                b: stations[i].b,
                t: i as f32 / (n - 1).max(1) as f32,
            }
        })
        .collect()
}

/// Adds rounded caps: three shrinking rings at each end (an elliptical profile `len` long) and
/// returns the rings with the two pole positions.
fn capped(rings: Vec<Ring>, start_len: f32, end_len: f32) -> (Vec<Ring>, Vec3, Vec3) {
    let first = rings[0];
    let last = rings[rings.len() - 1];
    let dir = |r: &Ring| r.x.cross(r.y);
    let cap = |r: &Ring, out: Vec3, len: f32, t: f32| -> Vec<Ring> {
        (1..=3)
            .map(|k| {
                let ang = k as f32 * std::f32::consts::FRAC_PI_8;
                Ring {
                    c: r.c + out * (len * ang.sin()),
                    a: r.a * ang.cos(),
                    b: r.b * ang.cos(),
                    t,
                    ..*r
                }
            })
            .collect()
    };
    let mut out: Vec<Ring> = cap(&first, -dir(&first), start_len, 0.0)
        .into_iter()
        .rev()
        .collect();
    out.extend(rings);
    out.extend(cap(&last, dir(&last), end_len, 1.0));
    (
        out,
        first.c - dir(&first) * start_len,
        last.c + dir(&last) * end_len,
    )
}

/// Collects the parts of one mesh.
#[derive(Default)]
struct Builder {
    mesh: FaunaMesh,
}

impl Builder {
    /// One closed part: the rings (each `segs` vertices) between two poles. `cup` pushes the
    /// `+y` face in (ears); `shade` colours and skins each vertex.
    fn tube(
        &mut self,
        rings: &[Ring],
        poles: (Vec3, Vec3),
        segs: usize,
        cup: f32,
        mut shade: impl FnMut(Spot) -> Shade,
    ) {
        let v0 = self.mesh.vertices.len() as u32;
        let i0 = self.mesh.indices.len() as u32;
        let mut push = |p: Vec3, spot: Spot| {
            let s = shade(Spot { p, ..spot });
            self.mesh.vertices.push(FaunaVertex {
                pos: p.to_array(),
                normal: [0.0; 3],
                color: [s.color.x, s.color.y, s.color.z, s.ao],
                skin: pack_skin(s.b0, s.b1, s.w1, s.fur),
            });
        };
        push(
            poles.0,
            Spot {
                p: poles.0,
                t: 0.0,
                cos: 0.0,
                sin: 0.0,
            },
        );
        for r in rings {
            for k in 0..segs {
                let ang = std::f32::consts::TAU * k as f32 / segs as f32;
                let (sin, cos) = ang.sin_cos();
                let dent = cup * r.a * (1.0 - cos * cos) * sin.max(0.0);
                let p = r.c + r.x * (r.a * cos) + r.y * (r.b * sin - dent);
                push(
                    p,
                    Spot {
                        p,
                        t: r.t,
                        cos,
                        sin,
                    },
                );
            }
        }
        push(
            poles.1,
            Spot {
                p: poles.1,
                t: 1.0,
                cos: 0.0,
                sin: 0.0,
            },
        );
        let segs32 = segs as u32;
        let ring = |r: u32, k: u32| v0 + 1 + r * segs32 + k % segs32;
        let last_pole = v0 + 1 + rings.len() as u32 * segs32;
        let idx = &mut self.mesh.indices;
        for k in 0..segs32 {
            idx.extend_from_slice(&[v0, ring(0, k + 1), ring(0, k)]);
        }
        for r in 0..rings.len() as u32 - 1 {
            for k in 0..segs32 {
                let (a, b, c, d) = (
                    ring(r, k),
                    ring(r, k + 1),
                    ring(r + 1, k),
                    ring(r + 1, k + 1),
                );
                idx.extend_from_slice(&[a, b, d, a, d, c]);
            }
        }
        let lr = rings.len() as u32 - 1;
        for k in 0..segs32 {
            idx.extend_from_slice(&[last_pole, ring(lr, k), ring(lr, k + 1)]);
        }
        let i1 = self.mesh.indices.len() as u32;
        self.finish_part(v0, i0, i1);
    }

    /// Fixes the winding of the part from its signed volume and averages its face normals.
    fn finish_part(&mut self, v0: u32, i0: u32, i1: u32) {
        let m = &mut self.mesh;
        let pos = |i: u32| Vec3::from(m.vertices[i as usize].pos);
        let tris = &m.indices[i0 as usize..i1 as usize];
        let volume: f32 = tris
            .chunks_exact(3)
            .map(|t| pos(t[0]).dot(pos(t[1]).cross(pos(t[2]))))
            .sum();
        if volume < 0.0 {
            for t in m.indices[i0 as usize..i1 as usize].chunks_exact_mut(3) {
                t.swap(1, 2);
            }
        }
        let mut acc = vec![Vec3::ZERO; m.vertices.len() - v0 as usize];
        for t in m.indices[i0 as usize..i1 as usize].chunks_exact(3) {
            let (a, b, c) = (
                Vec3::from(m.vertices[t[0] as usize].pos),
                Vec3::from(m.vertices[t[1] as usize].pos),
                Vec3::from(m.vertices[t[2] as usize].pos),
            );
            let n = (b - a).cross(c - a);
            for &i in t {
                acc[(i - v0) as usize] += n;
            }
        }
        for (v, n) in m.vertices[v0 as usize..].iter_mut().zip(acc) {
            v.normal = n.normalize_or(Vec3::Y).to_array();
        }
        m.parts.push((i0, i1));
    }

    /// A closed ellipsoid with semi-axes `r` along the columns of `axes` (the last one is the
    /// loft direction).
    fn ellipsoid(
        &mut self,
        c: Vec3,
        axes: Mat3,
        r: Vec3,
        rings: usize,
        segs: usize,
        shade: impl FnMut(Spot) -> Shade,
    ) {
        let list: Vec<Ring> = (1..rings)
            .map(|k| {
                let phi = std::f32::consts::PI * k as f32 / rings as f32;
                Ring {
                    c: c + axes.z_axis * (-r.z * phi.cos()),
                    x: axes.x_axis,
                    y: axes.y_axis,
                    a: r.x * phi.sin(),
                    b: r.y * phi.sin(),
                    t: k as f32 / rings as f32,
                }
            })
            .collect();
        self.tube(
            &list,
            (c - axes.z_axis * r.z, c + axes.z_axis * r.z),
            segs,
            0.0,
            shade,
        );
    }
}

fn lerp(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    a + (b - a) * t.clamp(0.0, 1.0)
}

/// Builds the mesh of `rig` at `detail`; `antlers` adds the antlers (when the species has any).
pub fn build_mesh(rig: &Rig, antlers: bool, detail: Detail) -> FaunaMesh {
    let mut bld = Builder::default();
    torso(&mut bld, rig, detail);
    neck(&mut bld, rig, detail);
    head(&mut bld, rig, detail);
    for s in [1.0, -1.0] {
        ear(&mut bld, rig, detail, s);
        eye(&mut bld, rig, detail, s);
    }
    tail(&mut bld, rig, detail);
    for leg in 0..4 {
        leg_tube(&mut bld, rig, detail, leg);
        foot(&mut bld, rig, detail, leg);
    }
    if antlers && rig.antler_len_m > 0.0 {
        for s in [1.0, -1.0] {
            antler(&mut bld, rig, detail, s);
        }
    }
    bld.mesh
}

fn torso(bld: &mut Builder, rig: &Rig, detail: Detail) {
    let (l, h, r, d) = (rig.length_m, rig.shoulder_m, rig.torso_r_m, rig.chest_d_m);
    let (yc, yrt, dr, yrc) = (rig.chest_y_m, rig.rump_top_m, rig.rump_d_m, rig.rump_y_m);
    let back = |frac: f32| yrt + (h - yrt) * frac;
    // (z, top, bottom, half width) from the buttocks to the point of the shoulder.
    let profile = [
        (-0.5 * l, yrt - 0.3 * dr, yrc - 0.4 * dr, 0.45 * r),
        (-0.42 * l, yrt - 0.05 * dr, yrc - 0.85 * dr, 0.84 * r),
        (-0.27 * l, yrt, yrc - 0.96 * dr, 0.95 * r),
        (-0.07 * l, back(0.45) - 0.025 * h, yc - 0.62 * d, 0.9 * r),
        (0.12 * l, back(0.85), yc - 0.92 * d, r),
        (0.3 * l, h, yc - d, 0.96 * r),
        (0.43 * l, h - 0.22 * d, yc - 0.86 * d, 0.8 * r),
        (0.51 * l, h - 0.55 * d, yc - 0.45 * d, 0.5 * r),
    ];
    let stations: Vec<St> = profile
        .iter()
        .map(|&(z, top, bot, a)| st(Vec3::new(0.0, 0.5 * (top + bot), z), a, 0.5 * (top - bot)))
        .collect();
    let rings = frames(&spline(&stations, detail.per(4)), Vec3::X);
    let (rings, p0, p1) = capped(rings, 0.07 * l, 0.06 * l);
    let tail_root = rig.joints[bone::TAIL];
    let sockets: Vec<(Vec3, f32)> = (0..4)
        .map(|i| (rig.joints[bone::UPPER + i], rig.leg_top_r_m[i]))
        .collect();
    let c = &rig.colors;
    bld.tube(&rings, (p0, p1), detail.segs(24), 0.0, |s| {
        let v = s.sin;
        let belly = ss(-0.05, -0.6, v);
        let mut col = lerp(c.coat, c.belly, belly) * (1.0 - 0.12 * ss(0.75, 1.0, v));
        if rig.rump_patch > 0.0 {
            let k = rig.rump_patch;
            let dist = (s.p - tail_root).length();
            let rear = ss(-0.25 * l, -0.4 * l, s.p.z);
            let w = ss(0.2 * l * k + 0.02 * l, 0.12 * l * k, dist) * rear;
            col = lerp(col, c.accent, w);
        }
        let mut ao = 1.0 - 0.2 * belly;
        for &(j, rad) in &sockets {
            let dxz = Vec3::new(s.p.x - j.x, 0.0, s.p.z - j.z).length();
            let low = ss(j.y + 0.3 * d, j.y - 0.2 * d, s.p.y);
            ao *= 1.0 - 0.35 * (-(dxz / (1.3 * rad)).powi(2)).exp() * low;
        }
        let w1 = ss(-0.2 * l, 0.15 * l, s.p.z);
        Shade {
            color: col,
            ao,
            b0: bone::PELVIS,
            b1: bone::CHEST,
            w1,
            fur: 1.0,
        }
    });
}

fn neck(bld: &mut Builder, rig: &Rig, detail: Detail) {
    let (r, d) = (rig.torso_r_m, rig.chest_d_m);
    let base = rig.joints[bone::NECK];
    let top = rig.joints[bone::HEAD];
    let dir = (top - base).normalize_or(Vec3::Z);
    let len = (top - base).length();
    let cr = rig.cranium_r_m;
    // The neck runs from inside the chest to inside the head.
    let a_top = (0.85 * cr).min(0.5 * r);
    let stations = [
        st(base - dir * (0.25 * d), 0.62 * r, 0.75 * d),
        st(base + dir * (0.2 * len), 0.52 * r, 0.62 * d),
        st(
            base + dir * (0.55 * len),
            (0.42 * r).max(a_top),
            (0.5 * d).max(1.1 * a_top),
        ),
        st(top, a_top, 1.1 * a_top),
        st(top + dir * (0.6 * cr), 0.8 * a_top, 0.9 * a_top),
    ];
    let rings = frames(&spline(&stations, detail.per(3)), Vec3::X);
    let (rings, p0, p1) = capped(rings, 0.4 * d, 0.5 * cr);
    let c = &rig.colors;
    let base_t = 0.25 * d / (len + 0.25 * d + 0.6 * cr);
    bld.tube(&rings, (p0, p1), detail.segs(18), 0.0, |s| {
        let throat = ss(-0.2, -0.75, s.sin);
        let col = lerp(c.coat, c.belly, throat) * (1.0 - 0.1 * ss(0.7, 1.0, s.sin));
        let along = (s.p - base).dot(dir) / len.max(1.0e-4);
        // Chest at the base, neck in the middle, head at the top.
        let (b0, b1, w1) = if along < 0.35 {
            (bone::CHEST, bone::NECK, ss(-base_t, 0.3, along))
        } else {
            (bone::NECK, bone::HEAD, ss(0.7, 1.0, along))
        };
        Shade {
            color: col,
            ao: 1.0 - 0.15 * throat,
            b0,
            b1,
            w1,
            fur: 1.0,
        }
    });
}

fn head(bld: &mut Builder, rig: &Rig, detail: Detail) {
    let (hl, cr, sr) = (rig.head_len_m, rig.cranium_r_m, rig.snout_r_m);
    let c0 = rig.joints[bone::HEAD];
    let (hd, up) = (rig.head_dir, rig.head_up);
    let at = |t: f32, drop: f32| c0 + hd * (t * hl) - up * (drop * cr);
    let muzzle = 0.5 * (cr + sr);
    let stations = [
        st(at(-0.2, 0.0), 0.62 * cr, 0.66 * cr),
        st(at(-0.04, 0.0), 0.95 * cr, cr),
        st(at(0.18, 0.08), 0.88 * cr, 0.92 * cr),
        st(
            at(0.42, 0.22),
            0.7 * muzzle + 0.1 * cr,
            0.78 * muzzle + 0.08 * cr,
        ),
        st(
            at(0.66, 0.3),
            0.55 * muzzle + 0.25 * sr,
            0.62 * muzzle + 0.2 * sr,
        ),
        st(at(0.84, 0.33), sr, 1.05 * sr),
    ];
    let rings = frames(&spline(&stations, detail.per(3)), Vec3::X);
    let (rings, p0, p1) = capped(rings, 0.5 * cr, 0.9 * sr);
    let c = &rig.colors;
    bld.tube(&rings, (p0, p1), detail.segs(18), 0.0, |s| {
        let jaw = ss(-0.25, -0.8, s.sin);
        let mut col = lerp(c.coat, c.belly, jaw);
        // A paler muzzle and the dark nose at the tip.
        let muzzle = ss(0.5, 0.75, s.t) * ss(0.4, -0.2, s.sin) * 0.35;
        col = lerp(col, c.belly, muzzle);
        let nose = ss(0.86, 0.97, s.t);
        col = lerp(col, c.extremity, nose);
        Shade {
            color: col,
            ao: 1.0 - 0.12 * jaw,
            b0: bone::HEAD,
            b1: bone::HEAD,
            w1: 0.0,
            fur: 1.0 - 0.7 * nose,
        }
    });
}

fn eye(bld: &mut Builder, rig: &Rig, detail: Detail, s: f32) {
    let cr = rig.cranium_r_m;
    let c =
        rig.joints[bone::HEAD] + rig.head_dir * (0.12 * rig.head_len_m) + rig.head_up * (0.2 * cr)
            - rig.head_up * (0.05 * cr)
            + Vec3::X * (s * 0.8 * cr);
    let er = rig.eye_r_m;
    let axes = Mat3::from_cols(rig.head_dir, rig.head_up, Vec3::X * s);
    let col = rig.colors.extremity * 0.25;
    bld.ellipsoid(
        c,
        axes,
        Vec3::new(er, er, 0.75 * er),
        detail.segs(6).min(6),
        detail.segs(8),
        |_| rigid(col, 1.0, bone::HEAD, 0.0),
    );
}

fn ear(bld: &mut Builder, rig: &Rig, detail: Detail, s: f32) {
    let (el, ew) = (rig.ear_len_m, rig.ear_w_m);
    let base = rig.ear_base(s);
    let (axis, width) = rig.ear_axes(s);
    let n = 6;
    let stations: Vec<St> = (0..=n)
        .map(|k| {
            let t = k as f32 / n as f32;
            // Leaf outline: narrow at the root, widest at a third, pointed at the tip.
            let w = 0.5 * ew * ((0.45 + 2.2 * t) * (1.0 - t).powf(0.8)).clamp(0.12, 1.0);
            st(base + axis * (t * el), w, 0.24 * w + 0.03 * ew)
        })
        .collect();
    let rings = frames(&spline(&stations, detail.per(2)), -width);
    let (rings, p0, p1) = capped(rings, 0.08 * el, 0.06 * el);
    let c = &rig.colors;
    let inner = lerp(c.belly, c.accent, 0.3);
    bld.tube(&rings, (p0, p1), detail.segs(10), 0.3, |sp| {
        let front = ss(0.2, 0.6, sp.sin);
        let rim = ss(0.7, 0.95, sp.t).max(ss(0.75, 0.98, sp.cos.abs()) * 0.6 * ss(0.3, 0.6, sp.t));
        let col = lerp(lerp(c.coat, inner, front), c.extremity, rim);
        rigid(
            col,
            1.0 - 0.35 * front * ss(0.9, 0.3, sp.t),
            bone::HEAD,
            1.0,
        )
    });
}

fn tail(bld: &mut Builder, rig: &Rig, detail: Detail) {
    let (tl, tr) = (rig.tail_len_m, rig.tail_r_m);
    let root = rig.joints[bone::TAIL];
    let n = 6;
    let mut p = root;
    let mut stations = Vec::with_capacity(n + 1);
    for k in 0..=n {
        let t = k as f32 / n as f32;
        let r = tr
            * (0.85 + 0.55 * (std::f32::consts::PI * t.powf(0.85)).sin())
            * (1.0 - 0.8 * t.powi(4));
        stations.push(st(p, r, 0.85 * r));
        let ang = rig.tail_pitch_rad + rig.tail_curl_rad * t;
        p += Vec3::new(0.0, ang.sin(), -ang.cos()) * (tl / n as f32);
    }
    let end_r = stations.last().map_or(tr, |e| e.a);
    let rings = frames(&spline(&stations, detail.per(2)), Vec3::X);
    let (rings, p0, p1) = capped(rings, 0.6 * tr, 1.2 * end_r);
    let c = &rig.colors;
    let acc = rig.tail_accent;
    bld.tube(&rings, (p0, p1), detail.segs(12), 0.0, |s| {
        // The tube runs backwards, so its ring `y` axis points to the underside.
        let under = ss(0.2, 0.75, s.sin);
        let share = if acc > 0.0 {
            ss(1.05 - acc, 0.95 - acc, 1.0 - s.t)
        } else {
            0.0
        };
        let mut col = lerp(c.coat, c.accent, under.max(share));
        col = lerp(col, c.extremity, (1.0 - acc) * ss(0.8, 0.95, s.t));
        let w1 = ss(0.3, 0.6, s.t);
        Shade {
            color: col,
            ao: 1.0 - 0.15 * under,
            b0: bone::TAIL,
            b1: bone::TAIL_TIP,
            w1,
            fur: 1.0,
        }
    });
}

fn leg_tube(bld: &mut Builder, rig: &Rig, detail: Detail, leg: usize) {
    let socket = rig.joints[bone::UPPER + leg];
    let (l1, l2) = (rig.leg_l1_m[leg], rig.leg_l2_m[leg]);
    let t = rig.leg_t_m;
    let d = rig.chest_d_m;
    let top = rig.leg_top_r_m[leg];
    let front = is_front(leg);
    let kr = if front { 0.6 * t } else { 0.7 * t };
    let fb = if front { 1.0 } else { 1.15 };
    // (depth below the socket, radius, front-to-back factor)
    let profile = [
        (-0.35 * d, 0.75 * top, 1.0),
        (-0.1 * d, top, fb),
        (0.35 * l1, if front { 0.8 } else { 0.72 } * top, fb),
        (0.75 * l1, kr + 0.3 * (top - kr), 1.05),
        (l1, kr, 1.1),
        (l1 + 0.2 * l2, 0.52 * t, 1.0),
        (l1 + 0.8 * l2, 0.46 * t, 1.0),
        (l1 + l2, 0.56 * t, 1.05),
    ];
    let stations: Vec<St> = profile
        .iter()
        .map(|&(y, rad, k)| st(socket - Vec3::Y * y, 0.85 * rad, k * rad))
        .collect();
    let rings = frames(&spline(&stations, detail.per(3)), Vec3::X);
    let (rings, p0, p1) = capped(rings, 0.4 * top, 0.5 * rig.ankle_m[leg]);
    let c = &rig.colors;
    let sd = side(leg);
    let below_body = rig.socket_below_body_m[leg];
    bld.tube(&rings, (p0, p1), detail.segs(12), 0.0, |s| {
        let depth = socket.y - s.p.y;
        let inner = ss(-0.2, -0.75, s.cos * sd);
        let lower = ss(l1 - kr, l1 + 0.3 * l2, depth);
        let mut col = lerp(c.coat, c.belly, inner.max(0.15 * lower));
        col = lerp(col, c.extremity, 0.5 * ss(l1 + 0.75 * l2, l1 + l2, depth));
        let ao = (0.72 + 0.28 * ss(below_body - 0.1 * d, below_body + 0.6 * d, depth))
            * (1.0 - 0.15 * inner);
        let (b0, b1, w1) = if depth < l1 + 0.5 * l2 {
            (
                bone::UPPER + leg,
                bone::LOWER + leg,
                ss(l1 - kr, l1 + kr, depth),
            )
        } else {
            (
                bone::LOWER + leg,
                bone::FOOT + leg,
                0.5 * ss(l1 + 0.9 * l2, l1 + l2 + 0.5 * rig.ankle_m[leg], depth),
            )
        };
        Shade {
            color: col,
            ao,
            b0,
            b1,
            w1,
            fur: 1.0,
        }
    });
}

fn foot(bld: &mut Builder, rig: &Rig, detail: Detail, leg: usize) {
    let ankle = rig.joints[bone::FOOT + leg];
    let (af, fl, t) = (rig.ankle_m[leg], rig.foot_len_m[leg], rig.leg_t_m);
    let c = ankle + Vec3::new(0.0, -0.5 * af, 0.3 * fl);
    let col = lerp(rig.colors.extremity, rig.colors.coat, 0.2);
    bld.ellipsoid(
        c,
        Mat3::IDENTITY,
        Vec3::new(0.55 * t, 0.62 * af, 0.5 * fl),
        detail.segs(8),
        detail.segs(10),
        |s| {
            let top = ss(0.0, 0.6 * af, s.p.y - c.y);
            rigid(
                col * (0.9 + 0.1 * top),
                0.85 + 0.15 * top,
                bone::FOOT + leg,
                0.35,
            )
        },
    );
}

fn antler(bld: &mut Builder, rig: &Rig, detail: Detail, s: f32) {
    let al = rig.antler_len_m;
    let base = rig.antler_base(s);
    let up = Vec3::Y;
    let out = Vec3::X * s;
    let back = Vec3::NEG_Z;
    // Main beam: up, out and back, then sweeping forward at the top.
    let beam = |t: f32| {
        base + (up * (0.85 * t) + out * (0.35 * t) + back * (0.45 * t - 0.55 * t * t)) * al
    };
    let c = &rig.colors;
    let bone_col = lerp(c.coat * 0.75, c.belly, 0.35);
    let tip_col = lerp(c.belly, c.accent, 0.5);
    let r0 = 0.055 * al;
    let mut piece = |pts: Vec<(Vec3, f32)>| {
        let stations: Vec<St> = pts.iter().map(|&(p, r)| st(p, r, r)).collect();
        let rings = frames(&spline(&stations, detail.per(2)), out);
        let r_end = pts.last().map_or(r0, |p| p.1);
        let (rings, p0, p1) = capped(rings, 0.5 * r0, 1.5 * r_end);
        bld.tube(&rings, (p0, p1), detail.segs(8).min(8), 0.0, |sp| {
            rigid(
                lerp(bone_col, tip_col, ss(0.6, 1.0, sp.t)),
                1.0,
                bone::HEAD,
                0.25,
            )
        });
    };
    piece(
        (0..=6)
            .map(|k| {
                let t = k as f32 / 6.0;
                (beam(t), r0 * (1.0 - 0.65 * t))
            })
            .collect(),
    );
    // Tines: brow tine forward and low, a middle tine and a fork at the top.
    for (at, len, dir) in [
        (0.2, 0.38, Vec3::new(0.15 * s, 0.35, 1.0)),
        (0.55, 0.32, Vec3::new(0.1 * s, 0.6, 0.8)),
        (0.88, 0.25, Vec3::new(0.25 * s, 0.9, -0.3)),
    ] {
        let from = beam(at) - (beam(at) - beam(at - 0.05)).normalize_or(up) * (0.3 * r0);
        let dir = dir.normalize();
        let r = r0 * (1.0 - 0.65 * at) * 0.75;
        piece(
            (0..=3)
                .map(|k| {
                    let t = k as f32 / 3.0;
                    let bend = up * (0.15 * t * t * len * al);
                    (from + dir * (t * len * al) + bend, r * (1.0 - 0.7 * t))
                })
                .collect(),
        );
    }
}
