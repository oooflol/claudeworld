//! Placed machines and their pipes (R10 Stage 1): a recognisable shape for every machine role,
//! built from turned profiles and boxes at the size and in the colour of its definition. A
//! machine is drawn as one more [`MicroDeviceInstance`] in metres, so it has the devices'
//! lighting, shadows, culling and glow; its fire bed is glow slot 0 ([`EMBERS`]).

use super::{GLOW_SLOTS, MicroDeviceMesh, MicroDeviceVertex, mix_hash, srgb_to_linear};
use cw_core::glam::{DVec3, Vec3};
use cw_core::ids::MaterialId;
use cw_data::MachineRole;
use std::f32::consts::TAU;

/// What the glow slot of a fire bed is called in [`super::MaterialGlow::material`] (embers are no
/// single material).
pub const EMBERS: MaterialId = MaterialId::AIR;
/// Sides of a turned part.
const SIDES: usize = 20;
/// Machines stand on a footing that goes this deep into uneven ground, m.
pub const FOOTING_M: f32 = 0.6;
/// Outer radius of a drawn pipe, m.
const PIPE_RADIUS_M: f32 = 0.045;
/// Pipes run this far above the higher of the machines they join, m.
const PIPE_CLEARANCE_M: f64 = 0.22;
/// Machines of this mean edge have fittings of the sizes given in the code; those of larger ones
/// grow along (see [`fittings`]), m.
const FITTED_EDGE_M: f32 = 0.4;

/// How a machine definition looks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MachineLook {
    /// What it is for: this gives the shape.
    pub role: MachineRole,
    /// Size of its box, m.
    pub size_m: Vec3,
    /// Colour of its body.
    pub color_srgb: [u8; 3],
}

/// Surface of one part.
#[derive(Clone, Copy)]
struct Skin {
    color: Vec3,
    rough: f32,
    metal: bool,
    glows: bool,
}

/// Scale of the bands, frames, stacks and gauges of a machine of size `size_m`.
pub fn fittings(size_m: Vec3) -> f32 {
    (size_m.element_product().cbrt() / FITTED_EDGE_M).max(1.0)
}

/// Top of the drawn machine above its base, m (its chimney or throat, where smoke leaves).
pub fn top_m(role: MachineRole, size_m: Vec3) -> f32 {
    size_m.y
        * match role {
            MachineRole::Kiln => 1.35,
            MachineRole::Furnace => 1.6,
            MachineRole::Boiler => 2.1,
            MachineRole::Turbine | MachineRole::Tank => 1.15,
            MachineRole::Crusher => 1.3,
            MachineRole::Electrolyzer => 1.5,
            MachineRole::Pipe => 1.0,
        }
}

/// Where the smoke or steam of a machine leaves it, m from the centre of its base.
pub fn outlet_m(role: MachineRole, size_m: Vec3) -> Vec3 {
    let (x, z) = match role {
        MachineRole::Boiler => (0.0, -0.36 * size_m.z),
        MachineRole::Turbine => (0.38 * size_m.x, -0.3 * size_m.z),
        _ => (0.0, 0.0),
    };
    Vec3::new(x, top_m(role, size_m), z)
}

/// Where its fire is, m from the centre of its base: just behind the embers in the mouth, which
/// hide the flame the renderer draws at every light.
pub fn mouth_m(size_m: Vec3) -> Vec3 {
    Vec3::new(0.0, 0.3 * size_m.y, 0.5 * size_m.z - 0.1 * fittings(size_m))
}

/// Where a pipe joins a machine, m from the centre of its base.
fn port_m(role: MachineRole, size_m: Vec3) -> Vec3 {
    match role {
        MachineRole::Boiler => Vec3::new(0.0, 1.22 * size_m.y, 0.12 * size_m.z),
        MachineRole::Turbine => Vec3::new(-0.2 * size_m.x, 0.95 * size_m.y, 0.0),
        MachineRole::Electrolyzer => Vec3::new(0.0, size_m.y, 0.0),
        _ => Vec3::new(0.0, 0.98 * size_m.y, 0.0),
    }
}

/// The parts put together so far.
#[derive(Default)]
struct Builder {
    vertices: Vec<MicroDeviceVertex>,
    indices: Vec<u32>,
}

impl Builder {
    fn vertex(&mut self, at: Vec3, normal: Vec3, skin: Skin) -> u32 {
        let slot = if skin.glows { 0.0 } else { GLOW_SLOTS as f32 };
        self.vertices.push(MicroDeviceVertex {
            pos: at.to_array(),
            normal: normal.to_array(),
            color_rough: skin.color.extend(skin.rough).to_array(),
            metal_slot: [f32::from(u8::from(skin.metal)), slot],
        });
        self.vertices.len() as u32 - 1
    }

    /// A box of half size `half` around `centre`.
    fn block(&mut self, centre: Vec3, half: Vec3, skin: Skin) {
        for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
            for n in [axis, -axis] {
                let u = Vec3::new(n.y.abs() + n.z.abs(), n.x.abs(), 0.0);
                let v = n.cross(u);
                let corners = [-u - v, u - v, u + v, v - u];
                let q = corners.map(|c| self.vertex(centre + (n + c) * half, n, skin));
                self.indices.extend([q[0], q[1], q[2], q[0], q[2], q[3]]);
            }
        }
    }

    /// A profile of (radius, height) points turned about the line from `foot` along `axis`; the
    /// edges between its pieces stay sharp.
    fn turned(&mut self, foot: Vec3, axis: Vec3, profile: &[(f32, f32)], skin: Skin) {
        let u = axis.any_orthonormal_vector();
        let v = axis.cross(u);
        for pair in profile.windows(2) {
            let [(r0, h0), (r1, h1)] = [pair[0], pair[1]];
            let slope = Vec3::new(h1 - h0, r0 - r1, 0.0).normalize_or(Vec3::Y);
            let ring: Vec<[u32; 2]> = (0..=SIDES)
                .map(|k| {
                    let (s, c) = (TAU * k as f32 / SIDES as f32).sin_cos();
                    let out = u * c + v * s;
                    let n = out * slope.x + axis * slope.y;
                    [(r0, h0), (r1, h1)]
                        .map(|(r, h)| self.vertex(foot + out * r + axis * h, n, skin))
                })
                .collect();
            for w in ring.windows(2) {
                let ([a, c], [b, d]) = (w[0], w[1]);
                self.indices.extend([a, b, c, b, d, c]);
            }
        }
    }

    /// A closed cylinder from `a` to `b`.
    fn rod(&mut self, a: Vec3, b: Vec3, radius: f32, skin: Skin) {
        let length = (b - a).length();
        if length > 1.0e-5 {
            let profile = [(0.0, 0.0), (radius, 0.0), (radius, length), (0.0, length)];
            self.turned(a, (b - a) / length, &profile, skin);
        }
    }

    fn mesh(self, seed: u64) -> MicroDeviceMesh {
        let mut key = mix_hash(0xcbf2_9ce4_8422_2325, seed);
        for v in &self.vertices {
            for x in v.pos.iter().chain(&v.color_rough) {
                key = mix_hash(key, u64::from(x.to_bits()));
            }
        }
        let radius = |v: &MicroDeviceVertex| Vec3::from_array(v.pos).length();
        MicroDeviceMesh {
            key,
            radius: self.vertices.iter().map(radius).fold(0.0, f32::max),
            vertices: self.vertices,
            indices: self.indices,
            slot_materials: vec![EMBERS],
            slot_centroids: vec![[0.0; 3]],
        }
    }
}

/// The skins a machine is made of.
struct Skins {
    /// Scale of the fittings.
    k: f32,
    body: Skin,
    /// Bands, frames and footings: the body colour, darker.
    trim: Skin,
    steel: Skin,
    soot: Skin,
    embers: Skin,
}

impl Skins {
    fn of(look: &MachineLook) -> Self {
        let color = Vec3::from_array(look.color_srgb.map(srgb_to_linear));
        // What holds pressure or moves is metal, a furnace is clay.
        let metal = !matches!(look.role, MachineRole::Kiln | MachineRole::Furnace);
        let skin = |color: Vec3, rough: f32, metal: bool| Skin {
            color,
            rough,
            metal,
            glows: false,
        };
        let soot = skin(Vec3::splat(0.02), 0.95, false);
        Self {
            k: fittings(look.size_m),
            body: skin(color, if metal { 0.42 } else { 0.9 }, metal),
            trim: skin(color * 0.5, if metal { 0.5 } else { 0.95 }, metal),
            steel: skin(Vec3::new(0.35, 0.36, 0.38), 0.35, true),
            soot,
            embers: Skin {
                glows: true,
                ..soot
            },
        }
    }
}

/// The shape of a machine, in metres from the centre of its base.
pub fn machine_mesh(look: &MachineLook) -> MicroDeviceMesh {
    let mut b = Builder::default();
    let s = Skins::of(look);
    let k = s.k;
    let size = look.size_m.max(Vec3::splat(0.05));
    let top = top_m(look.role, size);
    let at = |x: f32, y: f32, z: f32| Vec3::new(x, y, z) * size;
    let r = 0.5 * size.x.min(size.z);
    if look.role != MachineRole::Pipe {
        let deep = 0.5 * (FOOTING_M + 0.06 * size.y);
        let half = Vec3::new(0.5 * size.x, deep, 0.5 * size.z);
        b.block(Vec3::Y * (deep - FOOTING_M), half, s.trim);
    }
    match look.role {
        MachineRole::Kiln => {
            // A beehive of clay with a collar around the smoke hole.
            let dome: Vec<(f32, f32)> = (0..=7)
                .map(|i| {
                    let a = i as f32 / 7.0 * 1.25;
                    (r * 0.94 * a.cos(), size.y * (0.25 + a.sin()) * 0.95)
                })
                .collect();
            b.turned(Vec3::ZERO, Vec3::Y, &[(r * 0.94, 0.0), dome[0]], s.body);
            b.turned(Vec3::ZERO, Vec3::Y, &dome, s.body);
            throat(&mut b, &s, r * 0.32, 1.05 * size.y, top, false);
            mouth(&mut b, &s, size, 0.24, 0.42);
        }
        MachineRole::Furnace => {
            // A tapering shaft with clay bands, blast pipes at the sides, embers in its throat.
            let shaft = [(r * 0.96, 0.0), (r * 0.9, 0.35 * size.y), (r * 0.6, top)];
            b.turned(Vec3::ZERO, Vec3::Y, &shaft, s.body);
            for h in [0.55f32, 0.95, 1.3] {
                let wide = r * (0.96 - 0.215 * h) + 0.012 * k;
                let y = h * size.y;
                let band = [
                    (wide - 0.03 * k, y),
                    (wide, y + 0.006 * k),
                    (wide, y + 0.03 * k),
                    (wide - 0.03 * k, y + 0.036 * k),
                ];
                b.turned(Vec3::ZERO, Vec3::Y, &band, s.trim);
            }
            throat(&mut b, &s, r * 0.6, top - 0.03 * k, top, true);
            mouth(&mut b, &s, size, 0.2, 0.45);
            for side in [-1.0f32, 1.0] {
                let nozzle = at(0.36 * side, 0.24, 0.0);
                let out = Vec3::new(side, 0.35, 0.0).normalize();
                b.rod(nozzle, nozzle + out * 0.16 * size.x, 0.035 * k, s.trim);
                let end = nozzle + out * 0.16 * size.x;
                b.rod(end, end + out * 0.004 * k, 0.022 * k, s.embers);
            }
        }
        MachineRole::Boiler => {
            // A drum lying on its brick firebox, a steam dome and a chimney behind.
            let brick = Skin {
                color: Vec3::new(0.21, 0.085, 0.05),
                rough: 0.9,
                metal: false,
                glows: false,
            };
            b.block(at(0.0, 0.24, 0.0), at(0.46, 0.24, 0.47), brick);
            let drum = 0.42 * size.x;
            let centre = Vec3::new(0.0, 0.48 * size.y + 0.6 * drum, -0.5 * size.z);
            let l = size.z;
            let ends = [
                (0.0, 0.0),
                (0.6 * drum, 0.015 * k),
                (drum, 0.06 * k),
                (drum, l - 0.06 * k),
                (0.6 * drum, l - 0.015 * k),
                (0.0, l),
            ];
            b.turned(centre, Vec3::Z, &ends, s.body);
            for z in [0.18f32, 0.5, 0.82] {
                let z = z * l;
                let hoop = [
                    (drum, z - 0.014 * k),
                    (drum + 0.01 * k, z - 0.012 * k),
                    (drum + 0.01 * k, z + 0.012 * k),
                    (drum, z + 0.014 * k),
                ];
                b.turned(centre, Vec3::Z, &hoop, s.trim);
            }
            let port = port_m(look.role, size);
            let dome = [
                (0.3 * drum, 0.0),
                (0.3 * drum, port.y - 0.05 * k),
                (0.2 * drum, port.y - 0.01 * k),
                (0.0, port.y),
            ];
            b.turned(port.with_y(0.0), Vec3::Y, &dome, s.steel);
            // The pressure gauge.
            let gauge = centre + Vec3::new(0.0, 0.35 * drum, l);
            b.rod(gauge, gauge + Vec3::Z * 0.02 * k, 0.045 * k, s.steel);
            b.rod(
                gauge,
                gauge + Vec3::Z * 0.022 * k,
                0.036 * k,
                Skin {
                    color: Vec3::splat(0.75),
                    ..s.soot
                },
            );
            let stack = outlet_m(look.role, size);
            b.rod(
                stack.with_y(0.3 * size.y),
                stack.with_y(top - 0.03 * k),
                0.045 * k,
                s.trim,
            );
            throat_at(&mut b, &s, stack, 0.055 * k, top - 0.05 * k, top, false);
            mouth(&mut b, &s, size, 0.26, 0.34);
        }
        MachineRole::Turbine => {
            // A stepped casing on a bed plate, a generator behind the coupling, an exhaust.
            let axle = 0.52 * size.y;
            b.block(at(0.0, 0.1, 0.0), at(0.5, 0.06, 0.4), s.trim);
            for x in [-0.3f32, 0.3] {
                b.block(at(x, 0.24, 0.0), at(0.05, 0.14, 0.24), s.trim);
            }
            let casing = [
                (0.0, 0.0),
                (0.2, 0.0),
                (0.2, 0.05),
                (0.27, 0.06),
                (0.36, 0.24),
                (0.4, 0.4),
                (0.44, 0.41),
                (0.44, 0.45),
                (0.3, 0.46),
                (0.3, 0.5),
                (0.0, 0.5),
            ];
            let casing = casing.map(|(a, h)| (a * size.y, h * size.x));
            let left = Vec3::new(-0.48 * size.x, axle, 0.0);
            b.turned(left, Vec3::X, &casing, s.body);
            b.rod(left, Vec3::new(0.48 * size.x, axle, 0.0), 0.02 * k, s.steel);
            let generator = Vec3::new(0.12 * size.x, axle, 0.0);
            b.rod(
                generator,
                generator + Vec3::X * 0.32 * size.x,
                0.27 * size.y,
                s.steel,
            );
            for x in [0.2f32, 0.28, 0.36] {
                let fin = Vec3::new(x * size.x, axle, 0.0);
                b.rod(fin, fin + Vec3::X * 0.012 * k, 0.3 * size.y, s.trim);
            }
            // The box the wires come out of.
            b.block(at(0.3, 0.88, 0.0), at(0.07, 0.14, 0.09), s.trim);
            let inlet = port_m(look.role, size);
            b.rod(inlet.with_y(axle), inlet, 0.03 * k, s.steel);
            let exhaust = outlet_m(look.role, size);
            b.rod(exhaust.with_y(0.1 * size.y), exhaust, 0.022 * k, s.trim);
        }
        MachineRole::Electrolyzer => {
            // A stack of cells between end plates, the two gas vessels above it.
            for i in 0..9 {
                let x = -0.36 + 0.09 * i as f32;
                let skin = if i % 2 == 0 { s.body } else { s.steel };
                b.block(at(x, 0.46, 0.0), at(0.03, 0.34, 0.36), skin);
            }
            for x in [-0.45f32, 0.45] {
                b.block(at(x, 0.48, 0.0), at(0.04, 0.42, 0.44), s.trim);
            }
            for z in [-0.22f32, 0.22] {
                let y = 1.05 * size.y;
                let a = Vec3::new(-0.34 * size.x, y, z * size.z);
                let l = 0.68 * size.x;
                let vessel = [
                    (0.0, 0.0),
                    (0.045 * k, 0.02 * k),
                    (0.045 * k, l - 0.02 * k),
                    (0.0, l),
                ];
                b.turned(a, Vec3::X, &vessel, s.steel);
                b.rod(
                    a + Vec3::X * 0.5 * l,
                    Vec3::new(0.0, top, z * size.z),
                    0.012 * k,
                    s.trim,
                );
            }
        }
        MachineRole::Crusher => {
            // A hopper over the jaws and a flywheel at the side.
            b.block(at(0.0, 0.42, 0.0), at(0.3, 0.38, 0.4), s.body);
            let (low, high) = (0.8 * size.y, top);
            let hopper = [
                (0.55 * r, low),
                (0.98 * r, high),
                (0.88 * r, high),
                (0.45 * r, low + 0.02 * k),
                (0.0, low + 0.02 * k),
            ];
            b.turned(Vec3::ZERO, Vec3::Y, &hopper, s.trim);
            for side in [-1.0f32, 1.0] {
                let hub = at(0.32 * side, 0.45, 0.0);
                let wheel = 0.42 * size.y;
                let rim = [
                    (0.0, 0.01 * k),
                    (0.8 * wheel, 0.01 * k),
                    (0.8 * wheel, 0.0),
                    (wheel, 0.0),
                    (wheel, 0.045 * k),
                    (0.8 * wheel, 0.045 * k),
                    (0.8 * wheel, 0.035 * k),
                    (0.0, 0.035 * k),
                ];
                b.turned(hub, Vec3::X * side, &rim, s.steel);
            }
        }
        MachineRole::Tank => {
            // An upright bottle with domed ends, hoops and a valve.
            let (low, high) = (0.12 * size.y, 1.02 * size.y);
            let c = 0.35 * r;
            let bottle = [
                (0.0, low),
                (0.6 * r, low + 0.25 * c),
                (0.9 * r, low + c),
                (0.9 * r, high - c),
                (0.6 * r, high - 0.25 * c),
                (0.0, high),
            ];
            b.turned(Vec3::ZERO, Vec3::Y, &bottle, s.body);
            for h in [0.35f32, 0.78] {
                let y = h * size.y;
                let hoop = [
                    (0.9 * r, y),
                    (0.94 * r, y + 0.003 * k),
                    (0.94 * r, y + 0.017 * k),
                    (0.9 * r, y + 0.02 * k),
                ];
                b.turned(Vec3::ZERO, Vec3::Y, &hoop, s.trim);
            }
            b.rod(Vec3::Y * high, Vec3::Y * top, 0.018 * k, s.steel);
        }
        MachineRole::Pipe => {
            let (h, w) = (size.y, 0.3 * size.x);
            let flanged = [
                (0.0, 0.0),
                (1.5 * w, 0.0),
                (1.5 * w, 0.15 * h),
                (w, 0.15 * h),
                (w, 0.85 * h),
                (1.5 * w, 0.85 * h),
                (1.5 * w, h),
                (0.7 * w, h),
            ];
            b.turned(Vec3::ZERO, Vec3::Y, &flanged, s.body);
        }
    }
    b.mesh(1 + look.role as u64)
}

/// The open top of a shaft around the middle of a machine.
fn throat(b: &mut Builder, s: &Skins, radius: f32, low: f32, top: f32, glows: bool) {
    throat_at(b, s, Vec3::ZERO, radius, low, top, glows);
}

/// A collar from height `low` to `top` with a dark or glowing hole in it.
fn throat_at(b: &mut Builder, s: &Skins, at: Vec3, radius: f32, low: f32, top: f32, glows: bool) {
    let hole = 0.78 * radius;
    let deep = top - 0.4 * (top - low).max(0.03 * s.k);
    let foot = at.with_y(0.0);
    let collar = [
        (radius * 0.96, low),
        (radius * 1.06, top),
        (hole, top),
        (hole, deep),
    ];
    b.turned(foot, Vec3::Y, &collar, s.trim);
    let bed = if glows { s.embers } else { s.soot };
    b.turned(foot, Vec3::Y, &[(hole, deep), (0.0, deep)], bed);
}

/// The fire mouth in front: a framed opening (`half_x` and `height` as shares of the size) with
/// the embers behind it.
fn mouth(b: &mut Builder, s: &Skins, size: Vec3, half_x: f32, height: f32) {
    let (w, h) = (half_x * size.x, height * size.y);
    let front = 0.5 * size.z + 0.01 * s.k;
    let foot = 0.07 * size.y;
    let t = 0.03 * s.k;
    // The porch reaches back into the body.
    let deep = 0.16 * size.z;
    let mid = |x: f32, y: f32| Vec3::new(x, y, front - deep);
    for x in [-w, w] {
        b.block(mid(x, foot + 0.5 * h), Vec3::new(t, 0.5 * h, deep), s.trim);
    }
    b.block(
        mid(0.0, foot + h),
        Vec3::new(w + 1.4 * t, t, deep + 0.012 * s.k),
        s.trim,
    );
    b.block(
        mid(0.0, foot),
        Vec3::new(w + t, 0.012 * s.k, deep + 0.03 * s.k),
        s.trim,
    );
    let bed = Vec3::new(w - 0.5 * t, 0.5 * h - 0.5 * t, 0.01 * s.k);
    b.block(
        Vec3::new(0.0, foot + 0.5 * h, front - 0.05 * s.k),
        bed,
        s.embers,
    );
    // Bars of the grate before them.
    for i in -1..=1 {
        let x = i as f32 * 0.5 * w;
        let foot = Vec3::new(x, foot, front - 0.03 * s.k);
        b.rod(foot, foot + Vec3::Y * h, 0.007 * s.k, s.soot);
    }
}

/// One end of a pipe: the machine, and the centre of its base in world metres.
pub type PipeEnd = (MachineRole, Vec3, DVec3);

/// The pipe between two machines, in metres from the base of the first: up from its port, across
/// above both and down to the other.
pub fn pipe_mesh(from: PipeEnd, to: PipeEnd) -> MicroDeviceMesh {
    let ends = [from, to].map(|(role, size, base)| base + port_m(role, size).as_dvec3());
    let over = ends[0].y.max(ends[1].y) + PIPE_CLEARANCE_M;
    let path = [ends[0], ends[0].with_y(over), ends[1].with_y(over), ends[1]]
        .map(|p| (p - from.2).as_vec3());
    let steel = Skin {
        color: Vec3::new(0.32, 0.3, 0.28),
        rough: 0.4,
        metal: true,
        glows: false,
    };
    let mut b = Builder::default();
    for (a, c) in path.iter().zip(&path[1..]) {
        b.rod(*a, *c, PIPE_RADIUS_M, steel);
    }
    let ball: Vec<(f32, f32)> = (0..=6)
        .map(|i| (std::f32::consts::PI * i as f32 / 6.0).sin_cos())
        .map(|(s, c)| (1.3 * PIPE_RADIUS_M * s, -1.3 * PIPE_RADIUS_M * c))
        .collect();
    for p in &path[1..3] {
        b.turned(*p, Vec3::Y, &ball, steel);
    }
    for p in [path[0], path[3]] {
        b.rod(p, p + Vec3::Y * 0.02, 1.9 * PIPE_RADIUS_M, steel);
    }
    b.mesh(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROLES: [MachineRole; 8] = [
        MachineRole::Kiln,
        MachineRole::Furnace,
        MachineRole::Boiler,
        MachineRole::Turbine,
        MachineRole::Electrolyzer,
        MachineRole::Crusher,
        MachineRole::Tank,
        MachineRole::Pipe,
    ];

    fn look(role: MachineRole) -> MachineLook {
        MachineLook {
            role,
            size_m: Vec3::new(0.4, 0.5, 0.6),
            color_srgb: [120, 84, 66],
        }
    }

    /// Every triangle turns the way its vertex normals point.
    fn assert_faces_outwards(m: &MicroDeviceMesh) {
        for t in m.indices.chunks(3) {
            let v = [t[0], t[1], t[2]].map(|i| m.vertices[i as usize]);
            let p = v.map(|v| Vec3::from_array(v.pos));
            let n = (p[1] - p[0]).cross(p[2] - p[0]);
            let mean: Vec3 = v.iter().map(|v| Vec3::from_array(v.normal)).sum();
            assert!(n.dot(mean) >= -1e-9, "{v:?}");
        }
        for v in &m.vertices {
            assert!((Vec3::from_array(v.normal).length() - 1.0).abs() < 1e-3);
        }
    }

    #[test]
    fn every_role_has_its_own_closed_shape_on_its_footprint() {
        let mut keys = Vec::new();
        for role in ROLES {
            let l = look(role);
            let m = machine_mesh(&l);
            assert_faces_outwards(&m);
            let ys = m.vertices.iter().map(|v| v.pos[1]);
            let top = ys.fold(0.0, f32::max);
            assert!((top - top_m(role, l.size_m)).abs() < 0.03, "{role:?} {top}");
            for v in &m.vertices {
                assert!(
                    v.pos[0].abs() < 0.32 && v.pos[2].abs() < 0.42,
                    "{role:?} {v:?}"
                );
                assert!(v.pos[1] >= -FOOTING_M - 1e-5);
            }
            keys.push(m.key);
        }
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), ROLES.len());
        assert_eq!(machine_mesh(&look(ROLES[1])), machine_mesh(&look(ROLES[1])));
    }

    #[test]
    fn only_fires_have_embers() {
        for role in ROLES {
            let m = machine_mesh(&look(role));
            let glows = m.vertices.iter().any(|v| v.metal_slot[1] == 0.0);
            let fire = matches!(
                role,
                MachineRole::Kiln | MachineRole::Furnace | MachineRole::Boiler
            );
            assert_eq!(glows, fire, "{role:?}");
        }
    }

    #[test]
    fn a_pipe_runs_over_both_machines_from_port_to_port() {
        let size = Vec3::splat(0.4);
        let base = DVec3::new(900.0, 40.0, 7.0);
        let to = base + DVec3::new(2.0, 0.7, 1.0);
        let m = pipe_mesh(
            (MachineRole::Boiler, size, base),
            (MachineRole::Tank, size, to),
        );
        assert_faces_outwards(&m);
        let top = m.vertices.iter().map(|v| v.pos[1]).fold(0.0, f32::max);
        assert!(top > 0.7 + 0.4 && top < 0.7 + 0.4 + 0.3, "{top}");
        let far = m.vertices.iter().map(|v| v.pos[0]).fold(0.0, f32::max);
        assert!((far - 2.0).abs() < 0.1, "{far}");
    }

    #[test]
    fn the_fittings_grow_with_the_machine_and_the_fire_stays_inside_its_body() {
        let small = Vec3::splat(0.4);
        assert_eq!(fittings(small), 1.0);
        assert_eq!(fittings(0.5 * small), 1.0);
        assert!((fittings(2.0 * small) - 2.0).abs() < 1.0e-5);
        for size in [small, Vec3::new(0.8, 0.8, 0.8), Vec3::new(1.0, 1.0, 1.2)] {
            let at = mouth_m(size);
            // Behind the embers, before the middle, over the sill and under the lintel.
            assert!(at.z > 0.0 && at.z < 0.5 * size.z - 0.04 * fittings(size));
            assert!(at.y > 0.07 * size.y && at.y < (0.07 + 0.34) * size.y);
        }
    }
}
