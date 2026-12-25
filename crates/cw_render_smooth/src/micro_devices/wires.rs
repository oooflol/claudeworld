//! Wires between placed micro-components (R9 Stage 3): each one a round metal tube along the
//! catenary its length gives it, lying on the ground where it would sag below it. A wire is drawn
//! as one more [`MicroDeviceInstance`], so it has the devices' lighting, shadows, culling and
//! glow; its mesh is built again only when the wire changes, and without wires there is nothing
//! to draw.

use super::{MaterialGlow, MicroDeviceInstance, MicroDeviceMesh, MicroDeviceVertex, mix_hash};
use cw_core::glam::{DVec3, Vec3};
use cw_core::ids::MaterialId;
use cw_data::MaterialRegistry;
use std::collections::BTreeMap;
use std::f32::consts::TAU;
use std::sync::Arc;

/// Radius a wire is drawn with, m (devices are drawn ten times their size: a 2 mm^2 wire has a
/// radius of 0.8 mm).
pub const WIRE_RADIUS_M: f32 = 0.006;
/// Slack wire lies this far above the ground at the devices' feet, m: on the grass and the
/// rounded soil, which stand a little above the voxels.
const GROUND_COVER_M: f32 = 0.035;
/// Pieces along a wire and sides around it.
const SEGMENTS: usize = 10;
const SIDES: usize = 6;
/// Wire instances have ids from here on, apart from the devices'.
const ID_BASE: u32 = 1 << 31;

/// One wire to draw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WireSpan {
    /// Id among the wires (stable while it exists).
    pub id: u32,
    /// Its ends, world metres.
    pub ends_m: [DVec3; 2],
    /// Height of the ground at its ends, world metres.
    pub ground_m: [f64; 2],
    /// Length of the wire, m.
    pub length_m: f32,
    /// What it is made of.
    pub material: MaterialId,
    /// Temperature, K.
    pub temp_k: f32,
}

impl WireSpan {
    /// The same wire whatever its temperature.
    fn same_shape(&self, o: &Self) -> bool {
        let cold = |s: &Self| Self { temp_k: 0.0, ..*s };
        cold(self) == cold(o)
    }

    /// Points along the middle of the wire, relative to its first end.
    fn path(&self) -> [Vec3; SEGMENTS + 1] {
        let to = (self.ends_m[1] - self.ends_m[0]).as_vec3();
        let ground = self
            .ground_m
            .map(|y| (y - self.ends_m[0].y) as f32 + GROUND_COVER_M);
        let sag = Catenary::through(to.with_y(0.0).length(), to.y, self.length_m);
        std::array::from_fn(|i| {
            let s = i as f32 / SEGMENTS as f32;
            let p = to * s;
            if i == 0 || i == SEGMENTS {
                return p;
            }
            let floor = ground[0] + (ground[1] - ground[0]) * s;
            p.with_y(sag.height_m(s).max(floor))
        })
    }
}

/// A hanging chain from the origin to a point `span` away and `rise` up.
struct Catenary {
    span: f32,
    rise: f32,
    /// Scale `c` and the place of the lowest point of `y = c cosh((x - x0) / c)` (`None`: taut).
    curve: Option<(f32, f32)>,
}

impl Catenary {
    fn through(span: f32, rise: f32, length: f32) -> Self {
        let flat = (length * length - rise * rise).max(0.0).sqrt();
        let ratio = flat / span.max(1.0e-6);
        // Too short to sag, or hanging straight down.
        let curve = (ratio > 1.0 + 1.0e-5 && span > 1.0e-3).then(|| {
            // sinh(z) / z = ratio, by Newton from above (the function is convex and rising).
            let mut z = (6.0 * (ratio - 1.0))
                .sqrt()
                .min(2.0 * (2.0 * ratio).ln().max(1.0));
            for _ in 0..12 {
                let f = z.sinh() - ratio * z;
                z = (z - f / (z.cosh() - ratio)).max(1.0e-3);
            }
            let c = 0.5 * span / z;
            (c, 0.5 * span - c * (rise / length).atanh())
        });
        Self { span, rise, curve }
    }

    /// Height at the share `s` of the way.
    fn height_m(&self, s: f32) -> f32 {
        match self.curve {
            Some((c, x0)) => c * (((s * self.span - x0) / c).cosh() - (x0 / c).cosh()),
            None => self.rise * s,
        }
    }
}

/// The tube of a wire, in metres from its first end.
fn tube(span: &WireSpan, registry: &MaterialRegistry) -> MicroDeviceMesh {
    let path = span.path();
    let along = path[SEGMENTS] - path[0];
    // Every ring stands on the level side direction, so the tube does not twist.
    let side = along.with_y(0.0).cross(Vec3::Y).normalize_or(Vec3::X);
    let mut points = Vec::with_capacity((SEGMENTS + 1) * SIDES);
    for (i, p) in path.iter().enumerate() {
        let ahead = path[(i + 1).min(SEGMENTS)] - path[i.saturating_sub(1)];
        let up = side.cross(ahead).normalize_or(Vec3::Y);
        for k in 0..SIDES {
            let (s, c) = (TAU * k as f32 / SIDES as f32).sin_cos();
            let n = side * c + up * s;
            let at = *p + n * WIRE_RADIUS_M;
            points.push((at.to_array(), n.to_array(), span.material));
        }
    }
    let ring = |i: usize, k: usize| (i * SIDES + k % SIDES) as u32;
    let indices = (0..SEGMENTS)
        .flat_map(|i| (0..SIDES).map(move |k| (i, k)))
        .flat_map(|(i, k)| {
            let (a, b) = (ring(i, k), ring(i, k + 1));
            let (c, d) = (ring(i + 1, k), ring(i + 1, k + 1));
            [a, c, b, b, c, d]
        })
        .collect();
    let mut key = 0xcbf2_9ce4_8422_2325;
    let words = |v: &MicroDeviceVertex| v.pos.map(|x| u64::from(x.to_bits()));
    // Edge 1 and no box: the positions stay what they are.
    let mut mesh = MicroDeviceMesh::build(0, points, indices, [0.0; 3], 1.0, registry);
    for w in mesh.vertices.iter().flat_map(words) {
        key = mix_hash(key, w);
    }
    mesh.key = mix_hash(key, u64::from(span.material.0));
    mesh
}

/// Keeps the meshes of the wires from frame to frame.
#[derive(Debug, Default)]
pub struct WireMeshes {
    built: BTreeMap<u32, (WireSpan, Arc<MicroDeviceMesh>)>,
}

impl WireMeshes {
    /// Appends what draws `spans` to `out`.
    pub fn append(
        &mut self,
        spans: &[WireSpan],
        registry: &MaterialRegistry,
        out: &mut Vec<MicroDeviceInstance>,
    ) {
        if spans.is_empty() {
            self.built.clear();
            return;
        }
        self.built.retain(|id, _| spans.iter().any(|s| s.id == *id));
        for s in spans {
            let fresh = || (*s, Arc::new(tube(s, registry)));
            let built = self.built.entry(s.id).or_insert_with(fresh);
            if !built.0.same_shape(s) {
                *built = fresh();
            }
            out.push(MicroDeviceInstance {
                id: ID_BASE | s.id,
                pos_m: s.ends_m[0],
                yaw_rad: 0.0,
                scale_m: 1.0,
                mesh: Arc::clone(&built.1),
                glow: vec![MaterialGlow {
                    material: s.material,
                    temp_k: s.temp_k,
                    emissivity: registry
                        .get(s.material)
                        .map_or(0.0, |m| m.thermal.emissivity),
                }],
                lumens: 0.0,
                blown: false,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(to: DVec3, length_m: f32, ground: f64) -> (MaterialRegistry, WireSpan) {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let metal = |m: &cw_data::Material| {
            m.electrical
                .is_some_and(|e| e.resistivity_ohm_m < super::super::METALLIC_RESISTIVITY_OHM_M)
        };
        let material = reg.iter().find(|(_, m)| metal(m)).expect("metal").0;
        let from = DVec3::new(1000.0, 50.0, -20.0);
        let s = WireSpan {
            id: 4,
            ends_m: [from, from + to],
            ground_m: [from.y + ground; 2],
            length_m,
            material,
            temp_k: 293.0,
        };
        (reg, s)
    }

    #[test]
    fn a_wire_hangs_with_its_length_between_its_ends() {
        for (to, slack) in [
            (DVec3::new(0.6, 0.0, 0.8), 1.05),
            (DVec3::new(0.6, 0.7, 0.8), 1.05),
            (DVec3::new(-2.0, -0.3, 0.1), 1.8),
        ] {
            let length = to.length() as f32 * slack;
            let (_, s) = span(to, length, -100.0);
            let p = s.path();
            assert_eq!(p[0], Vec3::ZERO);
            assert!((p[SEGMENTS] - to.as_vec3()).length() < 1e-6);
            // The curve meets the ends by itself, and its pieces add up to nearly its length.
            let c = Catenary::through(to.with_y(0.0).length() as f32, to.y as f32, length);
            assert!(c.height_m(0.0).abs() < 1e-5);
            assert!((c.height_m(1.0) - to.y as f32).abs() < 1e-3);
            let sum: f32 = p.windows(2).map(|w| (w[1] - w[0]).length()).sum();
            assert!(
                sum <= length * 1.0001 && sum > length * 0.97,
                "{sum} {length}"
            );
            let mid = p[SEGMENTS / 2].y;
            assert!(mid < 0.5 * to.y as f32 - 0.05, "it sags: {mid}");
        }
        // Taut, plumb and on the ground.
        let (_, taut) = span(DVec3::X, 0.9, -100.0);
        assert!(taut.path().iter().all(|p| p.y == 0.0));
        let (_, plumb) = span(DVec3::Y, 1.05, -100.0);
        assert!((plumb.path()[5].y - 0.5).abs() < 1e-6);
        let (_, low) = span(DVec3::X, 1.05, -0.08);
        let lowest = low.path().iter().map(|p| p.y).fold(0.0, f32::min);
        assert!((lowest - (GROUND_COVER_M - 0.08)).abs() < 1e-5, "{lowest}");
    }

    #[test]
    fn the_tube_is_round_and_faces_outwards() {
        let (reg, s) = span(DVec3::new(0.6, 0.2, 0.8), 1.07, -100.0);
        let (mesh, path) = (tube(&s, &reg), s.path());
        assert_eq!(mesh.vertices.len(), (SEGMENTS + 1) * SIDES);
        assert_eq!(mesh.triangle_count(), 2 * SEGMENTS * SIDES);
        for (i, v) in mesh.vertices.iter().enumerate() {
            let off = Vec3::from_array(v.pos) - path[i / SIDES];
            assert!((off.length() - WIRE_RADIUS_M).abs() < 1e-5);
            assert_eq!(v.metal_slot, [1.0, 0.0], "metal, in the first glow slot");
        }
        for t in mesh.indices.chunks(3) {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| mesh.vertices[i as usize]);
            let p = |v: MicroDeviceVertex| Vec3::from_array(v.pos);
            let n = (p(b) - p(a)).cross(p(c) - p(a));
            assert!(n.dot(Vec3::from_array(a.normal)) > 0.0);
        }
    }

    #[test]
    fn meshes_are_kept_until_the_wire_changes() {
        let (reg, s) = span(DVec3::X, 1.05, -100.0);
        let mut meshes = WireMeshes::default();
        let mut draw = |spans: &[WireSpan]| {
            let mut out = Vec::new();
            meshes.append(spans, &reg, &mut out);
            out
        };
        assert!(draw(&[]).is_empty());
        let cold = draw(&[s]).remove(0);
        let hot = draw(&[WireSpan {
            temp_k: 1100.0,
            ..s
        }])
        .remove(0);
        assert!(Arc::ptr_eq(&cold.mesh, &hot.mesh));
        assert_eq!(cold.slot_emission()[0], [0.0; 4]);
        assert!(hot.slot_emission()[0][0] > 0.0 && hot.light().is_none());
        let longer = draw(&[WireSpan { length_m: 1.2, ..s }]).remove(0);
        assert_ne!(longer.mesh.key, cold.mesh.key);
    }
}
