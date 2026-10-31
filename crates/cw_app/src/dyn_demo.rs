//! `--set dyn_demo=1`: a few hundred tumbling boxes on scripted paths (no physics) that exercise
//! the dynamic box pass: lighting, terrain shadows, depth testing and TAA with moving objects.

use cw_core::glam::{DVec3, Quat, Vec3};
use cw_core::ids::MaterialId;
use cw_core::rng::Pcg32;
use cw_data::{MaterialRegistry, Phase};
use cw_render::DynamicBox;

/// Boxes spawned for `dyn_demo=1`.
const DEFAULT_COUNT: usize = 400;
/// Orbit radius range around the anchor, in metres.
const ORBIT_RADIUS_M: (f32, f32) = (2.5, 14.0);
/// Height range above the ground at the anchor, in metres.
const HEIGHT_M: (f32, f32) = (0.4, 6.0);
/// Orbital angular speed range, rad/s (sign is random).
const ORBIT_SPEED_RAD_S: f32 = 0.7;
/// Spin rate range, rad/s.
const SPIN_RAD_S: (f32, f32) = (0.8, 4.5);
/// Box half extents range per axis, in metres.
const HALF_EXTENT_M: (f32, f32) = (0.05, 0.45);
/// Vertical bobbing amplitude, in metres.
const BOB_M: f32 = 0.6;
/// Vertical bobbing angular speed, rad/s.
const BOB_RAD_S: f32 = 0.9;

struct Spec {
    radius_m: f32,
    phase: f32,
    orbit_rad_s: f32,
    height_m: f32,
    bob_phase: f32,
    axis: Vec3,
    spin_rad_s: f32,
    spin_phase: f32,
    half_m: Vec3,
    material: MaterialId,
}

/// The scripted box swarm.
pub struct DynDemo {
    specs: Vec<Spec>,
    anchor_m: DVec3,
}

fn range(rng: &mut Pcg32, (lo, hi): (f32, f32)) -> f32 {
    lo + (hi - lo) * (rng.next_u32() as f32 / u32::MAX as f32)
}

impl DynDemo {
    /// Creates `count` boxes (0 = the default count) orbiting `anchor_m`, which should be a
    /// point on the ground. Materials are the registry's solid and granular ones.
    pub fn new(registry: &MaterialRegistry, anchor_m: DVec3, count: usize) -> Self {
        let materials: Vec<MaterialId> = registry
            .iter()
            .filter(|(_, m)| matches!(m.phase, Phase::Solid | Phase::Granular))
            .map(|(id, _)| id)
            .collect();
        let count = if count == 0 { DEFAULT_COUNT } else { count };
        let mut rng = Pcg32::from_seed(0xd1ce);
        let specs = (0..count)
            .map(|_| {
                let sign = if rng.next_u32() & 1 == 0 { 1.0 } else { -1.0 };
                let axis = Vec3::new(
                    range(&mut rng, (-1.0, 1.0)),
                    range(&mut rng, (-1.0, 1.0)),
                    range(&mut rng, (-1.0, 1.0)),
                )
                .normalize_or(Vec3::Y);
                Spec {
                    radius_m: range(&mut rng, ORBIT_RADIUS_M),
                    phase: range(&mut rng, (0.0, std::f32::consts::TAU)),
                    orbit_rad_s: sign * range(&mut rng, (0.1, ORBIT_SPEED_RAD_S)),
                    height_m: range(&mut rng, HEIGHT_M),
                    bob_phase: range(&mut rng, (0.0, std::f32::consts::TAU)),
                    axis,
                    spin_rad_s: range(&mut rng, SPIN_RAD_S),
                    spin_phase: range(&mut rng, (0.0, std::f32::consts::TAU)),
                    half_m: Vec3::new(
                        range(&mut rng, HALF_EXTENT_M),
                        range(&mut rng, HALF_EXTENT_M),
                        range(&mut rng, HALF_EXTENT_M),
                    ),
                    material: if materials.is_empty() {
                        MaterialId(1)
                    } else {
                        materials[rng.next_u32() as usize % materials.len()]
                    },
                }
            })
            .collect();
        Self { specs, anchor_m }
    }

    /// Appends the boxes at time `t_s` (analytic positions and velocities) to `out`.
    pub fn boxes(&self, t_s: f64, out: &mut Vec<DynamicBox>) {
        let t = t_s as f32;
        for (i, s) in self.specs.iter().enumerate() {
            let a = s.phase + s.orbit_rad_s * t;
            let b = s.bob_phase + BOB_RAD_S * t;
            let offset = Vec3::new(
                s.radius_m * a.cos(),
                s.height_m + BOB_M * b.sin(),
                s.radius_m * a.sin(),
            );
            let velocity = Vec3::new(
                -s.radius_m * s.orbit_rad_s * a.sin(),
                BOB_M * BOB_RAD_S * b.cos(),
                s.radius_m * s.orbit_rad_s * a.cos(),
            );
            let rotation = Quat::from_axis_angle(s.axis, s.spin_phase + s.spin_rad_s * t);
            out.push(
                DynamicBox::new(
                    self.anchor_m + offset.as_dvec3(),
                    s.half_m,
                    rotation,
                    s.material,
                    i as u32,
                )
                .with_velocity(velocity, s.axis * s.spin_rad_s),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn velocities_match_finite_differences() {
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let demo = DynDemo::new(&registry, DVec3::new(100.0, 20.0, 100.0), 50);
        let (mut a, mut b) = (Vec::new(), Vec::new());
        let dt = 1.0e-3;
        demo.boxes(2.0, &mut a);
        demo.boxes(2.0 + dt, &mut b);
        assert_eq!(a.len(), 50);
        for (p, q) in a.iter().zip(&b) {
            let v = ((q.center_m - p.center_m) / dt).as_vec3();
            assert!((v - p.linear_velocity_m_s).length() < 0.05, "{v} {p:?}");
        }
    }

    #[test]
    fn default_count_and_sorted_ids() {
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let demo = DynDemo::new(&registry, DVec3::ZERO, 0);
        let mut v = Vec::new();
        demo.boxes(0.0, &mut v);
        assert_eq!(v.len(), DEFAULT_COUNT);
        assert!(v.iter().enumerate().all(|(i, b)| b.id == i as u32));
    }
}
