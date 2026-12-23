//! Voxel stamp shapes of physical props (ADR 0009).
//!
//! A physical scatter prop (a boulder) is stamped into the voxels by worldgen and drawn as a
//! faceted mesh by the smooth renderer. Both read the shape from here, so the proxy and the voxels
//! it stands for agree: the renderer tessellates [`FacetedRock::radial`], worldgen fills the voxel
//! cells whose centres satisfy [`PropStamp::contains_m`].
//!
//! A [`FacetedRock`] is the unit sphere cut by a few planes (a convex polytope with flat faces and
//! sharp edges) and squashed per variant; in mesh space it is about 1 m wide and rests on `y = 0`.

use cw_core::glam::{IVec3, Quat, Vec3};
use cw_core::rng::Pcg32;
use serde::Deserialize;
use std::sync::OnceLock;

/// How a physical prop is stamped into the voxels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub enum StampShape {
    /// One of the [`FACETED_ROCK_VARIANTS`] faceted rock polytopes (see [`FacetedRock`]).
    FacetedRock,
}

/// Number of faceted rock variants.
pub const FACETED_ROCK_VARIANTS: usize = 3;
/// Largest radius of the unsquashed rock (the sphere the planes cut).
const MAX_RADIUS: f32 = 1.1;
/// Directions sampled to find the lowest point of a rock.
const LIFT_SAMPLES: usize = 4096;

/// A convex rock: the unit sphere (radius capped at 1.1) cut by planes `n . p <= d`, scaled by
/// `squash / 2` and lifted so that its lowest point is at `y = 0`.
#[derive(Clone, Debug, PartialEq)]
pub struct FacetedRock {
    planes: Vec<(Vec3, f32)>,
    squash: Vec3,
    seed: u32,
    lift_m: f32,
}

impl FacetedRock {
    /// Builds variant `variant` (taken modulo [`FACETED_ROCK_VARIANTS`]).
    fn build(variant: usize) -> Self {
        let (plane_count, squash, seed) = match variant % FACETED_ROCK_VARIANTS {
            0 => (11usize, Vec3::new(1.0, 0.72, 0.86), 11u32),
            1 => (14, Vec3::new(0.92, 0.55, 1.0), 23),
            _ => (8, Vec3::new(1.0, 0.86, 0.8), 37),
        };
        let mut rng = Pcg32::from_seed(u64::from(seed) * 7919);
        // Planes spread over the sphere (Fibonacci lattice, jittered), at varying distances.
        let planes: Vec<(Vec3, f32)> = (0..plane_count)
            .map(|i| {
                let y = 1.0 - 2.0 * (i as f32 + 0.5) / plane_count as f32;
                let r = (1.0 - y * y).max(0.0).sqrt();
                let a = i as f32 * 2.399_963 + (rng.next_f32() - 0.5) * 0.7;
                let n = Vec3::new(r * a.cos(), y + (rng.next_f32() - 0.5) * 0.25, r * a.sin())
                    .normalize();
                (n, 0.62 + 0.28 * rng.next_f32())
            })
            .collect();
        let mut rock = Self {
            planes,
            squash,
            seed,
            lift_m: 0.0,
        };
        let mut min_y = f32::MAX;
        for i in 0..LIFT_SAMPLES {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / LIFT_SAMPLES as f32;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let a = i as f32 * 2.399_963;
            let dir = Vec3::new(r * a.cos(), y, r * a.sin());
            min_y = min_y.min(rock.surface(dir).y);
        }
        rock.lift_m = -min_y;
        rock
    }

    /// The shared instance of variant `variant` (modulo [`FACETED_ROCK_VARIANTS`]).
    pub fn variant(variant: usize) -> &'static FacetedRock {
        static ROCKS: OnceLock<[FacetedRock; FACETED_ROCK_VARIANTS]> = OnceLock::new();
        let rocks = ROCKS.get_or_init(|| std::array::from_fn(FacetedRock::build));
        &rocks[variant % FACETED_ROCK_VARIANTS]
    }

    /// Seed of the variant (for the renderer's chip noise).
    pub fn seed(&self) -> u32 {
        self.seed
    }

    /// Per-axis squash of the variant.
    pub fn squash(&self) -> Vec3 {
        self.squash
    }

    /// How far the shape is lifted so that it rests on `y = 0`, metres in mesh space.
    pub fn lift_m(&self) -> f32 {
        self.lift_m
    }

    /// Along the unit direction `dir`: the radius of the unsquashed rock (nearest plane, capped at
    /// 1.1) and the gap to the second-nearest plane (small near an edge, for crevice shading).
    pub fn radial(&self, dir: Vec3) -> (f32, f32) {
        let (mut t1, mut t2) = (f32::MAX, f32::MAX);
        for &(n, d) in &self.planes {
            let c = n.dot(dir);
            if c > 1.0e-3 {
                let t = d / c;
                if t < t1 {
                    t2 = t1;
                    t1 = t;
                } else if t < t2 {
                    t2 = t;
                }
            }
        }
        (t1.min(MAX_RADIUS), (t2 - t1).clamp(0.0, 1.0))
    }

    /// The surface point in direction `dir` before the lift (mesh metres, centred on the origin).
    fn surface(&self, dir: Vec3) -> Vec3 {
        dir * self.radial(dir).0 * self.squash * 0.5
    }

    /// Whether the mesh-space point `p` (metres, base on `y = 0`, nominal size 1 m) lies inside.
    pub fn contains_mesh(&self, p: Vec3) -> bool {
        let q = (p - Vec3::new(0.0, self.lift_m, 0.0)) / (self.squash * 0.5);
        q.length_squared() <= MAX_RADIUS * MAX_RADIUS
            && self.planes.iter().all(|&(n, d)| n.dot(q) <= d)
    }

    /// Mesh-space bounding box `(min, max)`.
    pub fn mesh_bounds(&self) -> (Vec3, Vec3) {
        let h = self.squash * 0.5 * MAX_RADIUS;
        let c = Vec3::new(0.0, self.lift_m, 0.0);
        (c - h, c + h)
    }
}

/// A placed physical prop: its shape and its transform from mesh space to world metres
/// (`world = pos + rot * (scale * mesh)`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PropStamp {
    /// The shape.
    pub shape: StampShape,
    /// Shape variant (`0..FACETED_ROCK_VARIANTS`).
    pub variant: u8,
    /// World position of the mesh origin (the base, already sunk into the ground), metres.
    pub pos_m: [f32; 3],
    /// Orientation (x, y, z, w).
    pub rot: [f32; 4],
    /// Size multiplier of the nominal 1 m mesh.
    pub scale: f32,
}

impl PropStamp {
    fn rock(&self) -> &'static FacetedRock {
        match self.shape {
            StampShape::FacetedRock => FacetedRock::variant(usize::from(self.variant)),
        }
    }

    /// Whether the world point `p_m` (metres) lies inside the prop.
    pub fn contains_m(&self, p_m: Vec3) -> bool {
        let local = Quat::from_array(self.rot).inverse() * (p_m - Vec3::from(self.pos_m));
        self.rock().contains_mesh(local / self.scale.max(1.0e-6))
    }

    /// Whether the centre of voxel cell `cell` lies inside the prop.
    pub fn contains_cell(&self, cell: IVec3) -> bool {
        self.contains_m((cell.as_vec3() + Vec3::splat(0.5)) * cw_core::consts::VOXEL_SIZE_M)
    }

    /// The voxel cells that can be inside, as `(min inclusive, max exclusive)`.
    pub fn cell_bounds(&self) -> (IVec3, IVec3) {
        let (lo, hi) = self.rock().mesh_bounds();
        let rot = Quat::from_array(self.rot);
        let pos = Vec3::from(self.pos_m);
        let (mut wlo, mut whi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for i in 0..8 {
            let c = Vec3::new(
                if i & 1 == 0 { lo.x } else { hi.x },
                if i & 2 == 0 { lo.y } else { hi.y },
                if i & 4 == 0 { lo.z } else { hi.z },
            );
            let w = pos + rot * (c * self.scale);
            wlo = wlo.min(w);
            whi = whi.max(w);
        }
        let v = cw_core::consts::VOXEL_SIZE_M;
        (
            (wlo / v).floor().as_ivec3(),
            (whi / v).floor().as_ivec3() + IVec3::ONE,
        )
    }

    /// Every voxel cell inside the prop, in `(y, z, x)` order.
    pub fn cells(&self) -> Vec<IVec3> {
        let (lo, hi) = self.cell_bounds();
        let mut out = Vec::new();
        for y in lo.y..hi.y {
            for z in lo.z..hi.z {
                for x in lo.x..hi.x {
                    let c = IVec3::new(x, y, z);
                    if self.contains_cell(c) {
                        out.push(c);
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rocks_rest_on_the_ground_and_are_about_a_metre_wide() {
        for v in 0..FACETED_ROCK_VARIANTS {
            let rock = FacetedRock::variant(v);
            assert!(
                rock.lift_m() > 0.1 && rock.lift_m() < 0.6,
                "{}",
                rock.lift_m()
            );
            // The lowest point is on the ground: inside just above y = 0, not below it.
            assert!(!rock.contains_mesh(Vec3::new(0.0, -0.02, 0.0)));
            assert!(rock.contains_mesh(Vec3::new(0.0, rock.lift_m(), 0.0)));
            let (lo, hi) = rock.mesh_bounds();
            assert!((hi - lo).x > 0.9 && (hi - lo).x < 1.3);
        }
    }

    #[test]
    fn the_inside_test_matches_the_radial_surface() {
        let rock = FacetedRock::variant(1);
        for i in 0..200 {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / 200.0;
            let r = (1.0 - y * y).sqrt();
            let a = i as f32 * 2.399_963;
            let dir = Vec3::new(r * a.cos(), y, r * a.sin());
            let s = rock.surface(dir) + Vec3::new(0.0, rock.lift_m(), 0.0);
            let c = Vec3::new(0.0, rock.lift_m(), 0.0);
            assert!(rock.contains_mesh(c + (s - c) * 0.98));
            assert!(!rock.contains_mesh(c + (s - c) * 1.02));
        }
    }

    #[test]
    fn a_stamp_fills_about_its_volume_and_stays_in_its_bounds() {
        let stamp = PropStamp {
            shape: StampShape::FacetedRock,
            variant: 0,
            pos_m: [10.0, 5.0, 10.0],
            rot: Quat::from_rotation_y(0.7).to_array(),
            scale: 1.2,
        };
        let cells = stamp.cells();
        let (lo, hi) = stamp.cell_bounds();
        assert!(cells.iter().all(|c| c.cmpge(lo).all() && c.cmplt(hi).all()));
        // A 1.2 m rock squashed to about 1.2 x 0.86 x 1.03 m: a few hundred litres.
        let litres = cells.len() as f32;
        assert!((150.0..900.0).contains(&litres), "{litres} voxels");
        assert_eq!(cells, stamp.cells(), "deterministic");
    }
}
