//! The rock and deadwood props: faceted boulders, fallen logs, snags and the generic shrub.

use super::{PART_CUT, PART_ROCK, ScatterMesh, hash, smooth01, unit};
use crate::botanical::Mesher;
use cw_core::glam::{Vec2, Vec3};
use cw_core::rng::Pcg32;
use std::collections::BTreeMap;
use std::f32::consts::TAU;

impl ScatterMesh {
    /// A broken wood end: a rim ring (`rim`, the end ring of a tube) closed by a splintered
    /// two-ring cap that bulges along `axis` by up to `splinter` metres.
    fn cut_end(
        &mut self,
        centre: Vec3,
        axis: Vec3,
        radius: f32,
        sides: usize,
        splinter: f32,
        seed: u32,
    ) {
        let u = axis.any_orthonormal_vector();
        let w = axis.cross(u);
        let ring = |k: usize, r: f32| {
            let a = k as f32 / sides as f32 * TAU;
            centre + (u * a.cos() + w * a.sin()) * r
        };
        let jag = |k: usize| unit(hash(k as i32, seed as i32, 3, 9));
        let inner = |k: usize| ring(k, radius * 0.5) + axis * (splinter * (0.15 + 0.85 * jag(k)));
        let tip = centre + axis * (splinter * 1.1);
        let uv =
            |p: Vec3| Vec2::new(p.dot(u), p.dot(w)) / radius.max(1.0e-3) * 0.5 + Vec2::splat(0.5);
        for k in 0..sides {
            let k1 = (k + 1) % sides;
            let (r0, r1) = (ring(k, radius), ring(k1, radius));
            let (i0, i1) = (inner(k), inner(k1));
            let c = |p: Vec3| uv(p - centre);
            self.flat_tri([r0, r1, i1], [c(r0), c(r1), c(i1)], PART_CUT, [1.0; 3]);
            self.flat_tri([r0, i1, i0], [c(r0), c(i1), c(i0)], PART_CUT, [1.0; 3]);
            self.flat_tri([i0, i1, tip], [c(i0), c(i1), c(tip)], PART_CUT, [1.0; 3]);
        }
        // Face the triangles outwards (away from the tube).
        let n = self.indices.len();
        for t in (n - sides * 9..n).step_by(3) {
            let (a, b, c) = (
                Vec3::from(self.vertices[self.indices[t] as usize].pos),
                Vec3::from(self.vertices[self.indices[t + 1] as usize].pos),
                Vec3::from(self.vertices[self.indices[t + 2] as usize].pos),
            );
            if (b - a).cross(c - a).dot(axis) < 0.0 {
                self.indices.swap(t + 1, t + 2);
                for k in 0..3 {
                    let v = &mut self.vertices[self.indices[t + k] as usize];
                    v.normal = (-Vec3::from(v.normal)).to_array();
                }
            }
        }
    }
}

/// A unit icosphere subdivided `level` times: positions and triangles.
fn icosphere(level: u32) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let t = (1.0 + 5.0f32.sqrt()) * 0.5;
    let mut v: Vec<Vec3> = [
        (-1.0, t, 0.0),
        (1.0, t, 0.0),
        (-1.0, -t, 0.0),
        (1.0, -t, 0.0),
        (0.0, -1.0, t),
        (0.0, 1.0, t),
        (0.0, -1.0, -t),
        (0.0, 1.0, -t),
        (t, 0.0, -1.0),
        (t, 0.0, 1.0),
        (-t, 0.0, -1.0),
        (-t, 0.0, 1.0),
    ]
    .iter()
    .map(|&(x, y, z)| Vec3::new(x, y, z).normalize())
    .collect();
    let mut f: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for _ in 0..level {
        let mut mid: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut next = Vec::with_capacity(f.len() * 4);
        let mut midpoint = |a: u32, b: u32, v: &mut Vec<Vec3>| -> u32 {
            let key = (a.min(b), a.max(b));
            *mid.entry(key).or_insert_with(|| {
                v.push(((v[a as usize] + v[b as usize]) * 0.5).normalize());
                (v.len() - 1) as u32
            })
        };
        for &[a, b, c] in &f {
            let (ab, bc, ca) = (
                midpoint(a, b, &mut v),
                midpoint(b, c, &mut v),
                midpoint(c, a, &mut v),
            );
            next.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        f = next;
    }
    (v, f)
}

/// One boulder: an icosphere shrunk onto the convex polytope of [`cw_data::FacetedRock`] (flat
/// rock faces, sharp edges), with a little chip noise and crevice shading at the edges between
/// faces. `variant` picks the rock; the base rests on y = 0, about 1 m wide. The same polytope is
/// what worldgen stamps for physical boulders (ADR 0009), so proxy and voxels agree.
pub fn boulder_mesh(variant: usize, lod: u32) -> ScatterMesh {
    let rock = cw_data::FacetedRock::variant(variant);
    let (squash, seed) = (rock.squash(), rock.seed());
    let (dirs, faces) = icosphere(if lod == 0 { 3 } else { 1 });
    // Radius along each direction, and the gap to the second-nearest plane (small at edges).
    let shaped: Vec<(Vec3, f32)> = dirs
        .iter()
        .map(|&p| {
            let (r, gap) = rock.radial(p);
            let chip = 1.0
                + 0.012
                    * (unit(hash(
                        (p.x * 977.0) as i32,
                        (p.y * 977.0) as i32,
                        (p.z * 977.0) as i32,
                        seed,
                    )) - 0.5);
            (p * r * chip * squash * 0.5, gap)
        })
        .collect();
    // Both levels rest on the polytope's own lowest point, so they sit where the stamp sits.
    let min_y = -rock.lift_m();
    let mut m = ScatterMesh::default();
    for [a, b, c] in faces {
        let lift = Vec3::new(0.0, -min_y, 0.0);
        let p = [a, b, c].map(|i| shaped[i as usize].0 + lift);
        let ao = [a, b, c].map(|i| {
            let (pos, gap) = shaped[i as usize];
            let edge = 0.7 + 0.3 * smooth01(0.0, 0.05, gap);
            let foot = 0.72 + 0.28 * smooth01(0.0, 0.25, pos.y - min_y);
            edge * foot
        });
        // Face the triangle outwards (the icosphere winding is counter-clockwise from outside).
        m.flat_tri(p, [Vec2::ZERO; 3], PART_ROCK, ao);
    }
    m
}

/// A fallen log about 4 m long lying along +x, tapered, with broken ends and a few branch stubs.
pub fn log_mesh() -> ScatterMesh {
    let mut m = Mesher::for_props(0, Vec3::ZERO, 1.0, 1.0);
    let (length, r0, r1, y) = (4.0f32, 0.23f32, 0.15f32, 0.2f32);
    let segments = 8usize;
    let radius = |t: f32| r0 + (r1 - r0) * t;
    for i in 0..segments {
        let (t0, t1) = (i as f32 / segments as f32, (i + 1) as f32 / segments as f32);
        // The last metre chews down to a splintered end.
        let rb = if i + 1 == segments {
            radius(t1) * 0.7
        } else {
            radius(t1)
        };
        m.tube(
            Vec3::new(length * t0, y, 0.0),
            Vec3::new(length * t1, y, 0.0),
            radius(t0),
            rb,
            9,
            0,
            false,
        );
    }
    // Branch stubs.
    let mut rng = Pcg32::from_seed(0x10C5);
    for (t, side) in [(0.22f32, 1.0f32), (0.45, -1.0), (0.63, 1.0), (0.8, -1.0)] {
        let base = Vec3::new(length * t, y + radius(t) * 0.4, 0.0);
        let dir = Vec3::new(
            0.25 * (rng.next_f32() - 0.5),
            0.55 + 0.35 * rng.next_f32(),
            side * (0.6 + 0.3 * rng.next_f32()),
        )
        .normalize();
        let len = 0.22 + 0.3 * rng.next_f32();
        m.tube(base, base + dir * len, 0.05, 0.022, 5, 1, false);
    }
    let mut mesh = ScatterMesh::default();
    mesh.append_bot(&m.into_mesh(), false);
    mesh.cut_end(Vec3::new(0.0, y, 0.0), -Vec3::X, r0, 9, 0.12, 1);
    mesh.cut_end(
        Vec3::new(length, y, 0.0),
        Vec3::X,
        radius(1.0) * 0.7,
        9,
        0.2,
        2,
    );
    mesh
}

/// A dead standing trunk about 5 m tall: slight lean, flared foot, broken-off top and dead
/// branch stubs.
pub fn snag_mesh() -> ScatterMesh {
    let mut m = Mesher::for_props(0, Vec3::ZERO, 1.0, 5.0);
    let height = 5.0f32;
    let segments = 7usize;
    let centre = |t: f32| Vec3::new(0.18 * t * t, height * t, -0.1 * t);
    let radius = |t: f32| 0.2 - 0.1 * t + 0.09 * (1.0 - t / 0.08).max(0.0);
    for i in 0..segments {
        let (t0, t1) = (i as f32 / segments as f32, (i + 1) as f32 / segments as f32);
        let rb = if i + 1 == segments {
            radius(t1) * 0.8
        } else {
            radius(t1)
        };
        m.tube(centre(t0), centre(t1), radius(t0), rb, 9, 0, false);
    }
    let mut rng = Pcg32::from_seed(0x5A6);
    for (t, a) in [(0.45f32, 0.4f32), (0.62, 2.6), (0.78, 4.5), (0.9, 1.6)] {
        let base = centre(t);
        let dir = Vec3::new(a.cos() * 0.8, 0.55 + 0.3 * rng.next_f32(), a.sin() * 0.8).normalize();
        let len = 0.45 + 0.5 * rng.next_f32();
        m.tube(base, base + dir * len, 0.05, 0.02, 5, 1, false);
    }
    let mut mesh = ScatterMesh::default();
    mesh.append_bot(&m.into_mesh(), false);
    let top = centre(1.0);
    let axis = (centre(1.0) - centre(1.0 - 1.0 / segments as f32)).normalize();
    mesh.cut_end(top, axis, radius(1.0) * 0.8, 9, 0.45, 3);
    mesh
}

/// A compact woody shrub about 1.1 m tall: six thin stems, each with arched leaf cards at the
/// tip and half way up.
pub fn shrub_mesh() -> ScatterMesh {
    let crown = Vec3::new(0.0, 0.62, 0.0);
    let mut m = Mesher::for_props(0, crown, 0.7, 1.1);
    let mut rng = Pcg32::from_seed(0x5B2);
    let stems = 6usize;
    for k in 0..stems {
        let a = k as f32 / stems as f32 * TAU + (rng.next_f32() - 0.5) * 0.5;
        let lean = 0.25 + 0.3 * rng.next_f32();
        let height = 0.75 + 0.35 * rng.next_f32();
        let dir = Vec3::new(a.cos() * lean, 1.0, a.sin() * lean).normalize();
        let base = Vec3::new(a.cos() * 0.03, 0.0, a.sin() * 0.03);
        let mid = base + dir * (height * 0.5);
        let bend = Vec3::new(a.cos(), 0.0, a.sin()) * 0.06;
        let tip = mid + bend + (dir + Vec3::Y * 0.4).normalize() * (height * 0.5);
        m.tube(base, mid, 0.017, 0.012, 4, 1, false);
        m.tube(mid, mid + bend, 0.012, 0.011, 4, 1, false);
        m.tube(mid + bend, tip, 0.011, 0.006, 4, 1, false);
        let tip_dir = (tip - mid - bend).normalize();
        m.cluster(tip, tip_dir, 3, 0.36, &mut rng, true);
        m.cluster(
            mid + bend,
            (dir + Vec3::new(a.cos(), 0.0, a.sin()) * 0.6).normalize(),
            2,
            0.3,
            &mut rng,
            true,
        );
    }
    let mut mesh = ScatterMesh::default();
    mesh.append_bot(&m.into_mesh(), true);
    mesh
}

#[cfg(test)]
mod tests {
    use super::super::{PART_BARK, PART_LEAF};
    use super::*;

    #[test]
    fn boulders_are_distinct_faceted_and_about_a_metre_wide() {
        let a = boulder_mesh(0, 0);
        let b = boulder_mesh(1, 0);
        let c = boulder_mesh(2, 0);
        assert_ne!(a.vertices, b.vertices);
        assert_ne!(b.vertices, c.vertices);
        for m in [&a, &b, &c] {
            let (lo, hi) = m.bounds();
            let size = hi - lo;
            assert!((0.5..1.3).contains(&size.x.max(size.z)), "{size:?}");
            // Flat faces: many neighbouring triangles share one normal, unlike a sphere.
            let mut normals: Vec<[i32; 3]> = m
                .vertices
                .iter()
                .map(|v| v.normal.map(|n| (n * 20.0).round() as i32))
                .collect();
            normals.sort_unstable();
            normals.dedup();
            assert!(
                normals.len() < m.vertices.len() / 8,
                "{} unique normals",
                normals.len()
            );
        }
        // Coarse and fine variants cover the same footprint.
        let (alo, ahi) = a.bounds();
        let (flo, fhi) = boulder_mesh(0, 1).bounds();
        assert!(((ahi - alo) - (fhi - flo)).abs().max_element() < 0.25);
    }

    #[test]
    fn logs_and_snags_have_broken_ends_and_bark() {
        for m in [log_mesh(), snag_mesh()] {
            let parts = |p: f32| m.vertices.iter().filter(|v| v.data[0] == p).count();
            assert!(parts(PART_CUT) > 20 && parts(PART_BARK) > 100);
            // Deadwood bark takes the rule's (wood) tint.
            assert!(m.vertices.iter().all(|v| v.data[3] == 0.0));
        }
        let shrub = shrub_mesh();
        assert!(shrub.vertices.iter().any(|v| v.data[0] == PART_LEAF));
        assert!(shrub.vertices.iter().any(|v| v.data[0] == PART_BARK));
    }
}
