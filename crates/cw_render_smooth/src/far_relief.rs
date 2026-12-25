//! Meso-scale relief (cliff terraces, strata ledges, surface detail) of the finest far ring.
//!
//! The plan height field the far clipmap is built from is smooth: the chunk generator adds cliff
//! terraces, cut banks and surface detail on top of it. Without them the far mesh right behind the
//! loaded voxel terrain is a rounded hill where the voxels end in a staircase of cliffs. A
//! [`SurfaceSampler`] gives the clipmap build the generator's own surface height; ring 0 replaces
//! the plan height by that surface, box filtered over the footprint of a cell (no aliasing
//! spikes from the near-vertical risers), and fades back to the plan height before its outer edge
//! so the stitching to ring 1 is untouched.
//!
//! The final ring 0 vertex heights are exported as a [`FarHeightGrid`]: the voxel terrain near
//! the edge of the loaded area morphs towards it in `vs_main`.

use std::fmt::Debug;

/// The ground surface as the chunk generator builds it (implemented by the app over the world
/// generator; the renderer does not depend on it).
pub trait SurfaceSampler: Send + Sync + Debug {
    /// Ground surface height in metres at world `(x, z)` metres. Must be a pure function of the
    /// position (the clipmap build is deterministic).
    fn surface_height_m(&self, x_m: f32, z_m: f32) -> f32;
}

/// Ring 0 keeps the full sampled surface out to this Chebyshev distance from the clipmap centre.
pub const RELIEF_FULL_M: f32 = 272.0;
/// ... and is back on the plan height from here outwards (16 m inside the ring 0 edge).
pub const RELIEF_END_M: f32 = 368.0;
/// Samples per axis of the box filter over a ring 0 mesh cell (vertex heights).
pub const MESH_TAPS: usize = 3;
/// Samples per axis of the box filter over a ring 0 surface texel (normals; the texture has more
/// texels than the mesh has vertices, so fewer taps keep the bake cost level).
pub const TEXEL_TAPS: usize = 2;

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Share (0..1) of the sampled surface in ring 0 at world `(x, z)` for a clipmap centred at
/// `centre_m`: 1 out to [`RELIEF_FULL_M`], 0 from [`RELIEF_END_M`] (Chebyshev distance, so the
/// square outer edge of the ring is entirely plan height).
pub fn relief_weight(centre_m: (f32, f32), x: f32, z: f32) -> f32 {
    let d = (x - centre_m.0).abs().max((z - centre_m.1).abs());
    1.0 - smoothstep(RELIEF_FULL_M, RELIEF_END_M, d)
}

/// The sampled surface at `(x, z)` averaged over a `footprint_m` square (a box filter of `taps`
/// squared samples), with sample positions clamped into `[0, world_m]`.
pub fn filtered_surface_m(
    sampler: &dyn SurfaceSampler,
    x: f32,
    z: f32,
    footprint_m: f32,
    taps: usize,
    world_m: (f32, f32),
) -> f32 {
    let mut sum = 0.0;
    let n = taps.max(1) as f32;
    for j in 0..taps.max(1) {
        for i in 0..taps.max(1) {
            let ox = ((i as f32 + 0.5) / n - 0.5) * footprint_m;
            let oz = ((j as f32 + 0.5) / n - 0.5) * footprint_m;
            sum += sampler.surface_height_m(
                (x + ox).clamp(0.0, world_m.0),
                (z + oz).clamp(0.0, world_m.1),
            );
        }
    }
    sum / (n * n)
}

/// The final vertex heights of ring 0 on its full square grid (holes and world clipping
/// ignored): vertex `(i, j)` sits at `origin_m + (i, j) * step_m`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FarHeightGrid {
    /// World position `(x, z)` of vertex `(0, 0)`, metres.
    pub origin_m: (f32, f32),
    /// Vertex spacing, metres.
    pub step_m: f32,
    /// Vertices per side (0 when nothing was built).
    pub n: usize,
    /// Row-major (`x` fastest) heights in metres, `n * n` of them.
    pub height_m: Vec<f32>,
}

impl FarHeightGrid {
    /// Bilinear height at world `(x, z)`, `None` outside the grid. The shader's `far_height`
    /// mirrors it.
    pub fn sample(&self, x: f32, z: f32) -> Option<f32> {
        if self.n < 2 || self.height_m.len() != self.n * self.n {
            return None;
        }
        let u = (x - self.origin_m.0) / self.step_m;
        let v = (z - self.origin_m.1) / self.step_m;
        let last = (self.n - 1) as f32;
        if !(0.0..=last).contains(&u) || !(0.0..=last).contains(&v) {
            return None;
        }
        let (i, j) = (
            (u.floor() as usize).min(self.n - 2),
            (v.floor() as usize).min(self.n - 2),
        );
        let (fu, fv) = (u - i as f32, v - j as f32);
        let at = |i: usize, j: usize| self.height_m[j * self.n + i];
        let top = at(i, j) * (1.0 - fu) + at(i + 1, j) * fu;
        let bottom = at(i, j + 1) * (1.0 - fu) + at(i + 1, j + 1) * fu;
        Some(top * (1.0 - fv) + bottom * fv)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A staircase surface: 6 m treads joined by vertical 4 m risers along x.
    #[derive(Debug)]
    pub(crate) struct Stairs;

    impl SurfaceSampler for Stairs {
        fn surface_height_m(&self, x_m: f32, _z_m: f32) -> f32 {
            100.0 + 4.0 * (x_m / 6.0).floor()
        }
    }

    #[test]
    fn the_weight_is_full_inside_and_zero_at_the_ring_edge() {
        let c = (1000.0, 1000.0);
        assert_eq!(relief_weight(c, 1000.0, 1000.0), 1.0);
        assert_eq!(relief_weight(c, 1000.0 + RELIEF_FULL_M, 1000.0), 1.0);
        assert_eq!(relief_weight(c, 1000.0, 1000.0 - RELIEF_END_M), 0.0);
        let mid = relief_weight(c, 1000.0 + 0.5 * (RELIEF_FULL_M + RELIEF_END_M), 1000.0);
        assert!(mid > 0.4 && mid < 0.6, "{mid}");
    }

    #[test]
    fn the_box_filter_smooths_a_riser_into_a_ramp_without_overshoot() {
        let world = (4096.0, 4096.0);
        let s = Stairs;
        // Mid-tread: exactly the tread. Across the riser at x = 12: between the treads, monotone.
        assert_eq!(
            filtered_surface_m(&s, 9.0, 0.0, 4.0, MESH_TAPS, world),
            104.0
        );
        let mut prev = f32::MIN;
        for k in 0..40 {
            let x = 9.0 + k as f32 * 0.15;
            let h = filtered_surface_m(&s, x, 0.0, 4.0, MESH_TAPS, world);
            assert!((104.0..=108.0).contains(&h), "{x} {h}");
            assert!(h >= prev);
            prev = h;
        }
    }

    #[test]
    fn grid_sampling_is_bilinear_and_bounded() {
        let g = FarHeightGrid {
            origin_m: (10.0, 20.0),
            step_m: 4.0,
            n: 2,
            height_m: vec![0.0, 4.0, 8.0, 12.0],
        };
        assert_eq!(g.sample(10.0, 20.0), Some(0.0));
        assert_eq!(g.sample(12.0, 22.0), Some(6.0));
        assert_eq!(g.sample(14.0, 24.0), Some(12.0));
        assert_eq!(g.sample(9.0, 20.0), None);
        assert_eq!(FarHeightGrid::default().sample(0.0, 0.0), None);
    }
}
