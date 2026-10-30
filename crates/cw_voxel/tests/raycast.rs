//! Raycast tests against hand-built scenes.

use cw_core::coords::VoxelPos;
use cw_core::glam::{IVec3, Vec3};
use cw_core::ids::MaterialId;
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld, raycast};

fn solid() -> Voxel {
    Voxel::from_material(MaterialId(1))
}

fn world() -> VoxelWorld {
    VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(-200, -200, -200),
        VoxelPos::new(200, 200, 200),
    ))
}

fn is_solid(v: Voxel) -> bool {
    !v.is_air()
}

/// Metres to the centre of voxel coordinate `c` along one axis.
fn m(c: i32) -> f32 {
    (c as f32 + 0.5) * 0.1
}

#[test]
fn axis_aligned_hit_reports_face_and_previous() {
    let mut w = world();
    w.set(VoxelPos::new(10, 0, 0), solid());
    let origin = Vec3::new(m(0), m(0), m(0));
    let h = raycast(&w, origin, Vec3::X, 10.0, is_solid).expect("hit");
    assert_eq!(h.voxel, VoxelPos::new(10, 0, 0));
    assert_eq!(h.normal, IVec3::new(-1, 0, 0));
    assert_eq!(h.previous, VoxelPos::new(9, 0, 0));
    assert!(
        (h.distance_m - (1.0 - m(0))).abs() < 1e-5,
        "{}",
        h.distance_m
    );
}

#[test]
fn negative_directions_and_negative_coordinates() {
    let mut w = world();
    w.set(VoxelPos::new(-12, -3, 5), solid());
    let origin = Vec3::new(m(-3), m(-4), m(5));
    let h = raycast(&w, origin, Vec3::NEG_X, 10.0, is_solid);
    assert!(h.is_none(), "y differs, passes beside it");
    let origin = Vec3::new(m(0), m(-3), m(5));
    let h = raycast(&w, origin, -Vec3::X, 10.0, is_solid).expect("hit");
    assert_eq!(h.voxel, VoxelPos::new(-12, -3, 5));
    assert_eq!(h.normal, IVec3::new(1, 0, 0));
    assert_eq!(h.previous, VoxelPos::new(-11, -3, 5));
    for (dir, vox, n) in [
        (Vec3::Y, VoxelPos::new(0, 7, 0), IVec3::NEG_Y),
        (Vec3::NEG_Y, VoxelPos::new(0, -7, 0), IVec3::Y),
        (Vec3::Z, VoxelPos::new(0, 0, 7), IVec3::NEG_Z),
        (Vec3::NEG_Z, VoxelPos::new(0, 0, -7), IVec3::Z),
    ] {
        let mut w = world();
        w.set(vox, solid());
        let h = raycast(&w, Vec3::splat(m(0)), dir, 5.0, is_solid).expect("hit");
        assert_eq!((h.voxel, h.normal), (vox, n));
        assert_eq!(h.previous.0, vox.0 + n);
    }
}

#[test]
fn diagonal_ray_hits_the_expected_voxel() {
    let mut w = world();
    // A solid wall at x = 20.
    w.fill_box(
        VoxelPos::new(20, -100, -100),
        VoxelPos::new(21, 100, 100),
        solid(),
    );
    let origin = Vec3::new(0.05, 0.07, 0.05);
    let dir = Vec3::new(1.0, 1.0, 0.0);
    let h = raycast(&w, origin, dir, 50.0, is_solid).expect("hit");
    assert_eq!(h.voxel.0.x, 20);
    assert_eq!(
        h.voxel.0.y, 20,
        "after 1.95 m in x the ray is at y = 2.02 m"
    );
    assert_eq!(h.normal, IVec3::NEG_X);
    let expected = (2.0 - 0.05) * 2f32.sqrt();
    assert!(
        (h.distance_m - expected).abs() < 1e-3,
        "{} vs {expected}",
        h.distance_m
    );
    // 3-D diagonal onto a single voxel.
    let mut w = world();
    w.set(VoxelPos::new(5, 5, 5), solid());
    let h = raycast(&w, Vec3::splat(0.05), Vec3::ONE, 5.0, is_solid).expect("hit");
    assert_eq!(h.voxel, VoxelPos::new(5, 5, 5));
    assert!(h.normal.abs().element_sum() == 1);
}

#[test]
fn start_inside_solid_hits_immediately() {
    let mut w = world();
    w.fill_box(VoxelPos::new(-5, -5, -5), VoxelPos::new(5, 5, 5), solid());
    let h = raycast(&w, Vec3::new(0.01, 0.01, 0.01), Vec3::X, 10.0, is_solid).expect("hit");
    assert_eq!(h.voxel, VoxelPos::new(0, 0, 0));
    assert_eq!(h.distance_m, 0.0);
    assert_eq!(h.normal, IVec3::ZERO);
    assert_eq!(h.previous, h.voxel);
}

#[test]
fn miss_and_max_distance() {
    let mut w = world();
    w.set(VoxelPos::new(100, 0, 0), solid());
    let o = Vec3::new(m(0), m(0), m(0));
    assert!(
        raycast(&w, o, Vec3::X, 5.0, is_solid).is_none(),
        "wall is 10 m away"
    );
    assert!(raycast(&w, o, Vec3::X, 9.0, is_solid).is_none());
    assert!(raycast(&w, o, Vec3::X, 9.96, is_solid).is_some());
    assert!(raycast(&w, o, Vec3::Y, 100.0, is_solid).is_none());
    assert!(raycast(&w, o, Vec3::ZERO, 100.0, is_solid).is_none());
    assert!(raycast(&w, o, Vec3::NAN, 100.0, is_solid).is_none());
    assert!(raycast(&w, o, Vec3::X, 0.0, is_solid).is_none());
}

#[test]
fn skips_empty_space_across_chunks_and_enters_from_outside_bounds() {
    let mut w = world();
    w.set(VoxelPos::new(150, 3, 3), solid());
    // Ray starts outside the world bounds (x < -200) and enters it.
    let o = Vec3::new(-30.0, m(3), m(3));
    let h = raycast(&w, o, Vec3::X, 100.0, is_solid).expect("hit");
    assert_eq!(h.voxel, VoxelPos::new(150, 3, 3));
    assert!((h.distance_m - 45.0).abs() < 1e-3);
    // Moving away from the world terminates quickly even with a huge range.
    assert!(raycast(&w, o, Vec3::NEG_X, 1.0e6, is_solid).is_none());
}

#[test]
fn does_not_leak_through_brick_and_chunk_borders() {
    let mut w = world();
    // A one-voxel-thick wall exactly on a chunk boundary plane, ray crossing at a glancing angle.
    w.fill_box(
        VoxelPos::new(32, -50, -50),
        VoxelPos::new(33, 50, 50),
        solid(),
    );
    for i in 0..200 {
        let dy = (i as f32 - 100.0) * 0.001;
        let o = Vec3::new(0.0, 0.0123 + dy, 0.0071);
        let h = raycast(&w, o, Vec3::new(1.0, 0.07 - dy, 0.03), 20.0, is_solid).expect("hit");
        assert_eq!(h.voxel.0.x, 32, "ray {i}");
        assert_eq!(h.normal, IVec3::NEG_X);
    }
}

#[test]
fn predicate_may_accept_non_air() {
    let mut w = world();
    w.fill_box(
        VoxelPos::new(-100, -100, -100),
        VoxelPos::new(100, 0, 100),
        solid(),
    );
    // Find the first *air* voxel going down from inside the solid: the start is solid, so
    // searching for air upwards finds the surface.
    let h = raycast(&w, Vec3::new(0.0, -3.0, 0.0), Vec3::Y, 10.0, |v| v.is_air()).expect("hit");
    assert_eq!(h.voxel.0.y, 0);
    assert_eq!(h.normal, IVec3::NEG_Y);
    assert_eq!(h.previous.0.y, -1);
}

mod random {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        /// The hit is solid, nothing solid lies before it (checked by fine sampling), and a
        /// miss means no sample along the ray is solid.
        #[test]
        fn matches_fine_sampling(
            blocks in proptest::collection::vec((-30i32..30, -30i32..30, -30i32..30), 0..60),
            o in (-2.0f32..2.0, -2.0f32..2.0, -2.0f32..2.0),
            d in (-1.0f32..1.0, -1.0f32..1.0, -1.0f32..1.0),
        ) {
            let dir = Vec3::new(d.0, d.1, d.2);
            prop_assume!(dir.length() > 0.05);
            let dir = dir.normalize();
            let mut w = world();
            for (x, y, z) in blocks {
                w.set(VoxelPos::new(x, y, z), solid());
            }
            let origin = Vec3::new(o.0, o.1, o.2);
            let max = 6.0;
            let result = raycast(&w, origin, dir, max, is_solid);
            let first_sample_hit = (0..)
                .map(|i| i as f32 * 0.004)
                .take_while(|&t| t <= max)
                .find(|&t| !w.get(VoxelPos::from_world_m(origin + dir * t)).is_air());
            match (result, first_sample_hit) {
                (None, None) => {}
                (Some(h), Some(t)) => {
                    prop_assert!(!w.get(h.voxel).is_air());
                    // Fine sampling can only find the voxel at or after the exact entry.
                    prop_assert!(h.distance_m <= t + 1e-4, "dda {} sample {}", h.distance_m, t);
                    prop_assert!(t - h.distance_m < 0.2, "dda {} sample {}", h.distance_m, t);
                    if h.distance_m > 0.0 {
                        prop_assert_eq!(h.previous.0, h.voxel.0 + h.normal);
                    }
                }
                // Grazing hits of a voxel edge can be missed by sampling (or the reverse).
                (Some(h), None) => prop_assert!(h.distance_m > max - 0.05 || !w.get(h.voxel).is_air()),
                (None, Some(t)) => prop_assert!(t > max - 0.05, "ray missed a voxel sampled at {t}"),
            }
        }
    }
}
