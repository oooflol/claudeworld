//! Integration tests for `VoxelWorld`: get/set, bulk edits, dirty tracking, hashing.

use cw_core::coords::{BrickPos, VoxelPos};
use cw_core::glam::{IVec3, Vec3};
use cw_core::ids::MaterialId;
use cw_voxel::{Brick, Voxel, VoxelBounds, VoxelWorld};
use proptest::prelude::*;
use std::collections::HashMap;

fn vox(m: u16) -> Voxel {
    Voxel::from_material(MaterialId(m))
}

fn world() -> VoxelWorld {
    VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(-100, -100, -100),
        VoxelPos::new(100, 100, 100),
    ))
}

#[test]
fn get_set_across_chunk_boundaries_and_negative_coords() {
    let mut w = world();
    let probes = [
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(-1, -1, -1),
        VoxelPos::new(31, 32, 33),
        VoxelPos::new(-32, -33, 7),
        VoxelPos::new(-8, 8, -9),
        VoxelPos::new(99, -100, 99),
    ];
    for (i, p) in probes.iter().enumerate() {
        assert!(w.set(*p, vox(i as u16 + 1)));
    }
    for (i, p) in probes.iter().enumerate() {
        assert_eq!(w.get(*p), vox(i as u16 + 1), "{p:?}");
    }
    assert_eq!(w.get(VoxelPos::new(1, 0, 0)), Voxel::AIR);
    assert_eq!(w.chunk_count(), 6);
    // Neighbouring voxel on the other side of a boundary is untouched.
    assert_eq!(w.get(VoxelPos::new(-2, -1, -1)), Voxel::AIR);
}

#[test]
fn bounds_are_inclusive_exclusive() {
    let mut w = world();
    assert!(w.set(VoxelPos::new(-100, 0, 0), vox(1)));
    assert!(!w.set(VoxelPos::new(100, 0, 0), vox(1)));
    assert!(!w.set(VoxelPos::new(-101, 0, 0), vox(1)));
    assert_eq!(w.get(VoxelPos::new(100, 0, 0)), Voxel::AIR);
    assert_eq!(w.get(VoxelPos::new(-100, 0, 0)), vox(1));
    assert_eq!(w.chunk_count(), 1);
    w.fill_box(
        VoxelPos::new(90, 90, 90),
        VoxelPos::new(500, 500, 500),
        vox(2),
    );
    assert_eq!(w.get(VoxelPos::new(99, 99, 99)), vox(2));
    assert_eq!(w.get(VoxelPos::new(100, 99, 99)), Voxel::AIR);
}

#[test]
fn setting_air_in_missing_chunk_allocates_nothing() {
    let mut w = world();
    assert!(w.set(VoxelPos::new(5, 5, 5), Voxel::AIR));
    assert_eq!(w.chunk_count(), 0);
    assert!(w.take_dirty_bricks().is_empty());
}

#[test]
fn fill_box_matches_per_voxel_reference() {
    let mut a = world();
    let mut b = world();
    let ops = [
        (VoxelPos::new(-10, -3, 5), VoxelPos::new(40, 20, 70), vox(1)),
        (VoxelPos::new(0, 0, 0), VoxelPos::new(8, 8, 8), vox(2)),
        (
            VoxelPos::new(-64, -64, -64),
            VoxelPos::new(32, 32, 32),
            vox(3),
        ),
        (
            VoxelPos::new(3, 3, 3),
            VoxelPos::new(13, 29, 11),
            Voxel::AIR,
        ),
        (
            VoxelPos::new(-120, -120, -120),
            VoxelPos::new(-95, -95, -95),
            vox(4),
        ),
    ];
    for (min, max, v) in ops {
        a.fill_box(min, max, v);
        for z in min.0.z.max(-100)..max.0.z.min(100) {
            for y in min.0.y.max(-100)..max.0.y.min(100) {
                for x in min.0.x.max(-100)..max.0.x.min(100) {
                    b.set(VoxelPos::new(x, y, z), v);
                }
            }
        }
    }
    assert_eq!(a.content_hash(), b.content_hash());
    for z in (-100..100).step_by(3) {
        for y in (-100..100).step_by(3) {
            for x in -100..100 {
                let p = VoxelPos::new(x, y, z);
                assert_eq!(a.get(p), b.get(p), "{p:?}");
            }
        }
    }
}

#[test]
fn fill_box_uses_uniform_bricks_and_removes_empty_chunks() {
    let mut w = world();
    w.fill_box(VoxelPos::new(0, 0, 0), VoxelPos::new(64, 64, 64), vox(1));
    let s = w.stats();
    assert_eq!(s.chunks, 8);
    assert_eq!(s.bricks_by_kind, [8 * 64, 0, 0]);
    w.fill_box(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(64, 64, 64),
        Voxel::AIR,
    );
    assert_eq!(w.chunk_count(), 0);
    // Dirty flags of removed chunks are not lost.
    assert_eq!(w.take_dirty_bricks().len(), 512);
    assert!(w.take_dirty_bricks().is_empty());
}

#[test]
fn dirty_tracking_is_sorted_deduped_and_cleared() {
    let mut w = world();
    assert!(w.take_dirty_bricks().is_empty());
    w.set(VoxelPos::new(40, 0, 0), vox(1));
    w.set(VoxelPos::new(-1, 0, 0), vox(1));
    w.set(VoxelPos::new(41, 1, 1), vox(1)); // same brick as the first
    w.set(VoxelPos::new(0, 17, 0), vox(1));
    let dirty = w.take_dirty_bricks();
    assert_eq!(
        dirty,
        vec![
            BrickPos::new(-1, 0, 0),
            BrickPos::new(0, 2, 0),
            BrickPos::new(5, 0, 0)
        ]
    );
    assert!(w.take_dirty_bricks().is_empty());
    // A no-op write does not dirty anything.
    w.set(VoxelPos::new(40, 0, 0), vox(1));
    assert!(w.take_dirty_bricks().is_empty());
    // Chunk goes dirty again after being clean.
    w.set(VoxelPos::new(40, 0, 0), vox(2));
    assert_eq!(w.take_dirty_bricks(), vec![BrickPos::new(5, 0, 0)]);
    // Removed chunk keeps its flags.
    w.set(VoxelPos::new(40, 0, 0), Voxel::AIR);
    w.set(VoxelPos::new(41, 1, 1), Voxel::AIR);
    w.compact();
    assert_eq!(w.take_dirty_bricks(), vec![BrickPos::new(5, 0, 0)]);
    assert!(w.chunk(VoxelPos::new(40, 0, 0).chunk()).is_none());
}

#[test]
fn set_brick_fast_path() {
    let mut w = world();
    assert!(w.set_brick(BrickPos::new(1, 2, 3), Brick::Uniform(vox(5))));
    assert_eq!(w.get(VoxelPos::new(8, 16, 24)), vox(5));
    assert_eq!(w.get(VoxelPos::new(15, 23, 31)), vox(5));
    assert_eq!(w.get(VoxelPos::new(16, 23, 31)), Voxel::AIR);
    assert_eq!(w.take_dirty_bricks(), vec![BrickPos::new(1, 2, 3)]);
    assert!(matches!(w.brick(BrickPos::new(1, 2, 3)), Brick::Uniform(v) if *v == vox(5)));
    // Outside bounds / partially outside is rejected.
    assert!(!w.set_brick(BrickPos::new(100, 0, 0), Brick::Uniform(vox(1))));
    // Setting an air brick removes the now-empty chunk.
    assert!(w.set_brick(BrickPos::new(1, 2, 3), Brick::Uniform(Voxel::AIR)));
    assert_eq!(w.chunk_count(), 0);
    assert_eq!(w.take_dirty_bricks(), vec![BrickPos::new(1, 2, 3)]);
    // Missing chunks read as a uniform air brick.
    assert!(w.brick(BrickPos::new(-7, 3, 3)).is_all_air());
}

#[test]
fn edit_sphere_carves_and_reports() {
    let mut w = world();
    w.fill_box(
        VoxelPos::new(-50, -50, -50),
        VoxelPos::new(50, 50, 50),
        vox(1),
    );
    w.take_dirty_bricks();
    let center = Vec3::new(0.0, 0.0, 0.0);
    let n = w.edit_sphere(center, 1.0, |_, _| Voxel::AIR);
    assert!(
        n > 3000 && n < 5000,
        "sphere of r=10 voxels has ~4189 voxels, got {n}"
    );
    let mut air = 0;
    for z in -20..20 {
        for y in -20..20 {
            for x in -20..20 {
                let p = VoxelPos::new(x, y, z);
                let d = (p.center_world_m() - center).length();
                if d <= 1.0 {
                    assert_eq!(w.get(p), Voxel::AIR, "{p:?}");
                    air += 1;
                } else {
                    assert_eq!(w.get(p), vox(1), "{p:?}");
                }
            }
        }
    }
    assert_eq!(air, n);
    let dirty = w.take_dirty_bricks();
    assert!(!dirty.is_empty() && dirty.len() <= 64);
    // Idempotent: nothing changes the second time, nothing becomes dirty.
    assert_eq!(w.edit_sphere(center, 1.0, |_, _| Voxel::AIR), 0);
    assert!(w.take_dirty_bricks().is_empty());
    // Placing into air creates chunks; the callback sees old voxels and positions.
    let mut seen = 0;
    w.edit_sphere(Vec3::new(500.0, 500.0, 500.0), 5.0, |_, _| {
        seen += 1;
        vox(9)
    });
    assert_eq!(seen, 0, "entirely out of bounds");
    w.edit_sphere(Vec3::new(8.0, 8.0, 8.0), 0.3, |p, old| {
        assert_eq!(old, Voxel::AIR);
        assert!(p.0.cmpge(IVec3::splat(40)).all());
        vox(9)
    });
    assert_eq!(w.get(VoxelPos::new(80, 80, 80)), vox(9));
}

#[test]
fn edit_sphere_clipped_by_bounds_and_prunes_chunks() {
    let mut w = world();
    w.edit_sphere(Vec3::new(9.9, 0.0, 0.0), 0.5, |_, _| vox(1));
    assert_eq!(w.get(VoxelPos::new(99, 0, 0)), vox(1));
    assert_eq!(w.get(VoxelPos::new(100, 0, 0)), Voxel::AIR);
    w.edit_sphere(Vec3::new(9.9, 0.0, 0.0), 0.7, |_, _| Voxel::AIR);
    assert_eq!(w.chunk_count(), 0);
}

#[test]
fn content_hash_ignores_representation_and_history() {
    let mut a = world();
    let mut b = world();
    a.fill_box(VoxelPos::new(0, 0, 0), VoxelPos::new(16, 16, 16), vox(1));
    for z in 0..16 {
        for y in 0..16 {
            for x in 0..16 {
                b.set(VoxelPos::new(x, y, z), vox(1));
            }
        }
    }
    b.set(VoxelPos::new(99, 99, 99), vox(2));
    b.set(VoxelPos::new(99, 99, 99), Voxel::AIR); // leaves an allocated, all-air chunk
    assert_eq!(a.content_hash(), b.content_hash());
    b.set(VoxelPos::new(3, 3, 3), vox(2));
    assert_ne!(a.content_hash(), b.content_hash());
}

#[test]
fn stats_count_kinds() {
    let mut w = world();
    w.set(VoxelPos::new(1, 1, 1), vox(1));
    let s = w.stats();
    assert_eq!(s.chunks, 1);
    assert_eq!(s.bricks_by_kind, [63, 1, 0]);
    assert!(s.memory_bytes > 1000);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]
    #[test]
    fn random_ops_match_hashmap_reference(
        ops in proptest::collection::vec((-40i32..40, -40i32..40, -40i32..40, 0u16..5, 0u8..3), 0..400)
    ) {
        let mut w = world();
        let mut reference: HashMap<(i32, i32, i32), Voxel> = HashMap::new();
        for (x, y, z, m, kind) in ops {
            let p = VoxelPos::new(x, y, z);
            match kind {
                0 | 1 => {
                    w.set(p, vox(m));
                    reference.insert((x, y, z), vox(m));
                }
                _ => {
                    let q = VoxelPos::new(x + 9, y + 5, z + 12);
                    w.fill_box(p, q, vox(m));
                    for zz in z..z + 12 { for yy in y..y + 5 { for xx in x..x + 9 {
                        reference.insert((xx, yy, zz), vox(m));
                    }}}
                }
            }
        }
        w.compact();
        for z in -40..60 { for y in -40..50 { for x in -40..60 {
            let want = reference.get(&(x, y, z)).copied().unwrap_or(Voxel::AIR);
            prop_assert_eq!(w.get(VoxelPos::new(x, y, z)), want);
        }}}
    }
}
