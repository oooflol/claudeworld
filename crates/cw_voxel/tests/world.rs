//! Integration tests for `VoxelWorld`: get/set, bulk edits, dirty tracking, hashing.

use cw_core::coords::{BrickPos, ChunkPos, VoxelPos};
use cw_core::glam::{IVec3, Vec3};
use cw_core::ids::MaterialId;
use cw_voxel::{
    Brick, Chunk, ChunkSlot, UnloadedPolicy, Voxel, VoxelBounds, VoxelWorld, raycast_with,
};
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
    assert!(matches!(&*w.brick(BrickPos::new(1, 2, 3)), Brick::Uniform(v) if *v == vox(5)));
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

fn uniform_chunk(m: u16) -> Chunk {
    Chunk::from_bricks(std::array::from_fn(|_| Brick::Uniform(vox(m))))
}

#[test]
fn uniform_chunk_round_trip_promote_and_demote() {
    let mut w = world();
    let cp = ChunkPos::new(1, 0, 0);
    assert!(!w.is_loaded(cp));
    assert!(w.insert_chunk(cp, uniform_chunk(7)));
    assert!(w.is_loaded(cp));
    assert!(matches!(w.slot(cp), Some(ChunkSlot::Uniform(v)) if *v == vox(7)));
    assert!(w.chunk(cp).is_none(), "a single-value chunk has no Chunk");
    assert_eq!(w.get(VoxelPos::new(40, 5, 31)), vox(7));
    assert_eq!(w.chunk_count(), 1);
    let s = w.stats();
    assert_eq!((s.chunks, s.uniform_chunks, s.air_chunks), (1, 1, 0));
    assert_eq!(s.bricks_by_kind, [0, 0, 0]);
    assert!(
        s.memory_bytes < 1024,
        "a uniform chunk costs about 16 bytes"
    );

    // Writing the same value is not an edit; a different value promotes the chunk.
    assert!(w.set(VoxelPos::new(40, 5, 31), vox(7)));
    assert!(matches!(w.slot(cp), Some(ChunkSlot::Uniform(_))));
    assert!(!w.is_modified(cp));
    assert!(w.set(VoxelPos::new(40, 5, 31), vox(2)));
    assert!(matches!(w.slot(cp), Some(ChunkSlot::Mixed(_))));
    assert!(w.is_modified(cp));
    assert_eq!(w.get(VoxelPos::new(40, 5, 31)), vox(2));
    assert_eq!(w.get(VoxelPos::new(41, 5, 31)), vox(7));

    // Undoing the edit and compacting demotes it again, content unchanged.
    let before = w.content_hash();
    w.set(VoxelPos::new(40, 5, 31), vox(7));
    w.compact();
    assert!(matches!(w.slot(cp), Some(ChunkSlot::Uniform(v)) if *v == vox(7)));
    let mut reference = world();
    reference.fill_box(VoxelPos::new(32, 0, 0), VoxelPos::new(64, 32, 32), vox(7));
    assert_eq!(w.content_hash(), reference.content_hash());
    assert_ne!(w.content_hash(), before);

    // The chunk comes back out unchanged.
    let out = w.remove_chunk(cp).expect("loaded");
    assert_eq!(out.uniform_value(), Some(vox(7)));
    assert!(!w.is_loaded(cp));
    assert!(w.remove_chunk(cp).is_none());
}

#[test]
fn insert_chunk_is_dirty_but_not_modified() {
    let mut w = world();
    let cp = ChunkPos::new(0, 0, 0);
    let mut chunk = Chunk::new();
    chunk.set(cw_core::glam::UVec3::new(3, 4, 5), vox(2));
    chunk.set(cw_core::glam::UVec3::new(31, 31, 31), vox(3));
    assert_ne!(chunk.dirty(), 0);
    w.insert_chunk(cp, chunk);
    assert!(!w.is_modified(cp));
    assert!(w.take_modified().is_empty());
    let deltas = w.take_dirty_chunks(usize::MAX);
    assert_eq!(deltas.len(), 1);
    assert_eq!(deltas[0].pos, cp);
    assert_eq!(
        deltas[0].bricks, !0u64,
        "all 64 bricks are dirty for the renderer"
    );
    assert!(deltas[0].structural);
    assert!(w.take_dirty_chunks(usize::MAX).is_empty());

    // An edit is both dirty and modified.
    w.set(VoxelPos::new(1, 1, 1), vox(4));
    assert!(w.is_modified(cp));
    let deltas = w.take_dirty_chunks(usize::MAX);
    assert_eq!(deltas.len(), 1);
    assert_eq!(deltas[0].bricks, 1);
    assert!(!deltas[0].structural);
    assert_eq!(w.take_modified(), vec![cp]);
    assert!(!w.is_modified(cp));
    w.mark_modified(cp);
    assert_eq!(w.modified_count(), 1);
    w.clear_modified(cp);
    assert_eq!(w.modified_count(), 0);

    // Removing tells the renderer, and is not an edit.
    w.remove_chunk(cp);
    let deltas = w.take_dirty_chunks(usize::MAX);
    assert_eq!(deltas.len(), 1);
    assert!(deltas[0].structural);
    assert!(w.take_modified().is_empty());

    // Chunks outside the bounds are rejected.
    assert!(!w.insert_chunk(ChunkPos::new(100, 0, 0), uniform_chunk(1)));
    assert!(!w.is_loaded(ChunkPos::new(100, 0, 0)));
}

#[test]
fn every_edit_api_marks_modified_and_air_chunks_stay_loaded() {
    let mut w = world();
    w.set(VoxelPos::new(1, 1, 1), vox(1));
    w.fill_box(VoxelPos::new(32, 0, 0), VoxelPos::new(40, 8, 8), vox(2));
    w.edit_sphere(Vec3::new(-3.0, 0.5, 0.5), 0.4, |_, _| vox(3));
    w.set_brick(BrickPos::new(0, 8, 0), Brick::Uniform(vox(4)));
    let m = w.take_modified();
    assert_eq!(
        m,
        vec![
            ChunkPos::new(-2, 0, 0),
            ChunkPos::new(-1, 0, 0),
            ChunkPos::new(0, 0, 0),
            ChunkPos::new(0, 2, 0),
            ChunkPos::new(1, 0, 0)
        ]
    );
    // A no-op edit does not mark anything.
    w.fill_box(VoxelPos::new(32, 0, 0), VoxelPos::new(40, 8, 8), vox(2));
    assert!(w.take_modified().is_empty());
    // Digging a chunk empty leaves a loaded air chunk that is still modified (it must be saved).
    w.fill_box(VoxelPos::new(32, 0, 0), VoxelPos::new(40, 8, 8), Voxel::AIR);
    let cp = ChunkPos::new(1, 0, 0);
    assert!(w.is_loaded(cp) && w.is_modified(cp));
    assert!(matches!(w.slot(cp), Some(ChunkSlot::Uniform(v)) if *v == Voxel::AIR));
    assert_eq!(w.chunk_count() + 1, w.loaded_chunk_count());
    assert_eq!(w.stats().air_chunks, 1);
}

#[test]
fn unloaded_is_not_air_for_raycast_and_edits() {
    let mut w = world();
    let is_hit = |v: Voxel| v != Voxel::AIR;
    let origin = Vec3::new(0.55, 0.55, 0.55);
    let dir = Vec3::X;
    // Nothing is loaded: the default policy sees air, the strict one stops immediately.
    assert!(raycast_with(&w, origin, dir, 8.0, is_hit, UnloadedPolicy::Air).is_none());
    let hit = raycast_with(&w, origin, dir, 8.0, is_hit, UnloadedPolicy::Hit).expect("hit");
    assert_eq!(hit.voxel.chunk(), ChunkPos::new(0, 0, 0));
    assert_eq!(hit.distance_m, 0.0);
    // Loaded air chunks are passable; the ray stops at the first unloaded one.
    w.mark_loaded_air(ChunkPos::new(0, 0, 0));
    assert!(!w.mark_loaded_air(ChunkPos::new(0, 0, 0)));
    let hit = raycast_with(&w, origin, dir, 8.0, is_hit, UnloadedPolicy::Hit).expect("hit");
    assert_eq!(hit.voxel, VoxelPos::new(32, 5, 5));
    assert_eq!(hit.normal, IVec3::new(-1, 0, 0));
    assert!((hit.distance_m - 2.65).abs() < 1e-4);
    assert_eq!(hit.previous, VoxelPos::new(31, 5, 5));
    // Real solids in a loaded chunk still win when they come first.
    w.set(VoxelPos::new(10, 5, 5), vox(1));
    let hit = raycast_with(&w, origin, dir, 8.0, is_hit, UnloadedPolicy::Hit).expect("hit");
    assert_eq!(hit.voxel, VoxelPos::new(10, 5, 5));
    // Edits into unloaded chunks are refused when the world is strict.
    w.set_edits_need_loaded(true);
    assert!(!w.set(VoxelPos::new(40, 0, 0), vox(1)));
    w.fill_box(VoxelPos::new(32, 0, 0), VoxelPos::new(64, 8, 8), vox(1));
    assert_eq!(
        w.edit_sphere(Vec3::new(4.5, 0.5, 0.5), 0.5, |_, _| vox(2)),
        0
    );
    assert!(!w.is_loaded(ChunkPos::new(1, 0, 0)));
    assert!(
        w.set(VoxelPos::new(11, 5, 5), vox(1)),
        "loaded chunks still edit"
    );
}

#[test]
fn dirty_chunk_limit_keeps_the_rest_pending() {
    let mut w = world();
    for x in 0..5 {
        w.insert_chunk(ChunkPos::new(x - 2, 0, 0), uniform_chunk(1));
    }
    let first = w.take_dirty_chunks(2);
    assert_eq!(first.len(), 2);
    assert_eq!(first[0].pos, ChunkPos::new(-2, 0, 0));
    let rest = w.take_dirty_chunks(usize::MAX);
    assert_eq!(rest.len(), 3);
    assert_eq!(rest[0].pos, ChunkPos::new(0, 0, 0));
}

#[test]
fn edited_chunk_log_is_sorted_deduplicated_and_cleared() {
    let mut w = world();
    assert!(w.take_edited_chunks().is_empty());
    w.set(VoxelPos::new(40, 0, 0), vox(1));
    w.set(VoxelPos::new(41, 0, 0), vox(1));
    w.set(VoxelPos::new(0, 0, 0), vox(1));
    w.set(VoxelPos::new(0, 0, 0), vox(1)); // unchanged: not logged again
    w.edit_sphere(Vec3::new(-3.25, 1.65, 1.65), 0.25, |_, _| vox(2));
    let log = w.take_edited_chunks();
    assert_eq!(
        log,
        vec![
            ChunkPos::new(-2, 0, 0),
            ChunkPos::new(-1, 0, 0),
            ChunkPos::new(0, 0, 0),
            ChunkPos::new(1, 0, 0)
        ]
    );
    assert!(w.take_edited_chunks().is_empty());
    // Independent of the save tracker.
    assert!(w.is_modified(ChunkPos::new(1, 0, 0)));
}
