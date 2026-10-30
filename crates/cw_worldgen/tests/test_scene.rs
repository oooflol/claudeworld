//! Tests for the M1 test scene generator.

#![allow(clippy::expect_used)] // test helpers are not `#[test]` fns

use cw_core::coords::VoxelPos;
use cw_data::MaterialRegistry;
use cw_voxel::{Voxel, VoxelWorld};
use cw_worldgen::{WorldgenError, generate};

fn registry() -> MaterialRegistry {
    MaterialRegistry::load_bundled().expect("bundled materials load")
}

fn name_of(reg: &MaterialRegistry, v: Voxel) -> &str {
    reg.get(v.material()).map_or("?", |m| m.name.as_str())
}

/// Highest non-air voxel y in a column, or `None` for an empty column.
fn top_y(w: &VoxelWorld, x: i32, z: i32) -> Option<i32> {
    (0..1024)
        .rev()
        .find(|&y| !w.get(VoxelPos::new(x, y, z)).is_air())
}

/// Top of the solid terrain (skipping water above it).
fn terrain_top(w: &VoxelWorld, reg: &MaterialRegistry, x: i32, z: i32) -> Option<i32> {
    let water = reg.id_of("water")?;
    (0..1024).rev().find(|&y| {
        let m = w.get(VoxelPos::new(x, y, z)).material();
        m != water && m.index() != 0
    })
}

#[test]
fn small_scene_has_expected_materials_at_known_depths() {
    let reg = registry();
    let w = generate(&reg, 1234, (32.0, 32.0)).expect("generate");
    assert_eq!(w.bounds().size().x, 320);
    assert_eq!(w.bounds().size().y, 1024);

    let mut seen = std::collections::BTreeSet::new();
    let mut checked_soil_columns = 0;
    for z in (0..320).step_by(3) {
        for x in (0..320).step_by(3) {
            let top = terrain_top(&w, &reg, x, z).expect("every column has terrain");
            let at = |depth: i32| name_of(&reg, w.get(VoxelPos::new(x, top - depth, z))).to_owned();
            seen.insert(at(0));
            let surface = at(0);
            if surface == "topsoil" {
                checked_soil_columns += 1;
                // topsoil 0.3 m, loam to 1.8 m (carve pockets start at 0.3 m depth + 3 voxels).
                assert_eq!(at(1), "topsoil");
                assert_eq!(at(2), "topsoil");
                assert_eq!(at(3), "loam");
                assert_eq!(at(17), "loam");
                // Deep below the surface it is always granite (granite starts at 10-18 m).
                assert_eq!(at(190), "granite", "({x},{z})");
                assert_ne!(at(19), "loam");
            } else {
                assert!(
                    surface == "sand" || surface == "gravel",
                    "unexpected surface {surface}"
                );
                assert_eq!(at(14), surface);
                assert_eq!(at(190), "granite");
            }
            for d in [10, 30, 60, 100, 150] {
                seen.insert(at(d));
            }
        }
    }
    assert!(
        checked_soil_columns > 100,
        "hills must have soil: {checked_soil_columns}"
    );
    for expected in [
        "topsoil",
        "loam",
        "sandstone",
        "limestone",
        "granite",
        "sand",
    ] {
        assert!(seen.contains(expected), "{expected} missing, saw {seen:?}");
    }
    // The valley is flooded: some column has water on top, water sits at the 26 m level.
    let mut water_columns = 0;
    for z in 0..320 {
        let x = 160;
        if let Some(top) = top_y(&w, x, z)
            && name_of(&reg, w.get(VoxelPos::new(x, top, z))) == "water"
        {
            assert_eq!(top, 259, "water surface at 26 m");
            water_columns += 1;
        }
    }
    assert!(
        water_columns > 5,
        "valley lake expected, got {water_columns}"
    );
    // Everything above the height budget is air.
    assert!((0..320).all(|x| w.get(VoxelPos::new(x, 1023, 100)).is_air()));
}

#[test]
fn strata_bands_alternate_with_depth() {
    let reg = registry();
    let w = generate(&reg, 7, (32.0, 32.0)).expect("generate");
    let mut transitions = 0;
    for (x, z) in [(40, 40), (200, 80), (100, 250), (250, 250)] {
        let top = terrain_top(&w, &reg, x, z).expect("terrain");
        let mut last = String::new();
        for depth in 20..100 {
            let n = name_of(&reg, w.get(VoxelPos::new(x, top - depth, z))).to_owned();
            if n != last
                && !last.is_empty()
                && n != "granite"
                && last != "granite"
                && n != "air"
                && last != "air"
            {
                transitions += 1;
            }
            last = n;
        }
    }
    assert!(
        transitions >= 4,
        "bands should be visible, got {transitions} transitions"
    );
}

#[test]
fn structure_exists_in_a_larger_scene() {
    let reg = registry();
    let w = generate(&reg, 99, (80.0, 80.0)).expect("generate");
    let oak = reg.id_of("oak_wood").expect("oak");
    let (mut oak_count, mut granite_above_ground) = (0, 0);
    // The structure stands on a pad around (20 m, 20 m).
    for z in 50..350 {
        for x in 50..350 {
            let top = top_y(&w, x, z).expect("column");
            for y in (top - 60).max(0)..=top {
                if w.get(VoxelPos::new(x, y, z)).material() == oak {
                    oak_count += 1;
                }
            }
        }
    }
    let gid = reg.id_of("granite").expect("granite");
    let cz = 200;
    // Pad ground level, measured beside the structure.
    let ground = terrain_top(&w, &reg, 200, 240).expect("pad");
    for y in ground + 1..ground + 40 {
        for x in 250..320 {
            if w.get(VoxelPos::new(x, y, cz)).material() == gid {
                granite_above_ground += 1;
            }
        }
    }
    assert!(
        oak_count > 1000,
        "timber frame expected, got {oak_count} oak voxels"
    );
    assert!(
        granite_above_ground > 100,
        "arch expected, got {granite_above_ground}"
    );
}

#[test]
fn deterministic_for_any_thread_count() {
    let reg = registry();
    let hash_with = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool");
        pool.install(|| {
            generate(&reg, 42, (48.0, 40.0))
                .expect("generate")
                .content_hash()
        })
    };
    let h1 = hash_with(1);
    assert_eq!(h1, hash_with(2));
    assert_eq!(h1, hash_with(7));
    let other_seed = generate(&reg, 43, (48.0, 40.0))
        .expect("generate")
        .content_hash();
    assert_ne!(h1, other_seed, "seed must change the world");
}

#[test]
fn rejects_bad_input() {
    let reg = registry();
    assert!(matches!(
        generate(&reg, 1, (0.0, 10.0)),
        Err(WorldgenError::InvalidSize(..))
    ));
    assert!(matches!(
        generate(&reg, 1, (f32::NAN, 10.0)),
        Err(WorldgenError::InvalidSize(..))
    ));
    assert!(matches!(
        generate(&reg, 1, (10.0, 1e9)),
        Err(WorldgenError::InvalidSize(..))
    ));
}
