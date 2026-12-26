//! Tests for the world plan and the chunk generator on a small world.

#![allow(clippy::expect_used)]

use cw_core::coords::ChunkPos;
use cw_core::glam::UVec3;
use cw_data::MaterialRegistry;
use cw_voxel::{BrickArray, Chunk, ChunkSource, Voxel};
use cw_worldgen::{
    FLAG_CHANNEL, FLAG_LAKE, FLAG_OCEAN, PlanChunkSource, WorldConfig, WorldPlan, WorldgenData,
};
use std::sync::{Arc, OnceLock};

struct Fixture {
    registry: MaterialRegistry,
    data: WorldgenData,
    plan: Arc<WorldPlan>,
    source: PlanChunkSource,
}

fn config() -> WorldConfig {
    WorldConfig {
        seed: 7,
        size_m: (1536.0, 1536.0),
        ..WorldConfig::default()
    }
}

fn fixture() -> &'static Fixture {
    static F: OnceLock<Fixture> = OnceLock::new();
    F.get_or_init(|| {
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let data = WorldgenData::load_bundled(&registry).expect("data");
        let plan = Arc::new(WorldPlan::generate(&config(), &registry, &data).expect("plan"));
        let source = PlanChunkSource::new(plan.clone(), &registry, &data).expect("source");
        Fixture {
            registry,
            data,
            plan,
            source,
        }
    })
}

fn chunk_hash(c: &Option<Chunk>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    let Some(c) = c else { return h };
    let mut arr: BrickArray = [Voxel::AIR; 512];
    for (_, b) in c.bricks() {
        b.write_to(&mut arr);
        for v in &arr {
            h = (h ^ u64::from(v.raw())).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn in_pool<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("pool")
        .install(f)
}

/// Chunks around the island centre covering surface, sea and deep rock.
fn sample_chunks() -> Vec<ChunkPos> {
    let mut v = Vec::new();
    for cz in (100..380).step_by(37) {
        for cx in (90..380).step_by(41) {
            for cy in [3, 12, 22, 26, 30, 40, 60] {
                v.push(ChunkPos::new(cx, cy, cz));
            }
        }
    }
    v
}

#[test]
fn plan_is_deterministic_across_runs_and_thread_counts() {
    let f = fixture();
    let a = f.plan.content_hash();
    for threads in [1, 2, 8] {
        let again = in_pool(threads, || {
            WorldPlan::generate(&config(), &f.registry, &f.data).expect("plan")
        });
        assert_eq!(again.content_hash(), a, "{threads} threads");
    }
    let other = WorldPlan::generate(
        &WorldConfig {
            seed: 8,
            ..config()
        },
        &f.registry,
        &f.data,
    )
    .expect("plan");
    assert_ne!(other.content_hash(), a);
}

#[test]
fn chunks_are_deterministic_across_runs_and_thread_counts() {
    let f = fixture();
    let pos = sample_chunks();
    let reference: Vec<u64> = pos
        .iter()
        .map(|&p| chunk_hash(&f.source.generate_chunk(p)))
        .collect();
    assert!(
        reference.iter().any(|&h| h != 0xcbf2_9ce4_8422_2325),
        "some chunks are non-empty"
    );
    for threads in [1, 2, 8] {
        let got: Vec<u64> = in_pool(threads, || {
            use rayon::prelude::*;
            pos.par_iter()
                .map(|&p| chunk_hash(&f.source.generate_chunk(p)))
                .collect()
        });
        assert_eq!(got, reference, "{threads} threads");
    }
}

#[test]
fn plan_roundtrips_through_a_file_and_rejects_corruption() {
    let f = fixture();
    let dir = std::env::temp_dir().join(format!("cw_plan_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let path = dir.join("plan.cwplan");
    f.plan.save(&path).expect("save");
    let loaded = WorldPlan::load(&path).expect("load");
    assert_eq!(loaded.content_hash(), f.plan.content_hash());
    assert_eq!(loaded.config(), f.plan.config());
    assert!((loaded.height_m(700.0, 800.0) - f.plan.height_m(700.0, 800.0)).abs() < 1e-6);

    let mut bytes = std::fs::read(&path).expect("read");
    bytes.truncate(bytes.len() / 2);
    std::fs::write(&path, &bytes).expect("write");
    assert!(WorldPlan::load(&path).is_err());
    bytes[0] ^= 0xFF;
    std::fs::write(&path, &bytes).expect("write");
    assert!(WorldPlan::load(&path).is_err());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn edges_are_ocean_and_the_world_has_land_rivers_and_biomes() {
    let f = fixture();
    let g = f.plan.height_grid();
    let sea = config().sea_level_m;
    for i in 0..g.w {
        assert!(g.at(i, 0) < sea && g.at(i, g.h - 1) < sea);
        assert!(g.at(0, i) < sea && g.at(g.w - 1, i) < sea);
    }
    let s = f.plan.summary();
    assert!(s.land_percent > 20.0 && s.ocean_percent > 10.0, "{s}");
    assert!(s.river_length_km > 1.0, "{s}");
    assert!(
        s.max_height_m <= 450.5 && s.min_height_m >= 40.0 - 1.0,
        "{s}"
    );
    let used: std::collections::BTreeSet<u8> = f.plan.biome_grid().data.iter().copied().collect();
    assert!(used.len() >= 4, "several biomes expected, got {used:?}");
}

#[test]
fn rivers_descend_monotonically_to_lakes_or_the_sea() {
    let f = fixture();
    let p = &f.plan;
    let (w, h) = p.cells();
    let flags = p.flags_grid();
    let water = p.water_grid();
    let flow = p.flow_to_grid();
    let mut checked = 0;
    for c in 0..w * h {
        if flags.data[c] & FLAG_CHANNEL == 0 {
            continue;
        }
        let r = flow.data[c] as usize;
        assert_ne!(r, c, "a channel cell must drain somewhere");
        let (a, b) = (water.data[c], water.data[r]);
        assert!(!a.is_nan(), "channel cell {c} has no water");
        if !b.is_nan() {
            assert!(
                a + 1e-3 >= b,
                "water rises downstream at cell {c}: {a} -> {b}"
            );
        } else {
            // Only sink cells may be dry receivers.
            assert!(flags.data[r] & (FLAG_OCEAN | FLAG_LAKE) == 0 || !b.is_nan());
        }
        let bed = p.height_grid().data[c];
        assert!(bed < a, "bed above water at cell {c}");
        checked += 1;
    }
    assert!(
        checked > 100,
        "expected a river network, found {checked} channel cells"
    );
}

#[test]
fn chunks_above_terrain_are_none_and_below_are_solid() {
    let f = fixture();
    assert!(
        f.source
            .generate_chunk(ChunkPos::new(200, 159, 200))
            .is_none()
    );
    assert!(f.source.generate_chunk(ChunkPos::new(-1, 10, 10)).is_none());
    let deep = f
        .source
        .generate_chunk(ChunkPos::new(200, 1, 200))
        .expect("deep rock exists");
    assert!(!deep.get(UVec3::new(5, 5, 5)).is_air());
    // Generated chunks are clean: not yet edited, nothing dirty.
    assert_eq!(deep.version(), 0);
    assert_eq!(deep.dirty(), 0);
}

#[test]
fn ocean_columns_hold_water_up_to_sea_level() {
    let f = fixture();
    let sea = config().sea_level_m;
    let water = f.registry.id_of("water").expect("water");
    // The south-west corner is open sea.
    let (xm, zm) = (60.0, 60.0);
    let ground = f.source.surface_height_m(xm, zm);
    assert!(ground < sea - 5.0, "corner is deep sea: {ground}");
    let (vx, vz) = ((xm * 10.0) as i32, (zm * 10.0) as i32);
    let top_water_j = (sea * 10.0 - 0.5).floor() as i32;
    let pos = |j: i32| ChunkPos::new(vx.div_euclid(32), j.div_euclid(32), vz.div_euclid(32));
    let at = |j: i32| {
        f.source.generate_chunk(pos(j)).map_or(Voxel::AIR, |c| {
            c.get(UVec3::new(
                vx.rem_euclid(32) as u32,
                j.rem_euclid(32) as u32,
                vz.rem_euclid(32) as u32,
            ))
        })
    };
    assert_eq!(at(top_water_j).material(), water);
    assert!(at(top_water_j + 1).is_air());
    assert!(!at((ground * 10.0) as i32 - 3).is_air());
}

#[test]
fn chunk_borders_are_seamless() {
    let f = fixture();
    // Terrain heights: the top solid voxel of border columns of neighbouring chunks agrees with the
    // surface function and changes by only a few voxels across the border. Strata and caves:
    // the rate of material changes across the border matches the rate inside the chunk.
    let (mut across, mut inside, mut samples) = (0usize, 0usize, 0usize);
    for &(cx, cz) in &[(120, 130), (200, 210), (230, 150), (160, 240)] {
        for cy in [1, 4, 8, 12] {
            let a = f.source.generate_chunk(ChunkPos::new(cx, cy, cz));
            let b = f.source.generate_chunk(ChunkPos::new(cx + 1, cy, cz));
            let (Some(a), Some(b)) = (a, b) else { continue };
            for lz in 0..32u32 {
                for ly in 0..32u32 {
                    samples += 1;
                    let last = a.get(UVec3::new(31, ly, lz));
                    let first = b.get(UVec3::new(0, ly, lz));
                    let mid_a = a.get(UVec3::new(15, ly, lz));
                    let mid_b = a.get(UVec3::new(16, ly, lz));
                    across += usize::from(last != first);
                    inside += usize::from(mid_a != mid_b);
                }
            }
        }
    }
    assert!(samples > 0);
    assert!(
        across <= inside * 2 + samples / 200,
        "border mismatch rate {across} vs interior {inside} of {samples}"
    );
    // Surface height continuity.
    for x in [300.0f32, 400.0, 500.0] {
        let h0 = f.source.surface_height_m(x, 600.0);
        let h1 = f.source.surface_height_m(x + 0.1, 600.0);
        assert!((h0 - h1).abs() < 0.9, "{h0} vs {h1}");
    }
}

#[test]
fn ores_exist_have_tonnage_and_only_replace_host_rock() {
    let f = fixture();
    let t = f.source.ore_tonnage();
    assert!(
        t.iter()
            .any(|o| o.name == "coal_seam" && o.bodies > 0 && o.tonnes > 0.0),
        "{t:?}"
    );
    assert!(
        t.iter().any(|o| o.material == "hematite" && o.bodies > 0),
        "{t:?}"
    );
    // Determinism of the enumeration.
    let again = PlanChunkSource::new(f.plan.clone(), &f.registry, &f.data).expect("source");
    assert_eq!(again.ore_tonnage(), t);
    // Ore voxels appear in generated chunks near a body.
    let ore_ids: Vec<_> = ["coal", "hematite"]
        .iter()
        .filter_map(|n| f.registry.id_of(n))
        .collect();
    let body = f
        .source
        .ore_bodies()
        .iter()
        .find(|b| b.centre[1] > 20.0)
        .expect("a body");
    let c = body.centre;
    let pos = ChunkPos::new(
        (c[0] / 3.2).floor() as i32,
        (c[1] / 3.2).floor() as i32,
        (c[2] / 3.2).floor() as i32,
    );
    let mut found = false;
    for dy in -1..=1 {
        for dx in -1..=1 {
            for dz in -1..=1 {
                if let Some(ch) =
                    f.source
                        .generate_chunk(ChunkPos::new(pos.0.x + dx, pos.0.y + dy, pos.0.z + dz))
                {
                    found |= ch
                        .bricks()
                        .any(|(_, b)| b.iter().any(|(_, v)| ore_ids.contains(&v.material())));
                }
            }
        }
    }
    assert!(found, "no ore voxel near the body at {c:?}");
}

#[test]
fn surface_materials_follow_the_biome_layers() {
    let f = fixture();
    // On dry land, the voxel under the surface is a soil, sand, gravel, snow or rock: never air
    // or water, and soil layers never appear below rock. The one exception is a cave mouth: air
    // the caves carved (the generator without caves has ground there), on steep ground only.
    let caves = &f.data.geology.caves;
    let steep = caves.mouth_slope.0.min(f.data.geology.cliffs.slope_start);
    let mut checked = 0;
    for x in (200..1300).step_by(97) {
        for z in (200..1300).step_by(89) {
            let (vx, vz): (i32, i32) = (x * 10, z * 10);
            let (xm, zm) = ((vx as f32 + 0.5) * 0.1, (vz as f32 + 0.5) * 0.1);
            let h = f.source.surface_height_m(xm, zm);
            if h < config().sea_level_m + 2.0 || !f.plan.water_level_m(xm, zm).is_nan() {
                continue;
            }
            let j = (h * 10.0 - 0.5).floor() as i32 - 1;
            let p = ChunkPos::new(vx.div_euclid(32), j.div_euclid(32), vz.div_euclid(32));
            let Some(ch) = f.source.generate_chunk(p) else {
                continue;
            };
            let v = ch.get(UVec3::new(
                vx.rem_euclid(32) as u32,
                j.rem_euclid(32) as u32,
                vz.rem_euclid(32) as u32,
            ));
            if v.is_air() {
                let bare = without_caves().generate_chunk(p).map(|c| {
                    c.get(UVec3::new(
                        vx.rem_euclid(32) as u32,
                        j.rem_euclid(32) as u32,
                        vz.rem_euclid(32) as u32,
                    ))
                });
                let slope = f.plan.slope(xm, zm);
                assert!(
                    bare.is_some_and(|b| !b.is_air()) && slope >= steep,
                    "hole under the surface at {x},{z} (plan slope {slope})"
                );
                continue;
            }
            checked += 1;
        }
    }
    assert!(checked > 10);
}

/// Surface-shell chunks (the chunks around the terrain) of a grid of columns, including water,
/// beds, soil layers, ores and caves near the surface.
fn surface_chunks() -> Vec<ChunkPos> {
    let f = fixture();
    let mut v = Vec::new();
    for cz in (60..460).step_by(29) {
        for cx in (60..460).step_by(31) {
            let top = f
                .source
                .surface_height_m((cx as f32 + 0.5) * 3.2, (cz as f32 + 0.5) * 3.2)
                .max(config().sea_level_m);
            let cy = (top / 3.2) as i32;
            for y in cy - 3..=cy + 1 {
                v.push(ChunkPos::new(cx, y, cz));
            }
        }
    }
    v
}

fn fold_hash(chunks: &[ChunkPos]) -> u64 {
    let f = fixture();
    chunks.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &p| {
        (h ^ chunk_hash(&f.source.generate_chunk(p))).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Recorded before the P2 generator optimisations (M2.5): the generator output must stay
/// bit-identical. Update only for an intentional content change, with a note in the commit.
/// Re-recorded for M2.5 task V4 (strata variation and dip, soil patches, flooded caves).
/// Re-recorded for M4 task E (stable soils: factor-of-safety thinning and smoother cohesionless
/// ground; cliffs, notches and cut banks). Re-recorded for M5 task C: the new `ash` material
/// shifts the ids of every material after it (the terrain itself is unchanged). Re-recorded for M5
/// task E: the new `foliage` material shifts the ids after `coal` (the terrain is unchanged).
/// Re-recorded for M6 task D: the new `berries` material shifts every id after `basalt` and the
/// forest biomes grow berry bushes on their ground (both recorded hashes changed).
/// Re-recorded for M7a task R2: the new `grass` and `wildflower` materials shift the ids of the materials
/// after them (ids follow sorted names); the terrain itself is unchanged.
/// Re-recorded for M7a task C: the forest biomes grow trees (the surface sample crosses forest;
/// the underground sample has no trees and keeps its value). Re-recorded for M7a task E: tall
/// trees get a 2 x 2 foot and lobed crowns (surface sample only). Re-recorded for the M7a
/// polish: the boreal biome grows tiered conifer crowns (surface sample only).
/// Re-recorded for M8 task A: the new `charcoal`, `iron_ingot`, `quicklime` and `slag` materials
/// shift the ids of the materials after them (ids follow sorted names); the terrain itself is
/// unchanged. Re-recorded for cw_flora Stage 2: the forest biomes grow procedural `cw_flora` trees
/// instead of the hardcoded ellipsoid and conifer crowns. Only the surface sample changed; the
/// underground sample (no trees) keeps its value. Re-recorded for flora materials (`flora.ron`):
/// the six new botanical materials shift sorted material ids and give conifers, birches and
/// willows their own wood and foliage materials. Re-recorded for the Stage 3 18-species biome
/// flora catalog: every vegetated biome gets a literature-grounded species mix (surface sample
/// only; the underground sample keeps its value). Re-recorded for biome `ground_cover`: vegetated
/// biomes carpet dry snow-free soil with noise-patched grass, wildflowers and ferns (surface
/// sample only; the underground sample keeps its value). Re-recorded for the regolith mantle: gentle
/// slopes (including terraced cut banks) keep a soil floor, so bedrock outcrops only on steep faces.
/// Re-recorded for Round-3 #4 (meso-scale cliffs): the staircase has per-step height and riser
/// jitter and cliff faces get cellular joint blocks and cracks, so cliff columns change (both
/// samples contain cliffs). Existing saves regenerate different terrain under their chunk diffs.
/// Re-recorded for Round-3 #4 strata (per-boundary lenses and local flexure): bed contacts and
/// the rock at depth moved in every sedimentary column.
/// Re-recorded for Round-4 #5 cliff polish (`face_shift_m` 1.1 -> 0.65, `step_jitter` 0.30 ->
/// 0.22): cliff faces are blockier and less jagged (both samples contain cliffs).
/// Re-recorded for Round-5 S2.1: stair input uses the province step: fins removed (the step
/// height no longer varies with a noise field; `face_shift_m` 1.1 and `step_jitter` 0.30 again).
/// Re-recorded for Round-5 Stage 3 (ADR 0009): `scattered_boulders` are physical props, stamped
/// into the voxels as granite faceted rocks on the surface (surface sample only; the underground
/// sample keeps its value).
/// Re-recorded for Round-5 Stage 5: the new `copper` material shifts the ids of the materials
/// after it (ids follow sorted names); the terrain itself is unchanged (with copper renamed to
/// sort last the old values still match).
/// Re-recorded for Round-8 Stage 2 caves (`caves.rs`): the ridged tunnel network with chambers,
/// flat floors and cliff grottoes replaces the old two-field caves, and the groundwater table
/// now follows the lowest nearby water (both samples change).
/// Re-recorded for Round-11 Stage 3: the new `roasted_berries` material shifts the ids of the
/// materials after it; the terrain itself is unchanged (with it renamed to sort last the old values
/// still match).
#[test]
fn chunk_content_hashes_match_the_recorded_values() {
    let sample = sample_chunks();
    let surface = surface_chunks();
    let got = [fold_hash(&sample), fold_hash(&surface)];
    let expected: [u64; 2] = [0xbe1fab4fbb1eecd4, 0x1b1b838f8d376c96];
    assert_eq!(got, expected);
}

/// No cave below open water keeps an air pocket: every voxel under a lake, river or sea surface
/// (with a margin for the voxel at the surface) is solid or water.
#[test]
fn caves_below_open_water_are_flooded() {
    let f = fixture();
    let (mut under_water, mut water_voxels_in_rock) = (0usize, 0usize);
    for p in sample_chunks().into_iter().chain(surface_chunks()) {
        let Some(chunk) = f.source.generate_chunk(p) else {
            continue;
        };
        for lz in (0..32).step_by(2) {
            for lx in (0..32).step_by(2) {
                let xm = ((p.0.x * 32 + lx) as f32 + 0.5) * 0.1;
                let zm = ((p.0.z * 32 + lz) as f32 + 0.5) * 0.1;
                let wl = f.plan.water_level_m(xm, zm);
                if wl.is_nan() {
                    continue;
                }
                let h = f.source.surface_height_m(xm, zm);
                for ly in 0..32 {
                    let ym = ((p.0.y * 32 + ly) as f32 + 0.5) * 0.1;
                    if ym >= wl - 0.3 {
                        continue;
                    }
                    let v = chunk.get(UVec3::new(lx as u32, ly as u32, lz as u32));
                    assert!(
                        !v.is_air(),
                        "air pocket below water at {xm},{ym},{zm} (surface {h})"
                    );
                    under_water += 1;
                    water_voxels_in_rock +=
                        usize::from(ym < h - 3.0 && v.material() == f.source.water_material());
                }
            }
        }
    }
    assert!(
        under_water > 10_000,
        "the sample must cover submerged ground"
    );
    assert!(
        water_voxels_in_rock > 0,
        "expected flooded caves under the water"
    );
}

/// Soil patches and the strata variation are visible in the data: some biome shows at least
/// three different surface materials across its plan cells.
#[test]
fn soil_patches_give_biomes_several_surface_materials() {
    use std::collections::BTreeSet;
    let f = fixture();
    let surface = f.source.surface_material_grid();
    let biomes = f.plan.biome_grid();
    let (w, h) = f.plan.cells();
    let mut per_biome: Vec<BTreeSet<u16>> = vec![BTreeSet::new(); f.plan.biome_names().len()];
    for c in 0..w * h {
        if f.plan.water_grid().at(c % w, c / w).is_nan() {
            per_biome[usize::from(biomes.at(c % w, c / w))].insert(surface[c]);
        }
    }
    let rich = per_biome.iter().filter(|s| s.len() >= 3).count();
    assert!(rich >= 2, "biome surface materials: {per_biome:?}");
}

/// The regolith mantle: on slopes below 0.45 (about 24 degrees, well under the 35 degree mantle
/// limit) bedrock almost never shows in the far surface map, which reads the same column
/// generator as the near chunks. Terraced cut banks used to expose strata there.
#[test]
fn gentle_slopes_are_mantled_in_the_surface_map() {
    let f = fixture();
    let (surface, _) = f.source.far_surface_grids();
    let rock: Vec<bool> = f
        .registry
        .iter()
        .map(|(_, m)| m.tags.iter().any(|t| t == "rock"))
        .collect();
    let (w, h) = f.plan.cells();
    let slopes = f.plan.slope_grid();
    let (mut gentle, mut bare) = (0usize, 0usize);
    for j in 0..h {
        for i in 0..w {
            let slope = slopes.at(i, j);
            if (0.1..0.45).contains(&slope) && f.plan.water_grid().at(i, j).is_nan() {
                gentle += 1;
                bare += usize::from(rock[usize::from(surface[j * w + i])]);
            }
        }
    }
    assert!(
        gentle > 1000,
        "the sample must hold gentle slopes: {gentle}"
    );
    assert!(
        bare * 100 <= gentle,
        "{bare} of {gentle} gentle cells show bedrock"
    );
}

/// The far canopy heights: positive somewhere in the forests, zero on water, consistent with
/// the surface material grid, and identical on a second call.
#[test]
fn far_canopy_heights_are_positive_in_forests_zero_on_water_and_deterministic() {
    let f = fixture();
    let (surface, canopy) = f.source.far_surface_grids();
    assert_eq!(surface, f.source.surface_material_grid());
    let (w, h) = f.plan.cells();
    assert_eq!(canopy.len(), w * h);
    assert!(canopy.iter().all(|&c| c.is_finite() && c >= 0.0));
    assert!(
        canopy.iter().any(|&c| c > 3.0),
        "some cell carries a forest canopy"
    );
    assert!(canopy.iter().all(|&c| c < 30.0), "no absurd canopy");
    for (c, &canopy_m) in canopy.iter().enumerate() {
        if !f.plan.water_grid().at(c % w, c / w).is_nan() {
            assert_eq!(canopy_m, 0.0, "canopy on water at cell {c}");
        }
    }
    assert_eq!(f.source.far_surface_grids().1, canopy);
}

/// Berry bushes (M6 task D, decision 2): the forest biomes carry them, they stand on dry ground
/// (never in the air or on water) and are a pure function of the position, so another
/// generation of the same chunk gives the same bushes.
#[test]
fn berry_bushes_stand_on_the_ground_of_forest_biomes() {
    let f = fixture();
    let berries = f.registry.id_of("berries").expect("berries");
    let water = f.source.water_material();
    let names = f.plan.biome_names();
    let forest: Vec<u8> = (0..names.len())
        .filter(|&i| {
            f.data
                .biomes
                .biomes
                .iter()
                .any(|b| b.name == names[i] && b.berry_bushes.is_some())
        })
        .map(|i| i as u8)
        .collect();
    assert!(!forest.is_empty(), "some biome has bushes in the data");
    let biomes = f.plan.biome_grid();
    let (mut berry_voxels, mut samples) = (0usize, 0usize);
    for cz in (20..460).step_by(7) {
        for cx in (20..460).step_by(7) {
            let (xm, zm) = ((cx as f32 + 0.5) * 3.2, (cz as f32 + 0.5) * 3.2);
            let cell = f.plan.config().plan_cell_m;
            let b = biomes.at((xm / cell) as usize, (zm / cell) as usize);
            let top = f.source.surface_height_m(xm, zm);
            let in_forest = forest.contains(&b) && f.plan.water_level_m(xm, zm).is_nan();
            let cy = (top / 3.2) as i32;
            for y in cy - 1..=cy + 1 {
                let p = ChunkPos::new(cx, y, cz);
                let ch = f.source.generate_chunk(p);
                let again = f.source.generate_chunk(p);
                assert_eq!(chunk_hash(&ch), chunk_hash(&again), "pure function");
                let Some(ch) = ch else { continue };
                for lz in 0..32u32 {
                    for lx in 0..32u32 {
                        for ly in 0..32u32 {
                            let v = ch.get(UVec3::new(lx, ly, lz));
                            if v.material() != berries {
                                continue;
                            }
                            berry_voxels += 1;
                            // The voxel under it is the ground or another bush voxel, never
                            // air or water (a bush at the foot of the chunk is checked in its
                            // neighbour).
                            if ly > 0 {
                                let below = ch.get(UVec3::new(lx, ly - 1, lz));
                                // Juniper fruit (Stage 3) hangs from foliage, so a berry
                                // voxel may also be held by a solid in-chunk neighbour.
                                let held =
                                    |v: cw_voxel::Voxel| !v.is_air() && v.material() != water;
                                let mut ok = held(below);
                                for (dx, dy, dz) in [
                                    (1i32, 0i32, 0i32),
                                    (-1, 0, 0),
                                    (0, 1, 0),
                                    (0, 0, 1),
                                    (0, 0, -1),
                                ] {
                                    let q = (lx as i32 + dx, ly as i32 + dy, lz as i32 + dz);
                                    if q.0 >= 0 && q.0 < 32 && q.1 < 32 && q.2 >= 0 && q.2 < 32 {
                                        ok |= held(
                                            ch.get(UVec3::new(q.0 as u32, q.1 as u32, q.2 as u32)),
                                        );
                                    }
                                }
                                assert!(
                                    ok,
                                    "berry over air/water: chunk ({cx},{y},{cz}) local ({lx},{ly},{lz}) biome {}",
                                    names[usize::from(b)]
                                );
                            }
                        }
                    }
                }
            }
            samples += usize::from(in_forest);
        }
    }
    assert!(samples > 50, "{samples} forest samples");
    println!("{berry_voxels} berry voxels in {samples} forest samples");
    assert!(berry_voxels > 50, "{berry_voxels} berry voxels");
}

/// Trees (M7a task C, procedural `cw_flora` trees since Stage 2): the forest biomes carry them,
/// every tree stands on solid ground (never on water, never floating), crowns hang over chunk borders without a seam (the voxel on both sides
/// of a border belongs to the same crown) and generation is a pure function, whatever the number
/// of threads.
#[test]
fn trees_stand_on_the_ground_of_forest_biomes_and_cross_chunk_borders() {
    use std::collections::HashMap;
    let f = fixture();
    let is_wood = |id| {
        f.registry
            .get(id)
            .is_some_and(|m| m.tags.iter().any(|t| t == "wood"))
    };
    let is_leaves = |id| {
        f.registry
            .get(id)
            .is_some_and(|m| m.tags.iter().any(|t| t == "foliage"))
    };
    let water = f.source.water_material();
    let names = f.plan.biome_names();
    let forest: Vec<u8> = (0..names.len())
        .filter(|&i| {
            f.data
                .biomes
                .biomes
                .iter()
                .any(|b| b.name == names[i] && b.trees.as_ref().is_some_and(|t| t.cover >= 0.3))
        })
        .map(|i| i as u8)
        .collect();
    assert!(!forest.is_empty(), "some biome has trees in the data");
    let biomes = f.plan.biome_grid();
    let cell = f.plan.config().plan_cell_m;
    let mut cache: HashMap<ChunkPos, Option<Chunk>> = HashMap::new();
    let voxel = |cache: &mut HashMap<ChunkPos, Option<Chunk>>, x: i32, y: i32, z: i32| {
        let p = ChunkPos::new(x.div_euclid(32), y.div_euclid(32), z.div_euclid(32));
        let ch = cache.entry(p).or_insert_with(|| f.source.generate_chunk(p));
        ch.as_ref().map_or(cw_voxel::Voxel::AIR, |c| {
            c.get(UVec3::new(
                x.rem_euclid(32) as u32,
                y.rem_euclid(32) as u32,
                z.rem_euclid(32) as u32,
            ))
        })
    };
    let (mut trunks, mut crown_across_border, mut samples) = (0usize, 0usize, 0usize);
    let mut seen_wood: std::collections::HashSet<(i32, i32, i32)> = Default::default();
    let mut forest_chunks: Vec<ChunkPos> = Vec::new();
    for cz in (20..460).step_by(11) {
        for cx in (20..460).step_by(11) {
            let (xm, zm) = ((cx as f32 + 0.5) * 3.2, (cz as f32 + 0.5) * 3.2);
            let b = biomes.at((xm / cell) as usize, (zm / cell) as usize);
            if !forest.contains(&b) || !f.plan.water_level_m(xm, zm).is_nan() {
                continue;
            }
            samples += 1;
            if samples > 150 {
                break;
            }
            let cy = (f.source.surface_height_m(xm, zm) / 3.2) as i32;
            for y in cy - 1..=cy + 3 {
                forest_chunks.push(ChunkPos::new(cx, y, cz));
                for lz in 0..32 {
                    for lx in 0..32 {
                        let (vx, vz) = (cx * 32 + lx, cz * 32 + lz);
                        for ly in 0..32 {
                            let vy = y * 32 + ly;
                            let v = voxel(&mut cache, vx, vy, vz);
                            if is_wood(v.material()) {
                                if !seen_wood.insert((vx, vy, vz)) {
                                    continue;
                                }
                                // A tree is one 6-connected piece of wood; some voxel of it
                                // rests on solid ground (not water, not a crown).
                                let (mut stack, mut grounded) = (vec![(vx, vy, vz)], false);
                                while let Some((x, y, z)) = stack.pop() {
                                    let below = voxel(&mut cache, x, y - 1, z);
                                    grounded |= !below.is_air()
                                        && below.material() != water
                                        && !is_leaves(below.material())
                                        && !is_wood(below.material());
                                    for (dx, dy, dz) in [
                                        (1, 0, 0),
                                        (-1, 0, 0),
                                        (0, 1, 0),
                                        (0, -1, 0),
                                        (0, 0, 1),
                                        (0, 0, -1),
                                    ] {
                                        let q = (x + dx, y + dy, z + dz);
                                        if is_wood(voxel(&mut cache, q.0, q.1, q.2).material())
                                            && seen_wood.insert(q)
                                        {
                                            stack.push(q);
                                        }
                                    }
                                }
                                trunks += 1;
                                assert!(grounded, "tree wood at ({vx}, {vy}, {vz}) floats");
                            } else if is_leaves(v.material()) && (lx == 31 || lz == 31) {
                                let next = if lx == 31 {
                                    voxel(&mut cache, vx + 1, vy, vz)
                                } else {
                                    voxel(&mut cache, vx, vy, vz + 1)
                                };
                                crown_across_border += usize::from(is_leaves(next.material()));
                            }
                        }
                    }
                }
            }
        }
    }
    println!("{trunks} trunk feet, {crown_across_border} crown voxels continue over a border");
    assert!(trunks > 10, "{trunks} trunks");
    assert!(
        crown_across_border > 20,
        "{crown_across_border} crown voxels across borders"
    );
    // The same chunks generated on pools of one and of four threads are identical.
    let hash_on = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                use rayon::prelude::*;
                forest_chunks
                    .par_iter()
                    .map(|&p| chunk_hash(&f.source.generate_chunk(p)))
                    .collect::<Vec<_>>()
            })
    };
    assert_eq!(hash_on(1), hash_on(4));
}

/// What the berry bushes cost the chunk generator (M6 task D): the same forest chunks generated
/// with and without them, interleaved pairs, median of the differences.
/// `cargo test --release -p cw_worldgen --test worldgen -- --ignored --nocapture bush_cost`
#[test]
#[ignore = "a measurement"]
fn bush_cost() {
    let f = fixture();
    let mut without = f.data.clone();
    for b in &mut without.biomes.biomes {
        b.berry_bushes = None;
    }
    let source_without =
        PlanChunkSource::new(f.plan.clone(), &f.registry, &without).expect("source");
    let names = f.plan.biome_names();
    let forest: Vec<u8> = (0..names.len())
        .filter(|&i| {
            f.data
                .biomes
                .biomes
                .iter()
                .any(|b| b.name == names[i] && b.berry_bushes.is_some())
        })
        .map(|i| i as u8)
        .collect();
    let biomes = f.plan.biome_grid();
    let cell = f.plan.config().plan_cell_m;
    let mut chunks = Vec::new();
    for cz in (20..460).step_by(5) {
        for cx in (20..460).step_by(5) {
            let (xm, zm) = ((cx as f32 + 0.5) * 3.2, (cz as f32 + 0.5) * 3.2);
            if forest.contains(&biomes.at((xm / cell) as usize, (zm / cell) as usize)) {
                let cy = (f.source.surface_height_m(xm, zm) / 3.2) as i32;
                chunks.push(ChunkPos::new(cx, cy, cz));
            }
        }
    }
    let run = |source: &PlanChunkSource| {
        let t = std::time::Instant::now();
        let mut n = 0usize;
        for &p in &chunks {
            n += usize::from(source.generate_chunk(p).is_some());
        }
        assert!(n > 0);
        t.elapsed().as_secs_f64() / chunks.len() as f64 * 1e6
    };
    let mut diffs = Vec::new();
    for _ in 0..7 {
        let a = run(&f.source);
        let b = run(&source_without);
        println!("with bushes {a:.1} us/chunk, without {b:.1} us/chunk");
        diffs.push(a - b);
    }
    diffs.sort_by(f64::total_cmp);
    println!(
        "{} forest chunks; median of the differences {:.2} us per chunk",
        chunks.len(),
        diffs[diffs.len() / 2]
    );
}

/// No tree crown is cut flat at a chunk boundary: a tree top is a closed ellipsoid, so a crown
/// voxel with air above it at the top layer of a chunk (`y % 32 == 31`) is as rare as at any
/// other layer. A crown whose upper chunk was skipped would show up as a spike there.
#[test]
fn tree_crowns_are_not_truncated_at_chunk_boundaries() {
    let f = fixture();
    let leaves = f.registry.id_of("foliage").expect("foliage");
    let names = f.plan.biome_names();
    let forest: Vec<u8> = (0..names.len())
        .filter(|&i| {
            f.data
                .biomes
                .biomes
                .iter()
                .any(|b| b.name == names[i] && b.trees.as_ref().is_some_and(|t| t.cover >= 0.3))
        })
        .map(|i| i as u8)
        .collect();
    let biomes = f.plan.biome_grid();
    let cell = f.plan.config().plan_cell_m;
    let mut tops_by_layer = [0usize; 32];
    let mut samples = 0;
    for cz in (20..460).step_by(7) {
        for cx in (20..460).step_by(7) {
            let (xm, zm) = ((cx as f32 + 0.5) * 3.2, (cz as f32 + 0.5) * 3.2);
            let b = biomes.at((xm / cell) as usize, (zm / cell) as usize);
            if !forest.contains(&b) || !f.plan.water_level_m(xm, zm).is_nan() {
                continue;
            }
            samples += 1;
            let cy = (f.source.surface_height_m(xm, zm) / 3.2) as i32;
            let chunks: Vec<Option<Chunk>> = (cy - 1..=cy + 3)
                .map(|y| f.source.generate_chunk(ChunkPos::new(cx, y, cz)))
                .collect();
            let at = |x: u32, y: u32, z: u32| -> Voxel {
                let (ci, ly) = ((y / 32) as usize, y % 32);
                chunks[ci]
                    .as_ref()
                    .map_or(Voxel::AIR, |c| c.get(UVec3::new(x, ly, z)))
            };
            for z in 0..32 {
                for x in 0..32 {
                    for y in 0..32 * 4 {
                        if at(x, y, z).material() == leaves && at(x, y + 1, z).is_air() {
                            tops_by_layer[(y % 32) as usize] += 1;
                        }
                    }
                }
            }
        }
    }
    println!("{samples} forest columns; crown tops by layer: {tops_by_layer:?}");
    let others = tops_by_layer[..31].iter().sum::<usize>() as f64 / 31.0;
    assert!(samples > 20 && others > 20.0, "enough crowns: {others}");
    let at_border = tops_by_layer[31] as f64;
    assert!(
        at_border < 3.0 * others,
        "{at_border} crown tops at the chunk border against {others:.1} per layer"
    );
}

/// Tree proxies stand exactly where the voxel trees grow: the base of each proxy's trunk is a wood
/// voxel of the generated chunk, the query is deterministic, respects `skip_loaded` and the radius.
#[test]
fn tree_proxies_match_the_voxel_trees() {
    let f = fixture();
    let center = (700.0_f32, 700.0_f32);
    let radius = 150.0;
    let all = f
        .source
        .tree_proxies_in_radius(center, radius, |_, _| false);
    assert!(all.len() > 50, "{} proxies", all.len());
    assert_eq!(
        all,
        f.source
            .tree_proxies_in_radius(center, radius, |_, _| false),
        "deterministic"
    );
    for p in &all {
        let (dx, dz) = (p.anchor_m[0] - center.0, p.anchor_m[2] - center.1);
        assert!(dx * dx + dz * dz <= radius * radius);
        assert!(p.height_m > 0.0 && (0.0..1.0).contains(&p.crown_start_frac));
        assert!(p.crown_radius_m > 0.0 && p.trunk_radius_m > 0.0);
    }
    // No proxy where the column is loaded; the rest is untouched.
    let skipped = f
        .source
        .tree_proxies_in_radius(center, radius, |cx, _| cx % 2 == 0);
    let kept: Vec<_> = all
        .iter()
        .filter(|p| ((p.anchor_m[0] / 0.1) as i32).div_euclid(32) % 2 != 0)
        .cloned()
        .collect();
    assert_eq!(skipped, kept);
    // The trunk base of a sample of proxies is wood in the real chunk.
    let is_wood = |v: Voxel| {
        f.registry
            .get(v.material())
            .is_some_and(|m| m.tags.iter().any(|t| t == "wood"))
    };
    let mut checked = 0;
    for p in all.iter().step_by(7) {
        let vx = (p.anchor_m[0] / 0.1).floor() as i32;
        let vz = (p.anchor_m[2] / 0.1).floor() as i32;
        let vy = (p.anchor_m[1] * 10.0 - 0.5).floor() as i32 + 1;
        // The trunk starts within a voxel or two of the anchor (the voxel tree's own offset).
        let wood = (0..4).any(|d| {
            let y = vy + d;
            let pos = ChunkPos::new(vx.div_euclid(32), y.div_euclid(32), vz.div_euclid(32));
            f.source.generate_chunk(pos).is_some_and(|c| {
                let v = c.get(UVec3::new(
                    vx.rem_euclid(32) as u32,
                    y.rem_euclid(32) as u32,
                    vz.rem_euclid(32) as u32,
                ));
                is_wood(v) && v.material() == p.trunk_material
            })
        });
        assert!(wood, "no trunk above the proxy base {:?}", p.anchor_m);
        checked += 1;
    }
    assert!(checked > 5);
}

/// The same world without caves (every cave radius factor zero), to tell carved voxels apart.
fn without_caves() -> &'static PlanChunkSource {
    static S: OnceLock<PlanChunkSource> = OnceLock::new();
    S.get_or_init(|| {
        let f = fixture();
        let mut data = f.data.clone();
        data.geology.caves.default_factor = 0.0;
        data.geology.caves.factors.clear();
        data.geology.caves.tag_factors.clear();
        PlanChunkSource::new(f.plan.clone(), &f.registry, &data).expect("source")
    })
}

/// Voxels of a block of chunks, `[y][z][x]`, from both generators: `(with caves, without)`.
struct Block {
    n: [i32; 3],
    with: Vec<Voxel>,
    without: Vec<Voxel>,
}

impl Block {
    /// Chunks `c0 ..= c0 + (nc - 1)` on each axis.
    fn load(c0: [i32; 3], nc: [i32; 3]) -> Self {
        let n = [nc[0] * 32, nc[1] * 32, nc[2] * 32];
        let len = (n[0] * n[1] * n[2]) as usize;
        let mut b = Block {
            n,
            with: vec![Voxel::AIR; len],
            without: vec![Voxel::AIR; len],
        };
        for cz in 0..nc[2] {
            for cy in 0..nc[1] {
                for cx in 0..nc[0] {
                    let p = ChunkPos::new(c0[0] + cx, c0[1] + cy, c0[2] + cz);
                    for (src, which) in [(&fixture().source, 0), (without_caves(), 1)] {
                        let Some(c) = src.generate_chunk(p) else {
                            continue;
                        };
                        for ly in 0..32 {
                            for lz in 0..32 {
                                for lx in 0..32 {
                                    let v = c.get(UVec3::new(lx, ly, lz));
                                    let i = b.idx([
                                        cx * 32 + lx as i32,
                                        cy * 32 + ly as i32,
                                        cz * 32 + lz as i32,
                                    ]);
                                    if which == 0 {
                                        b.with[i] = v;
                                    } else {
                                        b.without[i] = v;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        b
    }

    fn idx(&self, l: [i32; 3]) -> usize {
        ((l[1] * self.n[2] + l[2]) * self.n[0] + l[0]) as usize
    }

    fn inside(&self, l: [i32; 3]) -> bool {
        (0..3).all(|k| l[k] >= 0 && l[k] < self.n[k])
    }

    /// Air carved by the caves (rock without them).
    fn carved_air(&self, l: [i32; 3]) -> bool {
        let i = self.idx(l);
        self.with[i].is_air() && !self.without[i].is_air()
    }
}

/// A chunk column with a large carved cave in the top 40 m of rock of the fixture world:
/// `(cx, cz, lowest chunk y)`. Found by scanning a coarse grid of chunk columns.
fn cave_site() -> (i32, i32, i32) {
    use rayon::prelude::*;
    static SITE: OnceLock<(i32, i32, i32)> = OnceLock::new();
    *SITE.get_or_init(|| {
        let f = fixture();
        // Initialised outside the parallel scan: a rayon worker inside a `OnceLock`
        // initialiser can steal a scan task that waits for the same lock.
        let without = without_caves();
        let cols: Vec<(i32, i32)> = (90..390)
            .step_by(13)
            .flat_map(|cz| (90..390).step_by(13).map(move |cx| (cx, cz)))
            .collect();
        let best = cols
            .par_iter()
            .map(|&(cx, cz)| {
                let top = f
                    .source
                    .surface_height_m((cx as f32 + 0.5) * 3.2, (cz as f32 + 0.5) * 3.2);
                let y0 = ((top - 40.0) / 3.2).floor() as i32;
                let mut carved = 0u32;
                for cy in y0..y0 + 12 {
                    let p = ChunkPos::new(cx, cy, cz);
                    let (Some(a), Some(b)) =
                        (f.source.generate_chunk(p), without.generate_chunk(p))
                    else {
                        continue;
                    };
                    for i in 0..32 * 32 * 32u32 {
                        let l = UVec3::new(i % 32, (i / 32) % 32, i / 1024);
                        carved += u32::from(a.get(l).is_air() && !b.get(l).is_air());
                    }
                }
                (carved, cx, cz, y0)
            })
            .max()
            .expect("columns");
        assert!(best.0 > 5_000, "no cave in the scanned columns: {best:?}");
        (best.1, best.2, best.3)
    })
}

/// Caves carve connected passages into the rock under hillsides: around the site found by the
/// scan, the connected carved air reaching the site is tens of cubic metres, runs at least 8 m
/// horizontally, lies under rock, and has walkable floor with 1.8 m of headroom.
#[test]
fn caves_carve_connected_walkable_passages_under_the_hills() {
    let (cx, cz, y0) = cave_site();
    let b = Block::load([cx - 2, y0, cz - 2], [5, 12, 5]);
    let start = (0..b.n[1])
        .flat_map(|y| (0..32).flat_map(move |z| (0..32).map(move |x| [x + 64, y, z + 64])))
        .find(|&l| b.carved_air(l))
        .expect("carved air in the site column");
    let mut seen = vec![false; b.with.len()];
    let mut queue = std::collections::VecDeque::from([start]);
    seen[b.idx(start)] = true;
    let (mut volume, mut floors) = (0usize, 0usize);
    let (mut lo, mut hi) = (start, start);
    while let Some(l) = queue.pop_front() {
        volume += 1;
        for k in [0, 2] {
            lo[k] = lo[k].min(l[k]);
            hi[k] = hi[k].max(l[k]);
        }
        let below = [l[0], l[1] - 1, l[2]];
        if b.inside(below)
            && !b.with[b.idx(below)].is_air()
            && (0..18).all(|k| {
                let u = [l[0], l[1] + k, l[2]];
                b.inside(u) && b.with[b.idx(u)].is_air()
            })
        {
            floors += 1;
        }
        for d in [
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [0, 0, 1],
            [0, 0, -1],
        ] {
            let n = [l[0] + d[0], l[1] + d[1], l[2] + d[2]];
            if b.inside(n) && !seen[b.idx(n)] && b.carved_air(n) {
                seen[b.idx(n)] = true;
                queue.push_back(n);
            }
        }
    }
    let extent_m = ((hi[0] - lo[0]).max(hi[2] - lo[2])) as f32 * 0.1;
    assert!(volume > 20_000, "connected cave of {volume} voxels");
    assert!(extent_m >= 8.0, "cave runs {extent_m} m");
    assert!(floors > 2_000, "{floors} floor voxels with headroom");
    // Under rock: the start column holds solid voxels above the cave.
    let above = (start[1]..b.n[1]).any(|y| !b.with[b.idx([start[0], y, start[2]])].is_air());
    assert!(above, "the cave lies under the ground");
}

/// Cave chunks are bit-identical whether generated on one thread or four, chunk by chunk or a
/// column at a time.
#[test]
fn cave_chunks_are_identical_on_one_and_four_threads() {
    use rayon::prelude::*;
    let (cx, cz, y0) = cave_site();
    let f = fixture();
    let chunks: Vec<ChunkPos> = (cz - 1..=cz + 1)
        .flat_map(|z| (cx - 1..=cx + 1).flat_map(move |x| (y0..y0 + 12).map(move |y| (x, y, z))))
        .map(|(x, y, z)| ChunkPos::new(x, y, z))
        .collect();
    let hashes = |threads| {
        in_pool(threads, || {
            chunks
                .par_iter()
                .map(|&p| chunk_hash(&f.source.generate_chunk(p)))
                .collect::<Vec<u64>>()
        })
    };
    let one = hashes(1);
    assert_eq!(one, hashes(4));
    let differs = chunks
        .iter()
        .zip(&one)
        .filter(|&(&p, h)| *h != chunk_hash(&without_caves().generate_chunk(p)))
        .count();
    assert!(differs > 5, "only {differs} chunks hold caves");
    let ys: Vec<i32> = (y0..y0 + 12).collect();
    let mut by_column = Vec::new();
    f.source
        .generate_column_chunks(cx, cz, &ys, &mut |_, c| by_column.push(chunk_hash(&c)));
    let single: Vec<u64> = ys
        .iter()
        .map(|&y| chunk_hash(&f.source.generate_chunk(ChunkPos::new(cx, y, cz))))
        .collect();
    assert_eq!(by_column, single);
}

/// No cave comes near a river, lake or sea: under open water every voxel from `water_roof_m`
/// below the bed up to the water surface is what the generator gives without caves.
#[test]
fn caves_keep_clear_of_river_lake_and_sea_beds() {
    let f = fixture();
    let roof = f.data.geology.caves.water_roof_m;
    let mut checked = 0usize;
    for p in surface_chunks() {
        let (a, b) = (
            f.source.generate_chunk(p),
            without_caves().generate_chunk(p),
        );
        let (Some(a), Some(b)) = (a, b) else {
            continue;
        };
        for lz in (0..32).step_by(2) {
            for lx in (0..32).step_by(2) {
                let xm = ((p.0.x * 32 + lx) as f32 + 0.5) * 0.1;
                let zm = ((p.0.z * 32 + lz) as f32 + 0.5) * 0.1;
                let wl = f.plan.water_level_m(xm, zm);
                if wl.is_nan() {
                    continue;
                }
                let bed = f.source.surface_height_m(xm, zm);
                for ly in 0..32 {
                    let ym = ((p.0.y * 32 + ly) as f32 + 0.5) * 0.1;
                    if ym <= bed - roof + 0.5 || ym > wl {
                        continue;
                    }
                    let l = UVec3::new(lx as u32, ly as u32, lz as u32);
                    assert_eq!(
                        a.get(l),
                        b.get(l),
                        "cave voxel near the bed at {xm},{ym},{zm}"
                    );
                    checked += 1;
                }
            }
        }
    }
    assert!(
        checked > 10_000,
        "only {checked} voxels under water checked"
    );
}
