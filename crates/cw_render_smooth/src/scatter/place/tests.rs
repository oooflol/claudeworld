use super::super::{MESH_BERRY, MESH_COUNT, MESH_SHRUB};
use super::*;
use crate::trees::SmoothTreeInstance;
use cw_data::{MaterialRegistry, ScatterRegistry};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};

/// Surface height of the test world: the top of voxel row 9.
const GROUND_M: f32 = 1.0;

/// A soil layer on rows 0-9 over 128 x 128 voxels (12.8 m), all chunks loaded.
fn test_world(reg: &MaterialRegistry) -> (VoxelWorld, MaterialTable, Vec<ResolvedScatterRule>) {
    let table = MaterialTable::from_registry(reg);
    let rules = ScatterRegistry::load_bundled()
        .expect("scatter")
        .resolve(reg)
        .expect("resolve");
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(128, 64, 128),
    ));
    for cx in 0..4 {
        for cz in 0..4 {
            world.mark_loaded_air(ChunkPos::new(cx, 0, cz));
        }
    }
    let soil = reg.id_of("topsoil").expect("topsoil");
    for x in 0..128 {
        for z in 0..128 {
            for y in 0..10 {
                world.set(VoxelPos::new(x, y, z), Voxel::from_material(soil));
            }
        }
    }
    (world, table, rules)
}

fn collect_all(
    world: &VoxelWorld,
    table: &MaterialTable,
    rules: &[ResolvedScatterRule],
    canopy: &ScatterCanopy,
) -> Vec<ScatterPoint> {
    let mut all = Vec::new();
    for cx in 0..4 {
        for cz in 0..4 {
            all.extend(collect_scatter(
                world,
                table,
                rules,
                canopy,
                ChunkPos::new(cx, 0, cz),
            ));
        }
    }
    all
}

const BASE: &str = "surface_materials: [\"topsoil\"], slope_range_deg: (0.0, 30.0), scale_range: (0.5, 1.0), align_to_normal: 0.5, sink_m: 0.05, tint_srgb: (100, 100, 100), roughness: 0.9";

/// One rule of `kind` with density 40 per 100 m2 and `extra` fields.
fn rule(reg: &MaterialRegistry, kind: &str, extra: &str) -> Vec<ResolvedScatterRule> {
    let sep = if extra.is_empty() { "" } else { ", " };
    ScatterRegistry::parse(
        &format!(
            "(rules: [(name: \"t\", kind: {kind}, density_per_100m2: 40.0, {BASE}{sep}{extra})])"
        ),
        std::path::Path::new("test.ron"),
    )
    .expect("parse")
    .resolve(reg)
    .expect("resolve")
}

fn tree(x: f32, z: f32) -> SmoothTreeInstance {
    SmoothTreeInstance {
        anchor_m: [x, GROUND_M, z],
        yaw: 0.0,
        height_m: 10.0,
        crown_start_frac: 0.35,
        crown_radius_m: 3.0,
        trunk_radius_m: 0.3,
        trunk_color: [0.3; 3],
        foliage_color: [0.2; 3],
        conical: false,
        seed: 1,
        species_index: 0,
    }
}

fn dist_xz(p: &ScatterPoint, x: f32, z: f32) -> f32 {
    Vec2::new(p.pos_m[0] - x, p.pos_m[2] - z).length()
}

#[test]
fn placement_is_deterministic_and_on_the_surface() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let (world, table, rules) = test_world(&reg);
    let canopy = ScatterCanopy::default();
    let mut all = Vec::new();
    for cx in 0..4 {
        for cz in 0..4 {
            let pos = ChunkPos::new(cx, 0, cz);
            let a = collect_scatter(&world, &table, &rules, &canopy, pos);
            assert_eq!(a, collect_scatter(&world, &table, &rules, &canopy, pos));
            all.extend(a);
        }
    }
    // 12.8 m x 12.8 m of flat soil: some items, every one resting on the ground (y = 1.0 m,
    // minus its sink) with a valid mesh, style and fade distance.
    assert!(!all.is_empty(), "no scatter on 164 m2 of soil");
    for p in &all {
        assert!(p.pos_m[1] > 0.7 && p.pos_m[1] < 1.1, "{p:?}");
        assert!(p.scale > 0.0 && (Quat::from_array(p.rot).length() - 1.0).abs() < 1.0e-3);
        assert!(usize::from(p.mesh) < MESH_COUNT);
        assert!(p.style.is_none_or(|s| usize::from(s) < STYLE_COUNT));
        assert!(p.fade_m > 20.0 && p.fade_m <= super::super::CULL_DISTANCE_M);
    }
}

#[test]
fn the_result_does_not_depend_on_the_thread_count() {
    use rayon::prelude::*;
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let (world, table, rules) = test_world(&reg);
    let canopy = ScatterCanopy::from_trees(&[tree(6.4, 6.4)]);
    let chunks: Vec<ChunkPos> = (0..16).map(|i| ChunkPos::new(i % 4, 0, i / 4)).collect();
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                chunks
                    .par_iter()
                    .map(|&p| collect_scatter(&world, &table, &rules, &canopy, p))
                    .collect::<Vec<_>>()
            })
    };
    assert_eq!(run(1), run(4));
}

#[test]
fn understory_rules_do_not_disturb_the_existing_ones() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let (world, table, rules) = test_world(&reg);
    let canopy = ScatterCanopy::default();
    let extra = ScatterRegistry::parse(
        &format!(
            "(rules: [(name: \"a\", kind: Bracken, density_per_100m2: 50.0, {BASE}), (name: \"b\", kind: HazelShrub, density_per_100m2: 50.0, {BASE}), (name: \"c\", kind: BerryBush, density_per_100m2: 50.0, {BASE}, cluster_count: Some((2, 4)), cluster_radius_m: Some(1.0))])"
        ),
        std::path::Path::new("test.ron"),
    )
    .expect("parse")
    .resolve(&reg)
    .expect("resolve");
    let mut with = rules.clone();
    with.extend(extra);
    let before = collect_all(&world, &table, &rules, &canopy);
    let after = collect_all(&world, &table, &with, &canopy);
    // Every kind now has its own mesh; the bundled items are unchanged.
    let count = |slot: usize| after.iter().filter(|p| usize::from(p.mesh) == slot).count();
    assert!(count(MESH_BERRY) > 20 && count(super::super::MESH_HAZEL) > 10);
    assert!(count(super::super::MESH_BRACKEN) > 10);
    let old: Vec<_> = after.iter().filter(|p| before.contains(p)).collect();
    assert_eq!(old.len(), before.len());
    assert!(
        after
            .iter()
            .filter(|p| p.fruit)
            .all(|p| usize::from(p.mesh) == MESH_BERRY)
    );
    assert!(before.iter().any(|p| usize::from(p.mesh) == MESH_SHRUB));
}

#[test]
fn canopy_rules_split_shade_from_open_ground() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let (world, table, _) = test_world(&reg);
    let canopy = ScatterCanopy::from_trees(&[tree(4.0, 4.0)]);
    let shade = collect_all(
        &world,
        &table,
        &rule(&reg, "Bracken", "under_canopy: Some(true)"),
        &canopy,
    );
    let open = collect_all(
        &world,
        &table,
        &rule(&reg, "SedgeClump", "under_canopy: Some(false)"),
        &canopy,
    );
    assert!(
        shade.len() > 3 && open.len() > 30,
        "{} {}",
        shade.len(),
        open.len()
    );
    // Shade reaches 110 % of the 3 m crown: 3.3 m (plus the in-cell jitter).
    assert!(shade.iter().all(|p| dist_xz(p, 4.0, 4.0) < 3.55));
    assert!(open.iter().all(|p| dist_xz(p, 4.0, 4.0) > 3.05));
    // Nothing grows inside the trunk.
    assert!(shade.iter().all(|p| dist_xz(p, 4.0, 4.0) > 0.3));
    // Without trees there is no shade at all.
    let none = ScatterCanopy::default();
    let bare = rule(&reg, "Bracken", "under_canopy: Some(true)");
    assert!(collect_all(&world, &table, &bare, &none).is_empty());
}

#[test]
fn wood_and_rock_predicates_find_trunks_logs_and_rock() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let (mut world, table, _) = test_world(&reg);
    let canopy = ScatterCanopy::from_trees(&[tree(3.0, 3.0)]);
    let moss = collect_all(
        &world,
        &table,
        &rule(&reg, "MossCushion", "near_wood_m: Some(1.0)"),
        &canopy,
    );
    assert!(!moss.is_empty());
    // Trunk radius 0.3 m + 1 m, plus the in-cell jitter.
    assert!(moss.iter().all(|p| dist_xz(p, 3.0, 3.0) < 1.55), "{moss:?}");
    // A granite outcrop (rows 10-14) in the far corner: juniper only grows around it.
    let granite = reg.id_of("granite").expect("granite");
    for x in 100..112 {
        for z in 100..112 {
            for y in 10..15 {
                world.set(VoxelPos::new(x, y, z), Voxel::from_material(granite));
            }
        }
    }
    let juniper = collect_all(
        &world,
        &table,
        &rule(&reg, "JuniperShrub", "near_rock_m: Some(1.5)"),
        &canopy,
    );
    assert!(!juniper.is_empty());
    for p in &juniper {
        let d = Vec2::new(
            (p.pos_m[0] - 10.6).abs() - 0.6,
            (p.pos_m[2] - 10.6).abs() - 0.6,
        )
        .max(Vec2::ZERO)
        .length();
        assert!(d < 1.9, "{p:?} is {d} m from the rock");
    }
}

#[test]
fn elevation_band_and_style_are_honoured() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let (world, table, _) = test_world(&reg);
    let canopy = ScatterCanopy::default();
    let high = rule(&reg, "Sapling", "elevation_range_m: Some((2.0, 300.0))");
    assert!(collect_all(&world, &table, &high, &canopy).is_empty());
    let band = rule(
        &reg,
        "Sapling",
        "elevation_range_m: Some((0.5, 1.5)), style_layer: Some(15)",
    );
    let saplings = collect_all(&world, &table, &band, &canopy);
    assert!(!saplings.is_empty());
    // Layer 15 is valid data but the atlas has fewer: clamped to the last layer.
    assert!(
        saplings
            .iter()
            .all(|p| p.style == Some(STYLE_COUNT as u8 - 1))
    );
}

#[test]
fn clumps_stay_on_dry_ground_within_their_radius() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let (mut world, table, _) = test_world(&reg);
    let canopy = ScatterCanopy::default();
    // A pond: rows 7-9 dug out and filled with water over a third of the ground.
    let water = reg.id_of("water").expect("water");
    for x in 0..128 {
        for z in 0..40 {
            for y in 7..10 {
                world.set(VoxelPos::new(x, y, z), Voxel::from_material(water));
            }
        }
    }
    let single = rule(&reg, "SedgeClump", "");
    let clumped = rule(
        &reg,
        "SedgeClump",
        "cluster_count: Some((3, 6)), cluster_radius_m: Some(1.2)",
    );
    let a = collect_all(&world, &table, &single, &canopy);
    let b = collect_all(&world, &table, &clumped, &canopy);
    assert_eq!(b, collect_all(&world, &table, &clumped, &canopy));
    assert!(b.len() > a.len() * 2, "{} vs {}", b.len(), a.len());
    // Every member stands on the soil, none in or over the pond (z < 4 m), none floating.
    for p in &b {
        assert!(p.pos_m[2] > 4.0 - 0.05, "in the pond: {p:?}");
        assert!(p.pos_m[1] > 0.85 && p.pos_m[1] < 1.05, "{p:?}");
    }
    // Each clump member is near a seed (single-rule items are the seeds).
    for p in &b {
        let near = a
            .iter()
            .any(|s| dist_xz(p, s.pos_m[0], s.pos_m[2]) < 1.2 + 1.0e-3);
        assert!(near, "{p:?} is far from every seed");
    }
}

#[test]
fn digging_the_ground_removes_the_item() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let (mut world, table, rules) = test_world(&reg);
    let canopy = ScatterCanopy::default();
    // The chunk with the most items.
    let mut best: Option<(ChunkPos, Vec<ScatterPoint>)> = None;
    for cx in 0..4 {
        for cz in 0..4 {
            let p = ChunkPos::new(cx, 0, cz);
            let items = collect_scatter(&world, &table, &rules, &canopy, p);
            if best.as_ref().is_none_or(|(_, b)| items.len() > b.len()) {
                best = Some((p, items));
            }
        }
    }
    let (pos, items) = best.expect("chunks");
    assert!(!items.is_empty());
    let before = items.len();
    // Dig a 3 voxel deep pit under every item (they stand on voxel row 9).
    for p in &items {
        let (vx, vz) = (
            (p.pos_m[0] / VOXEL_SIZE_M).floor() as i32,
            (p.pos_m[2] / VOXEL_SIZE_M).floor() as i32,
        );
        for dx in -6..=6 {
            for dz in -6..=6 {
                for y in 7..10 {
                    world.set(VoxelPos::new(vx + dx, y, vz + dz), Voxel::AIR);
                }
            }
        }
    }
    let after = collect_scatter(&world, &table, &rules, &canopy, pos);
    // Nothing floats: every remaining item stands on the new (lower or untouched) surface.
    for p in &after {
        let (vx, vz) = (
            (p.pos_m[0] / VOXEL_SIZE_M).floor() as i32,
            (p.pos_m[2] / VOXEL_SIZE_M).floor() as i32,
        );
        let top = (0..40)
            .rev()
            .find(|&y| {
                table
                    .entry(world.get(VoxelPos::new(vx, y, vz)).material().index())
                    .solid
            })
            .expect("ground");
        let surface = (top + 1) as f32 * VOXEL_SIZE_M;
        assert!(p.pos_m[1] < surface + 0.3, "floating: {p:?} over {surface}");
    }
    assert!(after.len() < before, "{} -> {}", before, after.len());
}

/// Voxels of the test world whose columns a vine hangs in, from its anchor to its lowest leaf.
fn hanging_column(world: &VoxelWorld, table: &MaterialTable, p: &ScatterPoint) -> bool {
    let q = Quat::from_array(p.rot);
    let vox = |v: f32| (v / VOXEL_SIZE_M).floor() as i32;
    super::super::vine_mesh()
        .vertices
        .iter()
        .map(|v| Vec3::from(v.pos))
        // What lies on the ledge or at its edge may touch the ledge.
        .filter(|v| v.y < -0.15)
        .map(|v| Vec3::from(p.pos_m) + q * (v * p.scale))
        .all(|v| {
            let at = VoxelPos::new(vox(v.x), vox(v.y), vox(v.z));
            let m = table.entry(world.get(at).material().index());
            !m.solid && !m.liquid
        })
}

#[test]
fn vines_hang_only_where_there_is_open_air_below() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let (mut world, table, _) = test_world(&reg);
    let canopy = ScatterCanopy::default();
    let rules = ScatterRegistry::parse(
        "(rules: [(name: \"t\", kind: HangingVine, density_per_100m2: 700.0, surface_materials: [\"granite\"], slope_range_deg: (50.0, 90.0), scale_range: (0.5, 1.0), align_to_normal: 0.0, sink_m: 0.0, tint_srgb: (60, 90, 40), autumn_tint_srgb: Some((170, 40, 30)), roughness: 0.9)])",
        std::path::Path::new("test.ron"),
    )
    .expect("parse")
    .resolve(&reg)
    .expect("resolve");
    // Flat ground has no edge to hang from.
    let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
    let fill = |world: &mut VoxelWorld, x: [i32; 2], y: [i32; 2], z: [i32; 2], v: Voxel| {
        for x in x[0]..x[1] {
            for y in y[0]..y[1] {
                for z in z[0]..z[1] {
                    world.set(VoxelPos::new(x, y, z), v);
                }
            }
        }
    };
    fill(&mut world, [0, 128], [9, 10], [0, 128], granite);
    assert!(collect_all(&world, &table, &rules, &canopy).is_empty());
    // A 0.9 m step is too low for the smallest vine (1.25 m).
    fill(&mut world, [10, 40], [10, 19], [10, 40], granite);
    assert!(collect_all(&world, &table, &rules, &canopy).is_empty());
    // A 2 m block: vines all around its rim, shortened to the drop.
    fill(&mut world, [10, 40], [19, 30], [10, 40], granite);
    let low = collect_all(&world, &table, &rules, &canopy);
    assert!(low.len() > 15, "{} vines", low.len());
    assert_eq!(low, collect_all(&world, &table, &rules, &canopy));
    for p in &low {
        assert_eq!(usize::from(p.mesh), super::super::MESH_VINE);
        assert!((p.pos_m[1] - 3.0).abs() < 1.0e-4, "on the rim: {p:?}");
        assert!(p.scale >= 0.5 && p.scale * 2.5 <= 1.9, "{p:?}");
        assert!(hanging_column(&world, &table, p), "clips: {p:?}");
        assert!(p.season.autumn_srgb.is_some());
    }
    // A cave through a 3.4 m high block: its ceiling is 1.8 m up and only its mouths have daylight.
    fill(&mut world, [60, 120], [10, 44], [60, 120], granite);
    fill(&mut world, [80, 100], [10, 28], [60, 120], Voxel::AIR);
    let all = collect_all(&world, &table, &rules, &canopy);
    for p in &all {
        assert!(hanging_column(&world, &table, p), "clips: {p:?}");
    }
    let ceiling: Vec<_> = all
        .iter()
        .filter(|p| (p.pos_m[1] - 2.8).abs() < 1.0e-3)
        .collect();
    assert!(ceiling.len() > 5, "{} at the cave mouths", ceiling.len());
    for p in &ceiling {
        let from_mouth = (p.pos_m[2] - 6.0).min(12.0 - p.pos_m[2]);
        assert!(from_mouth < 2.6, "{from_mouth} m inside the cave");
    }
    // Water below is not open air, and a floor raised under the rim removes the vines.
    let water = Voxel::from_material(reg.id_of("water").expect("water"));
    fill(&mut world, [0, 10], [10, 22], [0, 60], water);
    fill(&mut world, [40, 50], [10, 22], [0, 60], granite);
    let after = collect_all(&world, &table, &rules, &canopy);
    let at_x = |v: &[ScatterPoint], x: f32| {
        let on =
            |p: &&ScatterPoint| (p.pos_m[0] - x).abs() < 0.06 && (1.4..3.6).contains(&p.pos_m[2]);
        v.iter().filter(on).count()
    };
    for x in [1.0, 4.0] {
        assert!(at_x(&low, x) > 0, "vines at x = {x}");
        assert_eq!(at_x(&after, x), 0, "vines over a filled drop at x = {x}");
    }
}
