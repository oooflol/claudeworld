//! Stability of generated terrain: soils satisfy the dry infinite-slope factor of safety,
//! generated rock (faces, ledges, overhangs) survives the structural detector, and freshly
//! woken generated chunks barely move under the granular simulation.
//!
//! The measurement tests (`--ignored --nocapture`) print the numbers quoted in
//! `docs/milestones/M4.md`.

#![allow(clippy::expect_used)]

use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::IVec3;
use cw_data::MaterialRegistry;
use cw_sim::{Sim, SimEvent, VoxelBox};
use cw_sim_granular::Granular;
use cw_sim_structural::Structural;
use cw_voxel::{ChunkSource, Voxel, VoxelBounds, VoxelWorld};
use cw_worldgen::{
    FLAG_RIVER, Layer, PlanChunkSource, WorldConfig, WorldPlan, WorldgenData, factor_of_safety,
};
use std::sync::{Arc, OnceLock};

struct Fixture {
    registry: MaterialRegistry,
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
            plan,
            source,
        }
    })
}

/// Chunk-column radius of a test patch (a patch is `2 * R + 1` chunks, 16 m, wide).
const R: i32 = 2;

/// A patch of terrain: its centre chunk column and the plan slope there.
#[derive(Clone, Copy, Debug)]
struct Site {
    cx: i32,
    cz: i32,
    slope: f32,
}

fn far_from(out: &[Site], cx: i32, cz: i32) -> bool {
    out.iter()
        .all(|s| (s.cx - cx).abs() >= 40 || (s.cz - cz).abs() >= 40)
}

/// Dry land sites spread over the plan, `per_band` for each slope band, chosen only from plan
/// quantities (so the choice does not depend on the chunk generator), plus `banks` sites on
/// valley walls beside rivers.
fn sites(per_band: usize, banks: usize) -> Vec<Site> {
    let f = fixture();
    let bands = [
        (0.1f32, 0.3f32),
        (0.3, 0.5),
        (0.5, 0.7),
        (0.7, 0.9),
        (0.9, 1.2),
        (1.2, 10.0),
    ];
    let (w, h) = f.plan.cells();
    let cell = f.plan.config().plan_cell_m;
    let sea = f.plan.config().sea_level_m;
    let total = w * h;
    let mut out = Vec::new();
    let dry = |x: f32, z: f32| {
        (-3..=3).all(|d| {
            f.plan.water_level_m(x + d as f32 * 6.0, z).is_nan()
                && f.plan.water_level_m(x, z + d as f32 * 6.0).is_nan()
        })
    };
    for (lo, hi) in bands {
        let mut n = 0;
        // A prime stride walks the plan in a scattered but deterministic order.
        let mut c = 17usize;
        for _ in 0..total {
            c = (c + 7919) % total;
            let (i, j) = (c % w, c / w);
            let (x, z) = ((i as f32 + 0.5) * cell, (j as f32 + 0.5) * cell);
            if x < 150.0 || z < 150.0 || x > 1386.0 || z > 1386.0 {
                continue;
            }
            let slope = f.plan.slope(x, z);
            if slope < lo || slope >= hi || f.plan.height_m(x, z) < sea + 8.0 || !dry(x, z) {
                continue;
            }
            let (cx, cz) = ((x / 3.2) as i32, (z / 3.2) as i32);
            if !far_from(&out, cx, cz) {
                continue;
            }
            out.push(Site { cx, cz, slope });
            n += 1;
            if n == per_band {
                break;
            }
        }
    }
    let flags = f.plan.flags_grid();
    let mut n = 0;
    let mut c = 29usize;
    for _ in 0..total {
        if n == banks {
            break;
        }
        c = (c + 6247) % total;
        let (i, j) = (c % w, c / w);
        let (x, z) = ((i as f32 + 0.5) * cell, (j as f32 + 0.5) * cell);
        if i < 6 || j < 6 || i + 6 >= w || j + 6 >= h || x < 150.0 || z < 150.0 {
            continue;
        }
        let slope = f.plan.slope(x, z);
        let near_river = (-2i64..=2).any(|d| {
            flags.at_clamped(i as i64 + d, j as i64) & FLAG_RIVER != 0
                || flags.at_clamped(i as i64, j as i64 + d) & FLAG_RIVER != 0
        });
        if !near_river || !f.plan.water_level_m(x, z).is_nan() || !(0.2..0.7).contains(&slope) {
            continue;
        }
        let (cx, cz) = ((x / 3.2) as i32, (z / 3.2) as i32);
        if far_from(&out, cx, cz) {
            out.push(Site { cx, cz, slope });
            n += 1;
        }
    }
    out
}

/// Loads the surface shell of a patch around `site` into a world whose unloaded chunks act as
/// solid ground (as in a streamed world).
fn load_patch(site: Site) -> (VoxelWorld, Vec<ChunkPos>) {
    let f = fixture();
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for dz in -R..=R {
        for dx in -R..=R {
            for s in 0..16 {
                let x = ((site.cx + dx) as f32 + (s % 4) as f32 * 0.25) * 3.2;
                let z = ((site.cz + dz) as f32 + (s / 4) as f32 * 0.25) * 3.2;
                let h = f.source.surface_height_m(x, z);
                lo = lo.min(h);
                hi = hi.max(h);
            }
        }
    }
    let (cy0, cy1) = (((lo - 5.0) / 3.2) as i32, ((hi + 5.0) / 3.2) as i32 + 1);
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(16_000, 5_120, 16_000),
    ));
    world.set_edits_need_loaded(true);
    let mut loaded = Vec::new();
    for cz in site.cz - R..=site.cz + R {
        for cx in site.cx - R..=site.cx + R {
            let ys: Vec<i32> = (cy0..cy1).collect();
            f.source.generate_column_chunks(cx, cz, &ys, &mut |p, c| {
                match c {
                    Some(c) => {
                        world.insert_chunk(p, c);
                    }
                    None => {
                        world.mark_loaded_air(p);
                    }
                }
                loaded.push(p);
            });
        }
    }
    // The generation is the initial state: nothing is awake.
    let _ = world.take_modified();
    let _ = world.take_edited_chunks();
    (world, loaded)
}

/// Voxel box (max exclusive) covering the loaded chunks.
fn patch_box(chunks: &[ChunkPos]) -> (VoxelPos, VoxelPos) {
    let mut lo = IVec3::splat(i32::MAX);
    let mut hi = IVec3::splat(i32::MIN);
    for p in chunks {
        lo = lo.min(p.0 * 32);
        hi = hi.max(p.0 * 32 + 32);
    }
    (VoxelPos(lo), VoxelPos(hi))
}

fn snapshot(world: &VoxelWorld, chunks: &[ChunkPos]) -> Vec<u32> {
    let mut v = Vec::with_capacity(chunks.len() * 32768);
    for &p in chunks {
        let o = p.0 * 32;
        for z in 0..32 {
            for x in 0..32 {
                for y in 0..32 {
                    v.push(world.get(VoxelPos::new(o.x + x, o.y + y, o.z + z)).raw());
                }
            }
        }
    }
    v
}

/// Wakes a patch with the granular simulation and returns `(changed voxels, granular voxels)`.
fn granular_moved(site: Site, ticks: u32) -> (usize, usize) {
    let f = fixture();
    let (mut world, loaded) = load_patch(site);
    let mut sim = Sim::new(7);
    sim.add_subsystem(Box::new(Granular::new()), 1);
    for &p in &loaded {
        sim.wake_around(p);
    }
    let before = snapshot(&world, &loaded);
    let granular = before
        .iter()
        .filter(|&&r| {
            let v = Voxel::from_raw(r);
            !v.is_air()
                && f.registry
                    .get(v.material())
                    .is_some_and(|m| m.granular.is_some())
        })
        .count();
    for _ in 0..ticks {
        sim.tick(&mut world, &f.registry);
    }
    let after = snapshot(&world, &loaded);
    let changed = before.iter().zip(&after).filter(|(a, b)| a != b).count();
    (changed, granular)
}

/// Rock voxels with air directly below them in the patch: overhang roofs and notch ceilings.
fn overhang_voxels(world: &VoxelWorld, chunks: &[ChunkPos]) -> usize {
    let f = fixture();
    let mut n = 0;
    for &p in chunks {
        let o = p.0 * 32;
        for z in 0..32 {
            for x in 0..32 {
                for y in 1..32 {
                    let at = |dy: i32| world.get(VoxelPos::new(o.x + x, o.y + y + dy, o.z + z));
                    let (v, below) = (at(0), at(-1));
                    if below.is_air()
                        && !v.is_air()
                        && f.registry
                            .get(v.material())
                            .is_some_and(|m| m.strength.is_some())
                    {
                        n += 1;
                    }
                }
            }
        }
    }
    n
}

/// Runs the structural detector over a patch and returns `(disconnected, overloaded)` cluster
/// counts after the detection has finished.
fn structural_detachments(world: &mut VoxelWorld, loaded: &[ChunkPos]) -> (u64, u64) {
    let f = fixture();
    let (structural, view) = Structural::new();
    let mut sim = Sim::new(7);
    sim.add_subsystem(Box::new(structural), 1);
    let (lo, hi) = patch_box(loaded);
    sim.emit(SimEvent::VoxelsAdded {
        region: VoxelBox::new(lo, hi),
    });
    for _ in 0..30 {
        sim.tick(world, &f.registry);
    }
    let st = view.stats();
    (st.disconnected_clusters, st.overload_clusters)
}

fn is_plant(f: &Fixture, id: cw_core::ids::MaterialId) -> bool {
    f.registry.get(id).is_some_and(|m| {
        m.tags.iter().any(|t| {
            matches!(
                t.as_str(),
                "wood" | "foliage" | "berries" | "grass" | "flower"
            )
        })
    })
}

/// The soil layers of the top of a column as `(material name, thickness m)`, plus whether the
/// column is under water. Reads the chunk generator output directly.
fn column_layers(x: i32, z: i32, cy_hint: i32) -> (Vec<(String, f32)>, bool) {
    let f = fixture();
    let mut chunks = Vec::new();
    let (cx, lx) = (x.div_euclid(32), x.rem_euclid(32));
    let (cz, lz) = (z.div_euclid(32), z.rem_euclid(32));
    let ys: Vec<i32> = (cy_hint - 4..=cy_hint + 4).collect();
    f.source
        .generate_column_chunks(cx, cz, &ys, &mut |p, c| chunks.push((p, c)));
    let at = |j: i32| {
        let (cy, ly) = (j.div_euclid(32), j.rem_euclid(32));
        chunks
            .iter()
            .find(|(p, _)| p.0.y == cy)
            .and_then(|(_, c)| c.as_ref())
            .map_or(Voxel::AIR, |c| {
                c.get(cw_core::glam::UVec3::new(lx as u32, ly as u32, lz as u32))
            })
    };
    // Highest non-air, non-plant voxel in the window.
    let mut j = (cy_hint + 5) * 32 - 1;
    while j > (cy_hint - 4) * 32 && (at(j).is_air() || is_plant(f, at(j).material())) {
        j -= 1;
    }
    let water = f.source.water_material();
    let wet = at(j).material() == water;
    let mut layers: Vec<(String, f32)> = Vec::new();
    while j > (cy_hint - 4) * 32 {
        let v = at(j);
        let Some(m) = f.registry.get(v.material()) else {
            break;
        };
        if m.granular.is_none() {
            break;
        }
        match layers.last_mut() {
            Some((name, t)) if *name == m.name => *t += 0.1,
            _ => layers.push((m.name.clone(), 0.1)),
        }
        j -= 1;
    }
    (layers, wet)
}

/// Dry infinite-slope factor of safety of every layer boundary of a generated column, with the
/// thickness reduced by half a voxel (the most that sampling the layer depths at voxel centres
/// can add), against the plan slope.
fn column_min_fs(layers: &[(String, f32)], slope: f32) -> f32 {
    let f = fixture();
    let mut stack: Vec<Layer> = Vec::new();
    for (name, t) in layers {
        let id = f.registry.id_of(name).expect("material");
        let props = f.source.soil_props(id).expect("granular");
        stack.push(Layer {
            thickness_m: *t,
            props,
        });
    }
    if let Some(top) = stack.first_mut() {
        top.thickness_m = (top.thickness_m - 0.05).max(0.01);
    }
    (0..stack.len())
        .map(|i| factor_of_safety(&stack, i, slope, 1.0))
        .fold(f32::INFINITY, f32::min)
}

#[test]
fn generated_soils_satisfy_the_dry_factor_of_safety() {
    let f = fixture();
    let fs_min = f.source.min_factor_of_safety();
    let mut checked = 0usize;
    let mut steep_with_soil = 0usize;
    let mut worst = f32::INFINITY;
    for site in sites(3, 2) {
        for dz in (-R * 32..=R * 32).step_by(7) {
            for dx in (-R * 32..=R * 32).step_by(7) {
                let (vx, vz) = (site.cx * 32 + 16 + dx, site.cz * 32 + 16 + dz);
                let (x, z) = ((vx as f32 + 0.5) * 0.1, (vz as f32 + 0.5) * 0.1);
                let top = f.source.surface_height_m(x, z);
                let (layers, wet) = column_layers(vx, vz, (top / 3.2) as i32);
                if wet || layers.is_empty() {
                    continue;
                }
                let slope = f.plan.slope(x, z);
                // Snow is judged on its own: split a snow layer off the top of the stack.
                let n = layers.iter().take_while(|(name, _)| name == "snow").count();
                for stack in [layers[..n].to_vec(), layers[n..].to_vec()] {
                    if stack.is_empty() {
                        continue;
                    }
                    let fs = column_min_fs(&stack, slope);
                    worst = worst.min(fs);
                    assert!(
                        fs >= fs_min - 1e-3,
                        "FS {fs} < {fs_min} at ({x:.1}, {z:.1}), slope {slope:.2}: {stack:?}"
                    );
                    checked += 1;
                    steep_with_soil += usize::from(slope > 0.3);
                }
            }
        }
    }
    println!("{checked} soil stacks checked, {steep_with_soil} on slopes > 0.3, worst FS {worst}");
    assert!(checked > 300, "only {checked} soil columns sampled");
    assert!(
        steep_with_soil > 20,
        "too few soils on slopes to mean anything"
    );
}

#[test]
fn steep_ground_is_bare_rock_and_gentle_ground_keeps_soil() {
    let f = fixture();
    let (mut bare_steep, mut steep, mut soil_gentle, mut gentle) = (0, 0, 0, 0);
    for site in sites(3, 0) {
        let (vx, vz) = (site.cx * 32 + 16, site.cz * 32 + 16);
        let (x, z) = ((vx as f32 + 0.5) * 0.1, (vz as f32 + 0.5) * 0.1);
        let (layers, wet) = column_layers(vx, vz, (f.source.surface_height_m(x, z) / 3.2) as i32);
        if wet {
            continue;
        }
        if site.slope > 1.0 {
            steep += 1;
            bare_steep += usize::from(layers.is_empty());
        } else if site.slope < 0.3 {
            gentle += 1;
            soil_gentle += usize::from(!layers.is_empty());
        }
    }
    assert!(
        steep >= 2 && gentle >= 2,
        "{steep} steep, {gentle} gentle sites"
    );
    assert_eq!(bare_steep, steep, "steep slopes must be bare rock");
    assert_eq!(soil_gentle, gentle, "gentle slopes keep their soil");
}

#[test]
fn generated_faces_ledges_and_overhangs_do_not_detach() {
    let mut overhangs = 0usize;
    let mut sites_with_overhang = 0usize;
    for site in sites(2, 3) {
        let (mut world, loaded) = load_patch(site);
        let n = overhang_voxels(&world, &loaded);
        overhangs += n;
        sites_with_overhang += usize::from(n > 0);
        let (disconnected, overloaded) = structural_detachments(&mut world, &loaded);
        assert_eq!(
            (disconnected, overloaded),
            (0, 0),
            "detachment at {site:?} ({n} overhang voxels)"
        );
    }
    println!("{overhangs} overhang voxels in {sites_with_overhang} sites, no detachments");
    assert!(
        overhangs > 500 && sites_with_overhang >= 3,
        "the sample must contain overhangs ({overhangs} voxels in {sites_with_overhang} sites)"
    );
}

/// Cliff terraces and notches are pure functions of the column position, so the chunk borders of
/// a cliff agree with the surface function: the highest solid voxel of every column of a patch,
/// border columns included, is where `surface_height_m` puts it.
#[test]
fn cliff_columns_are_seamless_across_chunk_borders() {
    let f = fixture();
    let water = f.source.water_material();
    let mut checked = 0usize;
    let mut steps = 0usize;
    for site in sites(1, 1)
        .into_iter()
        .filter(|s| s.slope > 0.6 || s.slope > 0.2)
    {
        let (world, loaded) = load_patch(site);
        let (lo, hi) = patch_box(&loaded);
        let (x0, x1) = (
            lo.0.x.max((site.cx - R) * 32),
            hi.0.x.min((site.cx + R + 1) * 32),
        );
        let (z0, z1) = (
            lo.0.z.max((site.cz - R) * 32),
            hi.0.z.min((site.cz + R + 1) * 32),
        );
        // Columns under a physical boulder (ADR 0009) have the boulder on top of the ground.
        let mut under_props = std::collections::BTreeSet::new();
        for cz in site.cz - R - 1..=site.cz + R + 1 {
            for cx in site.cx - R - 1..=site.cx + R + 1 {
                for p in f.source.props_in_chunk(cx, cz) {
                    under_props.extend(p.stamp.cells().iter().map(|c| (c.x, c.z)));
                }
            }
        }
        for vz in z0..z1 {
            let mut prev: Option<i32> = None;
            for vx in x0..x1 {
                if under_props.contains(&(vx, vz)) {
                    prev = None;
                    continue;
                }
                let h = f
                    .source
                    .surface_height_m((vx as f32 + 0.5) * 0.1, (vz as f32 + 0.5) * 0.1);
                let want = (h * 10.0 - 0.5).floor() as i32;
                // The ground, not the berry bush, ground cover or tree that may stand on it.
                let mut y = hi.0.y - 1;
                while y > lo.0.y
                    && (world.get(VoxelPos::new(vx, y, vz)).is_air()
                        || is_plant(f, world.get(VoxelPos::new(vx, y, vz)).material()))
                {
                    y -= 1;
                }
                let top = world.get(VoxelPos::new(vx, y, vz));
                if top.material() == water || y <= lo.0.y {
                    prev = None;
                    continue;
                }
                assert_eq!(y, want, "column ({vx}, {vz}) of {site:?}");
                checked += 1;
                if let Some(p) = prev {
                    steps += usize::from((p - y).abs() > 20);
                }
                prev = Some(y);
            }
        }
    }
    assert!(checked > 5_000, "{checked} columns checked");
    println!("{checked} columns checked, {steps} risers over 2 m between neighbours");
}

/// Control for the test above: a cantilever slab beyond its limit, added to a generated patch,
/// is detected by the same harness.
#[test]
fn the_structural_harness_detects_an_overloaded_slab() {
    let f = fixture();
    let site = sites(1, 0)[0];
    let (mut world, loaded) = load_patch(site);
    let (lo, hi) = patch_box(&loaded);
    // Build above the highest solid voxel of the patch centre, inside the loaded range.
    let (cx, cz) = (site.cx * 32 + 16, site.cz * 32 + 16);
    let mut y = hi.0.y - 1;
    while world.get(VoxelPos::new(cx, y, cz)).is_air() && y > lo.0.y {
        y -= 1;
    }
    let granite = Voxel::from_material(f.registry.id_of("granite").expect("granite"));
    let sandstone = Voxel::from_material(f.registry.id_of("sandstone").expect("sandstone"));
    // A pillar from the ground, and a 0.3 m thick sandstone slab hanging 10 m out of it.
    let top = y + 4;
    assert!(top < hi.0.y - 1, "no room above the terrain");
    for j in y..=top {
        for dx in 0..3 {
            for dz in 0..3 {
                assert!(world.set(VoxelPos::new(cx + dx, j, cz + dz), granite));
            }
        }
    }
    for dx in 3..110 {
        for dz in 0..3 {
            for dy in 0..3 {
                let p = VoxelPos::new(cx + dx, top - dy, cz + dz);
                let chunk = ChunkPos::new(
                    p.0.x.div_euclid(32),
                    p.0.y.div_euclid(32),
                    p.0.z.div_euclid(32),
                );
                if world.is_loaded(chunk) {
                    world.set(p, sandstone);
                }
            }
        }
    }
    let (disconnected, overloaded) = structural_detachments(&mut world, &loaded);
    assert!(
        disconnected + overloaded > 0,
        "the harness missed a 10 m sandstone cantilever"
    );
}

#[test]
fn woken_generated_soil_barely_moves_under_the_granular_sim() {
    let (mut changed, mut granular, mut worst) = (0usize, 0usize, 0usize);
    for site in sites(2, 2) {
        let (m, g) = granular_moved(site, 100);
        worst = worst.max(m);
        changed += m;
        granular += g;
    }
    println!("{changed} of {granular} granular voxels changed, worst site {worst}");
    assert!(granular > 100_000, "sample too small ({granular} voxels)");
    assert!(
        changed * 1000 <= granular,
        "{changed} of {granular} granular voxels moved"
    );
    assert!(worst <= 600, "one site moved {worst} voxels");
}

#[test]
#[ignore = "measurement"]
fn report_granular_moved() {
    let mut total = (0usize, 0usize);
    for s in sites(3, 3) {
        let (m, g) = granular_moved(s, 200);
        println!("site {s:?}: changed {m} of {g} granular voxels");
        total.0 += m;
        total.1 += g;
    }
    println!("TOTAL changed {} of {} granular voxels", total.0, total.1);
}

#[test]
#[ignore = "measurement"]
fn report_structural() {
    let mut total = 0u64;
    for s in sites(3, 3) {
        let (mut world, loaded) = load_patch(s);
        let n = overhang_voxels(&world, &loaded);
        let (d, o) = structural_detachments(&mut world, &loaded);
        println!("site {s:?}: overhang voxels {n}, disconnected {d} overload {o}");
        total += d + o;
    }
    println!("TOTAL detachments {total}");
}

/// Order-sensitive hash of everything a scan proposes (a regression guard for scan rewrites).
fn proposals_hash(p: &cw_sim_granular::scan::ChunkProposals) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut put = |x: u64| {
        h ^= x;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    let v3 = |v: IVec3| (v.x as u32 as u64) << 40 ^ (v.y as u32 as u64) << 20 ^ v.z as u32 as u64;
    for (q, v) in &p.falls {
        put(v3(*q));
        put(u64::from(v.raw()));
    }
    put(1);
    for (q, v) in &p.sinks {
        put(v3(*q));
        put(u64::from(v.raw()));
    }
    put(2);
    for (q, v, t) in &p.slides {
        put(v3(*q));
        put(u64::from(v.raw()));
        put(v3(*t));
    }
    put(3);
    for w in &p.wedges {
        put(w.cells.len() as u64);
        for c in &w.cells {
            put(v3(c.pos));
        }
    }
    put(u64::from(p.busy));
    h
}

/// A moisture field for the scan-cost harness: constant saturation everywhere, and optionally
/// standing water over the columns with `x` below `water_x_below` (voxels) at elevation
/// `water_level` (voxel heights).
struct HarnessMoisture {
    saturation: f32,
    water_x_below: i32,
    water_level: f32,
}

impl cw_sim::SoilMoisture for HarnessMoisture {
    fn saturation_at_voxel(&self, _x: i32, _z: i32) -> Option<f32> {
        Some(self.saturation)
    }
    fn water_surface_at_voxel(&self, x: i32, _z: i32) -> Option<f32> {
        (x < self.water_x_below).then_some(self.water_level)
    }
}

/// Scans every chunk of a few terrain patches (as a quiet, awake world does every tick) with
/// three moisture variants (dry, soil at 95 % saturation, and that plus standing water over
/// half of each patch at its mid height) and prints the time per chunk and a hash of all
/// proposals per variant. Used to check scan rewrites: the hashes must not change, the times
/// should.
#[test]
#[ignore = "measurement"]
fn report_scan_cost() {
    use cw_sim::SoilMoisture;
    use cw_sim_granular::props::Props;
    use cw_sim_granular::scan::{Scratch, scan_chunk};
    let f = fixture();
    let props = Props::new(&f.registry);
    let mut scratch = Scratch::default();
    let rounds: u64 = std::env::var("CW_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    let patches: Vec<_> = sites(2, 2).into_iter().map(load_patch).collect();
    for variant in ["dry", "wet", "wet+water"] {
        let mut total_hash = 0u64;
        let mut chunks_scanned = 0usize;
        let mut busy = 0usize;
        let mut elapsed = std::time::Duration::ZERO;
        for (world, loaded) in &patches {
            let (lo, hi) = patch_box(loaded);
            let field = HarnessMoisture {
                saturation: 0.95,
                water_x_below: (lo.0.x + hi.0.x) / 2,
                water_level: (lo.0.y + hi.0.y) as f32 / 2.0,
            };
            let moisture: Option<&dyn SoilMoisture> = match variant {
                "dry" => None,
                "wet" => Some(&cw_sim::ConstantMoisture(0.95)),
                _ => Some(&field),
            };
            for round in 0..rounds {
                let t = std::time::Instant::now();
                for &c in loaded {
                    let mut rng = cw_core::rng::Pcg32::from_seed(round * 1000 + c.0.x as u64);
                    let r = scan_chunk(
                        world,
                        &props,
                        c,
                        &mut scratch,
                        &mut rng,
                        0.7,
                        moisture,
                        None,
                    );
                    if round == 0 {
                        total_hash = total_hash.rotate_left(7) ^ proposals_hash(&r);
                        busy += usize::from(r.busy);
                    }
                }
                elapsed += t.elapsed();
                chunks_scanned += loaded.len();
            }
        }
        println!(
            "scan {variant}: {chunks_scanned} chunk scans, {:.1} us per chunk, {busy} busy chunks, proposals hash {total_hash:016x}",
            elapsed.as_secs_f64() * 1e6 / chunks_scanned as f64
        );
    }
}
