//! Tests of the hydro subsystem over a voxel world: promotion and demotion, trench drainage,
//! the water ledger, scrolling and determinism.

#![allow(clippy::expect_used, clippy::needless_range_loop)]

mod common;

use common::headless;
use cw_core::coords::VoxelPos;
use cw_data::MaterialRegistry;
use cw_sim::Sim;
use cw_sim_hydro::units::{W_PER_FILL, W_PER_HU, fill_of_aux};
use cw_sim_hydro::{Edge, Hydro, HydroConfig, HydroHandle, InflowSource, RiverCrossing};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use std::sync::Arc;

const SIZE_XZ: i32 = 512;
const SIZE_Y: i32 = 192;
/// Top of the plateau in voxels.
const PLATEAU: i32 = 100;

struct Scene {
    reg: MaterialRegistry,
    world: VoxelWorld,
    sim: Sim,
    hydro: HydroHandle,
    water: Voxel,
    _gpu: cw_gpu::HeadlessGpu,
}

fn config() -> HydroConfig {
    let mut cfg = HydroConfig {
        window_cells: 64,
        evaporation_mm_per_day: 0.0,
        ..HydroConfig::default()
    };
    cfg.weather.storm_interval_mean_days = 1.0e9;
    cfg
}

/// A flat plateau of granite with `soil` voxels of loam on top (ground at [`PLATEAU`]).
fn scene(cfg: HydroConfig, soil: i32, source: Option<Arc<dyn InflowSource>>) -> Option<Scene> {
    scene_with_state(cfg, soil, source, None)
}

/// Like [`scene`], with a checkpoint of an earlier run loaded before the first tick.
fn scene_with_state(
    cfg: HydroConfig,
    soil: i32,
    source: Option<Arc<dyn InflowSource>>,
    state: Option<&[u8]>,
) -> Option<Scene> {
    let gpu = headless()?;
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(SIZE_XZ, SIZE_Y, SIZE_XZ),
    ));
    let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
    let loam = Voxel::from_material(reg.id_of("loam").expect("loam"));
    world.fill_box(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(SIZE_XZ, PLATEAU - soil, SIZE_XZ),
        granite,
    );
    if soil > 0 {
        world.fill_box(
            VoxelPos::new(0, PLATEAU - soil, 0),
            VoxelPos::new(SIZE_XZ, PLATEAU, SIZE_XZ),
            loam,
        );
    }
    let water = Voxel::from_material(reg.id_of("water").expect("water"));
    let (mut hydro, handle) =
        Hydro::new(gpu.device.clone(), gpu.queue.clone(), cfg, 7).expect("hydro");
    if let Some(s) = source {
        hydro.set_inflow_source(s);
    }
    if let Some(bytes) = state {
        hydro.load_state(bytes).expect("state");
    }
    let mut sim = Sim::new(7);
    sim.add_subsystem(Box::new(hydro), 1);
    Some(Scene {
        reg,
        world,
        sim,
        hydro: handle,
        water,
        _gpu: gpu,
    })
}

impl Scene {
    fn run(&mut self, ticks: u32) {
        for _ in 0..ticks {
            self.sim.tick(&mut self.world, &self.reg);
        }
    }

    /// Water in the voxels of a box, in W (6250 W per fill step... see `W_PER_FILL`).
    fn water_w(&self, min: (i32, i32, i32), max: (i32, i32, i32)) -> u64 {
        let id = self.water.material();
        let mut w = 0;
        for z in min.2..max.2 {
            for y in min.1..max.1 {
                for x in min.0..max.0 {
                    let v = self.world.get(VoxelPos::new(x, y, z));
                    if v.material() == id {
                        w += u64::from(fill_of_aux(v.aux())) * W_PER_FILL;
                    }
                }
            }
        }
        w
    }

    fn fills(&self, min: (i32, i32, i32), max: (i32, i32, i32)) -> Vec<u8> {
        let id = self.water.material();
        let mut out = Vec::new();
        for z in min.2..max.2 {
            for y in min.1..max.1 {
                for x in min.0..max.0 {
                    let v = self.world.get(VoxelPos::new(x, y, z));
                    out.push(if v.material() == id {
                        fill_of_aux(v.aux())
                    } else {
                        0
                    });
                }
            }
        }
        out
    }
}

/// Digs the basin `x0..x1`, `z0..z1` down to `bottom` and fills it with water to `level_voxels`
/// full voxels above the bottom plus a partial layer of fill `partial`.
fn dig_pond(s: &mut Scene, x: (i32, i32), z: (i32, i32), bottom: i32, full: i32, partial: u8) {
    s.world.fill_box(
        VoxelPos::new(x.0, bottom, z.0),
        VoxelPos::new(x.1, PLATEAU, z.1),
        Voxel::AIR,
    );
    s.world.fill_box(
        VoxelPos::new(x.0, bottom, z.0),
        VoxelPos::new(x.1, bottom + full, z.1),
        s.water.with_aux(255),
    );
    if partial > 0 {
        s.world.fill_box(
            VoxelPos::new(x.0, bottom + full, z.0),
            VoxelPos::new(x.1, bottom + full + 1, z.1),
            s.water.with_aux(partial),
        );
    }
}

fn focus_pond(s: &Scene) {
    s.hydro.set_focus(24.0, 24.0);
}

/// Water leaves the voxels when its cells enter the window, and comes back as the same voxels
/// (full voxels and the partial top layer) when the window is flushed.
#[test]
fn promotion_demotion_round_trip() {
    // Bare granite plateau: a pond beside soil would seep into it (lateral seepage, see
    // `seepage.rs`), which moves water out of the voxels and the store.
    let Some(mut s) = scene(config(), 0, None) else {
        return;
    };
    // A flat-bottomed pond 8 m x 4 m, 0.7 m deep plus a layer of fill 100.
    dig_pond(&mut s, (200, 280), (220, 260), 92, 7, 100);
    let boxed = ((190, 85, 210), (290, 105, 270));
    let before_w = s.water_w(boxed.0, boxed.1);
    let before_fills = s.fills(boxed.0, boxed.1);
    assert_eq!(before_w, (80 * 40 * 7 * 255 + 80 * 40 * 100) as u64 * 6250);
    focus_pond(&s);
    s.run(1);
    // Promotion: no sky-exposed liquid voxel is left in the window's columns.
    assert_eq!(
        s.water_w(boxed.0, boxed.1),
        0,
        "the water moved to the grid"
    );
    let store_after_promotion: u64 = s.hydro.store().iter().map(|e| e.2).sum();
    assert!(
        store_after_promotion < 255 * 160 * 2,
        "remainders are small"
    );
    s.run(1);

    s.hydro.flush_and_stop();
    s.run(1);
    assert!(s.hydro.flushed());
    let after_w = s.water_w(boxed.0, boxed.1);
    let store_w: u64 = s.hydro.store().iter().map(|e| e.2).sum();
    assert_eq!(
        after_w + store_w,
        before_w,
        "voxel water plus the stored remainder is the original"
    );
    // A still pond comes back voxel for voxel (up to the stored remainder).
    let after_fills = s.fills(boxed.0, boxed.1);
    let differing = before_fills
        .iter()
        .zip(&after_fills)
        .filter(|(a, b)| a != b)
        .count();
    let total = before_fills.iter().filter(|&&f| f > 0).count();
    eprintln!("differing voxels {differing} of {total}; stored {store_w} W");
    assert!(
        differing * 100 < total,
        "{differing} of {total} water voxels changed"
    );
    assert!(
        store_w < 16 * 160 * W_PER_FILL,
        "remainder stays below one fill step per column"
    );
}

/// Water under a roof is voxel water and stays where it is.
#[test]
fn water_under_a_roof_is_not_promoted() {
    let Some(mut s) = scene(config(), 4, None) else {
        return;
    };
    // A cave 2 m high at y 60..80 with 1 m of water, under 20 voxels of rock.
    s.world.fill_box(
        VoxelPos::new(210, 60, 220),
        VoxelPos::new(270, 80, 260),
        Voxel::AIR,
    );
    s.world.fill_box(
        VoxelPos::new(210, 60, 220),
        VoxelPos::new(270, 70, 260),
        s.water.with_aux(255),
    );
    let cave = ((205, 55, 215), (275, 85, 265));
    let before = s.fills(cave.0, cave.1);
    focus_pond(&s);
    s.run(40);
    assert_eq!(
        s.fills(cave.0, cave.1),
        before,
        "the cave water is untouched"
    );
    assert_eq!(s.hydro.stats().surface_m3, 0.0, "nothing reached the grid");
    assert!(s.hydro.stats().ledger_ok);
}

/// Water that moved while it was in the grid is handed back exactly when the window scrolls
/// away: voxels plus the store plus what left through the border equal the original.
#[test]
fn scrolling_away_returns_all_water() {
    let Some(mut s) = scene(config(), 0, None) else {
        return;
    };
    tilt(&mut s);
    dig_pond(&mut s, (200, 280), (220, 260), 88, 4, 77);
    let region = ((0, PLATEAU - 40, 0), (SIZE_XZ, PLATEAU + 30, SIZE_XZ));
    let v0 = s.water_w(region.0, region.1);
    focus_pond(&s);
    s.run(200); // the pond spills down the slope
    let moving = s.hydro.snapshot().expect("snapshot");
    assert!(
        moving.depth_hu.iter().filter(|&&d| d > 10_000).count() > 100,
        "water in the grid"
    );
    // Move the camera 40 m east: the window scrolls and the cells with the water leave.
    s.hydro.set_focus(24.0 + 40.0, 24.0);
    s.run(30);
    let stats = s.hydro.stats();
    assert_eq!(stats.origin_cell, Some((128, 24)), "window scrolled");
    s.hydro.set_focus(24.0, 24.0 + 40.0);
    s.run(30);
    s.hydro.flush_and_stop();
    s.run(1);
    let l = s.hydro.ledger();
    assert!(l.violations.is_empty(), "{:?}", l.violations);
    let v1 = s.water_w(region.0, region.1);
    let store: u64 = s.hydro.store().iter().map(|e| e.2).sum();
    assert_eq!(
        i128::from(v0),
        i128::from(v1) + i128::from(store) + i128::from(W_PER_HU) * i128::from(l.boundary_out_hu),
        "voxels + store + border outflow = original"
    );
    eprintln!("v0 {v0} v1 {v1} store {store} out {} HU", l.boundary_out_hu);
}

/// The window runs across the pond in big strides, one tick apart, so cells leave faster than
/// the per-tick demotion budget writes them back (the water waits in the store meanwhile).
/// Nothing may be lost or duplicated: ledger exact all along, voxels + store + border outflow
/// equal the original after the flush.
#[test]
fn fast_scrolling_over_water_keeps_every_drop() {
    let Some(mut s) = scene(config(), 0, None) else {
        return;
    };
    tilt(&mut s);
    dig_pond(&mut s, (200, 280), (220, 260), 88, 4, 77);
    let region = ((0, PLATEAU - 40, 0), (SIZE_XZ, PLATEAU + 30, SIZE_XZ));
    let v0 = s.water_w(region.0, region.1);
    focus_pond(&s);
    s.run(120);
    // Back and forth over the pond, 10 m per tick.
    for step in 0..24 {
        let leg = if step % 2 == 0 { 120.0 } else { 0.0 };
        s.hydro.set_focus(
            24.0 + leg + f64::from(step),
            24.0 + 10.0 * f64::from(step % 5),
        );
        s.run(1);
        let st = s.hydro.stats();
        assert!(
            st.ledger_ok,
            "ledger broken at step {step}: {:?}",
            st.violation
        );
    }
    s.run(60);
    s.hydro.flush_and_stop();
    s.run(1);
    let l = s.hydro.ledger();
    assert!(l.violations.is_empty(), "{:?}", l.violations);
    let v1 = s.water_w(region.0, region.1);
    let store: u64 = s.hydro.store().iter().map(|e| e.2).sum();
    assert_eq!(
        i128::from(v0),
        i128::from(v1) + i128::from(store) + i128::from(W_PER_HU) * i128::from(l.boundary_out_hu),
        "voxels + store + border outflow = original"
    );
}

/// The same inputs give the same world and the same hydro state.
#[test]
fn identical_runs_are_identical() {
    let run = || -> Option<(u64, u64)> {
        let mut s = scene(config(), 4, Some(Arc::new(WestRiver)))?;
        tilt(&mut s);
        dig_pond(&mut s, (220, 260), (230, 270), 88, 4, 40);
        focus_pond(&s);
        s.hydro.set_rain_override_mm_h(Some(20.0));
        s.run(300);
        Some((s.sim.state_hash(&s.world), s.world.content_hash()))
    };
    let (Some(a), Some(b)) = (run(), run()) else {
        return;
    };
    assert_eq!(a, b);
}

/// A trench cut from a pond through its rim lets the pond drain onto the lower ground.
#[test]
fn trench_drains_the_pond() {
    let Some(mut s) = scene(config(), 0, None) else {
        return;
    };
    // The plain east of x = 300 is one metre lower.
    s.world.fill_box(
        VoxelPos::new(300, PLATEAU - 10, 0),
        VoxelPos::new(SIZE_XZ, PLATEAU, SIZE_XZ),
        Voxel::AIR,
    );
    dig_pond(&mut s, (200, 280), (230, 270), 92, 7, 0);
    focus_pond(&s);
    s.run(1);
    let eta = |s: &Scene| {
        let snap = s.hydro.snapshot().expect("snapshot");
        snap.depth_hu
    };
    let n = 64usize;
    let wet_east = |depth: &[i32]| -> usize {
        // Cells east of the rim: x >= 300 voxels = cell 75. Window origin cell is 24 (see below).
        let mut count = 0;
        for slot in 0..n * n {
            let sx = slot % n;
            // origin x is cell 24, so local x = (sx - 24) mod 64; abs cell = 24 + local
            let abs = 24 + (sx + n - 24 % n) % n;
            if abs >= 76 && depth[slot] > 1000 {
                count += 1;
            }
        }
        count
    };
    s.run(60);
    let d0 = eta(&s);
    let pond_hu0: i64 = d0.iter().map(|&d| i64::from(d)).sum();
    assert_eq!(wet_east(&d0), 0, "a rim holds the pond back");
    // Cut the trench: x 280..300, z 248..252, down to y = 94 (below the water at 99).
    s.world.fill_box(
        VoxelPos::new(278, 94, 248),
        VoxelPos::new(302, PLATEAU, 252),
        Voxel::AIR,
    );
    s.run(400);
    let d1 = eta(&s);
    assert!(wet_east(&d1) > 0, "water reached the lower plain");
    let in_pond = |depth: &[i32]| -> i64 {
        let mut sum = 0i64;
        for slot in 0..n * n {
            let sx = slot % n;
            let sz = slot / n;
            let ax = 24 + (sx + n - 24 % n) % n;
            let az = 24 + (sz + n - 24 % n) % n;
            if (50..70).contains(&ax) && (57..67).contains(&az) {
                sum += i64::from(depth[slot]);
            }
        }
        sum
    };
    let before = in_pond(&d0);
    let after = in_pond(&d1);
    eprintln!("pond water {before} -> {after} HU; total {pond_hu0}");
    assert!(
        after * 10 < before * 9,
        "the pond lost more than 10 % of its water"
    );
    assert!(s.hydro.stats().ledger_ok);
}

struct WestRiver;

impl InflowSource for WestRiver {
    fn crossings(&self, min_m: (f64, f64), _max_m: (f64, f64)) -> Vec<RiverCrossing> {
        vec![RiverCrossing {
            edge: Edge::West,
            along_m: min_m.1 + 12.8,
            half_width_m: 1.0,
            discharge_m3_s: 0.02,
            surface_m: 10.5,
            catchment_area_m2: 5.0e5,
        }]
    }
}

/// Lowers the terrain by one voxel per 32 voxels of x (a 3 % slope towards +x) in steps.
fn tilt(s: &mut Scene) {
    for b in 1..(SIZE_XZ / 32) {
        s.world.fill_box(
            VoxelPos::new(b * 32, PLATEAU - b, 0),
            VoxelPos::new((b + 1) * 32, PLATEAU, SIZE_XZ),
            Voxel::AIR,
        );
    }
}

/// Rain, a river entering at the border, infiltration, evaporation and free outflow for 10 000
/// ticks: the ledger holds every tick, and at the end the water in voxels, the store and the
/// flows add up exactly.
#[test]
fn ledger_is_exact_over_ten_thousand_ticks() {
    let cfg = HydroConfig {
        window_cells: 64,
        evaporation_mm_per_day: 3.0,
        ..quiet_weather()
    };
    let Some(mut s) = scene(cfg, 4, Some(Arc::new(WestRiver))) else {
        return;
    };
    tilt(&mut s);
    // A bowl so that water collects, partly full already.
    dig_pond(&mut s, (220, 260), (230, 270), 88, 4, 40);
    focus_pond(&s);
    s.hydro.set_rain_override_mm_h(Some(30.0));
    let region = ((90, PLATEAU - 30, 90), (420, PLATEAU + 30, 420));
    let v0 = s.water_w(region.0, region.1);
    s.run(10_000);
    let stats = s.hydro.stats();
    assert!(stats.ledger_ok, "ledger violated: {:?}", stats.violation);
    assert!(stats.rain_m3 > 1.0 && stats.inflow_m3 > 1.0 && stats.evaporated_m3 > 0.0);
    assert!(
        stats.boundary_out_m3 > 0.0,
        "some water must have left through the border"
    );
    for (name, report) in s.sim.check_invariants(&s.world) {
        assert!(report.is_ok(), "{name}: {:?}", report.violations);
    }
    // Close the books: everything goes back into voxels and the store.
    s.hydro.flush_and_stop();
    s.run(1);
    assert!(s.hydro.flushed());
    let v1 = s.water_w(region.0, region.1);
    let store: u64 = s.hydro.store().iter().map(|e| e.2).sum();
    let l = s.hydro.ledger();
    assert!(l.violations.is_empty(), "{:?}", l.violations);
    eprintln!("voxels {v0} -> {v1} W, store {store} W; ledger {l:?}");
    // Inputs: voxel water, rain, river inflow and the baseline soil moisture of new cells.
    // Outputs: voxel water, the store, evaporation, drainage, the border and the soil water
    // that was still in the soil when the window closed.
    let lhs = i128::from(v0)
        + i128::from(W_PER_HU) * i128::from(l.rain_hu + l.inflow_hu + l.entered_soil_hu);
    let rhs = i128::from(v1)
        + i128::from(store)
        + i128::from(W_PER_HU)
            * i128::from(l.evaporated_hu + l.drained_hu + l.boundary_out_hu + l.exited_soil_hu);
    assert_eq!(lhs, rhs, "water balance of voxels, store and flows");
}

/// Weather without storms: tests that need a dry sky.
fn quiet_weather() -> HydroConfig {
    let mut cfg = config();
    cfg.weather.storm_interval_mean_days = 1.0e9;
    cfg
}

/// A crash after an autosave: the checkpoint written at the autosave describes the water of the
/// window (rain included) and its soil moisture; a new run on the voxels as they were on disk
/// (still holding the original pond) starts from the checkpoint, not from the stale voxel water.
#[test]
fn checkpoint_survives_a_crash() {
    let mut cfg = quiet_weather();
    cfg.checkpoint_interval_ticks = 0;
    let Some(mut a) = scene(cfg.clone(), 4, None) else {
        return;
    };
    dig_pond(&mut a, (200, 280), (220, 260), 92, 7, 100);
    let boxed = ((190, 85, 210), (290, 105, 270));
    let original_w = a.water_w(boxed.0, boxed.1);
    focus_pond(&a);
    a.hydro.set_rain_override_mm_h(Some(120.0));
    a.run(200);
    a.hydro.request_checkpoint();
    a.run(1);
    let bytes = a.hydro.take_checkpoint().expect("checkpoint");
    let state = cw_sim_hydro::persist::HydroState::decode(&bytes).expect("decode");
    let at_autosave_w: u64 = state.water.values().sum();
    assert!(
        at_autosave_w > original_w + 1000 * W_PER_HU,
        "rain added water: {at_autosave_w} vs {original_w}"
    );
    // More rain after the autosave, then the crash: nothing is flushed.
    a.run(60);
    drop(a);

    // The restart sees the voxels of the last save (the original pond) and the checkpoint.
    let Some(mut b) = scene_with_state(cfg, 4, None, Some(&bytes)) else {
        return;
    };
    dig_pond(&mut b, (200, 280), (220, 260), 92, 7, 100);
    assert_eq!(b.water_w(boxed.0, boxed.1), original_w);
    focus_pond(&b);
    b.run(2);
    let l = b.hydro.ledger();
    let store_w: u64 = b.hydro.store().iter().map(|e| e.2).sum();
    let voxel_w = b.water_w(boxed.0, boxed.1);
    assert_eq!(voxel_w, 0, "the stale voxel water was discarded");
    assert_eq!(
        l.entered_surface_hu * W_PER_HU + store_w,
        at_autosave_w,
        "the water of the autosave is back, no more, no less"
    );
    // Soil moisture of a dry cell is the one of the checkpoint (one tick of flow aside).
    let want = state.soil[&(5, 5)][0];
    let snap = b.hydro.snapshot().expect("snapshot");
    let slot = 40 + 40 * 64;
    let got = snap.soil_w_hu[slot];
    eprintln!("soil of cell (40, 40): checkpoint {want}, restored {got}");
    assert!(want > 0, "the soil of the checkpoint holds water");
    assert!(got.abs_diff(want) < 100, "soil moisture {got} vs {want}");
    assert!(b.hydro.stats().ledger_ok);
}

/// The window scrolls while it holds moving water (rain on a pond): the per-tile state of the
/// kernels describes other cells afterwards and must not hide water from the statistics.
#[test]
fn scrolling_with_water_in_the_window_keeps_the_ledger() {
    let Some(mut s) = scene(quiet_weather(), 4, None) else {
        return;
    };
    dig_pond(&mut s, (200, 280), (220, 260), 92, 7, 100);
    focus_pond(&s);
    s.hydro.set_rain_override_mm_h(Some(100.0));
    s.run(40);
    for step in 1..=4 {
        s.hydro.set_focus(24.0 + 5.0 * f64::from(step), 24.0);
        s.run(30);
        let st = s.hydro.stats();
        assert!(
            st.ledger_ok,
            "ledger broken after scroll {step}: {:?}",
            st.violation
        );
    }
}
