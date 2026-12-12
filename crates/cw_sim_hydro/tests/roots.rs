//! Plant roots protect the soil from the water (M7a task D): a river over a tilted loam reach
//! cuts a bare bed deeper than one the roots hold, and when the roots go (deforestation) the
//! same river starts cutting. Sediment and water books close exactly in every run. (At the
//! shear of a river the cut is limited by the transport capacity as much as by the threshold,
//! so the difference is tens of percent; the kernel tests in `erosion.rs` and `banks.rs` show
//! the full effect near the threshold.)

#![allow(clippy::expect_used)]

mod common;

use common::headless;
use cw_core::coords::VoxelPos;
use cw_data::MaterialRegistry;
use cw_sim::{RootCohesion, Sim};
use cw_sim_hydro::sediment::{MAX_CHANNELS, SedimentParams};
use cw_sim_hydro::{Edge, Hydro, HydroConfig, HydroHandle, InflowSource, RiverCrossing};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

const SIZE_XZ: i32 = 512;
const SIZE_Y: i32 = 192;
const PLATEAU: i32 = 100;
/// Discharge of the river in m3/s: a flood over the channel, well above the critical shear
/// stress of loam (12 Pa) with and without roots (22 Pa).
const DISCHARGE_M3_S: f64 = 8.0;

struct River;

impl InflowSource for River {
    fn crossings(&self, min_m: (f64, f64), _max_m: (f64, f64)) -> Vec<RiverCrossing> {
        vec![RiverCrossing {
            edge: Edge::West,
            along_m: min_m.1 + 12.8,
            half_width_m: 1.0,
            discharge_m3_s: DISCHARGE_M3_S,
            surface_m: 9.2,
            catchment_area_m2: 5.0e5,
        }]
    }
}

/// Root cohesion that the test can change between ticks: the same everywhere (a forest), then
/// gone (a clear-cut) or slowly rotting.
struct Forest(AtomicU32);

impl Forest {
    fn new(pa: f32) -> Arc<Self> {
        Arc::new(Self(AtomicU32::new(pa.to_bits())))
    }

    fn set(&self, pa: f32) {
        self.0.store(pa.to_bits(), Ordering::Relaxed);
    }
}

impl RootCohesion for Forest {
    fn cohesion_pa_at_voxel(&self, _x: i32, _z: i32) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }

    fn root_depth_m_at_voxel(&self, _x: i32, _z: i32) -> f32 {
        1.0
    }

    fn columns_signature(&self, _x0: i32, _z0: i32, _x1: i32, _z1: i32) -> Option<u64> {
        Some(u64::from(self.0.load(Ordering::Relaxed)))
    }
}

struct Scene {
    reg: MaterialRegistry,
    world: VoxelWorld,
    sim: Sim,
    hydro: HydroHandle,
    _gpu: cw_gpu::HeadlessGpu,
}

/// A tilted (3 %) plateau of granite under 7 to 15 voxels of loam with a channel 2 m wide and
/// 0.8 m deep cut along x through the middle of the window, fed by a river at the west border.
fn scene(roots: Option<Arc<Forest>>) -> Option<Scene> {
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
        VoxelPos::new(SIZE_XZ, PLATEAU - 20, SIZE_XZ),
        granite,
    );
    for b in 0..(SIZE_XZ / 32) {
        let top = PLATEAU - b;
        world.fill_box(
            VoxelPos::new(b * 32, PLATEAU - 20, 0),
            VoxelPos::new((b + 1) * 32, top, SIZE_XZ),
            loam,
        );
        world.fill_box(
            VoxelPos::new(b * 32, top - 8, 214),
            VoxelPos::new((b + 1) * 32, PLATEAU + 5, 234),
            Voxel::AIR,
        );
    }
    let mut cfg = HydroConfig {
        window_cells: 64,
        evaporation_mm_per_day: 0.0,
        ..HydroConfig::default()
    };
    cfg.weather.storm_interval_mean_days = 1.0e9;
    let (mut hydro, handle) =
        Hydro::new(gpu.device.clone(), gpu.queue.clone(), cfg, 7).expect("hydro");
    hydro.set_inflow_source(Arc::new(River));
    if let Some(r) = roots {
        hydro.set_root_cohesion(r);
    }
    let mut sim = Sim::new(7);
    sim.add_subsystem(Box::new(hydro), 1);
    handle.set_focus(24.0, 24.0);
    Some(Scene {
        reg,
        world,
        sim,
        hydro: handle,
        _gpu: gpu,
    })
}

impl Scene {
    fn run(&mut self, ticks: u32) {
        for _ in 0..ticks {
            self.sim.tick(&mut self.world, &self.reg);
        }
    }

    /// Voxels of loam the erosion has taken out of the world so far, and the check that every
    /// sediment channel and the water close exactly.
    fn removed_loam(&mut self) -> u64 {
        self.hydro.request_sediment_totals();
        self.run(1);
        let l = self.hydro.sediment();
        let params = SedimentParams::new(&self.reg).expect("params");
        let ch = params
            .channel_of(self.reg.id_of("loam").expect("loam"))
            .expect("channel");
        let voxel_bu = 6250i128;
        for c in 0..MAX_CHANNELS {
            let identity = i128::from(l.grid_suspended_bu[c])
                + i128::from(l.grid_pending_bu[c])
                + voxel_bu
                    * (i128::from(l.debt_voxels[c]) + i128::from(l.added_voxels[c])
                        - i128::from(l.removed_voxels[c]))
                + i128::from(l.border_out_bu[c])
                - i128::from(l.border_in_bu[c])
                + i128::from(l.exited_suspended_bu[c])
                + i128::from(l.exited_pending_bu[c])
                + i128::from(l.abandoned_bu[c]);
            assert_eq!(identity, 0, "channel {c} is not conserved: {l:?}");
        }
        assert!(self.hydro.stats().ledger_ok, "the water ledger stays exact");
        l.removed_voxels[ch]
    }
}

#[test]
fn a_river_cuts_bare_loam_deeper_than_loam_held_by_roots() {
    let (Some(mut bare), Some(mut forest)) = (scene(None), scene(Some(Forest::new(10_000.0))))
    else {
        return;
    };
    bare.run(1000);
    forest.run(1000);
    let (b, f) = (bare.removed_loam(), forest.removed_loam());
    eprintln!("loam removed: bare {b} voxels, forested {f} voxels");
    assert!(b > 50, "the river cuts the bare bed: {b} voxels");
    assert!(
        b as f64 > 1.3 * f as f64,
        "bare {b} voxels against forested {f}"
    );
}

#[test]
fn clearing_the_forest_lets_the_river_cut_where_the_roots_held_it() {
    let roots = Forest::new(10_000.0);
    let (Some(mut cleared), Some(mut control)) = (
        scene(Some(roots.clone())),
        scene(Some(Forest::new(10_000.0))),
    ) else {
        return;
    };
    cleared.run(300);
    control.run(300);
    let (c0, k0) = (cleared.removed_loam(), control.removed_loam());
    assert_eq!(c0, k0, "identical until the clearing");
    // The clear-cut: the roots vanish (the plants' dead roots would take a few game weeks to
    // rot; the decay itself is tested in the plant layer). The window must feel the change
    // through the root refresh (every 20 ticks), not through a rescan of voxels.
    roots.set(0.0);
    cleared.run(700);
    control.run(700);
    let (c1, k1) = (cleared.removed_loam(), control.removed_loam());
    eprintln!("after the clearing: cleared {c1} (was {c0}), control {k1} (was {k0})");
    assert!(
        (c1 - c0) as f64 > 1.2 * (k1 - k0) as f64,
        "the cleared reach erodes more: {} against {} voxels",
        c1 - c0,
        k1 - k0
    );
}
