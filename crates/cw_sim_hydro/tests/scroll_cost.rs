//! The hydro window scrolling along a walk, with and without a climate attached: the number of
//! scrolls and the CPU time of the hydro (rescans of the ground columns that enter the window).
//! Review finding of M7a task A (startup cost of the walk). Ignored: a measurement.

#![allow(clippy::expect_used)]

mod common;

use common::headless;
use cw_core::coords::VoxelPos;
use cw_data::MaterialRegistry;
use cw_sim::Sim;
use cw_sim::climate::ClimatePort;
use cw_sim_climate::{Climate, ClimateConfig, UniformClimatology};
use cw_sim_hydro::{Hydro, HydroConfig};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use std::sync::Arc;

/// Walks 3 m/s along x for `ticks` ticks over a loam plateau; returns (scrolls, total hydro CPU
/// ms, slow ticks over 5 ms).
fn walk(with_climate: bool, ticks: u32, sway_m: f64) -> Option<(u32, f64, u32, f64)> {
    let gpu = headless()?;
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let size = 4096;
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(size, 192, 1024),
    ));
    let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
    let loam = Voxel::from_material(reg.id_of("loam").expect("loam"));
    world.fill_box(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(size, 96, 1024),
        granite,
    );
    world.fill_box(
        VoxelPos::new(0, 96, 0),
        VoxelPos::new(size, 100, 1024),
        loam,
    );
    let mut hcfg = HydroConfig {
        window_cells: 256,
        ..HydroConfig::default()
    };
    hcfg.weather.storm_interval_mean_days = 1.0e9;
    let mut sim = Sim::new(7);
    let port = ClimatePort::new();
    if with_climate {
        let (mut c, _h) = Climate::new(
            ClimateConfig::bundled().expect("data"),
            Arc::new(UniformClimatology::default()),
            7,
        );
        c.set_port(port.clone());
        sim.add_subsystem(Box::new(c), 1);
    }
    let (mut hydro, handle) = Hydro::new(gpu.device.clone(), gpu.queue.clone(), hcfg, 7).ok()?;
    if with_climate {
        hydro.set_climate(port);
    }
    sim.add_subsystem(Box::new(hydro), 1);
    let (mut scrolls, mut total, mut slow, mut gpu_ms) = (0u32, 0.0f64, 0u32, 0.0f64);
    let mut last_origin = None;
    for t in 0..ticks {
        let sway = sway_m * (f64::from(t) * 0.3).sin();
        handle.set_focus(40.0 + f64::from(t) * 3.0 * 0.05 + sway, 50.0);
        sim.tick(&mut world, &reg);
        let s = handle.stats();
        if t > 5 {
            total += s.cpu_ms;
            gpu_ms += s.gpu_ms.map_or(0.0, f64::from);
            slow += u32::from(s.cpu_ms > 5.0);
        }
        let o = handle.grid_view().map(|v| v.origin_cell);
        if o != last_origin {
            scrolls += 1;
            last_origin = o;
        }
    }
    Some((scrolls, total, slow, gpu_ms / f64::from(ticks)))
}

#[test]
#[ignore = "measurement"]
fn scroll_cost_with_and_without_the_climate() {
    let ticks = 1500;
    // A steady walk, and a walk that sways by 3 m to both sides (turning, strafing): the window
    // must not follow every sway.
    for sway in [0.0, 3.0] {
        for pair in 0..2 {
            let Some(a) = walk(false, ticks, sway) else {
                return;
            };
            let Some(b) = walk(true, ticks, sway) else {
                return;
            };
            eprintln!(
                "sway {sway} m, pair {pair}: without climate {} scrolls, {:.0} ms hydro CPU, {} slow ticks, GPU {:.3} ms per tick; with climate {} scrolls, {:.0} ms, {} slow ticks, GPU {:.3} ms",
                a.0, a.1, a.2, a.3, b.0, b.1, b.2, b.3
            );
            assert!(
                b.0 <= a.0,
                "a climate must not make the window scroll more often"
            );
        }
    }
}
