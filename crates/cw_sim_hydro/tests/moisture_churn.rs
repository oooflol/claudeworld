//! How much the published soil moisture changes between publishes, with and without a climate:
//! granular matter keys its scan memo on it (`columns_signature`), so a field that changes
//! everywhere all the time defeats the memo (M7a task A, review finding).

#![allow(clippy::expect_used)]

mod common;

use common::headless;
use cw_core::coords::VoxelPos;
use cw_data::MaterialRegistry;
use cw_sim::climate::ClimatePort;
use cw_sim::{Sim, SoilMoisture};
use cw_sim_climate::{Climate, ClimateConfig, UniformClimatology};
use cw_sim_hydro::{Hydro, HydroConfig};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use std::sync::Arc;

const SIZE_XZ: i32 = 1024;
const PLATEAU: i32 = 100;

/// Runs a plateau of loam for `ticks` ticks and returns, per publish interval, the share of
/// 8 x 8 cell groups (a chunk of voxels reads about that many cells) whose moisture signature
/// changed, averaged, and the mean number of cells whose byte changed.
fn churn(precip_mm: Option<f64>, ticks: u32, start_day: f64) -> Option<(f64, f64)> {
    let gpu = headless()?;
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(SIZE_XZ, 192, SIZE_XZ),
    ));
    let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
    let loam = Voxel::from_material(reg.id_of("loam").expect("loam"));
    world.fill_box(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(SIZE_XZ, PLATEAU - 4, SIZE_XZ),
        granite,
    );
    world.fill_box(
        VoxelPos::new(0, PLATEAU - 4, 0),
        VoxelPos::new(SIZE_XZ, PLATEAU, SIZE_XZ),
        loam,
    );
    // A pond of 8 m x 8 m, 0.5 m deep.
    let water = Voxel::from_material(reg.id_of("water").expect("water"));
    world.fill_box(
        VoxelPos::new(200, PLATEAU - 8, 200),
        VoxelPos::new(280, PLATEAU, 280),
        Voxel::AIR,
    );
    world.fill_box(
        VoxelPos::new(200, PLATEAU - 8, 200),
        VoxelPos::new(280, PLATEAU - 3, 280),
        water,
    );
    let mut hcfg = HydroConfig {
        window_cells: 256,
        ..HydroConfig::default()
    };
    hcfg.weather.storm_interval_mean_days = 1.0e9;
    let mut sim = Sim::new(7);
    let port = ClimatePort::new();
    if let Some(p) = precip_mm {
        let mut ccfg = ClimateConfig::bundled().expect("data");
        ccfg.start_day = start_day;
        // Only the background (no storms), as in the quiet walk the review measured.
        ccfg.storm.storm_interval_mean_days = 1.0e9;
        ccfg.cloudburst.interval_mean_days = 0.0;
        ccfg.drought.interval_mean_days = 0.0;
        let clim = UniformClimatology {
            precipitation_mm: p,
            ..UniformClimatology::default()
        };
        let (mut c, _h) = Climate::new(ccfg, Arc::new(clim), 7);
        c.set_port(port.clone());
        sim.add_subsystem(Box::new(c), 1);
    }
    let (mut hydro, handle) = Hydro::new(gpu.device.clone(), gpu.queue.clone(), hcfg, 7).ok()?;
    if precip_mm.is_some() {
        hydro.set_climate(port);
    }
    sim.add_subsystem(Box::new(hydro), 1);
    handle.set_focus(24.0, 24.0);
    let mut last = handle.moisture_grid();
    let (mut groups_changed, mut groups, mut cells_changed, mut publishes) =
        (0u64, 0u64, 0u64, 0u64);
    for t in 0..ticks {
        sim.tick(&mut world, &reg);
        let g = handle.moisture_grid();
        if g.tick != last.tick && g.cells > 0 && last.cells == g.cells {
            publishes += 1;
            cells_changed += g
                .saturation
                .iter()
                .zip(&last.saturation)
                .filter(|(a, b)| a != b)
                .count() as u64;
            // Groups of 8 x 8 cells as voxel columns 32 wide: what a chunk scan reads.
            let n = g.cells as i32;
            for gz in 0..n / 8 {
                for gx in 0..n / 8 {
                    let (x0, z0) = (
                        (g.origin_cell.0 + gx * 8) * 4,
                        (g.origin_cell.1 + gz * 8) * 4,
                    );
                    let sig = |m: &cw_sim_hydro::MoistureGrid| {
                        m.columns_signature(x0, z0, x0 + 32, z0 + 32)
                    };
                    groups += 1;
                    groups_changed += u64::from(sig(&g) != sig(&last));
                }
            }
        }
        last = g;
        let _ = t;
    }
    eprintln!(
        "publishes: {publishes}, groups per publish: {}",
        groups / publishes.max(1)
    );
    let publishes = publishes.max(1);
    Some((
        groups_changed as f64 / groups.max(1) as f64,
        cells_changed as f64 / publishes as f64,
    ))
}

#[test]
#[ignore = "measurement (26 s)"]
fn moisture_churn_with_and_without_the_climate() {
    let ticks = 3000;
    let Some(base) = churn(None, ticks, 35.0) else {
        return;
    };
    eprintln!(
        "no climate: {:.4} of the chunk signatures change per publish, {:.1} cells",
        base.0, base.1
    );
    for (p, day) in [(800.0, 35.0), (2500.0, 35.0), (800.0, 90.0)] {
        let Some(c) = churn(Some(p), ticks, day) else {
            return;
        };
        eprintln!(
            "climate {p} mm day {day}: {:.4} of the chunk signatures change per publish, {:.1} cells",
            c.0, c.1
        );
    }
}
