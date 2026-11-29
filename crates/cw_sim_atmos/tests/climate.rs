//! The ambient air of the atmosphere follows the climate (M7a task A): a cold night lowers the
//! temperature of the reservoir, and following it does not fill the store of cells that leave
//! the window.

#![allow(clippy::expect_used)]

mod common;

use common::headless;
use cw_core::coords::VoxelPos;
use cw_data::{GasRegistry, MaterialRegistry};
use cw_sim::{ClimatePort, Sim};
use cw_sim_atmos::config::AmbientConfig;
use cw_sim_atmos::{Atmos, AtmosConfig};
use cw_sim_climate::{Climate, ClimateConfig, UniformClimatology};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use std::sync::Arc;

#[test]
fn a_cold_night_lowers_the_ambient_air() {
    let Some(gpu) = headless() else { return };
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let gases = GasRegistry::load_bundled().expect("gases");
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(1024, 320, 1024),
    ));
    let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
    world.fill_box(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(1024, 160, 1024),
        granite,
    );
    let _ = world.take_edited_chunks();

    // A short day (2 minutes) so that the test runs a night in a few hundred ticks.
    let mut ccfg = ClimateConfig::bundled().expect("data");
    ccfg.day_length_s = 120.0;
    ccfg.storm.storm_interval_mean_days = 1.0e9;
    ccfg.cloudburst.interval_mean_days = 0.0;
    ccfg.drought.interval_mean_days = 0.0;
    let clim = UniformClimatology {
        ground_height_m: 0.0,
        sea_level_y_m: 0.0,
        ..UniformClimatology::default()
    };
    let (mut climate, climate_handle) = Climate::new(ccfg, Arc::new(clim), 1);
    let port = ClimatePort::new();
    climate.set_port(port.clone());
    climate_handle.set_focus(25.0, 25.0);

    let acfg = AtmosConfig {
        window_cells: [32, 24, 32],
        ambient: AmbientConfig {
            sea_level_y_m: 0.0,
            ..AmbientConfig::default()
        },
        heat_interval_ticks: 0,
        ..AtmosConfig::default()
    };
    let (mut atmos, handle) =
        Atmos::new(gpu.device.clone(), gpu.queue.clone(), acfg, &gases, &reg).expect("atmos");
    atmos.set_climate(port.clone());
    handle.set_focus(25.0, 17.0, 25.0);
    let mut sim = Sim::new(5);
    sim.add_subsystem(Box::new(climate), 1);
    sim.add_subsystem(Box::new(atmos), 1);

    // The day starts at 9:00. Run to 14:00 (six seconds an hour), read; to 3:00, read.
    let to_hour = |sim: &mut Sim, world: &mut VoxelWorld, ticks_done: &mut u64, hour: f64| {
        loop {
            let h = (f64::from(*ticks_done as u32) * 0.05 / 120.0 + 9.0 / 24.0).fract() * 24.0;
            if (h - hour).abs() < 0.06 {
                break;
            }
            sim.tick(world, &reg);
            *ticks_done += 1;
        }
        for _ in 0..60 {
            sim.tick(world, &reg);
            *ticks_done += 1;
        }
        handle.stats()
    };
    let mut done = 0u64;
    let afternoon = to_hour(&mut sim, &mut world, &mut done, 14.0);
    // The reservoir is no longer the constant standard atmosphere.
    assert!(
        (afternoon.ambient_sea_level_k - 288.0).abs() > 0.1,
        "ambient {} K",
        afternoon.ambient_sea_level_k
    );
    // Walk the window while the air cools: the store stays small.
    handle.set_focus(60.0, 17.0, 25.0);
    let night = to_hour(&mut sim, &mut world, &mut done, 3.0);
    assert!(
        afternoon.ambient_sea_level_k - night.ambient_sea_level_k > 6.0,
        "afternoon {} K, night {} K",
        afternoon.ambient_sea_level_k,
        night.ambient_sea_level_k
    );
    assert!(night.ambient_vapour_fraction > 0.0, "the air holds vapour");
    assert!(night.ambient_vapour_fraction < 0.05);
    assert!(
        night.ledger_ok,
        "the air ledger stays exact while the ambient changes"
    );
    assert!(
        night.store_cells < 3000,
        "following the ambient must not fill the store: {} cells",
        night.store_cells
    );
    // The window moved (focus 25 m to 60 m).
    assert!(night.origin_cell.is_some());
}
