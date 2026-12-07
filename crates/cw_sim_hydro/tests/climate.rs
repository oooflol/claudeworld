//! The hydro window with a climate attached (M7a task A): rain and evaporation per climate block,
//! the window aligned to half a block, and the flows reported back exactly.

#![allow(clippy::expect_used)]

mod common;

use common::headless;
use cw_core::coords::VoxelPos;
use cw_data::MaterialRegistry;
use cw_sim::Sim;
use cw_sim::climate::{ClimatePort, SourceField};
use cw_sim_climate::{
    Climate, ClimateConfig, ClimateHandle, Footprint, UniformClimatology, WeatherEvent,
};
use cw_sim_hydro::{Hydro, HydroConfig, HydroHandle};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use std::sync::Arc;

const SIZE_XZ: i32 = 512;
const SIZE_Y: i32 = 192;
const PLATEAU: i32 = 100;

struct Scene {
    reg: MaterialRegistry,
    world: VoxelWorld,
    sim: Sim,
    hydro: HydroHandle,
    climate: Option<ClimateHandle>,
    port: ClimatePort,
    _gpu: cw_gpu::HeadlessGpu,
}

fn hydro_config() -> HydroConfig {
    let mut cfg = HydroConfig {
        window_cells: 64,
        evaporation_mm_per_day: 0.0,
        ..HydroConfig::default()
    };
    cfg.weather.storm_interval_mean_days = 1.0e9;
    cfg
}

fn climate_config() -> ClimateConfig {
    let mut cfg = ClimateConfig::bundled().expect("data");
    cfg.storm.storm_interval_mean_days = 1.0e9;
    cfg.cloudburst.interval_mean_days = 0.0;
    cfg.drought.interval_mean_days = 0.0;
    cfg
}

/// A plateau of loam on granite. With `with_climate` a real climate runs before the hydro,
/// otherwise the test posts source fields itself.
fn scene(with_climate: bool) -> Option<Scene> {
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
        VoxelPos::new(SIZE_XZ, PLATEAU - 4, SIZE_XZ),
        granite,
    );
    world.fill_box(
        VoxelPos::new(0, PLATEAU - 4, 0),
        VoxelPos::new(SIZE_XZ, PLATEAU, SIZE_XZ),
        loam,
    );
    let port = ClimatePort::new();
    let mut sim = Sim::new(7);
    let mut climate_handle = None;
    if with_climate {
        let (mut climate, handle) =
            Climate::new(climate_config(), Arc::new(UniformClimatology::default()), 7);
        climate.set_port(port.clone());
        sim.add_subsystem(Box::new(climate), 1);
        climate_handle = Some(handle);
    }
    let (mut hydro, handle) =
        Hydro::new(gpu.device.clone(), gpu.queue.clone(), hydro_config(), 7).expect("hydro");
    hydro.set_climate(port.clone());
    sim.add_subsystem(Box::new(hydro), 1);
    // The window of 64 cells centred on (25.6 m, 25.6 m).
    handle.set_focus(25.6, 25.6);
    Some(Scene {
        reg,
        world,
        sim,
        hydro: handle,
        climate: climate_handle,
        port,
        _gpu: gpu,
    })
}

impl Scene {
    fn run(&mut self, ticks: u32) {
        for _ in 0..ticks {
            self.sim.tick(&mut self.world, &self.reg);
        }
    }
}

#[test]
fn rain_and_evaporation_follow_the_field_and_are_reported_per_block() {
    let Some(mut s) = scene(false) else { return };
    s.run(3);
    // The window is aligned to half a block and posted to the port.
    let w = s.port.hydro_window().expect("the hydro posted its window");
    assert_eq!(w.cells, 64);
    assert_eq!(w.origin_cell.0.rem_euclid(16), 0);
    assert_eq!(w.origin_cell.1.rem_euclid(16), 0);
    let first = w.first_block();
    let blocks = w.blocks();
    // Rain of 2 um per tick on the west blocks (first column), evaporation of 0.5 um per tick
    // everywhere.
    let count = (blocks.0 * blocks.1) as usize;
    let field = SourceField {
        version: 1,
        block0: first,
        blocks,
        liquid_um: (0..count)
            .map(|i| if i as i32 % blocks.0 == 0 { 2.0 } else { 0.0 })
            .collect(),
        evap_um: vec![0.5; count],
    };
    s.port.publish_field(field);
    s.port.take_flows();
    let before = s.hydro.ledger();
    s.run(400);
    let after = s.hydro.ledger();
    let flows = s.port.take_flows();
    let rain: u64 = flows.iter().map(|f| f.liquid_hu).sum();
    let evap: u64 = flows.iter().map(|f| f.evaporated_hu).sum();
    assert_eq!(
        rain,
        after.rain_hu - before.rain_hu,
        "flows are the hydro's rain"
    );
    assert_eq!(
        evap,
        after.evaporated_hu - before.evaporated_hu,
        "flows are the hydro's evaporation"
    );
    assert!(evap > 0, "puddles evaporate");
    for f in &flows {
        if f.liquid_hu > 0 {
            assert_eq!(
                f.block.0, first.0,
                "rain only on the first column of blocks: {f:?}"
            );
        }
    }
    // 2 um on 32 x 32 cells per tick, over the ticks that were collected, per block row.
    let per_row: Vec<u64> = (0..blocks.1)
        .map(|z| {
            flows
                .iter()
                .filter(|f| f.block == (first.0, first.1 + z))
                .map(|f| f.liquid_hu)
                .sum()
        })
        .collect();
    for hu in per_row {
        let expected = 2.0 * 1024.0 * 399.0;
        assert!(
            (hu as f64 / expected - 1.0).abs() < 0.02,
            "block rain {hu} against {expected}"
        );
    }
    assert!(s.hydro.stats().ledger_ok);
}

#[test]
fn a_storm_over_half_the_window_rains_on_that_half_and_the_books_agree() {
    let Some(mut s) = scene(true) else { return };
    s.run(3);
    let w = s.port.hydro_window().expect("window");
    // The storm covers x < the start of the second column of blocks.
    let second_column_m = f64::from((w.first_block().0 + 1) * 32) * 0.4;
    let climate = s.climate.clone().expect("climate");
    let baseline = s.hydro.snapshot().expect("snapshot");
    climate.trigger_event(WeatherEvent::storm(
        0.0,
        120.0,
        400.0,
        Footprint::Rect {
            min_m: (-1.0e5, -1.0e5),
            max_m: (second_column_m, 1.0e5),
        },
    ));
    // The storm, then time for the last flows to arrive.
    s.run(2_400 + 200);
    let snap = climate.snapshot();
    let hydro = s.hydro.ledger();
    assert!(hydro.rain_hu > 0, "it rained");
    assert_eq!(
        snap.ledger.to_hydro_hu, hydro.rain_hu,
        "the climate booked exactly the rain the hydro counted"
    );
    // Evaporation goes on after the storm (puddles), so the last flows are still on their way:
    // the climate has everything but the last update interval.
    let lag = hydro.evaporated_hu - snap.ledger.evaporated_hu;
    assert!(
        snap.ledger.evaporated_hu <= hydro.evaporated_hu && lag * 100 <= hydro.evaporated_hu,
        "the climate booked the evaporation of the hydro: {} of {}",
        snap.ledger.evaporated_hu,
        hydro.evaporated_hu
    );
    assert!(s.hydro.stats().ledger_ok);
    // Rain fell on the first column of blocks only: the water that the storm added (the soil
    // starts half full everywhere) is in the west, the east got only what flowed over the line.
    let snapshot = s.hydro.snapshot().expect("snapshot");
    let n = 64usize;
    let origin = (
        w.origin_cell.0.rem_euclid(64) as usize,
        w.origin_cell.1.rem_euclid(64) as usize,
    );
    let split = (((w.first_block().0 + 1) * 32) - w.origin_cell.0) as usize;
    let (mut west, mut east, mut far_east) = (0i64, 0i64, 0i64);
    for lz in 0..n {
        for lx in 0..n {
            let slot = ((lz + origin.1) % n) * n + (lx + origin.0) % n;
            let total = |g: &cw_sim_hydro::GridSnapshot| {
                i64::from(g.depth_hu[slot].max(0)) + i64::from(g.soil_w_hu[slot])
            };
            let added = total(&snapshot) - total(&baseline);
            if lx < split {
                west += added;
            } else {
                east += added;
                if lx >= split + (n - split) / 2 {
                    far_east += added;
                }
            }
        }
    }
    assert!(west > 0, "water was added in the west");
    // What reached the east flowed over the line of the storm (sheet flow of a hard rain on flat
    // ground, seepage); far from it nothing fell.
    assert!(east < west / 4, "east {east} HU against west {west} HU");
    assert!(
        far_east.abs() < west / 100,
        "far east {far_east} HU against west {west} HU"
    );
    climate.request_checkpoint();
    s.run(25);
    let bytes = climate.take_checkpoint().expect("checkpoint");
    assert!(bytes.starts_with(b"CLM1"));
}
