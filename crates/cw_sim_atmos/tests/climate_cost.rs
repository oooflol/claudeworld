//! The whole stack (granular, hydro, atmosphere, with and without the climate) over a walk on a
//! plateau with a pond: per-subsystem CPU time (which includes the waits for the GPU) and GPU
//! time per tick. Ignored: a measurement for the review of M7a task A.

#![allow(clippy::expect_used)]

mod common;

use common::headless;
use cw_core::coords::VoxelPos;
use cw_data::{GasRegistry, MaterialRegistry};
use cw_sim::{ClimatePort, Sim};
use cw_sim_atmos::{Atmos, AtmosConfig};
use cw_sim_climate::{Climate, ClimateConfig, UniformClimatology};
use cw_sim_hydro::{Hydro, HydroConfig};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use std::sync::Arc;

/// Returns the mean ms per tick of (climate, granular, hydro, atmos, whole tick) and the mean GPU
/// ms of (hydro, atmos).
fn run(with_climate: bool, ticks: u32, step_k: f64) -> Option<([f64; 5], [f64; 2])> {
    let gpu = headless()?;
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let gases = GasRegistry::load_bundled().expect("gases");
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(4096, 320, 1024),
    ));
    let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
    let loam = Voxel::from_material(reg.id_of("loam").expect("loam"));
    let water = Voxel::from_material(reg.id_of("water").expect("water"));
    world.fill_box(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(4096, 156, 1024),
        granite,
    );
    world.fill_box(
        VoxelPos::new(0, 156, 0),
        VoxelPos::new(4096, 160, 1024),
        loam,
    );
    for k in 0..6 {
        let x = 400 + k * 500;
        world.fill_box(
            VoxelPos::new(x, 152, 200),
            VoxelPos::new(x + 120, 160, 320),
            Voxel::AIR,
        );
        world.fill_box(
            VoxelPos::new(x, 152, 200),
            VoxelPos::new(x + 120, 157, 320),
            water,
        );
    }
    let _ = world.take_edited_chunks();
    let port = ClimatePort::new();
    let mut sim = Sim::new(5);
    if with_climate {
        let clim = UniformClimatology {
            ground_height_m: 16.0,
            sea_level_y_m: 0.0,
            ..UniformClimatology::default()
        };
        let (mut c, _h) = Climate::new(ClimateConfig::bundled().expect("data"), Arc::new(clim), 1);
        c.set_port(port.clone());
        sim.add_subsystem(Box::new(c), 1);
    }
    sim.add_subsystem(Box::new(cw_sim_granular::Granular::new()), 1);
    let mut hcfg = HydroConfig {
        window_cells: 480,
        ..HydroConfig::default()
    };
    hcfg.weather.storm_interval_mean_days = 1.0e9;
    let (mut hydro, hh) = Hydro::new(gpu.device.clone(), gpu.queue.clone(), hcfg, 7).ok()?;
    let acfg = AtmosConfig {
        ambient: cw_sim_atmos::config::AmbientConfig {
            sea_level_y_m: 0.0,
            ..Default::default()
        },
        ambient_step_k: step_k,
        ..AtmosConfig::default()
    };
    let (mut atmos, ah) =
        Atmos::new(gpu.device.clone(), gpu.queue.clone(), acfg, &gases, &reg).ok()?;
    if with_climate {
        hydro.set_climate(port.clone());
        atmos.set_climate(port);
    }
    sim.add_subsystem(Box::new(hydro), 1);
    sim.add_subsystem(Box::new(atmos), 1);
    let (mut sums, mut gpu_h, mut gpu_a, mut n) = ([0.0f64; 5], 0.0, 0.0, 0.0);
    for t in 0..ticks {
        let x = 30.0 + f64::from(t) * 0.15;
        hh.set_focus(x, 25.0);
        ah.set_focus(x, 17.0, 25.0);
        sim.tick(&mut world, &reg);
        if t >= 100 {
            let st = sim.stats();
            let ms = |name: &str| {
                st.subsystems
                    .iter()
                    .find(|s| s.name == name)
                    .map_or(0.0, |s| s.last_ms)
            };
            sums[0] += ms("climate");
            sums[1] += ms("granular");
            sums[2] += ms("hydro");
            sums[3] += ms("atmos");
            sums[4] += st.subsystems.iter().map(|s| s.last_ms).sum::<f64>();
            gpu_h += hh.stats().gpu_ms.map_or(0.0, f64::from);
            gpu_a += ah.stats().gpu_ms.map_or(0.0, f64::from);
            n += 1.0;
        }
    }
    let st = ah.stats();
    eprintln!(
        "  atmos at the end: awake {} of {} tiles, heat tiles {}, substeps {}, store {} cells, ambient {:.2} K",
        st.awake_tiles,
        st.tiles,
        st.heat_tiles,
        st.substeps,
        st.store_cells,
        st.ambient_sea_level_k
    );
    Some((sums.map(|s| s / n), [gpu_h / n, gpu_a / n]))
}

#[test]
#[ignore = "measurement"]
fn the_stack_with_and_without_the_climate() {
    let mut base = None;
    for pair in 0..2 {
        let Some(a) = run(false, 900, 0.5) else {
            return;
        };
        eprintln!(
            "pair {pair}: no climate: granular {:.2} hydro {:.2} atmos {:.2} total {:.2} ms, GPU hydro {:.3} atmos {:.3}",
            a.0[1], a.0[2], a.0[3], a.0[4], a.1[0], a.1[1]
        );
        base = Some(a);
        for step in [0.0, 0.25, 0.5, 1.0] {
            let Some(b) = run(true, 900, step) else {
                return;
            };
            eprintln!(
                "pair {pair}: climate, ambient step {step} K: granular {:.2} hydro {:.2} atmos {:.2} total {:.2} ms, GPU hydro {:.3} atmos {:.3}",
                b.0[1], b.0[2], b.0[3], b.0[4], b.1[0], b.1[1]
            );
        }
    }
    let _ = base;
}
