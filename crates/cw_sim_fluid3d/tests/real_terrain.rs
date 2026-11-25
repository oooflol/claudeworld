//! The voxel water on generated terrain next to a real hydro grid (ignored: generating the plan
//! takes about 20 s, and it needs a GPU). It prints how the notches of the cut banks fill and how
//! quickly the water in them comes to rest.
#![allow(clippy::expect_used)]

use cw_core::coords::ChunkPos;
use cw_core::coords::VoxelPos;
use cw_data::MaterialRegistry;
use cw_gpu::{GpuConfig, HeadlessGpu};
use cw_sim::CouplingPort;
use cw_sim::Sim;
use cw_sim_fluid3d::{Fluid3d, Fluid3dConfig};
use cw_sim_hydro::{Hydro, HydroConfig};
use cw_voxel::{ChunkSource, VoxelBounds, VoxelWorld};
use cw_worldgen::{PlanChunkSource, WorldConfig, WorldPlan, WorldgenData};
use std::sync::Arc;

#[test]
#[ignore = "needs a GPU and takes a minute"]
fn notches_next_to_a_river_come_to_rest() {
    let Ok(gpu) = HeadlessGpu::new_blocking(GpuConfig::default()) else {
        eprintln!("no GPU");
        return;
    };
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let data = WorldgenData::load_bundled(&reg).expect("worldgen data");
    let cfg = WorldConfig {
        seed: 1,
        ..WorldConfig::default()
    };
    let plan = Arc::new(WorldPlan::generate(&cfg, &reg, &data).expect("plan"));
    let source = PlanChunkSource::new(plan.clone(), &reg, &data).expect("source");
    let to_v = |m: f32| (m / 0.1).round() as i32;
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(to_v(cfg.size_m.0), to_v(cfg.height_m), to_v(cfg.size_m.1)),
    ));
    world.set_edits_need_loaded(true);
    let (cx0, cx1) = (590, 640);
    let (cz0, cz1) = (396, 446);
    let cy_top = (cfg.height_m / 3.2) as i32;
    for cz in cz0..cz1 {
        for cx in cx0..cx1 {
            for cy in 0..cy_top {
                let pos = ChunkPos::new(cx, cy, cz);
                match source.generate_chunk(pos) {
                    Some(c) => {
                        world.insert_chunk(pos, c);
                    }
                    None => {
                        world.mark_loaded_air(pos);
                    }
                }
            }
        }
    }
    let _ = world.take_edited_chunks();
    let mut hcfg = HydroConfig {
        window_cells: 128,
        ..HydroConfig::default()
    };
    hcfg.weather.storm_interval_mean_days = 1.0e9;
    let (mut hydro, hh) =
        Hydro::new(gpu.device.clone(), gpu.queue.clone(), hcfg, 7).expect("hydro");
    let port = CouplingPort::new();
    hydro.set_coupling(port.clone());
    let (fluid, fh) = Fluid3d::new(Fluid3dConfig::default());
    let mut sim = Sim::new(7);
    sim.add_subsystem(Box::new(fluid.with_port(port)), 1);
    sim.add_subsystem(Box::new(hydro), 1);
    hh.set_focus(1970.0, 1346.0);
    for t in 0..400 {
        sim.tick(&mut world, &reg);
        if t % 100 == 99 {
            let s = fh.stats();
            println!(
                "tick {t}: chunks {} changed {} liquid {} faces {} cells {} in {} out {} given {} taken {} pool {} ms {:.2} (if {:.2} ca {:.2})",
                s.chunks,
                s.changed_chunks,
                s.liquid_voxels,
                s.interface.faces,
                s.interface.cells,
                s.interface.fill_in,
                s.interface.fill_out,
                s.interface.given_hu,
                s.interface.taken_hu,
                s.pool_w,
                s.tick_ms,
                s.interface_ms,
                s.ca_ms
            );
        }
        if t == 399 {
            let snap = hh.snapshot().expect("snapshot");
            let (ox, oz) = hh.stats().origin_cell.expect("origin");
            let n = 128i32;
            // Rows of 1 m: wet cells show depth in cm.
            for zc in (3350..3420).step_by(3) {
                let mut line = format!("z {:6.1}: ", f64::from(zc) * 0.4);
                for xc in (4860..4960).step_by(3) {
                    let (lx, lz) = (xc - ox, zc - oz);
                    if !(0..n).contains(&lx) || !(0..n).contains(&lz) {
                        line += "  ?  ";
                        continue;
                    }
                    let slot = ((lz + (oz.rem_euclid(n))).rem_euclid(n) * n
                        + (lx + ox.rem_euclid(n)).rem_euclid(n))
                        as usize;
                    let d = snap.depth_hu[slot] / 10_000;
                    let g = snap.ground_um[slot] / 100_000;
                    line += &format!("{g:3}/{d:<2} ");
                }
                println!("{line}");
            }
            println!(
                "x from {:.1} step 1.2 m; ground voxel/depth cm",
                f64::from(4860) * 0.4
            );
        }
    }
}
