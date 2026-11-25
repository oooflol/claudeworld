//! The voxel water next to a real hydro grid (needs a GPU; skipped without one): a cave behind
//! a pond fills when the pond floods and drains when the pond is let out, and no water is
//! created or lost across the interface.
#![allow(clippy::expect_used)]

use cw_core::coords::VoxelPos;
use cw_data::MaterialRegistry;
use cw_gpu::{GpuConfig, HeadlessGpu};
use cw_sim::CouplingPort;
use cw_sim::Sim;
use cw_sim::units::{W_PER_FILL, W_PER_HU};
use cw_sim_fluid3d::{Fluid3d, Fluid3dConfig, Fluid3dHandle};
use cw_sim_hydro::{Hydro, HydroConfig, HydroHandle};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};

const SIZE_XZ: i32 = 512;
const SIZE_Y: i32 = 192;
const PLATEAU: i32 = 100;
/// Bed of the pond and floor of the cave.
const BED: i32 = 92;

fn p(x: i32, y: i32, z: i32) -> VoxelPos {
    VoxelPos::new(x, y, z)
}

struct Scene {
    reg: MaterialRegistry,
    world: VoxelWorld,
    sim: Sim,
    hydro: HydroHandle,
    fluid: Fluid3dHandle,
    water: Voxel,
    initial_w: u64,
    _gpu: HeadlessGpu,
}

fn headless() -> Option<HeadlessGpu> {
    match HeadlessGpu::new_blocking(GpuConfig::default()) {
        Ok(g) => Some(g),
        Err(e) => {
            eprintln!("no GPU adapter ({e}); skipping");
            None
        }
    }
}

/// A granite plateau (ground at [`PLATEAU`]) with a walled pond `x 200..240, z 230..270` dug to
/// [`BED`] holding `pond_depth` voxels of water, and a tunnel from its east wall under a 2
/// voxel roof: `x 240..270, z 246..254, y BED..98`.
fn scene(pond_depth: i32) -> Option<Scene> {
    let gpu = headless()?;
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let mut world = VoxelWorld::new(VoxelBounds::new(p(0, 0, 0), p(SIZE_XZ, SIZE_Y, SIZE_XZ)));
    let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
    world.fill_box(p(0, 0, 0), p(SIZE_XZ, PLATEAU, SIZE_XZ), granite);
    let water = Voxel::from_material(reg.id_of("water").expect("water")).with_aux(255);
    world.fill_box(p(200, BED, 230), p(240, PLATEAU, 270), Voxel::AIR);
    world.fill_box(p(240, BED, 246), p(270, 98, 254), Voxel::AIR);
    world.fill_box(p(200, BED, 230), p(240, BED + pond_depth, 270), water);
    let initial_w = (40 * 40 * pond_depth) as u64 * 255 * W_PER_FILL;
    let mut cfg = HydroConfig {
        window_cells: 64,
        evaporation_mm_per_day: 0.0,
        ..HydroConfig::default()
    };
    cfg.weather.storm_interval_mean_days = 1.0e9;
    let (mut hydro, hydro_handle) =
        Hydro::new(gpu.device.clone(), gpu.queue.clone(), cfg, 7).expect("hydro");
    let port = CouplingPort::new();
    hydro.set_coupling(port.clone());
    let (fluid, fluid_handle) = Fluid3d::new(Fluid3dConfig {
        check_conservation: true,
        ..Fluid3dConfig::default()
    });
    let fluid = fluid.with_port(port);
    let mut sim = Sim::new(7);
    sim.add_subsystem(Box::new(fluid), 1);
    sim.add_subsystem(Box::new(hydro), 1);
    hydro_handle.set_focus(24.0, 24.0);
    Some(Scene {
        reg,
        world,
        sim,
        hydro: hydro_handle,
        fluid: fluid_handle,
        water,
        initial_w,
        _gpu: gpu,
    })
}

impl Scene {
    fn run(&mut self, ticks: u32) {
        for _ in 0..ticks {
            self.sim.tick(&mut self.world, &self.reg);
        }
    }

    /// Water in the voxels of a box in W.
    fn voxel_w(&self, min: (i32, i32, i32), max: (i32, i32, i32)) -> u64 {
        let id = self.water.material();
        let mut w = 0;
        for z in min.2..max.2 {
            for y in min.1..max.1 {
                for x in min.0..max.0 {
                    let v = self.world.get(p(x, y, z));
                    if v.material() == id {
                        w += u64::from(if v.aux() == 0 { 255 } else { v.aux() }) * W_PER_FILL;
                    }
                }
            }
        }
        w
    }

    fn cave_w(&self) -> u64 {
        self.voxel_w((240, 80, 240), (275, 110, 260))
    }

    fn all_voxel_w(&self) -> u64 {
        self.voxel_w((0, 0, 0), (SIZE_XZ, SIZE_Y, SIZE_XZ))
    }

    /// Water in the grid in W.
    fn grid_w(&self) -> u64 {
        let snap = self.hydro.snapshot().expect("snapshot");
        snap.depth_hu.iter().map(|&d| d.max(0) as u64).sum::<u64>() * W_PER_HU
    }

    fn store_w(&self) -> u64 {
        self.hydro.store().iter().map(|e| e.2).sum()
    }
}

/// Water in voxels, in the grid, in the hydro's store, in transit between the two sides and
/// what left through the border. Call it after a whole tick.
fn total_w(s: &Scene) -> u64 {
    let l = s.hydro.ledger();
    s.all_voxel_w()
        + s.grid_w()
        + s.store_w()
        + s.fluid.water_in_transit_w()
        + l.boundary_out_hu * W_PER_HU
}

/// Runs `ticks` ticks; every `step` ticks the ledgers hold and (when `exact` is the expected
/// total) the water in all places adds up to it.
fn run_checked(s: &mut Scene, ticks: u32, step: u32, exact: Option<u64>) {
    let mut done = 0;
    while done < ticks {
        s.run(step);
        done += step;
        let st = s.fluid.stats();
        assert_eq!(st.conservation_violations, 0);
        let l = s.hydro.ledger();
        assert!(l.violations.is_empty(), "{:?}", l.violations);
        if let Some(expected) = exact {
            assert_eq!(total_w(s), expected, "water lost or created at tick {done}");
        }
    }
}

/// Hands the interface water back, flushes the window into the voxels and returns what is left
/// outside (the hydro's store and the pool remainder).
fn flush(s: &mut Scene) -> u64 {
    s.fluid.flush();
    s.run(2);
    assert!(s.fluid.flushed());
    s.hydro.flush_and_stop();
    s.run(1);
    assert!(s.hydro.flushed());
    s.store_w() + s.fluid.flush_lost_w()
}

#[test]
fn cave_fills_when_the_pond_floods_and_drains_when_it_is_let_out() {
    let Some(mut s) = scene(2) else {
        return;
    };
    // The pond is promoted to the grid, the cave mouth is found, water flows in.
    run_checked(&mut s, 400, 20, None);
    let st = s.fluid.stats();
    assert!(st.interface.faces > 0, "faces found: {st:?}");
    let level_a = s.cave_w();
    assert!(level_a > 0, "water entered the cave: {st:?}");
    eprintln!("cave after 400 ticks: {} fill steps", level_a / W_PER_FILL);

    // Flood: three more voxel layers on the pond (sky-exposed, promoted by the hydro).
    let water = s.water;
    s.world
        .fill_box(p(200, BED + 2, 230), p(240, BED + 5, 270), water);
    let added_w = 40 * 40 * 3 * 255 * W_PER_FILL;
    run_checked(&mut s, 600, 20, None);
    let level_b = s.cave_w();
    eprintln!("cave after the flood: {} fill steps", level_b / W_PER_FILL);
    assert!(level_b > level_a * 2, "the cave filled further");

    // Let the pond out: cut the west wall down below the bed, to the window border.
    s.world
        .fill_box(p(96, BED - 3, 230), p(200, PLATEAU, 270), Voxel::AIR);
    run_checked(&mut s, 1200, 20, None);
    let level_c = s.cave_w();
    eprintln!(
        "cave after the pond drained: {} fill steps",
        level_c / W_PER_FILL
    );
    assert!(
        level_c * 10 < level_b,
        "the cave drained back (peak {level_b} W, now {level_c} W)"
    );
    // Everything is accounted for at the end: voxels + store + border outflow = water put in.
    let outside = flush(&mut s);
    let out_w = s.hydro.ledger().boundary_out_hu * W_PER_HU;
    assert_eq!(
        s.all_voxel_w() + outside + out_w,
        s.initial_w + added_w,
        "water at the end"
    );
}

#[test]
fn water_is_conserved_across_the_interface_every_few_ticks() {
    let Some(mut s) = scene(3) else {
        return;
    };
    let initial = s.initial_w;
    assert_eq!(s.all_voxel_w(), initial);
    run_checked(&mut s, 240, 8, Some(initial));
    assert!(s.cave_w() > 0, "water crossed the interface");
    let st = s.fluid.stats();
    assert!(st.interface.fill_in > 0, "{st:?}");
    // A flood: more water on the pond, then the cave level follows.
    let water = s.water;
    s.world
        .fill_box(p(200, BED + 3, 230), p(240, BED + 6, 270), water);
    let expected = initial + 40 * 40 * 3 * 255 * W_PER_FILL;
    // The promotion happens within a tick or two; check from there on.
    s.run(3);
    run_checked(&mut s, 240, 8, Some(expected));
    let st = s.fluid.stats();
    eprintln!("{st:?}");
    assert!(st.interface.given_hu + st.interface.taken_hu > 0);
    let outside = flush(&mut s);
    assert_eq!(s.all_voxel_w() + outside, expected);
}

/// Voxel water that becomes sky-exposed inside the window (the roof is dug away) is promoted
/// to the grid by the hydro's rescan, and nothing is lost on the way.
#[test]
fn opening_the_roof_promotes_the_cave_water_to_the_grid() {
    let Some(mut s) = scene(3) else {
        return;
    };
    let initial = s.initial_w;
    run_checked(&mut s, 400, 20, Some(initial));
    let in_cave = s.cave_w();
    assert!(in_cave > 0);
    // Dig the 2 voxel roof away over the whole tunnel.
    s.world
        .fill_box(p(240, 98, 246), p(270, PLATEAU, 254), Voxel::AIR);
    run_checked(&mut s, 200, 8, None);
    // The tunnel is an open trench now: its water belongs to the grid (above the first voxel
    // that is solid in each column, which is the floor).
    assert_eq!(s.cave_w(), 0, "no voxel water is left in the opened tunnel");
    assert_eq!(total_w(&s), initial, "nothing was lost");
}
