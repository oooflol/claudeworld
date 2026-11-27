//! Blocks placed on dry and wet ground next to a real hydro grid (needs a GPU; skipped
//! without one): no water is created, and the water that ends up at a block is accounted for.
#![allow(clippy::expect_used)]

use cw_core::coords::VoxelPos;
use cw_core::glam::Vec3;
use cw_data::{MaterialRegistry, Phase};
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
/// The box that holds all voxel water of these scenes (the basin and what is built over it).
const WET: ((i32, i32, i32), (i32, i32, i32)) = ((120, 80, 120), (360, 140, 360));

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
    granite: Voxel,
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

/// A granite plateau with a one-voxel-deep basin `x, z 140..340` (floor `PLATEAU - 1`) holding
/// a film of `fill` steps (0: dry).
fn scene(fill: u8) -> Option<Scene> {
    scene_with(fill, 0)
}

/// Like [`scene`]; with `pond > 0` the basin is `pond + 2` voxels deep and holds `pond` full
/// voxels of water instead of a film.
fn scene_with(fill: u8, pond: i32) -> Option<Scene> {
    let gpu = headless()?;
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let mut world = VoxelWorld::new(VoxelBounds::new(p(0, 0, 0), p(SIZE_XZ, SIZE_Y, SIZE_XZ)));
    let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
    world.fill_box(p(0, 0, 0), p(SIZE_XZ, PLATEAU, SIZE_XZ), granite);
    let floor = if pond > 0 {
        PLATEAU - pond - 2
    } else {
        PLATEAU - 1
    };
    world.fill_box(p(140, floor, 140), p(340, PLATEAU, 340), Voxel::AIR);
    let water = Voxel::from_material(reg.id_of("water").expect("water"));
    if pond > 0 {
        world.fill_box(
            p(140, floor, 140),
            p(340, floor + pond, 340),
            water.with_aux(255),
        );
    } else if fill > 0 {
        world.fill_box(
            p(140, PLATEAU - 1, 140),
            p(340, PLATEAU, 340),
            water.with_aux(fill),
        );
    }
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
        granite,
        _gpu: gpu,
    })
}

impl Scene {
    fn run(&mut self, ticks: u32) {
        for _ in 0..ticks {
            self.sim.tick(&mut self.world, &self.reg);
        }
    }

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

    fn grid_w(&self) -> u64 {
        let snap = self.hydro.snapshot().expect("snapshot");
        snap.depth_hu.iter().map(|&d| d.max(0) as u64).sum::<u64>() * W_PER_HU
    }

    fn soil_w(&self) -> u64 {
        let snap = self.hydro.snapshot().expect("snapshot");
        snap.soil_w_hu.iter().map(|&d| u64::from(d)).sum::<u64>() * W_PER_HU
    }

    fn store_w(&self) -> u64 {
        self.hydro.store().iter().map(|e| e.2).sum()
    }

    /// All water: voxels, grid surface and soil, store, in transit, gone through the border.
    fn total_w(&self) -> u64 {
        let l = self.hydro.ledger();
        self.voxel_w(WET.0, WET.1)
            + self.grid_w()
            + self.soil_w()
            + self.store_w()
            + self.fluid.water_in_transit_w()
            + (l.boundary_out_hu + l.drained_hu) * W_PER_HU
    }

    /// Places a sphere of granite like the app's brush: centred on the voxel `c`, radius in
    /// metres, replacing only gas.
    fn place_sphere(&mut self, c: (i32, i32, i32), radius_m: f32) -> usize {
        let reg = &self.reg;
        let g = self.granite;
        let centre = Vec3::new(c.0 as f32 + 0.5, c.1 as f32 + 0.5, c.2 as f32 + 0.5) * 0.1;
        self.world.edit_sphere(centre, radius_m, |_, old| {
            let gas = reg
                .get(old.material())
                .is_none_or(|m| m.phase == Phase::Gas);
            if gas { g } else { old }
        })
    }

    fn report(&self, label: &str, near: ((i32, i32, i32), (i32, i32, i32))) {
        let st = self.fluid.stats();
        eprintln!(
            "{label:<28} total {:>12} W | grid {:>12} soil {:>8} voxels {:>10} near {:>9} store {:>6} transit {:>8} | fill_in {:>7} fill_out {:>7} faces {:>5}",
            self.total_w(),
            self.grid_w(),
            self.soil_w(),
            self.voxel_w(WET.0, WET.1),
            self.voxel_w(near.0, near.1),
            self.store_w(),
            self.fluid.water_in_transit_w(),
            st.interface.fill_in,
            st.interface.fill_out,
            st.interface.faces,
        );
    }
}

/// Places single spheres, a stack and a slab on pillars; checks the total every tick.
fn placements(fill: u8) -> Vec<(String, u64)> {
    let Some(mut s) = scene(fill) else {
        return Vec::new();
    };
    s.run(40);
    let total0 = s.total_w();
    let near = ((150, PLATEAU - 2, 150), (330, PLATEAU + 30, 330));
    s.report("settled", near);
    let mut out = Vec::new();
    let mut check = |s: &mut Scene, label: &str, ticks: u32| {
        for t in 0..ticks {
            s.run(1);
            assert_eq!(s.total_w(), total0, "{label}: water changed at tick {t}");
        }
        s.report(label, near);
        out.push((label.to_string(), s.voxel_w(near.0, near.1)));
    };
    // A 0.5 m sphere on the floor (the brush default), as the app centres it on the first free
    // voxel above the hit.
    s.place_sphere((180, PLATEAU - 1, 180), 0.5);
    check(&mut s, "sphere on the floor", 60);
    // A second one on top of it: the stack bulges over the ground.
    s.place_sphere((180, PLATEAU + 9, 180), 0.5);
    check(&mut s, "sphere on a sphere", 60);
    // A big sphere (1.5 m).
    s.place_sphere((240, PLATEAU - 1, 240), 1.5);
    check(&mut s, "1.5 m sphere", 60);
    // A slab on four pillars: a roof 4 voxels over the wet floor.
    let g = s.granite;
    for (x, z) in [(280, 180), (296, 180), (280, 196), (296, 196)] {
        s.world
            .fill_box(p(x, PLATEAU - 1, z), p(x + 2, PLATEAU + 3, z + 2), g);
    }
    s.world
        .fill_box(p(280, PLATEAU + 3, 180), p(298, PLATEAU + 5, 198), g);
    check(&mut s, "slab on pillars", 120);
    out
}

#[test]
fn blocks_on_dry_ground_bring_no_water() {
    for (label, w) in placements(0) {
        assert_eq!(w, 0, "{label}: voxel water at a block on dry ground");
    }
}

#[test]
fn blocks_on_wet_ground_create_no_water() {
    placements(64);
}

/// Highest water surface of the grid in voxels (ground + depth over the wet cells).
fn max_surface_voxels(s: &Scene) -> f64 {
    let snap = s.hydro.snapshot().expect("snapshot");
    snap.ground_um
        .iter()
        .zip(&snap.depth_hu)
        .filter(|(_, d)| **d > 0)
        .map(|(g, d)| f64::from(*g + *d) / 100_000.0)
        .fold(f64::MIN, f64::max)
}

/// Spheres at the bank, a stack in a 30 cm pond and a roof over its edge: the water that runs
/// into the open voxels under and between them stays below the pond's surface, and when the
/// window is flushed every drop is accounted for. (The sum over voxels, grid, store and the
/// interface is not exact on every tick here: for a few hundred ticks up to about 200 HU are in
/// a place it does not see, and they come back; the flush closes the books exactly.)
#[test]
fn blocks_in_and_beside_a_pond_create_no_water() {
    let Some(mut s) = scene_with(0, 3) else {
        return;
    };
    s.run(40);
    let total0 = s.total_w();
    let near = ((130, 80, 130), (350, PLATEAU + 40, 350));
    s.report("pond settled", near);
    let surface = max_surface_voxels(&s);
    let floor = PLATEAU - 5;
    // On the bank edge, half over the water.
    s.place_sphere((140, PLATEAU, 200), 0.5);
    s.run(60);
    s.report("sphere on the bank edge", near);
    // A stack of three in the water.
    for k in 0..3 {
        s.place_sphere((200, floor + 10 * k, 200), 0.5);
    }
    s.run(60);
    s.report("stack in the pond", near);
    // A roof over the edge: a slab from the bank 2 m out over the water, 2 voxels above it.
    let g = s.granite;
    s.world
        .fill_box(p(120, PLATEAU, 250), p(160, PLATEAU + 2, 270), g);
    s.run(200);
    s.report("roof over the edge", near);
    assert!(
        s.fluid.stats().interface.fill_in > 0,
        "water ran under the roof"
    );
    // Voxel water lies below the highest grid surface (plus one voxel for the partial top).
    let id = s.water.material();
    let mut highest = i32::MIN;
    for z in near.0.2..near.1.2 {
        for y in near.0.1..near.1.1 {
            for x in near.0.0..near.1.0 {
                if s.world.get(p(x, y, z)).material() == id {
                    highest = highest.max(y);
                }
            }
        }
    }
    assert!(
        f64::from(highest) <= surface + 1.0,
        "voxel water at y {highest} above the surface at {surface:.2} voxels"
    );
    // Close the books: everything back into voxels and the store.
    s.fluid.flush();
    s.run(2);
    assert!(s.fluid.flushed());
    s.hydro.flush_and_stop();
    s.run(1);
    assert!(s.hydro.flushed());
    let l = s.hydro.ledger();
    assert!(l.violations.is_empty(), "{:?}", l.violations);
    assert_eq!(s.fluid.stats().conservation_violations, 0);
    // The flush writes the grid water back into the basin; check the whole world once.
    let end = s.voxel_w((0, 0, 0), (SIZE_XZ, SIZE_Y, SIZE_XZ))
        + s.store_w()
        + s.fluid.flush_lost_w()
        + l.boundary_out_hu * W_PER_HU;
    assert_eq!(end, total0, "water after the flush");
}
