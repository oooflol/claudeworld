//! Soaked strength, buoyancy and rapid drawdown of cohesive faces (task F1).
#![allow(clippy::expect_used)] // test helpers, not `#[test]` functions

use cw_core::coords::VoxelPos;
use cw_data::MaterialRegistry;
use cw_sim::{Sim, SimEvent, SoilMoisture, VoxelBox};
use cw_sim_granular::{Granular, GranularHandle};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

/// A soil moisture field: the same saturation everywhere and surface water of a given elevation
/// over every column outside the footprint of the block (the bed in front of its faces),
/// changeable between ticks.
struct Field {
    saturation: f32,
    /// Bits of the surface elevation in voxel heights; `NAN` = no water.
    surface: AtomicU32,
}

impl Field {
    fn new(saturation: f32, surface: Option<f32>) -> Arc<Self> {
        let f = Arc::new(Self {
            saturation,
            surface: AtomicU32::new(f32::NAN.to_bits()),
        });
        f.set_surface(surface);
        f
    }

    fn set_surface(&self, surface: Option<f32>) {
        self.surface
            .store(surface.unwrap_or(f32::NAN).to_bits(), Ordering::Relaxed);
    }
}

impl SoilMoisture for Field {
    fn saturation_at_voxel(&self, _x: i32, _z: i32) -> Option<f32> {
        Some(self.saturation)
    }

    fn water_surface_at_voxel(&self, x: i32, z: i32) -> Option<f32> {
        let w = f32::from_bits(self.surface.load(Ordering::Relaxed));
        let in_block = (-40..0).contains(&x) && (-20..20).contains(&z);
        (!in_block && !w.is_nan()).then_some(w)
    }
}

struct Scene {
    world: VoxelWorld,
    sim: Sim,
    reg: MaterialRegistry,
    handle: GranularHandle,
    block: VoxelBox,
}

/// A loam block `height` voxels high with a vertical face towards +x at `x = 0`, on granite.
fn cut(height: i32, field: Arc<Field>) -> Scene {
    let reg = MaterialRegistry::load_bundled().expect("bundled materials");
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(-120, -40, -80),
        VoxelPos::new(120, 80, 80),
    ));
    let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
    world.fill_box(
        VoxelPos::new(-80, -32, -60),
        VoxelPos::new(80, 0, 60),
        granite,
    );
    let loam = Voxel::from_material(reg.id_of("loam").expect("loam"));
    let block = VoxelBox::new(VoxelPos::new(-40, 0, -20), VoxelPos::new(0, height, 20));
    world.fill_box(block.min, block.max, loam);
    let mut sim = Sim::new(11);
    let granular = Granular::new();
    let handle = granular.handle();
    handle.set_soil_moisture(field);
    sim.add_subsystem(Box::new(granular), 1);
    sim.emit(SimEvent::VoxelsAdded { region: block });
    Scene {
        world,
        sim,
        reg,
        handle,
        block,
    }
}

impl Scene {
    fn run(&mut self, ticks: u64) {
        for _ in 0..ticks {
            self.sim.tick(&mut self.world, &self.reg);
        }
    }

    /// What the hydro does when the water level changes: wakes the chunks of the bank (here
    /// through an edit that changes nothing in the end: a voxel of the crest removed and put
    /// back).
    fn wake(&mut self) {
        let p = VoxelPos::new(-1, self.block.max.0.y - 1, 0);
        let v = self.world.get(p);
        self.world.set(p, Voxel::AIR);
        self.world.set(p, v);
    }
}

#[test]
fn a_soaked_loam_face_of_one_metre_fails_where_the_dry_one_stands() {
    // Loam, 1.0 m face: Culmann critical height about 2.1 m dry (c = 3 kPa), 0.8 m saturated
    // (c' = 1.5 kPa, unit weight 18.3 kN/m3).
    let mut dry = cut(10, Field::new(0.0, None));
    let hash = dry.world.content_hash();
    dry.run(200);
    assert_eq!(dry.world.content_hash(), hash, "the dry face stands");
    assert_eq!(dry.handle.stats().wedge_failures_total, 0);

    let mut soaked = cut(10, Field::new(1.0, None));
    let hash = soaked.world.content_hash();
    soaked.run(40);
    assert_ne!(soaked.world.content_hash(), hash, "the soaked face fails");
    assert!(soaked.handle.stats().wedge_failures_total > 0);
}

#[test]
fn a_half_submerged_face_stands_while_the_water_is_up_and_fails_after_a_drawdown() {
    // Same soil, same soil water (saturated), same face. Water 0.8 m deep in front of it:
    // buoyancy lowers the average weight of the face enough to stand (critical height about
    // 1.4 m); after the water has gone the face is as high as it was and fails.
    let field = Field::new(1.0, Some(8.0));
    let mut s = cut(10, field.clone());
    let hash = s.world.content_hash();
    s.run(200);
    assert_eq!(s.world.content_hash(), hash, "the face stands in the water");
    assert_eq!(s.handle.stats().wedge_failures_total, 0);

    field.set_surface(None);
    s.wake();
    s.run(40);
    assert_ne!(
        s.world.content_hash(),
        hash,
        "the face fails after the drawdown"
    );
    assert!(s.handle.stats().wedge_failures_total > 0);

    // A partial drawdown (to 0.3 m) is enough as well: the buoyant part shrinks with the water.
    let field = Field::new(1.0, Some(8.0));
    let mut s = cut(10, field.clone());
    s.run(100);
    assert_eq!(s.handle.stats().wedge_failures_total, 0);
    field.set_surface(Some(3.0));
    s.wake();
    s.run(40);
    assert!(s.handle.stats().wedge_failures_total > 0);
}

fn drawdown_hash(threads: usize) -> u64 {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("pool");
    pool.install(|| {
        let field = Field::new(1.0, Some(8.0));
        let mut s = cut(10, field.clone());
        s.run(60);
        field.set_surface(None);
        s.wake();
        s.run(120);
        s.world.content_hash() ^ s.sim.state_hash(&s.world)
    })
}

#[test]
fn the_drawdown_failure_is_independent_of_the_thread_count() {
    let one = drawdown_hash(1);
    assert_eq!(one, drawdown_hash(1), "repeatable");
    assert_eq!(one, drawdown_hash(3), "3 threads");
    assert_eq!(one, drawdown_hash(8), "8 threads");
}
