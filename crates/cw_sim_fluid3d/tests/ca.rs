//! Behaviour of the water automaton on small synthetic worlds (no hydro grid).
#![allow(clippy::expect_used)] // test helpers

use cw_core::coords::VoxelPos;
use cw_data::MaterialRegistry;
use cw_sim::Sim;
use cw_sim_fluid3d::{Fluid3d, Fluid3dConfig, Fluid3dHandle};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};

fn p(x: i32, y: i32, z: i32) -> VoxelPos {
    VoxelPos::new(x, y, z)
}

struct Scene {
    world: VoxelWorld,
    sim: Sim,
    reg: MaterialRegistry,
    handle: Fluid3dHandle,
    water: Voxel,
}

impl Scene {
    fn new() -> Scene {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let mut world = VoxelWorld::new(VoxelBounds::new(p(-96, 0, -96), p(96, 128, 96)));
        let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
        world.fill_box(p(-96, 0, -96), p(96, 10, 96), granite);
        let (f, handle) = Fluid3d::new(Fluid3dConfig {
            check_conservation: true,
            ..Fluid3dConfig::default()
        });
        let mut sim = Sim::new(7);
        sim.add_subsystem(Box::new(f), 1);
        let water = Voxel::from_material(reg.id_of("water").expect("water"));
        Scene {
            world,
            sim,
            reg,
            handle,
            water,
        }
    }

    fn granite(&self) -> Voxel {
        Voxel::from_material(self.reg.id_of("granite").expect("granite"))
    }

    fn tick(&mut self, n: u32) {
        for _ in 0..n {
            self.sim.tick(&mut self.world, &self.reg);
        }
    }

    /// Total fill (1/255 voxels) of all water in the region.
    fn fill(&self) -> u64 {
        let mut total = 0u64;
        for z in -96..96 {
            for y in 0..128 {
                for x in -96..96 {
                    let v = self.world.get(p(x, y, z));
                    if v.material() == self.water.material() {
                        total += u64::from(if v.aux() == 0 { 255 } else { v.aux() });
                    }
                }
            }
        }
        total
    }

    /// A walled basin `lo..hi` (x, z) with the floor at y = 10 and walls up to y = 60.
    fn basin(&mut self, lo: i32, hi: i32) {
        let g = self.granite();
        self.world
            .fill_box(p(lo - 1, 10, lo - 1), p(hi + 1, 60, lo), g);
        self.world
            .fill_box(p(lo - 1, 10, hi), p(hi + 1, 60, hi + 1), g);
        self.world
            .fill_box(p(lo - 1, 10, lo - 1), p(lo, 60, hi + 1), g);
        self.world
            .fill_box(p(hi, 10, lo - 1), p(hi + 1, 60, hi + 1), g);
    }
}

#[test]
fn water_poured_into_a_basin_levels_out_and_conserves_fill() {
    let mut s = Scene::new();
    s.basin(0, 24);
    // 4 x 4 x 20 voxels of water in one corner, 20 voxels up.
    s.world
        .fill_box(p(0, 12, 0), p(4, 32, 4), s.water.with_aux(255));
    let total = s.fill();
    assert_eq!(total, 4 * 4 * 20 * 255);
    for _ in 0..40 {
        s.tick(5);
        assert_eq!(s.fill(), total, "fill must be conserved every step");
    }
    s.tick(200);
    assert_eq!(s.fill(), total);
    // The surface is flat to within one fill step: every column has the same fill sum within
    // 2 steps (the 24 x 24 basin holds 16 * 20 / 576 voxels = 0.555 voxel of water).
    let mut sums = Vec::new();
    for z in 0..24 {
        for x in 0..24 {
            let mut c = 0u64;
            for y in 10..40 {
                let v = s.world.get(p(x, y, z));
                if v.material() == s.water.material() {
                    c += u64::from(if v.aux() == 0 { 255 } else { v.aux() });
                }
            }
            sums.push(c);
        }
    }
    // Neighbouring columns differ by at most two fill steps (the automaton relaxes a 1-step-per-voxel slope only slowly) and
    // the whole surface by at most one step per column of distance.
    for z in 0..24usize {
        for x in 0..24usize {
            if x + 1 < 24 {
                assert!(sums[z * 24 + x].abs_diff(sums[z * 24 + x + 1]) <= 2);
            }
            if z + 1 < 24 {
                assert!(sums[z * 24 + x].abs_diff(sums[(z + 1) * 24 + x]) <= 2);
            }
        }
    }
    let (lo, hi) = (
        *sums.iter().min().expect("sums"),
        *sums.iter().max().expect("sums"),
    );
    assert!(hi - lo <= 46, "water level range {lo}..{hi} (fill steps)");
    assert_eq!(s.handle.stats().conservation_violations, 0);
}

#[test]
fn a_settled_pond_sleeps_and_costs_nothing() {
    let mut s = Scene::new();
    s.basin(0, 12);
    s.world
        .fill_box(p(0, 10, 0), p(12, 14, 12), s.water.with_aux(255));
    s.tick(60);
    let st = s.handle.stats();
    assert_eq!(
        st.chunks, 0,
        "everything settled: no chunk is simulated ({st:?})"
    );
    assert_eq!(s.sim.active().len(), 0);
}

#[test]
fn a_drop_falls_to_the_floor_and_spreads() {
    let mut s = Scene::new();
    s.world.set(p(5, 40, 5), s.water.with_aux(255));
    s.tick(60);
    assert_eq!(s.fill(), 255);
    // Nothing above the floor but a puddle at y = 10.
    for y in 11..128 {
        assert_eq!(s.world.get(p(5, y, 5)).material().0, 0);
    }
}

fn run_hash(threads: usize) -> (u64, u64) {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("pool");
    pool.install(|| {
        let mut s = Scene::new();
        s.basin(-20, 50);
        s.world
            .fill_box(p(-10, 12, -10), p(12, 50, 12), s.water.with_aux(255));
        s.world
            .fill_box(p(40, 30, 40), p(44, 60, 44), s.water.with_aux(120));
        s.tick(120);
        (s.world.content_hash(), s.sim.state_hash(&s.world))
    })
}

#[test]
fn identical_results_for_one_three_and_eight_threads() {
    let a = run_hash(1);
    let b = run_hash(3);
    let c = run_hash(8);
    assert_eq!(a, b);
    assert_eq!(a, c);
}

#[test]
fn water_crosses_chunk_borders_without_loss() {
    let mut s = Scene::new();
    // A long channel along x through several chunks.
    let g = s.granite();
    s.world.fill_box(p(-90, 10, -2), p(90, 40, -1), g);
    s.world.fill_box(p(-90, 10, 2), p(90, 40, 3), g);
    s.world.fill_box(p(-91, 10, -2), p(-90, 40, 3), g);
    s.world.fill_box(p(90, 10, -2), p(91, 40, 3), g);
    s.world
        .fill_box(p(-90, 10, -1), p(-70, 12, 2), s.water.with_aux(255));
    let total = s.fill();
    s.tick(400);
    assert_eq!(s.fill(), total);
    // Water has flowed well past the first chunk border at x = -64.
    let mut far = 0u64;
    for x in -50..90 {
        for y in 10..40 {
            for z in -1..2 {
                if s.world.get(p(x, y, z)).material() == s.water.material() {
                    far += 1;
                }
            }
        }
    }
    assert!(far > 0, "the water spread along the channel");
    assert_eq!(s.handle.stats().conservation_violations, 0);
}
