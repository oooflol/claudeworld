//! Cost of the automaton per tick (ignored; run with `--release --ignored --nocapture`).
//!
//! Napkin bound (M4 spec): a CA step touches the voxel and about 6 neighbours (28 B) with
//! branching, at about 20 ns per active voxel per core; 1 M active liquid voxels on 7 cores are
//! about 3 ms per tick.
#![allow(clippy::expect_used)]

use cw_core::coords::VoxelPos;
use cw_data::MaterialRegistry;
use cw_sim::Sim;
use cw_sim_fluid3d::{Fluid3d, Fluid3dConfig, Fluid3dHandle};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};

fn p(x: i32, y: i32, z: i32) -> VoxelPos {
    VoxelPos::new(x, y, z)
}

/// A dam break: a block of water in a walled basin.
fn dam_break(
    sweeps: u32,
    block: (i32, i32, i32),
) -> (VoxelWorld, Sim, MaterialRegistry, Fluid3dHandle) {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let mut world = VoxelWorld::new(VoxelBounds::new(p(0, 0, 0), p(384, 192, 384)));
    let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
    let water = Voxel::from_material(reg.id_of("water").expect("water")).with_aux(255);
    world.fill_box(p(0, 0, 0), p(384, 8, 384), granite);
    // Walls around a 320 x 320 basin.
    world.fill_box(p(31, 8, 31), p(353, 190, 32), granite);
    world.fill_box(p(31, 8, 352), p(353, 190, 353), granite);
    world.fill_box(p(31, 8, 31), p(32, 190, 353), granite);
    world.fill_box(p(352, 8, 31), p(353, 190, 353), granite);
    world.fill_box(
        p(32, 8, 32),
        p(32 + block.0, 8 + block.1, 32 + block.2),
        water,
    );
    let (fluid, handle) = Fluid3d::new(Fluid3dConfig {
        sweeps_per_tick: sweeps,
        check_conservation: false,
        full_sweeps_below_voxels: u64::MAX,
    });
    let mut sim = Sim::new(7);
    sim.add_subsystem(Box::new(fluid), 1);
    (world, sim, reg, handle)
}

fn percentile(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * q).round() as usize]
}

/// Result of one run of 300 ticks.
struct Run {
    /// Mean of the first 60 ticks (ms).
    early_mean: f64,
    p50: f64,
    p95: f64,
    /// Mean of the first 60 ticks: automaton, apply (ms) and liquid voxels in simulated chunks.
    ca: f64,
    apply: f64,
    liquid: f64,
}

fn run(sweeps: u32, block: (i32, i32, i32)) -> Run {
    let (mut world, mut sim, reg, handle) = dam_break(sweeps, block);
    let mut ms = Vec::new();
    let (mut ca, mut apply, mut liquid) = (0.0, 0.0, 0.0);
    for t in 0..300 {
        sim.tick(&mut world, &reg);
        let st = handle.stats();
        ms.push(st.tick_ms);
        if t < 60 {
            ca += st.ca_ms / 60.0;
            apply += st.apply_ms / 60.0;
            liquid += st.liquid_voxels as f64 / 60.0;
        }
    }
    Run {
        early_mean: ms[..60].iter().sum::<f64>() / 60.0,
        p50: percentile(&mut ms.clone(), 0.5),
        p95: percentile(&mut ms, 0.95),
        ca,
        apply,
        liquid,
    }
}

fn median(v: &mut [f64]) -> f64 {
    percentile(v, 0.5)
}

#[test]
#[ignore = "benchmark"]
fn bench_dam_break_one_million_voxels() {
    let block = (100, 100, 100);
    // Interleaved pairs: A = 1 sweep, B = 2 sweeps.
    let mut diff_mean = Vec::new();
    let mut diff_p95 = Vec::new();
    let mut a_mean = Vec::new();
    let mut a_p95 = Vec::new();
    let mut b_mean = Vec::new();
    let mut b_p95 = Vec::new();
    for pair in 0..4 {
        let a = run(1, block);
        let b = run(2, block);
        println!(
            "pair {pair}: A(1 sweep) mean {:.2} p50 {:.2} p95 {:.2} [ca {:.2} apply {:.2} liquid {:.0}] | B(2 sweeps) mean {:.2} p50 {:.2} p95 {:.2} [ca {:.2} apply {:.2}]",
            a.early_mean,
            a.p50,
            a.p95,
            a.ca,
            a.apply,
            a.liquid,
            b.early_mean,
            b.p50,
            b.p95,
            b.ca,
            b.apply
        );
        diff_mean.push(b.early_mean - a.early_mean);
        diff_p95.push(b.p95 - a.p95);
        a_mean.push(a.early_mean);
        a_p95.push(a.p95);
        b_mean.push(b.early_mean);
        b_p95.push(b.p95);
    }
    println!(
        "median of differences B - A: mean of the first 60 ticks {:+.2} ms, p95 {:+.2} ms",
        median(&mut diff_mean),
        median(&mut diff_p95)
    );
    println!(
        "median A: mean {:.2} p95 {:.2} | median B: mean {:.2} p95 {:.2}",
        median(&mut a_mean),
        median(&mut a_p95),
        median(&mut b_mean),
        median(&mut b_p95)
    );
}
