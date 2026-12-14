//! Cost of the two column/chunk scans on generated terrain: `scan_column` of the hydro rescan
//! and `scan_chunk` of the granular scan. Ignored: a measurement (generating the plan takes
//! about 20 s). Run with
//! `cargo test --release -p cw_sim_hydro --test scan_bench -- --ignored --nocapture`.
//! Prints a checksum of the results too, which must not change with an optimisation.
//! `SCAN_BENCH_SPIN=hydro|granular` keeps one of the scans running serially for 25 s after the
//! measurement so that a sampler (`sample <pid>`) can attach.

#![allow(clippy::expect_used)]

use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::rng::Pcg32;
use cw_data::MaterialRegistry;
use cw_sim_granular::props::{Class, Props};
use cw_sim_granular::scan::{Scratch, scan_chunk};
use cw_sim_hydro::columns::{MaterialTables, scan_column};
use cw_voxel::{Brick, ChunkSlot, ChunkSource, Voxel, VoxelBounds, VoxelWorld};
use cw_worldgen::{PlanChunkSource, WorldConfig, WorldPlan, WorldgenData};
use rayon::prelude::*;
use std::sync::Arc;
use std::time::Instant;

/// Chunk columns per side of the scanned region.
const SIDE: i32 = 30;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

#[test]
#[ignore = "measurement"]
fn scan_costs_on_generated_terrain() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let data = WorldgenData::load_bundled(&reg).expect("worldgen data");
    let cfg = WorldConfig {
        seed: 1,
        ..WorldConfig::default()
    };
    let plan = Arc::new(WorldPlan::generate(&cfg, &reg, &data).expect("plan"));
    let source = PlanChunkSource::new(plan, &reg, &data).expect("source");
    let to_v = |m: f32| (m / 0.1).round() as i32;
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(to_v(cfg.size_m.0), to_v(cfg.height_m), to_v(cfg.size_m.1)),
    ));
    world.set_edits_need_loaded(true);
    let (cx0, cz0) = (590, 396);
    let cy_top = (cfg.height_m / 3.2) as i32;
    for cz in cz0..cz0 + SIDE {
        for cx in cx0..cx0 + SIDE {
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
    let tables = MaterialTables::new(&reg).expect("tables");
    let props = Props::new(&reg);
    let columns: Vec<(i32, i32)> = (cz0..cz0 + SIDE)
        .flat_map(|cz| (cx0..cx0 + SIDE).map(move |cx| (cx, cz)))
        .collect();
    let world = &world;

    // Hydro: scan_column over the region (serial, and parallel as the rescan does).
    let sum_hydro = |ps: &[cw_sim_hydro::columns::ColumnProfile]| -> u64 {
        ps.iter().fold(0u64, |h, p| {
            let mut h = h.wrapping_mul(31).wrapping_add(u64::from(p.ready));
            h = h.wrapping_mul(31).wrapping_add(p.runs.len() as u64);
            for lz in 0..4 {
                for lx in 0..4 {
                    let c = p.cell(lx, lz);
                    h = h
                        .wrapping_mul(31)
                        .wrapping_add(c.ground_um as u64 ^ c.water_w ^ u64::from(c.soil_cap_hu));
                }
            }
            h
        })
    };
    let (mut ser, mut par) = (Vec::new(), Vec::new());
    let mut hash = 0;
    for _ in 0..5 {
        let t = Instant::now();
        let ps: Vec<_> = columns
            .iter()
            .map(|&(x, z)| scan_column(world, &tables, x, z, 20))
            .collect();
        ser.push(t.elapsed().as_secs_f64() * 1e3);
        hash = sum_hydro(&ps);
        let t = Instant::now();
        let _: Vec<_> = columns
            .par_iter()
            .map(|&(x, z)| scan_column(world, &tables, x, z, 20))
            .collect();
        par.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let n = columns.len() as f64;
    let (s, p) = (median(ser), median(par));
    eprintln!(
        "hydro scan_column: {} columns, serial {s:.2} ms ({:.1} us/column), parallel {p:.2} ms, hash {hash:016x}",
        columns.len(),
        s * 1e3 / n,
    );

    // Granular: scan_chunk of every chunk that holds granular matter.
    let chunks: Vec<ChunkPos> = columns
        .iter()
        .flat_map(|&(x, z)| (0..cy_top).map(move |y| ChunkPos::new(x, y, z)))
        .collect();
    // Chunks that hold granular matter (the ones a scan has work in).
    let granular = |v: Voxel| props.class_of(v) == Class::Granular;
    let with: Vec<ChunkPos> = chunks
        .iter()
        .copied()
        .filter(|&c| match world.slot(c) {
            None => false,
            Some(ChunkSlot::Uniform(v)) => granular(*v),
            Some(ChunkSlot::Mixed(ch)) => ch.bricks().any(|(_, b)| match b {
                Brick::Uniform(v) => granular(*v),
                Brick::Palette(p) => p.entries().iter().any(|&v| granular(v)),
                Brick::Dense(d) => d.iter().any(|&v| granular(v)),
            }),
        })
        .collect();
    let with = &with;
    let run = |parallel: bool| -> (f64, u64) {
        let t = Instant::now();
        let scan = |scratch: &mut Scratch, c: ChunkPos| {
            let mut rng = Pcg32::from_seed(1);
            let r = scan_chunk(world, &props, c, scratch, &mut rng, 0.5, None, None);
            (r.skipped, r.busy)
        };
        let out: Vec<(bool, bool)> = if parallel {
            with.par_iter()
                .map_init(Scratch::default, |s, &c| scan(s, c))
                .collect()
        } else {
            let mut s = Scratch::default();
            with.iter().map(|&c| scan(&mut s, c)).collect()
        };
        let h = out.iter().fold(0u64, |h, &(a, b)| {
            h.wrapping_mul(31)
                .wrapping_add(u64::from(a) * 2 + u64::from(b))
        });
        (t.elapsed().as_secs_f64() * 1e3, h)
    };
    let (mut gs, mut gp) = (Vec::new(), Vec::new());
    let mut ghash = 0;
    for _ in 0..5 {
        let (t, h) = run(false);
        gs.push(t);
        ghash = h;
        gp.push(run(true).0);
    }
    eprintln!(
        "granular scan_chunk: {} chunks holding granular matter, serial {:.2} ms ({:.1} us/chunk), parallel {:.2} ms, hash {ghash:016x}",
        with.len(),
        median(gs.clone()),
        median(gs) * 1e3 / with.len() as f64,
        median(gp),
    );

    // `SCAN_BENCH_SPIN=hydro|granular`: keep scanning serially for 25 s so a sampler can attach.
    if let Ok(which) = std::env::var("SCAN_BENCH_SPIN") {
        let end = Instant::now() + std::time::Duration::from_secs(25);
        let mut scratch = Scratch::default();
        while Instant::now() < end {
            if which == "hydro" {
                for &(x, z) in &columns {
                    std::hint::black_box(scan_column(world, &tables, x, z, 20));
                }
            } else {
                for &c in with {
                    let mut rng = Pcg32::from_seed(1);
                    std::hint::black_box(scan_chunk(
                        world,
                        &props,
                        c,
                        &mut scratch,
                        &mut rng,
                        0.5,
                        None,
                        None,
                    ));
                }
            }
        }
    }
}
