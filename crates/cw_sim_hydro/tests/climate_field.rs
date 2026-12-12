//! The hydro takes rain and evaporation per climate block from a field, and reports what really
//! fell and evaporated per 16 x 16 tile (M7a task A).

mod common;

use common::{Rig, Soil, headless};

const N: u32 = 96;
const BLOCK: u32 = 32;

fn flat_rig() -> Option<Rig> {
    let gpu = headless()?;
    Some(Rig::new(gpu, N, 0.035, |_, _| {
        (
            1_000_000,
            0,
            Soil {
                cap_hu: 0,
                ks_um_s: 0.0,
                kb_um_s: 0.0,
            },
        )
    }))
}

/// Blocks per row for a window with the given offset (cells past the first block).
fn blocks_per_row(offset: u32) -> u32 {
    (offset + N).div_ceil(BLOCK)
}

#[test]
fn rain_falls_where_the_field_says_and_tiles_add_up() {
    let Some(mut rig) = flat_rig() else { return };
    // Window origin 16 cells into its first block: 4 blocks per row, the first and last half.
    let offset = 16;
    let stride = blocks_per_row(offset);
    assert_eq!(stride, 4);
    // Rain of 5 um per tick on blocks with an even index, nothing on the others.
    let values: Vec<[f32; 3]> = (0..stride * stride)
        .map(|i| {
            if (i % stride).is_multiple_of(2) {
                [5.0, 0.0, 0.0]
            } else {
                [0.0, 0.0, 0.0]
            }
        })
        .collect();
    rig.gpu
        .set_source_field(Some(((offset, offset), stride)), &values);
    let mut total = 0u64;
    let mut tiles = Vec::new();
    for _ in 0..4 {
        let out = rig.step(1, 99.0, 99.0);
        total += out.counters.rain_hu;
        assert!(!out.tile_sources.is_empty());
        let sum: u64 = out.tile_sources.iter().map(|t| u64::from(t[0])).sum();
        assert_eq!(sum, out.counters.rain_hu, "tiles add up to the total");
        tiles = out.tile_sources;
    }
    // Blocks 0, 2 have rain: local cells x in 0..16 (half of block 0) and 48..80 (block 2 starts
    // at local 48 - the origin is 16 cells into block 0 so block 1 starts at local 16).
    // Block index of local x: (offset + x) / 32. Even blocks: x in 0..16 and x in 48..80.
    let rainy = |x: u32| ((offset + x) / BLOCK).is_multiple_of(2);
    let tiles_per_side = N / 16;
    for tz in 0..tiles_per_side {
        for tx in 0..tiles_per_side {
            let hu = tiles[(tz * tiles_per_side + tx) as usize][0];
            let x = tx * 16;
            if rainy(x) {
                // 256 cells with 5 um expected each.
                let expected = 256.0 * 5.0;
                assert!(
                    (f64::from(hu) / expected - 1.0).abs() < 0.05,
                    "tile ({tx},{tz}) got {hu}, expected {expected}"
                );
            } else {
                assert_eq!(hu, 0, "tile ({tx},{tz}) is dry");
            }
        }
    }
    assert!(total > 0);
}

#[test]
fn evaporation_follows_the_field_and_the_uniform_rates_return_without_it() {
    let Some(mut rig) = flat_rig() else { return };
    // Pre-wet nothing: put water by raining first, then evaporate everywhere.
    let stride = blocks_per_row(0);
    let rain: Vec<[f32; 3]> = vec![[50.0, 0.0, 0.0]; (stride * stride) as usize];
    rig.gpu.set_source_field(Some(((0, 0), stride)), &rain);
    let wet = rig.step(1, 0.0, 0.0);
    assert!(wet.counters.rain_hu > 0);
    // Evaporation 4 um per tick on block (1, 1) only.
    let mut values = vec![[0.0f32, 0.0, 0.0]; (stride * stride) as usize];
    values[(stride + 1) as usize] = [0.0, 4.0, 0.0];
    rig.gpu.set_source_field(Some(((0, 0), stride)), &values);
    let out = rig.step(1, 0.0, 0.0);
    let cells = f64::from(BLOCK * BLOCK);
    let got = out.counters.evaporated_hu as f64;
    assert!(
        (got / (cells * 4.0) - 1.0).abs() < 0.05,
        "evaporated {got} HU, expected {}",
        cells * 4.0
    );
    // The per-tile evaporation lies on the tiles of that block.
    let tiles_per_side = N / 16;
    for tz in 0..tiles_per_side {
        for tx in 0..tiles_per_side {
            let e = out.tile_sources[(tz * tiles_per_side + tx) as usize][1];
            let inside = (tx / 2 == 1) && (tz / 2 == 1);
            assert_eq!(e > 0, inside, "tile ({tx},{tz}) evaporation {e}");
        }
    }
    // Back to the uniform rates: no per-tile output, the uniform rain applies.
    rig.gpu.set_source_field(None, &[]);
    let out = rig.step(1, 3.0, 0.0);
    assert!(out.tile_sources.is_empty());
    let n_cells = f64::from(N * N);
    assert!((out.counters.rain_hu as f64 / (n_cells * 3.0) - 1.0).abs() < 0.03);
}

/// A flat rig whose cells hold soil (so that rain infiltrates and plants have water to draw).
fn soil_rig() -> Option<Rig> {
    let gpu = headless()?;
    Some(Rig::new(gpu, N, 0.035, |_, _| {
        (
            1_000_000,
            0,
            Soil {
                cap_hu: 2000,
                ks_um_s: 5000.0,
                kb_um_s: 0.0,
            },
        )
    }))
}

#[test]
fn transpiration_is_taken_from_the_soil_store_and_never_exceeds_it() {
    let Some(mut rig) = soil_rig() else { return };
    let stride = blocks_per_row(0);
    let cells = |blocks: u32| f64::from(blocks * BLOCK * BLOCK);
    // Fill the soil: 200 um of rain per tick over every block for a few ticks.
    let rain = vec![[200.0, 0.0, 0.0]; (stride * stride) as usize];
    rig.gpu.set_source_field(Some(((0, 0), stride)), &rain);
    let mut soil = 0;
    for _ in 0..4 {
        let out = rig.step(1, 0.0, 0.0);
        soil = out.totals.soil_hu;
    }
    assert!(soil > 0);

    // Transpiration of 30 um per tick from block (1, 1) only.
    let mut values = vec![[0.0f32, 0.0, 0.0]; (stride * stride) as usize];
    values[(stride + 1) as usize][2] = 30.0;
    rig.gpu.set_source_field(Some(((0, 0), stride)), &values);
    let before = rig.step(1, 0.0, 0.0);
    let out = rig.step(1, 0.0, 0.0);
    let got = out.counters.transpired_hu as f64;
    assert!(
        (got / (cells(1) * 30.0) - 1.0).abs() < 0.05,
        "transpired {got} HU, expected {}",
        cells(1) * 30.0
    );
    // Exactly that much left the soil store (no rain, no evaporation; surface water drains in
    // by infiltration, soil to groundwater is off: kb = 0), and the tiles add up.
    assert_eq!(
        out.totals.soil_hu + out.totals.surface_hu + out.counters.transpired_hu,
        before.totals.soil_hu + before.totals.surface_hu,
    );
    let tiles_per_side = N / 16;
    let sum: u64 = out.tile_sources.iter().map(|t| u64::from(t[2])).sum();
    assert_eq!(sum, out.counters.transpired_hu);
    for tz in 0..tiles_per_side {
        for tx in 0..tiles_per_side {
            let t = out.tile_sources[(tz * tiles_per_side + tx) as usize][2];
            let inside = (tx / 2 == 1) && (tz / 2 == 1);
            assert_eq!(t > 0, inside, "tile ({tx},{tz}) transpired {t}");
        }
    }

    // A demand far beyond the water in the soil takes what is there and not a unit more.
    let mut greedy = vec![[0.0f32, 0.0, 0.0]; (stride * stride) as usize];
    greedy[(stride + 1) as usize][2] = 1.0e6;
    rig.gpu.set_source_field(Some(((0, 0), stride)), &greedy);
    let pre = rig.step(1, 0.0, 0.0);
    let out = rig.step(1, 0.0, 0.0);
    assert!(out.counters.transpired_hu <= pre.totals.soil_hu);
    assert_eq!(
        out.totals.soil_hu + out.totals.surface_hu + out.counters.transpired_hu,
        pre.totals.soil_hu + pre.totals.surface_hu,
    );
    // The block is emptied of soil water; the others keep theirs.
    let again = rig.step(1, 0.0, 0.0);
    assert_eq!(again.counters.transpired_hu, 0, "nothing is left to draw");
    assert!(again.totals.soil_hu > 0);
}

/// Cost of the source field on the GPU and in the readback for a whole 960-cell window: pairs of
/// runs with the uniform rates (A) and with the field (B), interleaved, median of the
/// differences. `cargo test -p cw_sim_hydro --test climate_field bench_field_cost -- --ignored
/// --nocapture`. Napkin: the field adds one 8-byte read per source cell (921 600 cells, 7.4 MB per
/// tick, 0.04 ms at 200 GB/s) and the per-tile readback adds 3600 x 2 words (29 KB).
#[test]
#[ignore = "benchmark"]
fn bench_field_cost() {
    let Some(gpu) = headless() else { return };
    let n = 960u32;
    let mut rig = Rig::new(gpu, n, 0.035, |_, _| {
        (
            1_000_000,
            0,
            Soil {
                cap_hu: 1_000_000,
                ks_um_s: 1.0,
                kb_um_s: 0.1,
            },
        )
    });
    let stride = n / 32 + 1;
    let values: Vec<[f32; 3]> = vec![[0.5, 0.002, 0.0]; (stride * stride) as usize];
    let ticks = 60u32;
    // Returns (wall ms per tick, GPU ms of the sources pass per tick).
    let run = |rig: &mut Rig, field: bool| -> (f64, f64) {
        if field {
            rig.gpu.set_source_field(Some(((0, 0), stride)), &values);
        } else {
            rig.gpu.set_source_field(None, &[]);
        }
        let started = std::time::Instant::now();
        let mut sources_ms = 0.0f64;
        for _ in 0..ticks {
            let out = rig.step(1, 0.5, 0.002);
            sources_ms += out.pass_ms.map_or(0.0, |p| f64::from(p[0]));
        }
        (
            started.elapsed().as_secs_f64() * 1.0e3 / f64::from(ticks),
            sources_ms / f64::from(ticks),
        )
    };
    // Warm up both.
    run(&mut rig, false);
    run(&mut rig, true);
    let (mut wall, mut gpu) = (Vec::new(), Vec::new());
    for _ in 0..7 {
        let a = run(&mut rig, false);
        let b = run(&mut rig, true);
        eprintln!(
            "uniform {:.3} ms per tick (sources pass {:.4}), field {:.3} ms (sources pass {:.4})",
            a.0, a.1, b.0, b.1
        );
        wall.push(b.0 - a.0);
        gpu.push(b.1 - a.1);
    }
    wall.sort_by(f64::total_cmp);
    gpu.sort_by(f64::total_cmp);
    eprintln!(
        "median difference: {:.3} ms per tick wall, {:.4} ms per tick in the sources pass",
        wall[wall.len() / 2],
        gpu[gpu.len() / 2]
    );
}
