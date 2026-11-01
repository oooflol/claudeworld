//! Numerical tests of the GPU shallow-water core on a bare grid (no voxel world).

mod common;

use common::{Rig, Soil, headless};
use cw_sim_hydro::units::{CELL_SIZE_M, GRAVITY_M_S2};

const GROUND_UM: i32 = 1_000_000;

/// Dam break on a dry bed against the analytic Ritter solution (Ritter 1892; see Toro 2001,
/// "Shock-capturing methods for free-surface shallow flows", section 1.4): a column of depth
/// `h0` released at `x = 0` into a dry frictionless bed has
/// `h(x, t) = (2 sqrt(g h0) - x / t)^2 / (9 g)` for `-c0 t <= x <= 2 c0 t`, `c0 = sqrt(g h0)`.
#[test]
fn dam_break_matches_ritter() {
    let Some(gpu) = headless() else { return };
    let n = 640u32;
    let dam = 200u32;
    let h0_m = 1.0f64;
    let mut rig = Rig::new(gpu, n, 0.0, |x, _z| {
        let depth = if x < dam { (h0_m * 1.0e6) as i32 } else { 0 };
        (GROUND_UM, depth, Soil::default())
    });
    let substeps: u32 = std::env::var("HYDRO_SUBSTEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    let total0 = rig.step(substeps, 0.0, 0.0).totals.surface_hu;
    let ticks = 400u32; // 20 s
    let mut last = None;
    for _ in 1..ticks {
        last = Some(rig.step(substeps, 0.0, 0.0));
    }
    let out = last.expect("ticks");
    let t = f64::from(ticks) * 0.05;
    assert_eq!(out.totals.surface_hu, total0, "dam break conserves water");
    assert_eq!(out.totals.negative_cells, 0);
    assert_eq!(out.counters.boundary_out_hu, 0, "the wave stays inside");

    let snap = rig.snapshot();
    let c0 = (GRAVITY_M_S2 * h0_m).sqrt();
    // Row in the middle of the domain (all rows are identical by symmetry).
    let row = (n / 2) as usize * n as usize;
    let depth_m = |x: u32| f64::from(snap.depth_hu[row + x as usize]) * 1.0e-6;
    let x_m = |x: u32| (f64::from(x) + 0.5 - f64::from(dam)) * CELL_SIZE_M;

    // Front position: where the depth falls below a threshold, against the analytic position of
    // the same depth contour, x(h) = t (2 c0 - 3 sqrt(g h)). (The tip itself, h -> 0 at
    // x = 2 c0 t, is not a meaningful measure: a depth of 1 cm lies 19 m behind it.)
    for (threshold_m, tolerance) in [(0.10, 0.06), (0.05, 0.06), (0.01, 0.12)] {
        let cell = (0..n)
            .rev()
            .find(|&x| depth_m(x) > threshold_m)
            .expect("front");
        let measured = x_m(cell);
        let exact = t * (2.0 * c0 - 3.0 * (GRAVITY_M_S2 * threshold_m).sqrt());
        let err = (measured - exact).abs() / exact;
        eprintln!(
            "front at {threshold_m} m depth: {measured:.1} m, Ritter {exact:.1} m, error {err:.3}"
        );
        assert!(
            err < tolerance,
            "front at {threshold_m} m depth: {measured} vs {exact}"
        );
    }

    // Depth profile over the rarefaction fan (away from the very tip).
    let mut sq = 0.0;
    let mut count = 0.0;
    for x in 0..n {
        let xm = x_m(x);
        let s = xm / t;
        if s < -0.9 * c0 || s > 1.6 * c0 {
            continue;
        }
        let exact = (2.0 * c0 - s).powi(2) / (9.0 * GRAVITY_M_S2);
        let e = (depth_m(x) - exact) / h0_m;
        sq += e * e;
        count += 1.0;
    }
    let rms = (sq / count).sqrt();
    eprintln!("depth rms error {rms:.4} h0");
    assert!(rms < 0.03, "rms depth error {rms} h0");
    // The reservoir far from the fan is untouched.
    assert!((depth_m(5) - h0_m).abs() < 0.01);
}

/// A lake over uneven ground with islands stays exactly still: no spurious flow, no creeping.
#[test]
fn lake_at_rest_stays_still() {
    let Some(gpu) = headless() else { return };
    let n = 96u32;
    let eta_um = 3_000_000i32;
    let bump = |x: u32, z: u32| -> i32 {
        // Smooth hills and pits from a few sines, plus a pseudo-random micro relief.
        let (xf, zf) = (x as f32, z as f32);
        let h =
            1.0 + 1.6 * (xf * 0.21).sin() * (zf * 0.17).cos() + 0.8 * (xf * 0.05 + zf * 0.09).sin();
        let noise = ((x * 7919 + z * 104_729) % 97) as f32 * 0.002;
        500_000 + ((h + noise) * 1.0e6) as i32
    };
    let mut rig = Rig::new(headless_or_return(gpu), n, 0.035, |x, z| {
        let g = bump(x, z);
        (g, (eta_um - g).max(0), Soil::default())
    });
    let before = rig.snapshot();
    let wet = before.depth_hu.iter().filter(|&&d| d > 0).count();
    assert!(
        wet > 3000 && wet < (n * n) as usize,
        "mixed wet and dry cells: {wet}"
    );
    let hash0 = before.hash();
    for _ in 0..200 {
        let out = rig.step(2, 0.0, 0.0);
        assert_eq!(
            out.counters.boundary_out_hu, 0,
            "a flat lake does not drain"
        );
    }
    let after = rig.snapshot();
    assert_eq!(after.depth_hu, before.depth_hu, "depths unchanged");
    assert!(
        after
            .flux
            .iter()
            .all(|f| f[0] == 0 && f[1] == 0 && f[2] == 0 && f[3] == 0),
        "no flux"
    );
    assert_eq!(after.hash(), hash0);
}

fn headless_or_return(g: cw_gpu::HeadlessGpu) -> cw_gpu::HeadlessGpu {
    g
}

/// A tilted plane with rain, infiltration, evaporation and free outflow: the ledger
/// `surface + soil = previous + rain - evaporation - drainage - boundary outflow` holds exactly
/// every tick, and the independent snapshot sums agree with the GPU statistics.
#[test]
fn ledger_is_exact_with_rain_infiltration_and_boundaries() {
    let Some(gpu) = headless() else { return };
    let n = 64u32;
    let soil = Soil {
        cap_hu: 400_000,
        ks_um_s: 20.0,
        kb_um_s: 0.5,
    };
    let mut rig = Rig::new(gpu, n, 0.035, |x, z| {
        // Slopes down towards +x and +z with a pit; part of the plane is bare rock.
        let g = 2_000_000 - (x as i32) * 40_000 - (z as i32) * 15_000
            + if (20..28).contains(&x) && (30..38).contains(&z) {
                -120_000
            } else {
                0
            };
        let s = if x % 16 < 5 { Soil::default() } else { soil };
        (g, 0, s)
    });
    let mut prev = 0u64;
    let mut rained = 0u64;
    let mut out_total = 0u64;
    for t in 0..600u32 {
        let rain = if t < 400 { 3.7 } else { 0.0 };
        let out = rig.step(2, rain, 0.05);
        let now = out.totals.surface_hu + out.totals.soil_hu;
        let expected = prev + out.counters.rain_hu
            - out.counters.evaporated_hu
            - out.counters.drained_hu
            - out.counters.boundary_out_hu;
        assert_eq!(now, expected, "ledger broken at tick {t}");
        assert_eq!(out.totals.negative_cells, 0, "negative water at tick {t}");
        prev = now;
        rained += out.counters.rain_hu;
        out_total += out.counters.boundary_out_hu;
        if t % 150 == 0 {
            let snap = rig.snapshot();
            let s: i64 = snap.depth_hu.iter().map(|&d| i64::from(d)).sum();
            let w: u64 = snap.soil_w_hu.iter().map(|&d| u64::from(d)).sum();
            assert_eq!(s as u64, out.totals.surface_hu);
            assert_eq!(w, out.totals.soil_hu);
        }
    }
    // The expected rain: 3.7 um per tick over 400 ticks on every cell (dither is unbiased).
    let expected_rain = 3.7 * 400.0 * f64::from(n * n);
    assert!(
        ((rained as f64) / expected_rain - 1.0).abs() < 0.01,
        "rain {rained} vs {expected_rain}"
    );
    assert!(out_total > 0, "water left through the border");
}

/// Same inputs, same GPU: identical state, including the dithered rain.
#[test]
fn identical_runs_give_identical_state() {
    let Some(g1) = headless() else { return };
    let Some(g2) = headless() else { return };
    let run = |gpu| {
        let mut rig = Rig::new(gpu, 48, 0.035, |x, z| {
            let soil = Soil {
                cap_hu: 100_000,
                ks_um_s: 3.0,
                kb_um_s: 0.1,
            };
            (
                1_000_000 + ((x * 31 + z * 17) % 23) as i32 * 20_000,
                if x < 6 { 300_000 } else { 0 },
                soil,
            )
        });
        for _ in 0..150 {
            rig.step(2, 1.3, 0.02);
        }
        rig.snapshot().hash()
    };
    assert_eq!(run(g1), run(g2));
}

/// Cost of the passes on the default 960 x 960 window (run with `--ignored --nocapture`):
/// a lake over a quarter of it, a 3 % slope with rills, and a storm of 150 mm/h on all of it
/// (so the whole window carries a film that runs downhill), at 1 to 4 substeps.
#[test]
#[ignore = "benchmark"]
fn bench_window_cost() {
    let Some(gpu) = headless() else { return };
    let n = 960u32;
    let storm = std::env::var("HYDRO_DRY").is_err();
    let mut rig = Rig::new(gpu, n, 0.035, |x, z| {
        let lake = x > 480 && z < 480;
        let rill = ((x * 13 + z * 7) % 41) as i32 * 4000;
        let ground = if lake {
            1_000_000
        } else {
            6_000_000 + (z as i32) * 12_000 + rill
        };
        let depth = if lake { 5_000_000 } else { 0 };
        (
            ground,
            depth,
            Soil {
                cap_hu: 400_000,
                ks_um_s: 3.0,
                kb_um_s: 0.01,
            },
        )
    });
    let rain = if storm { 2.1 } else { 0.0 };
    for substeps in [1u32, 2, 3, 4] {
        let mut gpu_ms = Vec::new();
        let started = std::time::Instant::now();
        for _ in 0..200 {
            let out = rig.step(substeps, rain, 0.01);
            if let Some(ms) = out.gpu_ms {
                gpu_ms.push(ms);
            }
            if let (Some(p), 150) = (out.pass_ms, rig.tick) {
                eprintln!(
                    "  passes ms: sources {:.3} activity {:.3} pipe {:.3} apply {:.3} stats {:.3}",
                    p[0], p[1], p[2], p[3], p[4]
                );
            }
        }
        let wall = started.elapsed().as_secs_f64() * 1000.0 / 200.0;
        gpu_ms.sort_by(f32::total_cmp);
        eprintln!(
            "substeps {substeps}: gpu p50 {:.2} ms, p95 {:.2} ms, max {:.2} ms, wall {wall:.2} ms/tick",
            gpu_ms[gpu_ms.len() / 2],
            gpu_ms[gpu_ms.len() * 95 / 100],
            gpu_ms[gpu_ms.len() - 1]
        );
    }
}

/// Prints state hashes of fixed scenarios (run with `--ignored --nocapture`): used to check that
/// a rewrite of the kernels keeps the arithmetic bit-identical.
#[test]
#[ignore = "prints hashes"]
fn print_reference_hashes() {
    for (name, n, substeps, ticks) in [("hills", 96u32, 2u32, 200u32), ("hills3", 96, 3, 120)] {
        let Some(gpu) = headless() else { return };
        let mut rig = Rig::new(gpu, n, 0.035, |x, z| {
            let soil = Soil {
                cap_hu: 100_000,
                ks_um_s: 3.0,
                kb_um_s: 0.1,
            };
            let lake = (10..40).contains(&x) && (50..80).contains(&z);
            (
                if lake {
                    500_000
                } else {
                    1_000_000 + (z as i32) * 9_000 + ((x * 31 + z * 17) % 23) as i32 * 20_000
                },
                if lake {
                    1_500_000
                } else if x < 6 {
                    300_000
                } else {
                    0
                },
                soil,
            )
        });
        let ticks = std::env::var("HYDRO_TICKS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(ticks);
        for t in 0..ticks {
            rig.step(substeps, if t < 100 { 2.3 } else { 0.0 }, 0.02);
        }
        let snap = rig.snapshot();
        eprintln!("REFHASH {name} {:016x}", snap.hash());
        if let Ok(dir) = std::env::var("HYDRO_DUMP") {
            let mut text = String::new();
            for i in 0..snap.depth_hu.len() {
                let f = snap.flux[i];
                text.push_str(&format!(
                    "{i} {} {} {} {} {} {} {}\n",
                    snap.ground_um[i], snap.depth_hu[i], f[0], f[1], f[2], f[3], snap.soil_w_hu[i]
                ));
            }
            std::fs::write(format!("{dir}/{name}.txt"), text).expect("dump");
        }
    }
}
