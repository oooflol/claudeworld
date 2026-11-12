//! Lateral seepage from standing water into the soil store of the neighbouring cells (task F1):
//! Darcy rate, exact water conservation, determinism, no seepage from films.

mod common;

use common::{Rig, Soil, headless};

const N: u32 = 32;
const BED_UM: i32 = 1_000_000;
const BANK_UM: i32 = 2_000_000;
const STORE_DEPTH_MM: u32 = 1000;
const CAP_HU: u32 = 400_000;
const KS_UM_S: f32 = 3.0;
const WALL: u32 = 1;

/// A pond (west half, depth `depth_hu`, no soil) held by walls all around and a bank (east half,
/// ground 1 m above the pond bed) with an empty soil store of 1 m depth and porosity 0.4.
fn rig(gpu: cw_gpu::HeadlessGpu, depth_hu: i32) -> Rig {
    Rig::with_flags(gpu, N, 0.03, |x, z| {
        let wall = x == 0 || z == 0 || x == N - 1 || z == N - 1;
        let pond = x < 16;
        // The pond bed holds no soil (it would infiltrate vertically, which is not under test).
        let soil = Soil {
            cap_hu: if pond { 0 } else { CAP_HU },
            ks_um_s: KS_UM_S,
            kb_um_s: 0.0,
        };
        (
            if pond { BED_UM } else { BANK_UM },
            if pond { depth_hu } else { 0 },
            soil,
            if wall { WALL } else { STORE_DEPTH_MM << 16 },
        )
    })
}

/// The expected soil water (HU) of a bank cell next to the pond after `ticks`, integrating the
/// Darcy rate `K_s dh t` of the cell width cancelled (see `seep_expected` in `hydro.wgsl`).
fn expected_soil_hu(depth_um: f64, ticks: u32) -> f64 {
    let zs = f64::from(STORE_DEPTH_MM) * 1000.0;
    let eta_rel = f64::from(BED_UM) + depth_um - f64::from(BANK_UM);
    let hu_m3 = 1.6e-7;
    let mut sw = 0.0;
    for _ in 0..ticks {
        let dh = eta_rel + zs - zs * sw / f64::from(CAP_HU);
        let t = (eta_rel.min(0.0) + zs).clamp(0.0, zs);
        if dh > 0.0 {
            sw += f64::from(KS_UM_S) * dh * t * 1.0e-18 * 0.05 / hu_m3;
        }
    }
    sw
}

#[test]
fn standing_water_seeps_into_the_bank_at_the_darcy_rate_and_conserves_water() {
    let Some(gpu) = headless() else { return };
    let depth_hu = 500_000;
    let mut rig = rig(gpu, depth_hu);
    let first = rig.step(2, 0.0, 0.0).totals;
    let total0 = first.surface_hu + first.soil_hu;
    assert!(total0 > 0);
    let ticks = 600u32;
    let mut out = first;
    for _ in 1..ticks {
        let o = rig.step(2, 0.0, 0.0);
        let sum = o.totals.surface_hu + o.totals.soil_hu;
        assert_eq!(
            sum, total0,
            "surface + soil is conserved exactly every tick"
        );
        assert_eq!(o.totals.negative_cells, 0);
        out = o.totals;
    }
    assert!(out.soil_hu > 0, "the bank took water");
    let snap = rig.snapshot();
    let n = N as usize;
    // Only the column next to the pond wets: the rest of the bank has no standing water and no
    // wet neighbour.
    let mut next_to_pond = 0u64;
    let mut cells = 0u64;
    for z in 1..n - 1 {
        for x in 1..n - 1 {
            let sw = snap.soil_w_hu[z * n + x];
            if x == 16 {
                next_to_pond += u64::from(sw);
                cells += 1;
            } else {
                assert_eq!(sw, 0, "cell ({x}, {z}) is not next to standing water");
            }
        }
    }
    assert_eq!(next_to_pond, out.soil_hu);
    let expected = expected_soil_hu(f64::from(depth_hu), ticks) * cells as f64;
    let err = (next_to_pond as f64 - expected).abs() / expected;
    eprintln!("seepage: {next_to_pond} HU measured, {expected:.0} HU from Darcy, error {err:.3}");
    assert!(err < 0.05, "error {err}");
}

#[test]
fn a_film_does_not_seep_and_runs_are_identical() {
    let Some(gpu) = headless() else { return };
    // 5 mm of water is a film: below the standing-water threshold.
    let mut film = rig(gpu, 5_000);
    for _ in 0..200 {
        film.step(2, 0.0, 0.0);
    }
    let snap = film.snapshot();
    assert!(
        snap.soil_w_hu.iter().all(|&w| w == 0),
        "a film feeds nothing"
    );

    let Some(gpu1) = headless() else { return };
    let Some(gpu2) = headless() else { return };
    let mut a = rig(gpu1, 300_000);
    let mut b = rig(gpu2, 300_000);
    for _ in 0..200 {
        a.step(2, 0.0, 0.0);
        b.step(2, 0.0, 0.0);
    }
    assert_eq!(a.snapshot().hash(), b.snapshot().hash(), "bit-identical");
    assert!(a.snapshot().soil_w_hu.iter().any(|&w| w > 0));
}
