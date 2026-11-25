//! Numerical tests of the atmosphere core on a bare GPU grid (no voxel world).

#![allow(clippy::expect_used, clippy::needless_range_loop)]

mod common;

use common::{Rig, RigCell, headless};
use cw_data::GAS_CONSTANT_J_MOLK;
use cw_sim_atmos::units::ENERGY_UNIT_J;
use cw_sim_atmos::{CellState, SLOTS};

/// Whether `c` is a gas cell of a test scene; the open faces follow from it.
fn scene(rig: &mut Rig, is_gas: impl Fn([i32; 3]) -> bool, state: impl Fn([u32; 3]) -> CellState) {
    let n = rig.n;
    rig.init(|c| {
        let ci = [c[0] as i32, c[1] as i32, c[2] as i32];
        if !is_gas(ci) {
            return RigCell::solid();
        }
        let neighbour = |axis: usize, d: i32| {
            let mut o = ci;
            o[axis] += d;
            let inside = (0..3).all(|a| o[a] >= 0 && o[a] < n[a] as i32);
            inside && is_gas(o)
        };
        let mut cell = RigCell::open(state(c));
        for a in 0..3 {
            cell.plus[a] = if neighbour(a, 1) { 64 } else { 0 };
            cell.minus[a] = 0;
        }
        cell
    });
}

/// Pressure of a snapshot cell scaled and the mean.
fn scaled(s: CellState, f: f64) -> CellState {
    let mut o = s;
    for m in &mut o.moles {
        *m = (f64::from(*m) * f).round() as u32;
    }
    o.energy = (f64::from(s.energy) * f).round() as u32;
    o
}

/// An open column of ambient air in hydrostatic balance with the ambient reservoir at its border
/// stays bit-for-bit where it is: the pressure differences after removing the hydrostatic part
/// are below the dead band, composition and temperature are uniform, and tiles go to sleep.
fn hydrostatic_at_rest(lapse_k_m: f64) {
    let Some(gpu) = headless() else { return };
    let n = [8, 32, 8];
    let mut rig = Rig::new(gpu, n, lapse_k_m, 50.0);
    let by_level: Vec<CellState> = (0..n[1]).map(|y| rig.ambient_state(y, 512)).collect();
    rig.init(|[_, y, _]| RigCell::open(by_level[y as usize]));
    let before = rig.snapshot();
    let mut last_awake = u32::MAX;
    for t in 0..300 {
        let out = rig.step(t % 50 == 49);
        last_awake = out.awake_tiles;
        assert_eq!(out.saturations, 0);
    }
    let after = rig.snapshot();
    assert_eq!(
        before, after,
        "the hydrostatic atmosphere moved (lapse {lapse_k_m})"
    );
    assert_eq!(last_awake, 0, "tiles did not go to sleep");
    // Nothing crossed the border either.
    assert!(rig.ledger_totals.exported.iter().all(|&e| e == 0));
    assert!(rig.ledger_totals.imported.iter().all(|&e| e == 0));
}

#[test]
fn isothermal_hydrostatic_column_stays_exactly_at_rest() {
    hydrostatic_at_rest(0.0);
}

#[test]
fn standard_atmosphere_stays_exactly_at_rest() {
    hydrostatic_at_rest(0.0065);
}

/// A sealed box keeps every mole and every joule for 10 000 ticks while a hot spot and an
/// overpressure inside it equalise.
#[test]
fn sealed_box_keeps_every_mole_for_10000_ticks() {
    let Some(gpu) = headless() else { return };
    let mut rig = Rig::new(gpu, [16, 16, 16], 0.0065, 20.0);
    let inside = |c: [i32; 3]| c.iter().all(|&v| (4..10).contains(&v));
    let amb: Vec<CellState> = (0..16).map(|y| rig.ambient_state(y, 512)).collect();
    let hot = [5u32, 5, 5];
    let dense = [8u32, 8, 8];
    scene(&mut rig, inside, |c| {
        let base = amb[c[1] as usize];
        if c == hot {
            CellState {
                energy: (f64::from(base.energy) * 1.5) as u32,
                ..base
            }
        } else if c == dense {
            scaled(base, 1.3)
        } else {
            base
        }
    });
    let initial = Rig::totals(&rig.snapshot());
    for t in 0..10_000 {
        let with_ledger = t % 500 == 499;
        let out = rig.step(with_ledger);
        assert_eq!(out.saturations, 0);
        if let Some(l) = out.ledger {
            assert_eq!(l.totals, initial, "totals changed at tick {t}");
            assert!(l.exported.iter().all(|&e| e == 0) && l.imported.iter().all(|&e| e == 0));
        }
    }
    let end = rig.snapshot();
    assert_eq!(Rig::totals(&end), initial);
    // The disturbances spread: the pressure differences inside are small again.
    let mut p_min = f64::MAX;
    let mut p_max = 0.0f64;
    for z in 4..10u32 {
        for y in 4..10u32 {
            for x in 4..10u32 {
                // Compare at one level (ignore the hydrostatic gradient of 9 Pa/m).
                if y == 6 {
                    let p = rig.pressure_pa(&end, [x, y, z]);
                    p_min = p_min.min(p);
                    p_max = p_max.max(p);
                }
            }
        }
    }
    assert!(p_max - p_min < 25.0, "pressure spread {} Pa", p_max - p_min);
}

/// Two rooms at different pressure joined by a door end at the analytic common pressure
/// `(gamma - 1) U / V` of the isolated system.
#[test]
fn two_rooms_equalise_to_the_analytic_pressure() {
    let Some(gpu) = headless() else { return };
    let mut rig = Rig::new(gpu, [16, 8, 8], 0.0, 0.0);
    let room_a =
        |c: [i32; 3]| (0..6).contains(&c[0]) && (0..4).contains(&c[1]) && (0..4).contains(&c[2]);
    let room_b =
        |c: [i32; 3]| (7..13).contains(&c[0]) && (0..4).contains(&c[1]) && (0..4).contains(&c[2]);
    let door = |c: [i32; 3]| c[0] == 6 && (0..2).contains(&c[1]) && (0..2).contains(&c[2]);
    let amb: Vec<CellState> = (0..8).map(|y| rig.ambient_state(y, 512)).collect();
    scene(
        &mut rig,
        |c| room_a(c) || room_b(c) || door(c),
        |c| {
            let ci = [c[0] as i32, c[1] as i32, c[2] as i32];
            let base = amb[0];
            if room_a(ci) { scaled(base, 1.5) } else { base }
        },
    );
    let start = rig.snapshot();
    let initial = Rig::totals(&start);
    // Analytic: all gas has the same composition, so U = n cv T and P = (R / cv) U / V.
    let cv_mean = rig.ambient.cv_mean_j_molk();
    let volume_m3: f64 = (0..8 * 8 * 16)
        .map(|slot| f64::from(start.cell(slot).s0 & 1023) * 1.0e-3)
        .sum();
    let energy_j = initial[SLOTS] as f64 * ENERGY_UNIT_J;
    let p_final = GAS_CONSTANT_J_MOLK / cv_mean * energy_j / volume_m3;
    for t in 0..3000 {
        rig.step(t % 100 == 99);
    }
    let end = rig.snapshot();
    assert_eq!(Rig::totals(&end), initial, "closed system lost something");
    for (c, name) in [
        ([2u32, 2, 2], "room A"),
        ([10, 2, 2], "room B"),
        ([6, 0, 0], "door"),
    ] {
        let p = rig.pressure_pa(&end, c);
        assert!(
            (p / p_final - 1.0).abs() < 2.0e-3,
            "{name}: {p:.1} Pa, analytic {p_final:.1} Pa"
        );
    }
}
