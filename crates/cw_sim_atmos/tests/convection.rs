//! Buoyant convection: a heated block rises at about the speed the orifice law with the
//! hydrostatic correction promises.

#![allow(clippy::expect_used, clippy::needless_range_loop)]

mod common;

use common::{Rig, RigCell, headless};
use cw_sim_atmos::units::GRAVITY_M_S2;
use cw_sim_atmos::{CellState, GridSnapshot, SLOTS};

/// A shaft of 8 x 8 cells with closed sides and bottom, open at the top towards the reservoir.
fn shaft(rig: &mut Rig, amb: &[CellState]) {
    let top = rig.n[1] - 1;
    rig.init(|c| {
        let mut cell = RigCell::open(amb[c[1] as usize]);
        cell.minus = [0, 0, 0];
        if c[0] == 7 {
            cell.plus[0] = 0;
        }
        if c[2] == 7 {
            cell.plus[2] = 0;
        }
        if c[1] != top {
            return cell;
        }
        cell.plus[1] = 64;
        cell
    });
}

/// `(centroid height in m, excess energy in mJ, hottest excess in K)` of the energy above the
/// ambient profile.
fn plume(rig: &Rig, s: &GridSnapshot, amb: &[CellState]) -> (f64, f64, f64) {
    let (mut e_sum, mut ey_sum, mut t_max) = (0.0f64, 0.0f64, 0.0f64);
    for z in 0..rig.n[2] {
        for y in 0..rig.n[1] {
            for x in 0..rig.n[0] {
                let slot = rig.slot([x, y, z]) as usize;
                let ex = f64::from(s.energy[slot]) - f64::from(amb[y as usize].energy);
                if ex > 0.0 {
                    e_sum += ex;
                    ey_sum += ex * rig.level_m(y);
                }
                let dt =
                    rig.temperature_k(s, [x, y, z]) - rig.ambient.temperature_k(rig.level_m(y));
                t_max = t_max.max(dt);
            }
        }
    }
    (ey_sum / e_sum, e_sum, t_max)
}

/// Heats a block of 2 x 2 x 2 cells (1.6 m high) at the bottom of the shaft by 100 K and follows
/// the centroid of the excess energy for 4 s. Returns the mean rise speed and the estimate
/// `sqrt(2 g h dT / T)` with `h` the height of the hot block.
fn rise_speed(substeps: Option<u32>) -> Option<(f64, f64)> {
    let gpu = headless()?;
    let n = [8u32, 40, 8];
    let mut rig = Rig::new(gpu, n, 0.0, 0.0);
    rig.fixed_substeps = substeps;
    let amb: Vec<CellState> = (0..n[1]).map(|y| rig.ambient_state(y, 512)).collect();
    shaft(&mut rig, &amb);
    let d_t = 100.0;
    let t_amb = rig.ambient.temperature_k(0.4);
    for z in 3..5u32 {
        for x in 3..5u32 {
            for y in 0..2u32 {
                let add = f64::from(amb[y as usize].energy) * d_t / t_amb;
                rig.add([x, y, z], [0; SLOTS], add as i32);
            }
        }
    }
    let (y0, _, _) = plume(&rig, &rig.snapshot(), &amb);
    let mut last = y0;
    for _ in 0..80 {
        rig.step(false);
        let (yc, e, _) = plume(&rig, &rig.snapshot(), &amb);
        let _ = e;
        // The hot gas keeps rising and never goes down.
        assert!(yc >= last - 0.01);
        last = yc;
    }
    let speed = (last - y0) / 4.0;
    let expected = (2.0 * GRAVITY_M_S2 * 1.6 * d_t / t_amb).sqrt();
    Some((speed, expected))
}

#[test]
fn heated_gas_rises_at_the_buoyancy_speed() {
    let Some((speed, expected)) = rise_speed(None) else {
        return;
    };
    println!("rise speed {speed:.2} m/s, buoyancy estimate {expected:.2} m/s");
    assert!(
        speed > 0.5 * expected && speed < 2.0 * expected,
        "plume speed {speed:.2} m/s against the estimate {expected:.2} m/s"
    );
}

/// The convection speed is a property of the physics, not of the number of substeps.
#[test]
fn plume_speed_does_not_depend_on_the_substep_count() {
    let mut speeds = Vec::new();
    for n in [1u32, 2, 4, 8] {
        let Some((speed, expected)) = rise_speed(Some(n)) else {
            return;
        };
        println!("{n} substeps: {speed:.2} m/s (estimate {expected:.2})");
        assert!(
            speed > 0.5 * expected && speed < 2.0 * expected,
            "{n} substeps: {speed}"
        );
        speeds.push(speed);
    }
    // 1, 2, 4 and 8 substeps within 25 % of each other.
    let (lo, hi) = speeds
        .iter()
        .fold((f64::MAX, 0.0f64), |(l, h), &v| (l.min(v), h.max(v)));
    assert!(hi <= 1.25 * lo, "{speeds:?}");
}
