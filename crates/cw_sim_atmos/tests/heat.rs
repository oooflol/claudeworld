//! Heat of the matter on a bare GPU grid: conduction against the analytic solution, the exact
//! energy ledger of a sealed room, convection and radiation between matter and gas.

#![allow(clippy::expect_used, clippy::needless_range_loop)]

mod common;

use common::{Kind, Rig, headless};
use cw_data::{GasRegistry, MaterialRegistry};
use cw_sim_atmos::{CellState, HeatTables, MATTER_ENERGY, MatterStatics, SLOTS};

/// The statics of a whole cell of the named material (without contacts).
fn matter(name: &str) -> (MatterStatics, f64, f64) {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let gases = GasRegistry::load_bundled().expect("gases");
    let heat = HeatTables::new(&reg, &gases).expect("heat tables");
    let id = reg.id_of(name).expect("material").index();
    let m = heat.materials[id];
    let material = reg
        .get(reg.id_of(name).expect("material"))
        .expect("material");
    let statics = MatterStatics {
        capacity_j_k: (512.0 * f64::from(m.capacity_j_k)).round() as u32,
        offset_j: (512.0 * f64::from(m.offset_j)).round() as i32,
        conductivity_w_mk: m.conductivity_w_mk,
        emissivity_u8: (m.emissivity * 255.0).round() as u8,
        ..MatterStatics::default()
    };
    let diffusivity = f64::from(material.thermal.conductivity_w_mk)
        / (f64::from(material.density_kg_m3) * f64::from(material.thermal.specific_heat_j_kgk));
    (statics, diffusivity, f64::from(m.conductivity_w_mk))
}

/// The complementary error function (Abramowitz and Stegun 7.1.26, error below 1.5e-7).
fn erfc(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let e = poly * (-z * z).exp();
    if x >= 0.0 { e } else { 2.0 - e }
}

/// A bar of rock with a step in temperature conducts like the error function solution of the
/// diffusion equation, and the enthalpy is conserved to the joule.
#[test]
fn conduction_in_a_rock_bar_follows_the_erfc_solution() {
    let Some(gpu) = headless() else { return };
    let (rock, alpha_m2_s, _) = matter("granite");
    let mut rig = Rig::new(gpu, [64, 8, 8], 0.0, 0.0);
    let (t_hot, t_cold) = (388.0, 288.0);
    // The step sits between cells 31 and 32.
    rig.init_scene(|c| Kind::Matter(rock, if c[0] < 32 { t_hot } else { t_cold }));
    // A step of 4e4 s is far inside the explicit stability limit (alpha dt / dx^2 = 0.085); the
    // physical rate of 1 s would need 5e6 runs to move heat over a few cells of 0.8 m.
    let dt_s = 4.0e4f32;
    let runs = 60;
    rig.heat = Some((1, dt_s));
    let before = Rig::totals(&rig.snapshot());
    for t in 0..runs {
        rig.step(t % 20 == 19);
    }
    let snap = rig.snapshot();
    assert_eq!(
        Rig::totals(&snap),
        before,
        "the enthalpy of the bar changed"
    );
    let time_s = f64::from(dt_s) * runs as f64;
    let spread = 2.0 * (alpha_m2_s * time_s).sqrt();
    let mut worst: f64 = 0.0;
    for x in 0..64u32 {
        let xi = (f64::from(x) + 0.5) * 0.8 - 32.0 * 0.8;
        let want = t_cold + 0.5 * (t_hot - t_cold) * erfc(xi / spread);
        let have = rig.matter_temperature_k(&snap, [x, 4, 4]);
        worst = worst.max((have - want).abs());
    }
    eprintln!("erfc: largest deviation {worst:.3} K of a 100 K step");
    // The front is 4.5 cells wide; a first-order scheme on cells of 0.8 m is good to 2 % of the
    // step.
    assert!(
        worst < 2.0,
        "largest deviation {worst:.2} K of a 100 K step"
    );
    // And the profile really moved: the cell next to the step lost a good part of the step.
    let at_step = rig.matter_temperature_k(&snap, [31, 4, 4]);
    assert!(at_step < 350.0 && at_step > 330.0, "{at_step}");
}

/// A sealed room with a hot wall cell: gas, matter and the radiation of the hot cell trade heat
/// for 10 000 ticks, and the total energy (gas in mJ plus matter in J) never changes by a joule.
#[test]
fn energy_is_exact_over_10000_ticks_in_a_sealed_room() {
    let Some(gpu) = headless() else { return };
    let (rock, _, _) = matter("granite");
    let mut rig = Rig::new(gpu, [16, 16, 16], 0.0, 0.0);
    let amb: Vec<CellState> = (0..16).map(|y| rig.ambient_state(y, 512)).collect();
    let in_room = |c: [i32; 3]| c.iter().all(|&v| (5..11).contains(&v));
    let hot = [4, 8, 8];
    rig.init_scene(|c| {
        if in_room(c) {
            Kind::Gas(amb[c[1] as usize])
        } else if c == hot {
            Kind::Matter(rock, 900.0)
        } else {
            Kind::Matter(rock, 288.0)
        }
    });
    rig.heat = Some((20, 1.0));
    let first = Rig::totals(&rig.snapshot());
    let energy = |t: &[u64; cw_sim_atmos::QUANTITIES]| t[SLOTS] + 1000 * t[MATTER_ENERGY];
    let e0 = energy(&first);
    let gas_t0 = rig.temperature_k(&rig.snapshot(), [8, 8, 8]);
    let hot_j0 = rig.matter_j(&rig.snapshot(), [4, 8, 8]);
    for t in 0..10_000 {
        let out = rig.step(t % 500 == 499);
        assert_eq!(out.saturations, 0);
        if let Some(l) = out.ledger {
            assert_eq!(energy(&l.totals), e0, "energy changed at tick {t}");
            assert!(l.exported.iter().all(|&e| e == 0) && l.imported.iter().all(|&e| e == 0));
            for i in 0..SLOTS {
                assert_eq!(l.totals[i], first[i], "species {i} changed at tick {t}");
            }
        }
    }
    let end = rig.snapshot();
    assert_eq!(energy(&Rig::totals(&end)), e0);
    // The heat went somewhere: the hot cell cooled, the air next to it warmed.
    assert!(rig.matter_j(&end, [4, 8, 8]) < hot_j0 - 1_000_000);
    let gas_t1 = rig.temperature_k(&end, [5, 8, 8]);
    assert!(gas_t1 > gas_t0 + 0.5, "{gas_t0} -> {gas_t1}");
}

/// Rock and air at the ambient temperature profile (6.5 K per km) are exactly at rest: not one
/// joule moves, and the heat pass goes to sleep.
#[test]
fn matter_and_gas_at_the_ambient_profile_rest_bit_for_bit() {
    let Some(gpu) = headless() else { return };
    let (rock, _, _) = matter("granite");
    let mut rig = Rig::new(gpu, [16, 16, 16], 0.0065, 20.0);
    let amb: Vec<CellState> = (0..16).map(|y| rig.ambient_state(y, 512)).collect();
    let t_amb: Vec<f64> = (0..16)
        .map(|y| rig.ambient.temperature_k(rig.level_m(y)))
        .collect();
    // Rock below y = 6, open air above it (the window border is the sky).
    rig.init_scene(|c| {
        if c[1] < 6 {
            Kind::Matter(rock, t_amb[c[1] as usize])
        } else {
            Kind::Gas(amb[c[1] as usize])
        }
    });
    rig.heat = Some((20, 1.0));
    let before = rig.snapshot();
    let mut last_heat_tiles = u32::MAX;
    for t in 0..600 {
        let out = rig.step(false);
        if t % 20 == 0 {
            last_heat_tiles = out.heat_tiles;
        }
    }
    assert_eq!(before, rig.snapshot(), "the world at ambient moved");
    assert_eq!(last_heat_tiles, 0, "the heat pass did not go to sleep");
}

/// Two identical runs with heat give identical states (hash of the whole GPU state).
#[test]
fn heat_runs_are_deterministic() {
    let (Some(a), Some(b)) = (heat_run(false), heat_run(false)) else {
        return;
    };
    assert_eq!(a, b, "two runs differ");
}

/// A deferred submit queue (0 to 3 buffers submitted between step and finish, the rest by the
/// finish) gives exactly the state of immediate submission, substeps and heat passes included.
#[test]
fn a_deferred_submit_queue_changes_nothing() {
    let (Some(a), Some(b)) = (heat_run(false), heat_run(true)) else {
        return;
    };
    assert_eq!(a, b, "deferred submission changed the state");
}

/// Hash of a conducting, convecting scene after 1500 ticks (heat every 20th).
fn heat_run(deferred: bool) -> Option<u64> {
    {
        let gpu = headless()?;
        let (rock, _, _) = matter("granite");
        let mut rig = Rig::new(gpu, [16, 16, 16], 0.0, 0.0);
        if deferred {
            rig.defer(|tick| (tick % 4) as usize);
        }
        let amb: Vec<CellState> = (0..16).map(|y| rig.ambient_state(y, 512)).collect();
        rig.init_scene(|c| {
            if (5..11).contains(&c[0]) && (5..11).contains(&c[1]) && (5..11).contains(&c[2]) {
                Kind::Gas(amb[c[1] as usize])
            } else if c == [4, 8, 8] {
                Kind::Matter(rock, 900.0)
            } else {
                Kind::Matter(rock, 288.0)
            }
        });
        rig.heat = Some((20, 1.0));
        for _ in 0..1500 {
            rig.step(false);
        }
        Some(rig.snapshot().hash())
    }
}
