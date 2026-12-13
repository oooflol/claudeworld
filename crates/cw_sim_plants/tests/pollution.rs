//! The pollution port (M8 task A): soot posted by industry stresses the plants of a cell, washes
//! out over game days, and never touches the exact C, N, P, K ledger.

#![allow(clippy::expect_used)]

use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::rng::Pcg32;
use cw_data::{MaterialRegistry, PlantRegistry, SpeciesId};
use cw_sim::{PollutionDeposit, PollutionPort, Sim};
use cw_sim_plants::{
    Environment, Moisture, PlantLayer, Plants, PlantsConfig, PlantsHandle, SoilColumn,
};
use cw_voxel::{VoxelBounds, VoxelWorld};
use std::sync::Arc;

const TICK_S: f64 = 0.05;
/// Ticks of one period.
const PERIOD: u32 = 4;
/// Game days of one period.
const DT_DAYS: f64 = 0.25;
/// Heavy soot, micrograms: 100 g on a cell, 5 times what stops all growth (22 g/m^2 x 0.16 m^2).
const HEAVY_UG: u64 = 100_000_000;

fn materials() -> MaterialRegistry {
    MaterialRegistry::load_bundled().expect("materials")
}

fn registry() -> Arc<PlantRegistry> {
    Arc::new(PlantRegistry::load_bundled(&materials()).expect("plants"))
}

fn id(reg: &PlantRegistry, name: &str) -> SpeciesId {
    reg.id_of(name).expect("species")
}

fn rich() -> SoilColumn {
    SoilColumn {
        available_ug: [0, 400_000_000, 40_000_000, 400_000_000],
        organic_ug: [600_000_000, 40_000_000, 4_000_000, 4_000_000],
    }
}

fn world() -> VoxelWorld {
    let mut w = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(-64, -64, -64),
        VoxelPos::new(64, 64, 64),
    ));
    for x in -2..2 {
        for y in -2..2 {
            for z in -2..2 {
                w.mark_loaded_air(ChunkPos::new(x, y, z));
            }
        }
    }
    w
}

struct Setup {
    sim: Sim,
    world: VoxelWorld,
    mats: MaterialRegistry,
    handle: PlantsHandle,
    port: PollutionPort,
}

/// A cell `(0, 0)` of meadow grass with plenty of nutrients, a pollution port wired in.
fn setup() -> Setup {
    let reg = registry();
    let cfg = PlantsConfig {
        period_ticks: PERIOD,
        time_factor: DT_DAYS * 86_400.0 / (TICK_S * f64::from(PERIOD)),
        check_every_periods: 1,
        ..PlantsConfig::default()
    };
    let (mut plants, handle) = Plants::new(Arc::clone(&reg), cfg);
    let port = PollutionPort::new();
    plants.set_pollution(port.clone());
    let layer = plants.layer_mut();
    layer.add_column((0, 0), rich());
    layer.plant((0, 0), id(&reg, "meadow_grass"), 100_000);
    let mut sim = Sim::new(5);
    sim.add_subsystem(Box::new(plants), 1);
    Setup {
        sim,
        world: world(),
        mats: materials(),
        handle,
        port,
    }
}

impl Setup {
    fn run(&mut self, ticks: u32) {
        for _ in 0..ticks {
            self.sim.tick(&mut self.world, &self.mats);
        }
    }

    fn grass_kg(&self) -> f64 {
        self.handle
            .snapshot()
            .species
            .iter()
            .find(|s| s.name == "meadow_grass")
            .expect("grass")
            .biomass_kg
    }

    fn assert_exact(&self) {
        let r = self.sim.check_invariants(&self.world);
        assert!(r.iter().all(|(_, r)| r.is_ok()), "{r:?}");
        let s = self.handle.snapshot();
        assert!(s.ledger_checked && s.ledger_ok, "{:?}", s.violations);
    }
}

#[test]
fn heavy_soot_stresses_the_plants_and_the_ledger_stays_exact() {
    let mut clean = setup();
    let mut sooty = setup();
    let start = 0.1; // kg planted (100 000 mg)
    sooty.port.post(PollutionDeposit {
        cell: (0, 0),
        soot_ug: HEAVY_UG,
    });
    // Forty periods: 10 game days.
    clean.run(40 * PERIOD);
    sooty.run(40 * PERIOD);
    clean.assert_exact();
    sooty.assert_exact();
    assert_eq!(sooty.port.pending_ug(), 0, "the plants took the deposit");

    let (c, s) = (clean.grass_kg(), sooty.grass_kg());
    assert!(
        c > start * 1.05,
        "the clean meadow grows: {start} -> {c} kg"
    );
    // Growth is stopped and mortality raised: the sooty stand is smaller than where it started
    // and far below the control.
    assert!(
        s < start,
        "the sooty meadow does not grow: {start} -> {s} kg"
    );
    assert!(s < 0.8 * c, "sooty {s} kg against clean {c} kg");
    // What the dying plants lost went to the litter, not out of the books (checked above).
}

#[test]
fn a_burden_under_the_threshold_changes_nothing() {
    let mut clean = setup();
    let mut light = setup();
    // 0.2 g on a cell of 0.16 m^2 is 1.25 g/m^2, under the threshold of 2 g/m^2.
    light.port.post(PollutionDeposit {
        cell: (0, 0),
        soot_ug: 200_000,
    });
    clean.run(40 * PERIOD);
    light.run(40 * PERIOD);
    assert_eq!(clean.grass_kg(), light.grass_kg());
    light.assert_exact();
}

#[test]
fn deposits_on_a_bare_cell_are_kept_and_the_books_stay_exact() {
    let mut s = setup();
    s.port.post(PollutionDeposit {
        cell: (7, -3),
        soot_ug: HEAVY_UG,
    });
    s.run(PERIOD);
    s.assert_exact();
}

#[test]
fn the_burden_washes_out_over_game_days() {
    let reg = registry();
    let cfg = PlantsConfig {
        period_ticks: 1,
        time_factor: 1.0 * 86_400.0 / TICK_S, // one game day per update
        ..PlantsConfig::default()
    };
    let mut layer = PlantLayer::new(Arc::clone(&reg), cfg);
    layer.add_column((0, 0), rich());
    layer.add_pollution((0, 0), HEAVY_UG);
    assert_eq!(layer.pollution_ug((0, 0)), HEAVY_UG);
    let washout_days = f64::from(reg.soil().pollution.washout_days);
    let env = Environment {
        temperature_k: 290.0,
        light: 1.0,
        moisture: Moisture::Uniform(0.6),
    };
    let stress0 = layer.soot_stress((0, 0));
    assert!(
        (stress0 - 1.0).abs() < 1e-12,
        "heavy soot is complete stress"
    );
    for tick in 0..30 {
        let mut rng = Pcg32::from_seed(7 ^ tick);
        layer.update_slice(tick, &env, &mut rng);
    }
    // 30 game days is one washout time: a factor of e.
    let left = layer.pollution_ug((0, 0)) as f64 / HEAVY_UG as f64;
    let expected = (-30.0 / washout_days).exp();
    assert!(
        (left - expected).abs() < 0.01,
        "left {left}, expected {expected}"
    );
    assert!(layer.soot_stress((0, 0)) < stress0 + 1e-12);
    // The books never saw the soot: the nutrient ledger of the empty column is exact.
    assert!(layer.check().is_empty(), "{:?}", layer.check());
}

#[test]
fn the_burden_is_part_of_the_state_hash() {
    let reg = registry();
    let make = |soot: u64| {
        let mut l = PlantLayer::new(Arc::clone(&reg), PlantsConfig::default());
        l.add_column((0, 0), rich());
        l.add_pollution((0, 0), soot);
        l.state_hash()
    };
    assert_eq!(make(5), make(5));
    assert_ne!(make(5), make(6));
}
