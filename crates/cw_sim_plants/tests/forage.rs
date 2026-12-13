//! The forage port: grazing and organic deposits through `cw_sim::ForagePort` keep the exact
//! integer C, N, P, K ledger closed.

#![allow(clippy::expect_used)]

use cw_core::coords::{ChunkPos, VoxelPos};
use cw_data::{MaterialRegistry, PlantRegistry, SpeciesId};
use cw_sim::{ForagePort, Sim};
use cw_sim_plants::soil::{C, ELEMENTS, K, N, P};
use cw_sim_plants::{Plants, PlantsConfig, PlantsHandle, SoilColumn};
use cw_voxel::{VoxelBounds, VoxelWorld};
use std::sync::Arc;

fn materials() -> MaterialRegistry {
    MaterialRegistry::load_bundled().expect("materials")
}

fn registry() -> Arc<PlantRegistry> {
    Arc::new(PlantRegistry::load_bundled(&materials()).expect("plants"))
}

fn id(reg: &PlantRegistry, name: &str) -> SpeciesId {
    reg.id_of(name).expect("species")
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

fn rich() -> SoilColumn {
    SoilColumn {
        available_ug: [0, 400_000_000, 40_000_000, 400_000_000],
        organic_ug: [600_000_000, 40_000_000, 4_000_000, 4_000_000],
    }
}

struct Setup {
    sim: Sim,
    world: VoxelWorld,
    mats: MaterialRegistry,
    handle: PlantsHandle,
    port: ForagePort,
    reg: Arc<PlantRegistry>,
}

/// One cell `(0, 0)` of grass and a tree, one of bare soil `(1, 0)`; a period of 4 ticks and
/// slow game time so growth is small against the amounts the test moves.
fn setup() -> Setup {
    let reg = registry();
    let cfg = PlantsConfig {
        period_ticks: 4,
        time_factor: 0.01 * 86_400.0 / (0.05 * 4.0),
        check_every_periods: 1,
        ..PlantsConfig::default()
    };
    let (mut plants, handle) = Plants::new(Arc::clone(&reg), cfg);
    let port = ForagePort::new();
    plants.set_forage(port.clone());
    let layer = plants.layer_mut();
    layer.add_column((0, 0), rich());
    layer.add_column((1, 0), rich());
    layer.plant((0, 0), id(&reg, "meadow_grass"), 100_000);
    layer.plant((0, 0), id(&reg, "oak"), 50_000);
    let mut sim = Sim::new(9);
    sim.add_subsystem(Box::new(plants), 1);
    Setup {
        sim,
        world: world(),
        mats: materials(),
        handle,
        port,
        reg,
    }
}

impl Setup {
    fn run(&mut self, ticks: u32) {
        for _ in 0..ticks {
            self.sim.tick(&mut self.world, &self.mats);
        }
    }

    fn assert_exact(&self) {
        let r = self.sim.check_invariants(&self.world);
        assert!(r.iter().all(|(_, r)| r.is_ok()), "{r:?}");
        let s = self.handle.snapshot();
        assert!(s.ledger_checked && s.ledger_ok, "{:?}", s.violations);
    }
}

#[test]
fn the_edible_map_lists_only_edible_biomass() {
    let mut s = setup();
    s.run(8);
    let map = s.port.map();
    assert!(map.version >= 1);
    let grass = s.reg.get(id(&s.reg, "meadow_grass")).expect("grass");
    let mg = map.edible_mg_at((0, 0));
    // The oak is not edible: the map holds the edible share of the grass only (it grew a little).
    assert!(mg > 0 && mg as f64 >= 100_000.0 * f64::from(grass.edible_fraction) * 0.99);
    assert!(mg < 150_000);
    assert_eq!(map.edible_mg_at((1, 0)), 0, "bare soil");
}

#[test]
fn grazing_takes_living_biomass_and_exact_elements_and_the_ledger_closes() {
    let mut s = setup();
    s.run(8);
    let grass = id(&s.reg, "meadow_grass");
    let before = s.handle.snapshot();
    let grass_before = before
        .species
        .iter()
        .find(|x| x.name == "meadow_grass")
        .expect("grass")
        .biomass_kg;
    let oak_before = before
        .species
        .iter()
        .find(|x| x.name == "oak")
        .expect("oak")
        .biomass_kg;
    let ledger_before = before.ledger;

    s.port.request_graze((0, 0), 30_000);
    s.port.request_graze((0, 0), 10_000);
    s.port.request_graze((1, 0), 5_000); // nothing to eat there
    s.run(4); // one period: the plants serve the requests
    let results = s.port.take_graze_results();
    assert_eq!(results.len(), 1, "an empty cell gives no result");
    let r = results[0];
    assert_eq!(r.cell, (0, 0));
    assert_eq!(r.biomass_mg, 40_000, "the requests of a cell add up");
    // The elements are those of the grass: fractions of the biomass taken.
    let sp = s.reg.get(grass).expect("grass");
    let ppm = sp.element_ppm();
    for e in [C, N, P, K] {
        let expect = 40_000.0 * f64::from(ppm[e]) / 1000.0;
        assert!(
            (r.elements_ug[e] as f64 - expect).abs() <= expect * 0.02 + 2.0,
            "element {e}: {} vs {expect}",
            r.elements_ug[e]
        );
    }
    s.run(4);
    let after = s.handle.snapshot();
    let grass_after = after
        .species
        .iter()
        .find(|x| x.name == "meadow_grass")
        .expect("grass")
        .biomass_kg;
    let oak_after = after
        .species
        .iter()
        .find(|x| x.name == "oak")
        .expect("oak")
        .biomass_kg;
    assert!(
        grass_after < grass_before - 30.0e-3 * 0.9,
        "grass fell: {grass_before} -> {grass_after}"
    );
    assert!(oak_after >= oak_before * 0.99, "the oak is not eaten");
    // The ledger booked exactly what the animals received.
    for e in 0..ELEMENTS {
        assert_eq!(
            after.ledger.grazed[e] - ledger_before.grazed[e],
            u128::from(r.elements_ug[e]),
            "element {e}"
        );
    }
    s.assert_exact();
}

#[test]
fn a_request_beyond_the_edible_biomass_is_capped() {
    let mut s = setup();
    s.run(8);
    let edible = s.port.map().edible_mg_at((0, 0));
    s.port.request_graze((0, 0), 10_000_000);
    s.run(4);
    let r = s.port.take_graze_results();
    assert_eq!(r.len(), 1);
    assert!(
        r[0].biomass_mg <= edible + edible / 10,
        "{} {edible}",
        r[0].biomass_mg
    );
    assert!(r[0].biomass_mg > 0);
    s.assert_exact();
}

#[test]
fn deposits_raise_the_soil_organic_pool_and_the_ledger_closes() {
    let mut s = setup();
    s.run(4);
    let before = s.handle.snapshot().ledger;
    let dep = [3_000_000u64, 400_000, 90_000, 70_000];
    s.port.deposit_organic((1, 0), dep);
    s.port.deposit_organic((1, 0), [1_000, 0, 0, 0]);
    s.port.deposit_organic((50, 50), [5, 6, 7, 8]); // a cell without a column gets one
    s.run(4);
    let after = s.handle.snapshot().ledger;
    assert_eq!(
        after.organic_in[C] - before.organic_in[C],
        3_000_000 + 1_000 + 5
    );
    assert_eq!(after.organic_in[N] - before.organic_in[N], 400_000 + 6);
    assert_eq!(after.organic_in[P] - before.organic_in[P], 90_000 + 7);
    assert_eq!(after.organic_in[K] - before.organic_in[K], 70_000 + 8);
    s.assert_exact();
}

#[test]
fn manure_of_what_was_grazed_returns_with_zero_drift() {
    let mut s = setup();
    s.run(8);
    for round in 0..6u32 {
        s.port.request_graze((0, 0), 8_000);
        s.run(4);
        let got = s.port.take_graze_results();
        for r in got {
            // The animals keep a share and return the rest.
            let back = r.elements_ug.map(|x| x / 2 + u64::from(round));
            s.port.deposit_organic((1, 0), back);
        }
        s.run(4);
        s.assert_exact();
    }
    let l = s.handle.snapshot().ledger;
    assert!(l.grazed[C] > 0 && l.organic_in[C] > 0);
    assert!(l.organic_in[C] < l.grazed[C]);
}

#[test]
fn serving_the_port_is_deterministic() {
    let run = || {
        let mut s = setup();
        s.run(8);
        for i in 0..5u64 {
            s.port.request_graze((0, 0), 3_000 + i);
            s.port.deposit_organic((1, 0), [i, 2 * i, 3 * i, 4 * i]);
            s.run(4);
            let _ = s.port.take_graze_results();
        }
        s.sim.state_hash(&s.world)
    };
    assert_eq!(run(), run());
}
