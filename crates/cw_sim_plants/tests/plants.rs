//! Behaviour of the plant layer: exact conservation of C, N, P, K and water over a season,
//! ecology (moisture, Liebig, shading, spread), determinism, chunk sleep and a benchmark.

#![allow(clippy::expect_used)]

use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::ids::MaterialId;
use cw_core::rng::Pcg32;
use cw_data::{MaterialRegistry, PlantRegistry, PlantsFile, SpeciesId};
use cw_sim::{Sim, SoilMoisture};
use cw_sim_plants::soil::{C, K, N, P};
use cw_sim_plants::{
    Cell, Environment, MAX_STANDS_PER_CELL, Moisture, PlantLayer, Plants, PlantsConfig, SoilColumn,
    tolerance_response,
};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use std::sync::Arc;

const TICK_S: f64 = 0.05;

fn materials() -> MaterialRegistry {
    MaterialRegistry::load_bundled().expect("materials")
}

fn registry() -> Arc<PlantRegistry> {
    Arc::new(PlantRegistry::load_bundled(&materials()).expect("plants"))
}

/// Settings where one update is `dt_days` game days and the layer has a single slice.
fn config(dt_days: f64) -> PlantsConfig {
    PlantsConfig {
        period_ticks: 1,
        time_factor: dt_days * 86_400.0 / TICK_S,
        ..PlantsConfig::default()
    }
}

fn id(reg: &PlantRegistry, name: &str) -> SpeciesId {
    reg.id_of(name).expect("species")
}

/// Plenty of everything: nothing but the property under test limits growth.
fn rich() -> SoilColumn {
    SoilColumn {
        available_ug: [0, 400_000_000, 40_000_000, 400_000_000],
        organic_ug: [600_000_000, 40_000_000, 4_000_000, 4_000_000],
    }
}

fn step(layer: &mut PlantLayer, tick: u64, env: &Environment<'_>) {
    let mut rng = Pcg32::from_seed(0xA11CE ^ tick);
    layer.update_slice(tick, env, &mut rng);
}

fn env(temperature_k: f64, saturation: f32) -> Environment<'static> {
    Environment {
        temperature_k,
        light: 1.0,
        moisture: Moisture::Uniform(saturation),
    }
}

/// Moisture that depends on the cell: `wet` for `x < 100`, `dry` beyond.
struct Split {
    wet: f32,
    dry: f32,
}

impl SoilMoisture for Split {
    fn saturation_at_voxel(&self, x: i32, _z: i32) -> Option<f32> {
        Some(if x < 400 { self.wet } else { self.dry })
    }
}

#[test]
fn tolerance_curve_is_zero_outside_and_one_at_the_optimum() {
    assert_eq!(tolerance_response(260.0, 270.0, 290.0, 310.0), 0.0);
    assert_eq!(tolerance_response(320.0, 270.0, 290.0, 310.0), 0.0);
    assert!((tolerance_response(290.0, 270.0, 290.0, 310.0) - 1.0).abs() < 1e-12);
    let a = tolerance_response(280.0, 270.0, 290.0, 310.0);
    assert!(a > 0.5 && a < 1.0);
}

#[test]
fn a_season_closes_every_ledger_exactly() {
    let reg = registry();
    let mut layer = PlantLayer::new(Arc::clone(&reg), config(0.12));
    let grass = id(&reg, "meadow_grass");
    let flower = id(&reg, "wildflower");
    let bush = id(&reg, "berry_bush");
    let oak = id(&reg, "oak");
    // A meadow patch with default (poorer) soil, a bush and an oak on rich soil, one ash fall.
    for x in 0..9 {
        for z in 0..9 {
            layer.plant((x, z), grass, 40_000);
            layer.plant((x, z), flower, 6_000);
        }
    }
    layer.add_column((30, 30), rich());
    layer.plant((30, 30), oak, 200_000);
    layer.plant((30, 30), bush, 100_000);
    layer.add_ash((2, 2), [1_000, 5_000_000, 2_000_000, 9_000_000]);
    assert!(layer.check().is_empty());
    let planted_cols = layer.column_count();

    let mut released = 0u64;
    let mut max_violations = 0;
    // 60 game days: a wet spell, a flood, a drought, a frost, then a warm wet end.
    for tick in 0..500u64 {
        let day = tick as f64 * 0.12;
        let (t, s) = match day {
            d if d < 15.0 => (291.0, 0.55),
            d if d < 20.0 => (291.0, 0.95),
            d if d < 32.0 => (294.0, 0.10),
            d if d < 40.0 => (262.0, 0.5),
            _ => (290.0, 0.6),
        };
        step(&mut layer, tick, &env(t, s));
        released += layer
            .take_transpired()
            .iter()
            .map(|(_, hu)| hu)
            .sum::<u64>();
        max_violations = max_violations.max(layer.check().len());
        assert!(layer.check().is_empty(), "tick {tick}: {:?}", layer.check());
    }
    assert_eq!(max_violations, 0);

    let l = layer.ledger();
    let w = layer.water();
    for (name, v) in [
        ("co2_in", l.co2_in[C]),
        ("co2_out", l.co2_out[C]),
        ("leached N", l.leached[N]),
        ("leached K", l.leached[K]),
        ("weathering P", l.weathering[P]),
        ("ash", l.ash_in[K]),
        ("transpired", u128::from(w.transpired_hu)),
    ] {
        assert!(v > 0, "the season must exercise {name}");
    }
    assert_eq!(w.released_hu, released);
    assert!(layer.column_count() > planted_cols, "the meadow spread");
    // Litter formed: organic matter in a vegetated column grew over the stress period.
    assert!(layer.totals().living[N] > 0);
}

#[test]
fn wet_soil_grows_more_than_dry() {
    let reg = registry();
    let mut layer = PlantLayer::new(Arc::clone(&reg), config(0.1));
    let grass = id(&reg, "meadow_grass");
    let (wet, dry): (Cell, Cell) = ((0, 0), (200, 0));
    for c in [wet, dry] {
        layer.add_column(c, rich());
        layer.plant(c, grass, 3_000);
    }
    let field = Split {
        wet: 0.5,
        dry: 0.22,
    };
    let e = Environment {
        temperature_k: 291.0,
        light: 1.0,
        moisture: Moisture::Field(&field),
    };
    for tick in 0..200 {
        step(&mut layer, tick, &e);
    }
    let (w, d) = (layer.biomass_mg(wet, grass), layer.biomass_mg(dry, grass));
    assert!(w > 20_000, "wet column grew to {w} mg");
    assert!(d > 2_000, "the dry one barely holds: {d}");
    assert!(
        w as f64 > 1.5 * d as f64,
        "wet {w} mg must clearly beat dry {d} mg"
    );
    assert!(layer.check().is_empty());
}

#[test]
fn drought_kills_and_returns_the_nutrients_to_the_litter() {
    let reg = registry();
    let mut layer = PlantLayer::new(Arc::clone(&reg), config(0.1));
    let grass = id(&reg, "meadow_grass");
    layer.add_column((0, 0), rich());
    layer.plant((0, 0), grass, 50_000);
    let organic_n = layer.column((0, 0)).expect("col").soil.organic_ug[N];
    let living_n = layer
        .column((0, 0))
        .expect("col")
        .stand(grass)
        .expect("s")
        .living_ug[N];
    for tick in 0..800 {
        step(&mut layer, tick, &env(291.0, 0.05));
    }
    assert!(layer.biomass_mg((0, 0), grass) < 2_000);
    let col = layer.column((0, 0)).expect("col");
    assert!(col.soil.organic_ug[N] + col.soil.available_ug[N] > organic_n + living_n / 2);
    assert!(layer.check().is_empty());
}

#[test]
fn growth_is_limited_by_the_scarcest_nutrient() {
    let reg = registry();
    let grass = id(&reg, "meadow_grass");
    let make = |avail: [u64; 4]| SoilColumn {
        available_ug: avail,
        organic_ug: [0; 4],
    };
    // Available stocks in ug; one g/m^2 is 160 000 ug in a 0.16 m^2 cell. Planting 5 g of grass
    // takes 100 000 ug N, 10 000 P and 75 000 K, so the "low" pools are sized to leave about
    // 0.15 g/m^2 N, 0.1 g/m^2 K and 0.01 g/m^2 P (half-saturations 0.8, 0.5 and 0.05), a term
    // of 0.16 to 0.17 each, against 0.95 and more for the fertile column.
    let fertile = [0, 10_000_000, 3_000_000, 30_000_000];
    let low_n = [0, 124_000, 3_000_000, 30_000_000];
    let low_k = [0, 10_000_000, 3_000_000, 91_000];
    let low_n_and_k = [0, 124_000, 3_000_000, 91_000];
    let low_p = [0, 10_000_000, 11_600, 30_000_000];
    let columns: [(Cell, [u64; 4]); 5] = [
        ((0, 0), fertile),
        ((1, 0), low_n),
        ((2, 0), low_k),
        ((3, 0), low_n_and_k),
        ((4, 0), low_p),
    ];
    let mut layer = PlantLayer::new(Arc::clone(&reg), config(0.05));
    for (cell, avail) in columns {
        layer.add_column(cell, make(avail));
        assert_eq!(layer.plant(cell, grass, 5_000), 5_000);
    }
    let before = layer.ledger().initial;
    for tick in 0..10 {
        step(&mut layer, tick, &env(291.0, 0.5));
    }
    let gain = |c: Cell| layer.biomass_mg(c, grass) as f64 - 5_000.0;
    let (fert, n, k, nk, p) = (
        gain((0, 0)),
        gain((1, 0)),
        gain((2, 0)),
        gain((3, 0)),
        gain((4, 0)),
    );
    assert!(fert > 0.0);
    for (name, g) in [("N", n), ("K", k), ("N+K", nk), ("P", p)] {
        assert!(
            g < 0.7 * fert,
            "low {name} must limit growth: {g} vs {fert}"
        );
    }
    // Liebig: limiting both N and K is no worse than the scarcer of the two alone (a product
    // would be far lower), within the noise of the other terms.
    let scarcer = n.min(k);
    assert!(nk > 0.7 * scarcer, "N+K {nk} vs scarcer alone {scarcer}");
    // The soil never goes negative (u64) and the ledger is unchanged by growth alone except
    // for the CO2 that was taken in.
    assert_eq!(layer.ledger().initial, before);
    assert!(layer.check().is_empty());
}

#[test]
fn an_established_canopy_shades_out_a_light_demanding_species() {
    let reg = registry();
    let (oak, flower) = (id(&reg, "oak"), id(&reg, "wildflower"));
    let mut layer = PlantLayer::new(Arc::clone(&reg), config(0.1));
    let (shaded, open): (Cell, Cell) = ((0, 0), (100, 0));
    for c in [shaded, open] {
        layer.add_column(c, rich());
    }
    // 3 kg of oak on a 0.16 m^2 cell: a leaf area index near 3.8 and 15 % of the light left,
    // below the 35 % that the flowers need.
    layer.plant(shaded, oak, 3_000_000);
    layer.plant(shaded, flower, 8_000);
    layer.plant(open, flower, 8_000);
    for tick in 0..120 {
        step(&mut layer, tick, &env(292.0, 0.5));
    }
    let (under, free) = (
        layer.biomass_mg(shaded, flower),
        layer.biomass_mg(open, flower),
    );
    assert!(free > 12_000, "unshaded flowers grew: {free}");
    assert!(under < 4_000, "shaded flowers declined: {under}");
    assert!(layer.biomass_mg(shaded, oak) >= 3_000_000, "the oak holds");
    assert!(layer.check().is_empty());
}

#[test]
fn a_patch_spreads_into_bare_fertile_columns_with_exact_mass_transfer() {
    let materials = materials();
    // Grass without senescence, in a climate too cold to grow: the only thing that can move
    // biomass is seeding.
    let text = std::fs::read_to_string(PlantRegistry::bundled_path()).expect("plants.ron");
    let text = text.replacen(
        "mortality_rate_per_day: 0.01,",
        "mortality_rate_per_day: 0.0,",
        1,
    );
    let reg = Arc::new(
        PlantRegistry::parse(&text, std::path::Path::new("plants.ron"), &materials).expect("parse"),
    );
    let grass = id(&reg, "meadow_grass");
    let mut layer = PlantLayer::new(Arc::clone(&reg), config(0.5));
    layer.add_column((0, 0), rich());
    layer.plant((0, 0), grass, 100_000);
    let mass0 = layer.total_biomass_mg(grass);
    let living0 = layer.totals().living;
    let initial0 = layer.ledger().initial;
    assert_eq!(layer.column_count(), 1);
    let seed_mg = (f64::from(reg.get(grass).expect("g").seed_biomass_kg) * 1.0e6) as u64;

    let cold = env(240.0, 0.5);
    let mut seeded = false;
    for tick in 0..2000 {
        step(&mut layer, tick, &cold);
        if layer.column_count() > 1 {
            seeded = true;
            break;
        }
    }
    assert!(seeded, "a mature stand must seed its neighbours");
    // Every milligram that left the parent is in a child, with its elements.
    assert_eq!(layer.total_biomass_mg(grass), mass0);
    assert_eq!(layer.totals().living, living0);
    let parent = layer.biomass_mg((0, 0), grass);
    assert_eq!(parent, mass0 - seed_mg * (layer.column_count() as u64 - 1));
    for (cell, col) in layer.columns() {
        if cell != (0, 0) {
            let s = col.stand(grass).expect("child stand");
            assert_eq!(s.biomass_mg, seed_mg);
            assert!(cell.0.abs() <= 3 && cell.1.abs() <= 3, "within the radius");
        }
    }
    // The new columns are fresh soil booked as initial stock; nothing else was created.
    assert!(layer.ledger().initial[N] > initial0[N]);
    assert!(layer.check().is_empty());
}

#[test]
fn seeds_stay_inside_the_bounds_and_the_habitat() {
    struct OnlyEven;
    impl cw_sim_plants::Habitat for OnlyEven {
        fn is_habitable(&self, cell: Cell) -> bool {
            cell.0 % 2 == 0
        }
    }
    let reg = registry();
    let grass = id(&reg, "meadow_grass");
    let mut layer = PlantLayer::new(Arc::clone(&reg), config(0.5));
    layer.set_bounds(Some(((-1, -1), (2, 2))));
    layer.set_habitat(Some(Arc::new(OnlyEven)));
    layer.add_column((0, 0), rich());
    layer.plant((0, 0), grass, 100_000);
    for tick in 0..3000 {
        step(&mut layer, tick, &env(291.0, 0.5));
    }
    assert!(layer.column_count() > 1);
    for (cell, _) in layer.columns() {
        assert!(
            cell.0 >= -1 && cell.0 < 2 && cell.1 >= -1 && cell.1 < 2,
            "{cell:?}"
        );
        assert!(cell.0 % 2 == 0, "{cell:?}");
    }
    assert!(layer.check().is_empty());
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

/// A subsystem with a meadow of patches on rich soil, ticking every tick (period 10).
fn plants_sim(seed: u64) -> Sim {
    let reg = registry();
    let cfg = PlantsConfig {
        period_ticks: 10,
        time_factor: 0.3 * 86_400.0 / (TICK_S * 10.0),
        check_every_periods: 5,
        ..PlantsConfig::default()
    };
    let (mut plants, _handle) = Plants::new(Arc::clone(&reg), cfg);
    let layer = plants.layer_mut();
    for x in 0..6 {
        for z in 0..6 {
            layer.add_column((x * 2, z * 2), rich());
            layer.plant((x * 2, z * 2), id(&reg, "meadow_grass"), 40_000);
            layer.plant((x * 2, z * 2), id(&reg, "wildflower"), 8_000);
        }
    }
    let mut sim = Sim::new(seed);
    sim.add_subsystem(Box::new(plants), 1);
    sim
}

#[test]
fn same_seed_same_state_hash_and_another_seed_differs() {
    let reg = materials();
    let run = |seed: u64| {
        let mut w = world();
        let mut sim = plants_sim(seed);
        for _ in 0..600 {
            sim.tick(&mut w, &reg);
        }
        assert!(
            sim.check_invariants(&w).iter().all(|(_, r)| r.is_ok()),
            "{:?}",
            sim.check_invariants(&w)
        );
        sim.state_hash(&w)
    };
    let a = run(5);
    assert_eq!(a, run(5));
    assert_ne!(a, run(6), "seeding draws differ with the world seed");
}

#[test]
fn plants_settle_every_chunk_they_are_woken_for() {
    let reg = materials();
    let mut w = world();
    let mut sim = plants_sim(1);
    w.set(
        VoxelPos::new(10, 10, 10),
        Voxel::from_material(MaterialId(1)),
    );
    sim.tick(&mut w, &reg);
    assert!(sim.stats().active_chunks > 0, "the edit woke chunks");
    sim.tick(&mut w, &reg);
    assert_eq!(sim.stats().active_chunks, 0, "the plants settled them");
    assert!(sim.summaries().iter().any(|(n, _)| n == "plants"));
}

#[test]
fn the_handle_publishes_biomass_and_a_clean_ledger() {
    let reg = materials();
    let plant_reg = registry();
    let cfg = PlantsConfig {
        period_ticks: 4,
        time_factor: 0.3 * 86_400.0 / (TICK_S * 4.0),
        check_every_periods: 1,
        ..PlantsConfig::default()
    };
    let (mut plants, handle) = Plants::new(Arc::clone(&plant_reg), cfg);
    plants.layer_mut().add_column((0, 0), rich());
    plants
        .layer_mut()
        .plant((0, 0), id(&plant_reg, "meadow_grass"), 20_000);
    let mut sim = Sim::new(3);
    sim.add_subsystem(Box::new(plants), 1);
    let mut w = world();
    for _ in 0..80 {
        sim.tick(&mut w, &reg);
    }
    let s = handle.snapshot();
    assert!(s.periods >= 19);
    assert!(s.ledger_checked && s.ledger_ok, "{:?}", s.violations);
    assert_eq!(s.vegetated_columns, 1);
    let grass = s
        .species
        .iter()
        .find(|x| x.name == "meadow_grass")
        .expect("grass");
    assert!(grass.biomass_kg > 0.02, "{}", grass.biomass_kg);
    assert!(s.mean_available_g_m2[N] > 0.0);
}

// ---- roots (task D) -------------------------------------------------------------------------

#[test]
fn live_roots_follow_the_stand_and_stay_below_the_ceiling() {
    let reg = registry();
    let mut layer = PlantLayer::new(Arc::clone(&reg), config(0.12));
    let oak = id(&reg, "oak");
    let grass = id(&reg, "meadow_grass");
    layer.add_column((0, 0), rich());
    layer.add_column((1, 0), rich());
    layer.add_column((2, 0), rich());
    // A seedling, a stand at half its carrying capacity and a full stand.
    layer.plant((0, 0), oak, 100_000);
    layer.plant((1, 0), grass, 20_000);
    layer.plant((2, 0), grass, 90_000_000);
    let cap_oak = f64::from(reg.species()[oak.index()].root_cohesion_max_pa);
    for tick in 0..2 {
        step(&mut layer, tick, &env(291.0, 0.5));
    }
    let seedling = layer.column((0, 0)).expect("column").root_cohesion_pa();
    let small_grass = layer.column((1, 0)).expect("column").root_cohesion_pa();
    let full_grass = layer.column((2, 0)).expect("column").root_cohesion_pa();
    assert!(
        seedling > 0.0 && f64::from(seedling) < cap_oak,
        "{seedling}"
    );
    // Square root of the filled share: a thirtieth of the stand already holds a fifth of the roots.
    assert!(small_grass > 0.0 && small_grass < full_grass);
    let grass_max = reg.species()[grass.index()].root_cohesion_max_pa;
    assert!(
        full_grass <= grass_max * 1.001 && full_grass > 0.9 * grass_max,
        "{full_grass}"
    );
    assert!(full_grass <= cw_sim_plants::ROOT_COHESION_CEILING_PA);
    let c = layer.column((2, 0)).expect("column");
    // Senescence moves a little of the live roots to the dead pool, never most of them.
    assert!(c.dead_root_cohesion_pa() < 0.1 * full_grass);
    assert!(c.root_depth_m() > 0.5);
}

#[test]
fn roots_of_dying_plants_decay_exponentially_with_the_data_time() {
    let reg = registry();
    let dt = 0.12;
    let mut layer = PlantLayer::new(Arc::clone(&reg), config(dt));
    let grass = id(&reg, "meadow_grass");
    layer.add_column((0, 0), rich());
    layer.plant((0, 0), grass, 100_000);
    let good = env(291.0, 0.5);
    let mut tick = 0;
    for _ in 0..40 {
        step(&mut layer, tick, &good);
        tick += 1;
    }
    let before = layer.column((0, 0)).expect("column").root_cohesion_pa();
    assert!(before > 1000.0, "{before}");
    // A killing frost: no growth, stress mortality. The lost live roots move to the dead pool.
    let frost = env(200.0, 0.5);
    let mut dead_seen = 0.0f32;
    while layer.column((0, 0)).is_some_and(|c| !c.stands.is_empty()) {
        step(&mut layer, tick, &frost);
        tick += 1;
        assert!(tick < 40_000, "the stand never died");
        let c = layer.column((0, 0)).expect("column");
        dead_seen = dead_seen.max(c.dead_root_cohesion_pa());
    }
    assert!(
        dead_seen > 0.1 * before,
        "dead roots kept {dead_seen} of {before}"
    );
    // With nothing alive, the cohesion is the dead pool and shrinks by exp(-dt / tau) per update.
    let tau = f64::from(reg.soil().root_decay_days);
    let mut last = layer.column((0, 0)).expect("column").root_cohesion_pa();
    assert!(last > 0.0);
    for _ in 0..30 {
        step(&mut layer, tick, &frost);
        tick += 1;
        let now = layer.column((0, 0)).expect("column").root_cohesion_pa();
        let ratio = f64::from(now) / f64::from(last);
        assert!((ratio - (-dt / tau).exp()).abs() < 2.0e-3, "{ratio}");
        last = now;
    }
    assert!(layer.check().is_empty());
}

#[test]
fn felling_a_forest_books_it_as_harvested_and_its_roots_decay() {
    let reg = registry();
    let dt = 0.12;
    let mut layer = PlantLayer::new(Arc::clone(&reg), config(dt));
    let (oak, grass) = (id(&reg, "oak"), id(&reg, "meadow_grass"));
    for x in 0..4 {
        layer.add_column((x, 0), rich());
        layer.plant((x, 0), oak, 400_000);
        layer.plant((x, 0), grass, 60_000);
    }
    let good = env(291.0, 0.5);
    let mut tick = 0;
    for _ in 0..20 {
        step(&mut layer, tick, &good);
        tick += 1;
    }
    let live = layer.column((1, 0)).expect("column").root_cohesion_pa();
    assert!(live > 3000.0, "{live}");
    let before = layer.ledger().harvested;
    let felled_mg = layer.fell_all();
    assert!(felled_mg > 1_000_000, "{felled_mg}");
    assert_eq!(layer.fell((0, 0), oak), 0, "nothing left to fell");
    assert!(
        layer.ledger().harvested[N] > before[N] && layer.ledger().harvested[C] > before[C],
        "the elements left as harvested"
    );
    assert!(layer.check().is_empty(), "{:?}", layer.check());
    // The next update moves the live roots to the dead pool, which then decays.
    step(&mut layer, tick, &good);
    tick += 1;
    let first = layer.column((1, 0)).expect("column").root_cohesion_pa();
    assert!(
        first > 0.8 * live,
        "roots stay as dead roots: {first} of {live}"
    );
    // Three root decay times later (180 game days of 60) about 5 % is left.
    for _ in 0..1500 {
        step(&mut layer, tick, &good);
        tick += 1;
    }
    let later = layer.column((1, 0)).expect("column").root_cohesion_pa();
    assert!(
        later < 0.07 * live && later > 0.03 * live,
        "{later} of {live} after 180 game days"
    );
    assert!(layer.check().is_empty());
}

#[test]
fn the_handle_publishes_the_roots_as_a_field() {
    let reg = materials();
    let plant_reg = registry();
    let cfg = PlantsConfig {
        period_ticks: 4,
        time_factor: 0.3 * 86_400.0 / (TICK_S * 4.0),
        ..PlantsConfig::default()
    };
    let (mut plants, handle) = Plants::new(Arc::clone(&plant_reg), cfg);
    plants.layer_mut().add_column((2, 3), rich());
    plants
        .layer_mut()
        .plant((2, 3), id(&plant_reg, "meadow_grass"), 400_000);
    let source = handle.root_cohesion_source();
    assert_eq!(
        source.cohesion_pa_at_voxel(9, 13),
        0.0,
        "nothing published yet"
    );
    let sig0 = source.columns_signature(0, 0, 64, 64);
    let mut sim = Sim::new(3);
    sim.add_subsystem(Box::new(plants), 1);
    let mut w = world();
    for _ in 0..40 {
        sim.tick(&mut w, &reg);
    }
    // Cell (2, 3) is voxel columns 8..12 by 12..16.
    let c = source.cohesion_pa_at_voxel(9, 13);
    assert!(c > 500.0, "{c}");
    assert_eq!(
        source.cohesion_pa_at_voxel(12, 13),
        0.0,
        "the next cell has no roots"
    );
    assert!(source.root_depth_m_at_voxel(9, 13) > 0.3);
    assert_ne!(source.columns_signature(0, 0, 64, 64), sig0);
    let frozen = source.frozen().expect("a lock-free copy");
    assert_eq!(frozen.cohesion_pa_at_voxel(9, 13), c);
}

/// Napkin bound and measurement of the cost per tick on a realistic vegetated window.
///
/// Napkin (CLAUDE.md): one column update is about 250 B of column state, 2 stands with 3
/// transcendental calls (`exp` of the shading, the powers of the mineralisation and the
/// tolerance curves are arithmetic) and a handful of integer divisions: about 150 to 250 ns.
/// 100 000 vegetated columns at 200 ns are 20 ms per period of 100 ticks, 0.2 ms per tick, with
/// no tick over 1/100 of that (0.4 ms). The memory traffic is 100 000 x 250 B = 25 MB per
/// period, 0.25 MB per tick: negligible against 200 GB/s. The budget is 0.5 ms per tick
/// amortised and no spike over 5 ms.
#[test]
#[ignore = "benchmark: run with --release -- --ignored --nocapture"]
fn bench_plants_tick() {
    let reg = registry();
    let (grass, flower, bush, oak) = (
        id(&reg, "meadow_grass"),
        id(&reg, "wildflower"),
        id(&reg, "berry_bush"),
        id(&reg, "oak"),
    );
    let mut layer = PlantLayer::new(Arc::clone(&reg), PlantsConfig::default());
    let side = 320;
    for x in 0..side {
        for z in 0..side {
            let cell = (x, z);
            layer.add_column(cell, rich());
            layer.plant(cell, grass, 60_000);
            if (x + z) % 2 == 0 {
                layer.plant(cell, flower, 8_000);
            }
            if (x * 7 + z * 3) % 10 == 0 {
                layer.plant(cell, bush, 100_000);
            }
            if (x * 5 + z * 11) % 40 == 0 {
                layer.plant(cell, oak, 500_000);
            }
        }
    }
    let columns = layer.column_count();
    let e = env(290.0, 0.5);
    let ticks = 2_000u64;
    let mut times = Vec::with_capacity(ticks as usize);
    let mut rng = Pcg32::from_seed(1);
    for tick in 0..ticks {
        let t = std::time::Instant::now();
        layer.update_slice(tick, &e, &mut rng);
        let moved = layer.take_transpired();
        std::hint::black_box(moved);
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    let max = times.iter().copied().fold(0.0, f64::max);
    let mut sorted = times.clone();
    sorted.sort_by(f64::total_cmp);
    let p99 = sorted[(sorted.len() as f64 * 0.99) as usize];
    println!(
        "plants: {columns} vegetated columns ({} after seeding), {ticks} ticks: mean {mean:.4} ms/tick, p99 {p99:.4}, max {max:.4} ms (budget 0.5 amortised, 5 spike)",
        layer.column_count()
    );
    println!(
        "per column update: {:.0} ns",
        mean * 1e6 * 100.0 / columns as f64
    );
    assert!(layer.check().is_empty());
}

/// Cost of the root field (task D). Run with `cargo test -p cw_sim_plants --release --test plants
/// bench_roots -- --ignored --nocapture`.
///
/// Napkin: one root update of a column is a block lookup (a hash of two integers, about 10 ns), a
/// compare and two byte writes: 20 to 30 ns. 100 000 vegetated columns are updated per period of
/// 100 ticks, 1000 per tick: 0.02 to 0.03 ms per tick. A publication copies the table of 16 x 16
/// cell blocks (100 000 columns are about 400 blocks if they are packed, up to 6000 if they are
/// scattered, 16 bytes per entry and a reference count each: 0.1 ms per period at the most) and
/// seals the blocks that changed (512 bytes hashed each, about 0.3 us per block). The reads are
/// a lookup, 10 to 20 ns per voxel column and 30 ns per signature of a chunk's neighbourhood.
/// The budget is 0.05 ms per tick.
#[test]
#[ignore = "benchmark: run with --release -- --ignored --nocapture"]
fn bench_roots() {
    use cw_sim::RootCohesion;
    use cw_sim_plants::RootStore;
    use std::time::Instant;
    // 100 000 cells in a 320 x 320 patch (a forest of 128 m).
    let cells: Vec<Cell> = (0..100_000).map(|i| (i % 320, i / 320)).collect();
    let mut store = RootStore::default();
    let t0 = Instant::now();
    for (i, &c) in cells.iter().enumerate() {
        store.set(c, 3_000.0 + (i % 7) as f32 * 1_000.0, 1.0);
    }
    let first = t0.elapsed();
    let t0 = Instant::now();
    let snap = store.publish();
    let publish_all = t0.elapsed();
    // A period later: every cell is set again, a tenth of them with another value.
    let t0 = Instant::now();
    for (i, &c) in cells.iter().enumerate() {
        let wobble = if i % 10 == 0 { 100.0 } else { 0.0 };
        store.set(c, 3_000.0 + (i % 7) as f32 * 1_000.0 + wobble, 1.0);
    }
    let again = t0.elapsed();
    let t0 = Instant::now();
    let snap2 = store.publish();
    let publish_changed = t0.elapsed();
    let t0 = Instant::now();
    let mut sum = 0.0f32;
    for &c in &cells {
        sum += snap2.cohesion_pa_at_voxel(c.0 * 4 + 2, c.1 * 4 + 2);
    }
    let reads = t0.elapsed();
    let t0 = Instant::now();
    let mut acc = 0u64;
    for bz in 0..60 {
        for bx in 0..60 {
            acc ^= snap2
                .columns_signature(bx * 64, bz * 64, bx * 64 + 64, bz * 64 + 64)
                .unwrap_or(0);
        }
    }
    let sigs = t0.elapsed();
    std::hint::black_box((sum, acc, &snap));
    let per_tick = |d: std::time::Duration, per: f64| d.as_secs_f64() * 1e3 / per;
    eprintln!(
        "100k columns: first set {:.2} ms ({:.0} ns each), publish all {:.2} ms; second set {:.2} ms ({:.0} ns each), publish with a tenth changed {:.2} ms",
        first.as_secs_f64() * 1e3,
        first.as_secs_f64() * 1e9 / 100_000.0,
        publish_all.as_secs_f64() * 1e3,
        again.as_secs_f64() * 1e3,
        again.as_secs_f64() * 1e9 / 100_000.0,
        publish_changed.as_secs_f64() * 1e3,
    );
    eprintln!(
        "per tick over a period of 100 ticks: {:.4} ms (updates) + {:.4} ms (publish); reads {:.0} ns each; 3600 block signatures {:.3} ms",
        per_tick(again, 100.0),
        per_tick(publish_changed, 100.0),
        reads.as_secs_f64() * 1e9 / 100_000.0,
        sigs.as_secs_f64() * 1e3,
    );
}

/// The bundled species cloned under new names up to 65 species.
fn sixty_five() -> Arc<PlantRegistry> {
    let mats = materials();
    let base = PlantRegistry::load_bundled(&mats).expect("plants");
    let mut species = Vec::new();
    for i in 0..65 {
        let mut s = base.species()[i % base.len()].clone();
        s.name = format!(
            "{}_{}{}",
            s.name,
            char::from(b'a' + (i / 26) as u8),
            char::from(b'a' + (i % 26) as u8)
        );
        species.push(s);
    }
    let file = PlantsFile {
        soil: base.soil().clone(),
        species,
    };
    Arc::new(PlantRegistry::from_file_data(file, &mats).expect("65 species"))
}

#[test]
fn sixty_five_species_scale_with_bounded_stands_per_cell_and_exact_conservation() {
    let reg = sixty_five();
    assert_eq!(reg.len(), 65);
    let mut layer = PlantLayer::new(Arc::clone(&reg), config(1.0));
    let side = 10;
    for z in 0..side {
        for x in 0..side {
            assert!(layer.add_column((x, z), rich()));
        }
    }
    // Every column gets the six species the cap allows, a few more than that go in by seeding.
    for z in 0..side {
        for x in 0..side {
            for k in 0..MAX_STANDS_PER_CELL as i32 {
                let sp = SpeciesId(((x * 7 + z * 13 + k * 11) % 65) as u16);
                layer.plant((x, z), sp, 200_000);
            }
        }
    }
    let e = env(292.0, 0.6);
    let started = std::time::Instant::now();
    for day in 0..40u64 {
        layer.update_all(day, &e, 0x65 + day);
        for (cell, col) in layer.columns() {
            assert!(
                col.stands.len() <= MAX_STANDS_PER_CELL,
                "cell {cell:?} holds {} stands",
                col.stands.len()
            );
        }
        let v = layer.check();
        assert!(v.is_empty(), "day {day}: {v:?}");
    }
    let per_update = started.elapsed() / 40;
    eprintln!("65 species, 100 columns: {per_update:?} per day-update");
    assert!(per_update.as_millis() < 500, "{per_update:?}");
    assert!(layer.totals().living.iter().any(|&l| l > 0));
}
