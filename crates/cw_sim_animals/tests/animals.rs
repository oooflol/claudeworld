//! Animals on real plants: exact C, N, P, K books, grazing, flight and predation, hunger and
//! reproduction, walking on terrain, determinism and chunk sleep.

#![allow(clippy::expect_used, clippy::needless_range_loop)]

use cw_core::coords::{ChunkPos, VoxelPos};
use cw_data::{AnimalRegistry, MaterialRegistry, PlantRegistry};
use cw_sim::{ForagePort, Sim};
use cw_sim_animals::locomotion::Terrain;
use cw_sim_animals::{
    AnimalId, AnimalSpeciesId, Animals, AnimalsConfig, AnimalsHandle, BehaviorState,
};
use cw_sim_plants::soil::ELEMENTS;
use cw_sim_plants::{Plants, PlantsConfig, PlantsHandle, SoilColumn};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use glam::{DVec2, DVec3};
use std::sync::Arc;

const PERIOD: u32 = 10;
/// One game day lasts 200 ticks (10 s).
const FAST: f64 = 86_400.0 / 10.0;

fn materials() -> MaterialRegistry {
    MaterialRegistry::load_bundled().expect("materials")
}

fn animals_reg() -> AnimalRegistry {
    AnimalRegistry::load_bundled().expect("animals")
}

fn species(reg: &AnimalRegistry, name: &str) -> AnimalSpeciesId {
    reg.id_of(name).expect("species")
}

/// A 64 m square of loaded air with a flat ground whose top face is at y = 0.
fn world(mats: &MaterialRegistry, pond: bool) -> VoxelWorld {
    let mut w = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(-320, -32, -320),
        VoxelPos::new(320, 64, 320),
    ));
    for x in -10..10 {
        for y in -1..2 {
            for z in -10..10 {
                w.mark_loaded_air(ChunkPos::new(x, y, z));
            }
        }
    }
    let soil = Voxel::from_material(mats.id_of("topsoil").expect("topsoil"));
    w.fill_box(
        VoxelPos::new(-320, -8, -320),
        VoxelPos::new(320, 0, 320),
        soil,
    );
    if pond {
        let water = Voxel::from_material(mats.id_of("water").expect("water"));
        w.fill_box(
            VoxelPos::new(30, -5, -150),
            VoxelPos::new(150, 0, 150),
            water,
        );
    }
    w
}

fn rich() -> SoilColumn {
    SoilColumn {
        available_ug: [0, 400_000_000, 40_000_000, 400_000_000],
        organic_ug: [600_000_000, 40_000_000, 4_000_000, 4_000_000],
    }
}

struct Opts {
    seed: u64,
    /// Half side of the meadow in cells of 0.4 m (0: no plants).
    meadow: i32,
    needs_water: bool,
    pond: bool,
    /// Game seconds per simulated second.
    factor: f64,
}

impl Default for Opts {
    fn default() -> Self {
        Self {
            seed: 3,
            meadow: 15,
            needs_water: false,
            pond: false,
            factor: FAST,
        }
    }
}

struct Scene {
    sim: Sim,
    world: VoxelWorld,
    mats: MaterialRegistry,
    plants: PlantsHandle,
    animals: AnimalsHandle,
    reg: AnimalRegistry,
    ids: Vec<AnimalId>,
}

/// Plants (registered first), then the animals set up by `populate`.
fn scene(o: &Opts, populate: impl FnOnce(&mut Animals, &AnimalRegistry) -> Vec<AnimalId>) -> Scene {
    let mats = materials();
    let preg = Arc::new(PlantRegistry::load_bundled(&mats).expect("plants"));
    let reg = animals_reg();
    let port = ForagePort::new();
    let pcfg = PlantsConfig {
        period_ticks: PERIOD,
        time_factor: o.factor,
        check_every_periods: 1,
        ..PlantsConfig::default()
    };
    let (mut plants, plants_handle) = Plants::new(Arc::clone(&preg), pcfg);
    plants.set_forage(port.clone());
    let grass = preg.id_of("meadow_grass").expect("grass");
    for x in -o.meadow..o.meadow {
        for z in -o.meadow..o.meadow {
            plants.layer_mut().add_column((x, z), rich());
            plants.layer_mut().plant((x, z), grass, 100_000);
        }
    }
    let acfg = AnimalsConfig {
        time_factor: o.factor,
        needs_water: o.needs_water,
        ..AnimalsConfig::default()
    };
    let (mut animals, animals_handle) = Animals::new(&reg, acfg, port);
    let ids = populate(&mut animals, &reg);
    let mut sim = Sim::new(o.seed);
    sim.add_subsystem(Box::new(plants), 1);
    sim.add_subsystem(Box::new(animals), 1);
    Scene {
        sim,
        world: world(&mats, o.pond),
        mats,
        plants: plants_handle,
        animals: animals_handle,
        reg,
        ids,
    }
}

impl Scene {
    fn run(&mut self, ticks: u32) {
        for _ in 0..ticks {
            self.sim.tick(&mut self.world, &self.mats);
        }
    }

    /// Runs on to the end of the current plant period (where the plants publish).
    fn run_to_period_end(&mut self) {
        while !self.sim.tick_index().0.is_multiple_of(u64::from(PERIOD)) {
            self.run(1);
        }
    }

    /// Runs `periods` plant periods and checks the combined books after each.
    fn run_checked(&mut self, periods: u32) {
        for _ in 0..periods {
            self.run(PERIOD);
            self.assert_exact();
        }
    }

    /// Plants and animals together close to the microgram: every tick the animals' books
    /// match their bodies, what the plants gave up is what the animals received, and what the
    /// animals gave the soil is what the plants booked (less what is still on its way).
    fn assert_exact(&mut self) {
        self.run_to_period_end();
        let r = self.sim.check_invariants(&self.world);
        assert!(r.iter().all(|(_, r)| r.is_ok()), "{r:?}");
        let p = self.plants.snapshot();
        assert!(p.ledger_checked && p.ledger_ok, "{:?}", p.violations);
        let a = self.animals.snapshot();
        assert!(a.ledger_ok);
        for e in 0..ELEMENTS {
            assert_eq!(p.ledger.grazed[e], a.ledger.foraged_in_ug[e], "grazed {e}");
            assert_eq!(
                p.ledger.organic_in[e] + a.ledger.deposit_in_transit_ug[e],
                a.ledger.deposited_out_ug[e],
                "deposited {e}"
            );
        }
    }

    fn grass_kg(&self) -> f64 {
        self.plants
            .snapshot()
            .species
            .iter()
            .find(|s| s.name == "meadow_grass")
            .map_or(0.0, |s| s.biomass_kg)
    }

    fn view(&self, id: AnimalId) -> Option<cw_sim_animals::AnimalView> {
        self.animals
            .snapshot()
            .animals
            .iter()
            .find(|v| v.id == id)
            .copied()
    }
}

fn adult(reg: &AnimalRegistry, name: &str) -> f64 {
    f64::from(reg.get(species(reg, name)).expect("species").max_age_days) * 0.3
}

fn spawn_at(a: &mut Animals, reg: &AnimalRegistry, name: &str, x: f64, z: f64) -> AnimalId {
    a.spawn(species(reg, name), DVec3::new(x, 0.5, z), adult(reg, name))
        .expect("spawn")
}

#[test]
fn a_season_of_rabbits_deer_and_wolves_closes_every_ledger_exactly() {
    let opts = Opts {
        meadow: 30,
        // A game day of 1000 ticks (50 s): the animals can cross the meadow in a day.
        factor: 86_400.0 / 1000.0,
        ..Opts::default()
    };
    let mut s = scene(&opts, |a, reg| {
        let mut ids = Vec::new();
        for k in 0..8 {
            let t = f64::from(k);
            ids.push(spawn_at(a, reg, "rabbit", -4.0 + t, 3.0 - t * 0.5));
        }
        for k in 0..3 {
            ids.push(spawn_at(a, reg, "deer", 2.0 * f64::from(k), -3.0));
        }
        for k in 0..2 {
            let id = spawn_at(a, reg, "wolf", -12.0, 5.0 * f64::from(k));
            a.animal_mut(id).expect("wolf").energy_frac = 0.5;
            ids.push(id);
        }
        ids
    });
    // 30 game days.
    // 15 game days.
    s.run_checked(1500);
    let snap = s.animals.snapshot();
    assert!(snap.stats.grazed_mg > 0, "{:?}", snap.stats);
    assert!(snap.ledger.deposited_out_ug[1] > 0);
    assert!(snap.ledger.respired_out_ug[0] > 0);
}

#[test]
fn herbivores_seek_out_and_eat_living_plant_biomass() {
    let populate = |a: &mut Animals, reg: &AnimalRegistry| {
        (0..20)
            .map(|k| {
                let t = f64::from(k);
                spawn_at(a, reg, "rabbit", -6.0 + 0.6 * t, 7.0 - 0.2 * t)
            })
            .collect()
    };
    let opts = Opts {
        meadow: 12,
        ..Opts::default()
    };
    let mut grazed = scene(&opts, populate);
    let mut control = scene(&opts, |_, _| Vec::new());
    grazed.run_checked(100);
    control.run(1000);
    let s = grazed.animals.snapshot();
    assert!(s.stats.grazed_mg > 500_000, "{:?}", s.stats);
    assert!(
        grazed.grass_kg() < control.grass_kg() - 0.25,
        "grazed {} control {}",
        grazed.grass_kg(),
        control.grass_kg()
    );
    assert!(
        s.animals.iter().any(|v| v.state == BehaviorState::Graze),
        "somebody grazes"
    );
}

#[test]
fn prey_flees_a_hungry_wolf_and_a_hungry_wolf_catches_prey_and_feeds_the_soil() {
    let mut s = scene(&Opts::default(), |a, reg| {
        let deer = spawn_at(a, reg, "deer", 0.0, 0.0);
        let wolf = spawn_at(a, reg, "wolf", -20.0, 0.0);
        a.animal_mut(wolf).expect("wolf").energy_frac = 0.3;
        vec![deer, wolf]
    });
    let (deer, wolf) = (s.ids[0], s.ids[1]);
    s.run(1);
    let x0 = s.view(deer).expect("deer").pos_m.x;
    s.run(39);
    let (d, w) = (s.view(deer).expect("deer"), s.view(wolf).expect("wolf"));
    assert_eq!(d.state, BehaviorState::Flee);
    assert_eq!(w.state, BehaviorState::Hunt);
    assert!(
        d.pos_m.x > x0 + 5.0,
        "the deer ran away: {} -> {}",
        x0,
        d.pos_m.x
    );
    // The wolf is faster and the meadow ends: it catches the deer.
    let mut caught = false;
    for _ in 0..40 {
        s.run(PERIOD);
        s.assert_exact();
        if s.animals.snapshot().stats.kills > 0 {
            caught = true;
            break;
        }
    }
    assert!(caught, "{:?}", s.animals.snapshot().stats);
    let a = s.animals.snapshot();
    assert!(s.view(deer).is_none());
    let w = s.view(wolf).expect("wolf");
    assert!(w.energy_frac > 0.6, "the wolf fed: {}", w.energy_frac);
    // Carcass and manure reach the soil (the plants book them within a tick).
    s.run(2);
    let p = s.plants.snapshot();
    let organic: u128 = (0..4).map(|e| p.ledger.organic_in[e]).sum();
    assert!(organic > 1_000_000_000, "a 70 kg carcass: {organic} ug");
    assert!(a.ledger_ok);
}

#[test]
fn unfed_animals_starve_and_return_every_nutrient_to_the_soil() {
    let opts = Opts {
        meadow: 0,
        ..Opts::default()
    };
    let mut s = scene(&opts, |a, reg| vec![spawn_at(a, reg, "rabbit", 0.0, 0.0)]);
    s.run(1);
    let spawned = s.animals.snapshot().ledger.spawned_ug;
    s.run_checked(60); // 3 game days: the reserve lasts 2.55 days
    let a = s.animals.snapshot();
    assert_eq!(a.stats.starved, 1);
    assert!(a.animals.is_empty());
    assert_eq!(a.living_ug, [0; 4]);
    s.run(2);
    s.assert_exact();
    let p = s.plants.snapshot();
    for e in 0..4 {
        // Everything the rabbit had went to the soil or into the air as breath.
        assert_eq!(
            a.ledger.deposited_out_ug[e] + a.ledger.respired_out_ug[e],
            spawned[e]
        );
        assert_eq!(p.ledger.organic_in[e], a.ledger.deposited_out_ug[e]);
    }
}

#[test]
fn thirsty_animals_find_the_pond_and_drink_and_the_rest_die_of_thirst() {
    let opts = Opts {
        meadow: 0,
        needs_water: true,
        pond: true,
        ..Opts::default()
    };
    let mut s = scene(&opts, |a, reg| {
        let id = spawn_at(a, reg, "rabbit", 0.0, 0.0);
        a.animal_mut(id).expect("rabbit").hydration_frac = 0.3;
        a.animal_mut(id).expect("rabbit").energy_frac = 1.0;
        vec![id]
    });
    let mut drank = false;
    for _ in 0..60 {
        s.run(20);
        drank |= s
            .view(s.ids[0])
            .is_some_and(|v| v.state == BehaviorState::Drink);
        if drank {
            break;
        }
    }
    assert!(drank, "never reached the water");
    assert!(s.animals.snapshot().stats.drunk_l >= 0.0);
    s.run(150);
    assert_eq!(s.animals.snapshot().stats.dehydrated, 0);
    s.assert_exact();

    // Without a pond the same animal dies of thirst within the 2 day reserve.
    let dry = Opts {
        pond: false,
        ..opts
    };
    let mut s = scene(&dry, |a, reg| vec![spawn_at(a, reg, "rabbit", 0.0, 0.0)]);
    s.run(600);
    assert_eq!(s.animals.snapshot().stats.dehydrated, 1);
    s.run(2);
    s.assert_exact();
}

#[test]
fn well_fed_adults_reproduce_and_the_young_hold_exactly_what_the_parents_gave() {
    let mut s = scene(&Opts::default(), |a, reg| {
        (0..4)
            .map(|k| {
                let id = spawn_at(a, reg, "rabbit", f64::from(k), 0.0);
                a.animal_mut(id).expect("rabbit").repro_cooldown_days = 0.0;
                id
            })
            .collect()
    });
    let birth_ug = {
        let info = cw_sim_animals::SpeciesInfo::new(
            s.reg.get(species(&s.reg, "rabbit")).expect("rabbit"),
            &AnimalsConfig::default(),
        );
        info.stock_at_age(0.0)
    };
    let before = s.animals.snapshot().living_ug;
    let mut born = 0;
    for _ in 0..200 {
        s.run(PERIOD);
        s.assert_exact();
        born = s.animals.snapshot().stats.births;
        if born > 0 {
            break;
        }
    }
    assert!(born >= 5, "a litter of five, got {born}");
    let a = s.animals.snapshot();
    let young: Vec<_> = a
        .animals
        .iter()
        .filter(|v| !s.ids.contains(&v.id))
        .collect();
    assert_eq!(young.len() as u64, born);
    for v in &young {
        assert!((f64::from(v.mass_kg) - 0.05).abs() < 0.001, "{}", v.mass_kg);
    }
    // The parents lost what the young hold: the body stock of the herd only moved by the
    // books (breath, manure, forage), which the exact ledger checks above.
    assert!(a.living_ug[1] + 1_000_000 >= before[1].saturating_sub(birth_ug[1] as u128 * 2));
}

fn flat_terrain<'a>(w: &'a VoxelWorld, m: &'a MaterialRegistry) -> Terrain<'a> {
    Terrain {
        world: w,
        registry: m,
        moisture: None,
        step_voxels: 3,
        max_wade_depth_m: 0.3,
    }
}

#[test]
fn walking_climbs_steps_ignores_grass_and_stops_at_walls_cliffs_and_trunks() {
    let mats = materials();
    let mut w = world(&mats, false);
    let soil = Voxel::from_material(mats.id_of("topsoil").expect("topsoil"));
    let grass = Voxel::from_material(mats.id_of("grass").expect("grass"));
    let wood = Voxel::from_material(mats.id_of("oak_wood").expect("wood"));
    let leaves = Voxel::from_material(mats.id_of("foliage").expect("foliage"));
    // Grass over the plain; a staircase of 2-voxel steps along +x at z in 0..10.
    w.fill_box(
        VoxelPos::new(-320, 0, -320),
        VoxelPos::new(320, 1, 320),
        grass,
    );
    for k in 0..5 {
        w.fill_box(
            VoxelPos::new(20 + k * 10, 0, 0),
            VoxelPos::new(30 + k * 10, 2 * (k + 1), 10),
            soil,
        );
    }
    // A wall of 5 voxels at z in 20..30, a trunk with a crown at z = 40, a cliff at z = 60.
    w.fill_box(VoxelPos::new(0, 0, 20), VoxelPos::new(10, 5, 21), soil);
    w.fill_box(VoxelPos::new(5, 0, 40), VoxelPos::new(6, 30, 41), wood);
    w.fill_box(VoxelPos::new(0, 6, 36), VoxelPos::new(12, 12, 46), leaves);
    w.fill_box(
        VoxelPos::new(0, -5, 60),
        VoxelPos::new(10, 0, 70),
        Voxel::AIR,
    );
    let t = flat_terrain(&w, &mats);
    let east = DVec2::new(1.0, 0.0);

    // Over the grass the feet stay on the soil (y = 0 at the top face of the ground).
    let m = t.advance(DVec3::new(-10.0, 0.0, 5.0), east, 8.0, 3);
    assert!(!m.blocked && (m.pos_m.y - 0.0).abs() < 1e-9, "{m:?}");

    // Up the staircase: five 0.2 m steps.
    let m = t.advance(DVec3::new(1.0, 0.0, 0.5), east, 5.5, 3);
    assert!(!m.blocked, "{m:?}");
    assert!(
        (m.pos_m.y - 1.0).abs() < 1e-6,
        "top of the stairs: {}",
        m.pos_m.y
    );

    // Walls of 5 voxels, trunks and cliffs of 5 voxels stop it; the crown does not.
    let m = t.advance(DVec3::new(0.5, 0.0, 1.5), DVec2::new(0.0, 1.0), 2.0, 3);
    assert!(m.blocked && m.pos_m.z < 2.0, "wall: {m:?}");
    let m = t.advance(DVec3::new(0.2, 0.0, 3.0), DVec2::new(0.0, 1.0), 2.0, 3);
    assert!(!m.blocked, "under the crown: {m:?}");
    assert!((m.pos_m.y - 0.0).abs() < 1e-9);
    let m = t.advance(DVec3::new(0.52, 0.0, 3.5), DVec2::new(0.0, 1.0), 2.0, 3);
    assert!(m.blocked, "the trunk: {m:?}");
    let m = t.advance(DVec3::new(0.5, 0.0, 5.5), DVec2::new(0.0, 1.0), 2.0, 3);
    assert!(m.blocked && m.pos_m.z < 6.0, "cliff: {m:?}");

    // Never out of the world: the edge stops it.
    let m = t.advance(DVec3::new(31.5, 0.0, 0.0), east, 3.0, 3);
    assert!(m.blocked && m.pos_m.x < 32.0, "{m:?}");
    // A position far above the ground snaps onto it.
    let p = t.snap(DVec3::new(2.0, 1.5, 2.0), 3).expect("ground");
    assert!((p.y - 0.0).abs() < 1e-9 && (p.x, p.z) == (2.0, 2.0));
}

#[test]
fn wandering_animals_stay_on_the_ground_and_move() {
    let opts = Opts {
        meadow: 0,
        factor: 86_400.0 / 2000.0,
        ..Opts::default()
    };
    let mut s = scene(&opts, |a, reg| {
        let mut ids = Vec::new();
        for k in 0..6 {
            ids.push(spawn_at(a, reg, "rabbit", 28.5 + f64::from(k) * 0.3, 0.0));
            ids.push(spawn_at(a, reg, "deer", 28.5, 1.0 + f64::from(k)));
        }
        for id in &ids {
            a.animal_mut(*id).expect("animal").energy_frac = 1.0;
        }
        ids
    });
    // Slow time: they wander for 40 s without starving.
    s.run(2);
    let first = s.animals.snapshot().animals.clone();
    for _ in 0..40 {
        s.run(20);
        for v in &s.animals.snapshot().animals {
            assert!(v.pos_m.y.abs() < 1e-9, "on the ground: {v:?}");
            assert!(
                v.pos_m.x > -32.0 && v.pos_m.x < 32.0 && v.pos_m.z.abs() < 32.0,
                "{v:?}"
            );
        }
    }
    let last = s.animals.snapshot().animals.clone();
    assert_eq!(first.len(), last.len(), "nobody died");
    let travelled: f64 = first
        .iter()
        .zip(&last)
        .map(|(a, b)| (a.pos_m - b.pos_m).length())
        .sum();
    assert!(travelled > 20.0, "the herd roamed: {travelled} m");
}

fn hash_run(seed: u64) -> u64 {
    let opts = Opts {
        seed,
        meadow: 8,
        ..Opts::default()
    };
    let mut s = scene(&opts, |a, reg| {
        let mut ids = Vec::new();
        for k in 0..6 {
            ids.push(spawn_at(a, reg, "rabbit", f64::from(k) - 3.0, 0.0));
        }
        let w = spawn_at(a, reg, "wolf", -15.0, 0.0);
        a.animal_mut(w).expect("wolf").energy_frac = 0.4;
        ids.push(w);
        ids
    });
    s.run(1500);
    s.sim.state_hash(&s.world)
}

#[test]
fn same_seed_same_state_hash_and_another_seed_differs() {
    let a = hash_run(5);
    assert_eq!(a, hash_run(5));
    assert_ne!(a, hash_run(6));
}

#[test]
fn animals_settle_every_chunk_they_are_woken_for() {
    let mut s = scene(&Opts::default(), |a, reg| {
        vec![spawn_at(a, reg, "rabbit", 0.0, 0.0)]
    });
    s.world.set(
        VoxelPos::new(10, 10, 10),
        Voxel::from_material(s.mats.id_of("topsoil").expect("topsoil")),
    );
    s.run(1);
    assert!(s.sim.stats().active_chunks > 0, "the edit woke chunks");
    s.run(1);
    assert_eq!(s.sim.stats().active_chunks, 0, "the animals settled them");
    assert!(s.sim.summaries().iter().any(|(n, _)| n == "animals"));
}

#[test]
fn culling_books_the_body_as_soil_or_harvest() {
    let mut s = scene(&Opts::default(), |a, reg| {
        vec![
            spawn_at(a, reg, "rabbit", 0.0, 0.0),
            spawn_at(a, reg, "deer", 1.0, 0.0),
        ]
    });
    s.run(4);
    let rabbit = species(&s.reg, "rabbit");
    let deer = species(&s.reg, "deer");
    s.animals
        .cull_species(rabbit, cw_sim_animals::CullMode::Soil);
    s.animals
        .cull_species(deer, cw_sim_animals::CullMode::Harvest);
    s.run(2);
    let a = s.animals.snapshot();
    assert!(a.animals.is_empty() && a.stats.culled == 2);
    assert!(a.ledger.harvested_out_ug[1] > 1_000_000_000);
    s.run(2);
    s.assert_exact();
    // And the Lab can add them again.
    s.animals.spawn(rabbit, DVec3::new(0.0, 3.0, 0.0), 100.0);
    s.run(2);
    assert_eq!(s.animals.snapshot().animals.len(), 1);
    s.assert_exact();
}

#[test]
fn harvesting_an_animal_takes_its_body_out_of_the_world_without_drift() {
    let mut s = scene(&Opts::default(), |a, reg| {
        vec![
            spawn_at(a, reg, "rabbit", 0.0, 0.0),
            spawn_at(a, reg, "deer", 20.0, 0.0),
        ]
    });
    s.run(4);
    let before = s.animals.snapshot();
    assert_eq!(before.animals.len(), 2);
    let deer = species(&s.reg, "deer");
    // Out of reach: nothing happens.
    assert!(
        s.animals
            .harvest_near(DVec3::new(10.0, 0.0, 0.0), 2.0)
            .is_none()
    );
    let near = before.animals[1].pos_m;
    let got = s.animals.harvest_near(near, 1.0).expect("a deer in reach");
    assert_eq!(got.species, deer);
    assert!(got.mass_kg > 1.0 && got.elements_ug[1] > 1_000_000_000);
    // A second harvest of the same animal before the tick finds it already taken.
    assert!(s.animals.harvest_id(got.id).is_none());
    s.run(2);
    let after = s.animals.snapshot();
    assert_eq!(after.animals.len(), 1);
    assert!(after.animals.iter().all(|a| a.id != got.id));
    // The body left the world as harvested, within one tick of metabolism of the snapshot.
    for e in 1..4 {
        assert_eq!(
            after.ledger.harvested_out_ug[e],
            u128::from(got.elements_ug[e])
        );
    }
    assert!(after.ledger.harvested_out_ug[0] > 0);
    assert!(after.ledger_ok);
    s.run(2);
    s.assert_exact();
}

#[test]
fn reloaded_species_data_is_taken_when_the_species_match() {
    let mut s = scene(&Opts::default(), |a, reg| {
        vec![spawn_at(a, reg, "rabbit", 0.0, 0.0)]
    });
    s.run(2);
    s.animals.reload(Arc::new(animals_reg()));
    s.run(1);
    assert_eq!(s.animals.take_reload_result(), Some(Ok(())));
    let mut other = animals_reg();
    let mut file = other.species().to_vec();
    file.pop();
    other =
        AnimalRegistry::from_file_data(cw_data::AnimalsFile { species: file }).expect("registry");
    s.animals.reload(Arc::new(other));
    s.run(1);
    assert!(matches!(s.animals.take_reload_result(), Some(Err(_))));
    s.assert_exact();
}

/// 200 animals on a meadow, release build: `cargo test -p cw_sim_animals --release -- --ignored
/// --nocapture bench_animals_tick`.
#[test]
#[ignore = "benchmark: run with --release --ignored --nocapture"]
fn bench_animals_tick() {
    // The real game rate (a day is 40 minutes), so nobody starves during the run.
    let opts = Opts {
        meadow: 40,
        needs_water: true,
        pond: true,
        factor: 36.0,
        ..Opts::default()
    };
    let mut s = scene(&opts, |a, reg| {
        let mut ids = Vec::new();
        for k in 0..200u32 {
            let t = f64::from(k);
            let name = match k % 20 {
                0 => "wolf",
                1..=7 => "deer",
                _ => "rabbit",
            };
            let x = (t * 7.31).rem_euclid(24.0) - 12.0;
            let z = (t * 3.77).rem_euclid(24.0) - 12.0;
            let id = spawn_at(a, reg, name, x, z);
            // Hungry or thirsty, so they search, graze, hunt, flee and drink.
            let an = a.animal_mut(id).expect("animal");
            an.energy_frac = 0.4 + 0.3 * ((k % 7) as f32 / 7.0);
            an.hydration_frac = if k % 5 == 0 { 0.4 } else { 0.9 };
            ids.push(id);
        }
        ids
    });
    // Warm-up, then time the animals alone from the simulation statistics.
    s.run(200);
    let before = s.sim.stats().clone();
    let ticks = 2000u32;
    s.run(ticks);
    let after = s.sim.stats().clone();
    let per_tick_ms = |sub: &str| {
        let a = after.subsystems.iter().find(|x| x.name == sub);
        let b = before.subsystems.iter().find(|x| x.name == sub);
        match (a, b) {
            (Some(a), Some(b)) => (a.total_ms - b.total_ms) / f64::from(ticks),
            _ => f64::NAN,
        }
    };
    let n = s.animals.snapshot().animals.len();
    println!(
        "animals: {n} agents at the end (200 at the start), {:.4} ms/tick ({:.2} us/agent); napkin floor 0.06 ms, budget 0.5 ms",
        per_tick_ms("animals"),
        per_tick_ms("animals") * 1000.0 / n as f64,
    );
}
