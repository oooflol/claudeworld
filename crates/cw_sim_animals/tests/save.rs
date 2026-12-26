//! Animals and plants as saves: exact round trip, and books that still close after a reload.

#![allow(clippy::expect_used, clippy::needless_range_loop)]

use cw_sim::{ForagePort, Subsystem};
use cw_sim_animals::{Animals, AnimalsConfig, AnimalsHandle, AnimalsSave, AnimalsSaveError};
use cw_sim_plants::PlantsSave;

mod common;
use common::*;

fn opts() -> Opts {
    Opts {
        meadow: 20,
        factor: 86_400.0 / 1000.0,
        ..Opts::default()
    }
}

/// A meadow with grazers and a hunter that has run for a while, and one more tick that saves.
fn saved() -> (Scene, PlantsSave, AnimalsSave) {
    let mut s = scene(&opts(), |a, reg| {
        let mut ids = Vec::new();
        for k in 0..10 {
            ids.push(spawn_at(a, reg, "rabbit", f64::from(k) - 5.0, 2.0));
        }
        ids.push(spawn_at(a, reg, "deer", 3.0, -4.0));
        let wolf = spawn_at(a, reg, "wolf", -9.0, 5.0);
        a.animal_mut(wolf).expect("wolf").energy_frac = 0.4;
        ids.push(wolf);
        for &id in &ids[..11] {
            a.animal_mut(id).expect("grazer").energy_frac = 0.3;
        }
        ids
    });
    s.run_checked(10);
    // Stop where something is on its way in both directions.
    for _ in 0..2000 {
        s.plants.request_save();
        s.animals.request_save();
        s.run(1);
        let plants = s.plants.take_save().expect("plants");
        let animals = s.animals.take_save().expect("animals");
        assert!(s.plants.take_save().is_none(), "taken once");
        let text = animals.to_ron().expect("text");
        if !text.contains("bites: []") && !text.contains("deposits: []") {
            return (s, plants, animals);
        }
    }
    panic!("nothing was ever on its way");
}

fn empty() -> (Animals, AnimalsHandle, ForagePort) {
    let port = ForagePort::new();
    let cfg = AnimalsConfig {
        time_factor: opts().factor,
        needs_water: false,
        ..AnimalsConfig::default()
    };
    let (animals, handle) = Animals::new(&animals_reg(), cfg, port.clone());
    (animals, handle, port)
}

#[test]
fn reloaded_animals_are_the_same_animals() {
    let (scene, _, save) = saved();
    let text = save.to_ron().expect("text");
    let read = AnimalsSave::from_ron(&text).expect("save");
    assert_eq!(read, save, "every number survives the text");
    let (mut animals, handle, port) = empty();
    animals.restore(&read).expect("restore");
    assert_eq!(animals.to_save(), save);
    let (old, new) = (scene.animals.snapshot(), handle.snapshot());
    assert!(new.animals.len() > 5);
    assert_eq!(old.animals, new.animals);
    assert_eq!(old.species, new.species);
    assert_eq!((old.ledger, old.stats), (new.ledger, new.stats));
    assert_eq!(old.game_days, new.game_days);
    assert!(new.ledger_ok);
    // What was on its way is on its way again.
    let sum = |e: usize| -> u128 {
        let on_its_way = port.pending_deposits();
        on_its_way.iter().map(|(_, ug)| u128::from(ug[e])).sum()
    };
    assert_eq!(std::array::from_fn(sum), old.ledger.deposit_in_transit_ug);
    assert!(!port.take_graze_requests().is_empty());
}

#[test]
fn the_books_of_plants_and_animals_close_after_a_reload() {
    let (_, plants, animals) = saved();
    let mut s = scene_from(&opts(), |p, a| {
        p.restore(&plants).expect("plants");
        a.restore(&animals).expect("animals");
    });
    let alive = s.animals.snapshot().animals.len();
    assert_eq!(alive, animals.animal_count());
    s.run_checked(100);
    let after = s.animals.snapshot();
    assert!(after.stats.grazed_mg > 0 && !after.animals.is_empty());
}

#[test]
fn a_broken_save_is_refused_and_changes_nothing() {
    let (_, _, save) = saved();
    let text = save.to_ron().expect("text");
    assert!(matches!(
        AnimalsSave::from_ron(&text[..text.len() / 2]),
        Err(AnimalsSaveError::Format(_))
    ));
    let newer = text.replacen("version: 1", "version: 2", 1);
    assert!(matches!(
        AnimalsSave::from_ron(&newer),
        Err(AnimalsSaveError::Version { found: 2 })
    ));
    let (mut animals, _, _) = empty();
    let id = animals_reg();
    spawn_at(&mut animals, &id, "deer", 0.0, 0.0);
    let before = animals.state_hash();
    let strange = text.replacen("\"deer\"", "\"unicorn\"", 1);
    let strange = AnimalsSave::from_ron(&strange).expect("save");
    assert!(matches!(
        animals.restore(&strange),
        Err(AnimalsSaveError::UnknownSpecies(_))
    ));
    // The books say more than the animals hold.
    let at = text.find("spawned_ug: (").expect("ledger") + "spawned_ug: (".len();
    let forged = format!("{}1{}", &text[..at], &text[at..]);
    let forged = AnimalsSave::from_ron(&forged).expect("save");
    assert!(matches!(
        animals.restore(&forged),
        Err(AnimalsSaveError::Inconsistent(_))
    ));
    assert_eq!(animals.state_hash(), before);
}
