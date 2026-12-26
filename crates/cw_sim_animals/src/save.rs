//! The animals as a save file (`animals_state.ron` in a world directory): every living animal
//! with its needs and what it is about to do, the books, and the mail between the animals and the
//! plants (bites asked for, manure not yet in the soil), so that the books of both still close
//! after a reload. Species are named, so a save survives new species and a change of their order.
//!
//! An animal has no velocity of its own: every tick derives the step from its state, heading and
//! goal, which are all here.

use crate::agent::{Animal, AnimalId, BehaviorState};
use crate::ledger::{AnimalLedger, AnimalStats, ELEMENTS};
use crate::subsystem::{Animals, Requests};
use cw_sim::ForageCell;
use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Version of the format this build writes.
const VERSION: u32 = 1;

/// Why a save of the animals cannot be used.
#[derive(Debug, Error)]
pub enum AnimalsSaveError {
    /// The text is not a save, or the save cannot be written as text.
    #[error("animals save: {0}")]
    Format(String),
    /// Written by another version of the game.
    #[error("animals save of version {found}; this build reads {VERSION}")]
    Version {
        /// The version of the file.
        found: u32,
    },
    /// The save names a species the data does not have.
    #[error("animals save: unknown species `{0}`")]
    UnknownSpecies(String),
    /// The save contradicts itself.
    #[error("animals save: {0}")]
    Inconsistent(String),
}

/// One animal of a save (the fields of [`Animal`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct AnimalSave {
    id: u64,
    species: String,
    pos_m: DVec3,
    yaw_rad: f32,
    walk_phase: f32,
    age_days: f64,
    energy_frac: f32,
    hydration_frac: f32,
    repro_cooldown_days: f32,
    state: BehaviorState,
    elements_ug: [u64; ELEMENTS],
    goal_m: Option<DVec2>,
    food_memory_m: Option<DVec2>,
    water_memory_m: Option<DVec2>,
    target: Option<u64>,
    chase_s: f32,
    rest_s: f32,
    grounded: bool,
}

/// The saved animals (see [`Animals::to_save`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnimalsSave {
    version: u32,
    game_days: f64,
    next_id: u64,
    ledger: AnimalLedger,
    stats: AnimalStats,
    /// Bites asked of the plants and not answered: per cell the animals and milligrams.
    bites: Vec<(ForageCell, Vec<(u64, u64)>)>,
    /// Manure and carcasses the plants have not taken, micrograms per cell.
    deposits: Vec<(ForageCell, [u64; ELEMENTS])>,
    /// Sorted by id.
    animals: Vec<AnimalSave>,
}

impl AnimalsSave {
    /// The save as RON text.
    pub fn to_ron(&self) -> Result<String, AnimalsSaveError> {
        let pretty = ron::ser::PrettyConfig::new().depth_limit(2);
        ron::ser::to_string_pretty(self, pretty)
            .map_err(|e| AnimalsSaveError::Format(e.to_string()))
    }

    /// Parses RON text.
    pub fn from_ron(text: &str) -> Result<Self, AnimalsSaveError> {
        let save: Self =
            ron::from_str(text).map_err(|e| AnimalsSaveError::Format(e.to_string()))?;
        if save.version != VERSION {
            return Err(AnimalsSaveError::Version {
                found: save.version,
            });
        }
        Ok(save)
    }

    /// Animals in the save.
    pub fn animal_count(&self) -> usize {
        self.animals.len()
    }
}

/// Whether the numbers of an animal are ones it can live with.
fn is_sound(a: &Animal) -> bool {
    let share = |v: f32| (0.0..=1.0).contains(&v);
    let point = |p: Option<DVec2>| p.is_none_or(DVec2::is_finite);
    a.pos_m.is_finite()
        && a.age_days.is_finite()
        && share(a.energy_frac)
        && share(a.hydration_frac)
        && [
            a.yaw_rad,
            a.walk_phase,
            a.repro_cooldown_days,
            a.chase_s,
            a.rest_s,
        ]
        .iter()
        .all(|v| v.is_finite())
        && [a.goal_m, a.food_memory_m, a.water_memory_m]
            .into_iter()
            .all(point)
}

impl Animals {
    /// The animals as a save (between two ticks).
    pub fn to_save(&self) -> AnimalsSave {
        let animals = self.animals().iter().map(|a| AnimalSave {
            id: a.id.0,
            species: self.species[a.species.index()].spec.name.clone(),
            pos_m: a.pos_m,
            yaw_rad: a.yaw_rad,
            walk_phase: a.walk_phase,
            age_days: a.age_days,
            energy_frac: a.energy_frac,
            hydration_frac: a.hydration_frac,
            repro_cooldown_days: a.repro_cooldown_days,
            state: a.state,
            elements_ug: a.elements_ug,
            goal_m: a.goal_m,
            food_memory_m: a.food_memory_m,
            water_memory_m: a.water_memory_m,
            target: a.target.map(|t| t.0),
            chase_s: a.chase_s,
            rest_s: a.rest_s,
            grounded: a.grounded,
        });
        let bites = self.pending_prev.iter();
        AnimalsSave {
            version: VERSION,
            game_days: self.game_days,
            next_id: self.next_id,
            ledger: self.ledger,
            stats: self.stats,
            bites: bites
                .map(|(&cell, asked)| (cell, asked.iter().map(|&(id, mg)| (id.0, mg)).collect()))
                .collect(),
            deposits: self.forage.pending_deposits(),
            animals: animals.collect(),
        }
    }

    /// Replaces the animals with those of `save` (before the simulation starts), posts their mail
    /// to the plants again and publishes them. On an error nothing has changed.
    pub fn restore(&mut self, save: &AnimalsSave) -> Result<(), AnimalsSaveError> {
        let bad = |what: String| Err(AnimalsSaveError::Inconsistent(what));
        let mut agents = Vec::with_capacity(save.animals.len());
        for s in &save.animals {
            let Some(species) = self.species.iter().position(|i| i.spec.name == s.species) else {
                return Err(AnimalsSaveError::UnknownSpecies(s.species.clone()));
            };
            let animal = Animal {
                yaw_rad: s.yaw_rad,
                walk_phase: s.walk_phase,
                energy_frac: s.energy_frac,
                hydration_frac: s.hydration_frac,
                repro_cooldown_days: s.repro_cooldown_days,
                state: s.state,
                goal_m: s.goal_m,
                food_memory_m: s.food_memory_m,
                water_memory_m: s.water_memory_m,
                target: s.target.map(AnimalId),
                chase_s: s.chase_s,
                rest_s: s.rest_s,
                grounded: s.grounded,
                ..Animal::new(
                    AnimalId(s.id),
                    cw_data::AnimalId(species as u16),
                    s.pos_m,
                    s.age_days,
                    s.elements_ug,
                )
            };
            if !is_sound(&animal) {
                return bad(format!("animal {} holds impossible numbers", s.id));
            }
            agents.push(animal);
        }
        if !agents.windows(2).all(|w| w[0].id < w[1].id)
            || agents.last().is_some_and(|a| a.id.0 >= save.next_id)
        {
            return bad("the ids are out of order".to_owned());
        }
        let mut living_ug = [0u128; ELEMENTS];
        for a in &agents {
            for e in 0..ELEMENTS {
                living_ug[e] += u128::from(a.elements_ug[e]);
            }
        }
        if let Some(first) = save.ledger.check(&living_ug).into_iter().next() {
            return bad(first);
        }
        self.agents = agents;
        self.births.clear();
        self.next_id = save.next_id;
        self.ledger = save.ledger;
        self.stats = save.stats;
        self.game_days = save.game_days;
        self.pending_now = Requests::new();
        self.pending_prev = Requests::new();
        for (cell, asked) in &save.bites {
            for &(id, mg) in asked {
                self.forage.request_graze(*cell, mg);
                let of_cell = self.pending_prev.entry(*cell).or_default();
                of_cell.push((AnimalId(id), mg));
            }
        }
        for &(cell, ug) in &save.deposits {
            self.forage.deposit_organic(cell, ug);
        }
        self.publish_initial();
        Ok(())
    }
}
