//! The thread-safe handle of the animals: a snapshot for the renderer and the Lab, and the
//! commands the Lab and the demos send.

use crate::agent::{AnimalId, AnimalSpeciesId, BehaviorState};
use crate::ledger::{AnimalLedger, AnimalStats, ELEMENTS};
use glam::DVec3;
use std::sync::{Arc, Mutex, MutexGuard};

/// What the renderer needs to draw one animal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnimalView {
    /// Identity.
    pub id: AnimalId,
    /// Species.
    pub species: AnimalSpeciesId,
    /// Position of the feet, m.
    pub pos_m: DVec3,
    /// Heading about +Y: it faces `(sin yaw, 0, cos yaw)`.
    pub yaw_rad: f32,
    /// Phase of the walking cycle, 0 to 2 pi.
    pub walk_phase: f32,
    /// What it is doing.
    pub state: BehaviorState,
    /// Body mass, kg.
    pub mass_kg: f32,
    /// Energy reserve, 0 to 1.
    pub energy_frac: f32,
}

/// Animals of one species.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpeciesCount {
    /// Stable name.
    pub name: String,
    /// Name shown to the player.
    pub display_name: String,
    /// Living animals.
    pub count: u32,
    /// Their mass together, kg.
    pub biomass_kg: f64,
}

/// What the animals published at the end of the last tick.
#[derive(Clone, Debug, Default)]
pub struct AnimalsSnapshot {
    /// The tick.
    pub tick: u64,
    /// Game days the animals have lived through.
    pub game_days: f64,
    /// Every living animal, sorted by id.
    pub animals: Vec<AnimalView>,
    /// Counts per species, in the order of the data.
    pub species: Vec<SpeciesCount>,
    /// The element books.
    pub ledger: AnimalLedger,
    /// Elements held by the living animals, micrograms.
    pub living_ug: [u128; ELEMENTS],
    /// Whether the books match the animals exactly.
    pub ledger_ok: bool,
    /// Counters.
    pub stats: AnimalStats,
}

/// What happens to the elements of an animal that is removed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CullMode {
    /// The body goes to the soil.
    Soil,
    /// The player takes it out of the world (booked as harvested).
    Harvest,
}

/// A request for the next tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Command {
    Spawn {
        species: AnimalSpeciesId,
        pos_m: DVec3,
        age_days: f64,
    },
    CullSpecies(AnimalSpeciesId, CullMode),
    Cull(AnimalId, CullMode),
}

#[derive(Default)]
pub(crate) struct Shared {
    pub snapshot: Arc<AnimalsSnapshot>,
    pub commands: Vec<Command>,
}

pub(crate) fn lock(shared: &Mutex<Shared>) -> MutexGuard<'_, Shared> {
    shared
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Thread-safe handle to the animals. Cheap to clone.
#[derive(Clone)]
pub struct AnimalsHandle {
    shared: Arc<Mutex<Shared>>,
}

impl AnimalsHandle {
    pub(crate) fn new(shared: Arc<Mutex<Shared>>) -> Self {
        Self { shared }
    }

    /// The state after the last tick.
    pub fn snapshot(&self) -> Arc<AnimalsSnapshot> {
        Arc::clone(&lock(&self.shared).snapshot)
    }

    /// Spawns an animal of `age_days` at the next tick, on the ground below or above `pos_m`.
    /// Its elements are booked as spawned.
    pub fn spawn(&self, species: AnimalSpeciesId, pos_m: DVec3, age_days: f64) {
        lock(&self.shared).commands.push(Command::Spawn {
            species,
            pos_m,
            age_days,
        });
    }

    /// Removes every animal of `species` at the next tick.
    pub fn cull_species(&self, species: AnimalSpeciesId, mode: CullMode) {
        lock(&self.shared)
            .commands
            .push(Command::CullSpecies(species, mode));
    }

    /// Removes one animal at the next tick.
    pub fn cull(&self, id: AnimalId, mode: CullMode) {
        lock(&self.shared).commands.push(Command::Cull(id, mode));
    }
}
