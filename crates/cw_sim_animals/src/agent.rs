//! One animal and the numbers derived from its species.

use crate::config::AnimalsConfig;
use crate::ledger::{ELEMENTS, N};
use cw_data::AnimalSpecies;
use glam::{DVec2, DVec3};

/// Index of a species in the `AnimalRegistry` (the species id of `cw_data`).
pub use cw_data::AnimalId as AnimalSpeciesId;

/// Stable identity of one animal; ids only grow, so the animals stay sorted by id.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AnimalId(pub u64);

/// What an animal is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum BehaviorState {
    /// Standing still.
    Idle,
    /// Roaming without a purpose.
    Wander,
    /// Walking to food.
    SeekFood,
    /// Eating plants where it stands.
    Graze,
    /// Chasing prey.
    Hunt,
    /// Running from a predator.
    Flee,
    /// Walking to water.
    SeekWater,
    /// Drinking.
    Drink,
    /// Crouched in shrub cover while a threat is about.
    Hide,
    /// Feeding at the edge of a shrub or sapling, head up.
    Browse,
}

impl BehaviorState {
    /// A stable number for hashing.
    pub fn code(self) -> u8 {
        self as u8
    }
}

/// Why an animal died.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeathCause {
    /// Energy ran out.
    Starvation,
    /// Water ran out.
    Dehydration,
    /// Reached the maximum age.
    OldAge,
    /// Eaten by a predator.
    Predation,
    /// Removed by the Lab or the player.
    Cull,
}

/// One animal agent.
#[derive(Clone, Debug)]
pub struct Animal {
    /// Identity.
    pub id: AnimalId,
    /// Species.
    pub species: AnimalSpeciesId,
    /// Position of the feet, m.
    pub pos_m: DVec3,
    /// Heading about +Y: it faces `(sin yaw, 0, cos yaw)`.
    pub yaw_rad: f32,
    /// Phase of the walking cycle, 0 to 2 pi, advancing with the distance walked.
    pub walk_phase: f32,
    /// Age in game days (f64: a tick adds far less than an f32 can resolve at old age).
    pub age_days: f64,
    /// Energy reserve, 0 (starves) to 1.
    pub energy_frac: f32,
    /// Water reserve, 0 (dies of thirst) to 1.
    pub hydration_frac: f32,
    /// Game days until it may reproduce again.
    pub repro_cooldown_days: f32,
    /// What it is doing.
    pub state: BehaviorState,
    /// Carbon, nitrogen, phosphorus and potassium of the body, micrograms.
    pub elements_ug: [u64; ELEMENTS],
    /// Where it is walking to (x, z), m.
    pub goal_m: Option<DVec2>,
    /// Where it last grazed (x, z), m: the first place it looks when food is out of sight.
    pub food_memory_m: Option<DVec2>,
    /// Where it last drank (x, z), m.
    pub water_memory_m: Option<DVec2>,
    /// The animal it hunts.
    pub target: Option<AnimalId>,
    /// Seconds of the current chase.
    pub chase_s: f32,
    /// Seconds before it hunts again.
    pub rest_s: f32,
    /// Whether the feet have been placed on the ground yet.
    pub grounded: bool,
    /// Set when it died this tick; it is removed at the end of the tick.
    pub died: Option<DeathCause>,
}

/// A species with the numbers derived from it once.
#[derive(Clone, Debug)]
pub struct SpeciesInfo {
    /// The data.
    pub spec: AnimalSpecies,
    /// Element mass fractions as f64 (C, N, P, K).
    pub frac: [f64; ELEMENTS],
    /// Digested share in parts per million.
    pub assim_ppm: u64,
    /// Age at which it is full grown, game days.
    pub maturity_days: f32,
    /// Whether it hunts.
    pub hunts: bool,
    /// Whether it grazes.
    pub grazes: bool,
    /// Voxels of free space it needs above the ground.
    pub clearance_voxels: i32,
}

impl SpeciesInfo {
    /// Derives the numbers of `spec`.
    pub fn new(spec: &AnimalSpecies, cfg: &AnimalsConfig) -> Self {
        use cw_data::Diet;
        let voxel = f64::from(cw_core::consts::VOXEL_SIZE_M);
        Self {
            frac: [spec.c_frac, spec.n_frac, spec.p_frac, spec.k_frac].map(f64::from),
            assim_ppm: (f64::from(spec.assimilation_efficiency) * 1.0e6).round() as u64,
            maturity_days: spec.max_age_days * cfg.maturity_frac_of_lifespan,
            hunts: matches!(spec.diet, Diet::Predator | Diet::Omnivore),
            grazes: matches!(spec.diet, Diet::Herbivore | Diet::Omnivore),
            clearance_voxels: ((f64::from(spec.body.height_m) / voxel).ceil() as i32).clamp(1, 6),
            spec: spec.clone(),
        }
    }

    /// Body mass at `age_days`: linear growth from birth to full-grown mass at maturity, kg.
    pub fn mass_at_age_kg(&self, age_days: f64) -> f64 {
        let t = (age_days / f64::from(self.maturity_days)).clamp(0.0, 1.0);
        let (b, a) = (
            f64::from(self.spec.birth_mass_kg),
            f64::from(self.spec.adult_mass_kg),
        );
        b + (a - b) * t
    }

    /// The element stock of a body of that age, micrograms.
    pub fn stock_at_age(&self, age_days: f64) -> [u64; ELEMENTS] {
        let m = self.mass_at_age_kg(age_days) * 1.0e9;
        self.frac.map(|f| (m * f).round() as u64)
    }

    /// Metabolic scale of a body of that age, `(mass / adult mass)^0.75` (Kleiber).
    pub fn scale_at_age(&self, age_days: f64) -> f64 {
        (self.mass_at_age_kg(age_days) / f64::from(self.spec.adult_mass_kg)).powf(0.75)
    }
}

impl Animal {
    /// Body mass in kg, from the nitrogen the body holds.
    pub fn mass_kg(&self, info: &SpeciesInfo) -> f64 {
        self.elements_ug[N] as f64 / (info.frac[N] * 1.0e9)
    }

    /// The forage cell under the feet.
    pub fn cell(&self) -> (i32, i32) {
        cell_of(self.pos_m.x, self.pos_m.z)
    }
}

/// The forage cell (hydro column) of a position in metres.
pub fn cell_of(x_m: f64, z_m: f64) -> (i32, i32) {
    (
        (x_m / crate::config::FORAGE_CELL_M).floor() as i32,
        (z_m / crate::config::FORAGE_CELL_M).floor() as i32,
    )
}

impl Animal {
    /// A new animal of `age_days` holding `elements_ug`, resting, fed and watered. Its feet are
    /// placed on the ground at its first tick.
    pub fn new(
        id: AnimalId,
        species: AnimalSpeciesId,
        pos_m: DVec3,
        age_days: f64,
        elements_ug: [u64; ELEMENTS],
    ) -> Self {
        Self {
            id,
            species,
            pos_m,
            yaw_rad: 0.0,
            walk_phase: 0.0,
            age_days,
            energy_frac: 0.85,
            hydration_frac: 0.85,
            repro_cooldown_days: 0.0,
            state: BehaviorState::Idle,
            elements_ug,
            goal_m: None,
            food_memory_m: Some(DVec2::new(pos_m.x, pos_m.z)),
            water_memory_m: None,
            target: None,
            chase_s: 0.0,
            rest_s: 0.0,
            grounded: false,
            died: None,
        }
    }
}
