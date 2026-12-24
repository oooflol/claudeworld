//! Animals (PLAN section 5; M7b task B): needs-driven agents in the simulated window that
//! graze, hunt, drink, flee, reproduce and die, with exact integer C, N, P and K books.
//!
//! - [`Animals`] is the `cw_sim::Subsystem` (name `animals`; register it after the plants). It
//!   talks to the plants only through `cw_sim::ForagePort` and never depends on them.
//! - [`locomotion`] follows the terrain: a deterministic ground probe in the `VoxelWorld`.
//! - [`ai`] decides with a priority list (flee or hide, drink, eat or hunt, wander) from a
//!   spatial hash and random look-outs, no pathfinding.
//! - [`understory`] holds the shrubs and saplings (plain discs from the app) that prey with
//!   `seeks_shrub_cover` hides in and browsers with `browses_shrubs` feed at.
//! - [`AnimalLedger`] books every microgram: `spawned + foraged_in == living + deposited_out +
//!   respired_out + harvested_out`, exact per element at every tick.
//! - [`AnimalsHandle`] publishes a snapshot for the renderer and takes commands from the Lab.
//!
//! Species are data (`assets/data/animals.ron`); nothing here names a species or a material.

// Loops over the four elements index several parallel arrays at once; an index is the clearest.
#![allow(clippy::needless_range_loop)]

pub mod agent;
pub mod ai;
pub mod config;
pub mod handle;
pub mod ledger;
pub mod locomotion;
mod step;
mod subsystem;
pub mod understory;

pub use agent::{Animal, AnimalId, AnimalSpeciesId, BehaviorState, DeathCause, SpeciesInfo};
pub use config::{AnimalsConfig, DAY_LENGTH_FACTOR, FORAGE_CELL_M, GAME_DAY_S};
pub use handle::{
    AnimalView, AnimalsHandle, AnimalsSnapshot, CullMode, HarvestedAnimal, SpeciesCount,
};
pub use ledger::{Absorbed, AnimalLedger, AnimalStats, split_intake};
pub use subsystem::Animals;
pub use understory::{UnderstoryIndex, UnderstorySpot};
