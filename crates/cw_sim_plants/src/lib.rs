//! Plants (PLAN section 5; M7a task B): soil nutrients with an exact integer ledger and a
//! population layer of biomass per species in every hydro column, growing at game time.
//!
//! - [`PlantLayer`] is the engine: sparse columns (soil stocks and stands), a deterministic
//!   update per slice, no dependence on the simulation framework (tests drive it directly).
//! - [`Plants`] is the `cw_sim::Subsystem` around it (name `plants`): one slice per tick, reads
//!   the soil moisture and the climate through `cw_sim` ports, settles every chunk it is woken
//!   for, and publishes a snapshot through its [`PlantsHandle`].
//! - [`soil`] holds the nutrient stocks, their rates and the [`NutrientLedger`].
//!
//! - `materialize` (task C) draws the stands as voxels in stages, with exact mass accounting, and
//!   reads chopping, picking and fire back from the world into the nutrient ledger.
//!
//! Species are data (`assets/data/plants.ron`, `cw_data::PlantRegistry`); nothing here names a
//! species or a material. Root cohesion comes with task D.

// Loops over the four elements index several parallel arrays at once; an index is the clearest.
#![allow(clippy::needless_range_loop)]

mod config;
mod handle;
mod plants;
pub mod soil;
mod subsystem;

pub use config::{DAY_LENGTH_FACTOR, GAME_DAY_S, PlantsConfig};
pub use handle::{Controls, PlantsHandle, PlantsSnapshot, SpeciesStat};
pub use plants::{
    CELL_VOXELS, Cell, Column, Environment, Habitat, MaterializeStats, Moisture, NL_PER_HU, Placed,
    PlantLayer, SliceStats, Stand, WaterLedger, tolerance_response,
};
pub use soil::{NutrientLedger, SoilColumn, SoilRates, SoilStock, Totals};
pub use subsystem::Plants;
