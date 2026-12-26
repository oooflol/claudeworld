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
//! - `harvest` (R8 stage 3): [`PlantLayer::harvest_understory_at`] picks berries or clears
//!   shrubs by hand, taking real biomass with its exact elements (booked as `harvested`); the
//!   app asks through [`PlantsHandle::request_harvest`].
//!
//! - `materialize` (task C) draws the stands as voxels in stages, with exact mass accounting, and
//!   reads chopping, picking and fire back from the world into the nutrient ledger.
//!
//! - `save` (R11 stage 3): [`PlantsSave`] is the whole layer as a versioned RON file
//!   (`plants_state.ron`); [`PlantsHandle::request_save`] asks for one between two ticks and
//!   [`Plants::restore`] puts one back.
//!
//! Species are data (`assets/data/plants.ron`, `cw_data::PlantRegistry`); nothing here names a
//! species or a material.
//!
//! Roots (task D): every column holds the cohesion its living stands add to the soil (a species
//! constant times the square root of the filled share of the carrying capacity) and a pool of
//! dead-root cohesion that takes what the live roots lose (chopping, fire, death) and decays
//! exponentially with the root decay time of the data. Once per period the layer publishes the
//! sum as a [`RootSnapshot`] through [`PlantsHandle::root_cohesion_source`].

// Loops over the four elements index several parallel arrays at once; an index is the clearest.
#![allow(clippy::needless_range_loop)]

mod config;
mod handle;
mod plants;
mod roots;
pub mod soil;
mod subsystem;

pub use config::{DAY_LENGTH_FACTOR, GAME_DAY_S, PlantsConfig};
pub use handle::{
    Controls, HarvestRequest, HarvestResult, PlantsHandle, PlantsSnapshot, SpeciesStat,
};
pub use plants::{
    CELL_VOXELS, Cell, Column, Environment, Habitat, HarvestedPart, MAX_HARVEST_RADIUS_M,
    MAX_STANDS_PER_CELL, MaterializeStats, Moisture, NL_PER_HU, Placed, PlantLayer, PlantsSave,
    PlantsSaveError, ROOT_COHESION_CEILING_PA, SliceStats, Stand, UnderstoryHarvest, WaterLedger,
    tolerance_response,
};
pub use roots::{COHESION_STEP_PA, DEPTH_STEP_M, RootSnapshot, RootStore};
pub use soil::{NutrientLedger, SoilColumn, SoilRates, SoilStock, Totals};
pub use subsystem::Plants;
