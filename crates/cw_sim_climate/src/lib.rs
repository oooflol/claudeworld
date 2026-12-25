//! Climate (PLAN section 5, subsystem 8; ADR 0007): seasons, weather events, humidity, cloud,
//! snow and the closed water cycle on a 2D grid of 12.8 m blocks over the simulated window.
//!
//! [`Climate`] is a `cw_sim::Subsystem` (name `climate`, rate 1; register it before the hydro).
//! It talks to the hydro window and the atmosphere through `cw_sim::ClimatePort` and depends on
//! neither. The place-dependent annual means come from a [`Climatology`] (the world plan, wired
//! in the app).

mod air;
mod climate;
mod config;
pub mod events;
mod handle;
mod state;
mod subsystem;
pub mod weather;
pub mod wind;

pub use air::{
    Climatology, FREEZING_POINT_K, SolarTime, UniformClimatology, cloud_fraction, outside_humidity,
    saturation_column_mm, saturation_vapour_density_kg_m3, snow_fraction,
};
pub use climate::{
    BLOCK_SIZE_M, BlockReading, CELLS_PER_BLOCK, Climate, HU_PER_MM, Ledger, Stores,
};
pub use config::{
    ClimateConfig, ClimateError, CloudburstConfig, DroughtConfig, WeatherConfig, WindConfig,
};
pub use events::{EventId, EventKind, EventSchedule, Footprint, WeatherEvent};
pub use handle::{CHECKPOINT_INTERVAL_TICKS, ClimateHandle, ClimateSnapshot};
pub use state::VERSION as STATE_VERSION;
pub use weather::{Storm, Weather};
