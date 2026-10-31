//! Surface hydrology on a scrolling GPU window (PLAN section 5, ADR 0003).
//!
//! Placeholder: filled in by the following commits.

pub mod config;
pub mod gpu;
pub mod units;
pub mod weather;

pub use config::{ConfigError, HydroConfig, WeatherConfig};
pub use gpu::{
    CellUpdate, GridBuffers, GridSnapshot, GridTotals, HydroError, HydroGpu, PendingTick,
    SourceCounters, TickInput, TickOutput,
};
pub use weather::{Storm, Weather};
