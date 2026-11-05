//! Surface hydrology on a scrolling GPU window (PLAN section 5, ADR 0003).
//!
//! [`Hydro`] is a [`cw_sim::Subsystem`] that owns a window of `n x n` cells of 0.4 m over the
//! voxel world. Inside it the surface water lives in GPU buffers ([`gpu`]) as integer volumes;
//! sky-exposed liquid voxels are removed from the world when a cell enters the window and written
//! back when it leaves ([`columns`]).

pub mod columns;
pub mod config;
pub mod coupling;
pub mod gpu;
mod hydro;
pub mod inflow;
pub mod persist;
pub mod units;
pub mod weather;

pub use config::{ConfigError, HydroConfig, WeatherConfig};
pub use coupling::{CellState, CouplingPort, Exchange, ExchangeResult, WindowInfo};
pub use gpu::{
    CellUpdate, GridBuffers, GridSnapshot, GridTotals, HydroError, HydroGpu, PendingTick,
    SourceCounters, TickInput, TickOutput, snapshot_grid,
};
pub use hydro::{
    GridView, Hydro, HydroHandle, HydroStats, Ledger, Minimap, StoreEntry, TimingSummary,
};
pub use inflow::{Edge, InflowSource, NoInflow, RiverCrossing};
pub use weather::{Storm, Weather};
