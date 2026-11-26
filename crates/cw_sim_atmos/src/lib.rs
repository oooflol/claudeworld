//! Atmosphere (PLAN section 5, subsystem 5; ADR 0005): gas mixtures, pressure and convection on a
//! scrolling window of 0.8 m cells over the voxel world.
//!
//! The window lives on the GPU ([`gpu`]) as integer state: the amount of every gas species
//! (1 umol) and the internal energy of the gas (1 mJ) per cell. Gas volume and open face areas
//! come from the voxels ([`scan`]). Flow between cells is an orifice flow driven by the pressure
//! difference after removing the hydrostatic part; it moves species and energy exactly, so
//! sealed rooms, pressure equalisation and buoyant convection need no special cases. The
//! subsystem ([`Atmos`]) scrolls the window with the camera, keeps the air of cells that leave
//! in a sparse store and keeps an exact ledger of everything that crosses the border.

mod atmos;
pub mod config;
pub mod fire;
pub mod gas;
pub mod gpu;
pub mod heat;
pub mod persist;
pub mod phase;
pub mod plume;
pub mod scan;
pub mod units;

pub use atmos::{
    Atmos, AtmosHandle, AtmosLedger, AtmosStats, FireSummary, GridView, Minimap, MinimapSetting,
    TimingSummary, WindowSnapshot,
};
pub use config::{AmbientConfig, AtmosConfig, ConfigError};
pub use gas::{Ambient, AmbientLevel, CellState, GasTables, SLOTS};
pub use gpu::{
    AtmosError, AtmosGpu, CellRecord, Condensed, GAS_ENERGY, GatheredCell, GridSnapshot,
    HeatEvents, LedgerSample, MATTER_ENERGY, MinimapRequest, NonAmbientCell, PendingTick, PhaseDue,
    QUANTITIES, SnapshotParts, StepInput, TickOutput,
};
pub use heat::{HeatError, HeatTables, MatterStatics};
pub use persist::{AtmosState, CellKey, StateError};
