//! Simulation framework (PLAN section 5): a fixed-rate tick over the `VoxelWorld`, chunk
//! activity tracking, a typed event queue and deterministic per-(subsystem, chunk, tick)
//! random streams. Subsystem crates (`cw_sim_granular`, `cw_sim_structural`, ...) implement
//! [`Subsystem`]; the application registers them on a [`Sim`] and calls [`Sim::tick`] at
//! `TICK_RATE_HZ`.
//!
//! # Tick model (see `docs/adr/0002-sim-tick-model.md`)
//!
//! The tick runs **synchronously on the calling thread**. Subsystems run in registration
//! order, each at its own rate divisor, and may use rayon inside `tick`. Parallel code must
//! produce results that do not depend on thread scheduling: compute per-chunk change lists in
//! parallel from a read-only world, then apply them in sorted chunk order (or use
//! [`checkerboard_phases`] when chunks write to their neighbours).
//!
//! # Edits and unloaded chunks
//!
//! Subsystems edit through [`SimContext::world`], i.e. the `VoxelWorld` edit APIs, so the
//! renderer, the save tracker and the activity log all see the change. The simulation only
//! iterates **loaded** chunks. In a streamed world (`set_edits_need_loaded(true)`) an edit
//! that would land in an unloaded chunk is **blocked**: `VoxelWorld::set` returns `false` and
//! changes nothing, so the subsystem must keep that voxel (or particle) in its own state and
//! retry later. Nothing is ever lost or invented.

mod active;
pub mod body;
pub mod climate;
mod context;
pub mod coupling;
mod events;
pub mod forage;
mod moisture;
mod partition;
pub mod pollution;
mod roots;
mod sim;
pub mod units;

pub use active::ActiveSet;
pub use body::{AIR_SLOTS, AirOutcome, AirPort, AirRequest, AirView};
pub use climate::{AmbientAir, BlockFlow, ClimatePort, ClimateWindow, SourceField, StormRequest};
pub use context::{InvariantReport, SimContext, Subsystem, SubsystemId, WakePolicy};
pub use coupling::{CellState, CouplingPort, Exchange, ExchangeResult, WindowInfo};
pub use events::{SimEvent, VoxelBox};
pub use forage::{FORAGE_ELEMENTS, ForageCell, ForageMap, ForagePort, GrazeRequest, GrazeResult};
pub use moisture::{ConstantMoisture, SoilMoisture};
pub use partition::{CHECKERBOARD_MAX_REACH_VOXELS, checkerboard_phases};
pub use pollution::{PollutionCell, PollutionDeposit, PollutionPort};
pub use roots::{ConstantRootCohesion, RootCohesion};
pub use sim::{Sim, SimStats, SubsystemStats, WakeSourceStats};
