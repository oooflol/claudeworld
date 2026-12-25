//! Industry (PLAN section 5.7; M8 task B): condition-container machines, the general reaction
//! engine, pipes and pressurised tanks with rupture, power networks and exact ledgers.
//!
//! - [`machine`]: the state of a machine (integer mg of solids, µmol of gas, a temperature), the
//!   compiled data tables and the [`Factory`] engine.
//! - [`reaction_engine`]: firebox heat, combustion, phase change, `Process` rules, wall losses
//!   and the open vent.
//! - [`pipe`]: ideal-gas flow between chambers and the rupture of vessels.
//! - [`hearth`]: the tended fire of kilns, furnaces and boilers.
//! - [`save`]: the factory as `machines.ron` of a world.
//! - [`power`]: turbines to consumers, in watts and joules.
//! - [`ledger`]: the exact books.
//! - [`Industry`] (subsystem `industry`) and [`IndustryHandle`] wire it to the scheduler.

mod charge;
pub mod config;
pub mod handle;
pub mod hearth;
pub mod ledger;
pub mod machine;
pub mod pipe;
pub mod power;
pub mod reaction_engine;
pub mod save;
pub mod subsystem;

pub use charge::Charge;
pub use config::IndustryConfig;
pub use handle::{IndustryHandle, IndustrySnapshot, MachineSnapshot};
pub use hearth::Hearth;
pub use ledger::{Books, EnergyLedger, IndustryLedger};
pub use machine::{
    ChemError, ChemTables, Factory, Machine, MachineDefId, MachineId, R_GAS, RuptureCause,
    RuptureEvent, StepOutput,
};
pub use pipe::PipeLink;
pub use power::PowerGrid;
pub use save::{IndustrySave, MachineSave};
pub use subsystem::Industry;
