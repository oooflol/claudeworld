//! Tunables of the industry subsystem.

/// Settings of [`crate::Industry`]. The defaults are the sea-level standard state.
#[derive(Clone, Debug, PartialEq)]
pub struct IndustryConfig {
    /// Temperature of the surroundings in K: machines start at it and lose heat towards it.
    pub ambient_k: f64,
    /// Pressure of the surroundings in Pa: machines with an open vent release gas above it.
    pub ambient_pressure_pa: f64,
    /// Share of the aerosols (smoke) of a chamber with an open vent that leaves per second.
    pub aerosol_vent_rate_per_s: f64,
    /// Share of the gap to the vapour pressure that a liquid evaporates or condenses per tick.
    pub phase_relaxation: f64,
    /// Largest share of the amount that equalises the pressure of two chambers that one pipe
    /// moves in one tick (below 1 for a stable explicit step).
    pub pipe_equalisation_limit: f64,
    /// How many times faster than physical a tended fire works: a lit hearth may burn at this
    /// multiple of its rating while the chamber heats up, and the fired processes in the chamber
    /// run at this multiple of their rate. The heat and the masses are the same, only sooner (the
    /// game sets its day length factor, as for digging and crafting).
    pub fire_time_factor: f64,
    /// A snapshot is published every this many ticks (at least 1).
    pub snapshot_every_ticks: u32,
    /// The ledgers are checked for the snapshot every this many ticks (at least 1).
    pub check_every_ticks: u32,
}

impl Default for IndustryConfig {
    fn default() -> Self {
        Self {
            ambient_k: 293.15,
            ambient_pressure_pa: 101_325.0,
            aerosol_vent_rate_per_s: 0.5,
            phase_relaxation: 0.3,
            pipe_equalisation_limit: 0.5,
            fire_time_factor: 1.0,
            snapshot_every_ticks: 1,
            check_every_ticks: 20,
        }
    }
}
