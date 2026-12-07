//! Tunable parameters of the atmosphere window.

use crate::units::TILE_CELLS;

/// Discharge coefficient `C_d` of an open cell face. A sharp-edged orifice contracts the jet and
/// has 0.61 (Perry's Chemical Engineers' Handbook, table 10-16); the faces between cells of an
/// open room are not contractions, rounded openings reach 0.95-0.98. 0.8 is a middle value; the
/// plume test checks that the resulting convection speed is within a factor 2 of
/// `sqrt(2 g h dT / T)`.
pub const DISCHARGE_COEFFICIENT: f32 = 0.8;
/// Pressure differences below this (after removing the hydrostatic part) drive no flow, plus the
/// pressure of one mole unit in each cell (the resolution of the state). 0.1 Pa is the buoyancy
/// of a 3 K anomaly over one cell and is above the rounding noise of the `f32` pressure
/// (about 0.01 Pa at 1 atm).
pub const PRESSURE_DEAD_BAND_PA: f32 = 0.1;
/// Largest fraction of the gas of a cell that leaves through one face in one phase of a substep.
/// Energy leaves as enthalpy, `gamma` times the internal energy of that gas, so 0.4 keeps both
/// above zero.
pub const MAX_PHASE_FRACTION: f32 = 0.4;
/// Relaxation rate of the pressure differences across faces, per tick: the share of its pressure
/// difference (after the hydrostatic part) that a face may relieve per phase is this value divided
/// by the substeps of the tick, so the relaxation, and with it the convection speed, does not
/// depend on the substep count. 8 puts the continuum limit (many substeps) at the plume speed of
/// the buoyancy estimate within 20 % (tested at 1, 2, 4 and 8 substeps).
pub const EQUALISATION_FRACTION: f32 = 8.0;
/// Largest share of a pressure difference that one phase may relieve (over-relaxation of the
/// Gauss-Seidel sweep; 1 would be exact for an isolated pair, 2 is unstable). 1.5 lets one substep
/// per tick reach the speed of many.
pub const EQUALISATION_MAX_PER_PHASE: f32 = 1.5;
/// The substep count is chosen so that no face wants more than this fraction of the gas of its
/// sender per substep.
pub const CFL_FRACTION: f32 = 0.25;
/// Most substeps per tick; beyond that the condition is violated and a warning is logged.
pub const MAX_SUBSTEPS: u32 = 8;
/// Turbulent (eddy) diffusivity of species and heat in m2/s, added to the molecular values. Mixing
/// by the unresolved motion in a 0.8 m cell: room air mixes with 1e-2 to 1e-1 m2/s (Awbi 2003,
/// "Ventilation of buildings").
pub const EDDY_DIFFUSIVITY_M2_S: f32 = 0.01;
/// Thermal diffusivity of air at 288 K in m2/s (Incropera, table A.4: 2.1e-5).
pub const THERMAL_DIFFUSIVITY_M2_S: f32 = 2.1e-5;
/// Heat capacity ratio used by the equalisation limiter (air at 288 K).
pub const GAMMA_LIMITER: f32 = 1.4;
/// Substeps without any change after which a tile (and its neighbours) goes to sleep.
pub const QUIET_SUBSTEPS: u32 = 3;
/// Cells whose state differs from the ambient air by less than this fraction (of the moles of the
/// cell, per species, and of its energy) are not stored when they leave the window. 2e-4 is about
/// 20 Pa or 0.06 K: above the hydrostatic offsets of partly filled cells (up to 4 Pa).
pub const STORE_TOLERANCE: f32 = 2.0e-4;
/// Scroll when the wanted origin is this many cells away from the current one.
pub const SCROLL_HYSTERESIS_CELLS: i32 = 16;
/// Volume of a virtual ambient cell in m3 (large against any cell; only ratios matter).
pub const VIRTUAL_VOLUME_M3: f32 = 1.0e5;

/// Default of [`AtmosConfig::ambient_step_k`].
pub const AMBIENT_STEP_K: f64 = 1.0;

/// The standard atmosphere outside the window.
#[derive(Clone, Debug, PartialEq)]
pub struct AmbientConfig {
    /// Pressure at sea level in Pa (ISA).
    pub sea_level_pressure_pa: f64,
    /// Temperature at sea level in K (the value of `air.ron`).
    pub sea_level_temperature_k: f64,
    /// Temperature lapse rate in K/m (0 = isothermal).
    pub lapse_k_m: f64,
    /// World height of sea level in metres (altitude 0).
    pub sea_level_y_m: f64,
}

impl Default for AmbientConfig {
    fn default() -> Self {
        Self {
            sea_level_pressure_pa: 101_325.0,
            sea_level_temperature_k: 288.0,
            lapse_k_m: 0.0065,
            sea_level_y_m: 80.0,
        }
    }
}

/// Parameters of the atmosphere window.
#[derive(Clone, Debug, PartialEq)]
pub struct AtmosConfig {
    /// Window size in cells per axis (x, y, z), multiples of 8. Default 160 x 120 x 160 cells
    /// of 0.8 m, i.e. 128 x 96 x 128 m.
    pub window_cells: [u32; 3],
    /// Discharge coefficient.
    pub discharge_coefficient: f32,
    /// Dead band of the pressure difference in Pa.
    pub pressure_dead_band_pa: f32,
    /// Largest fraction of a cell's gas through one face per phase.
    pub max_phase_fraction: f32,
    /// Pressure relaxation rate per tick, see [`EQUALISATION_FRACTION`].
    pub equalisation_fraction: f32,
    /// Fraction per substep that sets the substep count.
    pub cfl_fraction: f32,
    /// Substep cap.
    pub max_substeps: u32,
    /// Eddy diffusivity in m2/s.
    pub eddy_diffusivity_m2_s: f32,
    /// Thermal diffusivity of the gas in m2/s.
    pub thermal_diffusivity_m2_s: f32,
    /// Quiet substeps before a tile sleeps.
    pub quiet_substeps: u32,
    /// Store tolerance, see [`STORE_TOLERANCE`].
    pub store_tolerance: f32,
    /// Ticks between ledger checks (they read back the sums of the tiles).
    pub ledger_interval_ticks: u64,
    /// Ticks between checkpoints of the air held outside the window (0 = only on request).
    pub checkpoint_interval_ticks: u64,
    /// Most non-ambient cells a checkpoint of the window can list.
    pub max_checkpoint_cells: u32,
    /// The ambient reservoir.
    pub ambient: AmbientConfig,
    /// Ticks between the runs of the heat pass (conduction, convection, radiation, phase
    /// changes); 0 switches the heat of matter off.
    pub heat_interval_ticks: u32,
    /// Smallest change of the climate's sea-level temperature in K that the ambient air follows
    /// (0 = every change). Every change of the reservoir sends a pressure wave in from the
    /// border; following a smooth daily cycle second by second kept a quarter of the tiles awake
    /// (M7a task A, review), small steps let them sleep in between.
    pub ambient_step_k: f64,
    /// Whether fire places its products and heat along a plume above the burning cells
    /// ([`crate::plume`]); off puts them all into the cells at the burning faces.
    pub fire_plume: bool,
}

impl Default for AtmosConfig {
    fn default() -> Self {
        Self {
            window_cells: [160, 120, 160],
            discharge_coefficient: DISCHARGE_COEFFICIENT,
            pressure_dead_band_pa: PRESSURE_DEAD_BAND_PA,
            max_phase_fraction: MAX_PHASE_FRACTION,
            equalisation_fraction: EQUALISATION_FRACTION,
            cfl_fraction: CFL_FRACTION,
            max_substeps: MAX_SUBSTEPS,
            eddy_diffusivity_m2_s: EDDY_DIFFUSIVITY_M2_S,
            thermal_diffusivity_m2_s: THERMAL_DIFFUSIVITY_M2_S,
            quiet_substeps: QUIET_SUBSTEPS,
            store_tolerance: STORE_TOLERANCE,
            ledger_interval_ticks: 10,
            checkpoint_interval_ticks: 1200,
            max_checkpoint_cells: 262_144,
            ambient: AmbientConfig::default(),
            heat_interval_ticks: crate::heat::HEAT_INTERVAL_TICKS,
            ambient_step_k: AMBIENT_STEP_K,
            fire_plume: true,
        }
    }
}

/// Errors from invalid configuration values or a window that does not fit the device.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// A value is out of range.
    #[error("invalid atmosphere configuration: {0}")]
    Invalid(String),
}

impl AtmosConfig {
    /// Number of cells in the window.
    pub fn cells(&self) -> u64 {
        self.window_cells.iter().map(|&n| u64::from(n)).product()
    }

    /// Checks the configuration.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let bad = |m: &str| Err(ConfigError::Invalid(m.to_owned()));
        if self
            .window_cells
            .iter()
            .any(|&n| n < TILE_CELLS || !n.is_multiple_of(TILE_CELLS) || n > 1024)
        {
            return bad("window_cells must be multiples of 8 within 8..=1024");
        }
        if !(self.discharge_coefficient > 0.0 && self.discharge_coefficient <= 1.0) {
            return bad("discharge_coefficient must be within (0, 1]");
        }
        if !(self.pressure_dead_band_pa >= 0.0 && self.pressure_dead_band_pa.is_finite()) {
            return bad("pressure_dead_band_pa must be non-negative");
        }
        if !(self.max_phase_fraction > 0.0 && self.max_phase_fraction <= 0.45) {
            return bad("max_phase_fraction must be within (0, 0.45]");
        }
        if !(self.equalisation_fraction > 0.0 && self.equalisation_fraction <= 64.0) {
            return bad("equalisation_fraction must be within (0, 64]");
        }
        if !(self.cfl_fraction > 0.0 && self.cfl_fraction <= self.max_phase_fraction) {
            return bad("cfl_fraction must be within (0, max_phase_fraction]");
        }
        if self.max_substeps == 0 || self.max_substeps > 64 {
            return bad("max_substeps must be within 1..=64");
        }
        if !(self.eddy_diffusivity_m2_s >= 0.0 && self.thermal_diffusivity_m2_s >= 0.0) {
            return bad("diffusivities must be non-negative");
        }
        if self.quiet_substeps == 0 {
            return bad("quiet_substeps must be positive");
        }
        let a = &self.ambient;
        if !(a.sea_level_pressure_pa > 0.0
            && a.sea_level_temperature_k > 100.0
            && a.lapse_k_m >= 0.0
            && a.lapse_k_m * 20_000.0 < a.sea_level_temperature_k)
        {
            return bad("ambient atmosphere values out of range");
        }
        Ok(())
    }
}
