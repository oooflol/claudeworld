//! Settings of the plant layer that are not species or soil data.

/// Game seconds per simulated second (M7a decision 3: a 40-minute day, so a day of 86 400 game
/// seconds lasts 2400 s of play).
pub const DAY_LENGTH_FACTOR: f64 = 36.0;
/// Seconds in a game day.
pub const GAME_DAY_S: f64 = 86_400.0;

/// How the plant layer runs.
#[derive(Clone, Debug, PartialEq)]
pub struct PlantsConfig {
    /// Every column is updated once per this many ticks, 1/`period_ticks` of the columns per
    /// tick (so no tick has a spike). The default of 100 is 5 s of simulated time.
    pub period_ticks: u32,
    /// Game seconds per simulated second ([`DAY_LENGTH_FACTOR`]; tests raise it to run a season
    /// in few ticks).
    pub time_factor: f64,
    /// A full ledger check and a refresh of the soil means every this many periods.
    pub check_every_periods: u32,
    /// Soil saturation used when no moisture field is attached.
    pub standalone_moisture: f32,
    /// Air temperature in K used when no climate is attached.
    pub ambient_temperature_k: f64,
    /// Share of the open-sky light that reaches the tallest canopy, 0 to 1 (a daily mean).
    pub light: f32,
    /// Seeds only land in cells inside the bounds of the voxel world.
    pub bound_to_world: bool,
}

impl Default for PlantsConfig {
    fn default() -> Self {
        Self {
            period_ticks: 100,
            time_factor: DAY_LENGTH_FACTOR,
            check_every_periods: 50,
            standalone_moisture: 0.5,
            ambient_temperature_k: 288.15,
            light: 1.0,
            bound_to_world: true,
        }
    }
}

impl PlantsConfig {
    /// Game days that pass between two updates of a column.
    pub fn dt_days(&self) -> f64 {
        f64::from(self.period_ticks.max(1)) * cw_core::time::TICK_DT_S * self.time_factor
            / GAME_DAY_S
    }
}
