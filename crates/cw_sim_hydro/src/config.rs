//! Tunable parameters of the hydro window and of the minimal weather (M7 replaces the latter).

use serde::{Deserialize, Serialize};

/// Manning roughness `n` in s/m^(1/3) of the water surface flow: minor natural streams, clean,
/// winding, some pools and shoals (Chow 1959, "Open-channel hydraulics", table 5-6, 0.040;
/// clean and straight at full stage 0.030).
pub const MANNING_N_S_M13: f32 = 0.035;
/// Faces whose flow depth is below this (in um) carry no water: a thin film is held by
/// surface tension and roughness (0.1 mm).
pub const MIN_FLOW_DEPTH_UM: i32 = 100;
/// Courant number of the wave speed `sqrt(g h)` used to choose the substeps (the local inertial
/// scheme is stable up to about 0.7, Bates et al. 2010).
pub const CFL_NUMBER: f64 = 0.5;
/// Most substeps per tick; beyond that the CFL condition is violated and a warning is logged.
pub const MAX_SUBSTEPS: u32 = 4;
/// Reference evapotranspiration of surface water in mm/day (FAO-56 gives 2 to 5 mm/day for
/// temperate climates); a constant until the climate model (M7) provides it.
pub const EVAPORATION_MM_PER_DAY: f64 = 3.0;
/// Depth of the soil store in metres: granular material above rock is counted down to this
/// depth (a typical root zone, FAO-56).
pub const SOIL_DEPTH_CAP_M: f64 = 2.0;
/// Relative saturation (of the pore capacity) of soil in cells that enter the window: field
/// capacity is around half of the porosity (Rawls et al. 1982).
pub const ENTRY_SATURATION: f64 = 0.5;
/// Flow depth in metres above which the pressure term of the momentum equation stops growing.
/// A deep lake or sea would otherwise force the explicit scheme to tiny steps for waves
/// (`c = sqrt(g h)`, 28 m/s at 80 m); capped, waves in deep water are slower than real ones
/// (at most `sqrt(g * 3 m)` = 5.4 m/s) while rivers and floods (depths below 3 m) are exact.
pub const WAVE_DEPTH_CAP_M: f32 = 3.0;
/// Gap in cells between the wanted and the actual window origin before the window scrolls.
pub const SCROLL_HYSTERESIS_CELLS: i32 = 16;

/// Parameters of the hydro window.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HydroConfig {
    /// Window width and height in cells (multiple of 8, the cells of a chunk). 960 cells of
    /// 0.4 m are 384 m.
    pub window_cells: u32,
    /// Manning roughness in s/m^(1/3).
    pub manning_n_s_m13: f32,
    /// Minimum flow depth in um.
    pub min_flow_depth_um: i32,
    /// Courant number for the substep choice.
    pub cfl: f64,
    /// Substep cap.
    pub max_substeps: u32,
    /// Flow depth cap of the pressure term in metres.
    pub wave_depth_cap_m: f32,
    /// Evaporation in mm/day.
    pub evaporation_mm_per_day: f64,
    /// Soil store depth cap in metres.
    pub soil_depth_cap_m: f64,
    /// Relative saturation of soil entering the window.
    pub entry_saturation: f64,
    /// Ticks between checkpoints of the water and soil moisture of the window (0 = only on
    /// request); the application stores them with its autosave.
    pub checkpoint_interval_ticks: u64,
    /// Weather settings.
    pub weather: WeatherConfig,
    /// Sediment transport, erosion and deposition (about 100 bytes of GPU memory per cell).
    pub erosion: bool,
}

impl Default for HydroConfig {
    fn default() -> Self {
        Self {
            window_cells: 960,
            manning_n_s_m13: MANNING_N_S_M13,
            min_flow_depth_um: MIN_FLOW_DEPTH_UM,
            cfl: CFL_NUMBER,
            max_substeps: MAX_SUBSTEPS,
            wave_depth_cap_m: WAVE_DEPTH_CAP_M,
            evaporation_mm_per_day: EVAPORATION_MM_PER_DAY,
            soil_depth_cap_m: SOIL_DEPTH_CAP_M,
            entry_saturation: ENTRY_SATURATION,
            checkpoint_interval_ticks: 1200,
            weather: WeatherConfig::default(),
            erosion: true,
        }
    }
}

/// Minimal weather: a deterministic storm schedule drawn from the world seed.
///
/// Intensities follow design-storm statistics (NOAA Atlas 14: 1-hour depths with a 1-year to
/// 10-year return period are 20 to 60 mm/h in temperate climates), so a median storm of
/// 30 mm/h peak with a log-normal spread of 0.5 puts the 90th percentile near 57 mm/h.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WeatherConfig {
    /// Rain that always falls, in mm/h (0 = dry between storms).
    pub background_rain_mm_h: f64,
    /// Mean time between the end of one storm and the start of the next, in days. PLAN 10.1:
    /// a significant storm every few in-game weeks.
    pub storm_interval_mean_days: f64,
    /// Length of an in-game day in simulated seconds (PLAN 10.1: e.g. a 40-minute day). Only
    /// the gaps between storms scale with it; physics never does.
    pub day_length_s: f64,
    /// Median of the peak rain intensity in mm/h.
    pub peak_mm_h_median: f64,
    /// Log-normal sigma of the peak intensity.
    pub peak_sigma_ln: f64,
    /// Median storm duration in hours.
    pub duration_h_median: f64,
    /// Log-normal sigma of the duration.
    pub duration_sigma_ln: f64,
}

impl Default for WeatherConfig {
    fn default() -> Self {
        Self {
            background_rain_mm_h: 0.0,
            storm_interval_mean_days: 21.0,
            day_length_s: 2400.0,
            peak_mm_h_median: 30.0,
            peak_sigma_ln: 0.5,
            duration_h_median: 3.0,
            duration_sigma_ln: 0.4,
        }
    }
}

/// Errors from invalid configuration values.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// A value is out of range.
    #[error("invalid hydro configuration: {0}")]
    Invalid(String),
}

impl HydroConfig {
    /// Checks the configuration.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let bad = |m: &str| Err(ConfigError::Invalid(m.to_owned()));
        if self.window_cells < 16
            || !self.window_cells.is_multiple_of(8)
            || self.window_cells > 4096
        {
            return bad("window_cells must be a multiple of 8 within 16..=4096");
        }
        if self.erosion && self.window_cells > 1024 {
            return bad("windows above 1024 cells need erosion off (storage buffer limit)");
        }
        if !(self.manning_n_s_m13.is_finite() && self.manning_n_s_m13 >= 0.0) {
            return bad("manning_n_s_m13 must be non-negative");
        }
        if self.min_flow_depth_um < 0 {
            return bad("min_flow_depth_um must be non-negative");
        }
        if !(self.cfl > 0.0 && self.cfl <= 0.7) {
            return bad("cfl must be within (0, 0.7]");
        }
        if self.max_substeps == 0 || self.max_substeps > 64 {
            return bad("max_substeps must be within 1..=64");
        }
        if !(0.0..=1.0).contains(&self.entry_saturation) {
            return bad("entry_saturation must be within [0, 1]");
        }
        let w = &self.weather;
        if !(w.storm_interval_mean_days > 0.0
            && w.day_length_s > 0.0
            && w.peak_mm_h_median >= 0.0
            && w.duration_h_median > 0.0
            && w.background_rain_mm_h >= 0.0
            && w.peak_sigma_ln >= 0.0
            && w.duration_sigma_ln >= 0.0)
        {
            return bad("weather values must be positive");
        }
        Ok(())
    }
}
