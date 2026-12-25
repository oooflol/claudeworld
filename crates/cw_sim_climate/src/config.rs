//! Parameters of the climate, loaded from `assets/data/climate.ron` (values and sources are
//! documented there).

use serde::{Deserialize, Serialize};

/// The bundled climate data.
const BUNDLED: &str = include_str!("../../../assets/data/climate.ron");

/// Errors loading or checking the climate data.
#[derive(Debug, thiserror::Error)]
pub enum ClimateError {
    /// The data file does not parse.
    #[error("cannot parse the climate data: {0}")]
    Parse(String),
    /// A value is out of range.
    #[error("invalid climate configuration: {0}")]
    Invalid(String),
    /// A saved climate state cannot be read.
    #[error("invalid climate state file: {0}")]
    State(&'static str),
}

/// A deterministic storm schedule drawn from the world seed.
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

/// Cloudbursts: short, intense, local rain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CloudburstConfig {
    /// Mean gap between the end of one and the start of the next, in game days (0 = none).
    pub interval_mean_days: f64,
    /// Median peak intensity in mm/h.
    pub peak_mm_h_median: f64,
    /// Log-normal sigma of the peak.
    pub peak_sigma_ln: f64,
    /// Median duration in hours.
    pub duration_h_median: f64,
    /// Log-normal sigma of the duration.
    pub duration_sigma_ln: f64,
    /// Median radius of the rain cell in metres.
    pub radius_median_m: f64,
    /// Log-normal sigma of the radius.
    pub radius_sigma_ln: f64,
}

/// Droughts: long dry spells.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DroughtConfig {
    /// Mean gap between the end of one and the start of the next, in game days (0 = none).
    pub interval_mean_days: f64,
    /// Median duration in game days.
    pub duration_days_median: f64,
    /// Log-normal sigma of the duration.
    pub duration_sigma_ln: f64,
    /// Factor on the rain of storms and cloudbursts during a drought.
    pub rain_factor: f64,
    /// Factor on the relative humidity of the outside air.
    pub humidity_factor: f64,
    /// Factor on the evaporation demand.
    pub evaporation_factor: f64,
}

/// The surface wind of the climate blocks: a slowly turning synoptic wind, gusts, storm
/// downdrafts and the channelling of the terrain (see `crate::wind`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WindConfig {
    /// Synoptic (large-scale) wind near the ground at the start of the world, (x, z) in m/s.
    pub base_wind_m_s: [f32; 2],
    /// Game days in which the synoptic wind turns once around the compass (0 = never turns).
    pub rotation_period_days: f64,
    /// Relative swing of the synoptic speed over the days (0 = steady, 0.5 = 50 to 150 %).
    pub speed_swing: f64,
    /// Amplitude of the gusts in m/s (a few minutes period, a phase per block).
    pub gust_amp_m_s: f64,
    /// Extra wind under heavy precipitation (convective downdrafts) in m/s.
    pub storm_boost_m_s: f64,
    /// Precipitation in mm/h at which the storm boost is complete.
    pub storm_reference_mm_h: f64,
    /// Speed-up of an exposed ridge: the wind is multiplied by up to `1 + ridge_factor`.
    pub ridge_factor: f64,
    /// Sheltering of a valley: the wind is multiplied by down to `1 - valley_shelter`.
    pub valley_shelter: f64,
    /// Height above (or below) the mean of the four neighbouring blocks at which the ridge or
    /// valley effect is about three quarters complete, m (a `tanh` ramp).
    pub relief_scale_m: f64,
    /// Share of the up- or downslope part of the wind that steep terrain turns along the
    /// contours (0 = none, 1 = all at full steepness).
    pub contour_deflection: f64,
    /// Slope (rise over run) at which the deflection is about three quarters complete.
    pub slope_scale: f64,
    /// Upper bound of the wind speed in m/s.
    pub max_wind_m_s: f64,
}

impl Default for WindConfig {
    fn default() -> Self {
        Self {
            base_wind_m_s: [3.0, 1.2],
            rotation_period_days: 9.0,
            speed_swing: 0.35,
            gust_amp_m_s: 1.0,
            storm_boost_m_s: 6.0,
            storm_reference_mm_h: 20.0,
            ridge_factor: 0.6,
            valley_shelter: 0.55,
            relief_scale_m: 12.0,
            contour_deflection: 0.6,
            slope_scale: 0.4,
            max_wind_m_s: 25.0,
        }
    }
}

impl WindConfig {
    /// Checks the values.
    pub fn validate(&self) -> Result<(), ClimateError> {
        let bad = |m: &str| Err(ClimateError::Invalid(format!("wind: {m}")));
        let finite = self.base_wind_m_s.iter().all(|v| v.is_finite())
            && [
                self.rotation_period_days,
                self.speed_swing,
                self.gust_amp_m_s,
                self.storm_boost_m_s,
                self.storm_reference_mm_h,
                self.ridge_factor,
                self.valley_shelter,
                self.relief_scale_m,
                self.contour_deflection,
                self.slope_scale,
                self.max_wind_m_s,
            ]
            .iter()
            .all(|v| v.is_finite());
        if !finite {
            return bad("values must be finite");
        }
        if self.rotation_period_days < 0.0
            || self.gust_amp_m_s < 0.0
            || self.storm_boost_m_s < 0.0
            || self.ridge_factor < 0.0
        {
            return bad(
                "rotation period, gusts, storm boost and ridge factor must not be negative",
            );
        }
        if !(0.0..=1.0).contains(&self.speed_swing)
            || !(0.0..=1.0).contains(&self.valley_shelter)
            || !(0.0..=1.0).contains(&self.contour_deflection)
        {
            return bad("speed_swing, valley_shelter and contour_deflection must be within 0..=1");
        }
        if !(self.storm_reference_mm_h > 0.0
            && self.relief_scale_m > 0.0
            && self.slope_scale > 0.0
            && self.max_wind_m_s > 0.0)
        {
            return bad(
                "reference precipitation, relief and slope scales, max wind must be positive",
            );
        }
        Ok(())
    }
}

/// One point of the table of annual temperature amplitude against latitude.
pub type AmplitudePoint = (f64, f64);

/// All parameters of the climate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClimateConfig {
    /// Days since the March equinox at the start of a new world.
    pub start_day: f64,
    /// Solar hour (0 to 24) at the start of a new world.
    pub start_hour: f64,
    /// Days per year.
    pub year_days: f64,
    /// Seconds per day.
    pub day_length_s: f64,
    /// Axial tilt in degrees.
    pub axial_tilt_deg: f64,
    /// Latitude at the north edge of the world in degrees.
    pub latitude_north_deg: f64,
    /// Latitude at the south edge of the world in degrees.
    pub latitude_south_deg: f64,
    /// Half the annual temperature range in K by absolute latitude (ascending).
    pub annual_amplitude_k: Vec<AmplitudePoint>,
    /// Lag of the warmest day behind the solstice, as a fraction of the year.
    pub warmest_lag_fraction: f64,
    /// Half the daily temperature range under a clear sky in K.
    pub daily_amplitude_k: f64,
    /// Solar hour of the daily maximum.
    pub daily_peak_hour: f64,
    /// Fraction of the daily amplitude removed by a full cloud cover.
    pub daily_cloud_damping: f64,
    /// Lapse rate in K/m.
    pub lapse_rate_k_per_m: f64,
    /// Cooling under a storm at its peak in K.
    pub storm_cooling_k: f64,
    /// Warming under a drought in K.
    pub drought_warming_k: f64,
    /// Relaxation time of the weather anomalies in seconds.
    pub anomaly_relax_time_s: f64,
    /// Scale height of water vapour in m.
    pub vapour_scale_height_m: f64,
    /// Magnus constant `a` in Pa.
    pub magnus_a_pa: f64,
    /// Magnus constant `b`.
    pub magnus_b: f64,
    /// Magnus constant `c` in K.
    pub magnus_c_k: f64,
    /// Relative humidity of the outside air in the driest climate.
    pub rh_dry: f64,
    /// Relative humidity of the outside air in the wettest climate.
    pub rh_wet: f64,
    /// Annual precipitation at which the humidity is two thirds of the way from dry to wet.
    pub rh_precipitation_scale_mm: f64,
    /// Relaxation time of the vapour towards the outside air in seconds.
    pub vapour_exchange_time_s: f64,
    /// Column depth of cloud water in mm above which it rains out.
    pub cloud_threshold_mm: f64,
    /// Time constant of the conversion of cloud water to rain in seconds.
    pub cloud_conversion_time_s: f64,
    /// Cloud column depth in mm that covers the sky.
    pub cloud_full_mm: f64,
    /// Precipitation is snow below this temperature in K.
    pub snow_below_k: f64,
    /// Precipitation is rain above this temperature in K.
    pub rain_above_k: f64,
    /// Snowmelt per K above the melting point per game day, in mm of water.
    pub degree_day_mm_per_k_day: f64,
    /// Snow melts at and above this temperature in K.
    pub melt_above_k: f64,
    /// Reference evaporation in mm/day.
    pub evaporation_reference_mm_per_day: f64,
    /// Temperature of the reference in K.
    pub evaporation_reference_temperature_k: f64,
    /// Relative humidity of the reference.
    pub evaporation_reference_rh: f64,
    /// Fractional growth of the evaporation per K.
    pub evaporation_gain_per_k: f64,
    /// Evaporation at night as a fraction of the one in full sun.
    pub evaporation_night_fraction: f64,
    /// Factor on the evaporation rate: 1 runs it at physical time, `game_time_factor()` at game
    /// time (a game year then evaporates as much as a real one).
    pub evaporation_time_scale: f64,
    /// Solar constant in W/m2.
    pub solar_constant_w_m2: f64,
    /// Transmittance of a clear sky at the zenith.
    pub clear_sky_transmittance: f64,
    /// The storm schedule.
    pub storm: WeatherConfig,
    /// Median radius of a storm in m.
    pub storm_radius_median_m: f64,
    /// Log-normal sigma of the storm radius.
    pub storm_radius_sigma_ln: f64,
    /// Cloudbursts.
    pub cloudburst: CloudburstConfig,
    /// Droughts.
    pub drought: DroughtConfig,
    /// Annual precipitation in mm that scales the intensity of events by one.
    pub wetness_reference_mm: f64,
    /// Ticks between updates of the grid.
    pub update_interval_ticks: u32,
    /// The surface wind (optional in the data file: the defaults of [`WindConfig`]).
    #[serde(default)]
    pub wind: WindConfig,
}

impl ClimateConfig {
    /// The climate data bundled with the game (`assets/data/climate.ron`).
    pub fn bundled() -> Result<Self, ClimateError> {
        Self::from_ron(BUNDLED)
    }

    /// Parses and checks a climate data file.
    pub fn from_ron(text: &str) -> Result<Self, ClimateError> {
        let cfg: Self = ron::from_str(text).map_err(|e| ClimateError::Parse(e.to_string()))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Checks the values.
    pub fn validate(&self) -> Result<(), ClimateError> {
        let bad = |m: &str| Err(ClimateError::Invalid(m.to_owned()));
        if !(self.year_days > 0.0 && self.day_length_s > 0.0) {
            return bad("year_days and day_length_s must be positive");
        }
        if !(0.0..=90.0).contains(&self.axial_tilt_deg) {
            return bad("axial_tilt_deg must be within 0..=90");
        }
        if self.annual_amplitude_k.is_empty()
            || self.annual_amplitude_k.windows(2).any(|w| w[1].0 <= w[0].0)
        {
            return bad("annual_amplitude_k needs ascending latitudes");
        }
        if !(self.vapour_scale_height_m > 0.0
            && self.vapour_exchange_time_s > 0.0
            && self.cloud_conversion_time_s > 0.0
            && self.cloud_threshold_mm >= 0.0
            && self.cloud_full_mm > 0.0
            && self.anomaly_relax_time_s > 0.0
            && self.rh_precipitation_scale_mm > 0.0
            && self.wetness_reference_mm > 0.0
            && self.evaporation_time_scale >= 0.0
            && self.degree_day_mm_per_k_day >= 0.0)
        {
            return bad("time constants and scales must be positive");
        }
        if !(0.0..=1.0).contains(&self.rh_dry)
            || !(0.0..=1.0).contains(&self.rh_wet)
            || self.rh_dry > self.rh_wet
        {
            return bad("rh_dry and rh_wet must satisfy 0 <= dry <= wet <= 1");
        }
        if self.snow_below_k > self.rain_above_k {
            return bad("snow_below_k must not exceed rain_above_k");
        }
        if self.update_interval_ticks == 0 {
            return bad("update_interval_ticks must be positive");
        }
        let d = &self.drought;
        if !(d.rain_factor >= 0.0 && d.humidity_factor > 0.0 && d.evaporation_factor >= 0.0) {
            return bad("drought factors out of range");
        }
        if self.storm.storm_interval_mean_days <= 0.0
            || self.storm.duration_h_median <= 0.0
            || self.storm.day_length_s <= 0.0
        {
            return bad("storm schedule values must be positive");
        }
        self.wind.validate()
    }

    /// Latitude in degrees at the world position `z_m` of a world that is `size_z_m` deep.
    pub fn latitude_at(&self, z_m: f64, size_z_m: f64) -> f64 {
        let f = (z_m / size_z_m.max(1.0)).clamp(0.0, 1.0);
        self.latitude_north_deg + (self.latitude_south_deg - self.latitude_north_deg) * f
    }

    /// Half the annual temperature range in K at a latitude (linear in the table by absolute
    /// latitude, constant beyond its ends).
    pub fn annual_amplitude_at(&self, latitude_deg: f64) -> f64 {
        let t = &self.annual_amplitude_k;
        let l = latitude_deg.abs();
        if l <= t[0].0 {
            return t[0].1;
        }
        for w in t.windows(2) {
            if l <= w[1].0 {
                let f = (l - w[0].0) / (w[1].0 - w[0].0);
                return w[0].1 + (w[1].1 - w[0].1) * f;
            }
        }
        t[t.len() - 1].1
    }

    /// Game seconds per physical second divided... the factor of the processes that run at game
    /// time: `86400 / day_length_s` (36 for a 40-minute day).
    pub fn game_time_factor(&self) -> f64 {
        86_400.0 / self.day_length_s
    }

    /// Length of a year in seconds.
    pub fn year_s(&self) -> f64 {
        self.year_days * self.day_length_s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_data_parses_and_validates() {
        let c = ClimateConfig::bundled().expect("bundled climate data");
        assert_eq!(c.year_days, 120.0);
        assert_eq!(c.day_length_s, 2400.0);
        assert!((c.game_time_factor() - 36.0).abs() < 1e-12);
        assert_eq!(c.year_s(), 288_000.0);
        // The storm of the data file equals the built-in default of the hydro fallback.
        assert_eq!(c.storm, WeatherConfig::default());
        assert_eq!(c.wind, WindConfig::default());
    }

    #[test]
    fn the_wind_section_may_be_left_out_but_is_checked() {
        let without = BUNDLED.replace("wind: (", "unused_wind: (");
        assert!(
            ClimateConfig::from_ron(&without).is_err(),
            "unknown fields are refused"
        );
        let start = BUNDLED.find("    wind: (").expect("wind section");
        let end = start
            + BUNDLED[start..]
                .find("\n    ),")
                .expect("end of the section")
            + 7;
        let trimmed = format!("{}{}", &BUNDLED[..start], &BUNDLED[end..]);
        let c = ClimateConfig::from_ron(&trimmed).expect("defaults fill in");
        assert_eq!(c.wind, WindConfig::default());
        let wild = BUNDLED.replace("max_wind_m_s: 25.0", "max_wind_m_s: -1.0");
        assert!(ClimateConfig::from_ron(&wild).is_err());
    }

    #[test]
    fn amplitude_interpolates() {
        let c = ClimateConfig::bundled().expect("data");
        assert!((c.annual_amplitude_at(0.0) - 1.0).abs() < 1e-12);
        assert!((c.annual_amplitude_at(-22.5) - 5.0).abs() < 1e-12);
        assert!((c.annual_amplitude_at(60.0) - 14.0).abs() < 1e-12);
        assert!((c.annual_amplitude_at(95.0) - 15.0).abs() < 1e-12);
    }

    #[test]
    fn latitude_runs_north_to_south() {
        let c = ClimateConfig::bundled().expect("data");
        assert!((c.latitude_at(0.0, 4000.0) - 58.0).abs() < 1e-12);
        assert!((c.latitude_at(4000.0, 4000.0) - 32.0).abs() < 1e-12);
    }
}
