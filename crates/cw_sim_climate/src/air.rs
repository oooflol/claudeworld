//! Sun, air and water vapour: the closed-form physics of the climate model, and the
//! [`Climatology`] that supplies the place-dependent annual means.

use crate::config::ClimateConfig;

/// Specific gas constant of water vapour in J/(kg K) (R / M with M = 18.015 g/mol).
pub const VAPOUR_GAS_CONSTANT_J_KGK: f64 = 461.5;
/// Freezing point of water in K.
pub const FREEZING_POINT_K: f64 = 273.15;

/// The annual means of a place, from the world plan (or constants in tests). Positions are world
/// metres.
pub trait Climatology: Send + Sync {
    /// Annual mean air temperature at the ground in K.
    fn mean_temperature_k(&self, x_m: f64, z_m: f64) -> f64;
    /// Annual precipitation in mm per year.
    fn annual_precipitation_mm(&self, x_m: f64, z_m: f64) -> f64;
    /// Latitude in degrees (positive north).
    fn latitude_deg(&self, x_m: f64, z_m: f64) -> f64;
    /// Ground height in metres (absolute, the world's y).
    fn ground_height_m(&self, x_m: f64, z_m: f64) -> f64;
    /// World height of sea level in metres.
    fn sea_level_y_m(&self) -> f64;
}

/// The same climate everywhere (tests, scripted scenes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UniformClimatology {
    /// Annual mean temperature in K.
    pub temperature_k: f64,
    /// Annual precipitation in mm.
    pub precipitation_mm: f64,
    /// Latitude in degrees.
    pub latitude_deg: f64,
    /// Ground height in m.
    pub ground_height_m: f64,
    /// Sea level in m.
    pub sea_level_y_m: f64,
}

impl Default for UniformClimatology {
    fn default() -> Self {
        Self {
            temperature_k: 283.0,
            precipitation_mm: 800.0,
            latitude_deg: 45.0,
            ground_height_m: 80.0,
            sea_level_y_m: 80.0,
        }
    }
}

impl Climatology for UniformClimatology {
    fn mean_temperature_k(&self, _x_m: f64, _z_m: f64) -> f64 {
        self.temperature_k
    }
    fn annual_precipitation_mm(&self, _x_m: f64, _z_m: f64) -> f64 {
        self.precipitation_mm
    }
    fn latitude_deg(&self, _x_m: f64, _z_m: f64) -> f64 {
        self.latitude_deg
    }
    fn ground_height_m(&self, _x_m: f64, _z_m: f64) -> f64 {
        self.ground_height_m
    }
    fn sea_level_y_m(&self) -> f64 {
        self.sea_level_y_m
    }
}

/// Position in the year and in the day.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolarTime {
    /// Days since the March equinox, within `0..year_days`.
    pub day_of_year: f64,
    /// Solar hour, within `0..24` (12 = solar noon).
    pub hour: f64,
}

impl SolarTime {
    /// The time of the year and day at `t_s` simulated seconds since the start of the clock
    /// (the clock starts at `start_day` and `start_hour`).
    pub fn at(cfg: &ClimateConfig, t_s: f64) -> Self {
        let days = t_s / cfg.day_length_s + cfg.start_day + cfg.start_hour / 24.0;
        Self {
            day_of_year: days.rem_euclid(cfg.year_days),
            hour: (days.rem_euclid(1.0)) * 24.0,
        }
    }

    /// Declination of the sun in radians: `eps sin(2 pi d / Y)` (day 0 is the March equinox).
    pub fn declination_rad(&self, cfg: &ClimateConfig) -> f64 {
        cfg.axial_tilt_deg.to_radians()
            * (std::f64::consts::TAU * self.day_of_year / cfg.year_days).sin()
    }

    /// Sine of the elevation of the sun at a latitude: `sin(phi) sin(delta) + cos(phi) cos(delta)
    /// cos(h)` with the hour angle `h` of the solar hour.
    pub fn sin_elevation(&self, cfg: &ClimateConfig, latitude_deg: f64) -> f64 {
        let phi = latitude_deg.to_radians();
        let delta = self.declination_rad(cfg);
        let h = std::f64::consts::TAU * (self.hour / 24.0 - 0.5);
        phi.sin() * delta.sin() + phi.cos() * delta.cos() * h.cos()
    }

    /// Phase of the year for the seasonal temperature: the warmest day of the northern
    /// hemisphere is a quarter of a year plus the lag after the equinox.
    pub fn season_cos(&self, cfg: &ClimateConfig) -> f64 {
        let peak = cfg.year_days * (0.25 + cfg.warmest_lag_fraction);
        (std::f64::consts::TAU * (self.day_of_year - peak) / cfg.year_days).cos()
    }

    /// Phase of the day for the daily temperature.
    pub fn day_cos(&self, cfg: &ClimateConfig) -> f64 {
        (std::f64::consts::TAU * (self.hour - cfg.daily_peak_hour) / 24.0).cos()
    }

    /// Name of the season at a latitude (northern hemisphere: spring after the March equinox).
    pub fn season_name(&self, cfg: &ClimateConfig, latitude_deg: f64) -> &'static str {
        let mut q = (self.day_of_year / (cfg.year_days * 0.25)).floor() as i32;
        if latitude_deg < 0.0 {
            q += 2;
        }
        ["spring", "summer", "autumn", "winter"][q.rem_euclid(4) as usize]
    }
}

/// Saturation vapour density in kg/m3 at `t_k` (the Magnus pressure over `R_v T`).
pub fn saturation_vapour_density_kg_m3(cfg: &ClimateConfig, t_k: f64) -> f64 {
    let t_c = t_k - FREEZING_POINT_K;
    let e_s = cfg.magnus_a_pa * (cfg.magnus_b * t_c / (t_c + cfg.magnus_c_k)).exp();
    e_s / (VAPOUR_GAS_CONSTANT_J_KGK * t_k)
}

/// The most vapour a column of air holds at `t_k`, as a depth of liquid water in mm (kg/m2).
pub fn saturation_column_mm(cfg: &ClimateConfig, t_k: f64) -> f64 {
    saturation_vapour_density_kg_m3(cfg, t_k) * cfg.vapour_scale_height_m
}

/// Share of precipitation that falls as snow at `t_k`: 1 below `snow_below_k`, 0 above
/// `rain_above_k`, linear in between.
pub fn snow_fraction(cfg: &ClimateConfig, t_k: f64) -> f64 {
    if t_k <= cfg.snow_below_k {
        1.0
    } else if t_k >= cfg.rain_above_k {
        0.0
    } else {
        (cfg.rain_above_k - t_k) / (cfg.rain_above_k - cfg.snow_below_k)
    }
}

/// Fraction of the sky covered by cloud for a cloud column of `cloud_mm`.
pub fn cloud_fraction(cfg: &ClimateConfig, cloud_mm: f64) -> f64 {
    (cloud_mm / cfg.cloud_full_mm).clamp(0.0, 1.0)
}

/// Relative humidity of the outside air for a place with `precipitation_mm` per year.
pub fn outside_humidity(cfg: &ClimateConfig, precipitation_mm: f64) -> f64 {
    cfg.rh_dry
        + (cfg.rh_wet - cfg.rh_dry)
            * (1.0 - (-precipitation_mm.max(0.0) / cfg.rh_precipitation_scale_mm).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> ClimateConfig {
        ClimateConfig::bundled().expect("data")
    }

    #[test]
    fn saturation_matches_known_values() {
        let c = cfg();
        // 17.3 g/m3 at 20 C and 4.85 g/m3 at 0 C (Smithsonian tables).
        let at20 = saturation_vapour_density_kg_m3(&c, 293.15) * 1000.0;
        let at0 = saturation_vapour_density_kg_m3(&c, 273.15) * 1000.0;
        assert!((at20 / 17.3 - 1.0).abs() < 0.02, "{at20}");
        assert!((at0 / 4.85 - 1.0).abs() < 0.02, "{at0}");
        // The column holds some tens of mm at 15 C, as real precipitable water does.
        let col = saturation_column_mm(&c, 288.15);
        assert!((15.0..40.0).contains(&col), "{col}");
    }

    #[test]
    fn magnus_constants_equal_the_water_material() {
        let reg = cw_data::MaterialRegistry::load_bundled().expect("materials");
        let water = reg
            .iter()
            .find(|(_, m)| m.name == "water")
            .map(|(_, m)| m.clone())
            .expect("water");
        let curve = water.thermal.vapour_pressure.expect("curve");
        let c = cfg();
        assert_eq!(curve.a_pa, c.magnus_a_pa as f32);
        assert_eq!(curve.b, c.magnus_b as f32);
        assert_eq!(curve.c_k, c.magnus_c_k as f32);
    }

    #[test]
    fn sun_follows_the_seasons() {
        let c = cfg();
        // Noon at 45 N: the sun is highest at the summer solstice (day 30), lowest at the winter
        // solstice (day 90).
        let noon = |day: f64| SolarTime {
            day_of_year: day,
            hour: 12.0,
        };
        let el = |day: f64| noon(day).sin_elevation(&c, 45.0).asin().to_degrees();
        assert!((el(30.0) - (90.0 - 45.0 + 23.44)).abs() < 0.01);
        assert!((el(90.0) - (90.0 - 45.0 - 23.44)).abs() < 0.01);
        assert!((el(0.0) - 45.0).abs() < 0.01, "equinox");
        // Midnight: the sun is below the horizon.
        let midnight = SolarTime {
            day_of_year: 30.0,
            hour: 0.0,
        };
        assert!(midnight.sin_elevation(&c, 45.0) < 0.0);
    }

    #[test]
    fn clock_and_seasons() {
        let c = cfg();
        let t0 = SolarTime::at(&c, 0.0);
        assert!((t0.day_of_year - 35.0 - 9.0 / 24.0).abs() < 1e-9);
        assert!((t0.hour - 9.0).abs() < 1e-9);
        // One day later: same hour, next day.
        let t1 = SolarTime::at(&c, c.day_length_s);
        assert!((t1.hour - 9.0).abs() < 1e-9);
        assert!((t1.day_of_year - t0.day_of_year - 1.0).abs() < 1e-9);
        // One year later: same.
        let t2 = SolarTime::at(&c, c.year_s());
        assert!((t2.day_of_year - t0.day_of_year).abs() < 1e-6);
        assert_eq!(t0.season_name(&c, 45.0), "summer");
        assert_eq!(t0.season_name(&c, -45.0), "winter");
    }

    #[test]
    fn snow_fraction_is_a_ramp() {
        let c = cfg();
        assert_eq!(snow_fraction(&c, 260.0), 1.0);
        assert_eq!(snow_fraction(&c, 280.0), 0.0);
        let mid = snow_fraction(&c, 0.5 * (c.snow_below_k + c.rain_above_k));
        assert!((mid - 0.5).abs() < 1e-12);
    }
}
