//! The bridge from the climate to the smooth renderer's weather and season
//! ([`cw_render_smooth::weather`]): the precipitation at the camera split into rain and snow by
//! the climate's temperature ramp, the snow on the ground, the freezing level from the sea-level
//! air temperature and the lapse rate, and the day of the year. Without a climate (the lab) the
//! weather is dry high summer.
//!
//! `--set weather_rain=..`, `weather_snow=..`, `weather_wetness=..`, `weather_snow_cover=..`
//! (0 to 1), `weather_snow_line=..` (m) and `season_day=..` (days since the March equinox) replace
//! what the climate says; the debug panel has the same switches, so every weather can be scrubbed
//! interactively and captured in screenshots.

use crate::sim_climate::ClimateTool;
use crate::sim_hydro::override_value;
use cw_render_smooth::weather::{RAIN_SCALE_MM_H, WeatherInput, WeatherOverrides, WeatherState};
use cw_sim_climate::{ClimateConfig, ClimateSnapshot, snow_fraction};

/// `--set` key: rain intensity, 0 to 1.
pub const RAIN_KEY: &str = "weather_rain";
/// `--set` key: snowfall intensity, 0 to 1.
pub const SNOW_KEY: &str = "weather_snow";
/// `--set` key: surface wetness, 0 to 1.
pub const WETNESS_KEY: &str = "weather_wetness";
/// `--set` key: snow cover of the ground, 0 to 1.
pub const SNOW_COVER_KEY: &str = "weather_snow_cover";
/// `--set` key: snow line, m (world height).
pub const SNOW_LINE_KEY: &str = "weather_snow_line";
/// `--set` key: day of the year the foliage shows (days since the March equinox).
pub const SEASON_DAY_KEY: &str = "season_day";

/// All `--set` keys of this module (so the render settings parser skips them).
pub const KEYS: [&str; 6] = [
    RAIN_KEY,
    SNOW_KEY,
    WETNESS_KEY,
    SNOW_COVER_KEY,
    SNOW_LINE_KEY,
    SEASON_DAY_KEY,
];

/// What the bridge needs of the climate: its configuration (rain and snow temperatures, melting
/// point, lapse rate) and the world's sea level.
#[derive(Clone, Copy, Debug)]
pub struct ClimateParams<'a> {
    /// The climate configuration.
    pub cfg: &'a ClimateConfig,
    /// World height of sea level, m.
    pub sea_level_y_m: f64,
}

impl ClimateParams<'_> {
    /// World height of the freezing level for a sea-level air temperature (`None` without a
    /// lapse rate).
    pub fn snow_line_y_m(&self, sea_level_k: f64) -> Option<f32> {
        let lapse = self.cfg.lapse_rate_k_per_m;
        (lapse > 1.0e-6 && sea_level_k.is_finite())
            .then(|| (self.sea_level_y_m + (sea_level_k - self.cfg.melt_above_k) / lapse) as f32)
    }
}

/// The weather at the camera from the climate (dry high summer without one), before overrides.
pub fn from_climate(
    snapshot: Option<&ClimateSnapshot>,
    params: Option<ClimateParams<'_>>,
    camera_m: (f64, f64),
    time_s: f64,
) -> WeatherInput {
    let mut input = WeatherInput {
        time_s,
        ..WeatherInput::default()
    };
    let (Some(s), Some(p)) = (snapshot, params) else {
        return input;
    };
    input.day_of_year = s.day_of_year as f32;
    input.year_days = s.year_days as f32;
    input.snow_line_y_m = s.ambient_sea_level_k.and_then(|t| p.snow_line_y_m(t));
    if let Some(r) = s.reading_at(camera_m.0, camera_m.1) {
        let total = f64::from(r.precipitation_mm_h.max(0.0));
        let share = snow_fraction(p.cfg, f64::from(r.temperature_k));
        input.rain_mm_h = (total * (1.0 - share)) as f32;
        input.snow_mm_h = (total * share) as f32;
        input.snow_depth_mm = Some(r.snow_mm.max(0.0));
    }
    input
}

/// Air temperature of a mild summer day, where no climate runs (the lab), deg C.
const SUMMER_AIR_C: f32 = 20.0;
/// 0 deg C in kelvin.
const ZERO_C_K: f32 = 273.15;

/// The air temperature at a place, deg C: that of the climate's block, a summer day's without
/// a climate.
pub fn air_temperature_c(snapshot: Option<&ClimateSnapshot>, at_m: (f64, f64)) -> f32 {
    snapshot
        .and_then(|s| s.reading_at(at_m.0, at_m.1))
        .map_or(SUMMER_AIR_C, |r| r.temperature_k - ZERO_C_K)
}

/// The weather a body stands in at a place: the wind near the ground and the rain of the climate
/// (none without one), with the rain of `--set weather_rain` instead if given. It runs in the
/// ticks of the simulation, so it depends on neither the frames nor the debug panel.
pub fn on_the_body(
    climate: Option<&ClimateTool>,
    overrides: &[(String, f32)],
) -> impl Fn(f64, f64) -> cw_game::Weather + Send + 'static {
    let climate = climate.map(|c| {
        let p = c.weather_params();
        (c.handle.clone(), p.cfg.clone(), p.sea_level_y_m)
    });
    // The inverse of the renderer's intensity of a rain rate; a full 1 has none.
    let forced = override_value(overrides, RAIN_KEY)
        .map(|i| -RAIN_SCALE_MM_H * (1.0 - i.clamp(0.0, 0.99)).ln());
    move |x_m, z_m| {
        let mut weather = cw_game::Weather::default();
        if let Some((handle, cfg, sea_level_y_m)) = &climate {
            let (snapshot, params) = (
                handle.snapshot(),
                ClimateParams {
                    cfg,
                    sea_level_y_m: *sea_level_y_m,
                },
            );
            let at = (x_m, z_m);
            weather.rain_mm_h = from_climate(Some(&snapshot), Some(params), at, 0.0).rain_mm_h;
            let [x, z] = crate::vegetation::surface_wind_m_s(Some(&snapshot), at, [0.0; 2]);
            weather.wind_m_s = x.hypot(z);
        }
        weather.rain_mm_h = forced.unwrap_or(weather.rain_mm_h);
        weather
    }
}

/// The overrides of the command line and the debug panel, applied to every frame's input.
#[derive(Clone, Debug, Default)]
pub struct WeatherBridge {
    overrides: WeatherOverrides,
    season_day: Option<f32>,
}

impl WeatherBridge {
    /// The bridge with the `--set` overrides of [`KEYS`].
    pub fn from_overrides(overrides: &[(String, f32)]) -> Self {
        let get = |k| override_value(overrides, k);
        Self {
            overrides: WeatherOverrides {
                rain: get(RAIN_KEY),
                snow: get(SNOW_KEY),
                wetness: get(WETNESS_KEY),
                snow_cover: get(SNOW_COVER_KEY),
                snow_line_y_m: get(SNOW_LINE_KEY),
            },
            season_day: get(SEASON_DAY_KEY),
        }
    }

    /// `input` with the overrides applied.
    pub fn apply(&self, mut input: WeatherInput) -> WeatherInput {
        input.overrides = self.overrides;
        if let Some(day) = self.season_day {
            input.day_of_year = day;
        }
        input
    }

    /// The debug section: what the renderer draws, and a switch and slider per override.
    pub fn ui(&mut self, ui: &mut egui::Ui, state: WeatherState) {
        egui::CollapsingHeader::new("Weather & Season")
            .default_open(false)
            .show(ui, |ui| {
                ui.label(format!(
                    "rain {:.2}  snow {:.2}  wet {:.2}  cover {:.2}",
                    state.rain_intensity, state.snow_intensity, state.wetness, state.snow_cover
                ));
                ui.label(format!(
                    "season {:.2} of the year, snow line {}",
                    state.season_phase,
                    if state.snow_line_y_m >= cw_render_smooth::weather::NO_SNOW_LINE_M {
                        "none".to_owned()
                    } else {
                        format!("{:.0} m", state.snow_line_y_m)
                    }
                ));
                let o = &mut self.overrides;
                override_slider(ui, "rain", &mut o.rain, 0.0..=1.0, 1.0);
                override_slider(ui, "snowfall", &mut o.snow, 0.0..=1.0, 1.0);
                override_slider(ui, "wetness", &mut o.wetness, 0.0..=1.0, 1.0);
                override_slider(ui, "snow cover", &mut o.snow_cover, 0.0..=1.0, 1.0);
                override_slider(
                    ui,
                    "snow line m",
                    &mut o.snow_line_y_m,
                    -50.0..=600.0,
                    120.0,
                );
                override_slider(
                    ui,
                    "season day",
                    &mut self.season_day,
                    0.0..=365.0,
                    cw_render_smooth::weather::DEFAULT_SEASON_DAY,
                );
            });
    }
}

/// A checkbox that turns an override on (at `default`) or off, and its slider while on.
fn override_slider(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut Option<f32>,
    range: std::ops::RangeInclusive<f32>,
    default: f32,
) {
    ui.horizontal(|ui| {
        let mut on = value.is_some();
        if ui.checkbox(&mut on, label).changed() {
            *value = on.then_some(default);
        }
        if let Some(v) = value.as_mut() {
            ui.add(egui::Slider::new(v, range));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_sim_climate::BlockReading;

    fn config() -> ClimateConfig {
        let mut cfg = ClimateConfig::bundled().expect("bundled climate");
        cfg.lapse_rate_k_per_m = 0.0065;
        cfg
    }

    fn snapshot(temperature_k: f32, precipitation_mm_h: f32, snow_mm: f32) -> ClimateSnapshot {
        let blocks = (4, 4);
        ClimateSnapshot {
            tick: 1,
            time_s: 0.0,
            game_day: 0.0,
            synoptic_wind_xz: [0.0; 2],
            day_of_year: 200.0,
            hour: 12.0,
            season: "autumn",
            year_days: 365.0,
            window: None,
            block0: (0, 0),
            blocks,
            readings: vec![
                BlockReading {
                    temperature_k,
                    precipitation_mm_h,
                    snow_mm,
                    ..BlockReading::default()
                };
                (blocks.0 * blocks.1) as usize
            ],
            ledger: Default::default(),
            stores: Default::default(),
            ambient_sea_level_k: Some(config().melt_above_k + 6.5),
        }
    }

    #[test]
    fn without_a_climate_it_is_dry_summer() {
        let i = from_climate(None, None, (0.0, 0.0), 3.0);
        assert_eq!(i.rain_mm_h, 0.0);
        assert_eq!(i.snow_depth_mm, None);
        assert_eq!(i.time_s, 3.0);
        assert_eq!(i.day_of_year, cw_render_smooth::weather::DEFAULT_SEASON_DAY);
    }

    #[test]
    fn the_air_is_as_warm_as_the_climate_says_and_mild_without_one() {
        assert_eq!(air_temperature_c(None, (0.0, 0.0)), SUMMER_AIR_C);
        let winter = snapshot(263.15, 0.0, 0.0);
        let at = air_temperature_c(Some(&winter), (1.0, 1.0));
        assert!((at + 10.0).abs() < 0.01, "{at}");
        let outside = air_temperature_c(Some(&winter), (1.0e7, 1.0e7));
        assert_eq!(outside, SUMMER_AIR_C);
    }

    #[test]
    fn the_temperature_splits_rain_from_snow() {
        let cfg = config();
        let p = ClimateParams {
            cfg: &cfg,
            sea_level_y_m: 20.0,
        };
        let warm = from_climate(Some(&snapshot(290.0, 6.0, 0.0)), Some(p), (10.0, 10.0), 0.0);
        assert_eq!((warm.rain_mm_h, warm.snow_mm_h), (6.0, 0.0));
        let cold = from_climate(
            Some(&snapshot(240.0, 6.0, 40.0)),
            Some(p),
            (10.0, 10.0),
            0.0,
        );
        assert_eq!((cold.rain_mm_h, cold.snow_mm_h), (0.0, 6.0));
        assert_eq!(cold.snow_depth_mm, Some(40.0));
        assert_eq!(cold.day_of_year, 200.0);
        // 6.5 K above melting at sea level: the freezing level is 1000 m above it.
        assert!((cold.snow_line_y_m.unwrap_or(0.0) - 1020.0).abs() < 0.05);
        // Outside the window: no precipitation, no snow depth.
        let away = from_climate(
            Some(&snapshot(240.0, 6.0, 40.0)),
            Some(p),
            (9.0e5, 0.0),
            0.0,
        );
        assert_eq!((away.snow_mm_h, away.snow_depth_mm), (0.0, None));
    }

    #[test]
    fn overrides_replace_the_climate() {
        let set = |k: &str, v: f32| (k.to_owned(), v);
        let b = WeatherBridge::from_overrides(&[
            set(RAIN_KEY, 1.0),
            set(SEASON_DAY_KEY, 200.0),
            set(SNOW_LINE_KEY, 90.0),
        ]);
        let i = b.apply(WeatherInput::default());
        assert_eq!(i.overrides.rain, Some(1.0));
        assert_eq!(i.overrides.snow, None);
        assert_eq!(i.overrides.snow_line_y_m, Some(90.0));
        assert_eq!(i.day_of_year, 200.0);
        let none = WeatherBridge::from_overrides(&[]).apply(WeatherInput::default());
        assert_eq!(none, WeatherInput::default());
    }

    #[test]
    fn the_rain_of_the_command_line_falls_on_the_body_and_the_lab_is_calm() {
        let calm = on_the_body(None, &[])(3.0, 4.0);
        assert_eq!(calm, cw_game::Weather::default());
        let rain = |i| on_the_body(None, &[(RAIN_KEY.to_owned(), i)])(0.0, 0.0).rain_mm_h;
        assert_eq!(rain(0.0), 0.0);
        let shown = cw_render_smooth::weather::rain_intensity(rain(0.5));
        assert!((shown - 0.5).abs() < 1e-6, "{shown}");
        assert!(rain(1.0).is_finite() && rain(1.0) > rain(0.9));
    }
}
