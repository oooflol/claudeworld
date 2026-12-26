//! App side of the climate (`cw_sim_climate`): the plan as its climatology, registration, the
//! debug section with the climate at the player and a map of the blocks, and the save of its
//! state next to the world.

use anyhow::{Context, Result};
use cw_sim::ClimatePort;
use cw_sim_climate::{
    Climate, ClimateConfig, ClimateHandle, ClimateSnapshot, Climatology, WeatherConfig,
};
use cw_worldgen::WorldPlan;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// `--set` key: 1 turns the climate off (the hydro then uses its own storm schedule and the
/// atmosphere a constant ambient air).
pub const OFF_KEY: &str = "climate_off";
/// `--set` key: day of the year (0 to 120, from the March equinox) at which a new world starts.
pub const DAY_KEY: &str = "climate_day";
/// `--set` key: solar hour (0 to 24) at which a new world starts.
pub const HOUR_KEY: &str = "climate_hour";
/// `--set` key: climate map from the start (1 temperature, 2 humidity, 3 precipitation, 4 snow).
pub const MAP_KEY: &str = "climate_map";

/// All `--set` keys of this module (so the render settings parser skips them).
pub const KEYS: [&str; 12] = [
    OFF_KEY,
    DAY_KEY,
    HOUR_KEY,
    MAP_KEY,
    "climate_idle",
    "climate_hydro",
    "climate_field",
    "climate_flows",
    "climate_align",
    "climate_window",
    "climate_atmos",
    "climate_ui",
];

/// Diagnostic switches (`--set climate_<name>=0` turns one coupling off while the climate stays
/// attached; `climate_idle=1` makes the climate subsystem do nothing). All couplings are on by
/// default.
pub fn coupling_on(overrides: &[(String, f32)], name: &str) -> bool {
    crate::sim_hydro::override_value(overrides, name).is_none_or(|v| v > 0.5)
}

/// File name inside the save directory.
const STATE_FILE: &str = "climate_state.bin";
/// Optional storm settings of a world (the file the hydro read before the climate existed).
const WEATHER_FILE: &str = "weather.ron";

/// The annual means of the world plan as the climate's climatology.
pub struct PlanClimatology {
    plan: Arc<WorldPlan>,
    cfg: ClimateConfig,
}

impl PlanClimatology {
    /// The plan seen with the latitudes of the climate data.
    pub fn new(plan: Arc<WorldPlan>, cfg: ClimateConfig) -> Self {
        Self { plan, cfg }
    }
}

impl Climatology for PlanClimatology {
    fn mean_temperature_k(&self, x_m: f64, z_m: f64) -> f64 {
        f64::from(self.plan.temperature_k(x_m as f32, z_m as f32))
    }

    fn annual_precipitation_mm(&self, x_m: f64, z_m: f64) -> f64 {
        f64::from(self.plan.precipitation_mm(x_m as f32, z_m as f32))
    }

    fn latitude_deg(&self, _x_m: f64, z_m: f64) -> f64 {
        self.cfg
            .latitude_at(z_m, f64::from(self.plan.config().size_m.1))
    }

    fn ground_height_m(&self, x_m: f64, z_m: f64) -> f64 {
        f64::from(self.plan.height_m(x_m as f32, z_m as f32))
    }

    fn sea_level_y_m(&self) -> f64 {
        f64::from(self.plan.config().sea_level_m)
    }
}

/// The climate as the app uses it.
pub struct ClimateTool {
    /// Thread-safe handle.
    pub handle: ClimateHandle,
    state_path: PathBuf,
    player_m: (f64, f64),
    map_mode: u8,
    texture: Option<egui::TextureHandle>,
    texture_tick: u64,
    cfg: ClimateConfig,
    /// World height of sea level, m.
    sea_level_y_m: f64,
    /// North to south size of the world, m.
    size_z_m: f64,
    /// `--set climate_ui=0`: the frame thread does nothing for the climate (diagnostic).
    frame_on: bool,
}

/// The climate subsystem, its tool and the port that connects it to the hydro and the
/// atmosphere.
pub struct Created {
    /// Register it before the hydro.
    pub subsystem: Climate,
    /// The app's side.
    pub tool: ClimateTool,
    /// To give to the hydro and the atmosphere.
    pub port: ClimatePort,
}

/// Creates the climate for the world in `dir`, or `None` when it is switched off. A world saved
/// before the climate existed has no state file and starts at the configured day.
pub fn create(
    seed: u64,
    dir: &Path,
    plan: Arc<WorldPlan>,
    overrides: &[(String, f32)],
    window_cells: u32,
    focus_m: (f64, f64),
) -> Result<Option<Created>> {
    if crate::sim_hydro::override_value(overrides, OFF_KEY).is_some_and(|v| v > 0.5) {
        return Ok(None);
    }
    let mut cfg = ClimateConfig::bundled().context("cannot load the climate data")?;
    if let Some(d) = crate::sim_hydro::override_value(overrides, DAY_KEY) {
        cfg.start_day = f64::from(d);
    }
    if let Some(h) = crate::sim_hydro::override_value(overrides, HOUR_KEY) {
        cfg.start_hour = f64::from(h);
    }
    // A `weather.ron` next to an older world (the storm schedule of the hydro) still sets the
    // storms.
    let weather_path = dir.join(WEATHER_FILE);
    if weather_path.exists() {
        let text = std::fs::read_to_string(&weather_path)
            .with_context(|| format!("cannot read {}", weather_path.display()))?;
        cfg.storm = ron::from_str::<WeatherConfig>(&text)
            .with_context(|| format!("cannot parse {}", weather_path.display()))?;
    }
    let sea_level_y_m = f64::from(plan.config().sea_level_m);
    let size_z_m = f64::from(plan.config().size_m.1);
    let climatology = Arc::new(PlanClimatology::new(plan, cfg.clone()));
    let (mut climate, handle) = Climate::new(cfg.clone(), climatology, seed);
    let port = ClimatePort::new();
    climate.set_port(port.clone());
    climate.set_own_window_cells(window_cells as i32);
    climate.set_idle(
        crate::sim_hydro::override_value(overrides, "climate_idle").is_some_and(|v| v > 0.5),
    );
    climate.set_focus(focus_m.0, focus_m.1);
    handle.set_focus(focus_m.0, focus_m.1);
    // `--set ambient_sea_level_c=C` (the M5 and M6 demos) is a climate override: a constant
    // climate with this air temperature at sea level.
    if let Some(c) = crate::sim_hydro::override_value(overrides, crate::sim_atmos::AMBIENT_C_KEY) {
        climate.set_fixed_sea_level_temperature_k(Some(273.15 + f64::from(c)));
        tracing::warn!(
            sea_level_c = c,
            "demo option ambient_sea_level_c: the climate is constant at this sea-level temperature"
        );
    }
    let state_path = dir.join(STATE_FILE);
    if state_path.exists() {
        let bytes = std::fs::read(&state_path)
            .with_context(|| format!("cannot read {}", state_path.display()))?;
        climate
            .load_state(&bytes)
            .with_context(|| format!("cannot parse {}", state_path.display()))?;
        tracing::info!(bytes = bytes.len(), "loaded the climate state");
    }
    let map_mode = crate::sim_hydro::override_value(overrides, MAP_KEY).map_or(0, |v| v as u8);
    Ok(Some(Created {
        subsystem: climate,
        tool: ClimateTool {
            handle,
            state_path,
            player_m: focus_m,
            map_mode,
            texture: None,
            texture_tick: u64::MAX,
            cfg,
            sea_level_y_m,
            size_z_m,
            frame_on: coupling_on(overrides, "climate_ui"),
        },
        port,
    }))
}

/// Colour of a value on a ramp from `lo` to `hi`: blue through white to red for temperature,
/// white to blue for the rest.
fn colour(mode: u8, r: &cw_sim_climate::BlockReading) -> [u8; 4] {
    let ramp = |t: f32, a: [f32; 3], b: [f32; 3]| -> [u8; 4] {
        let t = t.clamp(0.0, 1.0);
        let c = |i: usize| ((a[i] + (b[i] - a[i]) * t) * 255.0) as u8;
        [c(0), c(1), c(2), 255]
    };
    match mode {
        1 => {
            // 243 K (blue) to 313 K (red).
            let t = (r.temperature_k - 243.0) / 70.0;
            if t < 0.5 {
                ramp(t * 2.0, [0.1, 0.2, 0.9], [1.0, 1.0, 1.0])
            } else {
                ramp(t * 2.0 - 1.0, [1.0, 1.0, 1.0], [0.9, 0.15, 0.1])
            }
        }
        2 => ramp(r.relative_humidity, [1.0, 1.0, 0.9], [0.1, 0.3, 0.8]),
        3 => ramp(
            r.precipitation_mm_h / 40.0,
            [0.95, 0.95, 0.95],
            [0.05, 0.15, 0.7],
        ),
        _ => ramp(r.snow_mm / 100.0, [0.25, 0.4, 0.2], [1.0, 1.0, 1.0]),
    }
}

/// The wind readout: speed and the compass point it blows from, here and over the window.
fn wind_text(here: Option<[f32; 2]>, synoptic: [f32; 2]) -> String {
    let one = |w: [f32; 2]| {
        format!(
            "{:.1} m/s from {}",
            w[0].hypot(w[1]),
            cw_sim_climate::wind::compass_from(w)
        )
    };
    match here {
        Some(w) => format!("wind here: {}; synoptic {}", one(w), one(synoptic)),
        None => format!("wind: synoptic {}", one(synoptic)),
    }
}

impl ClimateTool {
    /// Once per rendered frame: tells the climate where the player is and writes the periodic
    /// checkpoint next to the autosave.
    pub fn frame(&mut self, camera_x_m: f64, camera_z_m: f64) {
        if !self.frame_on {
            return;
        }
        self.player_m = (camera_x_m, camera_z_m);
        self.handle.set_focus(camera_x_m, camera_z_m);
        if let Some(bytes) = self.handle.take_checkpoint()
            && let Err(e) = self.write_state(&bytes)
        {
            tracing::error!("cannot save the climate state: {e:#}");
        }
    }

    /// Writes the state file atomically.
    fn write_state(&self, bytes: &[u8]) -> Result<()> {
        let tmp = self.state_path.with_extension("bin.tmp");
        std::fs::write(&tmp, bytes).with_context(|| format!("cannot write {}", tmp.display()))?;
        std::fs::rename(&tmp, &self.state_path)
            .with_context(|| format!("cannot replace {}", self.state_path.display()))
    }

    /// What the renderer's weather bridge needs of the climate (see [`crate::weather`]).
    pub fn weather_params(&self) -> crate::weather::ClimateParams<'_> {
        crate::weather::ClimateParams {
            cfg: &self.cfg,
            sea_level_y_m: self.sea_level_y_m,
        }
    }

    /// Puts the sun of `settings` where the clock has it over world `z_m` (see
    /// [`crate::day_sun`]).
    pub fn move_sun(
        &self,
        sun: &mut crate::day_sun::DaySun,
        settings: &mut cw_render::RenderSettings,
        z_m: f64,
        display_tick: f64,
    ) {
        let latitude_deg = self.cfg.latitude_at(z_m, self.size_z_m);
        let snapshot = self.handle.snapshot();
        sun.frame(settings, &self.cfg, &snapshot, latitude_deg, display_tick);
    }

    /// Cloud water column (mm) at which a block counts as fully clouded.
    pub fn cloud_full_mm(&self) -> f64 {
        self.cfg.cloud_full_mm
    }

    /// Game days a picked berry bush takes to fruit again: one season.
    pub fn season_days(&self) -> f64 {
        self.cfg.year_days / 4.0
    }

    /// Asks for a checkpoint; call `save` after the next tick has run.
    pub fn request_save(&self) {
        self.handle.request_checkpoint();
    }

    /// Writes the checkpoint that `request_save` asked for.
    pub fn save(&self) -> Result<()> {
        let bytes = self
            .handle
            .take_checkpoint()
            .context("the climate produced no final state")?;
        self.write_state(&bytes)
    }

    fn map_image(&self, s: &ClimateSnapshot) -> Option<egui::ColorImage> {
        if s.blocks.0 <= 0 || s.blocks.1 <= 0 || s.readings.is_empty() {
            return None;
        }
        let (w, h) = (s.blocks.0 as usize, s.blocks.1 as usize);
        let mut rgba = Vec::with_capacity(w * h * 4);
        for r in &s.readings {
            rgba.extend_from_slice(&colour(self.map_mode, r));
        }
        Some(egui::ColorImage::from_rgba_unmultiplied([w, h], &rgba))
    }

    /// The "Climate" section of the debug window.
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        if !self.frame_on {
            return;
        }
        let s = self.handle.snapshot();
        ui.separator();
        let here = s.reading_at(self.player_m.0, self.player_m.1);
        let cfg = &self.cfg;
        ui.label(format!(
            "Climate: {} day {:.0} of {:.0}, {:02}:{:02}",
            s.season,
            s.day_of_year + 1.0,
            cfg.year_days,
            s.hour as u32,
            ((s.hour.fract()) * 60.0) as u32
        ));
        match here {
            Some(r) => ui.label(format!(
                "  here: {:.1} C, humidity {:.0} %, cloud {:.2} mm, rain {:.1} mm/h, snow {:.1} mm, sun {:.0} W/m2, evaporation demand {:.1} mm/day",
                f64::from(r.temperature_k) - 273.15,
                f64::from(r.relative_humidity) * 100.0,
                r.cloud_mm,
                r.precipitation_mm_h,
                r.snow_mm,
                r.insolation_w_m2,
                r.evaporation_mm_day
            )),
            None => ui.label("  here: outside the climate grid"),
        };
        ui.label(format!(
            "  {}",
            wind_text(here.map(|r| r.wind_xz), s.synoptic_wind_xz)
        ));
        let l = &s.ledger;
        let m3 = |hu: u64| hu as f64 * cw_sim::units::HU_M3;
        let ledger_ok =
            l.inflow_hu() as i128 - l.outflow_hu() as i128 == i128::from(s.stores.total_hu());
        ui.label(format!(
            "  water: vapour {:.1} m3, cloud {:.2} m3, snow {:.2} m3; rain to ground {:.1} m3, evaporated {:.2} m3, border net {:.1} m3, ledger {}",
            s.stores.vapour_hu as f64 * cw_sim::units::HU_M3,
            s.stores.cloud_hu as f64 * cw_sim::units::HU_M3,
            s.stores.snow_hu as f64 * cw_sim::units::HU_M3,
            m3(l.to_hydro_hu),
            m3(l.evaporated_hu),
            l.border_net_hu() as f64 * cw_sim::units::HU_M3,
            if ledger_ok { "exact" } else { "BROKEN" }
        ));
        ui.horizontal(|ui| {
            ui.label("Climate map:");
            for (label, mode) in [
                ("off", 0u8),
                ("temp", 1),
                ("humidity", 2),
                ("rain", 3),
                ("snow", 4),
            ] {
                if ui.selectable_label(self.map_mode == mode, label).clicked() {
                    self.map_mode = mode;
                    self.texture_tick = u64::MAX;
                }
            }
        });
        if self.map_mode > 0
            && let Some(image) = self.map_image(&s)
        {
            match self.texture.as_mut() {
                Some(tex) if self.texture_tick != s.tick => {
                    tex.set(image, egui::TextureOptions::NEAREST)
                }
                None => {
                    self.texture = Some(ui.ctx().load_texture(
                        "climate map",
                        image,
                        egui::TextureOptions::NEAREST,
                    ));
                }
                _ => {}
            }
            self.texture_tick = s.tick;
            if let Some(tex) = &self.texture {
                ui.image((tex.id(), egui::vec2(186.0, 186.0)));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_wind_readout_names_speed_and_origin() {
        assert_eq!(
            wind_text(Some([3.0, 4.0]), [2.0, 0.0]),
            "wind here: 5.0 m/s from NW; synoptic 2.0 m/s from W"
        );
        assert_eq!(
            wind_text(None, [0.0, 0.0]),
            "wind: synoptic 0.0 m/s from calm"
        );
    }
}
