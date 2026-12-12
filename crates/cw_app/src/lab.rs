//! `--lab`: the flora and fauna lab. A small diorama that boots in a fraction of a second, four
//! fixed camera presets, a time-of-day clock, one-key screenshots and the Lab panel.
//! Hot reload of data and shaders lives in [`crate::lab_reload`].

use crate::camera::FlyCamera;
use crate::sim_plants::PlantsTool;
use cw_core::glam::DVec3;
use cw_render::RenderSettings;
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// Time speed choices of the slider: multiples of the game clock.
pub const SPEEDS: [f64; 5] = [0.0, 1.0, 10.0, 60.0, 360.0];
/// Game seconds per real second at 1x (a 24 h day lasts 40 minutes).
const GAME_SECONDS_PER_SECOND: f64 = 36.0;
/// Time of day at start, hours.
const START_HOUR: f64 = 11.0;
/// Seconds between checks of the watched files in interactive mode.
const WATCH_INTERVAL: Duration = Duration::from_millis(500);
/// Where screenshots go.
pub const SHOT_DIR: &str = "target/lab";

/// A fixed view: eye (metres), yaw and pitch (degrees) and the sun (azimuth, elevation) if it
/// differs from the lab default.
struct Preset {
    eye_m: [f64; 3],
    yaw_deg: f32,
    pitch_deg: f32,
    sun: (f32, f32),
}

const DEFAULT_SUN: (f32, f32) = (215.0, 38.0);

const PRESETS: [Preset; 4] = [
    // 1: grass, wildflowers, a berry bush, soil, a tree crown and the outcrop in one view.
    Preset {
        eye_m: [9.5, 11.75, 24.5],
        yaw_deg: 25.0,
        pitch_deg: -6.0,
        sun: DEFAULT_SUN,
    },
    // 2: across the stream to the outcrop.
    Preset {
        eye_m: [17.0, 13.0, 10.0],
        yaw_deg: 75.0,
        pitch_deg: -14.0,
        sun: DEFAULT_SUN,
    },
    // 3: elevated three-quarter overview.
    Preset {
        eye_m: [2.0, 26.0, 0.0],
        yaw_deg: 40.0,
        pitch_deg: -27.0,
        sun: DEFAULT_SUN,
    },
    // 4: low sun raking over the meadow and the cliff.
    Preset {
        eye_m: [20.0, 12.0, 14.0],
        yaw_deg: 80.0,
        pitch_deg: -8.0,
        sun: (255.0, 6.0),
    },
];

/// Lab state: clock, requests from the panel and keys, and the last reload result.
pub struct LabState {
    /// Preset applied last (1 to 4).
    pub preset: u8,
    /// Index into [`SPEEDS`].
    pub speed_index: usize,
    /// The clock drives the sun while the speed is above zero.
    time_h: f64,
    /// A speed change the simulation has not been told about yet.
    pub(crate) speed_dirty: bool,
    /// A reload was requested (key, button or changed file).
    pub reload_requested: bool,
    /// A screenshot was requested.
    pub shot_requested: bool,
    /// Result of the last reload or screenshot, for the panel.
    pub status: String,
    /// Error of the last reload (shown in red until the next success).
    pub error: Option<String>,
    pub(crate) watch: Watch,
}

/// Newest modification times of the watched files, to notice edits.
#[derive(Default)]
pub(crate) struct Watch {
    pub(crate) last_check: Option<Instant>,
    pub(crate) stamp: Option<std::time::SystemTime>,
}

impl LabState {
    /// A lab at preset 1 and the start hour.
    pub fn new() -> Self {
        Self {
            preset: 1,
            speed_index: 0,
            time_h: START_HOUR,
            speed_dirty: true,
            reload_requested: false,
            shot_requested: false,
            status: String::new(),
            error: None,
            watch: Watch::default(),
        }
    }

    /// Moves the camera and sun to preset `n` (1 to 4; other values are ignored).
    pub fn apply_preset(&mut self, n: u8, camera: &mut FlyCamera, settings: &mut RenderSettings) {
        let Some(p) = usize::from(n).checked_sub(1).and_then(|i| PRESETS.get(i)) else {
            return;
        };
        *camera = FlyCamera::new(DVec3::from_array(p.eye_m), p.yaw_deg, p.pitch_deg);
        (settings.sun_azimuth_deg, settings.sun_elevation_deg) = p.sun;
        self.preset = n;
        // A preset sun is a fixed setting: the clock stops so it holds.
        self.speed_index = 0;
        self.speed_dirty = true;
        self.time_h = hour_for_elevation(p.sun.1);
    }

    /// Current time speed multiplier.
    pub fn speed(&self) -> f64 {
        SPEEDS[self.speed_index.min(SPEEDS.len() - 1)]
    }

    /// Advances the clock by `dt_s` real seconds and sets the sun from it (speed above zero).
    pub fn advance(&mut self, dt_s: f64, settings: &mut RenderSettings) {
        let speed = self.speed();
        if speed <= 0.0 {
            return;
        }
        self.time_h = (self.time_h + dt_s * speed * GAME_SECONDS_PER_SECOND / 3600.0) % 24.0;
        let f = self.time_h / 24.0;
        let phase = std::f64::consts::TAU * (f - 0.25);
        settings.sun_elevation_deg = (62.0 * phase.sin()) as f32;
        settings.sun_azimuth_deg = ((90.0 + 360.0 * (f - 0.25)).rem_euclid(360.0)) as f32;
    }

    /// Whether the watched files should be checked now (interactive mode, every 0.5 s).
    pub(crate) fn watch_due(&mut self) -> bool {
        let due = self
            .watch
            .last_check
            .is_none_or(|t| t.elapsed() >= WATCH_INTERVAL);
        if due {
            self.watch.last_check = Some(Instant::now());
        }
        due
    }

    /// The Lab panel, with the Plants & Soil section when the plants run.
    pub fn ui(
        &mut self,
        ctx: &egui::Context,
        camera: &mut FlyCamera,
        settings: &mut RenderSettings,
        plants: Option<&mut PlantsTool>,
    ) {
        egui::Window::new("Lab").resizable(false).show(ctx, |ui| {
            ui.horizontal(|ui| {
                for n in 1..=4u8 {
                    if ui
                        .selectable_label(self.preset == n, format!("{n}"))
                        .clicked()
                    {
                        self.apply_preset(n, camera, settings);
                    }
                }
                ui.label("camera presets (keys 1-4)");
            });
            ui.horizontal(|ui| {
                ui.label("time");
                for (i, s) in SPEEDS.iter().enumerate() {
                    if ui
                        .selectable_value(&mut self.speed_index, i, format!("{s}x"))
                        .changed()
                    {
                        self.speed_dirty = true;
                    }
                }
            });
            ui.label(format!("time of day {:.1} h", self.time_h));
            ui.add(
                egui::Slider::new(&mut settings.sun_azimuth_deg, 0.0..=360.0).text("sun azimuth"),
            );
            ui.add(
                egui::Slider::new(&mut settings.sun_elevation_deg, -30.0..=90.0)
                    .text("sun elevation"),
            );
            ui.horizontal(|ui| {
                ui.label("look");
                for (mode, name) in [(0, "0 Baseline"), (1, "1 Option A"), (2, "2 Option B")] {
                    ui.selectable_value(&mut settings.look_mode, mode, name);
                }
            });
            ui.horizontal(|ui| {
                self.reload_requested |= ui.button("Reload Data & Shaders (R)").clicked();
                self.shot_requested |= ui.button("Save Screenshot (F12)").clicked();
            });
            if let Some(e) = &self.error {
                ui.colored_label(egui::Color32::LIGHT_RED, e);
            } else if !self.status.is_empty() {
                ui.label(&self.status);
            }
            if let Some(plants) = plants {
                ui.separator();
                plants.ui(ui);
            }
        });
    }
}

impl Default for LabState {
    fn default() -> Self {
        Self::new()
    }
}

/// Time of day (hours) whose sun elevation is closest to `elevation_deg` on the rising side.
fn hour_for_elevation(elevation_deg: f32) -> f64 {
    let s = (f64::from(elevation_deg) / 62.0).clamp(-1.0, 1.0);
    6.0 + 24.0 * s.asin() / std::f64::consts::TAU
}

/// Path of the next screenshot: `target/lab/lab_<unix seconds>_<millis>.png`.
pub fn screenshot_path() -> PathBuf {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    PathBuf::from(SHOT_DIR).join(format!(
        "lab_{}_{:03}.png",
        now.as_secs(),
        now.subsec_millis()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_move_camera_and_stop_the_clock() {
        let mut lab = LabState::new();
        let mut cam = FlyCamera::new(DVec3::ZERO, 0.0, 0.0);
        let mut s = RenderSettings::default();
        lab.speed_index = 3;
        lab.apply_preset(4, &mut cam, &mut s);
        assert_eq!(lab.preset, 4);
        assert_eq!(lab.speed(), 0.0);
        assert_eq!(s.sun_elevation_deg, 6.0);
        assert!((cam.position_m.x - 20.0).abs() < 1e-9);
        lab.apply_preset(9, &mut cam, &mut s);
        assert_eq!(lab.preset, 4);
    }

    #[test]
    fn clock_runs_the_sun_through_a_day() {
        let mut lab = LabState::new();
        let mut s = RenderSettings::default();
        lab.speed_index = 4;
        let mut min_el = f32::MAX;
        for _ in 0..600 {
            lab.advance(1.0 / 60.0, &mut s);
            min_el = min_el.min(s.sun_elevation_deg);
        }
        assert!(min_el < 0.0, "the sun must set at 360x within 10 s");
    }

    #[test]
    fn screenshot_paths_are_in_the_lab_dir() {
        assert!(screenshot_path().starts_with(SHOT_DIR));
    }
}
