//! The sun of a persistent world follows the climate's clock: a day of 40 minutes with dawn,
//! noon, sunset and night, at the height the season and the latitude give it.
//!
//! The climate publishes its clock once per update (a second); [`DaySun`] carries it on with the
//! ticks the frame draws, so the sun glides, stands while the simulation is paused and hurries
//! with a time lapse. A sun given by `--sun`, `--set sun_elevation` or `--set sun_azimuth`, or
//! moved in the debug window, is pinned: the clock leaves it alone until *sun follows the day* is
//! ticked again. Without a climate (the Lab, the test scene, `climate_off`) nothing moves it.

use cw_core::time::TICK_DT_S;
use cw_render::RenderSettings;
use cw_sim_climate::{ClimateConfig, ClimateSnapshot, SolarTime};

/// How far the carried clock may run past the climate's last update before it is corrected, s
/// (a frame draws up to a few ticks behind the newest state).
const SLACK_S: f64 = 0.5;
/// An error beyond this is not a drift but another time (a loaded world), s.
const JUMP_S: f64 = 30.0;
/// Share of an error taken out per frame.
const CORRECTION: f64 = 0.05;

/// The sun's azimuth and elevation in degrees (as in [`RenderSettings`]: azimuth 0 looks along
/// +z, which is south, and 90 along +x, east) at a solar time and latitude. The same geometry as
/// the climate's sunlight ([`SolarTime::sin_elevation`]).
pub fn sun_angles_deg(cfg: &ClimateConfig, time: SolarTime, latitude_deg: f64) -> (f32, f32) {
    let sin_elevation = time.sin_elevation(cfg, latitude_deg).clamp(-1.0, 1.0);
    let (phi, delta) = (latitude_deg.to_radians(), time.declination_rad(cfg));
    let h = std::f64::consts::TAU * (time.hour / 24.0 - 0.5);
    let east = -delta.cos() * h.sin();
    let south = phi.sin() * delta.cos() * h.cos() - phi.cos() * delta.sin();
    (
        east.atan2(south).to_degrees().rem_euclid(360.0) as f32,
        sin_elevation.asin().to_degrees() as f32,
    )
}

/// The climate's clock carried from frame to frame, and whether the sun follows it.
#[derive(Clone, Copy, Debug)]
pub struct DaySun {
    /// The sun follows the clock (else it stays where it was put).
    pub follows: bool,
    /// Climate time drawn last, s, and the tick it was drawn at.
    clock: Option<(f64, f64)>,
}

impl DaySun {
    /// A sun that follows the day unless the command line `pinned` it.
    pub fn new(pinned: bool) -> Self {
        Self {
            follows: !pinned,
            clock: None,
        }
    }

    /// Carries the clock to `display_tick` (the fractional tick the frame draws) and keeps it
    /// with the climate's last update. Returns the climate time in seconds.
    fn carry(&mut self, snapshot: &ClimateSnapshot, interval_s: f64, display_tick: f64) -> f64 {
        let published = snapshot.time_s;
        let (lo, hi) = (published - SLACK_S, published + interval_s + SLACK_S);
        let time_s = match self.clock {
            Some((time_s, tick)) => {
                let t = time_s + (display_tick - tick).max(0.0) * TICK_DT_S;
                let error = t - t.clamp(lo, hi);
                if error.abs() > JUMP_S {
                    published
                } else {
                    t - error * CORRECTION
                }
            }
            None => published,
        };
        self.clock = Some((time_s, display_tick));
        time_s
    }

    /// Puts the sun of `settings` where the climate's clock has it, unless it is pinned.
    pub fn frame(
        &mut self,
        settings: &mut RenderSettings,
        cfg: &ClimateConfig,
        snapshot: &ClimateSnapshot,
        latitude_deg: f64,
        display_tick: f64,
    ) {
        // Nothing published yet.
        if snapshot.window.is_none() {
            return;
        }
        let interval_s = f64::from(cfg.update_interval_ticks) * TICK_DT_S;
        let time_s = self.carry(snapshot, interval_s, display_tick);
        if self.follows {
            let time = SolarTime::at(cfg, time_s);
            (settings.sun_azimuth_deg, settings.sun_elevation_deg) =
                sun_angles_deg(cfg, time, latitude_deg);
        }
    }

    /// The sun section of the debug window: the switch (when there is a `clock` to follow) and
    /// the two sliders, which pin the sun when they are moved.
    pub fn ui(&mut self, ui: &mut egui::Ui, settings: &mut RenderSettings, clock: bool) {
        if clock {
            ui.checkbox(&mut self.follows, "sun follows the day");
        }
        let azimuth = egui::Slider::new(&mut settings.sun_azimuth_deg, 0.0..=360.0);
        let moved = ui.add(azimuth.text("sun azimuth")).changed();
        let elevation = egui::Slider::new(&mut settings.sun_elevation_deg, -60.0..=90.0);
        if ui.add(elevation.text("sun elevation")).changed() || moved {
            self.follows = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_sim::climate::ClimateWindow;

    fn at(cfg: &ClimateConfig, day: f64, hour: f64, latitude: f64) -> (f32, f32) {
        let time = SolarTime {
            day_of_year: day,
            hour,
        };
        sun_angles_deg(cfg, time, latitude)
    }

    #[test]
    fn the_solar_hour_moves_the_sun_from_dawn_over_noon_into_the_night() {
        let cfg = ClimateConfig::bundled().expect("climate data");
        for day in [0.0, 30.0, 60.0, 90.0, 119.0] {
            for latitude in [32.0, 45.0, 58.0] {
                let noon = at(&cfg, day, 12.0, latitude);
                assert!(noon.1 > 5.0, "noon {noon:?}");
                // In the south, whatever side of 0 it is rounded to.
                assert!(((noon.0 + 180.0).rem_euclid(360.0) - 180.0).abs() < 0.01);
                assert!(at(&cfg, day, 0.0, latitude).1 < -5.0, "midnight");
                // East in the morning, west in the evening, equally high.
                let (morning, evening) =
                    (at(&cfg, day, 8.0, latitude), at(&cfg, day, 16.0, latitude));
                assert!(morning.0 > 0.0 && morning.0 < 180.0 && evening.0 > 180.0);
                assert!((morning.1 - evening.1).abs() < 1.0e-3);
                // Rising all morning, setting all afternoon, without a step.
                let mut last = at(&cfg, day, 0.0, latitude);
                for minute in 1..=1440 {
                    let hour = f64::from(minute) / 60.0;
                    let now = at(&cfg, day, hour % 24.0, latitude);
                    let rise = now.1 - last.1;
                    assert!(
                        rise.abs() < 0.26 && (rise > 0.0) == (hour <= 12.0),
                        "{hour}"
                    );
                    let turn = (now.0 - last.0 + 180.0).rem_euclid(360.0) - 180.0;
                    assert!(turn.abs() < 1.6, "azimuth step {turn} at {hour}");
                    last = now;
                }
            }
        }
        // At the equinox the sun rises due east at six and sets due west at eighteen.
        let (dawn, dusk) = (at(&cfg, 0.0, 6.0, 45.0), at(&cfg, 0.0, 18.0, 45.0));
        assert!((dawn.0 - 90.0).abs() < 0.01 && dawn.1.abs() < 0.01);
        assert!((dusk.0 - 270.0).abs() < 0.01 && dusk.1.abs() < 0.01);
        assert!((at(&cfg, 0.0, 12.0, 45.0).1 - 45.0).abs() < 0.01);
    }

    fn snapshot(time_s: f64) -> ClimateSnapshot {
        ClimateSnapshot {
            time_s,
            window: Some(ClimateWindow {
                origin_cell: (0, 0),
                cells: 32,
            }),
            ..ClimateSnapshot::default()
        }
    }

    #[test]
    fn the_sun_glides_between_the_updates_of_the_climate_and_stands_in_a_pause() {
        let cfg = ClimateConfig::bundled().expect("climate data");
        let mut settings = RenderSettings::default();
        let before = settings.sun_elevation_deg;
        let mut sun = DaySun::new(false);
        sun.frame(&mut settings, &cfg, &ClimateSnapshot::default(), 45.0, 0.0);
        assert_eq!(settings.sun_elevation_deg, before, "no climate yet");
        // 60 frames per second against an update per second, joined in the middle of one.
        let start_s = 1000.0;
        let mut last: Option<f32> = None;
        let full = 360.0 / cfg.day_length_s as f32 / 60.0;
        for frame in 0..1200 {
            let t = f64::from(frame) / 60.0 + 0.6;
            sun.frame(
                &mut settings,
                &cfg,
                &snapshot(start_s + t.floor()),
                45.0,
                t / TICK_DT_S,
            );
            let now = settings.sun_elevation_deg;
            if let Some(last) = last {
                assert!((now - last).abs() < 1.2 * full, "a jump at frame {frame}");
                assert!((now - last).abs() > 0.2 * full, "it stood at frame {frame}");
            }
            last = Some(now);
        }
        let paused = settings.sun_elevation_deg;
        let tick = (1199.0 / 60.0 + 0.6) / TICK_DT_S;
        sun.frame(&mut settings, &cfg, &snapshot(start_s + 20.0), 45.0, tick);
        assert!((settings.sun_elevation_deg - paused).abs() < 1.0e-4);
        // Another time altogether is taken at once.
        sun.frame(&mut settings, &cfg, &snapshot(5000.0), 45.0, tick);
        let want = sun_angles_deg(&cfg, SolarTime::at(&cfg, 5000.0), 45.0);
        assert_eq!(settings.sun_elevation_deg, want.1);
    }

    #[test]
    fn a_pinned_sun_stays_and_a_released_one_catches_up() {
        let cfg = ClimateConfig::bundled().expect("climate data");
        let mut settings = RenderSettings {
            sun_elevation_deg: 6.0,
            sun_azimuth_deg: 255.0,
            ..RenderSettings::default()
        };
        let mut sun = DaySun::new(true);
        for i in 0..100 {
            let t = f64::from(i);
            sun.frame(&mut settings, &cfg, &snapshot(t), 45.0, t / TICK_DT_S);
        }
        assert_eq!(settings.sun_elevation_deg, 6.0);
        assert_eq!(settings.sun_azimuth_deg, 255.0);
        sun.follows = true;
        sun.frame(&mut settings, &cfg, &snapshot(99.0), 45.0, 99.0 / TICK_DT_S);
        let want = sun_angles_deg(&cfg, SolarTime::at(&cfg, 99.0), 45.0);
        assert!((settings.sun_elevation_deg - want.1).abs() < 0.2);
    }
}
