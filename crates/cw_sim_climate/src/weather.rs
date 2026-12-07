//! Weather events: storms, cloudbursts and droughts, deterministic from the world seed.
//!
//! [`Weather`] is the storm schedule that the hydro used before the climate existed: gaps are
//! exponential, peak intensity and duration log-normal (see [`WeatherConfig`]), a storm has a
//! smooth single-peak hyetograph `i(t) = i_peak sin^2(pi (t - t0) / D)`, so its depth is
//! `i_peak D / 2`. The hydro keeps using it alone when it runs without a climate (headless
//! tools, tests); with a climate the schedule lives in [`crate::events::EventSchedule`], which draws the same
//! storms from the same stream and adds cloudbursts and droughts and the place of every event.

use crate::config::WeatherConfig;
use cw_core::rng::{Pcg32, derive_seed};

/// Stream id of the storm schedule in `derive_seed`.
const STORM_STREAM: u64 = 0x5702_4d5f_5343_4844;
/// Millimetres per hour in m/s.
const MM_H_TO_M_S: f64 = 1.0e-3 / 3600.0;

/// One storm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Storm {
    /// Start in simulated seconds.
    pub start_s: f64,
    /// Duration in seconds.
    pub duration_s: f64,
    /// Peak rain intensity in m/s.
    pub peak_m_s: f64,
}

impl Storm {
    /// A storm from the usual units.
    pub fn new(start_s: f64, duration_s: f64, peak_mm_h: f64) -> Self {
        Self {
            start_s,
            duration_s,
            peak_m_s: peak_mm_h * MM_H_TO_M_S,
        }
    }

    /// End in simulated seconds.
    pub fn end_s(&self) -> f64 {
        self.start_s + self.duration_s
    }

    /// Rain intensity at `t_s` in m/s (0 outside the storm).
    pub fn rate_m_s(&self, t_s: f64) -> f64 {
        if t_s < self.start_s || t_s >= self.end_s() {
            return 0.0;
        }
        let x = (t_s - self.start_s) / self.duration_s;
        let s = (std::f64::consts::PI * x).sin();
        self.peak_m_s * s * s
    }

    /// Total rain depth of the storm in metres.
    pub fn depth_m(&self) -> f64 {
        0.5 * self.peak_m_s * self.duration_s
    }
}

/// Standard normal sample (Box-Muller) from a PCG stream.
pub(crate) fn normal(rng: &mut Pcg32) -> f64 {
    let u1 = f64::from(rng.next_f32()).max(1.0e-9);
    let u2 = f64::from(rng.next_f32());
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// The storm schedule plus manually started storms.
#[derive(Clone, Debug)]
pub struct Weather {
    cfg: WeatherConfig,
    seed: u64,
    scheduled: Vec<Storm>,
    manual: Vec<Storm>,
}

impl Weather {
    /// A schedule for a world seed.
    pub fn new(cfg: WeatherConfig, seed: u64) -> Self {
        Self {
            cfg,
            seed,
            scheduled: Vec::new(),
            manual: Vec::new(),
        }
    }

    /// Scheduled storm number `k` given the end of the previous one.
    fn draw(&self, k: u64, previous_end_s: f64) -> Storm {
        let mut rng = Pcg32::from_seed(derive_seed(self.seed, &[STORM_STREAM, k]));
        let gap_s = -(1.0 - f64::from(rng.next_f32())).max(1.0e-9).ln()
            * self.cfg.storm_interval_mean_days
            * self.cfg.day_length_s;
        let peak = self.cfg.peak_mm_h_median * (self.cfg.peak_sigma_ln * normal(&mut rng)).exp();
        let duration_s = self.cfg.duration_h_median
            * 3600.0
            * (self.cfg.duration_sigma_ln * normal(&mut rng)).exp();
        Storm::new(previous_end_s + gap_s, duration_s.max(60.0), peak)
    }

    /// Extends the schedule until it covers `t_s`.
    fn extend_to(&mut self, t_s: f64) {
        loop {
            let end = self.scheduled.last().map_or(0.0, Storm::end_s);
            if end > t_s || self.scheduled.len() > 1_000_000 {
                return;
            }
            let storm = self.draw(self.scheduled.len() as u64, end);
            self.scheduled.push(storm);
        }
    }

    /// The scheduled storms up to and including the one covering `t_s` (for display).
    pub fn scheduled_until(&mut self, t_s: f64) -> &[Storm] {
        self.extend_to(t_s);
        &self.scheduled
    }

    /// Starts a storm now (debug UI). Peak in mm/h, duration in seconds.
    pub fn trigger(&mut self, now_s: f64, peak_mm_h: f64, duration_s: f64) {
        self.manual.push(Storm::new(now_s, duration_s, peak_mm_h));
    }

    /// Rain intensity over the window at simulated time `t_s`, in m/s.
    pub fn rain_rate_m_s(&mut self, t_s: f64) -> f64 {
        self.extend_to(t_s);
        let mut rate = self.cfg.background_rain_mm_h * MM_H_TO_M_S;
        // Storms are sorted and do not overlap: only the last few can be active.
        for s in self.scheduled.iter().rev().take(2) {
            rate += s.rate_m_s(t_s);
        }
        for s in &self.manual {
            rate += s.rate_m_s(t_s);
        }
        rate
    }

    /// Whether a storm (scheduled or manual) is active at `t_s`.
    pub fn storm_active(&mut self, t_s: f64) -> bool {
        self.rain_rate_m_s(t_s) > self.cfg.background_rain_mm_h * MM_H_TO_M_S
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_is_deterministic_and_ordered() {
        let mut a = Weather::new(WeatherConfig::default(), 7);
        let mut b = Weather::new(WeatherConfig::default(), 7);
        let t = 400.0 * 86_400.0;
        let sa = a.scheduled_until(t).to_vec();
        let sb = b.scheduled_until(t).to_vec();
        assert_eq!(sa, sb);
        assert!(sa.len() > 3);
        for w in sa.windows(2) {
            assert!(w[1].start_s > w[0].end_s(), "storms do not overlap");
        }
        let mut c = Weather::new(WeatherConfig::default(), 8);
        assert_ne!(c.scheduled_until(t)[0], sa[0]);
    }

    #[test]
    fn storm_depth_and_shape() {
        let s = Storm::new(100.0, 3600.0, 40.0);
        // 40 mm/h for one hour with a sin^2 hyetograph: half the peak depth.
        assert!((s.depth_m() - 0.020).abs() < 1e-9);
        assert_eq!(s.rate_m_s(99.0), 0.0);
        assert_eq!(s.rate_m_s(3700.0), 0.0);
        assert!((s.rate_m_s(1900.0) - s.peak_m_s).abs() < 1e-12);
        // Numerical integral matches the closed form.
        let mut sum = 0.0;
        let dt = 0.05;
        let mut t = 100.0;
        while t < 3700.0 {
            sum += s.rate_m_s(t + 0.5 * dt) * dt;
            t += dt;
        }
        assert!((sum - s.depth_m()).abs() < 1e-6);
    }

    #[test]
    fn mean_gap_matches_the_configuration() {
        let cfg = WeatherConfig {
            storm_interval_mean_days: 21.0,
            day_length_s: 100.0,
            duration_h_median: 0.001,
            duration_sigma_ln: 0.0,
            ..WeatherConfig::default()
        };
        let mut w = Weather::new(cfg, 3);
        let storms = w.scheduled_until(21.0 * 100.0 * 4000.0).to_vec();
        let gaps: Vec<f64> = storms
            .windows(2)
            .map(|p| p[1].start_s - p[0].end_s())
            .collect();
        let mean = gaps.iter().sum::<f64>() / gaps.len() as f64;
        assert!((mean / 2100.0 - 1.0).abs() < 0.1, "mean gap {mean}");
    }

    #[test]
    fn manual_storm_adds_rain() {
        let mut w = Weather::new(WeatherConfig::default(), 1);
        assert_eq!(w.rain_rate_m_s(10.0), 0.0);
        w.trigger(10.0, 60.0, 600.0);
        assert!(w.rain_rate_m_s(310.0) > 0.0);
        assert!(w.storm_active(310.0));
        assert_eq!(w.rain_rate_m_s(700.0), 0.0);
    }
}
