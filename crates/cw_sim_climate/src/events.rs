//! Weather events of the climate: storms, cloudbursts and droughts with a place, drawn
//! deterministically from the world seed, plus events started by hand.

use crate::config::ClimateConfig;
use crate::weather::{Storm, Weather, normal};
use cw_core::rng::{Pcg32, derive_seed};

/// Millimetres per hour in m/s.
const MM_H_TO_M_S: f64 = 1.0e-3 / 3600.0;
/// Stream id of the footprints of storms.
const FOOTPRINT_STREAM: u64 = 0x434c_4d54_464f_4f54;
/// Stream id of the schedule of cloudbursts.
const BURST_STREAM: u64 = 0x434c_4d54_4255_5253;
/// Stream id of the schedule of droughts.
const DROUGHT_STREAM: u64 = 0x434c_4d54_4452_4f55;
/// Positions within this fraction of the radius of a disc get the full intensity; it falls
/// smoothly to zero at the radius.
const FOOTPRINT_CORE: f64 = 0.7;

/// The kinds of weather events (PLAN 10.1). Snowmelt floods are not events: they follow from
/// snow and temperature.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EventKind {
    /// Long, wide rain.
    Storm,
    /// Short, intense, local rain.
    Cloudburst,
    /// A long dry spell: events rain less, the air is drier, evaporation is higher, it is warmer.
    Drought,
}

/// Where an event acts, in world metres (x, z).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Footprint {
    /// Everywhere.
    Everywhere,
    /// A disc with a soft edge: full intensity within 0.7 of the radius, none beyond it.
    Disc {
        /// Centre.
        centre_m: (f64, f64),
        /// Radius.
        radius_m: f64,
    },
    /// An axis-aligned rectangle with a hard edge.
    Rect {
        /// Smallest x and z.
        min_m: (f64, f64),
        /// Largest x and z.
        max_m: (f64, f64),
    },
    /// A disc that is placed relative to the window when the event starts: the centre is the
    /// window centre plus `unit` (each in -1..1) times the half size of the window plus half the
    /// radius.
    Unplaced {
        /// Offset in units of the half size of the window plus half the radius.
        unit: (f64, f64),
        /// Radius.
        radius_m: f64,
    },
}

impl Footprint {
    /// Intensity weight 0 to 1 at a world position (0 while unplaced).
    pub fn weight(&self, x_m: f64, z_m: f64) -> f64 {
        match *self {
            Self::Everywhere => 1.0,
            Self::Disc { centre_m, radius_m } => {
                let d = ((x_m - centre_m.0).powi(2) + (z_m - centre_m.1).powi(2)).sqrt()
                    / radius_m.max(1.0e-9);
                if d <= FOOTPRINT_CORE {
                    1.0
                } else if d >= 1.0 {
                    0.0
                } else {
                    let u = (d - FOOTPRINT_CORE) / (1.0 - FOOTPRINT_CORE);
                    1.0 - u * u * (3.0 - 2.0 * u)
                }
            }
            Self::Rect { min_m, max_m } => {
                if x_m >= min_m.0 && x_m < max_m.0 && z_m >= min_m.1 && z_m < max_m.1 {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Unplaced { .. } => 0.0,
        }
    }

    /// The footprint with an [`Footprint::Unplaced`] resolved against the window (centre and half
    /// size in metres); others are returned unchanged.
    pub fn placed(self, window_centre_m: (f64, f64), window_half_m: f64) -> Self {
        match self {
            Self::Unplaced { unit, radius_m } => {
                let reach = window_half_m + 0.5 * radius_m;
                Self::Disc {
                    centre_m: (
                        window_centre_m.0 + unit.0 * reach,
                        window_centre_m.1 + unit.1 * reach,
                    ),
                    radius_m,
                }
            }
            other => other,
        }
    }
}

/// Identifies an event for as long as it lives: the list (0 storms, 1 cloudbursts, 2 droughts,
/// 3 started by hand) and the number within it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EventId(pub u8, pub u64);

/// One weather event.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeatherEvent {
    /// What it is.
    pub kind: EventKind,
    /// Start in simulated seconds.
    pub start_s: f64,
    /// Duration in seconds.
    pub duration_s: f64,
    /// Peak rain intensity in m/s (0 for droughts).
    pub peak_m_s: f64,
    /// Where it acts.
    pub footprint: Footprint,
}

impl WeatherEvent {
    /// A storm over the given footprint from the usual units.
    pub fn storm(start_s: f64, duration_s: f64, peak_mm_h: f64, footprint: Footprint) -> Self {
        Self {
            kind: EventKind::Storm,
            start_s,
            duration_s,
            peak_m_s: peak_mm_h * MM_H_TO_M_S,
            footprint,
        }
    }

    /// End in simulated seconds.
    pub fn end_s(&self) -> f64 {
        self.start_s + self.duration_s
    }

    /// Strength 0 to 1 at `t_s`: `sin^2` over the event for rain, a plateau with a tenth of the
    /// duration for the rise and the fall of a drought.
    pub fn shape(&self, t_s: f64) -> f64 {
        if t_s < self.start_s || t_s >= self.end_s() || self.duration_s <= 0.0 {
            return 0.0;
        }
        let x = (t_s - self.start_s) / self.duration_s;
        match self.kind {
            EventKind::Storm | EventKind::Cloudburst => {
                let s = (std::f64::consts::PI * x).sin();
                s * s
            }
            EventKind::Drought => (x.min(1.0 - x) / 0.1).min(1.0),
        }
    }

    /// Rain intensity at `t_s` in m/s at the full footprint weight.
    pub fn rate_m_s(&self, t_s: f64) -> f64 {
        self.peak_m_s * self.shape(t_s)
    }
}

/// The deterministic schedule of storms, cloudbursts and droughts plus events started by hand.
#[derive(Clone, Debug)]
pub struct EventSchedule {
    cfg: ClimateConfig,
    seed: u64,
    storms: Weather,
    bursts: Vec<WeatherEvent>,
    droughts: Vec<WeatherEvent>,
    manual: Vec<WeatherEvent>,
}

fn unit_pair(rng: &mut Pcg32) -> (f64, f64) {
    (
        2.0 * f64::from(rng.next_f32()) - 1.0,
        2.0 * f64::from(rng.next_f32()) - 1.0,
    )
}

fn exponential_gap_s(rng: &mut Pcg32, mean_s: f64) -> f64 {
    -(1.0 - f64::from(rng.next_f32())).max(1.0e-9).ln() * mean_s
}

impl EventSchedule {
    /// The schedule of a world seed.
    pub fn new(cfg: &ClimateConfig, seed: u64) -> Self {
        Self {
            cfg: cfg.clone(),
            seed,
            storms: Weather::new(cfg.storm.clone(), seed),
            bursts: Vec::new(),
            droughts: Vec::new(),
            manual: Vec::new(),
        }
    }

    fn storm_event(&self, k: u64, s: &Storm) -> WeatherEvent {
        let mut rng = Pcg32::from_seed(derive_seed(self.seed, &[FOOTPRINT_STREAM, k]));
        let radius_m = self.cfg.storm_radius_median_m
            * (self.cfg.storm_radius_sigma_ln * normal(&mut rng)).exp();
        let unit = unit_pair(&mut rng);
        WeatherEvent {
            kind: EventKind::Storm,
            start_s: s.start_s,
            duration_s: s.duration_s,
            peak_m_s: s.peak_m_s,
            footprint: Footprint::Unplaced { unit, radius_m },
        }
    }

    fn draw_burst(&self, k: u64, previous_end_s: f64) -> WeatherEvent {
        let c = &self.cfg.cloudburst;
        let mut rng = Pcg32::from_seed(derive_seed(self.seed, &[BURST_STREAM, k]));
        let gap_s = exponential_gap_s(&mut rng, c.interval_mean_days * self.cfg.day_length_s);
        let peak = c.peak_mm_h_median * (c.peak_sigma_ln * normal(&mut rng)).exp();
        let duration_s =
            c.duration_h_median * 3600.0 * (c.duration_sigma_ln * normal(&mut rng)).exp();
        let radius_m = c.radius_median_m * (c.radius_sigma_ln * normal(&mut rng)).exp();
        let unit = unit_pair(&mut rng);
        WeatherEvent {
            kind: EventKind::Cloudburst,
            start_s: previous_end_s + gap_s,
            duration_s: duration_s.max(60.0),
            peak_m_s: peak * MM_H_TO_M_S,
            footprint: Footprint::Unplaced { unit, radius_m },
        }
    }

    fn draw_drought(&self, k: u64, previous_end_s: f64) -> WeatherEvent {
        let c = &self.cfg.drought;
        let mut rng = Pcg32::from_seed(derive_seed(self.seed, &[DROUGHT_STREAM, k]));
        let gap_s = exponential_gap_s(&mut rng, c.interval_mean_days * self.cfg.day_length_s);
        let duration_s = c.duration_days_median
            * self.cfg.day_length_s
            * (c.duration_sigma_ln * normal(&mut rng)).exp();
        WeatherEvent {
            kind: EventKind::Drought,
            start_s: previous_end_s + gap_s,
            duration_s: duration_s.max(self.cfg.day_length_s),
            peak_m_s: 0.0,
            footprint: Footprint::Everywhere,
        }
    }

    /// Extends the lists until they cover `t_s`.
    fn extend_to(&mut self, t_s: f64) {
        self.storms.scheduled_until(t_s);
        if self.cfg.cloudburst.interval_mean_days > 0.0 {
            while self.bursts.last().map_or(0.0, WeatherEvent::end_s) <= t_s
                && self.bursts.len() < 1_000_000
            {
                let end = self.bursts.last().map_or(0.0, WeatherEvent::end_s);
                let e = self.draw_burst(self.bursts.len() as u64, end);
                self.bursts.push(e);
            }
        }
        if self.cfg.drought.interval_mean_days > 0.0 {
            while self.droughts.last().map_or(0.0, WeatherEvent::end_s) <= t_s
                && self.droughts.len() < 1_000_000
            {
                let end = self.droughts.last().map_or(0.0, WeatherEvent::end_s);
                let e = self.draw_drought(self.droughts.len() as u64, end);
                self.droughts.push(e);
            }
        }
    }

    /// Starts an event by hand (debug UI, tests). Returns its id.
    pub fn add_manual(&mut self, event: WeatherEvent) -> EventId {
        self.manual.push(event);
        EventId(3, self.manual.len() as u64 - 1)
    }

    /// The events that are active at some time in `[t0_s, t1_s)`, in a fixed order (storms,
    /// cloudbursts, droughts, manual events; by start time).
    pub fn events_between(&mut self, t0_s: f64, t1_s: f64) -> Vec<(EventId, WeatherEvent)> {
        self.extend_to(t1_s);
        let mut out = Vec::new();
        let storms = self.storms.scheduled_until(t1_s).to_vec();
        let first = storms.partition_point(|s| s.end_s() <= t0_s);
        for (i, s) in storms.iter().enumerate().skip(first) {
            if s.start_s >= t1_s {
                break;
            }
            out.push((EventId(0, i as u64), self.storm_event(i as u64, s)));
        }
        for (kind, list) in [(1u8, &self.bursts), (2u8, &self.droughts)] {
            let first = list.partition_point(|e| e.end_s() <= t0_s);
            for (i, e) in list.iter().enumerate().skip(first) {
                if e.start_s >= t1_s {
                    break;
                }
                out.push((EventId(kind, i as u64), *e));
            }
        }
        for (i, e) in self.manual.iter().enumerate() {
            if e.end_s() > t0_s && e.start_s < t1_s {
                out.push((EventId(3, i as u64), *e));
            }
        }
        out
    }

    /// The manual events (to save).
    pub fn manual(&self) -> &[WeatherEvent] {
        &self.manual
    }

    /// Replaces the manual events (from a save).
    pub fn set_manual(&mut self, manual: Vec<WeatherEvent>) {
        self.manual = manual;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> ClimateConfig {
        ClimateConfig::bundled().expect("data")
    }

    #[test]
    fn schedule_is_deterministic_and_ordered() {
        let c = cfg();
        let t = 2.0 * c.year_s();
        let mut a = EventSchedule::new(&c, 5);
        let mut b = EventSchedule::new(&c, 5);
        let ea = a.events_between(0.0, t);
        let eb = b.events_between(0.0, t);
        assert_eq!(ea, eb);
        for kind in [EventKind::Storm, EventKind::Cloudburst, EventKind::Drought] {
            let n = ea.iter().filter(|(_, e)| e.kind == kind).count();
            assert!(n > 0, "{kind:?} happens in two years");
            let starts: Vec<f64> = ea
                .iter()
                .filter(|(_, e)| e.kind == kind)
                .map(|(_, e)| e.start_s)
                .collect();
            assert!(starts.windows(2).all(|w| w[0] < w[1]));
        }
        let mut other = EventSchedule::new(&c, 6);
        assert_ne!(other.events_between(0.0, t), ea);
    }

    #[test]
    fn storms_equal_the_hydro_fallback_schedule() {
        let c = cfg();
        let t = 400.0 * 86_400.0;
        let mut s = EventSchedule::new(&c, 7);
        let mut w = Weather::new(c.storm.clone(), 7);
        let from_events: Vec<(f64, f64, f64)> = s
            .events_between(0.0, t)
            .iter()
            .filter(|(_, e)| e.kind == EventKind::Storm)
            .map(|(_, e)| (e.start_s, e.duration_s, e.peak_m_s))
            .collect();
        let from_weather: Vec<(f64, f64, f64)> = w
            .scheduled_until(t)
            .iter()
            .take_while(|st| st.start_s < t)
            .map(|st| (st.start_s, st.duration_s, st.peak_m_s))
            .collect();
        assert_eq!(from_events, from_weather);
    }

    #[test]
    #[ignore = "prints"]
    fn first_events_of_seed_one() {
        let mut s = EventSchedule::new(&cfg(), 1);
        for (id, e) in s.events_between(0.0, 200_000.0).iter().take(8) {
            eprintln!(
                "{id:?} {:?} start {:.0} s dur {:.0} s peak {:.1} mm/h",
                e.kind,
                e.start_s,
                e.duration_s,
                e.peak_m_s * 3.6e6
            );
        }
    }

    #[test]
    fn footprints() {
        let d = Footprint::Disc {
            centre_m: (0.0, 0.0),
            radius_m: 100.0,
        };
        assert_eq!(d.weight(10.0, 0.0), 1.0);
        assert_eq!(d.weight(100.0, 0.0), 0.0);
        let mid = d.weight(85.0, 0.0);
        assert!(mid > 0.0 && mid < 1.0);
        let r = Footprint::Rect {
            min_m: (0.0, 0.0),
            max_m: (10.0, 10.0),
        };
        assert_eq!(r.weight(5.0, 5.0), 1.0);
        assert_eq!(r.weight(15.0, 5.0), 0.0);
        let placed = Footprint::Unplaced {
            unit: (1.0, 0.0),
            radius_m: 200.0,
        }
        .placed((1000.0, 1000.0), 100.0);
        assert_eq!(
            placed,
            Footprint::Disc {
                centre_m: (1200.0, 1000.0),
                radius_m: 200.0
            }
        );
    }

    #[test]
    fn event_shapes() {
        let s = WeatherEvent::storm(100.0, 1000.0, 36.0, Footprint::Everywhere);
        assert_eq!(s.rate_m_s(99.0), 0.0);
        assert!((s.rate_m_s(600.0) - s.peak_m_s).abs() < 1e-15);
        let d = WeatherEvent {
            kind: EventKind::Drought,
            start_s: 0.0,
            duration_s: 1000.0,
            peak_m_s: 0.0,
            footprint: Footprint::Everywhere,
        };
        assert_eq!(d.shape(500.0), 1.0);
        assert!(d.shape(50.0) > 0.0 && d.shape(50.0) < 1.0);
        assert_eq!(d.shape(1000.0), 0.0);
    }
}
