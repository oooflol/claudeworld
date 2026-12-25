//! The surface wind of the climate grid (R8 stage 3): ridges against valleys under the same
//! synoptic wind, storm downdrafts within their bound, determinism and the state round trip.

#![allow(clippy::expect_used)]

use cw_sim::climate::ClimateWindow;
use cw_sim_climate::{BlockReading, Climate, ClimateConfig, Climatology, WindConfig};
use std::f64::consts::TAU;
use std::sync::Arc;

/// Ground that rises and falls along x with a wavelength of eight blocks: a ridge under block
/// column 4 (centre x = 57.6 m), a valley under block column 8 (x = 108.8 m).
struct Ridges {
    amplitude_m: f64,
}

impl Climatology for Ridges {
    fn mean_temperature_k(&self, _x_m: f64, _z_m: f64) -> f64 {
        283.0
    }
    fn annual_precipitation_mm(&self, _x_m: f64, _z_m: f64) -> f64 {
        800.0
    }
    fn latitude_deg(&self, _x_m: f64, _z_m: f64) -> f64 {
        45.0
    }
    fn ground_height_m(&self, x_m: f64, _z_m: f64) -> f64 {
        100.0 + self.amplitude_m * (TAU * (x_m - 57.6) / 102.4).cos()
    }
    fn sea_level_y_m(&self) -> f64 {
        80.0
    }
}

const RIDGE_X_M: f64 = 57.6;
const VALLEY_X_M: f64 = 108.8;
const Z_M: f64 = 32.0;

/// No random weather and no gusts: every block feels the same synoptic wind.
fn steady() -> ClimateConfig {
    let mut cfg = ClimateConfig::bundled().expect("bundled data");
    cfg.storm.storm_interval_mean_days = 1.0e9;
    cfg.cloudburst.interval_mean_days = 0.0;
    cfg.drought.interval_mean_days = 0.0;
    cfg.wind.gust_amp_m_s = 0.0;
    cfg
}

fn climate(cfg: ClimateConfig, amplitude_m: f64, seed: u64) -> Climate {
    let (mut c, _h) = Climate::new(cfg, Arc::new(Ridges { amplitude_m }), seed);
    c.set_window(ClimateWindow {
        origin_cell: (0, 0),
        cells: 384,
    });
    c
}

fn speed(r: BlockReading) -> f64 {
    f64::from(r.wind_xz[0]).hypot(f64::from(r.wind_xz[1]))
}

fn reading(c: &Climate, x_m: f64) -> BlockReading {
    c.reading_at(x_m, Z_M).expect("in the window")
}

#[test]
fn an_exposed_ridge_is_windier_than_a_sheltered_valley() {
    let mut c = climate(steady(), 60.0, 5);
    c.run_ticks(400);
    let (ridge, valley) = (reading(&c, RIDGE_X_M), reading(&c, VALLEY_X_M));
    let flat = {
        let mut f = climate(steady(), 0.0, 5);
        f.run_ticks(400);
        speed(reading(&f, RIDGE_X_M))
    };
    assert!(flat > 0.5, "the synoptic wind blows: {flat}");
    assert!(
        speed(ridge) > flat && flat > speed(valley),
        "ridge {} flat {flat} valley {}",
        speed(ridge),
        speed(valley)
    );
    let w = &steady().wind;
    assert!(speed(ridge) <= flat * (1.0 + w.ridge_factor) + 1.0e-4);
    assert!(speed(valley) >= flat * (1.0 - w.valley_shelter) - 1.0e-4);
    // Ridge and valley crests are level along x, so the flow keeps the synoptic direction.
    let dir = |r: BlockReading| f64::from(r.wind_xz[1]).atan2(f64::from(r.wind_xz[0]));
    assert!((dir(ridge) - dir(valley)).abs() < 1.0e-4);
}

#[test]
fn the_flank_of_a_ridge_turns_the_wind_along_the_contours() {
    // A wind blowing straight up the flank (along +x) is turned towards z on the slope.
    let mut cfg = steady();
    cfg.wind.base_wind_m_s = [4.0, 0.4];
    cfg.wind.rotation_period_days = 0.0;
    let mut c = climate(cfg, 60.0, 5);
    c.run_ticks(400);
    // Halfway between the valley at -51.2 + 57.6 = 6.4 m and the ridge at 57.6 m.
    let flank = reading(&c, 32.0);
    let ratio = f64::from(flank.wind_xz[1] / flank.wind_xz[0]).abs();
    assert!(ratio > 0.2, "turned along the contour: {:?}", flank.wind_xz);
}

#[test]
fn storm_precipitation_strengthens_the_wind_within_its_bound() {
    let cfg = steady();
    let boost = cfg.wind.storm_boost_m_s;
    let mut c = climate(cfg, 0.0, 9);
    c.run_ticks(200);
    let dry = reading(&c, RIDGE_X_M);
    assert!(dry.precipitation_mm_h < 0.5, "{}", dry.precipitation_mm_h);
    // Half of a ten-minute storm: its peak.
    c.trigger_storm_now(40.0, 600.0);
    c.run_ticks(6000);
    let wet = reading(&c, RIDGE_X_M);
    assert!(
        wet.precipitation_mm_h > 5.0,
        "it rains: {}",
        wet.precipitation_mm_h
    );
    // On flat ground without gusts the dry wind is the synoptic one; the storm adds at most the
    // configured boost to it (the synoptic wind itself drifts a little over the minutes).
    let gain = speed(wet) - speed(dry);
    assert!(gain > 0.5, "the storm gusts: {gain}");
    assert!(gain <= boost + 0.5, "within the bound: {gain} > {boost}");
    for r in c.readings().3 {
        assert!(speed(r) <= steady().wind.max_wind_m_s + 1.0e-4);
    }
}

#[test]
fn the_wind_is_deterministic_and_survives_the_state_round_trip() {
    let cfg = ClimateConfig::bundled().expect("bundled data");
    let mut a = climate(cfg.clone(), 40.0, 21);
    let mut b = climate(cfg.clone(), 40.0, 21);
    a.run_ticks(3000);
    b.run_ticks(3000);
    assert_eq!(a.readings().3, b.readings().3, "same seed, same wind");
    let bytes = a.encode_state();
    let mut c = climate(cfg, 40.0, 21);
    c.load_state(&bytes).expect("loads");
    a.run_ticks(500);
    c.run_ticks(500);
    let (ra, rc) = (a.readings().3, c.readings().3);
    assert!(ra.iter().any(|r| speed(*r) > 0.1));
    assert_eq!(ra, rc, "the loaded climate blows the same wind");
}

#[test]
fn the_wind_section_is_optional_and_round_trips() {
    let w = WindConfig {
        ridge_factor: 0.9,
        ..WindConfig::default()
    };
    let text = ron::to_string(&w).expect("serialises");
    let back: WindConfig = ron::from_str(&text).expect("parses");
    assert_eq!(back, w);
    let partial: WindConfig = ron::from_str("(max_wind_m_s: 12.0)").expect("partial");
    assert_eq!(partial.max_wind_m_s, 12.0);
    assert_eq!(partial.ridge_factor, WindConfig::default().ridge_factor);
    let bad = WindConfig {
        valley_shelter: 1.5,
        ..WindConfig::default()
    };
    assert!(bad.validate().is_err());
}
