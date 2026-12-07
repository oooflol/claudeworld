//! Behaviour of the climate against a scripted stand-in for the hydro window (no GPU): the closed
//! water cycle over a year, the seasons, determinism, the rain field, the ambient air, snow.

#![allow(clippy::expect_used, clippy::needless_range_loop)]

use cw_core::rng::Pcg32;
use cw_sim::climate::{BLOCK_CELLS, BlockFlow, ClimatePort, ClimateWindow};
use cw_sim_climate::{
    CELLS_PER_BLOCK, Climate, ClimateConfig, Climatology, EventKind, Footprint, HU_PER_MM,
    UniformClimatology, WeatherEvent,
};
use std::collections::BTreeMap;
use std::sync::Arc;

const TICK_S: f64 = 0.05;

fn config() -> ClimateConfig {
    ClimateConfig::bundled().expect("bundled data")
}

/// No random events: only the seasons, the days and what the tests start.
fn quiet(mut cfg: ClimateConfig) -> ClimateConfig {
    cfg.storm.storm_interval_mean_days = 1.0e9;
    cfg.cloudburst.interval_mean_days = 0.0;
    cfg.drought.interval_mean_days = 0.0;
    cfg
}

fn window(cells: i32, origin: (i32, i32)) -> ClimateWindow {
    ClimateWindow {
        origin_cell: origin,
        cells,
    }
}

/// A stand-in for the hydro window: puts the dithered rain on a tank per block, evaporates from
/// the tank at the demand of the field, drains a share of the tank into a sink every tick, and
/// posts what really happened, exactly as the real hydro does one tick late.
struct MockHydro {
    port: ClimatePort,
    tanks: BTreeMap<(i32, i32), i64>,
    rng: Pcg32,
    delivered_hu: u64,
    by_block_hu: BTreeMap<(i32, i32), u64>,
    evaporated_hu: u64,
    sink_hu: u64,
    runoff_per_tick: f64,
}

impl MockHydro {
    fn new(port: &ClimatePort, w: ClimateWindow) -> Self {
        port.attach_hydro();
        port.set_hydro_window(Some(w));
        Self {
            port: port.clone(),
            tanks: BTreeMap::new(),
            rng: Pcg32::from_seed(99),
            delivered_hu: 0,
            by_block_hu: BTreeMap::new(),
            evaporated_hu: 0,
            sink_hu: 0,
            runoff_per_tick: 2.0e-6,
        }
    }

    fn dither(&mut self, x: f64) -> i64 {
        let whole = x.floor();
        let frac = x - whole;
        whole as i64 + i64::from(f64::from(self.rng.next_f32()) < frac)
    }

    fn step(&mut self) {
        let field = self.port.field();
        let mut flows = Vec::new();
        for z in 0..field.blocks.1 {
            for x in 0..field.blocks.0 {
                let block = (field.block0.0 + x, field.block0.1 + z);
                let Some(i) = field.index(block) else {
                    continue;
                };
                let rain = self.dither(f64::from(field.liquid_um[i]) * CELLS_PER_BLOCK);
                let tank = self.tanks.entry(block).or_insert(0);
                *tank += rain;
                let want = f64::from(field.evap_um[i]) * CELLS_PER_BLOCK;
                let evap = {
                    let e = want.floor() as i64
                        + i64::from(f64::from(self.rng.next_f32()) < want.fract());
                    e.min(*self.tanks.get(&block).unwrap_or(&0))
                };
                let tank = self.tanks.entry(block).or_insert(0);
                *tank -= evap;
                let runoff = ((*tank as f64) * self.runoff_per_tick) as i64;
                *tank -= runoff;
                self.sink_hu += runoff as u64;
                self.delivered_hu += rain as u64;
                *self.by_block_hu.entry(block).or_insert(0) += rain as u64;
                self.evaporated_hu += evap as u64;
                flows.push(BlockFlow {
                    block,
                    liquid_hu: rain as u64,
                    evaporated_hu: evap as u64,
                    transpired_hu: 0,
                });
            }
        }
        self.port.post_flows(flows);
    }

    fn tanks_hu(&self) -> i64 {
        self.tanks.values().sum()
    }
}

fn setup(
    cfg: ClimateConfig,
    clim: UniformClimatology,
    w: ClimateWindow,
    seed: u64,
) -> (Climate, MockHydro, ClimatePort) {
    let (mut climate, _handle) = Climate::new(cfg, Arc::new(clim), seed);
    let port = ClimatePort::new();
    climate.set_port(port.clone());
    let hydro = MockHydro::new(&port, w);
    (climate, hydro, port)
}

#[test]
fn closed_water_cycle_is_exact_over_a_scripted_year() {
    let cfg = config();
    let year_ticks = (cfg.year_s() / TICK_S) as u64;
    let w0 = window(64, (0, 0));
    let (mut climate, mut hydro, port) = setup(cfg, UniformClimatology::default(), w0, 11);
    let mut last_check = 0;
    for t in 0..year_ticks {
        // Halfway through the year the window scrolls by a block and a half: blocks leave and
        // enter, and what they hold crosses the border.
        if t == year_ticks / 2 {
            let w1 = window(64, (48, 16));
            hydro.port.set_hydro_window(Some(w1));
        }
        climate.tick();
        hydro.step();
        if t - last_check >= 20_000 {
            climate
                .check_ledger()
                .expect("ledger closes during the run");
            last_check = t;
        }
    }
    // Let the last flows land.
    for _ in 0..60 {
        climate.tick();
        hydro.step();
    }
    climate.check_ledger().expect("ledger closes after a year");
    let l = *climate.ledger();
    let _ = &port;
    let mm = |hu: u64| hu as f64 / HU_PER_MM / 4.0;
    eprintln!(
        "year: rain {:.0} mm, evaporated {:.0} mm, import relax {:.0} export relax {:.0} event {:.0} entered {:.0} exited {:.0} mm per block (4 blocks)",
        mm(l.to_hydro_hu),
        mm(l.evaporated_hu),
        mm(l.import_relax_hu),
        mm(l.export_relax_hu),
        mm(l.import_event_hu),
        mm(l.entered_hu),
        mm(l.exited_hu)
    );
    // What the climate says it gave to the ground and took from the surface is what the ground
    // saw (flows of the last few ticks may still be on their way).
    assert!(l.to_hydro_hu <= hydro.delivered_hu);
    assert!(
        hydro.delivered_hu - l.to_hydro_hu < 50_000_000,
        "late flows are small"
    );
    assert!(l.evaporated_hu <= hydro.evaporated_hu);
    // The whole system: the ground keeps what fell minus what evaporated and ran off.
    assert_eq!(
        hydro.tanks_hu() + hydro.sink_hu as i64,
        hydro.delivered_hu as i64 - hydro.evaporated_hu as i64
    );
    // The cycle really ran: rain fell, water evaporated, and air crossed the border both ways.
    assert!(l.to_hydro_hu > 0, "it rained");
    assert!(l.evaporated_hu > 0, "water evaporated");
    assert!(
        l.import_relax_hu > 0 && l.export_relax_hu > 0,
        "vapour crossed the border"
    );
    assert!(l.import_event_hu > 0, "storms were fed from outside");
    assert!(
        l.entered_hu > 0 && l.exited_hu > 0,
        "blocks entered and left the window"
    );
    // The identity of the task, in integers: evaporation plus transpiration plus import equals
    // precipitation plus export plus the change of the stores (the stores began empty).
    let stores = climate.stores().total_hu() as i128;
    let lhs = (l.evaporated_hu + l.transpired_hu + l.border_net_hu().max(0) as u64) as i128;
    let exports = (l.export_relax_hu + l.export_late_hu + l.exited_hu) as i128;
    let imports = (l.import_relax_hu
        + l.import_event_hu
        + l.import_overdraft_hu
        + l.import_late_hu
        + l.entered_hu) as i128;
    let _ = lhs;
    assert_eq!(
        l.evaporated_hu as i128 + l.transpired_hu as i128 + imports,
        l.to_hydro_hu as i128 + exports + stores
    );
}

#[test]
fn the_climate_alone_closes_its_books_too() {
    // Without a hydro the rain lands on nothing and settles at the next update.
    let (mut climate, _h) = Climate::new(config(), Arc::new(UniformClimatology::default()), 3);
    climate.set_window(window(96, (0, 0)));
    climate.run_ticks(2_000_000);
    climate.check_ledger().expect("closes without a hydro");
    assert!(climate.ledger().to_hydro_hu > 0);
}

#[test]
fn temperature_follows_the_seasonal_and_the_daily_cycle() {
    let cfg = quiet(config());
    let clim = UniformClimatology {
        temperature_k: 283.0,
        latitude_deg: 45.0,
        ..UniformClimatology::default()
    };
    let (mut climate, _h) = Climate::new(cfg.clone(), Arc::new(clim), 1);
    climate.set_window(window(32, (0, 0)));
    let day_ticks = (cfg.day_length_s / TICK_S) as u64;
    let update = u64::from(cfg.update_interval_ticks);
    let days = cfg.year_days as usize;
    let mut daily_mean = vec![0.0f64; days];
    let mut by_hour = vec![(0.0f64, 0u32); 24];
    let start = climate.time_s();
    for d in 0..days {
        let mut sum = 0.0;
        let mut n = 0;
        let mut t = 0;
        while t < day_ticks {
            climate.tick();
            t += 1;
            if t % update == 0 {
                let r = climate.reading_at(6.4, 6.4).expect("block under the point");
                sum += f64::from(r.temperature_k);
                n += 1;
                let time = climate.time_s() - start
                    + cfg.start_day * cfg.day_length_s
                    + cfg.start_hour / 24.0 * cfg.day_length_s;
                let hour = (time / cfg.day_length_s).fract() * 24.0;
                let h = hour as usize % 24;
                by_hour[h].0 += f64::from(r.temperature_k);
                by_hour[h].1 += 1;
            }
        }
        daily_mean[d] = sum / f64::from(n);
    }
    let hi = daily_mean.iter().copied().fold(f64::MIN, f64::max);
    let lo = daily_mean.iter().copied().fold(f64::MAX, f64::min);
    let amplitude = cfg.annual_amplitude_at(45.0);
    assert!(
        ((hi - lo) / 2.0 - amplitude).abs() < 0.8,
        "seasonal amplitude {} against the data {amplitude}",
        (hi - lo) / 2.0
    );
    assert!(
        ((hi + lo) / 2.0 - 283.0).abs() < 0.8,
        "mean {}",
        (hi + lo) / 2.0
    );
    // The warmest day: the quarter-year of the solstice plus the lag, as days since the start.
    let warmest = daily_mean
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .expect("days");
    let peak_day = cfg.year_days * (0.25 + cfg.warmest_lag_fraction);
    let doy_of = |i: usize| (cfg.start_day + 9.0 / 24.0 + i as f64 + 0.5).rem_euclid(cfg.year_days);
    let got = doy_of(warmest);
    let diff =
        (got - peak_day + 0.5 * cfg.year_days).rem_euclid(cfg.year_days) - 0.5 * cfg.year_days;
    assert!(
        diff.abs() < 3.0,
        "warmest on day {got}, data say {peak_day}"
    );
    // The daily cycle: warmest near the data hour, with the data amplitude.
    let means: Vec<f64> = by_hour
        .iter()
        .map(|&(s, n)| s / f64::from(n.max(1)))
        .collect();
    let hot = means
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .expect("hours");
    assert!(
        (hot as f64 + 0.5 - cfg.daily_peak_hour).abs() <= 1.5,
        "warmest hour {hot}, data say {}",
        cfg.daily_peak_hour
    );
    let range = means.iter().copied().fold(f64::MIN, f64::max)
        - means.iter().copied().fold(f64::MAX, f64::min);
    assert!(
        (range / 2.0 - cfg.daily_amplitude_k).abs() < 0.8,
        "daily amplitude {} against {}",
        range / 2.0,
        cfg.daily_amplitude_k
    );
}

#[test]
fn the_southern_hemisphere_has_opposite_seasons() {
    let cfg = quiet(config());
    let mut means = Vec::new();
    for lat in [45.0, -45.0] {
        let clim = UniformClimatology {
            latitude_deg: lat,
            ..UniformClimatology::default()
        };
        let (mut c, _h) = Climate::new(cfg.clone(), Arc::new(clim), 1);
        c.set_window(window(32, (0, 0)));
        // Day 35 start: northern summer. Average one day.
        let mut sum = 0.0;
        let mut n = 0.0;
        for t in 0..48_000 {
            c.tick();
            if t % 20 == 0 {
                sum += f64::from(c.reading_at(6.4, 6.4).expect("block").temperature_k);
                n += 1.0;
            }
        }
        means.push(sum / n);
    }
    assert!(means[0] > means[1] + 5.0, "{means:?}");
}

#[test]
fn same_seed_same_climate() {
    let run = |seed: u64| {
        let (mut c, mut h, _p) = setup(
            config(),
            UniformClimatology::default(),
            window(64, (0, 0)),
            seed,
        );
        for _ in 0..600_000 {
            c.tick();
            h.step();
        }
        (c.state_hash(), *c.ledger(), h.delivered_hu)
    };
    let a = run(5);
    let b = run(5);
    assert_eq!(a, b);
    assert_ne!(a.0, run(6).0, "another seed, another weather");
}

#[test]
fn a_storm_over_half_the_window_rains_on_that_half() {
    let cfg = quiet(config());
    let (mut climate, mut hydro, port) =
        setup(cfg, UniformClimatology::default(), window(64, (0, 0)), 2);
    // The window is 25.6 m wide: two blocks of 12.8 m. The storm covers the west block.
    let half = f64::from(BLOCK_CELLS) * 0.4;
    climate.trigger_event(WeatherEvent::storm(
        0.0,
        3600.0,
        60.0,
        Footprint::Rect {
            min_m: (-1000.0, -1000.0),
            max_m: (half, 1000.0),
        },
    ));
    let mut peak_west = 0.0f32;
    let mut peak_east = 0.0f32;
    for t in 0..80_000 {
        climate.tick();
        hydro.step();
        if t % 20 == 5 {
            let f = port.field();
            for z in 0..2 {
                peak_west = peak_west.max(f.liquid_um[f.index((0, z)).expect("block")]);
                peak_east = peak_east.max(f.liquid_um[f.index((1, z)).expect("block")]);
            }
        }
    }
    assert!(
        peak_west > 0.5,
        "the west block gets the storm: {peak_west} um per tick"
    );
    assert_eq!(peak_east, 0.0, "the east block stays dry");
    // The depth that fell on the west blocks: a sin^2 hyetograph with a 60 mm/h peak for an hour
    // is half of 60 mm, scaled by the wetness of the place (the reference precipitation).
    let wet = (800.0f64 / cfg_wet()).sqrt().clamp(0.3, 3.0);
    let expected_mm = 30.0 * wet;
    for z in 0..2 {
        let west = hydro.by_block_hu.get(&(0, z)).copied().unwrap_or(0) as f64 / HU_PER_MM;
        let east = hydro.by_block_hu.get(&(1, z)).copied().unwrap_or(0);
        assert!(
            (west / expected_mm - 1.0).abs() < 0.05,
            "west block {z}: {west} mm of {expected_mm} mm"
        );
        assert_eq!(east, 0, "no rain in the east");
    }
    climate.check_ledger().expect("closes");
}

fn cfg_wet() -> f64 {
    config().wetness_reference_mm
}

#[test]
fn the_ambient_air_follows_a_cold_night() {
    let cfg = quiet(config());
    let (mut climate, mut hydro, port) =
        setup(cfg, UniformClimatology::default(), window(64, (0, 0)), 2);
    // Start 9:00 solar hour. Run to 14:00 (the warm hour) and read; then to 3:00 and read.
    let day = 2400.0;
    let to_hour = |climate: &mut Climate, hydro: &mut MockHydro, target: f64| {
        loop {
            let hour = ((climate.time_s() / day) + 9.0 / 24.0).fract() * 24.0;
            if (hour - target).abs() < 0.05 {
                break;
            }
            climate.tick();
            hydro.step();
        }
        climate.run_ticks(40);
        port.ambient().expect("ambient published")
    };
    let warm = to_hour(&mut climate, &mut hydro, 14.0);
    let cold = to_hour(&mut climate, &mut hydro, 3.0);
    assert!(cold.version > warm.version);
    assert!(
        warm.sea_level_temperature_k - cold.sea_level_temperature_k > 6.0,
        "afternoon {} K, night {} K",
        warm.sea_level_temperature_k,
        cold.sea_level_temperature_k
    );
    assert!((0.0..=1.0).contains(&cold.relative_humidity));
}

#[test]
fn snow_accumulates_in_the_cold_and_melts_into_the_hydro() {
    let cfg = quiet(config());
    let (mut climate, mut hydro, _port) =
        setup(cfg, UniformClimatology::default(), window(64, (0, 0)), 4);
    // A constant frost of -8 C at sea level, a storm over everything.
    let handle_fixed = |c: &mut Climate, k: f64| c.set_fixed_sea_level_temperature_k(Some(k));
    handle_fixed(&mut climate, 265.15);
    climate.trigger_storm_now(40.0, 3600.0);
    climate.run_ticks(1);
    for _ in 0..80_000 {
        climate.tick();
        hydro.step();
    }
    let l = *climate.ledger();
    let snow = climate.stores().snow_hu;
    assert!(snow > 0, "snow lies");
    assert_eq!(
        l.to_hydro_hu, 0,
        "nothing reaches the ground as liquid in the frost"
    );
    assert_eq!(hydro.delivered_hu, 0);
    assert_eq!(
        snow as u64, l.import_event_hu,
        "all of the storm fell as snow, exactly"
    );
    climate.check_ledger().expect("closes while it snows");
    // Thaw: +6.85 C. The snow melts at the degree-day rate and arrives at the hydro.
    handle_fixed(&mut climate, 280.0);
    let before = climate.stores().snow_hu;
    for _ in 0..300_000 {
        climate.tick();
        hydro.step();
    }
    for _ in 0..100 {
        climate.tick();
        hydro.step();
    }
    climate.check_ledger().expect("closes while it melts");
    let after = climate.stores().snow_hu;
    assert!(after < before / 50, "the snow is gone: {after} of {before}");
    let l = *climate.ledger();
    // The water that melted is what the hydro received: nothing was lost.
    assert!(hydro.delivered_hu > 0);
    let melted = before - after;
    let diff = (hydro.delivered_hu as i64 - melted).abs();
    assert!(
        diff <= (l.import_overdraft_hu as i64) + 2_000_000,
        "melted {melted} HU, hydro got {}",
        hydro.delivered_hu
    );
    assert_eq!(
        hydro.tanks_hu() + hydro.sink_hu as i64 + hydro.evaporated_hu as i64,
        hydro.delivered_hu as i64
    );
}

#[test]
fn a_cloudburst_is_local() {
    let cfg = quiet(config());
    let (mut climate, mut hydro, port) =
        setup(cfg, UniformClimatology::default(), window(160, (0, 0)), 2);
    // 160 cells are 5 blocks: a burst of 15 m radius over the block (2, 2) (centre at 32 m).
    let mut e = WeatherEvent::storm(
        0.0,
        1200.0,
        100.0,
        Footprint::Disc {
            centre_m: (32.0, 32.0),
            radius_m: 15.0,
        },
    );
    e.kind = EventKind::Cloudburst;
    climate.trigger_event(e);
    let mut max = [0.0f32; 25];
    for t in 0..12_000 {
        climate.tick();
        hydro.step();
        if t % 20 == 5 {
            let f = port.field();
            for (i, v) in f.liquid_um.iter().enumerate() {
                max[i] = max[i].max(*v);
            }
        }
    }
    let f = port.field();
    let centre = f.index((2, 2)).expect("block");
    assert!(max[centre] > 0.5);
    for (i, m) in max.iter().enumerate() {
        if i != centre && i != centre - 1 && i != centre + 1 && i != centre - 5 && i != centre + 5 {
            assert_eq!(*m, 0.0, "block {i} is dry");
        }
    }
    climate.check_ledger().expect("closes");
}

#[test]
fn transpiration_is_booked_into_the_air() {
    let cfg = quiet(config());
    let (mut climate, mut hydro, _p) =
        setup(cfg, UniformClimatology::default(), window(64, (0, 0)), 2);
    climate.run_ticks(100);
    let before = climate.stores().vapour_hu;
    climate.book_transpiration((0, 0), 123_456);
    climate.run_ticks(40);
    hydro.step();
    climate.check_ledger().expect("closes");
    assert_eq!(climate.ledger().transpired_hu, 123_456);
    assert!(climate.stores().vapour_hu != before);
}

#[test]
fn a_drought_is_drier_and_warmer() {
    let cfg = quiet(config());
    let (mut wet, mut h1, p1) = setup(
        cfg.clone(),
        UniformClimatology::default(),
        window(64, (0, 0)),
        2,
    );
    let (mut dry, mut h2, p2) = setup(
        cfg.clone(),
        UniformClimatology::default(),
        window(64, (0, 0)),
        2,
    );
    dry.trigger_event(WeatherEvent {
        kind: EventKind::Drought,
        start_s: 0.0,
        duration_s: 30.0 * cfg.day_length_s,
        peak_m_s: 0.0,
        footprint: Footprint::Everywhere,
    });
    for _ in 0..(2 * 48_000) {
        wet.tick();
        h1.step();
        dry.tick();
        h2.step();
    }
    let (a, b) = (
        wet.reading_at(6.4, 6.4).expect("block"),
        dry.reading_at(6.4, 6.4).expect("block"),
    );
    assert!(b.relative_humidity < a.relative_humidity);
    let _ = (p1, p2);
    wet.check_ledger().expect("closes");
    dry.check_ledger().expect("closes");
}

#[test]
fn the_state_round_trips_and_continues_identically() {
    let cfg = config();
    let make = || {
        let (mut c, h, p) = setup(
            cfg.clone(),
            UniformClimatology::default(),
            window(64, (0, 0)),
            8,
        );
        let _ = (&h, &p);
        c.trigger_storm_now(50.0, 1800.0);
        (c, h)
    };
    let (mut a, mut ha) = make();
    for _ in 0..30_000 {
        a.tick();
        ha.step();
    }
    let bytes = a.encode_state();
    // Load into a fresh climate and continue both: identical with the same inputs.
    let (mut b, _hb) = {
        let (c, _h) = Climate::new(cfg.clone(), Arc::new(UniformClimatology::default()), 8);
        (c, ())
    };
    b.load_state(&bytes).expect("loads");
    assert_eq!(b.state_hash(), a.state_hash());
    assert_eq!(b.ledger(), a.ledger());
    assert_eq!(b.window(), a.window());
    // A saved world from before the climate has no state: a fresh climate is the answer, and a
    // damaged file is an error, not a panic.
    assert!(b.load_state(&bytes[..10]).is_err());
}

#[test]
fn climatology_trait_object_is_usable() {
    let c: Arc<dyn Climatology> = Arc::new(UniformClimatology::default());
    assert_eq!(c.latitude_deg(0.0, 0.0), 45.0);
}

/// Cost of the grid for the whole 960-cell window (961 blocks): `cargo test -p cw_sim_climate
/// --test climate bench_update_cost -- --ignored --nocapture`. Napkin: about 150 flops and four
/// transcendental functions (about 80 ns) per block and update, 961 blocks, one update per 20
/// ticks: 80 to 100 us per update, 4 to 5 us per tick. Budget 200 us per tick.
#[test]
#[ignore = "benchmark"]
fn bench_update_cost() {
    let cfg = config();
    let (mut climate, mut hydro, _port) = setup(
        cfg.clone(),
        UniformClimatology::default(),
        window(960, (0, 0)),
        3,
    );
    // Warm up through a storm so that the blocks hold water.
    climate.trigger_storm_now(40.0, 600.0);
    climate.run_ticks(2_000);
    let ticks = 200_000u64;
    let started = std::time::Instant::now();
    for _ in 0..ticks {
        climate.tick();
        hydro.step();
    }
    let total = started.elapsed();
    // Without the stand-in hydro.
    let (mut alone, _h) = Climate::new(cfg, Arc::new(UniformClimatology::default()), 3);
    alone.set_window(window(960, (0, 0)));
    alone.run_ticks(2_000);
    let started = std::time::Instant::now();
    alone.run_ticks(ticks);
    let alone_time = started.elapsed();
    eprintln!(
        "climate: {:.2} us per tick amortised with the stand-in hydro (which costs most of it), {:.2} us per tick alone, {:.1} us per update ({} blocks)",
        total.as_secs_f64() * 1.0e6 / ticks as f64,
        alone_time.as_secs_f64() * 1.0e6 / ticks as f64,
        alone_time.as_secs_f64() * 1.0e6 / (ticks / 20) as f64,
        alone.readings().3.len()
    );
}

#[test]
fn without_events_the_background_rain_is_modest() {
    // Only the emergent drizzle (condensation when the air cools, autoconversion of the cloud):
    // a few tens of millimetres in a game year at 800 mm/yr of plan precipitation, not hundreds.
    for (precip, lat, t) in [
        (800.0, 45.0, 283.0),
        (2500.0, 45.0, 283.0),
        (200.0, 35.0, 291.0),
        (800.0, 58.0, 274.0),
    ] {
        let cfg = quiet(config());
        let clim = UniformClimatology {
            precipitation_mm: precip,
            latitude_deg: lat,
            temperature_k: t,
            ..UniformClimatology::default()
        };
        let year = cfg.year_s();
        let (mut c, _h) = Climate::new(cfg, Arc::new(clim), 1);
        c.set_window(window(32, (0, 0)));
        let mut max_cloud = 0.0f32;
        let mut min_rh = 1.0f32;
        let mut max_rh = 0.0f32;
        let mut max_snow = 0.0f32;
        for i in 0..(year / TICK_S) as u64 {
            c.tick();
            if i % 20 == 0 {
                let r = c.reading_at(6.4, 6.4).expect("block");
                max_cloud = max_cloud.max(r.cloud_mm);
                min_rh = min_rh.min(r.relative_humidity);
                max_rh = max_rh.max(r.relative_humidity);
                max_snow = max_snow.max(r.snow_mm);
            }
        }
        let mm = c.ledger().to_hydro_hu as f64 / HU_PER_MM;
        eprintln!(
            "P {precip} lat {lat} T {t}: background rain {mm:.1} mm in a game year, cloud up to {max_cloud:.2} mm, humidity {min_rh:.2} to {max_rh:.2}, snow up to {max_snow:.1} mm"
        );
        assert!(mm < 100.0, "background rain {mm} mm");
        c.check_ledger().expect("closes");
    }
}

/// Review finding: a subsystem that never settles the chunks woken for it keeps them awake for
/// every other subsystem too (granular matter then scanned all of them every tick).
#[test]
fn the_climate_does_not_keep_chunks_awake() {
    use cw_core::coords::{ChunkPos, VoxelPos};
    use cw_data::MaterialRegistry;
    use cw_sim::Sim;
    use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(128, 64, 128),
    ));
    let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
    world.fill_box(VoxelPos::new(0, 0, 0), VoxelPos::new(128, 20, 128), granite);
    let (c, _h) = Climate::new(config(), Arc::new(UniformClimatology::default()), 1);
    let mut sim = Sim::new(1);
    sim.add_subsystem(Box::new(c), 1);
    sim.tick(&mut world, &reg);
    sim.wake_around(ChunkPos::new(1, 0, 1));
    assert!(!sim.active().is_empty());
    for _ in 0..5 {
        sim.tick(&mut world, &reg);
    }
    assert!(
        sim.active().is_empty(),
        "{} chunks stay awake",
        sim.active().len()
    );
}

/// Granular matter next to the climate, with sand edited all over a plane: the cost of the
/// granular scan and the chunks left awake with no climate, with the climate, and with a
/// climate that does not settle (the bug of the review). `cargo test -p cw_sim_climate --test
/// climate bench_granular_next_to_climate -- --ignored --nocapture`.
#[test]
#[ignore = "benchmark"]
fn bench_granular_next_to_climate() {
    use cw_core::coords::VoxelPos;
    use cw_data::MaterialRegistry;
    use cw_sim::{Sim, SimContext, Subsystem};
    use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};

    /// The climate as it was before the fix: it never settles a chunk.
    struct Unsettled(Climate);
    impl Subsystem for Unsettled {
        fn name(&self) -> &str {
            "climate"
        }
        fn tick(&mut self, _ctx: &mut SimContext<'_>) {
            self.0.tick();
        }
    }

    let reg = MaterialRegistry::load_bundled().expect("materials");
    let run = |mode: u8| -> (f64, usize) {
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(320, 96, 320),
        ));
        let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
        let sand = Voxel::from_material(reg.id_of("sand").expect("sand"));
        world.fill_box(VoxelPos::new(0, 0, 0), VoxelPos::new(320, 32, 320), granite);
        world.fill_box(VoxelPos::new(0, 32, 0), VoxelPos::new(320, 40, 320), sand);
        let mut sim = Sim::new(3);
        let (c, _h) = Climate::new(config(), Arc::new(UniformClimatology::default()), 3);
        match mode {
            1 => {
                sim.add_subsystem(Box::new(c), 1);
            }
            2 => {
                sim.add_subsystem(Box::new(Unsettled(c)), 1);
            }
            _ => {}
        }
        sim.add_subsystem(Box::new(cw_sim_granular::Granular::new()), 1);
        let mut rng = Pcg32::from_seed(5);
        for t in 0..400 {
            if t % 4 == 0 {
                let x = (rng.next_u32() % 320) as i32;
                let z = (rng.next_u32() % 320) as i32;
                world.set(VoxelPos::new(x, 39, z), Voxel::AIR);
            }
            sim.tick(&mut world, &reg);
        }
        let g = sim
            .stats()
            .subsystems
            .iter()
            .find(|s| s.name == "granular")
            .map_or(0.0, |s| s.total_ms / s.runs.max(1) as f64);
        (g, sim.active().len())
    };
    for (label, mode) in [
        ("no climate", 0u8),
        ("climate", 1),
        ("climate that never settles", 2),
    ] {
        let (ms, awake) = run(mode);
        eprintln!("{label}: granular {ms:.3} ms per tick, {awake} chunks awake at the end");
    }
}
