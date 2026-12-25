//! The surface wind of the climate blocks (R8 stage 3): a closed-form, deterministic 2D field.
//!
//! * **Synoptic wind**: the large-scale wind of the weather systems passing over the window. It
//!   starts at [`WindConfig::base_wind_m_s`], turns once around the compass in
//!   [`WindConfig::rotation_period_days`] (with a wobble) and swings in speed over the days, all
//!   phased by the world seed.
//! * **Gusts**: two sines of a few minutes along the wind, phased per block.
//! * **Storms**: heavy precipitation adds up to [`WindConfig::storm_boost_m_s`] (downdrafts).
//! * **Terrain**: a block above the mean of its four neighbours is exposed (ridge speed-up), one
//!   below is sheltered (valley damping), and a steep slope turns the up- or downslope part of
//!   the wind along the contours (keeping its speed).
//!
//! The wind is an output of the state (time, place, precipitation): it is not saved and needs no
//! ledger.

use crate::config::WindConfig;
use cw_core::rng::derive_seed;
use std::f64::consts::TAU;

/// Periods of the two gust sines, s (minutes: the gusts the vegetation shows).
const GUST_PERIODS_S: [f64; 2] = [173.0, 47.0];
/// Weights of the two gust sines (sum 1).
const GUST_WEIGHTS: [f64; 2] = [0.65, 0.35];
/// The wobble of the synoptic direction, rad, and its period as a share of the rotation period.
const WOBBLE_RAD: f64 = 0.45;
const WOBBLE_SHARE: f64 = 0.37;
/// Period of the speed swing as a share of the rotation period.
const SWING_SHARE: f64 = 0.61;
/// Below this a vector has no direction.
const TINY: f64 = 1.0e-9;

/// The shape of the ground around a block, fixed by the place.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BlockTerrain {
    /// Height of the block above the mean of its four neighbours, m (negative in a valley).
    pub rel_elev_m: f64,
    /// Gradient of the ground (dh/dx, dh/dz), rise over run.
    pub slope: [f64; 2],
}

impl BlockTerrain {
    /// The terrain of the block centred at `(x_m, z_m)` from the ground height `ground(x, z)` at
    /// its centre and at the centres of its four neighbours `spacing_m` away.
    pub fn sample(ground: impl Fn(f64, f64) -> f64, x_m: f64, z_m: f64, spacing_m: f64) -> Self {
        let h = ground(x_m, z_m);
        let (west, east) = (ground(x_m - spacing_m, z_m), ground(x_m + spacing_m, z_m));
        let (north, south) = (ground(x_m, z_m - spacing_m), ground(x_m, z_m + spacing_m));
        let finite = [h, west, east, north, south].iter().all(|v| v.is_finite());
        if !finite || spacing_m <= 0.0 {
            return Self::default();
        }
        let mean = 0.25 * (west + east + north + south);
        Self {
            rel_elev_m: h - mean,
            slope: [
                (east - west) / (2.0 * spacing_m),
                (south - north) / (2.0 * spacing_m),
            ],
        }
    }

    /// Factor on the wind speed: above 1 on a ridge, below 1 in a valley.
    pub fn exposure(&self, cfg: &WindConfig) -> f64 {
        let r = self.rel_elev_m / cfg.relief_scale_m;
        if r >= 0.0 {
            1.0 + cfg.ridge_factor * r.tanh()
        } else {
            1.0 - cfg.valley_shelter * (-r).tanh()
        }
    }

    /// Turns `wind` towards the contours by the steepness (its speed is kept).
    pub fn deflect(&self, cfg: &WindConfig, wind: [f64; 2]) -> [f64; 2] {
        let s = self.slope[0].hypot(self.slope[1]);
        let speed = wind[0].hypot(wind[1]);
        if s < TINY || speed < TINY {
            return wind;
        }
        let n = [self.slope[0] / s, self.slope[1] / s];
        let along_slope = wind[0] * n[0] + wind[1] * n[1];
        let k = cfg.contour_deflection * (s / cfg.slope_scale).tanh();
        let turned = [
            wind[0] - k * along_slope * n[0],
            wind[1] - k * along_slope * n[1],
        ];
        let len = turned[0].hypot(turned[1]);
        if len < TINY {
            // Straight up the fall line with full deflection: keep the wind as it was.
            return wind;
        }
        [turned[0] * speed / len, turned[1] * speed / len]
    }
}

/// A phase in `0..TAU` drawn from the seed and a salt.
fn phase(seed: u64, salt: u64) -> f64 {
    (derive_seed(seed, &[0x7769_6e64, salt]) >> 11) as f64 / (1u64 << 53) as f64 * TAU
}

/// The synoptic wind (x, z) in m/s at `game_day` days after the start of the world.
pub fn synoptic_wind_m_s(cfg: &WindConfig, seed: u64, game_day: f64) -> [f64; 2] {
    let base = [
        f64::from(cfg.base_wind_m_s[0]),
        f64::from(cfg.base_wind_m_s[1]),
    ];
    let speed0 = base[0].hypot(base[1]);
    if speed0 < TINY || !game_day.is_finite() {
        return [0.0, 0.0];
    }
    let angle0 = base[1].atan2(base[0]);
    let (turn, swing) = if cfg.rotation_period_days > 0.0 {
        let p = cfg.rotation_period_days;
        let wobble = WOBBLE_RAD * (TAU * game_day / (p * WOBBLE_SHARE) + phase(seed, 1)).sin();
        let swing = (TAU * game_day / (p * SWING_SHARE) + phase(seed, 2)).sin();
        // The wobble and swing start from zero: the world begins with the configured wind.
        let wobble0 = WOBBLE_RAD * phase(seed, 1).sin();
        let swing0 = phase(seed, 2).sin();
        (TAU * game_day / p + wobble - wobble0, swing - swing0)
    } else {
        (0.0, 0.0)
    };
    let speed = (speed0 * (1.0 + cfg.speed_swing * swing)).max(0.0);
    let a = angle0 + turn;
    [speed * a.cos(), speed * a.sin()]
}

/// The gust of a block, m/s along the wind (positive or negative), at climate time `t_s`.
pub fn gust_m_s(cfg: &WindConfig, seed: u64, block: (i32, i32), t_s: f64) -> f64 {
    let salt = (u64::from(block.0 as u32) << 32) | u64::from(block.1 as u32);
    let phi = (derive_seed(seed, &[0x6775_7374, salt]) >> 11) as f64 / (1u64 << 53) as f64 * TAU;
    let wave = GUST_PERIODS_S
        .iter()
        .zip(GUST_WEIGHTS)
        .enumerate()
        .map(|(i, (p, w))| w * (TAU * t_s / p + phi * (1.0 + 0.7 * i as f64)).sin())
        .sum::<f64>();
    cfg.gust_amp_m_s * wave
}

/// The extra wind of precipitation `precip_mm_h`, m/s: 0 when dry, at most
/// [`WindConfig::storm_boost_m_s`].
pub fn storm_boost_m_s(cfg: &WindConfig, precip_mm_h: f64) -> f64 {
    if !precip_mm_h.is_finite() || precip_mm_h <= 0.0 {
        return 0.0;
    }
    cfg.storm_boost_m_s * (precip_mm_h / cfg.storm_reference_mm_h).min(1.0)
}

/// The surface wind (x, z) of a block in m/s from the synoptic wind, its gust, the
/// precipitation over it and its terrain, limited to [`WindConfig::max_wind_m_s`].
pub fn block_wind_m_s(
    cfg: &WindConfig,
    synoptic: [f64; 2],
    gust_m_s: f64,
    precip_mm_h: f64,
    terrain: &BlockTerrain,
) -> [f64; 2] {
    let speed0 = synoptic[0].hypot(synoptic[1]);
    if speed0 < TINY {
        return [0.0, 0.0];
    }
    let dir = [synoptic[0] / speed0, synoptic[1] / speed0];
    let speed = (speed0 + gust_m_s).max(0.0) + storm_boost_m_s(cfg, precip_mm_h);
    let speed = (speed * terrain.exposure(cfg)).clamp(0.0, cfg.max_wind_m_s);
    terrain.deflect(cfg, [dir[0] * speed, dir[1] * speed])
}

/// Compass direction the wind blows **from** (meteorological convention), as one of 16 points.
/// North is -z (the north edge of the world is z = 0), east is +x.
pub fn compass_from(wind_xz: [f32; 2]) -> &'static str {
    const POINTS: [&str; 16] = [
        "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW",
        "NW", "NNW",
    ];
    let (x, z) = (f64::from(wind_xz[0]), f64::from(wind_xz[1]));
    if x.hypot(z) < 1.0e-3 || !x.is_finite() || !z.is_finite() {
        return "calm";
    }
    // The wind comes from -wind; bearing clockwise from north (-z) towards east (+x).
    let (fx, fz) = (-x, -z);
    let bearing = fx.atan2(-fz).rem_euclid(TAU);
    let i = ((bearing / TAU * 16.0).round() as usize) % 16;
    POINTS[i]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> WindConfig {
        WindConfig::default()
    }

    fn speed(w: [f64; 2]) -> f64 {
        w[0].hypot(w[1])
    }

    #[test]
    fn the_world_starts_with_the_configured_wind_and_it_turns() {
        let c = cfg();
        let w0 = synoptic_wind_m_s(&c, 42, 0.0);
        assert!(
            (w0[0] - 3.0).abs() < 1.0e-6 && (w0[1] - 1.2).abs() < 1.0e-6,
            "{w0:?}"
        );
        let later = synoptic_wind_m_s(&c, 42, c.rotation_period_days * 0.25);
        let a0 = w0[1].atan2(w0[0]);
        let a1 = later[1].atan2(later[0]);
        assert!((a1 - a0).abs() > 0.5, "turned: {a0} -> {a1}");
        // Bounded by the swing.
        let s0 = speed(w0);
        for d in 0..200 {
            let s = speed(synoptic_wind_m_s(&c, 42, f64::from(d) * 0.13));
            assert!(s <= s0 * (1.0 + 2.0 * c.speed_swing) + 1.0e-9, "{s}");
        }
        // Another seed, another sequence (but the same start).
        let other = synoptic_wind_m_s(&c, 43, c.rotation_period_days * 0.25);
        assert_ne!(later, other);
    }

    #[test]
    fn ridges_speed_up_valleys_shelter_and_slopes_deflect() {
        let c = cfg();
        let flat = BlockTerrain::default();
        let ridge = BlockTerrain {
            rel_elev_m: 15.0,
            slope: [0.0, 0.0],
        };
        let valley = BlockTerrain {
            rel_elev_m: -15.0,
            slope: [0.0, 0.0],
        };
        let syn = [4.0, 0.0];
        let s_flat = speed(block_wind_m_s(&c, syn, 0.0, 0.0, &flat));
        let s_ridge = speed(block_wind_m_s(&c, syn, 0.0, 0.0, &ridge));
        let s_valley = speed(block_wind_m_s(&c, syn, 0.0, 0.0, &valley));
        assert!((s_flat - 4.0).abs() < 1.0e-9);
        assert!(s_ridge > s_flat && s_ridge <= 4.0 * (1.0 + c.ridge_factor));
        assert!(s_valley < s_flat && s_valley >= 4.0 * (1.0 - c.valley_shelter));
        // A slope rising towards +x turns a +x wind towards the contours (z), same speed.
        let slope = BlockTerrain {
            rel_elev_m: 0.0,
            slope: [0.6, 0.0],
        };
        let w = block_wind_m_s(&c, [4.0, 1.0], 0.0, 0.0, &slope);
        assert!((speed(w) - speed([4.0, 1.0])).abs() < 1.0e-9);
        assert!(w[1] / w[0] > 0.25, "turned along the contour: {w:?}");
    }

    #[test]
    fn storms_boost_within_bounds_and_the_cap_holds() {
        let c = cfg();
        assert_eq!(storm_boost_m_s(&c, 0.0), 0.0);
        assert_eq!(storm_boost_m_s(&c, f64::NAN), 0.0);
        assert!((storm_boost_m_s(&c, 10.0) - 3.0).abs() < 1.0e-9);
        assert_eq!(storm_boost_m_s(&c, 500.0), c.storm_boost_m_s);
        let w = block_wind_m_s(
            &c,
            [30.0, 0.0],
            5.0,
            100.0,
            &BlockTerrain {
                rel_elev_m: 50.0,
                slope: [0.0, 0.0],
            },
        );
        assert!((speed(w) - c.max_wind_m_s).abs() < 1.0e-9);
        assert_eq!(
            block_wind_m_s(&c, [0.0, 0.0], 3.0, 50.0, &flat()),
            [0.0, 0.0]
        );
    }

    fn flat() -> BlockTerrain {
        BlockTerrain::default()
    }

    #[test]
    fn gusts_are_bounded_and_differ_between_blocks() {
        let c = cfg();
        for t in 0..500 {
            let g = gust_m_s(&c, 7, (3, 4), f64::from(t) * 1.7);
            assert!(g.abs() <= c.gust_amp_m_s + 1.0e-9);
        }
        assert_ne!(
            gust_m_s(&c, 7, (3, 4), 100.0),
            gust_m_s(&c, 7, (4, 4), 100.0)
        );
        assert_eq!(
            gust_m_s(&c, 7, (3, 4), 100.0),
            gust_m_s(&c, 7, (3, 4), 100.0)
        );
    }

    #[test]
    fn terrain_is_sampled_from_the_neighbours() {
        // A cone peaking at the origin: the centre block is a ridge, a block off the peak
        // slopes down and away.
        let cone = |x: f64, z: f64| 100.0 - 0.5 * x.hypot(z);
        let top = BlockTerrain::sample(cone, 0.0, 0.0, 12.8);
        assert!(top.rel_elev_m > 5.0, "{top:?}");
        assert!(top.slope[0].abs() < 1.0e-9 && top.slope[1].abs() < 1.0e-9);
        let side = BlockTerrain::sample(cone, 40.0, 0.0, 12.8);
        assert!(side.slope[0] < -0.4, "{side:?}");
        let bowl = BlockTerrain::sample(|x, z| 0.5 * x.hypot(z), 0.0, 0.0, 12.8);
        assert!(bowl.rel_elev_m < -5.0);
        assert_eq!(
            BlockTerrain::sample(|_, _| f64::NAN, 0.0, 0.0, 12.8),
            BlockTerrain::default()
        );
    }

    #[test]
    fn the_compass_names_where_the_wind_comes_from() {
        // Blowing towards +x (east) comes from the west.
        assert_eq!(compass_from([5.0, 0.0]), "W");
        // Blowing towards +z (south) comes from the north.
        assert_eq!(compass_from([0.0, 5.0]), "N");
        assert_eq!(compass_from([-3.0, -3.0]), "SE");
        assert_eq!(compass_from([0.0, 0.0]), "calm");
    }
}
