//! How loud the ambient beds are: pure functions of the weather, the distances and the shelter.

/// Wind at which the wind bed is at full gain, m/s.
const FULL_WIND_M_S: f32 = 16.0;
/// Gain of the air in a dead calm.
const CALM_GAIN: f32 = 0.05;
/// Share of the wind and the rain that is lost deep underground.
const UNDERGROUND_LOSS: f32 = 0.93;
/// Distances at which water and a fire are at full gain and no longer heard, m.
const WATER_REACH_M: (f32, f32) = (1.5, 22.0);
const FIRE_REACH_M: (f32, f32) = (1.0, 16.0);
/// Low-pass cutoffs of the outdoor beds, Hz: in the open and deep underground.
const OPEN_CUTOFF_HZ: f32 = 16_000.0;
const CAVE_CUTOFF_HZ: f32 = 350.0;
/// Cutoff of the wind in a calm, Hz; it opens up to [`OPEN_CUTOFF_HZ`] as the wind rises.
const CALM_CUTOFF_HZ: f32 = 700.0;

/// What the ambient beds depend on.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AmbientLevels {
    /// Wind near the ground, m/s.
    pub wind_speed_m_s: f32,
    /// Rain, 0 to 1.
    pub rain_intensity: f32,
    /// Shelter by rock or a roof, 0 (open sky) to 1 (deep in a cave).
    pub underground: f32,
    /// Distance to the nearest water, m (`None`: none near).
    pub water_distance_m: Option<f32>,
    /// Distance to the nearest burning machine, m (`None`: none near).
    pub fire_distance_m: Option<f32>,
}

/// Gains of the ambient beds, 0 to 1.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AmbientGains {
    /// Wind.
    pub wind: f32,
    /// Rain.
    pub rain: f32,
    /// Running water.
    pub water: f32,
    /// Hearth fire.
    pub fire: f32,
}

/// `value` clamped to 0 to 1; what is not a number counts as 0.
fn unit(value: f32) -> f32 {
    if value.is_nan() {
        0.0
    } else {
        value.clamp(0.0, 1.0)
    }
}

/// 1 within `near` metres, easing to 0 at `far`.
fn falloff(distance_m: Option<f32>, (near, far): (f32, f32)) -> f32 {
    distance_m.map_or(0.0, |d| {
        let share = unit((far - d) / (far - near));
        share * share
    })
}

/// The gains of the beds: wind and rain rise with the weather and fade underground, water and
/// fire fade with the distance.
pub fn compute_ambient_gains(levels: &AmbientLevels) -> AmbientGains {
    let outdoor = 1.0 - UNDERGROUND_LOSS * unit(levels.underground);
    let wind = unit(levels.wind_speed_m_s / FULL_WIND_M_S).powf(0.8);
    AmbientGains {
        wind: outdoor * (CALM_GAIN + (1.0 - CALM_GAIN) * wind),
        rain: outdoor * unit(levels.rain_intensity).sqrt(),
        water: falloff(levels.water_distance_m, WATER_REACH_M),
        fire: falloff(levels.fire_distance_m, FIRE_REACH_M),
    }
}

/// Low-pass cutoffs of the wind and the rain bed, Hz: a strong wind is brighter, and rock takes
/// the high frequencies of both.
pub fn outdoor_cutoffs_hz(levels: &AmbientLevels) -> (f32, f32) {
    // Between two frequencies by a share of the octaves.
    let between = |low: f32, high: f32, share: f32| low * (high / low).powf(share);
    let open = 1.0 - unit(levels.underground);
    let wind = unit(levels.wind_speed_m_s / FULL_WIND_M_S);
    let wind_hz = between(CALM_CUTOFF_HZ, OPEN_CUTOFF_HZ, wind);
    (
        between(CAVE_CUTOFF_HZ, wind_hz, open),
        between(CAVE_CUTOFF_HZ, OPEN_CUTOFF_HZ, open),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const STORM: AmbientLevels = AmbientLevels {
        wind_speed_m_s: 9.0,
        rain_intensity: 0.7,
        underground: 0.0,
        water_distance_m: Some(6.0),
        fire_distance_m: Some(4.0),
    };

    /// Checks that `gain` never falls (or never rises) as `set` goes through 0 to `max`, and
    /// that it does change.
    fn monotonic(
        max: f32,
        rising: bool,
        set: impl Fn(&mut AmbientLevels, f32),
        gain: impl Fn(AmbientGains) -> f32,
    ) {
        let at = |i: u16| {
            let mut levels = STORM;
            set(&mut levels, max * f32::from(i) / 100.0);
            gain(compute_ambient_gains(&levels))
        };
        for i in 0..100 {
            let step = at(i + 1) - at(i);
            assert!(if rising { step >= 0.0 } else { step <= 0.0 }, "at {i}");
        }
        assert!((at(100) - at(0)).abs() > 0.3);
    }

    #[test]
    fn gains_follow_the_weather_the_distances_and_the_shelter() {
        monotonic(30.0, true, |l, v| l.wind_speed_m_s = v, |g| g.wind);
        monotonic(1.0, true, |l, v| l.rain_intensity = v, |g| g.rain);
        monotonic(
            40.0,
            false,
            |l, v| l.water_distance_m = Some(v),
            |g| g.water,
        );
        monotonic(40.0, false, |l, v| l.fire_distance_m = Some(v), |g| g.fire);
        monotonic(1.0, false, |l, v| l.underground = v, |g| g.wind);
        monotonic(1.0, false, |l, v| l.underground = v, |g| g.rain);
        let cave = AmbientLevels {
            underground: 1.0,
            ..STORM
        };
        let (open, cave) = (compute_ambient_gains(&STORM), compute_ambient_gains(&cave));
        assert_eq!((open.water, open.fire), (cave.water, cave.fire));
        assert!(cave.rain < 0.1 * open.rain && cave.wind < 0.1 * open.wind);
        let far = AmbientLevels {
            water_distance_m: Some(50.0),
            fire_distance_m: None,
            ..STORM
        };
        let far = compute_ambient_gains(&far);
        assert_eq!((far.water, far.fire), (0.0, 0.0));
    }

    #[test]
    fn gains_stay_in_range_whatever_comes_in() {
        let odd = [-5.0, 0.0, 0.5, 1.0e9, f32::INFINITY, f32::NAN];
        for a in odd {
            for b in odd {
                let levels = AmbientLevels {
                    wind_speed_m_s: a,
                    rain_intensity: b,
                    underground: a,
                    water_distance_m: Some(b),
                    fire_distance_m: Some(a),
                };
                let g = compute_ambient_gains(&levels);
                for v in [g.wind, g.rain, g.water, g.fire] {
                    assert!((0.0..=1.0).contains(&v), "{levels:?}: {g:?}");
                }
                let (wind_hz, rain_hz) = outdoor_cutoffs_hz(&levels);
                for hz in [wind_hz, rain_hz] {
                    assert!((300.0..=16_001.0).contains(&hz), "{levels:?}: {hz} Hz");
                }
            }
        }
    }

    #[test]
    fn rock_muffles_and_a_storm_is_brighter_than_a_breeze() {
        let cutoffs = |wind_speed_m_s, underground| {
            outdoor_cutoffs_hz(&AmbientLevels {
                wind_speed_m_s,
                underground,
                ..STORM
            })
        };
        assert!(cutoffs(14.0, 0.0).0 > 4.0 * cutoffs(1.0, 0.0).0);
        let (open, cave) = (cutoffs(9.0, 0.0), cutoffs(9.0, 1.0));
        assert!(cave.0 < 0.2 * open.0 && cave.1 < 0.1 * open.1);
    }
}
