//! When the wildlife and the caves are heard: birds in the woods by day, an owl on a calm night
//! there, and drops underground. A pure function of the seed, the time steps and the surroundings.

use crate::ambience::{AmbientLevels, ramp, unit};
use crate::synth::SfxKind;
use cw_core::glam::Vec3;
use cw_core::rng::Pcg32;

/// Height of the sun above which birds sing and below which the owl hoots, degrees.
const BIRD_SUN_DEG: f32 = -2.0;
const OWL_SUN_DEG: f32 = -4.0;
/// Foliage from which there are woods to live in.
const WOODS_COVER: f32 = 0.15;
/// Rain in which birds and the owl fall silent.
const BIRD_RAIN: f32 = 0.35;
const OWL_RAIN: f32 = 0.25;
/// Shelter from which the woods are out of earshot, and from which a cave drips.
const WOODS_SHELTER: f32 = 0.4;
const CAVE_SHELTER: f32 = 0.6;
/// How much more often birds sing while the sun is low: a share, and the heights of the sun
/// between which it comes and goes, degrees.
const DAWN_CHORUS: f32 = 0.4;
const DAWN_STARTS_DEG: (f32, f32) = (-2.0, 1.0);
const DAWN_ENDS_DEG: (f32, f32) = (24.0, 14.0);
/// How much more often a cave drips in the rain, and with water nearer than this, m.
const RAIN_SEEPAGE: f32 = 0.2;
const POOL_SEEPAGE: f32 = 0.15;
const POOL_REACH_M: f32 = 12.0;

const BIRDS: [SfxKind; 3] = [SfxKind::BirdChirpA, SfxKind::BirdChirpB, SfxKind::BirdTrill];

/// A call that is due.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmbientCall {
    /// The sound.
    pub kind: SfxKind,
    /// Loudness, 1 for the plain sound.
    pub gain: f32,
    /// Playback rate, 1 for the plain sound.
    pub pitch: f32,
    /// Where it comes from, seen from the ears, world axes, m.
    pub offset_m: Vec3,
}

/// Who may be heard. The conditions exclude each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Voice {
    Birds,
    Owl,
    Drips,
}

/// How a voice sounds; every range is drawn from evenly.
struct Habit {
    /// Pause between two calls at the usual pace, s.
    pause_s: (f32, f32),
    gain: (f32, f32),
    pitch: (f32, f32),
    /// Horizontal distance and height over the ears, m.
    distance_m: (f32, f32),
    height_m: (f32, f32),
}

impl Voice {
    const ALL: [Self; 3] = [Self::Birds, Self::Owl, Self::Drips];

    /// Who is heard in these surroundings, and how much faster than usual.
    fn heard(levels: &AmbientLevels) -> Option<(Self, f32)> {
        if levels.underground > CAVE_SHELTER {
            let pool = levels.water_distance_m.is_some_and(|d| d < POOL_REACH_M);
            let seepage = RAIN_SEEPAGE * unit(levels.rain_intensity)
                + POOL_SEEPAGE * f32::from(u8::from(pool));
            return Some((Self::Drips, 1.0 + seepage));
        }
        let woods = levels.canopy_cover > WOODS_COVER && levels.underground < WOODS_SHELTER;
        let (sun, rain) = (levels.sun_elevation_deg, levels.rain_intensity);
        if woods && sun > BIRD_SUN_DEG && rain < BIRD_RAIN {
            let low = ramp(sun, DAWN_STARTS_DEG) * ramp(sun, DAWN_ENDS_DEG);
            Some((Self::Birds, 1.0 + DAWN_CHORUS * low))
        } else if woods && sun < OWL_SUN_DEG && rain < OWL_RAIN {
            Some((Self::Owl, 1.0))
        } else {
            None
        }
    }

    fn habit(self) -> Habit {
        match self {
            Self::Birds => Habit {
                pause_s: (7.0, 15.0),
                gain: (0.3, 0.55),
                pitch: (0.92, 1.08),
                distance_m: (5.0, 13.0),
                height_m: (2.0, 7.0),
            },
            Self::Owl => Habit {
                pause_s: (28.0, 60.0),
                gain: (0.4, 0.6),
                pitch: (0.95, 1.04),
                distance_m: (10.0, 16.0),
                height_m: (3.0, 8.0),
            },
            Self::Drips => Habit {
                pause_s: (5.5, 12.0),
                gain: (0.35, 0.65),
                pitch: (0.85, 1.18),
                distance_m: (2.0, 7.0),
                height_m: (-1.5, 0.5),
            },
        }
    }
}

/// Decides when the wildlife and the caves are heard.
#[derive(Clone, Debug)]
pub struct AmbientScheduler {
    rng: Pcg32,
    /// Time until the next call of every [`Voice`], s; it stands still while it is not heard.
    wait_s: [f32; 3],
    last_bird: usize,
}

impl AmbientScheduler {
    /// A scheduler whose calls follow from `seed`. The first call comes after a full pause.
    pub fn new(seed: u64) -> Self {
        let mut rng = Pcg32::from_seed(seed);
        let wait_s = Voice::ALL.map(|v| draw(&mut rng, v.habit().pause_s));
        Self {
            rng,
            wait_s,
            last_bird: 0,
        }
    }

    /// Lets `dt_s` seconds go by in the surroundings `levels`; returns the call that is due, at
    /// most one per step.
    pub fn step(&mut self, dt_s: f32, levels: &AmbientLevels) -> Option<AmbientCall> {
        let (voice, pace) = Voice::heard(levels)?;
        // `max` also turns what is not a number into no time at all.
        let wait_s = &mut self.wait_s[voice as usize];
        *wait_s -= pace * dt_s.max(0.0);
        if *wait_s > 0.0 {
            return None;
        }
        let habit = voice.habit();
        *wait_s = draw(&mut self.rng, habit.pause_s);
        let kind = match voice {
            Voice::Birds => self.next_bird(),
            Voice::Owl => SfxKind::OwlHoot,
            Voice::Drips => SfxKind::CaveDrip,
        };
        let rng = &mut self.rng;
        let (sin, cos) = draw(rng, (0.0, std::f32::consts::TAU)).sin_cos();
        let distance_m = draw(rng, habit.distance_m);
        Some(AmbientCall {
            kind,
            gain: draw(rng, habit.gain),
            pitch: draw(rng, habit.pitch),
            offset_m: Vec3::new(
                distance_m * cos,
                draw(rng, habit.height_m),
                distance_m * sin,
            ),
        })
    }

    /// Another bird than the last one.
    fn next_bird(&mut self) -> SfxKind {
        let further = 1 + (self.rng.next_u32() % 2) as usize;
        self.last_bird = (self.last_bird + further) % BIRDS.len();
        BIRDS[self.last_bird]
    }
}

fn draw(rng: &mut Pcg32, (lo, hi): (f32, f32)) -> f32 {
    lo + (hi - lo) * rng.next_f32()
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT_S: f32 = 0.05;
    const HOUR_S: f32 = 3600.0;

    fn woods(sun_elevation_deg: f32) -> AmbientLevels {
        AmbientLevels {
            sun_elevation_deg,
            canopy_cover: 0.7,
            ..AmbientLevels::default()
        }
    }

    fn cave() -> AmbientLevels {
        AmbientLevels {
            underground: 1.0,
            ..woods(40.0)
        }
    }

    /// The calls of an hour, with their times, s.
    fn hour(levels: &AmbientLevels) -> Vec<(f32, AmbientCall)> {
        let mut s = AmbientScheduler::new(7);
        let steps = (HOUR_S / DT_S) as u32;
        (0..steps)
            .filter_map(|i| Some((i as f32 * DT_S, s.step(DT_S, levels)?)))
            .collect()
    }

    /// Checks that all calls are of `kinds` and their pauses within `pause_s`.
    fn check(levels: &AmbientLevels, kinds: &[SfxKind], (shortest, longest): (f32, f32)) {
        let calls = hour(levels);
        for k in kinds {
            assert!(calls.iter().any(|(_, c)| c.kind == *k), "{k:?} is missing");
        }
        for (_, c) in &calls {
            assert!(kinds.contains(&c.kind), "{c:?} in {levels:?}");
            assert!((0.2..=0.7).contains(&c.gain), "{c:?}");
            assert!((0.8..=1.2).contains(&c.pitch), "{c:?}");
            assert!((1.5..20.0).contains(&c.offset_m.length()), "{c:?}");
        }
        for w in calls.windows(2) {
            let pause_s = w[1].0 - w[0].0;
            assert!(
                (shortest - 0.1..=longest + 0.1).contains(&pause_s),
                "{pause_s}"
            );
            assert!(w[0].1.pitch != w[1].1.pitch && w[0].1.gain != w[1].1.gain);
        }
    }

    #[test]
    fn birds_sing_by_day_owls_hoot_at_night_and_caves_drip() {
        for sun in [-1.0, 8.0, 60.0] {
            check(&woods(sun), &BIRDS, (5.0, 15.0));
        }
        check(&woods(-15.0), &[SfxKind::OwlHoot], (28.0, 60.0));
        check(&cave(), &[SfxKind::CaveDrip], (4.0, 12.0));
        let night = AmbientLevels {
            sun_elevation_deg: -30.0,
            ..cave()
        };
        check(&night, &[SfxKind::CaveDrip], (4.0, 12.0));
        // No bird sings the same phrase twice in a row.
        let songs = hour(&woods(40.0));
        assert!(songs.windows(2).all(|w| w[0].1.kind != w[1].1.kind));
    }

    #[test]
    fn nothing_calls_where_nothing_lives() {
        let with = |base: AmbientLevels, set: fn(&mut AmbientLevels)| {
            let mut levels = base;
            set(&mut levels);
            levels
        };
        let (day, night) = (woods(40.0), woods(-15.0));
        let silent = [
            woods(-3.0),
            with(day, |l| l.canopy_cover = 0.15),
            with(day, |l| l.rain_intensity = 0.35),
            with(day, |l| l.underground = 0.4),
            with(day, |l| l.underground = 0.6),
            with(day, |l| l.sun_elevation_deg = f32::NAN),
            with(day, |l| l.canopy_cover = f32::NAN),
            with(night, |l| l.canopy_cover = 0.0),
            with(night, |l| l.rain_intensity = 0.25),
            with(night, |l| l.underground = 0.5),
        ];
        for levels in silent {
            assert!(hour(&levels).is_empty(), "{levels:?}");
        }
    }

    #[test]
    fn a_low_sun_wakes_the_birds_and_water_makes_caves_drip_faster() {
        let calls = |levels: &AmbientLevels| hour(levels).len() as f32;
        assert!(calls(&woods(8.0)) > 1.2 * calls(&woods(50.0)));
        let rain = AmbientLevels {
            rain_intensity: 1.0,
            ..cave()
        };
        let pool = AmbientLevels {
            water_distance_m: Some(4.0),
            ..cave()
        };
        assert!(calls(&rain) > 1.08 * calls(&cave()));
        assert!(calls(&pool) > 1.05 * calls(&cave()));
    }

    #[test]
    fn the_same_steps_give_the_same_calls_and_no_time_gives_none() {
        assert_eq!(hour(&woods(20.0)), hour(&woods(20.0)));
        let mut s = AmbientScheduler::new(7);
        for dt_s in [0.0, -5.0, f32::NAN] {
            for _ in 0..1000 {
                assert_eq!(s.step(dt_s, &woods(20.0)), None);
            }
        }
        // A long hitch is one call, not a flock.
        assert!(s.step(1.0e4, &woods(20.0)).is_some());
        assert_eq!(s.step(DT_S, &woods(20.0)), None);
    }
}
