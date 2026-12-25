//! Wind and bend actors for the vegetation shaders.
//!
//! * [`SurfaceWind`] is the wind near the ground, handed in by the application (from the
//!   climate). [`WindState`] smooths it, keeps it at least a gentle breeze so the vegetation is
//!   never frozen, and advances the travelling gust pattern by the wind speed, so a change of
//!   speed never makes the waves jump.
//! * [`BendActor`]s are bodies walking through the vegetation (the player, animals). The nearest
//!   [`MAX_BEND_ACTORS`] go to the shaders ([`pack_bend_actors`]), which push grass, ferns and
//!   shrub tips away from them. Both live in the `Env` uniform: no extra draw, no extra buffer.

use cw_core::glam::{DVec3, Vec2};

/// Most bend actors the shaders consider (keep in sync with `MAX_BEND_ACTORS` in
/// smooth_terrain.wgsl).
pub const MAX_BEND_ACTORS: usize = 16;
/// The vegetation always feels at least this much wind, m/s (a light breeze, Beaufort 1 to 2).
pub const MIN_BREEZE_M_S: f32 = 1.8;
/// Direction of the breeze when the given wind is calm (towards +x, a little +z; unit length).
const CALM_DIRECTION: Vec2 = Vec2::new(0.928_477_6, 0.371_391_04);
/// The gust pattern repeats after this distance along the wind, m (keep in sync with
/// `WIND_GUST_PERIOD_M` in smooth_trees_deform.wgsl). The travelled distance wraps at it.
pub const GUST_PERIOD_M: f64 = 48.0;
/// The wind clock wraps at this many seconds (keeps `f32` phases precise in long sessions).
const CLOCK_WRAP_S: f64 = 3600.0;
/// Time constant of the smoothing of the wind vector, s.
const SMOOTHING_S: f32 = 4.0;
/// Bend radii are kept within these bounds, m (a hare to a large deer).
pub const MIN_BEND_RADIUS_M: f32 = 0.15;
/// See [`MIN_BEND_RADIUS_M`].
pub const MAX_BEND_RADIUS_M: f32 = 1.5;
/// Actors farther than this from the camera are not packed, m (parting is invisible beyond; every
/// packed actor costs each swaying vertex a test).
pub const BEND_RANGE_M: f64 = 40.0;

/// The wind near the ground.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceWind {
    /// Wind velocity (x, z), m/s.
    pub wind_m_s: [f32; 2],
    /// Continuous wind clock, s (any monotonic animation time).
    pub time_s: f64,
}

/// A body that pushes vegetation aside: the centre of its feet and its radius.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BendActor {
    /// World position of the ground under the middle of the body, m.
    pub pos_m: DVec3,
    /// Horizontal radius of the body, m.
    pub radius_m: f32,
}

/// The nearest [`MAX_BEND_ACTORS`] actors within [`BEND_RANGE_M`] of `cam`, nearest first, as
/// camera-relative `(x, y, z, radius)`; returns them and their count. Ties keep the input order,
/// so the result depends only on the input. Actors with a non-finite position or a radius that
/// is not positive are skipped; radii are clamped to [`MIN_BEND_RADIUS_M`]..[`MAX_BEND_RADIUS_M`].
pub fn pack_bend_actors(cam: DVec3, actors: &[BendActor]) -> ([[f32; 4]; MAX_BEND_ACTORS], u32) {
    let mut near: Vec<(f64, usize)> = actors
        .iter()
        .enumerate()
        .filter(|(_, a)| a.pos_m.is_finite() && a.radius_m.is_finite() && a.radius_m > 0.0)
        .map(|(i, a)| (a.pos_m.distance_squared(cam), i))
        .filter(|&(d2, _)| d2 <= BEND_RANGE_M * BEND_RANGE_M)
        .collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut out = [[0.0; 4]; MAX_BEND_ACTORS];
    let count = near.len().min(MAX_BEND_ACTORS);
    for (slot, &(_, i)) in out.iter_mut().zip(&near) {
        let a = actors[i];
        let rel = (a.pos_m - cam).as_vec3();
        let r = a.radius_m.clamp(MIN_BEND_RADIUS_M, MAX_BEND_RADIUS_M);
        *slot = [rel.x, rel.y, rel.z, r];
    }
    (out, count as u32)
}

/// What the shaders get: `wind` = (direction x, z, speed m/s, gust travel m) and
/// `clock` = (wind clock s, step since the previous frame s, bend actor count, 0).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct WindUniform {
    pub wind: [f32; 4],
    pub clock: [f32; 4],
}

/// The smoothed wind and the phase of the gust pattern.
#[derive(Clone, Debug)]
pub(crate) struct WindState {
    input: SurfaceWind,
    /// Smoothed wind velocity, m/s.
    wind: Vec2,
    /// Distance the gust pattern has travelled, m (wrapped at [`GUST_PERIOD_M`]).
    travel_m: f64,
    /// Wind clock of the last [`WindState::advance`].
    last_s: Option<f64>,
}

impl Default for WindState {
    fn default() -> Self {
        Self {
            input: SurfaceWind {
                wind_m_s: [0.0, 0.0],
                time_s: 0.0,
            },
            wind: CALM_DIRECTION * MIN_BREEZE_M_S,
            travel_m: 0.0,
            last_s: None,
        }
    }
}

impl WindState {
    /// Sets the wind the next [`WindState::advance`] moves towards.
    pub fn set(&mut self, wind: SurfaceWind) {
        self.input = wind;
    }

    /// The smoothed wind velocity (x, z), m/s.
    pub fn wind_m_s(&self) -> [f32; 2] {
        self.wind.to_array()
    }

    /// The wind clock of the last [`WindState::set`], s (unwrapped).
    pub fn time_s(&self) -> f64 {
        self.input.time_s
    }

    /// The wind to aim for: the input, at least [`MIN_BREEZE_M_S`] (in its own direction, or the
    /// calm direction when it has none).
    fn target(&self) -> Vec2 {
        let w = Vec2::from_array(self.input.wind_m_s);
        if !w.is_finite() {
            return CALM_DIRECTION * MIN_BREEZE_M_S;
        }
        let speed = w.length();
        if speed >= MIN_BREEZE_M_S {
            w
        } else if speed > 1.0e-3 {
            w * (MIN_BREEZE_M_S / speed)
        } else {
            CALM_DIRECTION * MIN_BREEZE_M_S
        }
    }

    /// Advances to the wind clock of the last [`WindState::set`] and returns the uniform values
    /// with `actors` bend actors.
    pub fn advance(&mut self, actors: u32) -> WindUniform {
        let now = self.input.time_s;
        let first = self.last_s.is_none();
        // A clock that jumps back (a new session) or far ahead restarts without a jump.
        let dt = self.last_s.map_or(0.0, |t| now - t).clamp(0.0, 0.25) as f32;
        self.last_s = Some(now);
        let target = self.target();
        // The first wind is taken as it is; later ones are approached smoothly.
        let k = if first {
            1.0
        } else {
            1.0 - (-dt / SMOOTHING_S).exp()
        };
        self.wind += (target - self.wind) * k;
        let speed = self.wind.length();
        let dir = self.wind / speed.max(1.0e-6);
        self.travel_m = (self.travel_m + f64::from(speed * dt)).rem_euclid(GUST_PERIOD_M);
        WindUniform {
            wind: [dir.x, dir.y, speed, self.travel_m as f32],
            clock: [now.rem_euclid(CLOCK_WRAP_S) as f32, dt, actors as f32, 0.0],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn actor(x: f64, z: f64, r: f32) -> BendActor {
        BendActor {
            pos_m: DVec3::new(x, 10.0, z),
            radius_m: r,
        }
    }

    #[test]
    fn packing_an_empty_list_gives_nothing() {
        let (slots, n) = pack_bend_actors(DVec3::ZERO, &[]);
        assert_eq!(n, 0);
        assert!(slots.iter().all(|s| *s == [0.0; 4]));
    }

    #[test]
    fn packing_keeps_the_nearest_in_order_and_clamps_the_radius() {
        let cam = DVec3::new(0.0, 10.0, 0.0);
        let mut actors: Vec<BendActor> = (0..30).map(|i| actor(f64::from(i), 0.0, 0.5)).collect();
        actors.reverse();
        actors.push(actor(0.5, 0.0, 9.0));
        actors.push(actor(0.5, 0.0, 0.01));
        actors.push(actor(f64::NAN, 0.0, 0.5));
        actors.push(actor(1.0, 0.0, 0.0));
        actors.push(actor(500.0, 0.0, 0.5));
        let (slots, n) = pack_bend_actors(cam, &actors);
        assert_eq!(n as usize, MAX_BEND_ACTORS);
        // Distances never decrease along the list.
        for w in slots.windows(2) {
            assert!(w[0][0].hypot(w[0][2]) <= w[1][0].hypot(w[1][2]));
        }
        assert_eq!(slots[0][0], 0.0);
        // The two at 0.5 m keep their input order (big radius first), clamped.
        assert_eq!(slots[1], [0.5, 0.0, 0.0, MAX_BEND_RADIUS_M]);
        assert_eq!(slots[2], [0.5, 0.0, 0.0, MIN_BEND_RADIUS_M]);
        assert!(slots.iter().all(|s| s[0].is_finite() && s[3] > 0.0));
        // Shuffling the input changes nothing.
        let mut shuffled = actors.clone();
        shuffled.rotate_left(7);
        let (again, m) = pack_bend_actors(cam, &shuffled);
        assert_eq!(m, n);
        for (a, b) in slots.iter().zip(&again) {
            assert_eq!(a[0], b[0]);
        }
    }

    #[test]
    fn the_wind_is_never_calm_and_the_gusts_advance_with_the_speed() {
        let mut w = WindState::default();
        w.set(SurfaceWind {
            wind_m_s: [0.0, 0.0],
            time_s: 10.0,
        });
        let u = w.advance(3);
        assert!((u.wind[2] - MIN_BREEZE_M_S).abs() < 1.0e-4);
        assert_eq!(u.clock[2], 3.0);
        // A strong wind along the breeze is approached smoothly, and the pattern travels at the
        // wind speed.
        let strong = CALM_DIRECTION * 8.0;
        let mut travel = u.wind[3];
        let mut speed = u.wind[2];
        let mut t = 10.0;
        for _ in 0..600 {
            t += 0.05;
            w.set(SurfaceWind {
                wind_m_s: strong.to_array(),
                time_s: t,
            });
            let u = w.advance(0);
            assert!(u.wind[2] >= speed - 1.0e-4, "the speed rises monotonically");
            let moved = (f64::from(u.wind[3]) - f64::from(travel)).rem_euclid(GUST_PERIOD_M);
            assert!((moved - f64::from(u.wind[2]) * 0.05).abs() < 0.01);
            assert!((0.0..GUST_PERIOD_M as f32).contains(&u.wind[3]));
            (travel, speed) = (u.wind[3], u.wind[2]);
        }
        assert!((speed - 8.0).abs() < 0.1, "{speed}");
        // It turns to a new direction over a few smoothing times.
        for _ in 0..600 {
            t += 0.05;
            w.set(SurfaceWind {
                wind_m_s: [0.0, -8.0],
                time_s: t,
            });
            w.advance(0);
        }
        let u = w.advance(0);
        assert!(u.wind[1] < -0.99, "blows towards -z");
        // A clock that jumps back does not move the pattern.
        w.set(SurfaceWind {
            wind_m_s: [0.0, -8.0],
            time_s: 1.0,
        });
        let back = w.advance(0);
        assert_eq!(back.clock[1], 0.0);
        assert_eq!(back.wind[3], u.wind[3]);
    }

    #[test]
    fn the_shaders_agree_on_the_constants() {
        let terrain = include_str!("../assets/shaders/smooth_terrain.wgsl");
        let deform = include_str!("../assets/shaders/smooth_trees_deform.wgsl");
        assert!(terrain.contains(&format!("const MAX_BEND_ACTORS: u32 = {MAX_BEND_ACTORS}u;")));
        assert!(deform.contains(&format!(
            "const WIND_GUST_PERIOD_M: f32 = {GUST_PERIOD_M:.1};"
        )));
    }
}
