//! The eyes of the walking player between the 20 Hz ticks: the recorded eye is interpolated,
//! steps of the ground are rounded off, the head bobs with the stride and the view widens in a
//! sprint. Only what is drawn moves: digging aims from the eye of the body.
//!
//! Time is the simulated time of the frame, so the same ticks give the same footsteps at any
//! frame rate and a stopped simulation stops the head too.

use cw_core::glam::DVec3;
use std::collections::VecDeque;

/// Highest change of the ground under a walking body that is a step, m; more is a teleport.
const MAX_STEP_M: f64 = 0.45;
/// Time constants, s: the eye catching up with a step, the bob and the view following the gait.
const STEP_TAU_S: f64 = 0.1;
const BOB_TAU_S: f64 = 0.15;
const FOV_TAU_S: f64 = 0.15;
/// Head bob up and down per m/s of speed, m, and the most of it; sideways it is half as much.
const BOB_M_PER_M_S: f64 = 0.011;
const MAX_BOB_M: f64 = 0.024;
/// Length of one step at rest, m, and its growth per m/s: 0.73 m walking at 1.4 m/s (two steps a
/// second), 0.91 m at 2.3 m/s.
const STEP_LENGTH_M: f64 = 0.45;
const STEP_LENGTH_PER_M_S: f64 = 0.2;
/// Slower than this is standing, m/s.
const STANDING_M_S: f64 = 0.1;

/// The eye after a tick.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EyeTick {
    /// Number of the state.
    pub tick: u64,
    /// The eye of the body, world metres.
    pub eye_m: DVec3,
    /// The feet are on the ground.
    pub grounded: bool,
    /// Horizontal speed of the walk, m/s.
    pub speed_m_s: f64,
    /// The player sprints.
    pub sprinting: bool,
}

/// The eye at a fractional tick number, interpolated between the two recorded ticks around it
/// and held at the oldest or newest outside them; `None` without a record. Between two ticks the
/// body is on the ground if it was at both.
pub fn eye_at(history: &VecDeque<EyeTick>, tick: f64) -> Option<EyeTick> {
    let (first, last) = (*history.front()?, *history.back()?);
    if tick <= first.tick as f64 {
        return Some(first);
    }
    let pair = (history.iter().zip(history.iter().skip(1))).find(|(_, b)| tick <= b.tick as f64);
    let Some((a, b)) = pair else {
        // The frame that arrives at the last tick has come the way to it.
        let before = history.iter().rev().nth(1).unwrap_or(&last);
        return Some(EyeTick {
            grounded: last.grounded && before.grounded,
            ..last
        });
    };
    let share = (tick - a.tick as f64) / (b.tick - a.tick) as f64;
    Some(EyeTick {
        eye_m: a.eye_m.lerp(b.eye_m, share),
        grounded: a.grounded && b.grounded,
        speed_m_s: a.speed_m_s + (b.speed_m_s - a.speed_m_s) * share,
        ..*b
    })
}

/// Where the walk is in its cycle, for the head and the sounds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stride {
    /// Phase of the stride of two steps, 0 to 1; the feet come down at 0 and 0.5.
    pub phase: f64,
    /// A foot came down in this frame.
    pub footstep_triggered: bool,
}

/// The state of the view between frames.
#[derive(Clone, Copy, Debug, Default)]
pub struct CameraSmoother {
    /// Simulated time and eye of the last frame.
    last: Option<(f64, DVec3)>,
    /// The drawn eye above the eye of the body, m.
    lag_m: f64,
    bob_m: f64,
    stride: Stride,
    /// How far the view has widened, 0 to 1.
    sprint: f64,
}

/// `value` after `dt_s` on its way to `target`.
fn ease(value: f64, target: f64, dt_s: f64, tau_s: f64) -> f64 {
    target + (value - target) * (-dt_s / tau_s).exp()
}

impl CameraSmoother {
    /// Moves on to the frame at simulated time `time_s` with the body's eye at `eye`; returns the
    /// eye to draw from, looking along `yaw_rad`.
    pub fn frame(&mut self, eye: &EyeTick, yaw_rad: f32, time_s: f64) -> DVec3 {
        let (last_s, last_m) = self.last.unwrap_or((time_s, eye.eye_m));
        self.last = Some((time_s, eye.eye_m));
        let dt_s = (time_s - last_s).max(0.0);

        // On the ground the drawn eye stays where it was and catches up; in the air it follows at
        // once and only an unfinished step runs out.
        let rise_m = eye.eye_m.y - last_m.y;
        if rise_m.abs() > MAX_STEP_M {
            self.lag_m = 0.0;
        } else if eye.grounded {
            self.lag_m = (self.lag_m - rise_m).clamp(-MAX_STEP_M, MAX_STEP_M);
        }
        self.lag_m = ease(self.lag_m, 0.0, dt_s, STEP_TAU_S);

        let walking = eye.grounded && eye.speed_m_s > STANDING_M_S;
        self.stride.footstep_triggered = false;
        if walking {
            let steps_m = 2.0 * (STEP_LENGTH_M + STEP_LENGTH_PER_M_S * eye.speed_m_s);
            let phase = self.stride.phase + eye.speed_m_s * dt_s / steps_m;
            let half = |p: f64| (2.0 * p).floor();
            self.stride.footstep_triggered = half(phase) > half(self.stride.phase);
            self.stride.phase = phase.rem_euclid(1.0);
        }
        let bob_m = if walking {
            (BOB_M_PER_M_S * eye.speed_m_s).min(MAX_BOB_M)
        } else {
            0.0
        };
        self.bob_m = ease(self.bob_m, bob_m, dt_s, BOB_TAU_S);
        self.sprint = ease(
            self.sprint,
            f64::from(u8::from(eye.sprinting)),
            dt_s,
            FOV_TAU_S,
        );

        // The head is lowest as a foot comes down and sways over the foot that carries it.
        let turn = std::f64::consts::TAU * self.stride.phase;
        let (sin, cos) = f64::from(yaw_rad).sin_cos();
        let right = DVec3::new(-cos, 0.0, sin);
        let up_m = self.lag_m - self.bob_m * (2.0 * turn).cos();
        eye.eye_m + DVec3::Y * up_m + right * (0.5 * self.bob_m * turn.sin())
    }

    /// The stride at the last frame.
    pub fn stride(&self) -> Stride {
        self.stride
    }

    /// How far the view has widened for the sprint, 0 to 1.
    pub fn sprint_share(&self) -> f32 {
        self.sprint as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TICK_S: f64 = 0.05;

    fn tick(tick: u64, y: f64, grounded: bool, speed_m_s: f64) -> EyeTick {
        EyeTick {
            tick,
            eye_m: DVec3::new(0.0, y, tick as f64 * TICK_S * speed_m_s),
            grounded,
            speed_m_s,
            sprinting: false,
        }
    }

    /// Draws `ticks` at `fps`: the recorded and the drawn heights, and the footsteps.
    fn run(ticks: &[EyeTick], fps: f64) -> (Vec<(f64, f64)>, u32, CameraSmoother) {
        let history: VecDeque<EyeTick> = ticks.iter().copied().collect();
        let mut s = CameraSmoother::default();
        let (mut heights, mut steps) = (Vec::new(), 0);
        let end_s = ticks[ticks.len() - 1].tick as f64 * TICK_S;
        for frame in 0..=(end_s * fps).round() as u32 {
            let time_s = f64::from(frame) / fps;
            let eye = eye_at(&history, time_s / TICK_S).expect("recorded");
            let drawn = s.frame(&eye, 0.0, time_s);
            heights.push((eye.eye_m.y, drawn.y));
            steps += u32::from(s.stride().footstep_triggered);
        }
        (heights, steps, s)
    }

    fn largest_move(heights: &[(f64, f64)]) -> f64 {
        let moves = heights.windows(2).map(|w| (w[1].1 - w[0].1).abs());
        moves.fold(0.0, f64::max)
    }

    #[test]
    fn the_eye_is_interpolated_between_recorded_ticks_and_held_outside() {
        let at = |tick, x| EyeTick {
            tick,
            eye_m: DVec3::new(x, 0.0, 0.0),
            grounded: tick != 12,
            ..EyeTick::default()
        };
        let history: VecDeque<EyeTick> = [at(10, 0.0), at(11, 1.0), at(12, 3.0)].into();
        let x = |tick| eye_at(&history, tick).map(|e| e.eye_m.x);
        assert_eq!(eye_at(&VecDeque::new(), 5.0), None);
        assert_eq!(x(9.0), Some(0.0));
        assert_eq!(x(10.5), Some(0.5));
        assert_eq!(x(11.5), Some(2.0));
        assert_eq!(x(12.0), Some(3.0));
        assert_eq!(x(14.0), Some(3.0));
        let grounded = |tick| eye_at(&history, tick).is_some_and(|e| e.grounded);
        assert!(grounded(10.5) && !grounded(11.5) && !grounded(14.0));
    }

    #[test]
    fn steps_up_and_down_are_bridged_over_several_frames() {
        for step_m in [0.1, 0.2, 0.3, -0.2] {
            let ticks: Vec<_> = (0..30)
                .map(|t| tick(t, if t < 10 { 0.0 } else { step_m }, true, 0.0))
                .collect();
            for fps in [30.0, 60.0, 120.0] {
                let (heights, ..) = run(&ticks, fps);
                let most = largest_move(&heights);
                assert!(
                    most < 0.45 * step_m.abs(),
                    "{most} m in a frame at {fps} fps"
                );
                // Most of it is behind the eye after 0.3 s, all at the end, never overshot.
                let after = heights[(0.8 * fps) as usize].1 / step_m;
                assert!((0.9..=1.0).contains(&after), "{after}");
                assert!((heights[heights.len() - 1].1 - step_m).abs() < 0.01);
                assert!(
                    heights
                        .iter()
                        .all(|h| (-1e-9..=1.0).contains(&(h.1 / step_m)))
                );
            }
        }
    }

    #[test]
    fn a_jump_a_fall_and_a_teleport_are_followed_at_once() {
        let jump = |t: u64| {
            let s = (t as f64 - 5.0) * TICK_S;
            (3.1 * s - 4.905 * s * s).max(0.0)
        };
        let ticks: Vec<_> = (0..30)
            .map(|t| tick(t, jump(t), jump(t) == 0.0, 0.0))
            .collect();
        assert!(ticks.iter().any(|t| t.eye_m.y > 0.4));
        let (heights, ..) = run(&ticks, 60.0);
        assert!(
            heights
                .iter()
                .all(|(eye, drawn)| (eye - drawn).abs() < 1e-9)
        );
        // Off a ledge: down on the ground again five metres lower.
        let fall: Vec<_> = (0..10)
            .map(|t| tick(t, if t < 5 { 5.0 } else { 0.0 }, true, 0.0))
            .collect();
        let (heights, ..) = run(&fall, 20.0);
        assert!(
            heights
                .iter()
                .all(|(eye, drawn)| (eye - drawn).abs() < 1e-9)
        );
    }

    #[test]
    fn footsteps_follow_the_ground_covered_at_any_frame_rate() {
        let walk: Vec<_> = (0..=200).map(|t| tick(t, 0.0, true, 1.4)).collect();
        // 14 m in 10 s with steps of 0.73 m.
        let counts = [24.0, 60.0, 144.0].map(|fps| run(&walk, fps).1);
        assert_eq!(counts, [19; 3]);
        let (heights, ..) = run(&walk, 60.0);
        let bob = heights.iter().map(|h| h.1.abs()).fold(0.0, f64::max);
        assert!((0.01..0.03).contains(&bob), "{bob}");
        assert!(largest_move(&heights) < 0.005, "gentle");
        // Faster steps in a sprint, none standing or in the air.
        let sprint: Vec<_> = (0..=200).map(|t| tick(t, 0.0, true, 2.31)).collect();
        assert!(run(&sprint, 60.0).1 > 22);
        for (grounded, speed) in [(true, 0.0), (false, 2.3)] {
            let still: Vec<_> = (0..=100).map(|t| tick(t, 0.0, grounded, speed)).collect();
            let (heights, steps, s) = run(&still, 60.0);
            assert_eq!(steps, 0);
            assert_eq!(s.stride().phase, 0.0);
            assert!(heights.iter().all(|h| h.1 == 0.0));
        }
    }

    #[test]
    fn the_view_widens_smoothly_in_a_sprint_and_narrows_after_it() {
        let mut s = CameraSmoother::default();
        let mut eye = tick(0, 0.0, true, 2.3);
        let mut last = 0.0;
        for frame in 0..120 {
            eye.sprinting = frame < 60;
            s.frame(&eye, 0.0, f64::from(frame) / 60.0);
            let share = s.sprint_share();
            assert!((share - last).abs() < 0.12, "eased: {last} to {share}");
            last = share;
            if frame == 59 {
                assert!(share > 0.98, "{share}");
            }
        }
        assert!(last < 0.02, "{last}");
        // A stopped clock changes nothing.
        s.frame(&eye, 0.0, 119.0 / 60.0);
        assert_eq!(s.sprint_share(), last);
    }
}
