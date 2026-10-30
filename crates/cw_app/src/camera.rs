//! Free-fly camera with log-scale speed control.

use cw_core::glam::{DVec3, Vec3};
use cw_render::CameraView;

/// Slowest fly speed in m/s.
pub const MIN_SPEED_M_S: f64 = 1.0;
/// Fastest fly speed in m/s.
pub const MAX_SPEED_M_S: f64 = 300.0;
/// Speed multiplier while Ctrl is held.
pub const BOOST: f64 = 4.0;
/// Mouse look sensitivity in radians per pixel of raw mouse motion.
const LOOK_RAD_PER_PX: f32 = 0.0022;
/// Largest pitch magnitude in radians (just short of straight up/down).
const MAX_PITCH_RAD: f32 = 1.553;
/// Speed change per wheel notch (natural log).
const WHEEL_LOG_STEP: f64 = 0.12;

/// Movement keys held this frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct MoveInput {
    /// W.
    pub forward: bool,
    /// S.
    pub back: bool,
    /// A.
    pub left: bool,
    /// D.
    pub right: bool,
    /// Space.
    pub up: bool,
    /// Shift.
    pub down: bool,
    /// Ctrl.
    pub boost: bool,
}

/// Fly camera state. Yaw 0 looks along +z; positive yaw turns towards +x.
#[derive(Clone, Copy, Debug)]
pub struct FlyCamera {
    /// Eye position in world metres.
    pub position_m: DVec3,
    /// Yaw in radians.
    pub yaw: f32,
    /// Pitch in radians (positive looks up).
    pub pitch: f32,
    /// Natural log of the base speed in m/s.
    pub log_speed: f64,
}

impl FlyCamera {
    /// A camera at `position_m` looking along the given angles (degrees).
    pub fn new(position_m: DVec3, yaw_deg: f32, pitch_deg: f32) -> Self {
        Self {
            position_m,
            yaw: yaw_deg.to_radians(),
            pitch: pitch_deg.to_radians().clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD),
            log_speed: 20.0f64.ln(),
        }
    }

    /// Unit view direction.
    pub fn forward(&self) -> Vec3 {
        Vec3::new(
            self.pitch.cos() * self.yaw.sin(),
            self.pitch.sin(),
            self.pitch.cos() * self.yaw.cos(),
        )
    }

    /// The pose the renderer needs.
    pub fn view(&self) -> CameraView {
        CameraView {
            position_m: self.position_m,
            forward: self.forward(),
        }
    }

    /// Base speed in m/s (without boost).
    pub fn speed_m_s(&self) -> f64 {
        self.log_speed.exp()
    }

    /// Applies raw mouse motion (pixels).
    pub fn look(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * LOOK_RAD_PER_PX;
        self.pitch = (self.pitch - dy * LOOK_RAD_PER_PX).clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);
    }

    /// Changes the speed by `notches` mouse-wheel notches (positive = faster), clamped to
    /// 1 to 300 m/s.
    pub fn scroll_speed(&mut self, notches: f64) {
        self.log_speed = (self.log_speed + notches * WHEEL_LOG_STEP)
            .clamp(MIN_SPEED_M_S.ln(), MAX_SPEED_M_S.ln());
    }

    /// Moves for `dt_s` seconds. W/S follow the full view direction, A/D are horizontal, and
    /// Space/Shift move along the world up axis.
    pub fn update(&mut self, input: MoveInput, dt_s: f64) {
        let forward = self.forward();
        let right = forward.cross(Vec3::Y).normalize_or_zero();
        let axis = |pos: bool, neg: bool| f32::from(u8::from(pos)) - f32::from(u8::from(neg));
        let wish = forward * axis(input.forward, input.back)
            + right * axis(input.right, input.left)
            + Vec3::Y * axis(input.up, input.down);
        if wish.length_squared() > 0.0 {
            let boost = if input.boost { BOOST } else { 1.0 };
            self.position_m += wish.normalize().as_dvec3() * self.speed_m_s() * boost * dt_s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_follows_yaw_and_pitch() {
        let c = FlyCamera::new(DVec3::ZERO, 0.0, 0.0);
        assert!((c.forward() - Vec3::Z).length() < 1e-6);
        let c = FlyCamera::new(DVec3::ZERO, 90.0, 0.0);
        assert!((c.forward() - Vec3::X).length() < 1e-6);
        let c = FlyCamera::new(DVec3::ZERO, 0.0, 90.0);
        assert!(c.forward().y > 0.99);
    }

    #[test]
    fn speed_is_clamped_to_range() {
        let mut c = FlyCamera::new(DVec3::ZERO, 0.0, 0.0);
        c.scroll_speed(1000.0);
        assert!((c.speed_m_s() - MAX_SPEED_M_S).abs() < 1e-9);
        c.scroll_speed(-1000.0);
        assert!((c.speed_m_s() - MIN_SPEED_M_S).abs() < 1e-9);
    }

    #[test]
    fn moves_at_speed_with_boost() {
        let mut c = FlyCamera::new(DVec3::ZERO, 0.0, 0.0);
        c.log_speed = 10.0f64.ln();
        let input = MoveInput {
            forward: true,
            ..MoveInput::default()
        };
        c.update(input, 0.5);
        assert!((c.position_m - DVec3::new(0.0, 0.0, 5.0)).length() < 1e-6);
        c.update(
            MoveInput {
                boost: true,
                ..input
            },
            0.5,
        );
        assert!((c.position_m.z - 25.0).abs() < 1e-6);
    }

    #[test]
    fn pitch_is_limited() {
        let mut c = FlyCamera::new(DVec3::ZERO, 0.0, 0.0);
        c.look(0.0, -100_000.0);
        assert!(c.pitch <= MAX_PITCH_RAD);
    }
}
