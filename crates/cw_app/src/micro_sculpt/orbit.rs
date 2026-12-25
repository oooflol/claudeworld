//! The camera of the sculpting workspace: a damped orbit around it, the glide between it and
//! the first-person view, and the rays between the screen and the world.

use cw_core::glam::{DVec3, Vec2, Vec3};
use cw_render::CameraView;

/// Distance to the workspace: at start, and the range of the wheel, m.
pub const START_DISTANCE_M: f32 = 0.58;
const DISTANCE_RANGE_M: (f32, f32) = (0.24, 1.10);
/// Pitch below the horizontal: at start, and its range, radians.
pub const START_PITCH_RAD: f32 = 0.52;
const PITCH_RANGE_RAD: (f32, f32) = (-0.1, 1.5);
/// Orbit speed of a drag (rad per pixel) and of the arrow keys (rad/s).
const DRAG_RAD_PER_PX: f32 = 0.006;
const KEY_RAD_PER_S: f32 = 1.8;
/// Distance change per wheel notch (natural log).
const WHEEL_LOG_STEP: f32 = 0.09;
/// How fast the camera follows its goal, 1/s.
const FOLLOW_PER_S: f32 = 16.0;
/// The eye stays this far above the ground, m.
const GROUND_CLEARANCE_M: f64 = 0.08;
/// Duration of the glide between the first-person view and the workspace, s.
const GLIDE_S: f32 = 0.25;

/// The projection of the renderer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lens {
    /// Tangent of half the vertical field of view.
    pub tan_y: f32,
    /// Width over height.
    pub aspect: f32,
}

impl Lens {
    /// World direction of the screen point `ndc` (x right, y up, each in -1..1).
    pub fn ray(&self, forward: Vec3, ndc: Vec2) -> Vec3 {
        let (f, right, up) = basis(forward);
        (f + right * (ndc.x * self.tan_y * self.aspect) + up * (ndc.y * self.tan_y)).normalize()
    }

    /// Screen point of a world position (`None` behind the eye).
    pub fn project(&self, view: &CameraView, at_m: DVec3) -> Option<Vec2> {
        let (f, right, up) = basis(view.forward);
        let d = (at_m - view.position_m).as_vec3();
        let depth = d.dot(f);
        (depth > 0.01)
            .then(|| Vec2::new(d.dot(right) / self.aspect, d.dot(up)) / (depth * self.tan_y))
    }
}

fn basis(forward: Vec3) -> (Vec3, Vec3, Vec3) {
    let f = forward.normalize_or(Vec3::NEG_Z);
    let right = f.cross(Vec3::Y).normalize_or(Vec3::X);
    (f, right, right.cross(f))
}

/// Yaw, pitch below the horizontal and distance of the eye.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Arm {
    yaw: f32,
    pitch: f32,
    distance_m: f32,
}

/// The orbit around a workspace.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Orbit {
    target_m: DVec3,
    goal: Arm,
    now: Arm,
    /// Height of the ground under the eye, m.
    ground_y_m: Option<f64>,
}

impl Orbit {
    /// An orbit around `target_m` looking along `yaw` (the app's yaw: 0 looks along +z) and
    /// down by `pitch`.
    pub fn new(target_m: DVec3, yaw: f32, pitch: f32) -> Self {
        let arm = Arm {
            yaw,
            pitch,
            distance_m: START_DISTANCE_M,
        };
        Self {
            target_m,
            goal: arm,
            now: arm,
            ground_y_m: None,
        }
    }

    /// Turns by a mouse drag of `px` pixels.
    pub fn drag(&mut self, px: Vec2) {
        self.turn(-px.x * DRAG_RAD_PER_PX, px.y * DRAG_RAD_PER_PX);
    }

    /// Turns with the arrow keys held for `dt_s` (`axis`: right and up, -1..1).
    pub fn steer(&mut self, axis: Vec2, dt_s: f32) {
        self.turn(
            -axis.x * KEY_RAD_PER_S * dt_s,
            axis.y * KEY_RAD_PER_S * dt_s,
        );
    }

    fn turn(&mut self, yaw: f32, pitch: f32) {
        self.goal.yaw += yaw;
        self.goal.pitch = (self.goal.pitch + pitch).clamp(PITCH_RANGE_RAD.0, PITCH_RANGE_RAD.1);
    }

    /// Moves in (positive) or out by wheel `notches`.
    pub fn zoom(&mut self, notches: f32) {
        self.goal.distance_m = (self.goal.distance_m * (-notches * WHEEL_LOG_STEP).exp())
            .clamp(DISTANCE_RANGE_M.0, DISTANCE_RANGE_M.1);
    }

    /// Follows the goal for `dt_s`.
    pub fn step(&mut self, dt_s: f32) {
        let k = 1.0 - (-FOLLOW_PER_S * dt_s.max(0.0)).exp();
        self.now.yaw += (self.goal.yaw - self.now.yaw) * k;
        self.now.pitch += (self.goal.pitch - self.now.pitch) * k;
        self.now.distance_m += (self.goal.distance_m - self.now.distance_m) * k;
    }

    /// Tells the orbit how high the ground under the eye is, so it never dives into a slope.
    pub fn set_ground(&mut self, y_m: Option<f64>) {
        self.ground_y_m = y_m;
    }

    /// Where the camera is and looks.
    pub fn view(&self) -> CameraView {
        let (sy, cy) = self.now.yaw.sin_cos();
        let (sp, cp) = self.now.pitch.sin_cos();
        let forward = Vec3::new(cp * sy, -sp, cp * cy);
        let mut eye = self.target_m - (forward * self.now.distance_m).as_dvec3();
        if let Some(y) = self.ground_y_m {
            eye.y = eye.y.max(y + GROUND_CLEARANCE_M);
        }
        CameraView {
            position_m: eye,
            forward: (self.target_m - eye).as_vec3().normalize_or(forward),
        }
    }
}

/// The glide from the first-person view (0) to the workspace (1).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Glide(f32);

impl Glide {
    /// Already at the workspace.
    pub const ARRIVED: Self = Self(1.0);

    /// Advances towards the workspace, or back.
    pub fn step(&mut self, leaving: bool, dt_s: f32) {
        let d = dt_s / GLIDE_S;
        self.0 = (self.0 + if leaving { -d } else { d }).clamp(0.0, 1.0);
    }

    /// Back at the first-person view.
    pub fn is_home(&self) -> bool {
        self.0 <= 0.0
    }

    /// The view on the way from `home` to `there`: fast at first, gentle on arrival at either
    /// end of the trip.
    pub fn view(&self, home: &CameraView, there: &CameraView, leaving: bool) -> CameraView {
        let ease_out = |t: f32| 1.0 - (1.0 - t).powi(3);
        let k = if leaving {
            1.0 - ease_out(1.0 - self.0)
        } else {
            ease_out(self.0)
        };
        CameraView {
            position_m: home.position_m.lerp(there.position_m, f64::from(k)),
            forward: home
                .forward
                .lerp(there.forward, k)
                .normalize_or(there.forward),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LENS: Lens = Lens {
        tan_y: 0.7,
        aspect: 16.0 / 9.0,
    };

    #[test]
    fn the_orbit_keeps_looking_at_the_workspace_within_its_limits() {
        let target = DVec3::new(100.0, 12.0, -30.0);
        let mut o = Orbit::new(target, 0.4, START_PITCH_RAD);
        let dist = |o: &Orbit| (o.view().position_m - target).length() as f32;
        assert!((dist(&o) - START_DISTANCE_M).abs() < 1e-5);
        for (notches, want) in [(100.0, DISTANCE_RANGE_M.0), (-100.0, DISTANCE_RANGE_M.1)] {
            o.zoom(notches);
            o.drag(Vec2::new(300.0, notches * 100.0));
            for _ in 0..200 {
                o.step(1.0 / 60.0);
            }
            assert!((dist(&o) - want).abs() < 1e-3, "{}", dist(&o));
            let v = o.view();
            let to = (target - v.position_m).as_vec3().normalize();
            assert!(v.forward.dot(to) > 0.9999);
        }
        // Over a slope the eye rises, still looking at the workspace.
        o.set_ground(Some(14.0));
        let v = o.view();
        assert!(v.position_m.y >= 14.0 && v.forward.y < 0.0);
    }

    #[test]
    fn screen_rays_and_projection_are_inverse() {
        let view = Orbit::new(DVec3::new(5.0, 2.0, 1.0), 0.9, 0.4).view();
        for ndc in [Vec2::ZERO, Vec2::new(0.7, -0.4), Vec2::new(-0.9, 0.8)] {
            let at = view.position_m + (LENS.ray(view.forward, ndc) * 0.8).as_dvec3();
            let back = LENS.project(&view, at).expect("in front");
            assert!((back - ndc).length() < 1e-4, "{ndc} {back}");
        }
        assert!(
            LENS.project(&view, view.position_m - view.forward.as_dvec3())
                .is_none()
        );
        // The middle of the screen looks at the workspace, its right side to the right.
        let right = LENS.ray(Vec3::Z, Vec2::new(0.5, 0.0));
        assert!(
            right.x < 0.0 && right.y.abs() < 1e-6,
            "+x is left of +z: {right}"
        );
    }

    #[test]
    fn the_glide_starts_at_home_arrives_in_a_quarter_second_and_returns() {
        let home = CameraView {
            position_m: DVec3::ZERO,
            forward: Vec3::Z,
        };
        let there = Orbit::new(DVec3::new(0.0, 0.0, 3.0), 0.5, 0.5).view();
        let mut g = Glide::default();
        assert!(g.is_home());
        assert_eq!(g.view(&home, &there, false).position_m, home.position_m);
        g.step(false, 0.125);
        let half = g.view(&home, &there, false).position_m.length();
        assert!(half > 0.8 * there.position_m.length(), "eases out: {half}");
        g.step(false, 0.13);
        assert_eq!(g, Glide::ARRIVED);
        let v = g.view(&home, &there, true);
        assert!((v.position_m - there.position_m).length() < 1e-9);
        g.step(true, 0.3);
        assert!(g.is_home());
    }
}
