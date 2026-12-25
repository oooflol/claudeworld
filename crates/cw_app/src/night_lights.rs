//! Live local light sources of the app for the smooth renderer's point lights: the handheld
//! player lantern (`L`, `--set lantern=1`), the Lab workbench's incandescent micro-lamp and the
//! optional `--set night_demo_lights=1` camp lanterns of the lab (for checking night lighting in
//! screenshots). Hot machines add their own glow (`IndustryTool::append_lights`).

use cw_core::glam::{DVec3, Vec3};
use cw_render::PointLight;

/// `--set` key: 1 starts with the player lantern lit (`L` toggles it).
pub const LANTERN_KEY: &str = "lantern";
/// `--set` key: 1 places a few warm camp lanterns by the lab stream and clearing.
pub const NIGHT_DEMO_KEY: &str = "night_demo_lights";
/// All `--set` keys of this module (so the render settings parser skips them).
pub const KEYS: [&str; 2] = [LANTERN_KEY, NIGHT_DEMO_KEY];

/// Colour of a candle or oil flame near 2700 K, linear RGB (amber-gold).
const FLAME_COLOUR: [f32; 3] = [1.0, 0.52, 0.19];
/// Reach of the lantern (m).
const LANTERN_RADIUS_M: f32 = 16.0;
/// Radiance multiplier of the lantern at 1 m.
const LANTERN_INTENSITY: f32 = 2.2;
/// Where the lantern is held relative to the eye (m): ahead, to the right and below.
const LANTERN_AHEAD_M: f32 = 0.55;
const LANTERN_RIGHT_M: f32 = 0.35;
const LANTERN_BELOW_M: f32 = 0.4;
/// Flicker amplitude of a sheltered flame (the shader's fast flicker).
const LANTERN_FLICKER: f32 = 0.3;
/// Colour of a tungsten filament lamp, linear RGB (a little whiter than a flame).
const LAMP_COLOUR: [f32; 3] = [1.0, 0.62, 0.30];
/// The workbench lamp lights from this luminous flux on (lm).
const LAMP_MIN_LUMENS: f64 = 1.0;
/// Radiance multiplier per lumen of the workbench lamp, and its range.
const LAMP_INTENSITY_PER_LM: f32 = 0.02;
const LAMP_INTENSITY_RANGE: (f32, f32) = (0.05, 4.0);
/// Height of the workbench lamp over the bench pad (m).
pub const LAMP_HEIGHT_M: f64 = 1.1;
/// The demo lanterns: world (x, z) in metres, height over the ground (m) and intensity.
const DEMO_LANTERNS: [([f64; 2], f64, f32); 3] = [
    // In the clearing ahead of lab preset 1, by the oak and the hazel.
    ([11.6, 29.5], 0.5, 2.4),
    // On the near (west) bank of the stream, seen from lab preset 2.
    ([28.3, 11.0], 0.5, 2.8),
    // On the far bank under the outcrop, mirrored in the stream.
    ([32.8, 15.0], 0.6, 2.2),
];

/// The app's own light sources.
pub struct NightLights {
    /// The player lantern is lit.
    pub lantern_on: bool,
    /// Camp lanterns of `--set night_demo_lights=1`.
    demo: Vec<PointLight>,
    /// Where the workbench lamp stands (lab with the industry bench pad).
    bench_lamp_m: Option<DVec3>,
    /// Continuous time (s) of the gentle lantern sway.
    time_s: f64,
}

impl NightLights {
    /// The lights the `--set` overrides ask for; `ground_m(x, z)` is the terrain height of the lab
    /// (`None` outside it: no demo lanterns) and `bench_lamp_m` the workbench lamp position.
    pub fn new(
        overrides: &[(String, f32)],
        ground_m: Option<&dyn Fn(f64, f64) -> f64>,
        bench_lamp_m: Option<DVec3>,
    ) -> Self {
        let on = |key| crate::sim_hydro::override_value(overrides, key).is_some_and(|v| v >= 0.5);
        let demo = match ground_m {
            Some(ground) if on(NIGHT_DEMO_KEY) => demo_lanterns(ground),
            _ => Vec::new(),
        };
        Self {
            lantern_on: on(LANTERN_KEY),
            demo,
            bench_lamp_m,
            time_s: 0.0,
        }
    }

    /// Toggles the player lantern.
    pub fn toggle_lantern(&mut self) {
        self.lantern_on = !self.lantern_on;
        tracing::info!(lit = self.lantern_on, "player lantern");
    }

    /// Advances the lantern sway by `dt_s` and appends the active lights: the lantern held by the
    /// eye at `eye_m` looking along `forward`, the demo lanterns and the workbench lamp at
    /// `bench_lumens` (lm).
    pub fn append(
        &mut self,
        dt_s: f64,
        eye_m: DVec3,
        forward: Vec3,
        bench_lumens: f64,
        out: &mut Vec<PointLight>,
    ) {
        self.time_s = (self.time_s + dt_s.max(0.0)) % 3600.0;
        if self.lantern_on {
            out.push(lantern(eye_m, forward, self.time_s));
        }
        out.extend_from_slice(&self.demo);
        if let Some(lamp) = self.bench_lamp_m.and_then(|p| bench_lamp(p, bench_lumens)) {
            out.push(lamp);
        }
    }
}

/// The player lantern held ahead of and below the eye, swaying its brightness gently with time.
fn lantern(eye_m: DVec3, forward: Vec3, time_s: f64) -> PointLight {
    let fwd = forward.normalize_or(Vec3::NEG_Z);
    let right = fwd.cross(Vec3::Y).normalize_or(Vec3::X);
    // Held level: ahead along the horizontal view direction, so looking down does not push it
    // into the ground.
    let ahead = Vec3::new(fwd.x, 0.0, fwd.z).normalize_or(fwd);
    let offset = ahead * LANTERN_AHEAD_M + right * LANTERN_RIGHT_M - Vec3::Y * LANTERN_BELOW_M;
    let t = time_s as f32;
    let sway = 1.0 + 0.05 * (t * 2.3).sin() * (t * 3.7 + 1.1).sin();
    PointLight {
        position_m: (eye_m + offset.as_dvec3()).to_array(),
        radius_m: LANTERN_RADIUS_M,
        color: FLAME_COLOUR,
        intensity: LANTERN_INTENSITY * sway,
        flicker: LANTERN_FLICKER,
    }
}

/// The workbench lamp at `pos_m` glowing with `lumens` (none below [`LAMP_MIN_LUMENS`]).
fn bench_lamp(pos_m: DVec3, lumens: f64) -> Option<PointLight> {
    if !lumens.is_finite() || lumens <= LAMP_MIN_LUMENS {
        return None;
    }
    let lm = lumens as f32;
    Some(PointLight {
        position_m: pos_m.to_array(),
        radius_m: (3.0 + 0.6 * lm.sqrt()).min(14.0),
        color: LAMP_COLOUR,
        intensity: (LAMP_INTENSITY_PER_LM * lm)
            .clamp(LAMP_INTENSITY_RANGE.0, LAMP_INTENSITY_RANGE.1),
        flicker: 0.0,
    })
}

/// The demo camp lanterns standing on the ground `ground_m(x, z)`.
fn demo_lanterns(ground_m: &dyn Fn(f64, f64) -> f64) -> Vec<PointLight> {
    DEMO_LANTERNS
        .iter()
        .map(|&([x, z], above_m, intensity)| PointLight {
            position_m: [x, ground_m(x, z) + above_m, z],
            radius_m: 12.0,
            color: FLAME_COLOUR,
            intensity,
            flicker: 0.6,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn overrides(pairs: &[(&str, f32)]) -> Vec<(String, f32)> {
        pairs.iter().map(|(k, v)| ((*k).to_owned(), *v)).collect()
    }

    #[test]
    fn the_lantern_is_off_by_default_and_toggles() {
        let mut lights = NightLights::new(&[], None, None);
        let mut out = Vec::new();
        lights.append(0.016, DVec3::ZERO, Vec3::NEG_Z, 0.0, &mut out);
        assert!(out.is_empty());
        lights.toggle_lantern();
        lights.append(0.016, DVec3::ZERO, Vec3::NEG_Z, 0.0, &mut out);
        assert_eq!(out.len(), 1);
        let lit = NightLights::new(&overrides(&[(LANTERN_KEY, 1.0)]), None, None);
        assert!(lit.lantern_on);
    }

    #[test]
    fn the_lantern_is_held_ahead_below_and_to_the_right() {
        let eye = DVec3::new(4000.0, 120.0, -3000.0);
        let l = lantern(eye, Vec3::NEG_Z, 0.0);
        let rel = DVec3::from_array(l.position_m) - eye;
        assert!(rel.z < -0.4 && rel.x > 0.2 && rel.y < -0.3, "{rel:?}");
        assert!(rel.length() < 1.0);
        // Looking straight down keeps it beside the eye, not under the feet.
        let down = DVec3::from_array(lantern(eye, Vec3::new(0.0, -1.0, -0.01), 0.0).position_m);
        assert!((down - eye).y > -0.5);
        assert_eq!(l.radius_m, LANTERN_RADIUS_M);
        // The sway is gentle and deterministic.
        for i in 0..200 {
            let a = lantern(eye, Vec3::NEG_Z, f64::from(i) * 0.1).intensity;
            assert!((a / LANTERN_INTENSITY - 1.0).abs() <= 0.05 + 1e-6);
            assert_eq!(a, lantern(eye, Vec3::NEG_Z, f64::from(i) * 0.1).intensity);
        }
    }

    #[test]
    fn the_bench_lamp_lights_above_one_lumen_and_scales() {
        let p = DVec3::new(23.0, 11.0, 7.0);
        assert!(bench_lamp(p, 0.5).is_none());
        assert!(bench_lamp(p, 1.0).is_none());
        assert!(bench_lamp(p, f64::NAN).is_none());
        let dim = bench_lamp(p, 20.0).expect("lit");
        let bright = bench_lamp(p, 400.0).expect("lit");
        assert!(bright.intensity > dim.intensity && bright.radius_m > dim.radius_m);
        assert!(bright.intensity <= LAMP_INTENSITY_RANGE.1 && bright.radius_m <= 14.0);
        assert_eq!(bright.position_m, p.to_array());
    }

    #[test]
    fn demo_lanterns_stand_on_the_ground_only_when_asked() {
        let ground = |x: f64, z: f64| 10.0 + 0.1 * x - 0.05 * z;
        let none = NightLights::new(&[], Some(&ground), None);
        assert!(none.demo.is_empty());
        let on = overrides(&[(NIGHT_DEMO_KEY, 1.0)]);
        let lights = NightLights::new(&on, Some(&ground), None);
        assert_eq!(lights.demo.len(), DEMO_LANTERNS.len());
        for (l, (xz, above, _)) in lights.demo.iter().zip(DEMO_LANTERNS) {
            let g = ground(xz[0], xz[1]);
            assert!((l.position_m[1] - g - above).abs() < 1e-9);
        }
        // Outside the lab there is no ground to stand them on.
        assert!(NightLights::new(&on, None, None).demo.is_empty());
    }
}
