//! Local point lights of the smooth renderer (lanterns, fires, hot machines, lamps): picks the
//! nearest lights that can reach the view and packs them camera-relative into the frame uniform
//! (`Frame::lights` in `smooth_terrain.wgsl`). Positions stay `f64` world metres until the
//! camera is subtracted, so a lantern is placed exactly anywhere on the map.

use crate::ambient_particles::{ParticleInstance, Role};
use crate::frustum::Frustum;
use cw_core::glam::{DVec3, Vec3};
pub use cw_render::PointLight;

/// Most point lights shaded in one frame (the nearest that touch the view).
pub const MAX_POINT_LIGHTS: usize = 32;
/// Vec4 slots of the packed lights: position and radius, then colour and flicker, per light.
pub(crate) const LIGHT_SLOTS: usize = 2 * MAX_POINT_LIGHTS;
/// Distance (m) added under the inverse square so the light stays finite at its source; mirrors
/// `POINT_LIGHT_CORE_M2` in `smooth_terrain.wgsl`.
pub const CORE_M2: f32 = 0.25;

/// Luminance of the daylight on a surface (irradiance / pi, the units of
/// `RenderSettings::sun_intensity`; the sky counts [`DAYLIGHT_SKY`] times) from which the point lights fade; mirrors `DAYLIGHT_FROM` in
/// `smooth_terrain.wgsl`. Above the full moon's.
pub const DAYLIGHT_FROM: f32 = 0.15;
/// Luminance at which they are down to [`DAYLIGHT_SHARE`]; mirrors `DAYLIGHT_FULL`.
pub const DAYLIGHT_FULL: f32 = 1.2;
/// Share of a point light that still shows in full sunlight; mirrors `DAYLIGHT_SHARE`.
pub const DAYLIGHT_SHARE: f32 = 0.08;
/// Weight of the skylight beside the direct sun, so that open ground sloping away from the sun
/// counts as day too; mirrors `DAYLIGHT_SKY`.
pub const DAYLIGHT_SKY: f32 = 3.0;

/// Lights nearer the camera than this (m) draw no flame: the lantern in the player's hand.
const FLAME_NEAR_M: f64 = 1.5;
/// Lights farther than this (m) draw no flame (it would be under a pixel).
const FLAME_FAR_M: f64 = 150.0;

/// The packed lights of a frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PackedLights {
    /// Lights in use (the first `count` entries of `slots`).
    pub count: u32,
    /// Per light: camera-relative position (m) and radius (m), then linear colour times
    /// intensity times this frame's flicker, and 1 / radius^2 (1/m^2).
    pub slots: [[f32; 4]; LIGHT_SLOTS],
}

/// Brightness factor of a light with flicker amplitude `amp` at animation time `time_s`: two
/// beating sines, phased by where the light stands so neighbouring flames breathe apart. Worked
/// out once per light and frame here, not per pixel.
pub fn flicker(amp: f32, position_m: [f64; 3], time_s: f32) -> f32 {
    let amp = amp.clamp(0.0, 1.0);
    if amp == 0.0 {
        return 1.0;
    }
    let [x, y, z] = position_m;
    let phase = (x * 1.3 + y * 0.7 + z * 2.1).rem_euclid(std::f64::consts::TAU) as f32;
    1.0 + amp * 0.14 * (time_s * 11.0 + phase).sin() * (time_s * 19.3 + 1.7 * phase).sin()
}

/// Attenuation of a point light at `dist_m` from it with reach `radius_m`: inverse square near
/// the source, windowed to exactly zero at the radius with no visible edge (mirrors
/// `point_attenuation` in `smooth_terrain.wgsl`).
pub fn attenuation(dist_m: f32, radius_m: f32) -> f32 {
    if radius_m <= 0.0 || dist_m >= radius_m {
        return 0.0;
    }
    let x = dist_m / radius_m;
    let window = (1.0 - x * x * x * x).clamp(0.0, 1.0);
    window * window / (dist_m * dist_m + CORE_M2)
}

/// Share of the point lights that shows on a surface under direct sunlight of the luminance
/// `sunlit` and an open sky of `skylight`, of which it sees the share `sky_vis`: all of it at
/// night and underground, [`DAYLIGHT_SHARE`] at midday, when an eye adapted to the day hardly sees
/// a fire's light (mirrors `daylight_scale` in `smooth_terrain.wgsl`).
pub fn daylight_scale(sunlit: f32, skylight: f32, sky_vis: f32) -> f32 {
    let day = (sunlit + DAYLIGHT_SKY * skylight) * sky_vis;
    let t = ((day - DAYLIGHT_FROM) / (DAYLIGHT_FULL - DAYLIGHT_FROM)).clamp(0.0, 1.0);
    1.0 + (DAYLIGHT_SHARE - 1.0) * (t * t * (3.0 - 2.0 * t))
}

/// Whether `light` can light anything: a finite position, a positive radius and some light.
fn emits(light: &PointLight) -> bool {
    let colour = Vec3::from_array(light.color);
    light.position_m.iter().all(|c| c.is_finite())
        && light.radius_m.is_finite()
        && light.radius_m > 0.0
        && light.intensity.is_finite()
        && light.intensity > 0.0
        && colour.is_finite()
        && colour.max_element() > 0.0
}

/// Indices of the lights to shade: those that emit and whose sphere of reach touches `frustum`
/// (camera-relative; `None` keeps every direction), nearest first, ties in input order, at most
/// [`MAX_POINT_LIGHTS`].
pub(crate) fn select(lights: &[PointLight], cam: DVec3, frustum: Option<&Frustum>) -> Vec<usize> {
    let mut picked: Vec<(f64, usize)> = lights
        .iter()
        .enumerate()
        .filter(|(_, l)| emits(l))
        .filter_map(|(i, l)| {
            let rel = DVec3::from_array(l.position_m) - cam;
            let r = Vec3::splat(l.radius_m);
            let rel_f = rel.as_vec3();
            let visible = frustum.is_none_or(|f| f.intersects_aabb(rel_f - r, rel_f + r));
            visible.then_some((rel.length_squared(), i))
        })
        .collect();
    // Distance, then input index: the order never depends on anything but the inputs.
    picked.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    picked.truncate(MAX_POINT_LIGHTS);
    picked.into_iter().map(|(_, i)| i).collect()
}

/// Packs the lights [`select`] picks for the camera at `cam`, flickering at animation time
/// `time_s`.
pub(crate) fn pack(
    lights: &[PointLight],
    cam: DVec3,
    frustum: Option<&Frustum>,
    time_s: f32,
) -> PackedLights {
    let mut slots = [[0.0f32; 4]; LIGHT_SLOTS];
    let picked = select(lights, cam, frustum);
    for (k, &i) in picked.iter().enumerate() {
        let l = &lights[i];
        let rel = (DVec3::from_array(l.position_m) - cam).as_vec3();
        slots[2 * k] = [rel.x, rel.y, rel.z, l.radius_m];
        let c =
            Vec3::from_array(l.color) * (l.intensity * flicker(l.flicker, l.position_m, time_s));
        slots[2 * k + 1] = [c.x, c.y, c.z, 1.0 / (l.radius_m * l.radius_m)];
    }
    PackedLights {
        count: picked.len() as u32,
        slots,
    }
}

/// A small emissive glow at every light between [`FLAME_NEAR_M`] and [`FLAME_FAR_M`] from the
/// camera at `cam`, drawn by the ambient particle pass like a firefly (so a lantern shows its
/// flame); bigger for brighter lights.
pub(crate) fn flame_glows(lights: &[PointLight], cam: DVec3) -> Vec<ParticleInstance> {
    lights
        .iter()
        .filter(|l| emits(l))
        .filter_map(|l| {
            let rel = DVec3::from_array(l.position_m) - cam;
            let d = rel.length();
            (FLAME_NEAR_M..FLAME_FAR_M)
                .contains(&d)
                .then(|| ParticleInstance {
                    rel_m: rel.as_vec3(),
                    half_size_m: 0.04 + 0.015 * l.intensity.sqrt(),
                    color: l.color,
                    alpha: 1.0,
                    normal: Vec3::Y,
                    angle_rad: 0.0,
                    role: Role::Firefly,
                    step_m: Vec3::ZERO,
                })
        })
        .take(MAX_POINT_LIGHTS)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::glam::{Mat4, Vec4};

    #[test]
    fn flames_glow_at_lights_but_not_in_the_hand() {
        let cam = DVec3::new(100.0, 10.0, 100.0);
        let at = |dx: f64| PointLight {
            position_m: [cam.x + dx, cam.y, cam.z],
            ..light(0.0, 8.0, 2.0)
        };
        let glows = flame_glows(&[at(0.5), at(6.0), at(400.0), at(-3.0)], cam);
        assert_eq!(glows.len(), 2);
        assert_eq!(glows[0].rel_m, Vec3::new(6.0, 0.0, 0.0));
        assert!(
            glows
                .iter()
                .all(|g| g.role == Role::Firefly && g.half_size_m > 0.04)
        );
    }

    fn light(x: f64, radius_m: f32, intensity: f32) -> PointLight {
        PointLight {
            position_m: [x, 0.0, 0.0],
            radius_m,
            color: [1.0, 0.6, 0.3],
            intensity,
            flicker: 0.2,
        }
    }

    #[test]
    fn picks_the_nearest_32_deterministically() {
        // 50 lights in a scrambled order along x; two share a distance.
        let mut lights: Vec<PointLight> = (0..50)
            .map(|i| light(f64::from((i * 37) % 50) + 1.0, 2.0, 1.0))
            .collect();
        lights.push(light(-1.0, 2.0, 1.0));
        let picked = select(&lights, DVec3::ZERO, None);
        assert_eq!(picked.len(), MAX_POINT_LIGHTS);
        let dist: Vec<f64> = picked
            .iter()
            .map(|&i| lights[i].position_m[0].abs())
            .collect();
        assert!(dist.windows(2).all(|w| w[0] <= w[1]), "{dist:?}");
        assert_eq!(dist[31], 31.0);
        // Equal distance keeps the input order: x = +1 comes before the later x = -1.
        assert_eq!(lights[picked[0]].position_m[0], 1.0);
        assert_eq!(lights[picked[1]].position_m[0], -1.0);
        assert_eq!(picked, select(&lights, DVec3::ZERO, None));
    }

    #[test]
    fn dark_and_zero_radius_lights_are_culled() {
        let mut black = light(1.0, 3.0, 1.0);
        black.color = [0.0; 3];
        let mut nan = light(1.0, 3.0, 1.0);
        nan.position_m[1] = f64::NAN;
        let lights = [
            light(1.0, 0.0, 1.0),
            light(2.0, 3.0, 0.0),
            light(3.0, -1.0, 2.0),
            black,
            nan,
            light(4.0, 3.0, 1.0),
        ];
        assert_eq!(select(&lights, DVec3::ZERO, None), vec![5]);
    }

    #[test]
    fn lights_behind_the_camera_are_culled_unless_they_reach_into_view() {
        // Camera at the origin looking down -z (orthographic box for simplicity).
        let ortho = Mat4::from_cols(
            Vec4::new(0.1, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 0.1, 0.0, 0.0),
            Vec4::new(0.0, 0.0, -0.01, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 1.0),
        );
        let frustum = Frustum::from_view_proj(ortho);
        let at = |z: f64, radius_m: f32| PointLight {
            position_m: [0.0, 0.0, z],
            ..light(0.0, radius_m, 1.0)
        };
        let lights = [at(-5.0, 2.0), at(20.0, 2.0), at(3.0, 4.0)];
        assert_eq!(select(&lights, DVec3::ZERO, Some(&frustum)), vec![2, 0]);
    }

    #[test]
    fn positions_are_camera_relative_at_any_distance() {
        let cam = DVec3::new(7_999.25, 120.5, -7_999.75);
        let l = PointLight {
            position_m: [7_999.25 + 1.5, 120.5 - 0.25, -7_999.75 + 3.125],
            ..light(0.0, 16.0, 2.0)
        };
        let steady = PointLight { flicker: 0.0, ..l };
        let packed = pack(&[steady], cam, None, 3.0);
        assert_eq!(packed.count, 1);
        assert_eq!(packed.slots[0], [1.5, -0.25, 3.125, 16.0]);
        assert_eq!(packed.slots[1], [2.0, 1.2, 0.6, 1.0 / 256.0]);
        assert!(packed.slots[2..].iter().all(|s| *s == [0.0; 4]));
    }

    #[test]
    fn flicker_is_gentle_deterministic_and_off_for_steady_lights() {
        let p = [12.5, 3.0, -40.25];
        for i in 0..500 {
            let t = i as f32 * 0.037;
            let f = flicker(1.0, p, t);
            assert!((f - 1.0).abs() <= 0.14 + 1e-6, "{f}");
            assert_eq!(f, flicker(1.0, p, t));
            assert_eq!(flicker(0.0, p, t), 1.0);
        }
        // A flame really moves.
        assert_ne!(flicker(0.6, p, 0.3), flicker(0.6, p, 0.5));
    }

    #[test]
    fn point_lights_fade_in_daylight_alone() {
        use crate::celestial::key_light;
        const SUN_INTENSITY: f32 = 3.2;
        // Level ground without skylight under a sun or moon that is `open` to the sky.
        let on_ground = |sun: Vec3, open: f32| {
            let key = key_light(sun, SUN_INTENSITY);
            daylight_scale(key.intensity * key.dir.y.max(0.0), 0.0, open)
        };
        let high = |y: f32| Vec3::new((1.0 - y * y).sqrt(), y, 0.0);
        assert_eq!(
            on_ground(high(-0.9), 1.0),
            1.0,
            "night, under the full moon"
        );
        assert_eq!(on_ground(high(0.0), 1.0), 1.0, "sunset");
        assert_eq!(on_ground(high(0.9), 0.0), 1.0, "a cave at noon");
        assert!((on_ground(high(0.9), 1.0) - DAYLIGHT_SHARE).abs() < 1.0e-6);
        // The shaded side of a hill sees the blue sky, a cave does not.
        assert!(daylight_scale(0.0, 0.4, 1.0) < 0.1);
        assert_eq!(daylight_scale(0.0, 0.4, 0.0), 1.0);
        // Smooth and falling in between.
        let mut prev = daylight_scale(0.0, 0.0, 1.0);
        for i in 1..=400 {
            let k = daylight_scale(i as f32 * 0.01, 0.0, 1.0);
            assert!(k <= prev && prev - k < 0.02 && k >= DAYLIGHT_SHARE - 1.0e-6);
            prev = k;
        }
    }

    #[test]
    fn the_shader_has_the_same_daylight_curve() {
        let wgsl = include_str!("../assets/shaders/smooth_terrain.wgsl");
        for (name, value) in [
            ("DAYLIGHT_FROM", DAYLIGHT_FROM),
            ("DAYLIGHT_FULL", DAYLIGHT_FULL),
            ("DAYLIGHT_SHARE", DAYLIGHT_SHARE),
            ("DAYLIGHT_SKY", DAYLIGHT_SKY),
        ] {
            let line = format!("const {name}: f32 = {value:?};");
            assert!(wgsl.contains(&line), "{line}");
        }
    }

    #[test]
    fn attenuation_is_bounded_and_ends_at_the_radius() {
        let r = 16.0;
        assert!((attenuation(0.0, r) - 1.0 / CORE_M2).abs() < 1e-5);
        assert_eq!(attenuation(r, r), 0.0);
        assert_eq!(attenuation(r + 1.0, r), 0.0);
        assert_eq!(attenuation(1.0, 0.0), 0.0);
        let mut prev = f32::INFINITY;
        for i in 0..=160 {
            let d = i as f32 * 0.1;
            let a = attenuation(d, r);
            assert!(a <= prev && (0.0..=1.0 / CORE_M2).contains(&a), "{d}: {a}");
            // Never brighter than the plain inverse square law.
            assert!(a <= 1.0 / (d * d + CORE_M2) + 1e-6);
            prev = a;
        }
        // No hard edge: the last 10 cm before the radius are almost dark already.
        assert!(attenuation(r - 0.1, r) < 1e-4);
    }
}
