//! Night sky of the smooth renderer: a deterministic moon ephemeris, the directional key light
//! (the sun by day, the moon by night) and how strongly the stars, the moon disk and the moonlit
//! sky show.
//!
//! The key light is what the shadow cascades and every scene shader treat as "the sun". It hands
//! over from the sun to the moon at [`HANDOFF_SUN_Y`], where both intensities are exactly zero, so
//! the cascades never visibly jump when their direction switches.

use cw_core::glam::{Quat, Vec3};

/// Colour of moonlight: cool silver-blue (linear RGB).
pub const MOON_TINT: Vec3 = Vec3::new(0.55, 0.70, 0.95);
/// Moonlight intensity as a share of the sun intensity. Far above the real ratio (about 2.5e-6):
/// the eye adapts to night, which the capped auto exposure only partly reproduces.
pub const MOON_INTENSITY_SHARE: f32 = 0.022;
/// Angle (rad, 12 degrees) the moon stands above the antisolar point: it rises as the sun sets
/// and is already up when the key light hands over.
const MOON_LIFT_RAD: f32 = 0.209_44;
/// Azimuth offset (rad, 20 degrees) of the moon from the antisolar point, so it does not sit
/// exactly behind a viewer who watches the sunset.
const MOON_AZIMUTH_RAD: f32 = 0.349_07;
/// Height of the sun (sine of its elevation) where the sunlight has faded to nothing and the moon
/// takes over as the key light.
pub const HANDOFF_SUN_Y: f32 = -0.02;
/// The sun fades in from [`HANDOFF_SUN_Y`] to this height (the fade the renderer always used).
const SUN_FULL_Y: f32 = 0.05;
/// Height of the sun below which the moonlight is at full strength.
const MOON_FULL_SUN_Y: f32 = -0.10;
/// The moonlight fades in as the moon climbs from the horizon to this height.
const MOON_FULL_Y: f32 = 0.08;
/// The clouds keep the sun until it is this low: below it the transmittance leaves no sunlight
/// even at the top of the layer, so the clouds hand over at zero light as well.
const CLOUD_HANDOFF_SUN_Y: f32 = -0.05;
/// Height of the sun below which the clouds are fully moonlit.
const CLOUD_MOON_FULL_SUN_Y: f32 = -0.13;

/// Hermite smoothstep; `a > b` gives the falling edge.
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Unit vector to the moon for the unit vector to the sun `sun`: the antisolar point lifted by
/// [`MOON_LIFT_RAD`] towards the zenith and turned by [`MOON_AZIMUTH_RAD`] (a full moon on a
/// fixed orbit, so the same sun always gives the same moon).
pub fn moon_direction(sun: Vec3) -> Vec3 {
    let anti = -sun.normalize_or(Vec3::Y);
    // Rotating about `anti x up` turns `anti` towards the zenith; straight overhead any
    // horizontal axis does.
    let axis = anti.cross(Vec3::Y).try_normalize().unwrap_or(Vec3::X);
    let lifted = Quat::from_axis_angle(axis, MOON_LIFT_RAD) * anti;
    (Quat::from_rotation_y(MOON_AZIMUTH_RAD) * lifted).normalize()
}

/// The directional light of a frame: the sun, or the moon after the sun has set.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeyLight {
    /// Unit vector to the light; the shadow cascades look along it.
    pub dir: Vec3,
    /// Intensity in the units of `RenderSettings::sun_intensity` (zero at the handover).
    pub intensity: f32,
    /// Linear tint multiplied into the atmospheric transmittance (white for the sun).
    pub tint: Vec3,
    /// Whether the light is the moon.
    pub is_moon: bool,
}

/// The key light of the scene for the sun direction `sun` and the sun intensity of the settings.
pub fn key_light(sun: Vec3, sun_intensity: f32) -> KeyLight {
    if sun.y >= HANDOFF_SUN_Y {
        return KeyLight {
            dir: sun,
            intensity: sun_intensity * smoothstep(HANDOFF_SUN_Y, SUN_FULL_Y, sun.y),
            tint: Vec3::ONE,
            is_moon: false,
        };
    }
    let moon = moon_direction(sun);
    let fade =
        smoothstep(HANDOFF_SUN_Y, MOON_FULL_SUN_Y, sun.y) * smoothstep(0.0, MOON_FULL_Y, moon.y);
    KeyLight {
        dir: moon,
        intensity: sun_intensity * MOON_INTENSITY_SHARE * fade,
        tint: MOON_TINT,
        is_moon: true,
    }
}

/// The light of the cloud layer: the sun with its unchanged solar illuminance (the transmittance
/// of the cloud shader dims it past sunset) until [`CLOUD_HANDOFF_SUN_Y`], then the moon.
/// `intensity` is an illuminance here (pi times the sun intensity for the sun).
pub fn cloud_light(sun: Vec3, sun_illuminance: f32) -> KeyLight {
    if sun.y >= CLOUD_HANDOFF_SUN_Y {
        return KeyLight {
            dir: sun,
            intensity: sun_illuminance,
            tint: Vec3::ONE,
            is_moon: false,
        };
    }
    let moon = moon_direction(sun);
    let fade = smoothstep(CLOUD_HANDOFF_SUN_Y, CLOUD_MOON_FULL_SUN_Y, sun.y)
        * smoothstep(0.0, MOON_FULL_Y, moon.y);
    KeyLight {
        dir: moon,
        intensity: sun_illuminance * MOON_INTENSITY_SHARE * fade,
        tint: MOON_TINT,
        is_moon: true,
    }
}

/// How strongly the night sky shows (all 0..1).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NightSky {
    /// Stars and the Milky Way: fade in as the sun drops below the horizon.
    pub stars: f32,
    /// The moon disk and its halo: from late dusk while the moon is above the horizon.
    pub moon_disk: f32,
    /// Moonlight scattered by the air (a faint indigo glow over the whole sky).
    pub moon_sky: f32,
}

/// The night sky for the sun direction `sun`.
pub fn night_sky(sun: Vec3) -> NightSky {
    let moon = moon_direction(sun);
    NightSky {
        stars: smoothstep(0.0, -0.15, sun.y),
        moon_disk: smoothstep(0.12, -0.04, sun.y) * smoothstep(-0.03, 0.03, moon.y),
        moon_sky: smoothstep(-0.04, -0.14, sun.y) * smoothstep(0.0, 0.25, moon.y),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(az_deg: f32, el_deg: f32) -> Vec3 {
        let (az, el) = (az_deg.to_radians(), el_deg.to_radians());
        Vec3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos())
    }

    fn elevation_deg(v: Vec3) -> f32 {
        v.y.clamp(-1.0, 1.0).asin().to_degrees()
    }

    #[test]
    fn the_moon_is_a_unit_vector_opposite_the_sun() {
        for el in [-80.0, -18.0, -1.0, 0.0, 5.0, 38.0, 85.0] {
            for az in [0.0, 90.0, 215.0, 300.0] {
                let sun = dir(az, el);
                let moon = moon_direction(sun);
                assert!((moon.length() - 1.0).abs() < 1e-5, "{moon:?}");
                // Antisolar lifted by 12 degrees: never within 150 degrees of the sun.
                assert!(moon.dot(sun) < -0.8, "sun {sun:?} moon {moon:?}");
                assert_eq!(moon, moon_direction(sun), "deterministic");
            }
        }
    }

    #[test]
    fn the_moon_rises_as_the_sun_sets() {
        let mut last = f32::NEG_INFINITY;
        for i in 0..=30 {
            let el = 10.0 - i as f32;
            let m = elevation_deg(moon_direction(dir(215.0, el)));
            assert!(
                m > last,
                "moon climbs while the sun sinks: {m} after {last}"
            );
            last = m;
        }
        // Well above the horizon at the handover and at -18 degrees.
        assert!(elevation_deg(moon_direction(dir(215.0, -1.2))) > 10.0);
        let night = elevation_deg(moon_direction(dir(215.0, -18.0)));
        assert!((25.0..35.0).contains(&night), "{night}");
    }

    #[test]
    fn the_key_light_crosses_zero_at_the_handover() {
        let just_above = key_light(dir(215.0, HANDOFF_SUN_Y.asin().to_degrees() + 0.01), 3.2);
        let just_below = key_light(dir(215.0, HANDOFF_SUN_Y.asin().to_degrees() - 0.01), 3.2);
        assert!(!just_above.is_moon && just_below.is_moon);
        assert!(just_above.intensity < 1e-3 && just_below.intensity < 1e-3);
        // Noon is the sun at full strength, deep night the tinted moon.
        let noon = key_light(dir(215.0, 60.0), 3.2);
        assert!(!noon.is_moon && (noon.intensity - 3.2).abs() < 1e-6 && noon.tint == Vec3::ONE);
        let night = key_light(dir(215.0, -18.0), 3.2);
        assert!(night.is_moon && night.tint == MOON_TINT);
        assert!((night.intensity - 3.2 * MOON_INTENSITY_SHARE).abs() < 1e-4);
        assert!(night.dir.y > 0.3);
    }

    #[test]
    fn the_key_light_never_jumps_through_twilight() {
        let mut prev = key_light(dir(215.0, 8.0), 3.2).intensity;
        for i in 1..=400 {
            let el = 8.0 - i as f32 * 0.05;
            let k = key_light(dir(215.0, el), 3.2);
            assert!(
                (k.intensity - prev).abs() < 0.1,
                "step at {el}: {prev} -> {}",
                k.intensity
            );
            // A light below the horizon is never brighter than the sun's last glimmer.
            assert!(k.dir.y >= HANDOFF_SUN_Y || k.intensity == 0.0);
            prev = k.intensity;
        }
    }

    #[test]
    fn the_clouds_hand_over_later_at_zero_light() {
        let before = cloud_light(dir(215.0, -2.8), 10.0);
        assert!(!before.is_moon && before.intensity == 10.0);
        let after = cloud_light(dir(215.0, -2.9), 10.0);
        assert!(after.is_moon && after.intensity < 1e-3);
        let night = cloud_light(dir(215.0, -18.0), 10.0);
        assert!((night.intensity - 10.0 * MOON_INTENSITY_SHARE).abs() < 1e-4);
    }

    #[test]
    fn the_night_sky_fades_in_after_sunset() {
        let day = night_sky(dir(215.0, 40.0));
        assert_eq!(day, NightSky::default());
        let dusk = night_sky(dir(215.0, -2.0));
        assert!(dusk.stars > 0.0 && dusk.stars < 0.2 && dusk.moon_disk > 0.5);
        let night = night_sky(dir(215.0, -18.0));
        assert!(night.stars == 1.0 && night.moon_disk == 1.0 && night.moon_sky > 0.9);
    }
}
