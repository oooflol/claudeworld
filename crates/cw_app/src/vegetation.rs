//! The bridge from the world to the smooth renderer's living vegetation:
//!
//! * **Wind near the ground** ([`surface_wind_m_s`]): the climate has no wind field of its own, so
//!   the wind of the cloud layer (`clouds.ron`, the 850 hPa level) is brought down to plant height
//!   with the logarithmic wind profile, and strengthened in rain (convective downdraft gusts) from
//!   the climate's precipitation under the camera. The renderer keeps at least a light breeze.
//! * **Bend actors** ([`bend_actors`]): the walking player and the drawn animals, so grass, ferns
//!   and shrubs part around them.
//! * **Harvesting** ([`HARVEST_KEY`], [`harvest_at`]): picks the berries off an understory berry
//!   bush (the bush stays) or clears an understory shrub at the crosshair. The understory is
//!   render-only clutter without voxels (ADR 0009), so this changes what is drawn and yields no
//!   mass: inventory food comes from the berry voxels of the simulated plants.

use cw_core::glam::{DVec3, Vec3};
use cw_data::QuadrupedAnatomy;
use cw_render_smooth::SmoothRenderer;
use cw_render_smooth::fauna::FaunaInstance;
use cw_render_smooth::wind::BendActor;
use winit::keyboard::KeyCode;

/// Picks the berries off, or clears, the understory shrub at the crosshair.
pub const HARVEST_KEY: KeyCode = KeyCode::KeyH;
/// Roughness length of vegetated ground (grass to low shrubs), m.
const ROUGHNESS_M: f64 = 0.1;
/// Height above the ground the vegetation feels the wind at, m.
const PLANT_HEIGHT_M: f64 = 2.0;
/// Height of the cloud-layer wind (about the 850 hPa level), m.
const CLOUD_WIND_HEIGHT_M: f64 = 1500.0;
/// Rain of this intensity doubles the wind near the ground, mm/h (gusts of convective
/// downdrafts; a stylised factor, capped at [`MAX_RAIN_GUST`]).
const RAIN_GUST_MM_H: f32 = 10.0;
/// Largest rain gust factor.
const MAX_RAIN_GUST: f32 = 2.0;

/// Wind (x, z) at plant height in m/s, from the cloud-layer wind and the rain under the camera.
pub fn surface_wind_m_s(cloud_wind_m_s: [f32; 2], rain_mm_h: f32) -> [f32; 2] {
    let profile =
        ((PLANT_HEIGHT_M / ROUGHNESS_M).ln() / (CLOUD_WIND_HEIGHT_M / ROUGHNESS_M).ln()) as f32;
    let rain = if rain_mm_h.is_finite() {
        rain_mm_h.max(0.0)
    } else {
        0.0
    };
    let gust = (1.0 + rain / RAIN_GUST_MM_H).min(MAX_RAIN_GUST);
    cloud_wind_m_s.map(|w| w * profile * gust)
}

/// Fills `out` with the bodies that push the vegetation aside: the walking player (feet and half
/// width) and every drawn animal (a disc of half its body length; animals of an unknown species
/// are skipped).
pub fn bend_actors(
    player: Option<(DVec3, f32)>,
    fauna: &[FaunaInstance],
    anatomy: &[QuadrupedAnatomy],
    out: &mut Vec<BendActor>,
) {
    out.clear();
    if let Some((feet, half_width_m)) = player {
        out.push(BendActor {
            pos_m: feet,
            radius_m: half_width_m,
        });
    }
    out.extend(fauna.iter().filter_map(|a| {
        let body = anatomy.get(a.species as usize)?;
        Some(BendActor {
            pos_m: a.pos_m,
            radius_m: 0.5 * body.body_length_m * a.scale,
        })
    }));
}

/// What [`harvest_at`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Harvest {
    /// Berries picked off a bush; the bush stays.
    Picked,
    /// A shrub cleared away.
    Cleared,
}

/// Acts on the understory shrub the ray from `eye` along `forward` meets within `reach_m`, unless
/// the terrain at `blocked_at_m` is nearer: a fruiting berry bush loses its berries, any other
/// clearable shrub (or a picked bush) is cleared.
pub fn harvest_at(
    smooth: &mut SmoothRenderer,
    eye: DVec3,
    forward: Vec3,
    reach_m: f32,
    blocked_at_m: Option<f32>,
) -> Option<Harvest> {
    let hit = smooth.scatter_pick(eye, forward.normalize_or(Vec3::NEG_Z), reach_m)?;
    if blocked_at_m.is_some_and(|d| d < hit.distance_m) {
        return None;
    }
    if hit.fruiting {
        smooth
            .mark_fruit_harvested(hit.key)
            .then_some(Harvest::Picked)
    } else {
        smooth
            .mark_shrub_cleared(hit.key)
            .then_some(Harvest::Cleared)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cloud_wind_slows_near_the_ground_and_gusts_in_rain() {
        let dry = surface_wind_m_s([6.0, 2.5], 0.0);
        let speed = dry[0].hypot(dry[1]);
        // The log profile keeps about a third of the 850 hPa wind at plant height.
        assert!((1.5..3.0).contains(&speed), "{speed}");
        assert!(
            (dry[1] / dry[0] - 2.5 / 6.0).abs() < 1.0e-5,
            "same direction"
        );
        let storm = surface_wind_m_s([6.0, 2.5], 80.0);
        assert!((storm[0] / dry[0] - MAX_RAIN_GUST).abs() < 1.0e-5);
        assert_eq!(surface_wind_m_s([6.0, 2.5], f32::NAN), dry);
        assert_eq!(surface_wind_m_s([0.0, 0.0], 5.0), [0.0, 0.0]);
    }

    #[test]
    fn the_player_and_known_animals_bend_the_vegetation() {
        let deer = QuadrupedAnatomy {
            body_length_m: 1.4,
            ..QuadrupedAnatomy::default()
        };
        let animal = |species, scale| FaunaInstance {
            id: 1,
            species,
            pos_m: DVec3::new(3.0, 10.0, 4.0),
            yaw_rad: 0.0,
            speed_m_s: 1.0,
            scale,
            ground_slope: [0.0; 2],
            head_down: false,
        };
        let mut out = vec![BendActor {
            pos_m: DVec3::ZERO,
            radius_m: 9.0,
        }];
        bend_actors(
            Some((DVec3::new(1.0, 10.0, 1.0), 0.3)),
            &[animal(0, 0.5), animal(7, 1.0)],
            std::slice::from_ref(&deer),
            &mut out,
        );
        assert_eq!(out.len(), 2, "cleared first, the unknown species skipped");
        assert_eq!(out[0].radius_m, 0.3);
        assert!(
            (out[1].radius_m - 0.35).abs() < 1.0e-6,
            "half the length of a young deer"
        );
        bend_actors(None, &[], &[], &mut out);
        assert!(out.is_empty());
    }
}
