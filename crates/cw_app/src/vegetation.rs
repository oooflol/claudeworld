//! The bridge from the world to the smooth renderer's living vegetation:
//!
//! * **Wind near the ground** ([`surface_wind_m_s`]): the climate's wind of the block under the
//!   camera (synoptic wind, gusts, storm downdrafts, ridges and valleys). Without a climate (the
//!   Lab) the climatological wind of the cloud layer (`clouds.ron`, the 850 hPa level) is brought
//!   down to plant height with the logarithmic wind profile. The same profile carries the
//!   climate's synoptic wind up to the clouds ([`cloud_wind_m_s`]). The renderer keeps at least a
//!   light breeze.
//! * **Bend actors** ([`bend_actors`]): the walking player and the drawn animals, so grass, ferns
//!   and shrubs part around them.
//! * **Harvesting** ([`HARVEST_KEY`], [`item_at`]): the loose stone or stick, or the understory
//!   shrub, at the crosshair; [`crate::understory`] takes it.

use cw_core::glam::{DVec3, Vec3};
use cw_data::QuadrupedAnatomy;
use cw_render_smooth::SmoothRenderer;
use cw_render_smooth::fauna::FaunaInstance;
use cw_render_smooth::scatter::ScatterHit;
use cw_render_smooth::wind::BendActor;
use cw_sim_climate::ClimateSnapshot;
use winit::keyboard::KeyCode;

/// Takes what is at the crosshair: a loose stone or stick, the berries of a bush, or a shrub.
pub const HARVEST_KEY: KeyCode = KeyCode::KeyH;
/// Roughness length of vegetated ground (grass to low shrubs), m.
const ROUGHNESS_M: f64 = 0.1;
/// Height above the ground the vegetation feels the wind at, m.
const PLANT_HEIGHT_M: f64 = 2.0;
/// Height of the cloud-layer wind (about the 850 hPa level), m.
const CLOUD_WIND_HEIGHT_M: f64 = 1500.0;

/// Wind speed at plant height over that at the cloud layer (logarithmic wind profile).
fn ground_share() -> f32 {
    ((PLANT_HEIGHT_M / ROUGHNESS_M).ln() / (CLOUD_WIND_HEIGHT_M / ROUGHNESS_M).ln()) as f32
}

/// Wind (x, z) of the cloud layer in m/s above a synoptic wind near the ground.
pub fn cloud_wind_m_s(synoptic_wind_m_s: [f32; 2]) -> [f32; 2] {
    synoptic_wind_m_s.map(|w| w / ground_share())
}

/// Wind (x, z) at plant height in m/s at the world position `at_m` (x, z): the climate's, or
/// without one (or before its first update) the climatological cloud wind brought down.
pub fn surface_wind_m_s(
    climate: Option<&ClimateSnapshot>,
    at_m: (f64, f64),
    climatology_cloud_wind_m_s: [f32; 2],
) -> [f32; 2] {
    match climate.filter(|s| !s.readings.is_empty()) {
        Some(s) => s
            .reading_at(at_m.0, at_m.1)
            .map_or(s.synoptic_wind_xz, |r| r.wind_xz),
        None => climatology_cloud_wind_m_s.map(|w| w * ground_share()),
    }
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

/// The loose item, or else the berry bush or clearable shrub, that the ray from `eye` along
/// `forward` meets within `reach_m`, unless the terrain at `blocked_at_m` is nearer.
pub fn item_at(
    smooth: &SmoothRenderer,
    eye: DVec3,
    forward: Vec3,
    reach_m: f32,
    blocked_at_m: Option<f32>,
) -> Option<ScatterHit> {
    let reach_m = blocked_at_m.map_or(reach_m, |d| d.min(reach_m));
    smooth.scatter_pick(eye, forward.normalize_or(Vec3::NEG_Z), reach_m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_sim_climate::{BLOCK_SIZE_M, BlockReading};

    #[test]
    fn without_a_climate_the_cloud_wind_slows_near_the_ground() {
        let w = surface_wind_m_s(None, (0.0, 0.0), [6.0, 2.5]);
        let speed = w[0].hypot(w[1]);
        // The log profile keeps about a third of the 850 hPa wind at plant height.
        assert!((1.5..3.0).contains(&speed), "{speed}");
        assert!((w[1] / w[0] - 2.5 / 6.0).abs() < 1.0e-5, "same direction");
        let up = cloud_wind_m_s(w);
        assert!((up[0] - 6.0).abs() < 1.0e-4 && (up[1] - 2.5).abs() < 1.0e-4);
        // A climate that has not run yet has no wind.
        let empty = ClimateSnapshot::default();
        assert_eq!(surface_wind_m_s(Some(&empty), (0.0, 0.0), [6.0, 2.5]), w);
    }

    #[test]
    fn the_wind_is_that_of_the_block_under_the_camera() {
        let block = |wind_xz| BlockReading {
            wind_xz,
            ..BlockReading::default()
        };
        let s = ClimateSnapshot {
            blocks: (2, 1),
            readings: vec![block([1.0, 0.0]), block([0.0, -7.0])],
            synoptic_wind_xz: [3.0, 1.0],
            ..ClimateSnapshot::default()
        };
        let at = |x: f64| surface_wind_m_s(Some(&s), (x, 1.0), [6.0, 2.5]);
        assert_eq!(at(1.0), [1.0, 0.0]);
        assert_eq!(at(BLOCK_SIZE_M + 1.0), [0.0, -7.0]);
        assert_eq!(
            at(-500.0),
            [3.0, 1.0],
            "outside the grid: the synoptic wind"
        );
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
