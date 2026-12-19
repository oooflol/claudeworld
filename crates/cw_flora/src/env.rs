//! Environment of a plant and the growth parameters derived from it.

use cw_core::glam::Vec2;
use cw_data::PlantMorphology;

/// Wind speed (m/s) at which the wind response saturates.
const WIND_FULL_M_S: f32 = 10.0;
/// Largest share of the height at which crowding can lift the crown base.
const CROWN_BASE_MAX: f32 = 0.65;

/// What the surroundings do to a plant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnvFactors {
    /// Competition for light from neighbours, 0 (open) to 1 (dense stand).
    pub crowding: f32,
    /// Wind velocity on the ground plane (x, z), m/s.
    pub wind_m_s: [f32; 2],
    /// Ground gradient (rise in metres per metre along x and z).
    pub slope: [f32; 2],
    /// Health, 0..=1: scales height and foliage fill.
    pub vigor: f32,
}

impl Default for EnvFactors {
    fn default() -> Self {
        Self {
            crowding: 0.0,
            wind_m_s: [0.0, 0.0],
            slope: [0.0, 0.0],
            vigor: 1.0,
        }
    }
}

/// Growth parameters of one plant after age and environment are applied.
pub(crate) struct Params {
    pub height_m: f32,
    pub crown_base_m: f32,
    /// Apical dominance after crowding.
    pub apical: f32,
    /// Factor on the angle and length of first-order branches (crowding narrows the crown).
    pub spread: f32,
    /// Downwind tilt per segment (x, z), already scaled by the wind sensitivity.
    pub wind: Vec2,
    pub slope: Vec2,
    /// Highest branching order unlocked at this age.
    pub orders: u8,
    pub vigor: f32,
}

impl Params {
    /// Derives the parameters of a plant at growth stage `growth_t`.
    pub(crate) fn new(m: &PlantMorphology, growth_t: f32, env: &EnvFactors) -> Self {
        let t = if growth_t.is_finite() {
            growth_t.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let vigor = env.vigor.clamp(0.0, 1.0);
        let crowd = env.crowding.clamp(0.0, 1.0) * m.crowding_sensitivity;
        let wind = Vec2::from_array(env.wind_m_s);
        let wind_k = m.wind_sensitivity * (wind.length() / WIND_FULL_M_S).min(1.0);
        let height_m =
            (m.max_height_m * t.powf(0.85) * (0.7 + 0.3 * vigor) * (1.0 - 0.25 * wind_k)).max(0.05);
        let open_base = (1.0 - m.crown_ratio) * t;
        let base_frac = open_base + (CROWN_BASE_MAX - open_base).max(0.0) * crowd;
        let unlocked = ((t - 0.15) / 0.8).clamp(0.0, 1.0);
        Self {
            height_m,
            crown_base_m: height_m * base_frac,
            apical: m.apical_dominance + (1.0 - m.apical_dominance) * 0.6 * crowd,
            spread: 1.0 - 0.45 * crowd,
            wind: wind.normalize_or_zero() * wind_k,
            slope: Vec2::from_array(env.slope).clamp_length_max(0.6),
            orders: (1.0 + f32::from(m.branch_order_max.saturating_sub(1)) * unlocked).round()
                as u8,
            vigor,
        }
    }
}

/// Height and crown base of a plant, as [`generate_skeleton`](crate::generate_skeleton) grows it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlantExtent {
    /// Total height in metres.
    pub height_m: f32,
    /// Height of the lowest live branches in metres.
    pub crown_base_m: f32,
}

/// The height and crown base of a plant of `morph` at `growth_t` in `env`, without growing it.
pub fn plant_extent(m: &PlantMorphology, growth_t: f32, env: &EnvFactors) -> PlantExtent {
    let p = Params::new(m, growth_t, env);
    PlantExtent {
        height_m: p.height_m,
        crown_base_m: p.crown_base_m,
    }
}
