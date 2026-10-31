//! Material definition schema and validation.

use crate::error::ValidationKind;
use serde::{Deserialize, Serialize};

/// Physical phase of a material at its default state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Phase {
    /// Rigid solid (rock, ice, wood).
    Solid,
    /// Loose granular matter that can settle and slide (sand, soil).
    Granular,
    /// Liquid.
    Liquid,
    /// Gas.
    Gas,
}

/// Thermal properties.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Thermal {
    /// Specific heat capacity in J/(kg K).
    pub specific_heat_j_kgk: f32,
    /// Thermal conductivity in W/(m K).
    pub conductivity_w_mk: f32,
    /// Melting point in kelvin, if the material has a sharp one.
    #[serde(default)]
    pub melting_point_k: Option<f32>,
    /// Boiling point in kelvin, if the material has one.
    #[serde(default)]
    pub boiling_point_k: Option<f32>,
}

/// Structural strength of an intact solid.
///
/// Values are for intact material at room temperature, in the direction a load is usually
/// carried (along the grain for wood). They feed simple load models (cantilever, pillar), not
/// a full failure criterion.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Strength {
    /// Unconfined compressive strength in pascals.
    pub compressive_pa: f32,
    /// Tensile strength in pascals (direct or Brazilian tensile test).
    pub tensile_pa: f32,
}

/// Parameters for loose, granular materials.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Granular {
    /// Angle of repose in degrees, strictly between 0 and 90.
    pub angle_of_repose_deg: f32,
    /// Cohesion at zero moisture in pascals.
    pub cohesion_dry_pa: f32,
    /// Cohesion when damp (around field capacity) in pascals. Saturated behaviour is a
    /// simulation concern, not part of this table.
    pub cohesion_wet_pa: f32,
    /// Relative erodibility index in `[0, 1]` (1 = loose silt/fine sand benchmark).
    /// To be mapped onto physical entrainment parameters in the hydrology milestone.
    pub erodibility: f32,
}

/// A material definition as authored in RON.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Material {
    /// Stable snake_case key.
    pub name: String,
    /// Human-readable name.
    pub display_name: String,
    /// Default phase.
    pub phase: Phase,
    /// Bulk density in kg/m3 (includes pore space for granular materials), i.e. the mass of
    /// a voxel is `density_kg_m3 * 0.001 m3`.
    pub density_kg_m3: f32,
    /// Base colour in sRGB.
    pub color_srgb: (u8, u8, u8),
    /// Mohs hardness. Required for solid and granular materials.
    #[serde(default)]
    pub hardness_mohs: Option<f32>,
    /// Thermal properties.
    pub thermal: Thermal,
    /// Structural strength. Required if and only if the phase is solid.
    #[serde(default)]
    pub strength: Option<Strength>,
    /// Granular parameters. Required if and only if the phase is granular.
    #[serde(default)]
    pub granular: Option<Granular>,
    /// Composition as (element or compound name, mass fraction); fractions sum to 1.
    pub composition: Vec<(String, f32)>,
    /// Free-form tags such as `ore` or `soil`.
    #[serde(default)]
    pub tags: Vec<String>,
}

const COMPOSITION_TOLERANCE: f32 = 0.01;

fn is_snake_case(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        && !s.starts_with(|c: char| c.is_ascii_digit())
}

impl Material {
    /// Checks all physical and structural constraints.
    pub fn validate(&self) -> Result<(), ValidationKind> {
        use ValidationKind as V;
        if !is_snake_case(&self.name) {
            return Err(V::BadName);
        }
        if !(self.density_kg_m3.is_finite() && self.density_kg_m3 > 0.0) {
            return Err(V::NonPositiveDensity(self.density_kg_m3));
        }

        let t = &self.thermal;
        if !(t.specific_heat_j_kgk.is_finite() && t.specific_heat_j_kgk > 0.0) {
            return Err(V::BadThermal(format!(
                "specific_heat_j_kgk must be positive, got {}",
                t.specific_heat_j_kgk
            )));
        }
        if !(t.conductivity_w_mk.is_finite() && t.conductivity_w_mk >= 0.0) {
            return Err(V::BadThermal(format!(
                "conductivity_w_mk must be non-negative, got {}",
                t.conductivity_w_mk
            )));
        }
        for (label, v) in [
            ("melting_point_k", t.melting_point_k),
            ("boiling_point_k", t.boiling_point_k),
        ] {
            if let Some(v) = v
                && !(v.is_finite() && v > 0.0)
            {
                return Err(V::BadThermal(format!("{label} must be positive, got {v}")));
            }
        }
        if let (Some(melting_k), Some(boiling_k)) = (t.melting_point_k, t.boiling_point_k)
            && melting_k >= boiling_k
        {
            return Err(V::MeltingNotBelowBoiling {
                melting_k,
                boiling_k,
            });
        }

        let needs_hardness = matches!(self.phase, Phase::Solid | Phase::Granular);
        match self.hardness_mohs {
            None if needs_hardness => return Err(V::MissingHardness),
            Some(h) if !(0.0..=10.0).contains(&h) => return Err(V::BadHardness(h)),
            _ => {}
        }

        match (&self.granular, self.phase == Phase::Granular) {
            (None, true) => return Err(V::MissingGranular),
            (Some(_), false) => return Err(V::UnexpectedGranular),
            (Some(g), true) => {
                if g.angle_of_repose_deg.is_nan()
                    || g.angle_of_repose_deg <= 0.0
                    || g.angle_of_repose_deg >= 90.0
                {
                    return Err(V::BadAngleOfRepose(g.angle_of_repose_deg));
                }
                let cohesion_ok = |c: f32| c.is_finite() && c >= 0.0;
                if !(cohesion_ok(g.cohesion_dry_pa) && cohesion_ok(g.cohesion_wet_pa)) {
                    return Err(V::BadGranular("cohesion must be non-negative".into()));
                }
                if !(0.0..=1.0).contains(&g.erodibility) {
                    return Err(V::BadGranular(format!(
                        "erodibility must be within [0, 1], got {}",
                        g.erodibility
                    )));
                }
            }
            (None, false) => {}
        }

        match (&self.strength, self.phase == Phase::Solid) {
            (None, true) => return Err(V::MissingStrength),
            (Some(_), false) => return Err(V::UnexpectedStrength),
            (Some(s), true) => {
                for (label, v) in [
                    ("compressive_pa", s.compressive_pa),
                    ("tensile_pa", s.tensile_pa),
                ] {
                    if !(v.is_finite() && v > 0.0) {
                        return Err(V::BadStrength(format!("{label} must be positive, got {v}")));
                    }
                }
            }
            (None, false) => {}
        }

        let sum: f32 = self.composition.iter().map(|(_, f)| f).sum();
        let fractions_ok = self
            .composition
            .iter()
            .all(|(n, f)| !n.is_empty() && *f > 0.0 && *f <= 1.0);
        if self.composition.is_empty() || !fractions_ok || (sum - 1.0).abs() > COMPOSITION_TOLERANCE
        {
            return Err(V::BadComposition(sum));
        }
        Ok(())
    }
}
