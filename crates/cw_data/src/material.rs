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

/// Magnus form of the saturation vapour pressure over a liquid:
/// `p_sat(T) = a_pa * exp(b * t / (t + c_k))` with `t = T - 273.15 K` in degrees Celsius.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Magnus {
    /// Pressure at 0 C in pascals.
    pub a_pa: f32,
    /// Dimensionless coefficient.
    pub b: f32,
    /// Temperature offset in kelvin.
    pub c_k: f32,
}

impl Magnus {
    /// Saturation vapour pressure in pascals at `temperature_k`.
    pub fn pressure_pa(&self, temperature_k: f64) -> f64 {
        let t = temperature_k - 273.15;
        f64::from(self.a_pa) * (f64::from(self.b) * t / (t + f64::from(self.c_k))).exp()
    }
}

/// Emissivity of the surface of a material for thermal radiation when the data does not say
/// (non-metallic natural surfaces, rock, soil and wood: 0.85 to 0.95, Incropera, Fundamentals of
/// Heat and Mass Transfer, table A.11).
pub const DEFAULT_EMISSIVITY: f32 = 0.9;

fn default_emissivity() -> f32 {
    DEFAULT_EMISSIVITY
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
    /// Latent heat of fusion in J/kg at the melting point. Required with `melts_to`.
    #[serde(default)]
    pub latent_heat_fusion_j_kg: Option<f32>,
    /// Latent heat of vaporization in J/kg at the boiling point. Required with `boils_to`.
    #[serde(default)]
    pub latent_heat_vaporization_j_kg: Option<f32>,
    /// The material this one becomes above its melting point (by name). A material without it
    /// does not melt in the simulation, whatever its melting point says.
    #[serde(default)]
    pub melts_to: Option<String>,
    /// The gas species this liquid becomes above its boiling point (by name in `gases.ron`).
    #[serde(default)]
    pub boils_to: Option<String>,
    /// Saturation vapour pressure of the liquid (the vapour condenses above it). Required with
    /// `boils_to`.
    #[serde(default)]
    pub vapour_pressure: Option<Magnus>,
    /// Emissivity of the surface for thermal radiation, in `(0, 1]`.
    #[serde(default = "default_emissivity")]
    pub emissivity: f32,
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
    /// Saturated hydraulic conductivity `K_s` in m/s (clean sand about 1e-4, clay 1e-9).
    pub hydraulic_conductivity_m_s: f32,
    /// Porosity `n` in `[0, 1)`: pore volume over bulk volume. The water a dry voxel can hold
    /// is `n * 0.001 m^3`.
    pub porosity: f32,
    /// Median grain diameter `d50` in metres, for the Shields parameter of sediment transport.
    pub grain_diameter_m: f32,
    /// Effective cohesion `c'` when fully saturated, in pascals (capillary cohesion lost).
    /// Must not exceed `cohesion_wet_pa`.
    pub cohesion_saturated_pa: f32,
    /// Critical shear stress `tau_c` in pascals below which flowing water does not detach the
    /// material from a bank face (the threshold of the excess-shear law `E = k_d (tau - tau_c)`
    /// with `k_d = 0.2 tau_c^-0.5` cm3/(N s), Hanson and Simon 2001). Cohesionless materials use
    /// their Shields stress `theta_c (rho_s - rho) g d`; cohesive ones the silt-clay relation of
    /// Julian and Torres (2006) `0.1 + 0.1779 SC + 0.0028 SC^2 - 2.34e-5 SC^3` (`SC` the percent
    /// of silt and clay). Strictly positive.
    pub critical_shear_stress_pa: f32,
}

/// Hydraulic properties of an intact solid.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hydraulic {
    /// Hydraulic conductivity of the intact material in m/s (0 = impermeable).
    pub hydraulic_conductivity_m_s: f32,
    /// Porosity in `[0, 1)`.
    pub porosity: f32,
}

/// Pattern of the discrete micro-texel variation drawn on the faces of a material.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DetailPattern {
    /// Flat colour.
    #[default]
    None,
    /// Two-tone grain with bright and dark flecks (hard minerals).
    Grain,
    /// Soft speckles with occasional dark specks (soil, sand).
    Speckle,
    /// Grain plus discrete horizontal strata on vertical faces (layered rock).
    Banded,
    /// Elongated soft variation (wood, organic matter).
    Streak,
}

impl DetailPattern {
    /// Index the shader switches on.
    pub fn gpu_index(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Grain => 1,
            Self::Speckle => 2,
            Self::Banded => 3,
            Self::Streak => 4,
        }
    }
}

/// Render-only 1 cm geometry a plant voxel is drawn with close to the camera (a 10 x 10 x 10
/// sub-grid generated procedurally from the voxel position; nothing is stored and the simulation
/// never reads it).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MicroShape {
    /// An ordinary solid 10 cm voxel.
    #[default]
    None,
    /// Thin 1 cm blades rising from the bottom of the voxel.
    Grass,
    /// A perforated cluster of 1 cm leaves.
    Leaves,
    /// Green 1 cm stems topped with small petal heads.
    Flower,
    /// A perforated leafy bush studded with 1 to 2 cm berries.
    Berries,
    /// Bristling evergreen conifer needle tufts around woody twigs.
    Needles,
    /// Arching pinnate fern fronds with paired side leaflets.
    Frond,
}

impl MicroShape {
    /// Index the shader switches on (0 = none).
    pub fn gpu_index(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Grass => 1,
            Self::Leaves => 2,
            Self::Flower => 3,
            Self::Berries => 4,
            Self::Needles => 5,
            Self::Frond => 6,
        }
    }
}

/// Default amplitude of the micro-texel variation.
pub const DEFAULT_DETAIL_CONTRAST: f32 = 0.12;
/// Default surface roughness.
pub const DEFAULT_DETAIL_ROUGHNESS: f32 = 0.85;

fn default_contrast() -> f32 {
    DEFAULT_DETAIL_CONTRAST
}

fn default_roughness() -> f32 {
    DEFAULT_DETAIL_ROUGHNESS
}

/// How the surface of a material looks up close. Purely visual: simulation never reads it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SurfaceDetail {
    /// Micro-texel pattern.
    #[serde(default)]
    pub pattern: DetailPattern,
    /// Amplitude of the 2.5 cm micro-texel variation, in `[0, 0.5]`.
    #[serde(default = "default_contrast")]
    pub contrast: f32,
    /// Microfacet roughness for specular and Fresnel response, in `[0.05, 1]`.
    #[serde(default = "default_roughness")]
    pub roughness: f32,
    /// Render-only 1 cm geometry close to the camera (plants).
    #[serde(default)]
    pub micro_shape: MicroShape,
    /// Photoscan texture set (name in `assets/data/texture_sets.ron`) that replaces the
    /// procedural pattern up close. The pattern is still used for the far terrain and as the
    /// fallback when the set's files are missing.
    #[serde(default)]
    pub texture_set: Option<String>,
}

impl Default for SurfaceDetail {
    fn default() -> Self {
        Self {
            pattern: DetailPattern::None,
            contrast: DEFAULT_DETAIL_CONTRAST,
            roughness: DEFAULT_DETAIL_ROUGHNESS,
            micro_shape: MicroShape::None,
            texture_set: None,
        }
    }
}

/// Optical properties of a transparent material (liquids) for red, green and blue light, per
/// metre of path. Render only: the simulation never reads them.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Optics {
    /// Absorption coefficient `a` in 1/m (red, green, blue).
    pub absorption_per_m: [f32; 3],
    /// Scattering coefficient `b` in 1/m (red, green, blue) of the clear material.
    pub scattering_per_m: [f32; 3],
    /// Share of the scattered light that goes backwards (`b_b / b`, 0 to 1).
    #[serde(default = "default_backscatter_ratio")]
    pub backscatter_ratio: f32,
    /// Absorption of suspended mineral sediment relative to its scattering, red, green, blue
    /// (`a_s / b_s`, 0 to 1): what makes a silty river brown rather than white.
    #[serde(default = "default_suspended_absorption_ratio")]
    pub suspended_absorption_ratio: [f32; 3],
}

fn default_backscatter_ratio() -> f32 {
    0.019
}

fn default_suspended_absorption_ratio() -> [f32; 3] {
    [0.01, 0.03, 0.08]
}

impl Optics {
    /// Checks that every coefficient is finite and non-negative and the ratios lie in `[0, 1]`.
    pub fn validate(&self) -> Result<(), ValidationKind> {
        let coefficients = self
            .absorption_per_m
            .iter()
            .chain(&self.scattering_per_m)
            .all(|v| v.is_finite() && *v >= 0.0);
        if !coefficients {
            return Err(ValidationKind::BadOptics(format!(
                "absorption_per_m {:?} and scattering_per_m {:?} must be finite and non-negative",
                self.absorption_per_m, self.scattering_per_m
            )));
        }
        let ratio_ok = |v: f32| (0.0..=1.0).contains(&v);
        if !ratio_ok(self.backscatter_ratio)
            || !self.suspended_absorption_ratio.iter().all(|&v| ratio_ok(v))
        {
            return Err(ValidationKind::BadOptics(
                "backscatter_ratio and suspended_absorption_ratio must be within [0, 1]".into(),
            ));
        }
        Ok(())
    }

    /// Beam attenuation `c = a + b` in 1/m (red, green, blue).
    pub fn attenuation_per_m(&self) -> [f32; 3] {
        std::array::from_fn(|i| self.absorption_per_m[i] + self.scattering_per_m[i])
    }
}

/// Electrical properties of a conductor (metals, carbon). Materials without them are
/// insulators: they carry no current in the micro-voxel compiler. Values are for the solid at
/// room temperature (no temperature coefficient of resistance yet).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ElectricalProps {
    /// Electrical resistivity in ohm metres at 293 K, strictly positive.
    pub resistivity_ohm_m: f32,
    /// Temperature in kelvin at which a conductor of this material fails open (melts or
    /// sublimes), strictly positive.
    pub melt_temp_k: f32,
    /// Visible light per watt of electrical power dissipated in the material once it glows
    /// white-hot, in lm/W (0 for everything that is not an incandescent filament; at most the
    /// 683 lm/W of an ideal 555 nm source).
    #[serde(default)]
    pub luminous_efficacy_lm_per_w: f32,
}

/// Luminous efficacy of an ideal 555 nm source in lm/W (the SI definition of the candela): no
/// material can turn electrical power into more light than this.
pub const MAX_LUMINOUS_EFFICACY_LM_PER_W: f32 = 683.0;

impl ElectricalProps {
    /// Checks that resistivity and failure temperature are positive and the efficacy lies in
    /// `[0, 683]` lm/W.
    pub fn validate(&self) -> Result<(), ValidationKind> {
        let positive = |v: f32| v.is_finite() && v > 0.0;
        if !positive(self.resistivity_ohm_m) {
            return Err(ValidationKind::BadElectrical(format!(
                "resistivity_ohm_m must be positive, got {}",
                self.resistivity_ohm_m
            )));
        }
        if !positive(self.melt_temp_k) {
            return Err(ValidationKind::BadElectrical(format!(
                "melt_temp_k must be positive, got {}",
                self.melt_temp_k
            )));
        }
        if !(0.0..=MAX_LUMINOUS_EFFICACY_LM_PER_W).contains(&self.luminous_efficacy_lm_per_w) {
            return Err(ValidationKind::BadElectrical(format!(
                "luminous_efficacy_lm_per_w must be within [0, {MAX_LUMINOUS_EFFICACY_LM_PER_W}], got {}",
                self.luminous_efficacy_lm_per_w
            )));
        }
        Ok(())
    }
}

/// What roasting makes of a food. The mass that is missing afterwards left as steam.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Roasting {
    /// Name of the roasted food.
    pub into: String,
    /// Mass of it per mass of the raw food, 0 to 1.
    pub mass_yield: f32,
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
    /// Hydraulic properties of an intact solid. Required if and only if the phase is solid
    /// (granular materials carry theirs in `granular`).
    #[serde(default)]
    pub hydraulic: Option<Hydraulic>,
    /// Composition as (element or compound name, mass fraction); fractions sum to 1.
    pub composition: Vec<(String, f32)>,
    /// Chemical elements of the material as (symbol, mass fraction), an ultimate analysis, for
    /// the element ledger of reactions. Only materials that take part in reactions need it; the
    /// rest of the mass (up to 1) is mineral matter that stays behind (ash). Fractions sum to at
    /// most 1.
    #[serde(default)]
    pub elements: Vec<(String, f32)>,
    /// Free-form tags such as `ore` or `soil`.
    #[serde(default)]
    pub tags: Vec<String>,
    /// Metabolisable energy when eaten, in J per kg of the material as it lies in the world
    /// (water and all). A material that has it is food: it must have `elements` that the
    /// respiration rule of `reactions.ron` accepts (checked when the reactions load, because
    /// the rule is data too), and the energy must be consistent with the oxygen that burning
    /// its elements takes. `None` for everything that cannot be eaten.
    #[serde(default)]
    pub food_energy_j_kg: Option<f32>,
    /// What roasting over a fire makes of this food (`None`: it cannot be roasted).
    #[serde(default)]
    pub roasts_to: Option<Roasting>,
    /// Temperature at which this food is eaten, K, if it is served warm (`None`: as warm as the
    /// body, so that eating it changes no body heat).
    #[serde(default)]
    pub served_k: Option<f32>,
    /// Close-up surface look (render only). Defaults to flat colour with rough shading.
    #[serde(default)]
    pub detail: SurfaceDetail,
    /// When true, top-down surface hydrology ignores this material as terrain ground (e.g.
    /// tree canopies, foliage, bushes) so rain and 2D ground height pass through to the soil
    /// beneath without creating fake cave overhangs.
    #[serde(default)]
    pub canopy_permeable: bool,
    /// Absorption and scattering of light in a transparent material (render only; liquids).
    #[serde(default)]
    pub optics: Option<Optics>,
    /// Electrical properties of a conductor (`None`: an insulator). Solids only.
    #[serde(default)]
    pub electrical: Option<ElectricalProps>,
}

const COMPOSITION_TOLERANCE: f32 = 0.01;

fn is_snake_case(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        && !s.starts_with(|c: char| c.is_ascii_digit())
}

/// Checks a conductivity / porosity pair.
fn check_hydraulic(conductivity_m_s: f32, porosity: f32) -> Result<(), ValidationKind> {
    if !(conductivity_m_s.is_finite() && conductivity_m_s >= 0.0) {
        return Err(ValidationKind::BadHydraulic(format!(
            "hydraulic_conductivity_m_s must be non-negative, got {conductivity_m_s}"
        )));
    }
    if !(porosity.is_finite() && (0.0..1.0).contains(&porosity)) {
        return Err(ValidationKind::BadHydraulic(format!(
            "porosity must be within [0, 1), got {porosity}"
        )));
    }
    Ok(())
}

impl Material {
    /// Saturated hydraulic conductivity in m/s of a solid or granular material (`None` for
    /// liquids and gases).
    pub fn hydraulic_conductivity_m_s(&self) -> Option<f32> {
        match (&self.granular, &self.hydraulic) {
            (Some(g), _) => Some(g.hydraulic_conductivity_m_s),
            (None, Some(h)) => Some(h.hydraulic_conductivity_m_s),
            _ => None,
        }
    }

    /// Porosity of a solid or granular material (`None` for liquids and gases).
    pub fn porosity(&self) -> Option<f32> {
        match (&self.granular, &self.hydraulic) {
            (Some(g), _) => Some(g.porosity),
            (None, Some(h)) => Some(h.porosity),
            _ => None,
        }
    }

    /// Checks all physical and structural constraints.
    pub fn validate(&self) -> Result<(), ValidationKind> {
        use ValidationKind as V;
        if !is_snake_case(&self.name) {
            return Err(V::BadName);
        }
        if !(self.density_kg_m3.is_finite() && self.density_kg_m3 > 0.0) {
            return Err(V::NonPositiveDensity(self.density_kg_m3));
        }
        let d = &self.detail;
        if !(0.0..=0.5).contains(&d.contrast) {
            return Err(V::BadDetail(format!(
                "contrast must be within [0, 0.5], got {}",
                d.contrast
            )));
        }
        if !(0.05..=1.0).contains(&d.roughness) {
            return Err(V::BadDetail(format!(
                "roughness must be within [0.05, 1], got {}",
                d.roughness
            )));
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

        for (label, v) in [
            ("latent_heat_fusion_j_kg", t.latent_heat_fusion_j_kg),
            (
                "latent_heat_vaporization_j_kg",
                t.latent_heat_vaporization_j_kg,
            ),
        ] {
            if let Some(v) = v
                && !(v.is_finite() && v > 0.0)
            {
                return Err(V::BadThermal(format!("{label} must be positive, got {v}")));
            }
        }
        if !(t.emissivity > 0.0 && t.emissivity <= 1.0) {
            return Err(V::BadThermal(format!(
                "emissivity must be within (0, 1], got {}",
                t.emissivity
            )));
        }
        if t.melts_to.is_some()
            && (t.melting_point_k.is_none() || t.latent_heat_fusion_j_kg.is_none())
        {
            return Err(V::BadThermal(
                "melts_to needs melting_point_k and latent_heat_fusion_j_kg".into(),
            ));
        }
        if t.boils_to.is_some() {
            let magnus_ok = t
                .vapour_pressure
                .is_some_and(|m| m.a_pa > 0.0 && m.b > 0.0 && m.c_k > 0.0);
            if t.boiling_point_k.is_none() || t.latent_heat_vaporization_j_kg.is_none() {
                return Err(V::BadThermal(
                    "boils_to needs boiling_point_k and latent_heat_vaporization_j_kg".into(),
                ));
            }
            if !magnus_ok {
                return Err(V::BadThermal(
                    "boils_to needs a vapour_pressure with positive a_pa, b and c_k".into(),
                ));
            }
            if self.phase != Phase::Liquid {
                return Err(V::BadThermal("boils_to is for liquids".into()));
            }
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
                check_hydraulic(g.hydraulic_conductivity_m_s, g.porosity)?;
                if !(g.grain_diameter_m.is_finite() && g.grain_diameter_m > 0.0) {
                    return Err(V::BadGranular(format!(
                        "grain_diameter_m must be positive, got {}",
                        g.grain_diameter_m
                    )));
                }
                if !(g.critical_shear_stress_pa.is_finite() && g.critical_shear_stress_pa > 0.0) {
                    return Err(V::BadGranular(format!(
                        "critical_shear_stress_pa must be positive, got {}",
                        g.critical_shear_stress_pa
                    )));
                }
                if !(cohesion_ok(g.cohesion_saturated_pa)
                    && g.cohesion_saturated_pa <= g.cohesion_wet_pa)
                {
                    return Err(V::BadGranular(format!(
                        "cohesion_saturated_pa must be within [0, cohesion_wet_pa], got {}",
                        g.cohesion_saturated_pa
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
        let element_sum: f32 = self.elements.iter().map(|(_, f)| f).sum();
        if let Some((e, f)) = self.elements.iter().find(|(e, f)| {
            crate::gas::atomic_mass_g_mol(e).is_none() || !(f.is_finite() && *f > 0.0 && *f <= 1.0)
        }) {
            return Err(V::BadElements(format!("`{e}` with fraction {f}")));
        }
        if element_sum > 1.0 + COMPOSITION_TOLERANCE {
            return Err(V::BadElements(format!("fractions sum to {element_sum}")));
        }
        if let Some(e) = self.food_energy_j_kg
            && !(e.is_finite() && e > 0.0)
        {
            return Err(V::BadFood(format!(
                "food_energy_j_kg must be positive, got {e}"
            )));
        }
        if self.food_energy_j_kg.is_some() && self.elements.is_empty() {
            return Err(V::BadFood(
                "food needs `elements` (the respiration reaction burns them)".into(),
            ));
        }
        if let Some(r) = &self.roasts_to
            && !(r.mass_yield > 0.0 && r.mass_yield <= 1.0 && self.food_energy_j_kg.is_some())
        {
            return Err(V::BadFood(
                "only food can roast, to a mass yield above 0 and up to 1".into(),
            ));
        }
        if let Some(t) = self.served_k
            && !((310.0..=350.0).contains(&t) && self.food_energy_j_kg.is_some())
        {
            return Err(V::BadFood(format!(
                "only food is served, warmer than the body and not scalding (310 to 350 K), got {t}"
            )));
        }
        match (&self.hydraulic, self.phase == Phase::Solid) {
            (None, true) => return Err(V::MissingHydraulic),
            (Some(_), false) => return Err(V::UnexpectedHydraulic),
            (Some(h), true) => check_hydraulic(h.hydraulic_conductivity_m_s, h.porosity)?,
            (None, false) => {}
        }
        if let Some(o) = &self.optics {
            if self.phase != Phase::Liquid {
                return Err(V::BadOptics("optics are for liquids".into()));
            }
            o.validate()?;
        }
        if let Some(e) = &self.electrical {
            if self.phase != Phase::Solid {
                return Err(V::BadElectrical(
                    "electrical properties are for solids".into(),
                ));
            }
            e.validate()?;
        }
        Ok(())
    }
}
