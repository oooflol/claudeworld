//! Worldgen data files (`assets/data/worldgen/*.ron`): schemas, loading and validation.
//!
//! Every constant of the generator that is not structural lives here. Materials are referred to
//! by name and checked against the [`MaterialRegistry`] at load time; the generators resolve
//! the names to ids once at construction.

use crate::error::WorldgenError;
use cw_data::MaterialRegistry;
use serde::Deserialize;
use std::path::{Path, PathBuf};

/// Directory with the worldgen data files inside the workspace `assets/` directory.
pub fn worldgen_dir() -> PathBuf {
    cw_data::assets_dir().join("data").join("worldgen")
}

/// A closed range `(min, max)`.
pub type Range = (f32, f32);

/// All worldgen data, loaded and validated.
#[derive(Clone, Debug, PartialEq)]
pub struct WorldgenData {
    /// Relief and static climate (`terrain.ron`).
    pub terrain: TerrainData,
    /// Erosion, rivers and lakes (`hydrology.ron`).
    pub hydrology: HydrologyData,
    /// Biomes and surface materials (`biomes.ron`).
    pub biomes: BiomesData,
    /// Rock provinces, strata and caves (`geology.ron`).
    pub geology: GeologyData,
    /// Ore bodies (`ores.ron`).
    pub ores: OresData,
}

impl WorldgenData {
    /// Loads and validates the five data files from `dir`.
    pub fn load_dir(dir: &Path, registry: &MaterialRegistry) -> Result<Self, WorldgenError> {
        let data = Self {
            terrain: read(dir, "terrain.ron")?,
            hydrology: read(dir, "hydrology.ron")?,
            biomes: read(dir, "biomes.ron")?,
            geology: read(dir, "geology.ron")?,
            ores: read(dir, "ores.ron")?,
        };
        data.validate(registry)?;
        Ok(data)
    }

    /// Loads the bundled data from the workspace `assets/` directory.
    pub fn load_bundled(registry: &MaterialRegistry) -> Result<Self, WorldgenError> {
        Self::load_dir(&worldgen_dir(), registry)
    }

    /// Checks ranges, cross references and that every named material exists in `registry`.
    pub fn validate(&self, registry: &MaterialRegistry) -> Result<(), WorldgenError> {
        self.terrain.validate()?;
        self.hydrology.validate(registry)?;
        self.biomes.validate(registry)?;
        self.geology.validate(registry)?;
        self.ores.validate(registry)
    }
}

fn read<T: for<'de> Deserialize<'de>>(dir: &Path, name: &str) -> Result<T, WorldgenError> {
    let path = dir.join(name);
    let text = std::fs::read_to_string(&path).map_err(|source| WorldgenError::Io {
        path: path.clone(),
        source,
    })?;
    ron::from_str(&text).map_err(|source| WorldgenError::Parse {
        path,
        source: Box::new(source),
    })
}

fn invalid(file: &'static str, message: impl Into<String>) -> WorldgenError {
    WorldgenError::InvalidData {
        file,
        message: message.into(),
    }
}

fn check_material(
    file: &'static str,
    registry: &MaterialRegistry,
    name: &str,
) -> Result<(), WorldgenError> {
    if registry.id_of(name).is_some() {
        Ok(())
    } else {
        Err(WorldgenError::UnknownMaterial {
            file,
            name: name.to_owned(),
        })
    }
}

fn check_range(file: &'static str, what: &str, r: Range) -> Result<(), WorldgenError> {
    if r.0.is_finite() && r.1.is_finite() && r.0 <= r.1 {
        Ok(())
    } else {
        Err(invalid(
            file,
            format!("{what}: range {r:?} is not min <= max"),
        ))
    }
}

fn check_positive(file: &'static str, what: &str, v: f32) -> Result<(), WorldgenError> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(invalid(file, format!("{what} must be positive, got {v}")))
    }
}

// ---------------------------------------------------------------------------------------------
// terrain.ron

/// `terrain.ron`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerrainData {
    /// Base relief noise.
    pub relief: ReliefData,
    /// Static climate model.
    pub climate: ClimateData,
}

/// Base relief parameters (metres, 1/m).
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReliefData {
    /// Domain warp amplitude.
    pub warp_amplitude_m: f32,
    /// Domain warp frequency.
    pub warp_frequency_per_m: f32,
    /// Coast position as a fraction of the half-size from the edge.
    pub coast_inset: f32,
    /// Amplitude of the coast perturbation (fraction of half-size).
    pub coast_noise_amplitude: f32,
    /// Frequency of the coast perturbation.
    pub coast_noise_frequency_per_m: f32,
    /// Width of the land/sea transition (fraction of half-size).
    pub coast_width: f32,
    /// Depth of the flat sea floor below sea level.
    pub sea_floor_depth_m: f32,
    /// Height of the continental lowlands above sea level.
    pub lowland_height_m: f32,
    /// Hill noise amplitude.
    pub hills_amplitude_m: f32,
    /// Hill noise frequency.
    pub hills_frequency_per_m: f32,
    /// Hill noise octaves.
    pub hills_octaves: i32,
    /// Mountain mask noise frequency.
    pub mountain_mask_frequency_per_m: f32,
    /// Mask noise value above which mountains grow.
    pub mountain_mask_threshold: f32,
    /// Width of the mask transition (noise units).
    pub mountain_mask_width: f32,
    /// Ridged noise frequency.
    pub ridge_frequency_per_m: f32,
    /// Ridged noise octaves.
    pub ridge_octaves: i32,
    /// Mountain height on top of the lowlands.
    pub mountain_height_m: f32,
    /// Height above sea level the highest peak is rescaled to after erosion.
    pub peak_height_m: f32,
}

/// Static climate parameters.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClimateData {
    /// Sea-level annual mean temperature at the south (max z) edge.
    pub sea_level_temperature_south_k: f32,
    /// Sea-level annual mean temperature at the north (z = 0) edge.
    pub sea_level_temperature_north_k: f32,
    /// Temperature drop per metre of elevation.
    pub lapse_rate_k_per_m: f32,
    /// Wind direction in degrees from +x towards +z.
    pub wind_angle_deg: f32,
    /// Moisture content of sea-surface air (mm/yr of potential rain) at the reference temperature.
    pub ocean_moisture_mm: f32,
    /// Reference temperature of `ocean_moisture_mm`.
    pub reference_temperature_k: f32,
    /// Fractional change of the sea-surface moisture content per kelvin.
    pub saturation_gain_per_k: f32,
    /// Fraction of a parcel's moisture lost per metre of ascent over terrain.
    pub orographic_loss_per_m: f32,
    /// Amplitude of the large-scale temperature texture in kelvin.
    pub temperature_noise_k: f32,
    /// Amplitude of the precipitation texture as a fraction of the local value.
    pub precipitation_noise_fraction: f32,
    /// Frequency of the climate texture noise.
    pub noise_frequency_per_m: f32,
    /// Moisture fraction drizzling out per kilometre.
    pub drizzle_per_km: f32,
    /// Moisture fraction recovered per kilometre over water.
    pub evaporation_per_km: f32,
}

impl TerrainData {
    fn validate(&self) -> Result<(), WorldgenError> {
        const F: &str = "terrain.ron";
        let r = &self.relief;
        for (what, v) in [
            ("warp_frequency_per_m", r.warp_frequency_per_m),
            ("coast_noise_frequency_per_m", r.coast_noise_frequency_per_m),
            ("coast_width", r.coast_width),
            ("hills_frequency_per_m", r.hills_frequency_per_m),
            (
                "mountain_mask_frequency_per_m",
                r.mountain_mask_frequency_per_m,
            ),
            ("mountain_mask_width", r.mountain_mask_width),
            ("ridge_frequency_per_m", r.ridge_frequency_per_m),
            ("sea_floor_depth_m", r.sea_floor_depth_m),
            ("lowland_height_m", r.lowland_height_m),
            ("peak_height_m", r.peak_height_m),
        ] {
            check_positive(F, what, v)?;
        }
        for (what, v) in [
            ("hills_octaves", r.hills_octaves),
            ("ridge_octaves", r.ridge_octaves),
        ] {
            if !(1..=10).contains(&v) {
                return Err(invalid(F, format!("{what} must be within 1..=10")));
            }
        }
        let c = &self.climate;
        for (what, v) in [
            ("ocean_moisture_mm", c.ocean_moisture_mm),
            ("reference_temperature_k", c.reference_temperature_k),
            ("saturation_gain_per_k", c.saturation_gain_per_k),
            ("noise_frequency_per_m", c.noise_frequency_per_m),
            (
                "sea_level_temperature_south_k",
                c.sea_level_temperature_south_k,
            ),
            (
                "sea_level_temperature_north_k",
                c.sea_level_temperature_north_k,
            ),
        ] {
            check_positive(F, what, v)?;
        }
        for (what, v) in [
            ("orographic_loss_per_m", c.orographic_loss_per_m),
            (
                "precipitation_noise_fraction",
                c.precipitation_noise_fraction,
            ),
            ("drizzle_per_km", c.drizzle_per_km),
            ("evaporation_per_km", c.evaporation_per_km),
        ] {
            if !(0.0..=1.0).contains(&v) {
                return Err(invalid(F, format!("{what} must be within [0, 1]")));
            }
        }
        if c.wind_angle_deg.abs() >= 45.0 {
            return Err(invalid(F, "wind_angle_deg must be within (-45, 45)"));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// hydrology.ron

/// `hydrology.ron`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HydrologyData {
    /// Name of the liquid water material.
    pub water_material: String,
    /// Pre-aging erosion model.
    pub erosion: ErosionData,
    /// Fraction of precipitation that runs off.
    pub runoff_fraction: f32,
    /// Model scale factor applied to all discharges (see `hydrology.ron`).
    pub discharge_scale: f32,
    /// River channel geometry.
    pub rivers: RiversData,
    /// Lake retention rules.
    pub lakes: LakesData,
    /// Cap on the alluvium thickness handed to the chunk generator.
    pub max_alluvium_m: f32,
}

/// Stream-power erosion with deposition and hillslope diffusion.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ErosionData {
    /// Number of time steps.
    pub steps: u32,
    /// Years per step.
    pub dt_years: f32,
    /// Uplift rate at the highest initial terrain.
    pub uplift_m_per_year: f32,
    /// Uplift at sea level as a fraction of the maximum.
    pub uplift_floor_fraction: f32,
    /// Stream-power coefficient K.
    pub stream_power_k_per_year: f32,
    /// Drainage-area exponent m (slope exponent is 1).
    pub area_exponent: f32,
    /// Transport capacity coefficient as a multiple of K.
    pub transport_capacity_ratio: f32,
    /// Fraction of over-capacity sediment deposited per step.
    pub deposition_fraction: f32,
    /// Deposition cannot raise a cell by more than this per step; the rest travels on.
    pub max_deposit_m_per_step: f32,
    /// Hillslope diffusivity.
    pub hillslope_diffusivity_m2_per_year: f32,
    /// Slope (rise/run) above which thermal creep acts.
    pub talus_slope: f32,
    /// Fraction of the excess height difference moved per substep.
    pub talus_rate: f32,
    /// Hillslope iterations per time step.
    pub hillslope_substeps: u32,
}

/// River geometry from hydraulic scaling laws.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RiversData {
    /// Smallest bankfull discharge that forms a river (m^3/s).
    pub min_discharge_m3_s: f32,
    /// Width coefficient a in `w = a Q^b`.
    pub width_coefficient: f32,
    /// Width exponent b.
    pub width_exponent: f32,
    /// Depth coefficient c in `d = c Q^e`.
    pub depth_coefficient: f32,
    /// Depth exponent e.
    pub depth_exponent: f32,
    /// Narrowest channel.
    pub min_width_m: f32,
    /// Widest channel.
    pub max_width_m: f32,
    /// Bank height above the water as a fraction of depth.
    pub freeboard_fraction: f32,
}

/// Which depressions stay lakes.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LakesData {
    /// Minimum depth to keep a lake.
    pub min_depth_m: f32,
    /// Minimum area (cells) to keep a lake.
    pub min_area_cells: u32,
    /// Fraction of through-flowing sediment trapped per lake cell.
    pub sediment_trap_fraction: f32,
}

impl HydrologyData {
    fn validate(&self, registry: &MaterialRegistry) -> Result<(), WorldgenError> {
        const F: &str = "hydrology.ron";
        check_material(F, registry, &self.water_material)?;
        let e = &self.erosion;
        for (what, v) in [
            ("dt_years", e.dt_years),
            ("uplift_m_per_year", e.uplift_m_per_year),
            ("stream_power_k_per_year", e.stream_power_k_per_year),
            ("transport_capacity_ratio", e.transport_capacity_ratio),
            ("talus_slope", e.talus_slope),
            ("max_deposit_m_per_step", e.max_deposit_m_per_step),
            ("runoff_fraction", self.runoff_fraction),
            ("discharge_scale", self.discharge_scale),
            ("max_alluvium_m", self.max_alluvium_m),
        ] {
            check_positive(F, what, v)?;
        }
        if !(0.0..1.0).contains(&e.area_exponent) || e.area_exponent == 0.0 {
            return Err(invalid(F, "area_exponent must be within (0, 1)"));
        }
        for (what, v) in [
            ("uplift_floor_fraction", e.uplift_floor_fraction),
            ("deposition_fraction", e.deposition_fraction),
            ("talus_rate", e.talus_rate),
            ("sediment_trap_fraction", self.lakes.sediment_trap_fraction),
            ("runoff_fraction", self.runoff_fraction),
            ("freeboard_fraction", self.rivers.freeboard_fraction),
        ] {
            if !(0.0..=1.0).contains(&v) {
                return Err(invalid(F, format!("{what} must be within [0, 1]")));
            }
        }
        if e.talus_rate > 0.24 || e.hillslope_substeps == 0 {
            return Err(invalid(
                F,
                "talus_rate must be <= 0.24 (stability) and hillslope_substeps >= 1",
            ));
        }
        let r = &self.rivers;
        for (what, v) in [
            ("min_discharge_m3_s", r.min_discharge_m3_s),
            ("width_coefficient", r.width_coefficient),
            ("width_exponent", r.width_exponent),
            ("depth_coefficient", r.depth_coefficient),
            ("depth_exponent", r.depth_exponent),
            ("min_width_m", r.min_width_m),
            ("max_width_m", r.max_width_m),
        ] {
            check_positive(F, what, v)?;
        }
        if r.min_width_m > r.max_width_m {
            return Err(invalid(F, "min_width_m exceeds max_width_m"));
        }
        check_positive(F, "lakes.min_depth_m", self.lakes.min_depth_m)
    }
}

// ---------------------------------------------------------------------------------------------
// biomes.ron

/// `biomes.ron`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BiomesData {
    /// Material of snow cover.
    pub snow_material: String,
    /// Beds under water.
    pub beds: BedsData,
    /// Grain size of alluvium by slope.
    pub alluvium: AlluviumData,
    /// Biomes in priority order.
    pub biomes: Vec<BiomeData>,
    /// Patches of a different surface layer inside a biome (wet hollows, steep ground).
    #[serde(default)]
    pub soil_patches: SoilPatchesData,
    /// Stability limit applied to every generated soil column.
    #[serde(default)]
    pub stability: StabilityData,
    /// Regolith mantle: a minimum soil cover on gentle slopes.
    #[serde(default)]
    pub regolith: RegolithData,
}

/// The regolith mantle. Weathered rock and soil blanket every slope gentler than `max_slope`, so
/// bedrock strata outcrop only on steep faces, cliffs and channel cuts instead of striping gentle
/// hills. The mantle is a *floor* under the biome's own soil: a column keeps at least
/// `thickness` metres of the biome's soil layers (never more than the biome's full soil depth),
/// fading to nothing between `max_slope - transition` and `max_slope`. The thickness shrinks with
/// the slope and grows in hollows (positive plan curvature) and shrinks on ridges. Near chunks and
/// the far surface map both read it through the same column function, so they agree.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RegolithData {
    /// Slope (rise over run; 0.70 is about 35 degrees) at which the mantle has faded out.
    pub max_slope: f32,
    /// Width of the fade in slope units, below `max_slope`.
    pub transition: f32,
    /// Mantle thickness on flat ground, metres.
    pub flat_thickness_m: f32,
    /// Mantle thickness at `max_slope`, metres.
    pub steep_thickness_m: f32,
    /// Relative thickness gain per unit of plan curvature (mean neighbour rise per metre; positive
    /// in hollows, negative on ridges). The factor is limited to 0.5 .. 1.5.
    pub curvature_gain: f32,
}

impl Default for RegolithData {
    fn default() -> Self {
        Self {
            max_slope: 0.70,
            transition: 0.15,
            flat_thickness_m: 0.8,
            steep_thickness_m: 0.3,
            curvature_gain: 3.0,
        }
    }
}

/// Stability of generated soils. The soil of a column is thinned (or removed, exposing rock)
/// until the dry infinite-slope factor of safety of every layer boundary reaches
/// `min_factor_of_safety`:
///
/// ```text
/// FS = c / (gamma z sin(beta) cos(beta)) + tan(phi) / tan(beta)
/// ```
///
/// with the layer's dry cohesion `c` and angle of repose `phi`, the unit weight `gamma` of the
/// soil above the plane (density times g), the vertical depth `z` of the plane and the local
/// surface slope angle `beta` (Lambe and Whitman, *Soil Mechanics*, infinite slope without
/// seepage); see `docs/milestones/M4.md` (Task E).
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StabilityData {
    /// Smallest allowed dry factor of safety against shallow sliding.
    pub min_factor_of_safety: f32,
}

impl Default for StabilityData {
    fn default() -> Self {
        Self {
            min_factor_of_safety: 1.2,
        }
    }
}

/// Soil patches: where the first matching patch applies, its `surface` replaces the biome's.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SoilPatchesData {
    /// Frequency of the patch noise (patch size is about 1 / frequency).
    pub frequency_per_m: f32,
    /// Biomes that keep their own surface (beach sand, bare rock, ice).
    pub except_biomes: Vec<String>,
    /// The patches in priority order.
    pub patches: Vec<SoilPatchData>,
}

impl Default for SoilPatchesData {
    fn default() -> Self {
        Self {
            frequency_per_m: 0.05,
            except_biomes: Vec::new(),
            patches: Vec::new(),
        }
    }
}

/// Conditions of a soil patch; every present range must contain the column's value.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PatchConditions {
    /// Slope range (rise/run).
    pub slope: Option<Range>,
    /// Moisture index range: ln(discharge in m3/s) - ln(max(slope, 0.01)), high in hollows and
    /// valley bottoms.
    pub moisture: Option<Range>,
    /// Range of the patch noise (-1 to 1), which makes the patches irregular.
    pub noise: Option<Range>,
}

impl PatchConditions {
    /// Whether all present ranges contain the given values.
    pub fn matches(&self, slope: f32, moisture: f32, noise: f32) -> bool {
        let ok = |r: &Option<Range>, v: f32| r.is_none_or(|(lo, hi)| v >= lo && v <= hi);
        ok(&self.slope, slope) && ok(&self.moisture, moisture) && ok(&self.noise, noise)
    }
}

/// One soil patch.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SoilPatchData {
    /// Snake_case name.
    pub name: String,
    /// When the patch applies.
    pub conditions: PatchConditions,
    /// Soil layers top-down as `(material, depth m)`; empty = bare rock.
    pub surface: Vec<(String, f32)>,
    /// Slope at which this soil has thinned to nothing.
    pub max_soil_slope: f32,
}

/// Materials under standing and flowing water, as `(material, depth m)` layers top-down.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BedsData {
    /// River beds.
    pub river: Vec<(String, f32)>,
    /// Lake beds.
    pub lake: Vec<(String, f32)>,
    /// Sea floor in shallow water.
    pub ocean_shallow: Vec<(String, f32)>,
    /// Sea floor in deep water.
    pub ocean_deep: Vec<(String, f32)>,
    /// Water depth separating shallow from deep.
    pub ocean_deep_below_m: f32,
}

/// Alluvium material selection.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AlluviumData {
    /// Thinner deposits are ignored.
    pub min_depth_m: f32,
    /// `(min_slope, material)` sorted by descending slope.
    pub by_slope: Vec<(f32, String)>,
}

/// Conditions for a biome; every present range must contain the cell's value.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BiomeConditions {
    /// Annual mean temperature range.
    pub temperature_k: Option<Range>,
    /// Annual precipitation range.
    pub precipitation_mm: Option<Range>,
    /// Elevation above sea level range.
    pub elevation_m: Option<Range>,
    /// Slope range (rise/run).
    pub slope: Option<Range>,
    /// Topographic wetness index range.
    pub wetness: Option<Range>,
}

impl BiomeConditions {
    /// Whether all present ranges contain the given values.
    pub fn matches(
        &self,
        temperature_k: f32,
        precip_mm: f32,
        elev_m: f32,
        slope: f32,
        wetness: f32,
    ) -> bool {
        let ok = |r: &Option<Range>, v: f32| r.is_none_or(|(lo, hi)| v >= lo && v <= hi);
        ok(&self.temperature_k, temperature_k)
            && ok(&self.precipitation_mm, precip_mm)
            && ok(&self.elevation_m, elev_m)
            && ok(&self.slope, slope)
            && ok(&self.wetness, wetness)
    }
}

/// Berry bushes on the ground of a biome (M6 task D, decision 2: the food before plants grow in
/// M7; the bushes are finite, nothing regrows them). A bush is a small clump of a food material
/// standing on the ground: the ground is cut into square cells of `cell_voxels` voxels, a
/// fraction `cover` of the cells holds a bush, and a bush fills each of its columns with
/// probability `fill`, one voxel high or, with probability `tall`, two. The choice is a hash of
/// the seed and the position, so every chunk agrees on it.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BushData {
    /// The food material of the bush (by name).
    pub material: String,
    /// Fraction of the cells that hold a bush.
    pub cover: f32,
    /// Side of a cell in voxels.
    pub cell_voxels: u8,
    /// Probability that a column of a bush's cell is filled.
    pub fill: f32,
    /// Probability that a filled column is two voxels high instead of one.
    pub tall: f32,
    /// Steepest plan slope (rise/run) a bush stands on.
    pub max_slope: f32,
}

/// Trees on the ground of a forest biome. The ground is cut into square cells of `cell_voxels`
/// voxels; a fraction `cover` of the cells holds one tree, at a hashed position in the cell. The
/// species is drawn from the weighted `species` list (names from `plants.ron`, which holds the
/// morphology) and the tree's growth stage uniformly from `min_growth_t..=max_growth_t`. Every
/// choice is a hash of the seed and the cell, so every chunk agrees on it (trees and crowns
/// cross chunk borders seamlessly).
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TreeData {
    /// Species by name with their relative weights (each weight above zero).
    pub species: Vec<(String, f32)>,
    /// Fraction of the cells that hold a tree.
    pub cover: f32,
    /// Side of a cell in voxels.
    pub cell_voxels: i32,
    /// Smallest growth stage (0..=1 of the mature plant) of a tree.
    pub min_growth_t: f32,
    /// Largest growth stage of a tree.
    pub max_growth_t: f32,
    /// Steepest plan slope (rise/run) a tree stands on.
    pub max_slope: f32,
}

/// Low herbaceous ground cover (grass, wildflowers, ferns) carpeted on the ground of a biome in
/// organic noise patches. Placed on dry, snow-free soil where no berry bush stands.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroundCoverData {
    /// Primary ground-cover material (by name), e.g. `"grass"` or `"fern_frond"`.
    pub primary_material: String,
    /// Probability that a column inside a primary clump patch is filled (`0..=1`).
    pub cover: f32,
    /// Probability that a filled primary column is two voxels tall instead of one (`0..=1`).
    pub tall: f32,
    /// Optional accent material (e.g. `"wildflower"` or `"fern_frond"`) in smaller patches.
    #[serde(default)]
    pub accent_material: Option<String>,
    /// Probability that a column inside an accent patch is filled (`0..=1`).
    #[serde(default)]
    pub accent_cover: f32,
    /// Steepest plan slope (rise/run) ground cover grows on.
    pub max_slope: f32,
}

/// One biome.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BiomeData {
    /// Snake_case name.
    pub name: String,
    /// Colour on the review maps.
    pub color_srgb: (u8, u8, u8),
    /// When this biome applies.
    #[serde(default)]
    pub conditions: BiomeConditions,
    /// Soil layers top-down as `(material, depth m)`.
    pub surface: Vec<(String, f32)>,
    /// Slope at which the soil has thinned to nothing.
    pub max_soil_slope: f32,
    /// Snow covers the ground below this temperature.
    #[serde(default)]
    pub snow_below_temp_k: Option<f32>,
    /// Snow depth at the snow-line margin of 5 K below the threshold.
    #[serde(default)]
    pub snow_depth_m: f32,
    /// Berry bushes on this biome's ground, if any.
    #[serde(default)]
    pub berry_bushes: Option<BushData>,
    /// Herbaceous ground cover (grass, wildflowers, ferns) on this biome's ground, if any.
    #[serde(default)]
    pub ground_cover: Option<GroundCoverData>,
    /// Trees on this biome's ground, if any.
    #[serde(default)]
    pub trees: Option<TreeData>,
}

impl BiomesData {
    fn validate(&self, registry: &MaterialRegistry) -> Result<(), WorldgenError> {
        const F: &str = "biomes.ron";
        check_material(F, registry, &self.snow_material)?;
        if !(self.stability.min_factor_of_safety >= 1.0
            && self.stability.min_factor_of_safety.is_finite())
        {
            return Err(invalid(F, "stability.min_factor_of_safety must be >= 1"));
        }
        for b in &self.biomes {
            if let Some(t) = &b.trees {
                let ok = t.cover.is_finite()
                    && t.cover > 0.0
                    && t.cover <= 1.0
                    && t.cell_voxels >= 4
                    && !t.species.is_empty()
                    && t.species.iter().all(|(_, w)| w.is_finite() && *w > 0.0)
                    && t.min_growth_t.is_finite()
                    && t.min_growth_t >= 0.1
                    && t.max_growth_t >= t.min_growth_t
                    && t.max_growth_t <= 1.0
                    && t.max_slope.is_finite()
                    && t.max_slope > 0.0;
                if !ok {
                    return Err(invalid(
                        F,
                        format!(
                            "{}: tree species, cover, cell, growth range or slope out of range",
                            b.name
                        ),
                    ));
                }
            }
            if let Some(bush) = &b.berry_bushes {
                check_material(F, registry, &bush.material)?;
                let unit = |v: f32| v.is_finite() && (0.0..=1.0).contains(&v);
                if !(unit(bush.cover) && unit(bush.fill) && unit(bush.tall)) {
                    return Err(invalid(
                        F,
                        format!(
                            "{}: bush cover, fill and tall must be within [0, 1]",
                            b.name
                        ),
                    ));
                }
                if bush.cell_voxels == 0 || !(bush.max_slope.is_finite() && bush.max_slope > 0.0) {
                    return Err(invalid(
                        F,
                        format!(
                            "{}: bush cell_voxels and max_slope must be positive",
                            b.name
                        ),
                    ));
                }
            }
            if let Some(gc) = &b.ground_cover {
                check_material(F, registry, &gc.primary_material)?;
                if let Some(m) = &gc.accent_material {
                    check_material(F, registry, m)?;
                }
                let unit = |v: f32| v.is_finite() && (0.0..=1.0).contains(&v);
                if !(unit(gc.cover) && unit(gc.tall) && unit(gc.accent_cover)) {
                    return Err(invalid(
                        F,
                        format!(
                            "{}: ground_cover cover, tall and accent_cover must be within [0, 1]",
                            b.name
                        ),
                    ));
                }
                if !(gc.max_slope.is_finite() && gc.max_slope > 0.0) {
                    return Err(invalid(
                        F,
                        format!("{}: ground_cover max_slope must be positive", b.name),
                    ));
                }
            }
        }
        for (label, layers) in [
            ("river bed", &self.beds.river),
            ("lake bed", &self.beds.lake),
            ("shallow sea bed", &self.beds.ocean_shallow),
            ("deep sea bed", &self.beds.ocean_deep),
        ] {
            check_layers(F, registry, label, layers)?;
        }
        check_positive(F, "ocean_deep_below_m", self.beds.ocean_deep_below_m)?;
        if self.alluvium.by_slope.is_empty() {
            return Err(invalid(F, "alluvium.by_slope must not be empty"));
        }
        for w in self.alluvium.by_slope.windows(2) {
            if w[0].0 <= w[1].0 {
                return Err(invalid(
                    F,
                    "alluvium.by_slope must be sorted by descending slope",
                ));
            }
        }
        if self.alluvium.by_slope.last().is_some_and(|e| e.0 > 0.0) {
            return Err(invalid(
                F,
                "the last alluvium.by_slope entry must start at slope 0",
            ));
        }
        for (_, m) in &self.alluvium.by_slope {
            check_material(F, registry, m)?;
        }
        let r = &self.regolith;
        check_positive(F, "regolith.max_slope", r.max_slope)?;
        check_positive(F, "regolith.transition", r.transition)?;
        check_positive(F, "regolith.flat_thickness_m", r.flat_thickness_m)?;
        check_positive(F, "regolith.steep_thickness_m", r.steep_thickness_m)?;
        if !r.curvature_gain.is_finite() || r.transition > r.max_slope {
            return Err(invalid(
                F,
                "regolith: curvature_gain must be finite and transition at most max_slope",
            ));
        }
        check_positive(
            F,
            "soil_patches.frequency_per_m",
            self.soil_patches.frequency_per_m,
        )?;
        for name in &self.soil_patches.except_biomes {
            if !self.biomes.iter().any(|b| &b.name == name) {
                return Err(invalid(F, format!("soil_patches: unknown biome `{name}`")));
            }
        }
        for p in &self.soil_patches.patches {
            check_layers(F, registry, &p.name, &p.surface)?;
            check_positive(F, "soil patch max_soil_slope", p.max_soil_slope)?;
            for (what, r) in [
                ("slope", p.conditions.slope),
                ("moisture", p.conditions.moisture),
                ("noise", p.conditions.noise),
            ] {
                if let Some(r) = r {
                    check_range(F, &format!("{} {what}", p.name), r)?;
                }
            }
        }
        if self.biomes.is_empty() || self.biomes.len() > 250 {
            return Err(invalid(F, "need between 1 and 250 biomes"));
        }
        let mut seen = std::collections::BTreeSet::new();
        for b in &self.biomes {
            if !seen.insert(b.name.as_str()) {
                return Err(invalid(F, format!("duplicate biome `{}`", b.name)));
            }
            check_layers(F, registry, &b.name, &b.surface)?;
            check_positive(F, "max_soil_slope", b.max_soil_slope)?;
            for (what, r) in [
                ("temperature_k", b.conditions.temperature_k),
                ("precipitation_mm", b.conditions.precipitation_mm),
                ("elevation_m", b.conditions.elevation_m),
                ("slope", b.conditions.slope),
                ("wetness", b.conditions.wetness),
            ] {
                if let Some(r) = r {
                    check_range(F, &format!("{} {what}", b.name), r)?;
                }
            }
        }
        if self
            .biomes
            .last()
            .is_some_and(|b| b.conditions != BiomeConditions::default())
        {
            return Err(invalid(
                F,
                "the last biome must have no conditions (fallback)",
            ));
        }
        Ok(())
    }
}

fn check_layers(
    file: &'static str,
    registry: &MaterialRegistry,
    label: &str,
    layers: &[(String, f32)],
) -> Result<(), WorldgenError> {
    for (m, d) in layers {
        check_material(file, registry, m)?;
        check_positive(file, &format!("{label} layer depth"), *d)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// geology.ron

/// `geology.ron`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeologyData {
    /// Fold surface and bedding.
    pub fold: FoldData,
    /// Province cell frequency.
    pub province_frequency_per_m: f32,
    /// Province boundary warp amplitude.
    pub province_warp_amplitude_m: f32,
    /// Province boundary warp frequency.
    pub province_warp_frequency_per_m: f32,
    /// The provinces.
    pub provinces: Vec<ProvinceData>,
    /// The cave network.
    #[serde(default)]
    pub caves: CaveConfig,
    /// Lateral variation of the strata (thickness, pinch-outs, dip).
    #[serde(default)]
    pub variation: VariationData,
    /// Cliffs, ledges, overhangs and cut banks.
    #[serde(default)]
    pub cliffs: CliffsData,
}

/// Cliff generation. Where the plan slope of a rock province exceeds `slope_start`, or valley
/// walls rise beside a river, the smooth surface is remapped onto a staircase of flat treads
/// joined by near-vertical risers (resistant beds standing out between weak ones). The foot of
/// a riser is undercut by a notch whose depth is a fraction of the cantilever limit of the
/// province's weakest rock, so the overhang above it carries its own weight.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CliffsData {
    /// Plan slope (rise over run) at which terracing starts.
    pub slope_start: f32,
    /// Plan slope at which it is complete.
    pub slope_full: f32,
    /// Terracing only above this height over sea level (keeps coasts and beaches smooth).
    pub min_height_above_sea_m: f32,
    /// Horizontal shift of the riser lines by noise, as a fraction of the step height.
    pub warp_amplitude: f32,
    /// Frequency of that noise.
    pub warp_frequency_per_m: f32,
    /// Frequency of the noise that breaks the terraced ground into patches.
    pub patch_frequency_per_m: f32,
    /// Patch noise (about -0.7 to 0.7) below the first value leaves the ground smooth, above the
    /// second terraced; in between the terracing fades in. Lower values terrace more ground.
    pub patch_threshold: Range,
    /// Half width of a riser in fractions of the step (smaller is steeper).
    pub riser_half_width: f32,
    /// Fraction of the normal surface detail kept on terraced ground.
    pub detail_scale: f32,
    /// Height of the undercut at the foot of a riser (metres, drawn per column from noise).
    pub notch_height_m: Range,
    /// Depth of the undercut into the face (metres), capped by `overhang_safety` times the
    /// cantilever limit of the province's weakest rock.
    pub notch_depth_m: Range,
    /// Fraction of the cantilever limit an overhang may use (`L_max = sqrt(sigma_t h / (3 rho g))`).
    pub overhang_safety: f32,
    /// Rock left above a notch at least.
    pub min_roof_m: f32,
    /// Per province: how cliffy it is and its step heights. Provinces not listed get `default`.
    pub provinces: Vec<CliffProvinceData>,
    /// Used for provinces that are not listed.
    pub default: CliffProvinceParams,
    /// Cut banks along rivers.
    pub banks: BanksData,
    /// Per-step height variation of the staircase, as a fraction of the step height: each step's
    /// height is `l (1 + J(k + 1) - J(k))` with `|J| <= step_jitter`. Monotone while below 0.5;
    /// 0 reproduces the even staircase.
    pub step_jitter: f32,
    /// Per-step shift of the riser position within the step (fraction of the step, 0 = centred).
    pub riser_jitter: f32,
    /// Frequency of the noise that varies the jitter along the cliff.
    pub step_jitter_frequency_per_m: f32,
    /// Joint blocks and cracks on cliff faces.
    pub joints: JointsData,
}

/// Joint blocks: a cellular (Voronoi) field of blocks on rock faces. Each block pushes the riser
/// line by up to `face_shift_m` (jagged in plan, with vertical joint faces) and lifts its tread by
/// up to `tread_relief_m`; cracks follow the joints. All zero = off.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct JointsData {
    /// Mean block size in metres.
    pub cell_m: f32,
    /// Cellular feature jitter, 0 (grid) to 1.
    pub cell_jitter: f32,
    /// Largest shift of the riser line by a block, metres.
    pub face_shift_m: f32,
    /// Largest lift of a block's tread, metres.
    pub tread_relief_m: f32,
    /// Width of a crack along a joint, metres.
    pub crack_width_m: f32,
    /// Depth of a crack, metres.
    pub crack_depth_m: f32,
    /// Cliff mask above which joints show.
    pub min_mask: f32,
}

impl Default for JointsData {
    fn default() -> Self {
        Self {
            cell_m: 2.6,
            cell_jitter: 0.85,
            face_shift_m: 0.0,
            tread_relief_m: 0.0,
            crack_width_m: 0.18,
            crack_depth_m: 0.0,
            min_mask: 0.35,
        }
    }
}

impl JointsData {
    /// Whether any joint effect is on.
    pub fn enabled(&self) -> bool {
        self.face_shift_m != 0.0 || self.tread_relief_m != 0.0 || self.crack_depth_m != 0.0
    }
}

/// Cliff parameters of one rock province.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CliffProvinceData {
    /// Province name from `provinces`.
    pub name: String,
    /// 0 (no cliffs) to 1 (full terracing on steep ground).
    pub strength: f32,
    /// Range of the step (riser) height in metres; the stair uses its mean, constant in plan.
    pub step_m: Range,
}

impl CliffProvinceData {
    /// The parameters without the name.
    pub fn params(&self) -> CliffProvinceParams {
        CliffProvinceParams {
            strength: self.strength,
            step_m: self.step_m,
        }
    }
}

/// How cliffy a province is.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CliffProvinceParams {
    /// 0 (no cliffs) to 1 (full terracing on steep ground).
    pub strength: f32,
    /// Range of the step (riser) height in metres; the stair uses its mean, constant in plan.
    pub step_m: Range,
}

/// Cut banks: valley walls beside rivers become steps standing on the water level.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BanksData {
    /// 0 turns cut banks off.
    pub strength: f32,
    /// Distance from the nearest river cell within which banks form.
    pub reach_m: f32,
    /// Plan slope at which banks start and are complete.
    pub slope_start: f32,
    /// Plan slope at which banks are complete.
    pub slope_full: f32,
    /// Bank step height range in metres.
    pub step_m: Range,
    /// Height of the lowest tread above the water surface.
    pub freeboard_m: f32,
}

impl Default for CliffsData {
    fn default() -> Self {
        Self {
            slope_start: 0.45,
            slope_full: 0.8,
            min_height_above_sea_m: 8.0,
            warp_amplitude: 0.3,
            warp_frequency_per_m: 0.012,
            patch_frequency_per_m: 0.02,
            patch_threshold: (-0.3, 0.1),
            riser_half_width: 0.004,
            detail_scale: 0.3,
            notch_height_m: (0.6, 1.4),
            notch_depth_m: (0.5, 1.8),
            overhang_safety: 0.3,
            min_roof_m: 1.0,
            provinces: Vec::new(),
            default: CliffProvinceParams {
                strength: 0.0,
                step_m: (4.0, 8.0),
            },
            banks: BanksData {
                strength: 0.0,
                reach_m: 24.0,
                slope_start: 0.12,
                slope_full: 0.35,
                step_m: (2.0, 4.0),
                freeboard_m: 0.3,
            },
            step_jitter: 0.0,
            riser_jitter: 0.0,
            step_jitter_frequency_per_m: 0.012,
            joints: JointsData::default(),
        }
    }
}

/// Lateral variation of the stratigraphic columns. Layer thickness is scaled by two smooth
/// noise fields (a regional one and a finer one) with a different random weight per layer, so
/// the bedding thickens, thins and pinches out along the province instead of repeating
/// regularly; every province also tilts gently in a random direction. All zero = off.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VariationData {
    /// Regional thickness variation: fraction of a layer's nominal thickness (about 0 to 1;
    /// layers pinch out where it exceeds 1 / |noise|).
    pub thickness_amplitude: f32,
    /// Frequency of the regional thickness noise.
    pub thickness_frequency_per_m: f32,
    /// Finer thickness variation, same unit.
    pub detail_amplitude: f32,
    /// Frequency of the finer thickness noise.
    pub detail_frequency_per_m: f32,
    /// Range of the dip angle of a province's beds in degrees (direction random per province).
    pub dip_deg: Range,
    /// Lenses: each boundary also moves on its own by up to this fraction of the thinner of its
    /// two layers, so beds swell, thin and pinch along a cliff and contacts stop being parallel.
    pub lens_amplitude: f32,
    /// Frequency of the lens noise.
    pub lens_frequency_per_m: f32,
    /// Flexure: amplitude of a local tilt of all beds, metres (amplitude x 2 pi x frequency is the
    /// largest slope), on top of the regional fold and the province dip.
    pub flexure_amplitude_m: f32,
    /// Frequency of the flexure noise.
    pub flexure_frequency_per_m: f32,
}

impl Default for VariationData {
    fn default() -> Self {
        Self {
            thickness_amplitude: 0.0,
            thickness_frequency_per_m: 0.003,
            detail_amplitude: 0.0,
            detail_frequency_per_m: 0.012,
            dip_deg: (0.0, 0.0),
            lens_amplitude: 0.0,
            lens_frequency_per_m: 0.03,
            flexure_amplitude_m: 0.0,
            flexure_frequency_per_m: 0.006,
        }
    }
}

/// Groundwater: under open water the water table is the water surface; elsewhere it is the
/// lowest water surface (river, lake, sea) nearby plus a gradient per metre of distance, so it
/// rises gently under hills. Caves below it are flooded.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GroundwaterData {
    /// Rise of the water table per metre away from water; 0 floods only the caves directly
    /// under open water.
    pub gradient: f32,
}

/// Folding of the strata.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoldData {
    /// Fold noise frequency.
    pub frequency_per_m: f32,
    /// Fold amplitude (vertical displacement of all beds).
    pub amplitude_m: f32,
    /// Fold noise octaves.
    pub octaves: i32,
    /// Fine bedding warp amplitude.
    pub bedding_warp_amplitude_m: f32,
    /// Fine bedding warp frequency.
    pub bedding_warp_frequency_per_m: f32,
}

/// A stratigraphic layer: material and thickness range.
pub type LayerSpec = (String, Range);

/// A rock province.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProvinceData {
    /// Snake_case name.
    pub name: String,
    /// Relative frequency of the province.
    pub weight: f32,
    /// Elevation of the top of the stack.
    pub datum_m: f32,
    /// One-off layers directly below the datum.
    pub top: Vec<LayerSpec>,
    /// Layers repeated below `top` until the basement.
    pub cycle: Vec<LayerSpec>,
    /// Elevation of the contact with the basement.
    pub basement_m: f32,
    /// Basement material.
    pub basement: String,
    /// Scale of the fold amplitude for this province.
    pub fold_scale: f32,
}

/// The cave network (`geology.ron` `caves`): winding tunnels where the zero surfaces of two
/// smooth, domain-warped 3D noise fields cross (`n1^2 + n2^2 < r^2`), widened into chambers in
/// places, with flattened floors, kept under a rock roof on flat ground and opening as grottoes
/// in cliffs and steep rocky slopes. Every missing field takes its default.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CaveConfig {
    /// Frequency of the two tunnel noise fields (1/m); tunnels lie roughly `0.5 / f` apart.
    pub frequency_per_m: f32,
    /// Nominal horizontal tunnel radius in metres (scaled by the host rock factor and chambers).
    pub radius_m: f32,
    /// Vertical squash of the tunnel noise: above 1 the network runs flatter (fewer shafts).
    pub vertical_scale: f32,
    /// Height of a passage over its width (an elliptic cross section).
    pub height_ratio: f32,
    /// Amplitude (m) of the slow vertical wander of the network.
    pub vertical_amplitude_m: f32,
    /// Frequency (1/m) of the vertical wander.
    pub vertical_frequency_per_m: f32,
    /// Horizontal domain warp amplitude (m) that bends the passages.
    pub warp_m: f32,
    /// Frequency (1/m) of the domain warp.
    pub warp_frequency_per_m: f32,
    /// Frequency (1/m) of the chamber noise.
    pub chamber_frequency_per_m: f32,
    /// Chamber noise value (in `[-1, 1)`) above which passages widen.
    pub chamber_threshold: f32,
    /// Radius scale at the chamber noise maximum (>= 1).
    pub chamber_scale: f32,
    /// Share of the tunnel height at the bottom left solid, so the floor is flat and walkable.
    pub floor_fill: f32,
    /// Minimum cover (m) between a cave and the lowest ground within two plan cells, on flat
    /// ground (no sinkholes in meadows).
    pub roof_m: f32,
    /// Below the roof limit passages narrow to a rounded dome over this height (m).
    pub taper_m: f32,
    /// Plan slope range over which the roof requirement relaxes to the local surface, so tunnels
    /// break out of steep rocky slopes as cave mouths.
    pub mouth_slope: Range,
    /// Cliff mask range (see `cliffs`) over which the roof requirement relaxes the same way.
    pub mouth_cliff_mask: Range,
    /// Minimum rock (m) left under any soil at a mouth (loose ground never hangs over a void).
    pub mouth_soil_rock_m: f32,
    /// Horizontal reach (m) of rivers, lakes and the sea that keeps caves away.
    pub water_reach_m: f32,
    /// Minimum rock (m) between a cave and a river, lake or sea bed within the reach.
    pub water_roof_m: f32,
    /// Minimum height (m) of a cave above a water surface within the reach.
    pub water_clearance_m: f32,
    /// Radius factor for materials neither listed in `factors` nor tagged in `tag_factors`.
    pub default_factor: f32,
    /// Radius factor by host material name (0 keeps the material uncarved).
    pub factors: Vec<(String, f32)>,
    /// Radius factor by material tag (for materials not in `factors`; the largest match wins).
    pub tag_factors: Vec<(String, f32)>,
    /// Flooding of caves below the water table.
    pub groundwater: GroundwaterData,
}

impl Default for CaveConfig {
    fn default() -> Self {
        Self {
            frequency_per_m: 0.012,
            radius_m: 2.0,
            vertical_scale: 2.0,
            height_ratio: 0.8,
            vertical_amplitude_m: 4.0,
            vertical_frequency_per_m: 0.01,
            warp_m: 6.0,
            warp_frequency_per_m: 0.025,
            chamber_frequency_per_m: 0.025,
            chamber_threshold: 0.55,
            chamber_scale: 1.6,
            floor_fill: 0.25,
            roof_m: 6.0,
            taper_m: 2.5,
            mouth_slope: (0.55, 0.95),
            mouth_cliff_mask: (0.2, 0.6),
            mouth_soil_rock_m: 0.6,
            water_reach_m: 12.0,
            water_roof_m: 9.0,
            water_clearance_m: 2.5,
            default_factor: 0.0,
            factors: Vec::new(),
            tag_factors: Vec::new(),
            groundwater: GroundwaterData::default(),
        }
    }
}

impl CaveConfig {
    fn validate(
        &self,
        file: &'static str,
        registry: &MaterialRegistry,
    ) -> Result<(), WorldgenError> {
        for (what, v) in [
            ("caves.frequency_per_m", self.frequency_per_m),
            ("caves.radius_m", self.radius_m),
            ("caves.vertical_scale", self.vertical_scale),
            (
                "caves.vertical_frequency_per_m",
                self.vertical_frequency_per_m,
            ),
            ("caves.warp_frequency_per_m", self.warp_frequency_per_m),
            (
                "caves.chamber_frequency_per_m",
                self.chamber_frequency_per_m,
            ),
        ] {
            check_positive(file, what, v)?;
        }
        for (what, v) in [
            ("caves.vertical_amplitude_m", self.vertical_amplitude_m),
            ("caves.warp_m", self.warp_m),
            ("caves.roof_m", self.roof_m),
            ("caves.taper_m", self.taper_m),
            ("caves.mouth_soil_rock_m", self.mouth_soil_rock_m),
            ("caves.water_reach_m", self.water_reach_m),
            ("caves.water_roof_m", self.water_roof_m),
            ("caves.water_clearance_m", self.water_clearance_m),
            ("caves.default_factor", self.default_factor),
            ("caves.groundwater.gradient", self.groundwater.gradient),
        ] {
            if !v.is_finite() || v < 0.0 {
                return Err(invalid(file, format!("{what} must be >= 0")));
            }
        }
        if !(0.5..=8.0).contains(&self.radius_m) {
            return Err(invalid(file, "caves.radius_m must be within 0.5..=8"));
        }
        if !(0.5..=4.0).contains(&self.vertical_scale) {
            return Err(invalid(file, "caves.vertical_scale must be within 0.5..=4"));
        }
        if !(0.3..=2.0).contains(&self.height_ratio) {
            return Err(invalid(file, "caves.height_ratio must be within 0.3..=2"));
        }
        if !(0.0..0.45).contains(&self.floor_fill) {
            return Err(invalid(file, "caves.floor_fill must be within 0..0.45"));
        }
        if !(-1.0..1.0).contains(&self.chamber_threshold) {
            return Err(invalid(
                file,
                "caves.chamber_threshold must be within -1..1",
            ));
        }
        if !(1.0..=3.0).contains(&self.chamber_scale) {
            return Err(invalid(file, "caves.chamber_scale must be within 1..=3"));
        }
        for (what, r) in [
            ("caves.mouth_slope", self.mouth_slope),
            ("caves.mouth_cliff_mask", self.mouth_cliff_mask),
        ] {
            if !(r.0.is_finite() && r.1.is_finite() && 0.0 <= r.0 && r.0 < r.1) {
                return Err(invalid(file, format!("{what}: need 0 <= start < end")));
            }
        }
        for (m, f) in &self.factors {
            check_material(file, registry, m)?;
            if !f.is_finite() || *f < 0.0 {
                return Err(invalid(file, "cave factors must be >= 0"));
            }
        }
        for (t, f) in &self.tag_factors {
            if !registry.iter().any(|(_, m)| m.tags.contains(t)) {
                return Err(invalid(
                    file,
                    format!("caves.tag_factors: no material is tagged `{t}`"),
                ));
            }
            if !f.is_finite() || *f < 0.0 {
                return Err(invalid(file, "cave tag factors must be >= 0"));
            }
        }
        Ok(())
    }
}

impl CliffsData {
    fn validate(&self, file: &'static str, geo: &GeologyData) -> Result<(), WorldgenError> {
        let c = self;
        if !(0.0 < c.slope_start && c.slope_start < c.slope_full) {
            return Err(invalid(file, "cliffs: need 0 < slope_start < slope_full"));
        }
        if !(0.0 < c.banks.slope_start && c.banks.slope_start < c.banks.slope_full) {
            return Err(invalid(
                file,
                "cliffs.banks: need 0 < slope_start < slope_full",
            ));
        }
        for (what, v) in [
            ("warp_frequency_per_m", c.warp_frequency_per_m),
            ("patch_frequency_per_m", c.patch_frequency_per_m),
            ("riser_half_width", c.riser_half_width),
            ("overhang_safety", c.overhang_safety),
            ("banks.reach_m", c.banks.reach_m),
        ] {
            check_positive(file, &format!("cliffs.{what}"), v)?;
        }
        if c.riser_half_width >= 0.25 || c.overhang_safety > 1.0 {
            return Err(invalid(
                file,
                "cliffs: riser_half_width must be < 0.25 and overhang_safety <= 1",
            ));
        }
        for (what, v) in [
            ("warp_amplitude", c.warp_amplitude),
            ("min_height_above_sea_m", c.min_height_above_sea_m),
            ("detail_scale", c.detail_scale),
            ("min_roof_m", c.min_roof_m),
            ("banks.strength", c.banks.strength),
            ("banks.freeboard_m", c.banks.freeboard_m),
        ] {
            if !v.is_finite() || v < 0.0 {
                return Err(invalid(file, format!("cliffs.{what} must be >= 0")));
            }
        }
        check_range(file, "cliffs.patch_threshold", c.patch_threshold)?;
        check_range(file, "cliffs.notch_height_m", c.notch_height_m)?;
        check_range(file, "cliffs.notch_depth_m", c.notch_depth_m)?;
        check_range(file, "cliffs.banks.step_m", c.banks.step_m)?;
        if c.notch_height_m.0 <= 0.0 || c.notch_depth_m.0 <= 0.0 || c.banks.step_m.0 <= 0.0 {
            return Err(invalid(
                file,
                "cliffs: notch and step sizes must be positive",
            ));
        }
        let mut params = vec![("default".to_owned(), c.default)];
        for p in &c.provinces {
            if !geo.provinces.iter().any(|g| g.name == p.name) {
                return Err(invalid(
                    file,
                    format!("cliffs: unknown province `{}`", p.name),
                ));
            }
            params.push((p.name.clone(), p.params()));
        }
        for (name, p) in params {
            check_range(file, &format!("cliffs {name} step_m"), p.step_m)?;
            if !(0.0..=1.0).contains(&p.strength) {
                return Err(invalid(
                    file,
                    format!("cliffs {name}: strength must be in 0..=1"),
                ));
            }
            // The roof above a notch must keep at least min_roof_m.
            if p.step_m.0 < c.notch_height_m.1 + c.min_roof_m {
                return Err(invalid(
                    file,
                    format!("cliffs {name}: step_m must exceed notch_height_m + min_roof_m"),
                ));
            }
        }
        if c.banks.step_m.0 < c.notch_height_m.1 + c.min_roof_m {
            return Err(invalid(
                file,
                "cliffs.banks.step_m must exceed notch_height_m + min_roof_m",
            ));
        }
        Ok(())
    }
}

impl GeologyData {
    fn validate(&self, registry: &MaterialRegistry) -> Result<(), WorldgenError> {
        const F: &str = "geology.ron";
        for (what, v) in [
            ("fold.frequency_per_m", self.fold.frequency_per_m),
            ("fold.amplitude_m", self.fold.amplitude_m),
            ("province_frequency_per_m", self.province_frequency_per_m),
        ] {
            check_positive(F, what, v)?;
        }
        if !(1..=8).contains(&self.fold.octaves) {
            return Err(invalid(F, "fold.octaves must be within 1..=8"));
        }
        if self.provinces.is_empty() || self.provinces.len() > 250 {
            return Err(invalid(F, "need between 1 and 250 provinces"));
        }
        for p in &self.provinces {
            check_positive(F, &format!("{} weight", p.name), p.weight)?;
            check_material(F, registry, &p.basement)?;
            if !p.fold_scale.is_finite() || p.fold_scale < 0.0 {
                return Err(invalid(F, format!("{}: fold_scale must be >= 0", p.name)));
            }
            for (m, r) in p.top.iter().chain(&p.cycle) {
                check_material(F, registry, m)?;
                check_range(F, &format!("{} thickness", p.name), *r)?;
                if r.0 <= 0.0 {
                    return Err(invalid(
                        F,
                        format!("{}: layer thickness must be positive", p.name),
                    ));
                }
            }
            if !p.cycle.is_empty() && p.datum_m <= p.basement_m {
                return Err(invalid(
                    F,
                    format!("{}: datum_m must exceed basement_m", p.name),
                ));
            }
        }
        let v = &self.variation;
        for (what, x) in [
            ("variation.thickness_amplitude", v.thickness_amplitude),
            ("variation.detail_amplitude", v.detail_amplitude),
        ] {
            if !x.is_finite() || x < 0.0 {
                return Err(invalid(F, format!("{what} must be >= 0")));
            }
        }
        check_positive(
            F,
            "variation.thickness_frequency_per_m",
            v.thickness_frequency_per_m,
        )?;
        check_positive(
            F,
            "variation.detail_frequency_per_m",
            v.detail_frequency_per_m,
        )?;
        self.cliffs.validate(F, self)?;
        check_range(F, "variation.dip_deg", v.dip_deg)?;
        if v.dip_deg.0 < 0.0 || v.dip_deg.1 > 30.0 {
            return Err(invalid(F, "variation.dip_deg must be within 0..=30"));
        }
        self.caves.validate(F, registry)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// ores.ron

/// `ores.ron`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OresData {
    /// The ore kinds.
    pub ores: Vec<OreData>,
}

/// Geometry of an ore body.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub enum OreShape {
    /// Flattened ellipsoid along the bedding.
    Lens,
    /// Wide, thin sheet following the strata.
    Seam,
    /// Thin, steeply dipping plate.
    Vein,
}

/// Where along the vertical an ore body is centred.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub enum OrePlacement {
    /// At the sediment/basement contact of the local province.
    Contact,
    /// A random depth in `(min, max)` metres below the plan surface.
    DepthBelowSurface(f32, f32),
}

/// One ore kind.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OreData {
    /// Snake_case name.
    pub name: String,
    /// Ore material.
    pub material: String,
    /// Body geometry.
    pub shape: OreShape,
    /// Rock tags that can host the ore (any match).
    pub host_tags: Vec<String>,
    /// Vertical placement.
    pub placement: OrePlacement,
    /// Horizontal semi-axis range.
    pub size_m: Range,
    /// Full thickness range at the centre.
    pub thickness_m: Range,
    /// Mean number of bodies per square kilometre.
    pub frequency_per_km2: f32,
}

impl OresData {
    fn validate(&self, registry: &MaterialRegistry) -> Result<(), WorldgenError> {
        const F: &str = "ores.ron";
        for o in &self.ores {
            check_material(F, registry, &o.material)?;
            check_range(F, &format!("{} size_m", o.name), o.size_m)?;
            check_range(F, &format!("{} thickness_m", o.name), o.thickness_m)?;
            check_positive(F, &format!("{} size_m", o.name), o.size_m.0)?;
            check_positive(F, &format!("{} thickness_m", o.name), o.thickness_m.0)?;
            check_positive(
                F,
                &format!("{} frequency_per_km2", o.name),
                o.frequency_per_km2,
            )?;
            if o.host_tags.is_empty() {
                return Err(invalid(
                    F,
                    format!("{}: host_tags must not be empty", o.name),
                ));
            }
            if let OrePlacement::DepthBelowSurface(a, b) = o.placement {
                check_range(F, &format!("{} depth", o.name), (a, b))?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_data_loads_and_validates() {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let data = WorldgenData::load_bundled(&reg).expect("worldgen data");
        assert!(data.biomes.biomes.len() > 5);
        assert!(!data.geology.provinces.is_empty());
    }

    #[test]
    fn unknown_material_is_reported() {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let mut data = WorldgenData::load_bundled(&reg).expect("worldgen data");
        data.ores.ores[0].material = "unobtainium".into();
        let err = data.validate(&reg).expect_err("must fail");
        assert!(err.to_string().contains("unobtainium"), "{err}");
    }

    #[test]
    fn last_biome_must_be_fallback() {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let mut data = WorldgenData::load_bundled(&reg).expect("worldgen data");
        if let Some(last) = data.biomes.biomes.last_mut() {
            last.conditions.slope = Some((0.0, 1.0));
        }
        assert!(data.validate(&reg).is_err());
    }

    #[test]
    fn cliff_data_is_validated() {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let good = WorldgenData::load_bundled(&reg).expect("worldgen data");
        assert!(good.geology.cliffs.provinces.len() >= 3);

        let mut data = good.clone();
        data.geology.cliffs.provinces[0].name = "atlantis".into();
        assert!(data.validate(&reg).is_err(), "unknown province");

        let mut data = good.clone();
        data.geology.cliffs.provinces[0].step_m = (1.0, 2.0);
        assert!(
            data.validate(&reg).is_err(),
            "step lower than notch plus roof"
        );

        let mut data = good.clone();
        data.geology.cliffs.slope_full = data.geology.cliffs.slope_start;
        assert!(data.validate(&reg).is_err(), "empty slope ramp");

        let mut data = good;
        data.biomes.stability.min_factor_of_safety = 1.2;
        assert!(data.validate(&reg).is_ok());
    }

    #[test]
    fn unknown_field_is_rejected() {
        let text = "(warp_amplitude_m: 1.0, bogus: 2)";
        assert!(ron::from_str::<ReliefData>(text).is_err());
    }
}
