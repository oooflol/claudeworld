//! Plant species and soil nutrient data (`assets/data/plants.ron`, M7a task B).
//!
//! A species is pure data: tolerances, growth and form, spread, stoichiometry and the materials
//! it is made of. The plant simulation (`cw_sim_plants`) reads these properties and never
//! matches on a species name. The file also carries the [`SoilData`] of the nutrient grid.

use crate::error::DataError;
use crate::registry::MaterialRegistry;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Area of one hydro cell (0.4 m x 0.4 m), the column of the plant layer, in m^2.
pub const CELL_AREA_M2: f64 = 0.16;

/// Index of a species in the registry (file order).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SpeciesId(pub u16);

impl SpeciesId {
    /// The index as `usize`.
    pub fn index(self) -> usize {
        usize::from(self.0)
    }
}

/// One plant species. Values are per the literature ranges quoted in `plants.ron`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlantSpecies {
    /// Stable snake_case key.
    pub name: String,
    /// Name shown to the player.
    pub display_name: String,
    /// Lowest air temperature at which it grows, K.
    pub temp_min_k: f32,
    /// Optimal air temperature, K.
    pub temp_opt_k: f32,
    /// Highest air temperature at which it grows, K.
    pub temp_max_k: f32,
    /// Soil saturation (0..1) below which it does not grow.
    pub moisture_min: f32,
    /// Optimal soil saturation.
    pub moisture_opt: f32,
    /// Saturation above which it drowns (does not grow).
    pub moisture_max: f32,
    /// Relative light (0..1 of the open sky) below which it does not grow.
    pub light_min: f32,
    /// Half-saturation of available soil nitrogen, g per m^2.
    pub n_half_sat_g_m2: f32,
    /// Half-saturation of available soil phosphorus, g per m^2.
    pub p_half_sat_g_m2: f32,
    /// Half-saturation of available soil potassium, g per m^2.
    pub k_half_sat_g_m2: f32,
    /// Relative growth rate at optimum and no competition, per game day.
    pub max_growth_rate_per_day: f32,
    /// Standing dry biomass at carrying capacity, kg per m^2.
    pub max_biomass_kg_m2: f32,
    /// Background senescence, fraction of the biomass per game day.
    pub mortality_rate_per_day: f32,
    /// Height of the canopy, m: taller species shade shorter ones.
    pub canopy_height_m: f32,
    /// Leaf area index per kg/m^2 of standing biomass (shading of shorter species).
    pub lai_per_kg_m2: f32,
    /// Depth of the roots, m.
    pub root_depth_m: f32,
    /// Cohesion in Pa the roots of a full stand add to the soil down to `root_depth_m`
    /// (root-reinforcement literature: grasses 2 to 5 kPa, shrubs 5 to 8, trees 8 to 15).
    pub root_cohesion_max_pa: f32,
    /// Seeds land within this many cells of a mature stand.
    pub seed_radius_cells: u32,
    /// Expected seeding events per mature stand per game day.
    pub seed_rate_per_day: f32,
    /// Dry biomass moved from the parent to the new stand by one seeding event, kg.
    pub seed_biomass_kg: f32,
    /// Carbon, mass fraction of the dry biomass.
    pub c_frac: f32,
    /// Nitrogen, mass fraction of the dry biomass.
    pub n_frac: f32,
    /// Phosphorus, mass fraction of the dry biomass.
    pub p_frac: f32,
    /// Potassium, mass fraction of the dry biomass.
    pub k_frac: f32,
    /// Water transpired per kg of dry biomass grown, litres per kg.
    pub transpiration_l_per_kg_growth: f32,
    /// Share of the standing biomass that grazers can take (leaves, blades, soft shoots; 0 for
    /// a species no animal eats). Read by the forage port (M7b).
    pub edible_fraction: f32,
    /// Material of the leaves or blades.
    pub foliage_material: String,
    /// Material of the trunk or stems, for species that have one.
    pub trunk_material: Option<String>,
    /// Material of the fruit, for species that bear it.
    pub fruit_material: Option<String>,
    /// Bark pattern of the trunk and limbs (renderers pick a bark texture by it).
    #[serde(default)]
    pub bark_style: BarkStyle,
    /// Keeps its foliage colour all year (pines, spruces, junipers). Excludes
    /// [`Self::autumn_tint_srgb`].
    #[serde(default)]
    pub evergreen: bool,
    /// Colour the foliage turns to in autumn, sRGB bytes; `None` leaves the choice to the
    /// renderer (a generic mix by leaf type).
    #[serde(default)]
    pub autumn_tint_srgb: Option<[u8; 3]>,
    /// Colour of the spring blossom or catkins, sRGB bytes; `None` for a species without showy
    /// flowers.
    #[serde(default)]
    pub blossom_tint_srgb: Option<[u8; 3]>,
    /// Shape of the plant for the voxel architecture engine (`cw_flora`); `None` for a species
    /// that is only simulated and never drawn as an individual.
    #[serde(default)]
    pub morphology: Option<PlantMorphology>,
}

/// Pattern of the bark on a trunk. Purely visual: it selects a layer of the bark texture array.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BarkStyle {
    /// Deep vertical ridges and dark fissures (oak-like).
    #[default]
    Furrowed,
    /// Papery pale bark with dark horizontal lenticels and curling bands (birch-like).
    Peeling,
    /// Flaky plates between dark seams (pine-like).
    Scaly,
    /// Thin, nearly smooth bark with faint bands and lichen (beech-like).
    Smooth,
    /// Stringy interwoven diagonal ridges (willow-like).
    Grooved,
}

impl BarkStyle {
    /// Every style, in the order of [`Self::layer`].
    pub const ALL: [Self; 5] = [
        Self::Furrowed,
        Self::Peeling,
        Self::Scaly,
        Self::Smooth,
        Self::Grooved,
    ];

    /// Index of the style in [`Self::ALL`]: its layer in a bark texture array.
    pub const fn layer(self) -> u8 {
        self as u8
    }
}

/// Growth form of a plant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GrowthForm {
    /// One dominant woody trunk.
    Tree,
    /// Several woody stems from the base.
    Shrub,
    /// Soft shoots from a basal rosette (ferns, forbs).
    Herb,
}

/// Architecture of a plant, read by `cw_flora` to grow its branching skeleton (a parametric
/// model after Honda 1971, Prusinkiewicz and Lindenmayer 1990 and the pipe model of Shinozaki
/// et al. 1964). Lengths are metres, angles degrees.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlantMorphology {
    /// Growth form.
    pub form: GrowthForm,
    /// Height of a mature, open-grown plant, m.
    pub max_height_m: f32,
    /// Share of the height that carries live branches in open sun (0.1..=1).
    pub crown_ratio: f32,
    /// 0..=1: high gives a single leader (spruce), low a forked, spreading plant (oak).
    pub apical_dominance: f32,
    /// Highest branching order (1..=4); the trunk is order 0.
    pub branch_order_max: u8,
    /// Mean angle between a child and its parent axis, degrees (5..=110).
    pub branch_angle_deg: f32,
    /// Branches per node (1 alternate, 2 opposite, 3..=6 whorled).
    pub whorl_count: u8,
    /// Nodes per metre of parent axis.
    pub branch_density_per_m: f32,
    /// Length of a child relative to the span left on its parent (0.1..=0.95).
    pub branch_length_ratio: f32,
    /// -1..=1: positive curves shoots upward, negative lets them droop.
    pub gravitropism: f32,
    /// 0..=1: random bend per segment.
    pub curviness: f32,
    /// Exponent `p` of the pipe model `r_parent^p = sum(r_child^p)` (1.5..=3).
    pub pipe_exponent: f32,
    /// Radius of a terminal shoot, m (0.02..=0.25).
    pub twig_radius_m: f32,
    /// Multiplier of the trunk radius at the base (1..=2.5).
    pub root_flare: f32,
    /// Radius of the leaf tuft on a terminal shoot, m (0.1..=1.5).
    pub foliage_cluster_radius_m: f32,
    /// Fill probability inside a tuft (0.1..=1).
    pub foliage_density: f32,
    /// Share of the foliage that is fruit once the plant is half grown (0..=1).
    pub fruit_fraction: f32,
    /// 0..=1: how strongly crowding raises the crown base and the apical dominance.
    pub crowding_sensitivity: f32,
    /// 0..=1: how strongly wind tilts shoots downwind and stunts the height.
    pub wind_sensitivity: f32,
}

impl PlantMorphology {
    /// Checks every value against its range.
    pub fn validate(&self, species: &str) -> Result<(), String> {
        let n = format!("{species}.morphology");
        let f = |what: &str, v: f32, lo: f32, hi: f32| finite_in(&format!("{n}.{what}"), v, lo, hi);
        f("max_height_m", self.max_height_m, 0.05, 150.0)?;
        f("crown_ratio", self.crown_ratio, 0.1, 1.0)?;
        f("apical_dominance", self.apical_dominance, 0.0, 1.0)?;
        f("branch_angle_deg", self.branch_angle_deg, 5.0, 110.0)?;
        f("branch_density_per_m", self.branch_density_per_m, 0.1, 20.0)?;
        f("branch_length_ratio", self.branch_length_ratio, 0.1, 0.95)?;
        f("gravitropism", self.gravitropism, -1.0, 1.0)?;
        f("curviness", self.curviness, 0.0, 1.0)?;
        f("pipe_exponent", self.pipe_exponent, 1.5, 3.0)?;
        f("twig_radius_m", self.twig_radius_m, 0.02, 0.25)?;
        f("root_flare", self.root_flare, 1.0, 2.5)?;
        f(
            "foliage_cluster_radius_m",
            self.foliage_cluster_radius_m,
            0.1,
            1.5,
        )?;
        f("foliage_density", self.foliage_density, 0.1, 1.0)?;
        f("fruit_fraction", self.fruit_fraction, 0.0, 1.0)?;
        f("crowding_sensitivity", self.crowding_sensitivity, 0.0, 1.0)?;
        f("wind_sensitivity", self.wind_sensitivity, 0.0, 1.0)?;
        if !(1..=4).contains(&self.branch_order_max) {
            return Err(format!("{n}.branch_order_max must be within 1..=4"));
        }
        if !(1..=6).contains(&self.whorl_count) {
            return Err(format!("{n}.whorl_count must be within 1..=6"));
        }
        Ok(())
    }
}

impl PlantSpecies {
    /// Element content in parts per million of the dry mass, in the order C, N, P, K: 1 mg of
    /// biomass holds `ppm / 1000` micrograms of the element.
    pub fn element_ppm(&self) -> [u32; 4] {
        let ppm = |f: f32| (f64::from(f) * 1.0e6).round() as u32;
        [
            ppm(self.c_frac),
            ppm(self.n_frac),
            ppm(self.p_frac),
            ppm(self.k_frac),
        ]
    }

    /// Water transpired per milligram of growth in nanolitres (1 L/kg = 1000 nL/mg).
    pub fn transpiration_nl_per_mg(&self) -> u64 {
        (f64::from(self.transpiration_l_per_kg_growth) * 1000.0).round() as u64
    }

    /// Edible share of the biomass in parts per million.
    pub fn edible_ppm(&self) -> u64 {
        (f64::from(self.edible_fraction) * 1.0e6).round() as u64
    }

    /// Carrying capacity of one cell column in milligrams.
    pub fn max_biomass_mg_per_cell(&self) -> f64 {
        f64::from(self.max_biomass_kg_m2) * CELL_AREA_M2 * 1.0e6
    }
}

/// How industrial pollution (soot and toxic deposition posted through `cw_sim::PollutionPort`)
/// stresses the plants of a cell (the `pollution:` group of `soil:` in `plants.ron`, M8).
///
/// The burden of a cell is the deposited mass per area, decaying with the washout time. Below
/// `threshold_g_m2` nothing happens; above it a stress `s` grows linearly to 1 over
/// `tolerance_g_m2`. Growth is multiplied by `1 - s` and `s` joins the stresses of temperature,
/// moisture and light in the stress mortality. It is the same for every species.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PollutionData {
    /// Game days in which the burden of a cell falls by a factor of `e` (rain and leaf fall
    /// wash it out).
    pub washout_days: f32,
    /// Burden below which the plants are not stressed, g per m^2.
    pub threshold_g_m2: f32,
    /// Burden above the threshold at which the stress is complete (growth stops, mortality
    /// at its highest), g per m^2.
    pub tolerance_g_m2: f32,
}

/// Parameters of the soil nutrient grid (one `soil:` group of `plants.ron`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SoilData {
    /// Days per game year (M7a decision 6), turning the yearly rates below into daily ones.
    pub days_per_year: f32,
    /// Available mineral N, P and K of a fresh column, g per m^2.
    pub initial_available_g_m2: [f32; 3],
    /// Organic N, P, K and C of a fresh column, g per m^2.
    pub initial_organic_g_m2: [f32; 4],
    /// Supply of available N (deposition and fixation), P and K (rock weathering), g/m^2/year.
    pub weathering_g_m2_year: [f32; 3],
    /// Share of the organic pools mineralised per year at the reference temperature and the
    /// optimal moisture.
    pub mineralisation_per_year: f32,
    /// Factor of the mineralisation rate per 10 K.
    pub q10: f32,
    /// Reference temperature of the mineralisation rate, K.
    pub reference_temperature_k: f32,
    /// Soil saturation of the fastest mineralisation.
    pub moisture_opt: f32,
    /// Saturation above which drainage leaches the available pools.
    pub field_capacity: f32,
    /// Share of the available N, P and K leached per year at full saturation.
    pub leaching_per_year: [f32; 3],
    /// Beer-Lambert extinction coefficient of a canopy (per unit leaf area index).
    pub light_extinction: f32,
    /// Extra mortality per unit of stress (1 - the smallest limiting factor): the rate is
    /// `mortality * (1 + gain * stress)`.
    pub stress_mortality_gain: f32,
    /// Share of the carrying capacity above which a stand is mature and seeds.
    pub maturity_fraction: f32,
    /// Game days in which the cohesion of the roots of removed or dead plants decays by a factor
    /// of `e` (the roots rot: exponential decay with this time constant).
    pub root_decay_days: f32,
    /// Stress from industrial pollution (M8).
    pub pollution: PollutionData,
}

/// Contents of `plants.ron`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlantsFile {
    /// Soil nutrient parameters.
    pub soil: SoilData,
    /// The species, in the order of the file (their index is their [`SpeciesId`]).
    pub species: Vec<PlantSpecies>,
}

/// Errors loading the plant data.
#[derive(Debug, Error)]
pub enum PlantsError {
    /// Reading or parsing the file failed.
    #[error(transparent)]
    Data(#[from] DataError),
    /// A value is out of its range or a material is unknown.
    #[error("{} (plants): {message}", file.display())]
    Invalid {
        /// The file.
        file: PathBuf,
        /// What is wrong.
        message: String,
    },
}

fn finite_in(name: &str, v: f32, lo: f32, hi: f32) -> Result<(), String> {
    if v.is_finite() && v >= lo && v <= hi {
        Ok(())
    } else {
        Err(format!("{name} must be within {lo}..={hi}, got {v}"))
    }
}

fn positive_up_to(name: &str, v: f32, hi: f32) -> Result<(), String> {
    if v.is_finite() && v > 0.0 && v <= hi {
        Ok(())
    } else {
        Err(format!("{name} must be within (0, {hi}], got {v}"))
    }
}

impl SoilData {
    /// Checks every value.
    pub fn validate(&self) -> Result<(), String> {
        positive_up_to("soil.days_per_year", self.days_per_year, 1000.0)?;
        for (i, e) in ["n", "p", "k"].iter().enumerate() {
            finite_in(
                &format!("soil.initial_available_g_m2[{e}]"),
                self.initial_available_g_m2[i],
                0.0,
                1.0e4,
            )?;
            finite_in(
                &format!("soil.weathering_g_m2_year[{e}]"),
                self.weathering_g_m2_year[i],
                0.0,
                1.0e3,
            )?;
            finite_in(
                &format!("soil.leaching_per_year[{e}]"),
                self.leaching_per_year[i],
                0.0,
                100.0,
            )?;
        }
        for (i, e) in ["n", "p", "k", "c"].iter().enumerate() {
            finite_in(
                &format!("soil.initial_organic_g_m2[{e}]"),
                self.initial_organic_g_m2[i],
                0.0,
                1.0e5,
            )?;
        }
        finite_in(
            "soil.mineralisation_per_year",
            self.mineralisation_per_year,
            0.0,
            100.0,
        )?;
        positive_up_to("soil.q10", self.q10, 10.0)?;
        finite_in(
            "soil.reference_temperature_k",
            self.reference_temperature_k,
            220.0,
            330.0,
        )?;
        finite_in("soil.moisture_opt", self.moisture_opt, 0.0, 1.0)?;
        finite_in("soil.field_capacity", self.field_capacity, 0.0, 0.999)?;
        positive_up_to("soil.light_extinction", self.light_extinction, 5.0)?;
        finite_in(
            "soil.stress_mortality_gain",
            self.stress_mortality_gain,
            0.0,
            1.0e3,
        )?;
        finite_in("soil.maturity_fraction", self.maturity_fraction, 0.0, 1.0)?;
        positive_up_to("soil.root_decay_days", self.root_decay_days, 1.0e4)?;
        positive_up_to(
            "soil.pollution.washout_days",
            self.pollution.washout_days,
            1.0e5,
        )?;
        finite_in(
            "soil.pollution.threshold_g_m2",
            self.pollution.threshold_g_m2,
            0.0,
            1.0e5,
        )?;
        positive_up_to(
            "soil.pollution.tolerance_g_m2",
            self.pollution.tolerance_g_m2,
            1.0e6,
        )?;
        Ok(())
    }
}

impl PlantSpecies {
    /// Checks every value and that the named materials exist.
    pub fn validate(&self, materials: &MaterialRegistry) -> Result<(), String> {
        let n = &self.name;
        if n.is_empty() || !n.chars().all(|c| c.is_ascii_lowercase() || c == '_') {
            return Err(format!("species name `{n}` is not snake_case"));
        }
        if self.display_name.is_empty() {
            return Err(format!("{n}.display_name is empty"));
        }
        for (what, v) in [
            ("temp_min_k", self.temp_min_k),
            ("temp_opt_k", self.temp_opt_k),
            ("temp_max_k", self.temp_max_k),
        ] {
            finite_in(&format!("{n}.{what}"), v, 200.0, 340.0)?;
        }
        if !(self.temp_min_k < self.temp_opt_k && self.temp_opt_k < self.temp_max_k) {
            return Err(format!(
                "{n}: temp_min_k < temp_opt_k < temp_max_k required"
            ));
        }
        for (what, v) in [
            ("moisture_min", self.moisture_min),
            ("moisture_opt", self.moisture_opt),
            ("moisture_max", self.moisture_max),
        ] {
            finite_in(&format!("{n}.{what}"), v, 0.0, 1.0)?;
        }
        if !(self.moisture_min < self.moisture_opt && self.moisture_opt < self.moisture_max) {
            return Err(format!(
                "{n}: moisture_min < moisture_opt < moisture_max required"
            ));
        }
        finite_in(&format!("{n}.light_min"), self.light_min, 0.0, 0.99)?;
        positive_up_to(&format!("{n}.n_half_sat_g_m2"), self.n_half_sat_g_m2, 1.0e3)?;
        positive_up_to(&format!("{n}.p_half_sat_g_m2"), self.p_half_sat_g_m2, 1.0e3)?;
        positive_up_to(&format!("{n}.k_half_sat_g_m2"), self.k_half_sat_g_m2, 1.0e3)?;
        positive_up_to(
            &format!("{n}.max_growth_rate_per_day"),
            self.max_growth_rate_per_day,
            5.0,
        )?;
        positive_up_to(
            &format!("{n}.max_biomass_kg_m2"),
            self.max_biomass_kg_m2,
            100.0,
        )?;
        finite_in(
            &format!("{n}.mortality_rate_per_day"),
            self.mortality_rate_per_day,
            0.0,
            1.0,
        )?;
        positive_up_to(&format!("{n}.canopy_height_m"), self.canopy_height_m, 150.0)?;
        finite_in(&format!("{n}.lai_per_kg_m2"), self.lai_per_kg_m2, 0.0, 50.0)?;
        positive_up_to(&format!("{n}.root_depth_m"), self.root_depth_m, 30.0)?;
        // 25 kPa is the largest value the byte-quantised root field of the plants can carry.
        finite_in(
            &format!("{n}.root_cohesion_max_pa"),
            self.root_cohesion_max_pa,
            0.0,
            25_000.0,
        )?;
        if self.seed_radius_cells > 64 {
            return Err(format!("{n}.seed_radius_cells must be at most 64"));
        }
        finite_in(
            &format!("{n}.seed_rate_per_day"),
            self.seed_rate_per_day,
            0.0,
            10.0,
        )?;
        finite_in(
            &format!("{n}.seed_biomass_kg"),
            self.seed_biomass_kg,
            0.0,
            100.0,
        )?;
        if self.seed_rate_per_day > 0.0 {
            if self.seed_radius_cells == 0 {
                return Err(format!(
                    "{n}: a seeding species needs seed_radius_cells > 0"
                ));
            }
            positive_up_to(&format!("{n}.seed_biomass_kg"), self.seed_biomass_kg, 100.0)?;
            // The seed must fit in a column with room to spare, or the parent cannot pay for it.
            if f64::from(self.seed_biomass_kg)
                > 0.1 * f64::from(self.max_biomass_kg_m2) * CELL_AREA_M2
            {
                return Err(format!(
                    "{n}.seed_biomass_kg exceeds a tenth of the carrying capacity of a cell"
                ));
            }
        }
        let fracs = [self.c_frac, self.n_frac, self.p_frac, self.k_frac];
        for (what, v) in ["c_frac", "n_frac", "p_frac", "k_frac"].iter().zip(fracs) {
            positive_up_to(&format!("{n}.{what}"), v, 1.0)?;
        }
        if fracs.iter().sum::<f32>() > 1.0 {
            return Err(format!("{n}: c, n, p and k fractions sum above 1"));
        }
        finite_in(
            &format!("{n}.transpiration_l_per_kg_growth"),
            self.transpiration_l_per_kg_growth,
            0.0,
            5.0e3,
        )?;
        finite_in(
            &format!("{n}.edible_fraction"),
            self.edible_fraction,
            0.0,
            1.0,
        )?;
        let known = |role: &str, name: &str| -> Result<(), String> {
            if materials.id_of(name).is_some() {
                Ok(())
            } else {
                Err(format!("{n}.{role} names unknown material `{name}`"))
            }
        };
        known("foliage_material", &self.foliage_material)?;
        if let Some(m) = &self.trunk_material {
            known("trunk_material", m)?;
        }
        if let Some(m) = &self.fruit_material {
            known("fruit_material", m)?;
        }
        if self.evergreen && self.autumn_tint_srgb.is_some() {
            return Err(format!("{n}: an evergreen species has no autumn_tint_srgb"));
        }
        if let Some(m) = &self.morphology {
            m.validate(n)?;
        }
        Ok(())
    }
}

/// The plant species and soil parameters, validated.
#[derive(Clone, Debug, PartialEq)]
pub struct PlantRegistry {
    soil: SoilData,
    species: Vec<PlantSpecies>,
    by_name: BTreeMap<String, SpeciesId>,
}

impl PlantRegistry {
    /// Validates `file` against `materials` and builds the registry.
    pub fn from_file_data(file: PlantsFile, materials: &MaterialRegistry) -> Result<Self, String> {
        file.soil.validate()?;
        if file.species.is_empty() {
            return Err("no species defined".to_owned());
        }
        if file.species.len() > usize::from(u16::MAX) {
            return Err("too many species".to_owned());
        }
        let mut by_name = BTreeMap::new();
        for (i, s) in file.species.iter().enumerate() {
            s.validate(materials)?;
            if by_name
                .insert(s.name.clone(), SpeciesId(i as u16))
                .is_some()
            {
                return Err(format!("species `{}` is defined twice", s.name));
            }
        }
        Ok(Self {
            soil: file.soil,
            species: file.species,
            by_name,
        })
    }

    /// Parses and validates RON text (`origin` only names the file in errors).
    pub fn parse(
        text: &str,
        origin: &Path,
        materials: &MaterialRegistry,
    ) -> Result<Self, PlantsError> {
        let file: PlantsFile = ron::from_str(text).map_err(|source| DataError::Parse {
            path: origin.to_path_buf(),
            source: Box::new(source),
        })?;
        Self::from_file_data(file, materials).map_err(|message| PlantsError::Invalid {
            file: origin.to_path_buf(),
            message,
        })
    }

    /// Loads and validates a plants file.
    pub fn load_file(path: &Path, materials: &MaterialRegistry) -> Result<Self, PlantsError> {
        let text = std::fs::read_to_string(path).map_err(|source| DataError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::parse(&text, path, materials)
    }

    /// Path of the bundled `assets/data/plants.ron`.
    pub fn bundled_path() -> PathBuf {
        crate::assets_dir().join("data").join("plants.ron")
    }

    /// Loads `assets/data/plants.ron`.
    pub fn load_bundled(materials: &MaterialRegistry) -> Result<Self, PlantsError> {
        Self::load_file(&Self::bundled_path(), materials)
    }

    /// The soil nutrient parameters.
    pub fn soil(&self) -> &SoilData {
        &self.soil
    }

    /// Number of species.
    pub fn len(&self) -> usize {
        self.species.len()
    }

    /// Whether there are no species (never true for a loaded registry).
    pub fn is_empty(&self) -> bool {
        self.species.is_empty()
    }

    /// The species with this id.
    pub fn get(&self, id: SpeciesId) -> Option<&PlantSpecies> {
        self.species.get(id.index())
    }

    /// Id of the species called `name`.
    pub fn id_of(&self, name: &str) -> Option<SpeciesId> {
        self.by_name.get(name).copied()
    }

    /// The species in id order.
    pub fn species(&self) -> &[PlantSpecies] {
        &self.species
    }

    /// Iterates `(id, species)` in id order.
    pub fn iter(&self) -> impl Iterator<Item = (SpeciesId, &PlantSpecies)> {
        self.species
            .iter()
            .enumerate()
            .map(|(i, s)| (SpeciesId(i as u16), s))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bundled() -> (String, MaterialRegistry) {
        let text = std::fs::read_to_string(PlantRegistry::bundled_path()).expect("plants.ron");
        (text, MaterialRegistry::load_bundled().expect("materials"))
    }

    #[test]
    fn bark_layers_follow_the_order_of_all() {
        for (i, s) in BarkStyle::ALL.into_iter().enumerate() {
            assert_eq!(usize::from(s.layer()), i);
        }
        assert_eq!(BarkStyle::default(), BarkStyle::Furrowed);
    }

    #[test]
    fn the_bundled_trees_carry_bark_and_season_data() {
        let (text, mats) = bundled();
        let plants = PlantRegistry::parse(&text, Path::new("plants.ron"), &mats).expect("plants");
        // Every woody form names its bark in the file, and either stays green or names its
        // autumn colour.
        let trees = plants.species().iter().filter(|s| {
            s.morphology
                .as_ref()
                .is_some_and(|m| m.form == GrowthForm::Tree)
        });
        let mut styles = std::collections::BTreeSet::new();
        for s in trees {
            assert!(s.evergreen != s.autumn_tint_srgb.is_some(), "{}", s.name);
            styles.insert(s.bark_style.layer());
        }
        assert_eq!(styles.len(), BarkStyle::ALL.len(), "every style is used");
        assert!(
            plants
                .species()
                .iter()
                .any(|s| s.blossom_tint_srgb.is_some())
        );
    }

    #[test]
    fn season_fields_are_optional_and_checked() {
        let (text, mats) = bundled();
        let parse = |t: &str| PlantRegistry::parse(t, Path::new("plants.ron"), &mats);
        // Files without the visual fields keep loading, with the defaults.
        let old: String = text
            .lines()
            .filter(|l| {
                ![
                    "bark_style:",
                    "evergreen:",
                    "autumn_tint_srgb:",
                    "blossom_tint_srgb:",
                ]
                .iter()
                .any(|k| l.trim_start().starts_with(k))
            })
            .map(|l| format!("{l}\n"))
            .collect();
        let plants = parse(&old).expect("old files load");
        assert!(plants.species().iter().all(|s| {
            s.bark_style == BarkStyle::Furrowed
                && !s.evergreen
                && s.autumn_tint_srgb.is_none()
                && s.blossom_tint_srgb.is_none()
        }));
        // An evergreen does not turn, and unknown bark is an error.
        let both = text.replacen(
            "evergreen: true,",
            "evergreen: true, autumn_tint_srgb: Some((1, 2, 3)),",
            1,
        );
        assert!(parse(&both).is_err());
        assert!(parse(&text.replacen("bark_style: Scaly", "bark_style: Velvet", 1)).is_err());
    }
}
