//! Error types for data loading.

use std::path::PathBuf;
use thiserror::Error;

/// Why a material definition was rejected.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum ValidationKind {
    /// The name is empty or not lowercase snake_case.
    #[error("name must be non-empty snake_case")]
    BadName,
    /// Another material with the same name was already defined.
    #[error("duplicate material name (first defined in {first_file})")]
    DuplicateName {
        /// File containing the first definition.
        first_file: String,
    },
    /// Density is zero, negative or not finite.
    #[error("density must be positive, got {0} kg/m3")]
    NonPositiveDensity(f32),
    /// A thermal property is out of its physical range.
    #[error("invalid thermal property: {0}")]
    BadThermal(String),
    /// Solid and granular materials need a hardness.
    #[error("hardness_mohs is required for solid and granular materials")]
    MissingHardness,
    /// Hardness is outside the Mohs scale.
    #[error("hardness_mohs must be within 0..=10, got {0}")]
    BadHardness(f32),
    /// A granular material has no `granular` group.
    #[error("granular group is required for granular materials")]
    MissingGranular,
    /// A non-granular material has a `granular` group.
    #[error("granular group is only allowed for granular materials")]
    UnexpectedGranular,
    /// A granular parameter is out of range.
    #[error("invalid granular property: {0}")]
    BadGranular(String),
    /// Angle of repose is not strictly between 0 and 90 degrees.
    #[error("angle_of_repose_deg must be within (0, 90), got {0}")]
    BadAngleOfRepose(f32),
    /// A solid material has no `strength` group.
    #[error("strength group is required for solid materials")]
    MissingStrength,
    /// A non-solid material has a `strength` group.
    #[error("strength group is only allowed for solid materials")]
    UnexpectedStrength,
    /// A strength value is not a positive finite number.
    #[error("invalid strength: {0}")]
    BadStrength(String),
    /// A solid has no `hydraulic` group.
    #[error("hydraulic group is required for solid materials")]
    MissingHydraulic,
    /// A non-solid material has a `hydraulic` group.
    #[error("hydraulic group is only allowed for solid materials")]
    UnexpectedHydraulic,
    /// A conductivity or porosity is out of range.
    #[error("invalid hydraulic property: {0}")]
    BadHydraulic(String),
    /// A surface detail value is out of range.
    #[error("invalid surface detail: {0}")]
    BadDetail(String),
    /// An optical value of a transparent material is out of range.
    #[error("invalid optics: {0}")]
    BadOptics(String),
    /// An electrical property is out of range or on a non-solid.
    #[error("invalid electrical properties: {0}")]
    BadElectrical(String),
    /// Melting point is not below boiling point.
    #[error("melting point {melting_k} K must be below boiling point {boiling_k} K")]
    MeltingNotBelowBoiling {
        /// Melting point in kelvin.
        melting_k: f32,
        /// Boiling point in kelvin.
        boiling_k: f32,
    },
    /// Composition mass fractions are invalid or do not sum to 1 within tolerance.
    #[error("composition must have fractions in (0, 1] summing to 1 +- 0.01, got sum {0}")]
    BadComposition(f32),
    /// The element list names an unknown element, has a fraction outside (0, 1] or sums above 1.
    #[error("invalid elements: {0}")]
    BadElements(String),
    /// The food energy is not positive, or the material has no elements to burn.
    #[error("invalid food: {0}")]
    BadFood(String),
}

/// Errors from loading data definitions.
#[derive(Debug, Error)]
pub enum DataError {
    /// A file or directory could not be read.
    #[error("cannot read {}: {source}", path.display())]
    Io {
        /// The path that failed.
        path: PathBuf,
        /// Underlying error.
        source: std::io::Error,
    },
    /// A file is not valid RON for the schema.
    #[error("cannot parse {}: {source}", path.display())]
    Parse {
        /// The offending file.
        path: PathBuf,
        /// Underlying RON error with position.
        source: Box<ron::error::SpannedError>,
    },
    /// A material definition failed validation.
    #[error("{} (material `{material}`): {kind}", file.display())]
    Invalid {
        /// File containing the definition.
        file: PathBuf,
        /// Name of the material.
        material: String,
        /// What is wrong.
        kind: ValidationKind,
    },
    /// `roasts_to` names something that cannot come of the food.
    #[error("material `{material}`: {message}")]
    BadRoasting {
        /// Raw food.
        material: String,
        /// What is wrong.
        message: String,
    },
    /// A material names a phase product that does not exist or leads in a circle.
    #[error("material `{material}`: {message}")]
    BadPhaseProduct {
        /// Name of the material.
        material: String,
        /// What is wrong.
        message: String,
    },
    /// A photoscan texture set definition is invalid (see `texture_sets.ron`).
    #[error("texture set `{set}`: {message}")]
    BadTextureSet {
        /// Name of the set, or of the material that references an unknown one.
        set: String,
        /// What is wrong.
        message: String,
    },
    /// The cloud layer data is invalid (see `clouds.ron`).
    #[error("clouds: {0}")]
    BadClouds(String),
    /// A scatter rule is invalid (see `scatter.ron`).
    #[error("scatter rule `{rule}`: {message}")]
    BadScatter {
        /// Name of the rule.
        rule: String,
        /// What is wrong.
        message: String,
    },
    /// The required `air` material is not defined.
    #[error("material `air` is required but was not found in {}", dir.display())]
    MissingAir {
        /// Directory that was loaded.
        dir: PathBuf,
    },
    /// More materials than a packed voxel can address.
    #[error("too many materials ({0}); at most {max} are supported (12-bit ids)", max = cw_core::consts::MAX_MATERIALS)]
    TooManyMaterials(usize),
}
