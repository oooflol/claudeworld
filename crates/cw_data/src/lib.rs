//! Data-driven registries. Game content (materials today; gases, reactions and species later)
//! lives in RON files under `assets/data/` and is loaded and validated here.

pub mod animal;
pub mod clouds;
pub mod error;
pub mod gas;
pub mod machine;
pub mod material;
pub mod needs;
pub mod plant;
pub mod player;
pub mod reaction;
pub mod recipes;
pub mod registry;
pub mod scatter;
pub mod stamp;
pub mod texture_set;
pub mod tools;

pub use animal::{
    AnimalBody, AnimalId, AnimalRegistry, AnimalSpecies, AnimalsError, AnimalsFile, Diet, GaitKind,
    QuadrupedAnatomy,
};
pub use clouds::CloudsData;
pub use error::{DataError, ValidationKind};
pub use gas::{
    AIR_VISCOSITY_PA_S, GAS_CONSTANT_J_MOLK, Gas, GasError, GasId, GasKind, GasRegistry,
    GasValidation, MAX_GAS_SPECIES, MAX_MASS_EXTINCTION_M2_KG, Particle, atomic_mass_g_mol,
};
pub use machine::{MachineDef, MachineError, MachineRegistry, MachineRole};
pub use material::{
    DEFAULT_EMISSIVITY, DetailPattern, ElectricalProps, Granular, Hydraulic,
    MAX_LUMINOUS_EFFICACY_LM_PER_W, Magnus, Material, MicroShape, Optics, Phase, Roasting,
    Strength, SurfaceDetail, Thermal,
};
pub use needs::{
    ActivityFactors, AirData, ExposureData, FoodData, HealthData, HeatData, MetabolismData,
    NeedsData, ReserveData, SmokeData, ToxinData, WaterData,
};
pub use plant::{
    BarkStyle, CELL_AREA_M2, GrowthForm, PlantMorphology, PlantRegistry, PlantSpecies, PlantsError,
    PlantsFile, PollutionData, SoilData, SpeciesId,
};
pub use player::{
    BodyData, CarryData, DebrisData, InjuryData, MovementData, PlayerData, PlayerDataError,
};
pub use reaction::{
    ProcessReaction, Reaction, ReactionError, ReactionRegistry, Respiration, Rule, Stoichiometry,
};
pub use recipes::{
    PartKind, RecipeDef, RecipeInput, RecipeOutput, RecipeTime, RecipesData, RecipesError,
};
pub use registry::{MaterialRegistry, voxel_mass_mg};
pub use scatter::{
    MAX_CLUSTER_COUNT, MAX_CLUSTER_RADIUS_M, MAX_NEAR_M, MAX_STYLE_LAYERS, MIN_PHYSICAL_SCALE,
    PhysicalProp, ResolvedPickup, ResolvedScatterRule, ScatterKind, ScatterPickup, ScatterRegistry,
    ScatterRule,
};
pub use stamp::{FACETED_ROCK_VARIANTS, FacetedRock, PropStamp, StampShape};
pub use texture_set::{TextureSetDef, TextureSetRegistry, TextureSource};
pub use tools::{
    HandDef, MAX_CHOP_RADIUS_M, MAX_FOOTPRINT_VOXELS, MIN_CHOP_RADIUS_M, MaterialRole, ToolAction,
    ToolDef, ToolsData, ToolsError,
};

use std::path::PathBuf;

/// Returns the workspace `assets/` directory.
///
/// Resolved at compile time from `CARGO_MANIFEST_DIR` of this crate (`<root>/crates/cw_data`),
/// i.e. two levels up. That is correct for `cargo run` and `cargo test` during development;
/// a packaged build will need an explicit asset path (not needed before M9).
pub fn assets_dir() -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest
        .ancestors()
        .nth(2)
        .map_or_else(|| manifest.join("assets"), |root| root.join("assets"))
}

/// Returns the directory holding material definition files.
pub fn materials_dir() -> PathBuf {
    assets_dir().join("data").join("materials")
}
