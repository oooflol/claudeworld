//! World generation.
//!
//! Two stages: the [`WorldPlan`] (coarse 2D maps for the whole world: relief carved by
//! pre-aging erosion, rivers and lakes, climate, biomes, rock provinces, alluvium) and the
//! chunk generator (`PlanChunkSource`) that turns the plan into voxels for any chunk
//! independently. [`test_scene`] is the throwaway M1 scene kept for benchmarks.

pub mod chunk;
pub mod config;
pub mod data;
pub mod error;
pub mod grid;
pub mod lab;
pub mod noise;
pub mod plan;
pub mod test_scene;

pub use chunk::{
    FarGrids, Layer, OreBody, OreTonnage, PlanChunkSource, PropSpawn, SoilProps, TreeProxy,
    factor_of_safety, stable_stack,
};
pub use config::WorldConfig;
pub use data::{WorldgenData, worldgen_dir};
pub use error::WorldgenError;
pub use grid::Grid;
pub use lab::{
    LAB_HEIGHT_M, LAB_SIZE_M, LabPlantSite, generate_lab, showcase_sites, terrain::LabTerrain,
};
pub use plan::{FLAG_CHANNEL, FLAG_LAKE, FLAG_OCEAN, FLAG_RIVER, PlanSummary, WorldPlan};
pub use test_scene::{DEFAULT_SIZE_M, generate};
