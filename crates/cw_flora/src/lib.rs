//! Parametric botanical architecture: grows the branching skeleton of a plant from the
//! [`PlantMorphology`](cw_data::PlantMorphology) of its species and rasterizes it into voxels.
//!
//! Nothing here names a species; every shape is data (`assets/data/plants.ron`). The pipeline is
//! [`generate_skeleton`] (axes, whorls, gravitropism, pipe-model radii, environment response),
//! [`voxelize`] (tapered wood capsules and foliage tufts) and [`stamp_into_world`].

mod env;
mod skeleton;
#[cfg(test)]
mod tests;
mod voxel;

pub use env::{EnvFactors, PlantExtent, plant_extent};
pub use skeleton::{BranchSegment, PlantSkeleton, generate_skeleton};
pub use voxel::{PlantMaterials, stamp_into_world, voxelize};
