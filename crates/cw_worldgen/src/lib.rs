//! World generation.
//!
//! For milestone M1 this crate only contains [`test_scene`], a throwaway procedural scene used
//! to exercise voxel storage and rendering. **M2 replaces it** with the real geology and terrain
//! generator.

pub mod test_scene;

pub use test_scene::{DEFAULT_SIZE_M, WorldgenError, generate};
