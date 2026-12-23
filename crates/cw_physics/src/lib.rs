//! Rigid-body debris on rapier3d (PLAN section 5, subsystem 10).
//!
//! A [`PhysicsWorld`] holds bodies made of voxel clusters and cached static colliders for the
//! voxel terrain around them. No rapier type appears in the public API. A body keeps its
//! voxels (exact values) body-locally so it can be written back onto the grid with
//! [`PhysicsWorld::plan_revoxelise`] once it has settled.
//!
//! Determinism: rapier is built with `enhanced-determinism` and without `parallel`; the world
//! is single-threaded and iterates bodies and terrain chunks in sorted order.

pub mod character;
mod error;
mod greedy;
mod grid;
mod obstacle;
mod placement;
mod terrain;
mod world;

pub use character::{
    CharacterInput, CharacterParams, CharacterState, Crush, Immersion, MaterialClass,
    MaterialClasses, NoWater, StepReport, Support, VoxelWater, WaterPort, step_character,
};
pub use error::PhysicsError;
pub use greedy::{CellBox, greedy_boxes};
pub use grid::{BodyGrid, BodyRayHit};
pub use obstacle::BodyObstacle;
pub use placement::{MAX_PLACEMENT_SEARCH_RADIUS, Placement, place_voxels};
pub use terrain::{chunk_boxes, chunk_signature};
pub use world::{
    ANGULAR_DAMPING_PER_S, BodyDig, BodyId, BodyPick, BodyPiece, BodyPose, BodyState, BodyVoxel,
    FRICTION_COEFFICIENT, GRAVITY_M_S2, Impact, LocalBox, MAX_BODY_EXTENT_VOXELS, MAX_BODY_VOXELS,
    MAX_COLLIDER_BOXES, PhysicsStats, PhysicsWorld, PlayerCapsule, PlayerHit,
    RESTITUTION_COEFFICIENT, SLEEP_AFTER_S, SLEEP_SPEED_M_S, SUBSTEPS_PER_TICK, TERRAIN_KEEP_TICKS,
    voxel_signature,
};
