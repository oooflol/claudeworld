//! Foundation types shared by every Claudeworld crate: world-scale constants, coordinate
//! newtypes, deterministic RNG, simulation time and typed ids.
//!
//! This crate sits at the bottom of the layering and must stay light on dependencies.

pub mod consts;
pub mod coords;
pub mod ids;
pub mod rng;
pub mod time;

pub use glam;
