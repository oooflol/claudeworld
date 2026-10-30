//! WGSL sources. The shader files live in `assets/shaders/` and are embedded at compile time.
//! A header with constants generated from [`crate::layout`] is prepended so the CPU and GPU
//! views of the pool layout cannot disagree.

use crate::layout::{GRID_MATERIAL_MASK, GRID_SOLID_FLAG, SLOT_WORDS};

const COMMON: &str = include_str!("../../../assets/shaders/common.wgsl");
const PRIMARY: &str = include_str!("../../../assets/shaders/primary.wgsl");
const LIGHTING: &str = include_str!("../../../assets/shaders/lighting.wgsl");
/// Source of the present pass (standalone, no shared header).
pub const PRESENT: &str = include_str!("../../../assets/shaders/present.wgsl");

/// Constants every voxel shader needs, generated from the Rust layout definitions.
pub fn header() -> String {
    format!(
        "const SLOT_WORDS: u32 = {SLOT_WORDS}u;\n\
         const SOLID_FLAG: u32 = {GRID_SOLID_FLAG:#x}u;\n\
         const MATERIAL_MASK: u32 = {GRID_MATERIAL_MASK:#x}u;\n\n"
    )
}

/// Full source of the primary-ray pass.
pub fn primary() -> String {
    format!("{}{COMMON}\n{PRIMARY}", header())
}

/// Full source of the lighting pass.
pub fn lighting() -> String {
    format!("{}{COMMON}\n{LIGHTING}", header())
}
