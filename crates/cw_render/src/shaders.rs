//! WGSL sources. The shader files live in `assets/shaders/` and are embedded at compile time.
//! A header with constants generated from [`crate::layout`] is prepended so the CPU and GPU
//! views of the pool layout cannot disagree.

use crate::layout::{
    BLOCK_WORDS, BURNING_FILL_CODE, CHUNK_UNIFORM_FLAG, CHUNK_UNLOADED_FLAG, DENSE_WORDS,
    DESC_DENSE_FLAG, DESC_LIQUID_FLAG, DESC_SOLID_MASK, DESC_SURFACE_SHIFT, FILL_SHIFT,
    GRID_MATERIAL_MASK, GRID_SOLID_FLAG, SLOT_DESC_OFFSET, SLOT_INDEX_OFFSET,
    SLOT_MID_INDEX_OFFSET, SLOT_MID_MASK_OFFSET, SLOT_PALETTE_OFFSET, SLOT_WORDS,
};
use crate::shader_files::ShaderFiles;

/// `common.wgsl` followed by `micro_voxels.wgsl` (the traversal calls the micro-voxel functions).
const COMMON: &str = concat!(
    include_str!("../../../assets/shaders/common.wgsl"),
    "\n",
    include_str!("../../../assets/shaders/micro_voxels.wgsl")
);
const PRIMARY: &str = include_str!("../../../assets/shaders/primary.wgsl");
const SHADOW: &str = include_str!("../../../assets/shaders/shadow.wgsl");
const LIGHTING: &str = include_str!("../../../assets/shaders/lighting.wgsl");
const TAA: &str = include_str!("../../../assets/shaders/taa.wgsl");
const DYNAMIC_BOUNDS: &str = include_str!("../../../assets/shaders/dynamic_bounds.wgsl");
const DYNAMIC: &str = include_str!("../../../assets/shaders/dynamic.wgsl");
const FAR: &str = include_str!("../../../assets/shaders/far.wgsl");
const WATER_GRID: &str = include_str!("../../../assets/shaders/water_grid.wgsl");
const WATER: &str = include_str!("../../../assets/shaders/water.wgsl");
const WATER_BLOCKS: &str = include_str!("../../../assets/shaders/water_blocks.wgsl");
const SMOKE_COMMON: &str = include_str!("../../../assets/shaders/smoke_common.wgsl");
const SMOKE_GRID: &str = include_str!("../../../assets/shaders/smoke_grid.wgsl");
const SMOKE: &str = include_str!("../../../assets/shaders/smoke.wgsl");
const SMOKE_COMPOSITE: &str = include_str!("../../../assets/shaders/smoke_composite.wgsl");
const WATER_SHADE: &str = include_str!("../../../assets/shaders/water_shade.wgsl");

/// The embedded sources of the reloadable passes.
pub(crate) fn embedded_files() -> ShaderFiles {
    ShaderFiles::from_parts([
        COMMON,
        PRIMARY,
        FAR,
        SHADOW,
        LIGHTING,
        WATER_GRID,
        WATER,
        WATER_SHADE,
    ])
}

/// Constants every voxel shader needs, generated from the Rust layout definitions.
pub fn header() -> String {
    format!(
        "const SLOT_WORDS: u32 = {SLOT_WORDS}u;\n\
         const PALETTE_OFFSET: u32 = {SLOT_PALETTE_OFFSET}u;\n\
         const INDEX_OFFSET: u32 = {SLOT_INDEX_OFFSET}u;\n\
         const DESC_OFFSET: u32 = {SLOT_DESC_OFFSET}u;\n\
         const DENSE_WORDS: u32 = {DENSE_WORDS}u;\n\
         const MID_MASK_OFFSET: u32 = {SLOT_MID_MASK_OFFSET}u;\n\
         const MID_INDEX_OFFSET: u32 = {SLOT_MID_INDEX_OFFSET}u;\n\
         const DESC_LIQUID_FLAG: u32 = {DESC_LIQUID_FLAG:#x}u;\n\
         const DESC_DENSE_FLAG: u32 = {DESC_DENSE_FLAG:#x}u;\n\
         const DESC_SOLID_MASK: u32 = {DESC_SOLID_MASK:#x}u;\n\
         const DESC_SURFACE_SHIFT: u32 = {DESC_SURFACE_SHIFT}u;\n\
         const SOLID_FLAG: u32 = {GRID_SOLID_FLAG:#x}u;\n\
         const MATERIAL_MASK: u32 = {GRID_MATERIAL_MASK:#x}u;\n\
         const CHUNK_UNLOADED_FLAG: u32 = {CHUNK_UNLOADED_FLAG:#x}u;\n\
         const CHUNK_UNIFORM_FLAG: u32 = {CHUNK_UNIFORM_FLAG:#x}u;\n\
         const FILL_SHIFT: u32 = {FILL_SHIFT}u;\n\
         const BURNING_FILL_CODE: u32 = {BURNING_FILL_CODE}u;\n\
         const BLOCK_WORDS: u32 = {BLOCK_WORDS}u;\n\n"
    )
}

/// Full source of the primary-ray pass.
pub fn primary() -> String {
    embedded_files().primary()
}

/// Full source of the lighting pass.
pub fn lighting() -> String {
    embedded_files().lighting()
}

/// Full source of the water block pass (max water level per block of the hydro grid).
pub fn water_blocks() -> String {
    format!("{WATER_GRID}\n{WATER_BLOCKS}")
}

/// The hydro grid access and water surface march on their own (group 2 bindings 0 to 3), for
/// tests that append their own entry point.
pub fn water_library() -> String {
    format!("{WATER_GRID}\n{WATER}")
}

/// Full source of the far terrain pass (height field march for rays that left the window).
pub fn far() -> String {
    embedded_files().far()
}

/// Full source of the sun-shadow pass.
pub fn shadow() -> String {
    embedded_files().shadow()
}

/// Full source of the dynamic box pass (vertex and fragment entry points).
pub fn dynamic() -> String {
    format!("{}{COMMON}\n{DYNAMIC}", header())
}

/// Full source of the dynamic box bounds pass (compute).
pub fn dynamic_bounds() -> String {
    format!("{}{COMMON}\n{DYNAMIC_BOUNDS}", header())
}

/// Full source of the temporal resolve + present pass (vertex and fragment entry points).
pub fn taa() -> String {
    format!("{}{COMMON}\n{TAA}", header())
}

/// Full source of the smoke sweep and dilation (the atmosphere buffers to density and blocks).
pub fn smoke_grid() -> String {
    format!("{SMOKE_COMMON}\n{SMOKE_GRID}")
}

/// Full source of the smoke sun visibility and march passes.
pub fn smoke() -> String {
    format!("{}{COMMON}\n{SMOKE_COMMON}\n{SMOKE}", header())
}

/// Full source of the smoke composite pass.
pub fn smoke_composite() -> String {
    format!("{}{COMMON}\n{SMOKE_COMPOSITE}", header())
}
