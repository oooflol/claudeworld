//! Soil moisture as a read-only field that one subsystem publishes and others consume (M4: the
//! hydro window publishes it, granular matter reads it for the strength of wet slopes).
//!
//! The trait lives here, below both subsystem crates, so neither depends on the other.

/// Relative saturation of the soil store, `0.0` (dry) to `1.0` (all pores full), per voxel
/// column. Implementations must be deterministic: the value for a column may only change
/// between simulation ticks, never during one.
pub trait SoilMoisture: Send + Sync {
    /// Saturation of the soil under the voxel column `(voxel_x, voxel_z)` (absolute voxel
    /// coordinates), `None` where the field has no data (outside the hydro window, over
    /// unloaded chunks). Callers treat `None` as dry.
    fn saturation_at_voxel(&self, voxel_x: i32, voxel_z: i32) -> Option<f32>;
}

/// A field with the same saturation everywhere (tests, scripted scenes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstantMoisture(pub f32);

impl SoilMoisture for ConstantMoisture {
    fn saturation_at_voxel(&self, _voxel_x: i32, _voxel_z: i32) -> Option<f32> {
        Some(self.0)
    }
}
