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

    /// Elevation of the surface water over the voxel column `(voxel_x, voxel_z)` in voxel
    /// heights (the same unit as the voxel y coordinate: the top face of voxel `y` is at `y + 1`),
    /// `None` where the column is not submerged. A column counts as submerged when the water
    /// stands more than a tenth of a voxel (1 cm) deep over its ground; shallower films are
    /// rain and runoff, not standing water. The default is no surface water.
    fn water_surface_at_voxel(&self, _voxel_x: i32, _voxel_z: i32) -> Option<f32> {
        None
    }

    /// A fingerprint of everything the field says about the voxel columns `x0..x1` by `z0..z1`
    /// (absolute voxel coordinates, maxima exclusive): saturation and surface water. Two calls
    /// that return the same value saw the same data there (up to the collisions of a 64-bit
    /// hash). `None` when the field cannot fingerprint itself, which tells callers not to
    /// cache anything derived from it; that is the default.
    fn columns_signature(&self, _x0: i32, _z0: i32, _x1: i32, _z1: i32) -> Option<u64> {
        None
    }

    /// An immutable copy of the field as it is now, cheap to query from many threads (no
    /// locks): fields that are replaced between ticks return the current version here, and
    /// readers take it once per tick. The default is no copy (the field itself is queried).
    fn frozen(&self) -> Option<std::sync::Arc<dyn SoilMoisture>> {
        None
    }
}

/// A field with the same saturation everywhere (tests, scripted scenes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstantMoisture(pub f32);

impl SoilMoisture for ConstantMoisture {
    fn columns_signature(&self, _x0: i32, _z0: i32, _x1: i32, _z1: i32) -> Option<u64> {
        Some(u64::from(self.0.to_bits()))
    }

    fn saturation_at_voxel(&self, _voxel_x: i32, _voxel_z: i32) -> Option<f32> {
        Some(self.0)
    }
}
