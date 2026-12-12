//! Root reinforcement of the soil as a read-only field that the plants publish and that granular
//! matter and the hydro erosion read (M7a task D). Like [`crate::SoilMoisture`], the trait lives
//! below all three crates so none depends on another.

/// Added cohesion of the soil per voxel column from plant roots, in pascals, and the depth the
/// roots reach. Implementations must be deterministic: a value may only change between
/// simulation ticks, never during one.
pub trait RootCohesion: Send + Sync {
    /// Cohesion in Pa that the roots add to intact soil under the voxel column
    /// `(voxel_x, voxel_z)` (absolute voxel coordinates), `0.0` where there are no roots.
    fn cohesion_pa_at_voxel(&self, voxel_x: i32, voxel_z: i32) -> f32;

    /// Depth in m below the ground surface down to which the roots of the column
    /// `(voxel_x, voxel_z)` act. Zero means "not specified": the cohesion then applies at every
    /// depth (a source that only knows the cohesion).
    fn root_depth_m_at_voxel(&self, _voxel_x: i32, _voxel_z: i32) -> f32 {
        0.0
    }

    /// A fingerprint of the roots over the voxel columns `x0..x1` by `z0..z1` (absolute voxel
    /// coordinates, maxima exclusive). Two calls that return the same value saw the same data
    /// there (up to the collisions of a 64-bit hash); the value may also change without the
    /// data changing (coarser than the region). `None` when the field cannot fingerprint itself,
    /// which tells callers not to cache anything derived from it; that is the default.
    fn columns_signature(&self, _x0: i32, _z0: i32, _x1: i32, _z1: i32) -> Option<u64> {
        None
    }

    /// An immutable copy of the field as it is now, cheap to query from many threads (no
    /// locks). Fields that are replaced between ticks return the current version here, and
    /// readers take it once per tick. The default is no copy (the field itself is queried).
    fn frozen(&self) -> Option<std::sync::Arc<dyn RootCohesion>> {
        None
    }
}

/// A field with the same cohesion and root depth everywhere (tests, scripted scenes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstantRootCohesion(
    /// Cohesion in Pa.
    pub f32,
    /// Root depth in m (0 for no depth limit).
    pub f32,
);

impl RootCohesion for ConstantRootCohesion {
    fn cohesion_pa_at_voxel(&self, _voxel_x: i32, _voxel_z: i32) -> f32 {
        self.0
    }

    fn root_depth_m_at_voxel(&self, _voxel_x: i32, _voxel_z: i32) -> f32 {
        self.1
    }

    fn columns_signature(&self, _x0: i32, _z0: i32, _x1: i32, _z1: i32) -> Option<u64> {
        Some(u64::from(self.0.to_bits()) << 32 | u64::from(self.1.to_bits()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_field_is_uniform_and_fingerprints_its_values() {
        let a = ConstantRootCohesion(5000.0, 1.0);
        assert_eq!(a.cohesion_pa_at_voxel(-7, 3), 5000.0);
        assert_eq!(a.root_depth_m_at_voxel(9, 9), 1.0);
        assert_ne!(
            a.columns_signature(0, 0, 1, 1),
            ConstantRootCohesion(5000.0, 2.0).columns_signature(0, 0, 1, 1)
        );
        assert!(a.frozen().is_none());
    }
}
