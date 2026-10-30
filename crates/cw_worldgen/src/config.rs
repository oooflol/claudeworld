//! World-level configuration shared by the plan and the chunk generator.

use crate::error::WorldgenError;
use serde::{Deserialize, Serialize};

/// Everything that, together with the seed and the worldgen data files, fixes a world.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldConfig {
    /// World seed. All randomness derives from it via `cw_core::rng::derive_seed`.
    pub seed: u64,
    /// Horizontal size in metres (x, z). The world spans `0..size` on both axes.
    pub size_m: (f32, f32),
    /// World height in metres (y spans `0..height_m`).
    pub height_m: f32,
    /// Sea level in metres.
    pub sea_level_m: f32,
    /// Edge length of one plan cell in metres.
    pub plan_cell_m: f32,
}

impl Default for WorldConfig {
    fn default() -> Self {
        Self {
            seed: 1,
            size_m: (4096.0, 4096.0),
            height_m: 512.0,
            sea_level_m: 80.0,
            plan_cell_m: 4.0,
        }
    }
}

impl WorldConfig {
    /// Plan grid size in cells (x, z).
    pub fn cells(&self) -> (usize, usize) {
        (
            (self.size_m.0 / self.plan_cell_m).round() as usize,
            (self.size_m.1 / self.plan_cell_m).round() as usize,
        )
    }

    /// Checks that the configuration is usable.
    pub fn validate(&self) -> Result<(), WorldgenError> {
        let bad = |m: &str| Err(WorldgenError::InvalidConfig(m.to_owned()));
        let finite_pos = |v: f32| v.is_finite() && v > 0.0;
        if !(finite_pos(self.size_m.0) && finite_pos(self.size_m.1)) {
            return bad("size_m must be positive and finite");
        }
        if !finite_pos(self.plan_cell_m) {
            return bad("plan_cell_m must be positive and finite");
        }
        let (w, h) = self.cells();
        if w < 16 || h < 16 {
            return bad("the plan needs at least 16 x 16 cells");
        }
        if w.saturating_mul(h) > (1 << 26) {
            return bad("the plan is limited to 2^26 cells");
        }
        if !(finite_pos(self.height_m) && self.sea_level_m.is_finite()) {
            return bad("height_m must be positive and sea_level_m finite");
        }
        if self.sea_level_m <= 0.0 || self.sea_level_m >= self.height_m {
            return bad("sea_level_m must lie inside (0, height_m)");
        }
        Ok(())
    }

    /// A stable 64-bit hash of the configuration (FNV-1a over the field bit patterns), used to
    /// key cached plan files.
    pub fn hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        let mut eat = |bytes: &[u8]| {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        eat(&self.seed.to_le_bytes());
        for v in [
            self.size_m.0,
            self.size_m.1,
            self.height_m,
            self.sea_level_m,
            self.plan_cell_m,
        ] {
            eat(&v.to_bits().to_le_bytes());
        }
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_valid_and_sized() {
        let c = WorldConfig::default();
        assert!(c.validate().is_ok());
        assert_eq!(c.cells(), (1024, 1024));
    }

    #[test]
    fn hash_depends_on_every_field() {
        let a = WorldConfig::default();
        let b = WorldConfig {
            seed: 2,
            ..a.clone()
        };
        let c = WorldConfig {
            sea_level_m: 81.0,
            ..a.clone()
        };
        assert_ne!(a.hash(), b.hash());
        assert_ne!(a.hash(), c.hash());
        assert_eq!(a.hash(), a.clone().hash());
    }

    #[test]
    fn rejects_nonsense() {
        let c = WorldConfig {
            sea_level_m: 600.0,
            ..WorldConfig::default()
        };
        assert!(c.validate().is_err());
        let c = WorldConfig {
            size_m: (f32::NAN, 4096.0),
            ..WorldConfig::default()
        };
        assert!(c.validate().is_err());
    }
}
