//! Units, ranges and constants of the atmosphere window (ADR 0005).
//!
//! All state is integer on the GPU:
//!
//! | Quantity | Unit | Range of a `u32` |
//! |---|---|---|
//! | amount of one species in a cell | 1 umol (`MOLE_UNIT_MOL`) | 4.29e9 umol = 4290 mol; a full 0.512 m3 cell holds 21.7 mol (2.2e7 units) at 1 atm and 288 K, so up to about 190 atm |
//! | internal energy of the gas of a cell | 1 mJ (`ENERGY_UNIT_J`) | 4.29e6 J; the energy of a full cell is `P V / (gamma - 1)` = 1.3e5 J at 1 atm, independent of the temperature, so up to about 33 atm |
//!
//! 0 K to 3000 K at up to 10 atm therefore fits (the energy limit binds first: 10 atm is 1.3e6 J
//! = 1.3e9 units). Values that would pass the range are **saturated** (the flux is cut so that no
//! cell wraps; the cut is counted, logged as a warning, and conservation stays exact).

use cw_core::consts::BRICK_SIZE;

/// Voxels along one side of an atmosphere cell: one brick.
pub const CELL_VOXELS: i32 = BRICK_SIZE;
/// Edge length of a cell in metres.
pub const CELL_SIZE_M: f64 = 0.8;
/// Gas volume of one voxel in m3.
pub const VOXEL_VOLUME_M3: f64 = 1.0e-3;
/// Cells along one side of an activity tile.
pub const TILE_CELLS: u32 = 8;
/// Cells along one side of a chunk (32 voxels / 8).
pub const CELLS_PER_CHUNK: i32 = 4;
/// One unit of the species amounts, in mol.
pub const MOLE_UNIT_MOL: f64 = 1.0e-6;
/// One unit of the gas energy, in joules.
pub const ENERGY_UNIT_J: f64 = 1.0e-3;
/// Standard gravity in m/s2 (CGPM 1901).
pub const GRAVITY_M_S2: f64 = 9.806_65;
/// Seconds per tick.
pub const TICK_DT_S: f64 = 0.05;

/// The cell containing the world coordinate `m` (metres) on one axis.
pub fn cell_of_m(m: f64) -> i32 {
    (m / CELL_SIZE_M).floor() as i32
}

/// Gas volume in m3 of `voxels` gas voxels.
pub fn volume_m3(voxels: u32) -> f64 {
    f64::from(voxels) * VOXEL_VOLUME_M3
}

/// Joules in `units` of gas energy.
pub fn energy_j(units: u64) -> f64 {
    units as f64 * ENERGY_UNIT_J
}

/// Moles in `units` of a species amount.
pub fn moles(units: u64) -> f64 {
    units as f64 * MOLE_UNIT_MOL
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_relations() {
        assert_eq!(CELLS_PER_CHUNK * CELL_VOXELS, 32);
        assert!((CELL_SIZE_M - f64::from(CELL_VOXELS) * 0.1).abs() < 1e-12);
        assert_eq!(cell_of_m(0.79), 0);
        assert_eq!(cell_of_m(-0.01), -1);
        // A full cell at 1 atm and 288 K fits comfortably in a u32 amount.
        let n_umol = 101_325.0 * volume_m3(512) / (8.314 * 288.0) / MOLE_UNIT_MOL;
        assert!(n_umol > 2.0e7 && n_umol < 2.4e7);
    }
}
