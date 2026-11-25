//! Units and conversions of the hydro window (ADR 0003).
//!
//! Water volume is counted in **hydro units** (`HU`): 1 um of depth over one 0.4 m cell,
//! 1.6e-7 m^3. The 8-bit `aux` fill level of a voxel is 1/255 of 1e-3 m^3 = 24.51 HU, which is
//! not an integer, so exchanges with voxels are counted in `W` = 1/255 HU (a voxel of fill `f`
//! is exactly `6250 f` W).

use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};

/// Voxel columns along one side of a hydro cell.
pub const CELL_VOXELS: i32 = 4;
/// Hydro cells along one side of a chunk (32 / 4).
pub const CELLS_PER_CHUNK: i32 = CHUNK_SIZE / CELL_VOXELS;
/// Edge length of a voxel in metres as a double (`VOXEL_SIZE_M` is an `f32`).
pub const VOXEL_SIZE_M64: f64 = 0.1;
const _: () = assert!((VOXEL_SIZE_M as f64 - VOXEL_SIZE_M64).abs() < 1.0e-7);
/// Edge length of a hydro cell in metres.
pub const CELL_SIZE_M: f64 = CELL_VOXELS as f64 * VOXEL_SIZE_M64;
/// Edge length of a voxel in micrometres.
pub const VOXEL_UM: i32 = 100_000;
/// Surface water more than this deep (a tenth of a voxel, 1 cm) over the ground of a cell counts
/// as standing water: the cell is submerged. Shallower films are rain and runoff. Keep in sync
/// with `SUBMERGED_UM` in `hydro.wgsl` and `hydro_sediment.wgsl`.
pub const SUBMERGED_DEPTH_UM: i32 = VOXEL_UM / 10;
/// Cubic metres in one hydro unit: 1 um of depth over one cell (0.16 m^2).
pub const HU_M3: f64 = CELL_SIZE_M * CELL_SIZE_M * 1.0e-6;
/// `W` units (1/255 HU) in one HU.
pub const W_PER_HU: u64 = 255;
/// `W` units in one step of the 8-bit voxel fill level: a full voxel (1e-3 m^3) is
/// `255 * 6250` W, i.e. 6250 HU.
pub const W_PER_FILL: u64 = 6250;
/// Fill level of a full liquid voxel.
pub const FULL_FILL: u8 = 255;
/// Standard gravity in m/s^2 (CGPM 1901).
pub const GRAVITY_M_S2: f64 = 9.806_65;
/// Face flux (HU/s) to discharge per unit width (m^2/s): `HU_M3 / cell width`.
pub const FLUX_TO_UNIT_WIDTH: f64 = HU_M3 / CELL_SIZE_M;

/// Hydro cell containing the world position `x_m` (metres).
pub fn cell_of_m(x_m: f64) -> i32 {
    (x_m / CELL_SIZE_M).floor() as i32
}

/// Volume of `hu` hydro units in cubic metres.
pub fn hu_to_m3(hu: u64) -> f64 {
    hu as f64 * HU_M3
}

/// Hydro units in `m3` cubic metres (rounded to nearest).
pub fn m3_to_hu(m3: f64) -> u64 {
    (m3 / HU_M3).round().max(0.0) as u64
}

/// Fill level of a liquid voxel's `aux` byte: 0 means full (generated and placed water).
pub fn fill_of_aux(aux: u8) -> u8 {
    if aux == 0 { FULL_FILL } else { aux }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_relations() {
        assert!((HU_M3 - 1.6e-7).abs() < 1e-18);
        // A full voxel is 6250 HU.
        let voxel_m3 = VOXEL_SIZE_M64.powi(3);
        assert!((voxel_m3 / HU_M3 - W_PER_FILL as f64).abs() < 1e-6);
        assert_eq!(CELLS_PER_CHUNK, 8);
        assert_eq!(cell_of_m(0.39), 0);
        assert_eq!(cell_of_m(-0.01), -1);
        assert_eq!(m3_to_hu(hu_to_m3(12345)), 12345);
        assert_eq!(fill_of_aux(0), 255);
        assert_eq!(fill_of_aux(17), 17);
    }
}
