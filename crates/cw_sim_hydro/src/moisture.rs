//! The soil moisture of the hydro window as a CPU mirror, published to other subsystems
//! (granular matter reads it through [`cw_sim::SoilMoisture`]).
//!
//! The GPU packs the saturation of every cell into bytes every [`crate::MOISTURE_INTERVAL_TICKS`]
//! ticks; the result of tick `t` is read and published at the start of tick `t + 1` (like all
//! readbacks), so what a subsystem sees never depends on timing.
//!
//! The saturation is the true saturation of the soil store, whether or not water stands over
//! it. Next to it the grid carries the elevation of the surface water of the cells that are
//! submerged (depth over [`cw_sim::units::SUBMERGED_DEPTH_UM`]); consumers decide what
//! submergence means for strength (buoyancy, the thrust of the water on a face).

use cw_sim::SoilMoisture;
use cw_sim::units::{CELL_VOXELS, VOXEL_UM};
use std::sync::{Arc, PoisonError, RwLock};

/// Saturation (0..=255) of every cell of the window at one tick.
#[derive(Clone, Debug, Default)]
pub struct MoistureGrid {
    /// Absolute cell coordinates of local cell (0, 0).
    pub origin_cell: (i32, i32),
    /// Slot coordinates of local cell (0, 0).
    pub origin_slot: (u32, u32),
    /// Cells per side (0 for an empty grid).
    pub cells: u32,
    /// Saturation per slot (`z * cells + x`), 255 = all pores full.
    pub saturation: Vec<u8>,
    /// Elevation in um of the surface water per slot, [`NO_SURFACE_WATER`] where the cell is not
    /// submerged. Empty when the grid carries no water data.
    pub water_surface_um: Vec<i32>,
    /// Tick of the data.
    pub tick: u64,
}

/// The value of [`MoistureGrid::water_surface_um`] for a cell that is not submerged.
pub const NO_SURFACE_WATER: i32 = i32::MIN;

impl MoistureGrid {
    fn slot_of_cell(&self, cx: i32, cz: i32) -> Option<usize> {
        let n = self.cells as i32;
        let (lx, lz) = (cx - self.origin_cell.0, cz - self.origin_cell.1);
        if n == 0 || lx < 0 || lz < 0 || lx >= n || lz >= n {
            return None;
        }
        let sx = (lx + self.origin_slot.0 as i32) % n;
        let sz = (lz + self.origin_slot.1 as i32) % n;
        Some((sz * n + sx) as usize)
    }

    /// Elevation of the surface water in um over the cell `(cx, cz)`, `None` when the cell is
    /// outside the window or not submerged.
    pub fn water_surface_at_cell_um(&self, cx: i32, cz: i32) -> Option<i32> {
        let i = self.slot_of_cell(cx, cz)?;
        self.water_surface_um
            .get(i)
            .copied()
            .filter(|&w| w != NO_SURFACE_WATER)
    }

    /// Saturation of the cell with absolute coordinates `(cx, cz)`, `None` outside the window.
    pub fn saturation_at_cell(&self, cx: i32, cz: i32) -> Option<f32> {
        let i = self.slot_of_cell(cx, cz)?;
        self.saturation.get(i).map(|&v| f32::from(v) / 255.0)
    }
}

impl SoilMoisture for MoistureGrid {
    fn columns_signature(&self, x0: i32, z0: i32, x1: i32, z1: i32) -> Option<u64> {
        // The grid is constant over a cell: hash the cells that cover the columns.
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut put = |x: u64| {
            h = (h ^ x).wrapping_mul(0x0000_0100_0000_01b3);
            h ^= h >> 29;
        };
        for cz in z0.div_euclid(CELL_VOXELS)..=(z1 - 1).div_euclid(CELL_VOXELS) {
            for cx in x0.div_euclid(CELL_VOXELS)..=(x1 - 1).div_euclid(CELL_VOXELS) {
                match self.slot_of_cell(cx, cz) {
                    None => put(u64::MAX),
                    Some(i) => {
                        let s = self.saturation.get(i).copied().map_or(256, u64::from);
                        let w = self
                            .water_surface_um
                            .get(i)
                            .copied()
                            .unwrap_or(NO_SURFACE_WATER);
                        put(s << 32 | u64::from(w as u32));
                    }
                }
            }
        }
        Some(h)
    }

    fn saturation_at_voxel(&self, voxel_x: i32, voxel_z: i32) -> Option<f32> {
        self.saturation_at_cell(
            voxel_x.div_euclid(CELL_VOXELS),
            voxel_z.div_euclid(CELL_VOXELS),
        )
    }

    fn water_surface_at_voxel(&self, voxel_x: i32, voxel_z: i32) -> Option<f32> {
        self.water_surface_at_cell_um(
            voxel_x.div_euclid(CELL_VOXELS),
            voxel_z.div_euclid(CELL_VOXELS),
        )
        .map(|um| um as f32 / VOXEL_UM as f32)
    }
}

/// The latest grid, shared between the hydro (which replaces it) and its readers.
#[derive(Debug, Default)]
pub struct MoistureField {
    current: RwLock<Arc<MoistureGrid>>,
}

impl MoistureField {
    /// Replaces the grid.
    pub(crate) fn publish(&self, grid: MoistureGrid) {
        *self.current.write().unwrap_or_else(PoisonError::into_inner) = Arc::new(grid);
    }

    /// The latest grid.
    pub fn grid(&self) -> Arc<MoistureGrid> {
        self.current
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl SoilMoisture for MoistureField {
    fn columns_signature(&self, x0: i32, z0: i32, x1: i32, z1: i32) -> Option<u64> {
        self.grid().columns_signature(x0, z0, x1, z1)
    }

    fn saturation_at_voxel(&self, voxel_x: i32, voxel_z: i32) -> Option<f32> {
        self.current
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .saturation_at_voxel(voxel_x, voxel_z)
    }

    fn water_surface_at_voxel(&self, voxel_x: i32, voxel_z: i32) -> Option<f32> {
        self.current
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .water_surface_at_voxel(voxel_x, voxel_z)
    }

    fn frozen(&self) -> Option<Arc<dyn SoilMoisture>> {
        Some(self.grid())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_follows_the_toroidal_origin() {
        // 8 x 8 cells, origin slot (3, 5), origin cell (100, -20); the slot value encodes it.
        let n = 8u32;
        let saturation: Vec<u8> = (0..n * n).map(|i| i as u8).collect();
        let g = MoistureGrid {
            origin_cell: (100, -20),
            origin_slot: (3, 5),
            cells: n,
            saturation,
            water_surface_um: Vec::new(),
            tick: 0,
        };
        // local (0, 0) -> slot (3, 5) -> index 5 * 8 + 3 = 43
        assert_eq!(g.saturation_at_cell(100, -20), Some(43.0 / 255.0));
        // local (6, 4) -> slot (9 % 8, 9 % 8) = (1, 1) -> 9
        assert_eq!(g.saturation_at_cell(106, -16), Some(9.0 / 255.0));
        assert_eq!(g.saturation_at_cell(99, -20), None);
        assert_eq!(g.saturation_at_cell(108, -20), None);
        // The signature follows the data of the cells that cover the columns, nothing else.
        let sig = |g: &MoistureGrid| g.columns_signature(400, -80, 408, -76);
        let before = sig(&g);
        let mut other = g.clone();
        other.saturation[43] ^= 1; // cell (100, -20)
        assert_ne!(before, sig(&other));
        let mut far = g.clone();
        far.saturation[9] ^= 1; // cell (106, -16), outside the columns
        assert_eq!(before, sig(&far));
        // voxel columns map to cells of 4
        assert_eq!(
            g.saturation_at_voxel(100 * 4 + 3, -20 * 4),
            g.saturation_at_cell(100, -20)
        );
    }
}
