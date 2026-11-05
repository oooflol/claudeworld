//! The soil moisture of the hydro window as a CPU mirror, published to other subsystems
//! (granular matter reads it through [`cw_sim::SoilMoisture`]).
//!
//! The GPU packs the saturation of every cell into bytes every [`crate::MOISTURE_INTERVAL_TICKS`]
//! ticks; the result of tick `t` is read and published at the start of tick `t + 1` (like all
//! readbacks), so what a subsystem sees never depends on timing.

use crate::units::CELL_VOXELS;
use cw_sim::SoilMoisture;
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
    /// Tick of the data.
    pub tick: u64,
}

impl MoistureGrid {
    /// Saturation of the cell with absolute coordinates `(cx, cz)`, `None` outside the window.
    pub fn saturation_at_cell(&self, cx: i32, cz: i32) -> Option<f32> {
        let n = self.cells as i32;
        let (lx, lz) = (cx - self.origin_cell.0, cz - self.origin_cell.1);
        if n == 0 || lx < 0 || lz < 0 || lx >= n || lz >= n {
            return None;
        }
        let sx = (lx + self.origin_slot.0 as i32) % n;
        let sz = (lz + self.origin_slot.1 as i32) % n;
        self.saturation
            .get((sz * n + sx) as usize)
            .map(|&v| f32::from(v) / 255.0)
    }
}

impl SoilMoisture for MoistureGrid {
    fn saturation_at_voxel(&self, voxel_x: i32, voxel_z: i32) -> Option<f32> {
        self.saturation_at_cell(
            voxel_x.div_euclid(CELL_VOXELS),
            voxel_z.div_euclid(CELL_VOXELS),
        )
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
    fn saturation_at_voxel(&self, voxel_x: i32, voxel_z: i32) -> Option<f32> {
        self.current
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .saturation_at_voxel(voxel_x, voxel_z)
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
            tick: 0,
        };
        // local (0, 0) -> slot (3, 5) -> index 5 * 8 + 3 = 43
        assert_eq!(g.saturation_at_cell(100, -20), Some(43.0 / 255.0));
        // local (6, 4) -> slot (9 % 8, 9 % 8) = (1, 1) -> 9
        assert_eq!(g.saturation_at_cell(106, -16), Some(9.0 / 255.0));
        assert_eq!(g.saturation_at_cell(99, -20), None);
        assert_eq!(g.saturation_at_cell(108, -20), None);
        // voxel columns map to cells of 4
        assert_eq!(
            g.saturation_at_voxel(100 * 4 + 3, -20 * 4),
            g.saturation_at_cell(100, -20)
        );
    }
}
