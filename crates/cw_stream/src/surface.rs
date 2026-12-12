//! What the streamer needs to know about the terrain: where the surface is, per chunk column.

use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use cw_worldgen::PlanChunkSource;

/// Terrain extent of one chunk column (3.2 m x 3.2 m footprint), in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColumnSurface {
    /// Lowest terrain height inside the footprint (conservative: may be lower).
    pub min_surface_m: f32,
    /// Highest terrain height inside the footprint (conservative: may be higher).
    pub max_surface_m: f32,
    /// Highest water surface inside the footprint, `NaN` if there is none.
    pub water_level_m: f32,
}

/// Terrain knowledge for the streamer. Implemented for [`PlanChunkSource`]; tests use small
/// synthetic worlds.
pub trait SurfaceQuery: Send + Sync {
    /// World size in chunks `(x, y, z)`.
    fn size_chunks(&self) -> (i32, i32, i32);

    /// The terrain extent of chunk column `(cx, cz)`, `None` outside the world.
    fn column(&self, cx: i32, cz: i32) -> Option<ColumnSurface>;
}

/// Margin below the lowest plan cell of a column: bicubic undershoot plus surface detail.
const MIN_MARGIN_M: f32 = 1.5;
/// Margin above the highest plan cell of a column (the generator's own conservative bound).
const MAX_MARGIN_M: f32 = 3.9;

impl SurfaceQuery for PlanChunkSource {
    fn size_chunks(&self) -> (i32, i32, i32) {
        PlanChunkSource::size_chunks(self)
    }

    fn column(&self, cx: i32, cz: i32) -> Option<ColumnSurface> {
        let (sx, _, sz) = self.size_chunks();
        if cx < 0 || cz < 0 || cx >= sx || cz >= sz {
            return None;
        }
        let plan = self.plan();
        let cell = plan.config().plan_cell_m;
        let chunk_m = CHUNK_SIZE as f32 * VOXEL_SIZE_M;
        let (x0, z0) = (cx as f32 * chunk_m, cz as f32 * chunk_m);
        let (w, h) = plan.cells();
        // Cells whose bicubic support can reach the footprint.
        let i0 = ((x0 / cell).floor() as i64 - 2).max(0) as usize;
        let i1 = (((x0 + chunk_m) / cell).floor() as i64 + 2).clamp(0, w as i64 - 1) as usize;
        let j0 = ((z0 / cell).floor() as i64 - 2).max(0) as usize;
        let j1 = (((z0 + chunk_m) / cell).floor() as i64 + 2).clamp(0, h as i64 - 1) as usize;
        let (hg, wg) = (plan.height_grid(), plan.water_grid());
        let (mut lo, mut hi, mut water) = (f32::MAX, f32::MIN, f32::NAN);
        for j in j0..=j1 {
            for i in i0..=i1 {
                let v = hg.at(i, j);
                lo = lo.min(v);
                hi = hi.max(v);
                let wl = wg.at(i, j);
                if !wl.is_nan() {
                    water = if water.is_nan() { wl } else { water.max(wl) };
                }
            }
        }
        Some(ColumnSurface {
            min_surface_m: lo - MIN_MARGIN_M,
            // Trees stand on the surface: without their height the streamer calls the chunks
            // above a tall crown air and the crown is cut flat at a chunk border.
            max_surface_m: hi + MAX_MARGIN_M + self.max_tree_m(),
            water_level_m: water,
        })
    }
}
