//! Streaming parameters.

use crate::surface::ColumnSurface;
use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use serde::{Deserialize, Serialize};

/// Everything that tunes the chunk streamer. All distances are in metres.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StreamConfig {
    /// Chunk columns whose centre is within this horizontal distance of the camera are loaded.
    pub horizontal_radius_m: f32,
    /// Surface tier: a column within `horizontal_radius_m` loads chunks down to this far below
    /// its lowest surface point (only what can be seen from above).
    pub surface_shell_below_m: f32,
    /// Near tier: a column within `near_radius_m` loads chunks down to this far below its
    /// lowest surface point (editing, later simulation).
    pub shell_below_surface_m: f32,
    /// Both tiers load chunks up to this far above the highest surface or water point of a
    /// column.
    pub shell_above_surface_m: f32,
    /// Horizontal radius of the near tier.
    pub near_radius_m: f32,
    /// Every chunk inside a box of this half-extent around the camera is loaded as well (caves
    /// and deep digs).
    pub camera_box_half_m: f32,
    /// Chunks are only unloaded once they are this much farther out than the load distance.
    pub unload_hysteresis_m: f32,
    /// Maximum number of chunks being loaded or generated on worker threads at once.
    pub max_in_flight: usize,
    /// Time per frame the main thread may spend inserting finished chunks and unloading.
    pub insert_budget_ms: f32,
    /// Seconds between autosaves of modified chunks.
    pub autosave_interval_s: f32,
    /// Worker threads for loading and generating (0 = all cores but two).
    pub worker_threads: usize,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            horizontal_radius_m: 192.0,
            surface_shell_below_m: 4.0,
            shell_below_surface_m: 32.0,
            shell_above_surface_m: 8.0,
            near_radius_m: 64.0,
            camera_box_half_m: 64.0,
            unload_hysteresis_m: 32.0,
            max_in_flight: 256,
            insert_budget_ms: 2.0,
            autosave_interval_s: 60.0,
            worker_threads: 0,
        }
    }
}

/// Vertical chunk ranges of one column, all inclusive chunk y.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TierRanges {
    /// Lowest chunk of the near tier.
    pub near_lo: u16,
    /// Lowest chunk of the surface tier.
    pub surface_lo: u16,
    /// Highest chunk of both tiers.
    pub hi: u16,
    /// Lowest chunk that is certainly air (entirely above the highest surface and water point
    /// of the column); the world height when there is none.
    pub air_lo: u16,
}

impl StreamConfig {
    /// Vertical chunk ranges of one column in a world `size_y` chunks high. The surface tier is
    /// `surface_lo..=hi`, the near tier `near_lo..=hi`.
    pub fn tier_chunk_ranges(&self, col: &ColumnSurface, size_y: i32) -> TierRanges {
        let chunk_m = CHUNK_SIZE as f32 * VOXEL_SIZE_M;
        let top = if col.water_level_m.is_nan() {
            col.max_surface_m
        } else {
            col.max_surface_m.max(col.water_level_m)
        };
        let chunk_of = |m: f32| ((m / chunk_m).floor() as i32).clamp(0, size_y - 1) as u16;
        TierRanges {
            near_lo: chunk_of(col.min_surface_m - self.shell_below_surface_m),
            surface_lo: chunk_of(col.min_surface_m - self.surface_shell_below_m),
            hi: chunk_of(top + self.shell_above_surface_m),
            air_lo: (((top / chunk_m).floor() as i32) + 1).clamp(0, size_y) as u16,
        }
    }
}
