//! Streaming parameters.

use serde::{Deserialize, Serialize};

/// Everything that tunes the chunk streamer. All distances are in metres.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StreamConfig {
    /// Chunk columns whose centre is within this horizontal distance of the camera are loaded.
    pub horizontal_radius_m: f32,
    /// A column loads chunks down to this far below its lowest surface point.
    pub shell_below_surface_m: f32,
    /// A column loads chunks up to this far above its highest surface or water point.
    pub shell_above_surface_m: f32,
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
            shell_below_surface_m: 32.0,
            shell_above_surface_m: 8.0,
            camera_box_half_m: 64.0,
            unload_hysteresis_m: 32.0,
            max_in_flight: 256,
            insert_budget_ms: 2.0,
            autosave_interval_s: 60.0,
            worker_threads: 0,
        }
    }
}
