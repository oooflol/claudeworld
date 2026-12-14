//! Load-order tests of [`Streamer::priority`].
#![allow(clippy::expect_used, clippy::unwrap_used)]

use super::*;
use crate::{ColumnSurface, SurfaceQuery};
use cw_data::MaterialRegistry;
use cw_persist::SaveMeta;
use cw_voxel::Chunk;

/// Flat world with its terrain at 14 m everywhere.
struct Flat;

impl SurfaceQuery for Flat {
    fn size_chunks(&self) -> (i32, i32, i32) {
        (16, 12, 16)
    }

    fn column(&self, _cx: i32, _cz: i32) -> Option<ColumnSurface> {
        Some(ColumnSurface {
            min_surface_m: 14.0,
            max_surface_m: 14.0,
            water_level_m: f32::NAN,
        })
    }
}

impl ChunkSource for Flat {
    fn generate_chunk(&self, _pos: ChunkPos) -> Option<Chunk> {
        None
    }
}

fn streamer(tag: &str) -> (Streamer, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!("cw_stream_prio_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let registry = MaterialRegistry::load_bundled().expect("materials");
    let save = Arc::new(
        WorldSave::create(&dir, SaveMeta::new(ron::Value::Unit), &registry).expect("save"),
    );
    let cfg = StreamConfig {
        worker_threads: 2,
        ..StreamConfig::default()
    };
    (
        Streamer::new(cfg, Arc::new(Flat), &Flat, save).expect("streamer"),
        dir,
    )
}

#[test]
fn terrain_outranks_the_crowns_above_it_and_the_view_cone_outranks_behind() {
    let (mut s, dir) = streamer("order");
    let surface_lo = i32::from(s.columns.entry(8, 8).expect("column").surface_lo);
    // A camera high above the forest sees the crowns closer than the ground.
    s.camera_m = DVec3::new(8.5 * 3.2, 60.0, 8.5 * 3.2);
    s.forward = Vec3::Z;
    for above in 1..=4 {
        assert!(
            s.priority(ChunkPos::new(8, surface_lo, 8))
                < s.priority(ChunkPos::new(8, surface_lo + above, 8)),
            "ground before the chunk {above} above it"
        );
    }
    // Same distance, one ahead and one behind.
    s.camera_m = DVec3::new(8.5 * 3.2, 14.0, 8.5 * 3.2);
    let ahead = ChunkPos::new(8, 4, 12);
    let behind = ChunkPos::new(8, 4, 4);
    let side = ChunkPos::new(12, 4, 8);
    assert!(s.priority(ahead) < s.priority(side));
    assert!(s.priority(side) < s.priority(behind));
    let _ = std::fs::remove_dir_all(dir);
}
