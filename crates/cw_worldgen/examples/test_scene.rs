//! Generates the default test scene and prints timing, storage statistics and a terrain
//! height summary. Run with `cargo run --release -p cw_worldgen --example test_scene`.

use cw_core::coords::VoxelPos;
use cw_data::MaterialRegistry;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let registry = MaterialRegistry::load_bundled()?;
    let started = Instant::now();
    let world = cw_worldgen::generate(&registry, 1, cw_worldgen::DEFAULT_SIZE_M)?;
    let elapsed = started.elapsed();
    let stats = world.stats();
    println!("generated in {:.3} s", elapsed.as_secs_f64());
    println!("bounds: {:?}", world.bounds());
    println!(
        "chunks: {}, bricks [uniform, palette, dense]: {:?}, memory: {:.1} MiB",
        stats.chunks,
        stats.bricks_by_kind,
        stats.memory_bytes as f64 / (1024.0 * 1024.0)
    );
    println!("content hash: {:#018x}", world.content_hash());

    // Terrain top (excluding water) over a coarse grid.
    let size = world.bounds().size();
    let (mut min, mut max, mut sum, mut n, mut flooded) = (i32::MAX, i32::MIN, 0i64, 0i64, 0i64);
    for z in (0..size.z).step_by(16) {
        for x in (0..size.x).step_by(16) {
            let column_top = (0..size.y)
                .rev()
                .find(|&y| !world.get(VoxelPos::new(x, y, z)).is_air())
                .unwrap_or(0);
            let top_id = world.get(VoxelPos::new(x, column_top, z)).material();
            flooded += i64::from(registry.get(top_id).is_some_and(|m| m.name == "water"));
            let top = (0..size.y)
                .rev()
                .find(|&y| {
                    let id = world.get(VoxelPos::new(x, y, z)).material();
                    registry
                        .get(id)
                        .is_some_and(|m| m.name != "air" && m.name != "water")
                })
                .unwrap_or(0);
            min = min.min(top);
            max = max.max(top);
            sum += i64::from(top);
            n += 1;
        }
    }
    println!(
        "terrain height m: min {:.1}, mean {:.1}, max {:.1}",
        min as f32 * 0.1,
        sum as f32 * 0.1 / n as f32,
        max as f32 * 0.1
    );
    println!(
        "columns under water: {:.1} %",
        100.0 * flooded as f32 / n as f32
    );
    Ok(())
}
