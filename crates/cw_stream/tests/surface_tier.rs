//! The surface tier of the streamer must contain every chunk that holds the visible surface
//! (the topmost solid or water voxel of a column), checked against the real chunk generator.
#![allow(clippy::expect_used)]

use cw_core::coords::ChunkPos;
use cw_core::glam::UVec3;
use cw_data::MaterialRegistry;
use cw_stream::{StreamConfig, SurfaceQuery};
use cw_voxel::ChunkSource;
use cw_worldgen::{PlanChunkSource, WorldConfig, WorldPlan, WorldgenData};
use std::sync::Arc;

/// Columns checked: the most rugged ones, the wettest ones (rivers, lakes, sea) and a sample.
fn sample_columns(source: &PlanChunkSource) -> Vec<(i32, i32)> {
    let (sx, _, sz) = source.size_chunks();
    let mut rugged = Vec::new();
    let mut wet = Vec::new();
    let mut plain = Vec::new();
    for cz in (8..sz - 8).step_by(3) {
        for cx in (8..sx - 8).step_by(3) {
            let Some(col) = source.column(cx, cz) else {
                continue;
            };
            let relief = col.max_surface_m - col.min_surface_m;
            if !col.water_level_m.is_nan() {
                wet.push((cx, cz));
            } else {
                rugged.push((relief, cx, cz));
            }
            if (cx + cz) % 37 == 0 {
                plain.push((cx, cz));
            }
        }
    }
    rugged.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut out: Vec<(i32, i32)> = rugged.iter().take(14).map(|&(_, x, z)| (x, z)).collect();
    out.extend(wet.iter().step_by((wet.len() / 14).max(1)).take(14));
    out.extend(plain.iter().take(8));
    out.sort_unstable();
    out.dedup();
    out
}

#[test]
fn surface_tier_holds_the_visible_surface_of_every_sampled_column() {
    let registry = MaterialRegistry::load_bundled().expect("materials");
    let data = WorldgenData::load_bundled(&registry).expect("data");
    let config = WorldConfig {
        seed: 7,
        size_m: (1536.0, 1536.0),
        ..WorldConfig::default()
    };
    let plan = Arc::new(WorldPlan::generate(&config, &registry, &data).expect("plan"));
    let source = PlanChunkSource::new(plan, &registry, &data).expect("source");
    let water = source.water_material();
    let cfg = StreamConfig::default();
    let (_, size_y, _) = source.size_chunks();

    let columns = sample_columns(&source);
    assert!(columns.len() >= 20, "enough columns: {}", columns.len());
    let mut wet_checked = 0;
    for (cx, cz) in columns {
        let col = source.column(cx, cz).expect("in world");
        let tiers = cfg.tier_chunk_ranges(&col, size_y);
        let (lo, hi) = (i32::from(tiers.surface_lo), i32::from(tiers.hi));
        wet_checked += usize::from(!col.water_level_m.is_nan());
        // Every chunk that can hold the surface: well beyond the tier on both sides.
        let first = (lo - 6).max(0);
        let last = (hi + 6).min(size_y - 1);
        let chunks: Vec<_> = (first..=last)
            .map(|y| source.generate_chunk(ChunkPos::new(cx, y, cz)))
            .collect();
        for lz in 0..32u32 {
            for lx in 0..32u32 {
                let mut top_solid = None;
                let mut top_any = None;
                for y in (first..=last).rev() {
                    let Some(chunk) = &chunks[(y - first) as usize] else {
                        continue;
                    };
                    for ly in (0..32u32).rev() {
                        let v = chunk.get(UVec3::new(lx, ly, lz));
                        if v.is_air() {
                            continue;
                        }
                        top_any.get_or_insert(y);
                        if v.material() != water {
                            top_solid = Some(y);
                            break;
                        }
                    }
                    if top_solid.is_some() {
                        break;
                    }
                }
                if let Some(y) = top_any {
                    assert!(
                        y <= hi,
                        "column ({cx},{cz}) surface in chunk {y} above tier {lo}..={hi}"
                    );
                }
                if let Some(y) = top_solid {
                    assert!(
                        y >= lo,
                        "column ({cx},{cz}) terrain surface in chunk {y} below tier {lo}..={hi}"
                    );
                }
            }
        }
    }
    assert!(
        wet_checked >= 5,
        "water columns were sampled: {wet_checked}"
    );
}

/// No crown is cut flat at a chunk border: the chunks the streamer calls certainly air (from
/// `air_lo` up) really hold nothing, in forest columns too (trees stand on the surface).
#[test]
fn chunks_above_the_air_line_hold_no_tree() {
    let registry = MaterialRegistry::load_bundled().expect("materials");
    let data = WorldgenData::load_bundled(&registry).expect("data");
    let config = WorldConfig {
        seed: 7,
        size_m: (1536.0, 1536.0),
        ..WorldConfig::default()
    };
    let plan = Arc::new(WorldPlan::generate(&config, &registry, &data).expect("plan"));
    let source = PlanChunkSource::new(plan, &registry, &data).expect("source");
    let leaves = registry.id_of("foliage").expect("foliage");
    let cfg = StreamConfig::default();
    let (sx, size_y, sz) = source.size_chunks();
    let (mut crowns, mut checked) = (0, 0);
    for cz in (4..sz - 4).step_by(2) {
        for cx in (4..sx - 4).step_by(2) {
            let Some(col) = source.column(cx, cz) else {
                continue;
            };
            let air_lo = i32::from(cfg.tier_chunk_ranges(&col, size_y).air_lo);
            for y in air_lo..(air_lo + 3).min(size_y) {
                let Some(chunk) = source.generate_chunk(ChunkPos::new(cx, y, cz)) else {
                    continue;
                };
                checked += 1;
                for ly in 0..32u32 {
                    for lz in 0..32u32 {
                        for lx in 0..32u32 {
                            let v = chunk.get(UVec3::new(lx, ly, lz));
                            assert!(
                                v.is_air(),
                                "chunk ({cx},{y},{cz}) above the air line {air_lo} holds a voxel"
                            );
                            crowns += usize::from(v.material() == leaves);
                        }
                    }
                }
            }
        }
    }
    println!("{checked} generated chunks above the air line, {crowns} crown voxels");
}
