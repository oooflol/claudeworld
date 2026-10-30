//! Benchmarks for chunk encoding and region flushing.
#![allow(clippy::unwrap_used)]

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use cw_core::coords::ChunkPos;
use cw_core::glam::UVec3;
use cw_core::ids::MaterialId;
use cw_core::rng::Pcg32;
use cw_data::MaterialRegistry;
use cw_persist::{MaterialMap, SaveMeta, WorldSave, decode_chunk, encode_chunk};
use cw_voxel::{Chunk, Voxel};
use std::hint::black_box;
use std::path::PathBuf;

fn vox(m: u16) -> Voxel {
    Voxel::from_material(MaterialId(m))
}

/// A chunk cut through terrain: rock below a wavy surface, soil layers on top, air above, with
/// some single-voxel clutter (a typical "edited surface chunk").
fn terrain_chunk(seed: u64) -> Chunk {
    let mut rng = Pcg32::from_seed(seed);
    let mut c = Chunk::new();
    for z in 0..32u32 {
        for x in 0..32u32 {
            let h = 14
                + ((x as f32 * 0.3 + seed as f32).sin() * 4.0 + (z as f32 * 0.2).cos() * 3.0)
                    as i32;
            for y in 0..32u32 {
                let m = if (y as i32) < h - 4 {
                    1
                } else if (y as i32) < h {
                    2
                } else {
                    0
                };
                if m != 0 {
                    c.set(UVec3::new(x, y, z), vox(m));
                }
            }
        }
    }
    for _ in 0..40 {
        let p = UVec3::new(
            rng.next_u32() % 32,
            rng.next_u32() % 32,
            rng.next_u32() % 32,
        );
        c.set(p, vox((rng.next_u32() % 5) as u16));
    }
    c.compact();
    c
}

fn bench_dir(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn benches(c: &mut Criterion) {
    let map = MaterialMap::identity(8);
    let chunk = terrain_chunk(1);
    let encoded = encode_chunk(&chunk, &map).unwrap();
    let compressed_len = {
        let dir = bench_dir("bench_size");
        let registry = MaterialRegistry::load_bundled().unwrap();
        let save = WorldSave::create(&dir, SaveMeta::new(ron::Value::Unit), &registry).unwrap();
        save.store_chunk(ChunkPos::new(0, 0, 0), &chunk).unwrap();
        save.flush().unwrap();
        let len = std::fs::metadata(dir.join("regions").join("r.0.0.0.cwr"))
            .unwrap()
            .len();
        let _ = std::fs::remove_dir_all(&dir);
        len
    };
    println!(
        "typical terrain chunk: raw {} bytes (in memory {}), encoded {} bytes, region file with 1 chunk {} bytes",
        32 * 32 * 32 * 4,
        chunk.memory_bytes(),
        encoded.len(),
        compressed_len
    );

    c.bench_function("encode_chunk", |b| {
        b.iter(|| encode_chunk(black_box(&chunk), &map).unwrap())
    });
    c.bench_function("decode_chunk", |b| {
        b.iter(|| decode_chunk(1, black_box(&encoded), &map).unwrap())
    });

    let registry = MaterialRegistry::load_bundled().unwrap();
    let chunks: Vec<(ChunkPos, Chunk)> = (0..1000)
        .map(|i| {
            let pos = ChunkPos::new(i % 10, (i / 10) % 10, i / 100);
            (pos, terrain_chunk(i as u64 % 16))
        })
        .collect();
    let mut group = c.benchmark_group("region");
    group.sample_size(10);
    group.bench_function("store_1000_chunks", |b| {
        b.iter_batched(
            || {
                let dir = bench_dir("bench_store");
                WorldSave::create(&dir, SaveMeta::new(ron::Value::Unit), &registry).unwrap()
            },
            |save| {
                for (pos, ch) in &chunks {
                    save.store_chunk(*pos, ch).unwrap();
                }
                save
            },
            BatchSize::PerIteration,
        )
    });
    group.bench_function("flush_region_1000_chunks", |b| {
        b.iter_batched(
            || {
                let dir = bench_dir("bench_flush");
                let save =
                    WorldSave::create(&dir, SaveMeta::new(ron::Value::Unit), &registry).unwrap();
                for (pos, ch) in &chunks {
                    save.store_chunk(*pos, ch).unwrap();
                }
                save
            },
            |save| save.flush().unwrap(),
            BatchSize::PerIteration,
        )
    });
    group.finish();
    let _ = std::fs::remove_dir_all(bench_dir("bench_store"));
    let _ = std::fs::remove_dir_all(bench_dir("bench_flush"));
}

criterion_group!(persist, benches);
criterion_main!(persist);
