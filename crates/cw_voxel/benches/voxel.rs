//! Benchmarks for the hottest voxel-storage operations.

use criterion::{Criterion, criterion_group, criterion_main};
use cw_core::coords::VoxelPos;
use cw_core::glam::Vec3;
use cw_core::ids::MaterialId;
use cw_core::rng::Pcg32;
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld, raycast};
use std::hint::black_box;

const SIZE: i32 = 1024; // 102.4 m square
const HEIGHT: i32 = 256; // 25.6 m

fn vox(m: u16) -> Voxel {
    Voxel::from_material(MaterialId(m))
}

/// Rolling terrain made of 4x4 columns with a layered material and some single-voxel clutter.
fn test_world() -> VoxelWorld {
    let mut w = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(SIZE, HEIGHT, SIZE),
    ));
    let mut rng = Pcg32::from_seed(1);
    for cz in 0..SIZE / 4 {
        for cx in 0..SIZE / 4 {
            let (fx, fz) = (cx as f32 * 0.05, cz as f32 * 0.05);
            let h =
                (110.0 + 40.0 * fx.sin() * fz.cos() + 20.0 * (fx * 2.3 + fz * 1.7).sin()) as i32;
            w.fill_box(
                VoxelPos::new(cx * 4, 0, cz * 4),
                VoxelPos::new(cx * 4 + 4, h - 10, cz * 4 + 4),
                vox(1),
            );
            w.fill_box(
                VoxelPos::new(cx * 4, h - 10, cz * 4),
                VoxelPos::new(cx * 4 + 4, h, cz * 4 + 4),
                vox(2),
            );
        }
    }
    for _ in 0..20_000 {
        let p = VoxelPos::new(
            (rng.next_u32() % SIZE as u32) as i32,
            (rng.next_u32() % 160) as i32,
            (rng.next_u32() % SIZE as u32) as i32,
        );
        w.set(p, vox(3 + (rng.next_u32() % 20) as u16));
    }
    w.compact();
    w
}

fn bench(c: &mut Criterion) {
    let mut w = test_world();
    let stats = w.stats();
    eprintln!("bench world: {stats:?}");

    let mut rng = Pcg32::from_seed(7);
    let positions: Vec<VoxelPos> = (0..4096)
        .map(|_| {
            VoxelPos::new(
                (rng.next_u32() % SIZE as u32) as i32,
                (rng.next_u32() % 200) as i32,
                (rng.next_u32() % SIZE as u32) as i32,
            )
        })
        .collect();

    c.bench_function("random_get_x4096", |b| {
        b.iter(|| {
            let mut acc = 0u32;
            for &p in &positions {
                acc = acc.wrapping_add(w.get(black_box(p)).raw());
            }
            acc
        })
    });

    c.bench_function("random_set_x4096", |b| {
        let mut flip = 0u16;
        b.iter(|| {
            flip = flip.wrapping_add(1);
            for &p in &positions {
                w.set(black_box(p), vox(1 + (flip & 7)));
            }
        })
    });
    w.compact();

    c.bench_function("fill_box_64_aligned", |b| {
        let mut flip = 0u16;
        b.iter(|| {
            flip = flip.wrapping_add(1);
            w.fill_box(
                VoxelPos::new(128, 0, 128),
                VoxelPos::new(192, 64, 192),
                vox(10 + (flip & 1)),
            );
        })
    });

    c.bench_function("fill_box_64_unaligned", |b| {
        let mut flip = 0u16;
        b.iter(|| {
            flip = flip.wrapping_add(1);
            w.fill_box(
                VoxelPos::new(515, 3, 517),
                VoxelPos::new(579, 67, 581),
                vox(10 + (flip & 1)),
            );
        })
    });

    c.bench_function("edit_sphere_r1m", |b| {
        let mut flip = 0u16;
        b.iter(|| {
            flip = flip.wrapping_add(1);
            w.edit_sphere(Vec3::new(30.0, 8.0, 30.0), 1.0, |_, _| vox(30 + (flip & 1)));
        })
    });

    let w = test_world();
    // Rays from above the terrain, looking down and across, 100 m long.
    let rays: Vec<(Vec3, Vec3)> = (0..64)
        .map(|i| {
            let a = i as f32 * 0.37;
            (
                Vec3::new(51.2 + a.sin() * 20.0, 22.0, 51.2 + a.cos() * 20.0),
                Vec3::new(a.cos(), -0.05 - (i % 4) as f32 * 0.04, a.sin()),
            )
        })
        .collect();
    c.bench_function("raycast_100m_x64", |b| {
        b.iter(|| {
            let mut hits = 0;
            for &(o, d) in &rays {
                if raycast(&w, black_box(o), black_box(d), 100.0, |v| !v.is_air()).is_some() {
                    hits += 1;
                }
            }
            hits
        })
    });
    let sky: Vec<(Vec3, Vec3)> = rays
        .iter()
        .map(|&(o, d)| (o, Vec3::new(d.x, 0.2, d.z)))
        .collect();
    c.bench_function("raycast_100m_miss_x64", |b| {
        b.iter(|| {
            let mut hits = 0;
            for &(o, d) in &sky {
                if raycast(&w, black_box(o), black_box(d), 100.0, |v| !v.is_air()).is_some() {
                    hits += 1;
                }
            }
            hits
        })
    });
}

criterion_group!(benches, bench);
criterion_main!(benches);
