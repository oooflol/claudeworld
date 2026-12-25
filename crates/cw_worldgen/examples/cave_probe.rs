//! Probe: what the cave network carves in a square of the world. Generates every chunk column
//! of the square twice (with and without caves) from 40 m below the surface to 4 m above and
//! prints the carved share of the rock, the clear height of the passages (vertical air runs)
//! and the largest cave mouths (carved air next to open air) with a camera hint.
//!
//! `cargo run --release -p cw_worldgen --example cave_probe -- <plan.bin> <x0_m> <z0_m> <size_m>`
//! (the plan is generated for the default world of seed 1 and saved there if the file is missing)

use cw_core::consts::CHUNK_SIZE;
use cw_core::glam::UVec3;
use cw_data::MaterialRegistry;
use cw_voxel::{Chunk, ChunkSource, Voxel};
use cw_worldgen::{PlanChunkSource, WorldConfig, WorldPlan, WorldgenData};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::sync::Arc;

const CS: i32 = CHUNK_SIZE;

/// The voxels of chunk column `(cx, cz)` from chunk `y0` up, as `[y][z][x]`.
fn column(src: &PlanChunkSource, cx: i32, cz: i32, y0: i32, ny: i32) -> Vec<Voxel> {
    let ys: Vec<i32> = (y0..y0 + ny).collect();
    let mut out = vec![Voxel::AIR; (ny * CS * CS * CS) as usize];
    src.generate_column_chunks(cx, cz, &ys, &mut |p, c: Option<Chunk>| {
        let Some(c) = c else { return };
        let k = p.0.y - y0;
        for ly in 0..CS {
            for lz in 0..CS {
                for lx in 0..CS {
                    let v = c.get(UVec3::new(lx as u32, ly as u32, lz as u32));
                    out[(((k * CS + ly) * CS + lz) * CS + lx) as usize] = v;
                }
            }
        }
    });
    out
}

#[derive(Default)]
struct Stats {
    rock: u64,
    carved_air: u64,
    carved_water: u64,
    runs: BTreeMap<i32, u64>,
    /// `(mouth voxels, x, y, z, outward dx, dz)` per chunk column.
    mouths: Vec<(u32, f32, f32, f32, i32, i32)>,
    /// `(chunk column, carved air voxels)`.
    air: Vec<((i32, i32), u64)>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [plan_path, x0, z0, size] = args.as_slice() else {
        return Err("usage: cave_probe <plan.bin> <x0_m> <z0_m> <size_m>".into());
    };
    let (x0, z0, size): (f32, f32, f32) = (x0.parse()?, z0.parse()?, size.parse()?);
    let registry = MaterialRegistry::load_bundled()?;
    let data = WorldgenData::load_bundled(&registry)?;
    let path = std::path::Path::new(plan_path);
    let plan = if path.exists() {
        WorldPlan::load(path)?
    } else {
        let p = WorldPlan::generate(&WorldConfig::default(), &registry, &data)?;
        p.save(path)?;
        p
    };
    let plan = Arc::new(plan);
    let with = PlanChunkSource::new(plan.clone(), &registry, &data)?;
    let mut flat = data.clone();
    flat.geology.caves.default_factor = 0.0;
    flat.geology.caves.factors.clear();
    flat.geology.caves.tag_factors.clear();
    let without = PlanChunkSource::new(plan.clone(), &registry, &flat)?;
    let chunk_m = CS as f32 * 0.1;
    let (c0x, c0z) = ((x0 / chunk_m) as i32, (z0 / chunk_m) as i32);
    let n = (size / chunk_m) as i32;
    let cols: Vec<(i32, i32)> = (0..n * n).map(|i| (c0x + i % n, c0z + i / n)).collect();
    let stats: Vec<Stats> = cols
        .par_iter()
        .map(|&(cx, cz)| {
            let mut s = Stats::default();
            let top =
                with.surface_height_m((cx as f32 + 0.5) * chunk_m, (cz as f32 + 0.5) * chunk_m);
            let y0 = ((top - 40.0) / chunk_m).floor() as i32;
            let ny = (44.0 / chunk_m).ceil() as i32 + 1;
            let a = column(&with, cx, cz, y0, ny);
            let b = column(&without, cx, cz, y0, ny);
            let h = ny * CS;
            let at = |v: &Vec<Voxel>, x: i32, y: i32, z: i32| v[(((y * CS) + z) * CS + x) as usize];
            let mut mouth = (0u32, 0.0f32, 0.0f32, 0.0f32, 0i32, 0i32);
            let mut best_floor = f32::MAX;
            for z in 0..CS {
                for x in 0..CS {
                    let mut run = 0;
                    for y in 0..h {
                        let (va, vb) = (at(&a, x, y, z), at(&b, x, y, z));
                        let carved = va != vb;
                        if !vb.is_air() && vb.material() != with.water_material() {
                            s.rock += 1;
                        }
                        if carved && va.is_air() {
                            s.carved_air += 1;
                            run += 1;
                        } else {
                            if run > 0 {
                                *s.runs.entry(run).or_default() += 1;
                            }
                            run = 0;
                            if carved {
                                s.carved_water += 1;
                            }
                        }
                        if carved && va.is_air() && x > 0 && x < CS - 1 && z > 0 && z < CS - 1 {
                            for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                                if at(&b, x + dx, y, z + dz).is_air() {
                                    mouth.0 += 1;
                                    let ym = ((y0 * CS + y) as f32 + 0.5) * 0.1;
                                    if ym < best_floor {
                                        best_floor = ym;
                                        mouth.1 = ((cx * CS + x) as f32 + 0.5) * 0.1;
                                        mouth.2 = ym;
                                        mouth.3 = ((cz * CS + z) as f32 + 0.5) * 0.1;
                                        mouth.4 = dx;
                                        mouth.5 = dz;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if mouth.0 > 0 {
                s.mouths.push(mouth);
            }
            s.air.push(((cx, cz), s.carved_air));
            s
        })
        .collect();
    let mut total = Stats::default();
    for s in stats {
        total.rock += s.rock;
        total.carved_air += s.carved_air;
        total.carved_water += s.carved_water;
        for (k, v) in s.runs {
            *total.runs.entry(k).or_default() += v;
        }
        total.mouths.extend(s.mouths);
        total.air.extend(s.air);
    }
    let air: BTreeMap<(i32, i32), u64> = total.air.iter().copied().collect();
    // Rank mouths by the carved air behind them: the 5 x 5 chunk columns around.
    let behind = |m: &(u32, f32, f32, f32, i32, i32)| -> u64 {
        let (cx, cz) = ((m.1 / chunk_m) as i32, (m.3 / chunk_m) as i32);
        let mut sum = 0;
        for dz in -2..=2 {
            for dx in -2..=2 {
                sum += air.get(&(cx + dx, cz + dz)).copied().unwrap_or(0);
            }
        }
        sum
    };
    println!(
        "rock {} voxels, carved air {} ({:.3} %), flooded {} ({:.3} %)",
        total.rock,
        total.carved_air,
        100.0 * total.carved_air as f64 / total.rock.max(1) as f64,
        total.carved_water,
        100.0 * total.carved_water as f64 / total.rock.max(1) as f64
    );
    let runs: u64 = total.runs.values().sum();
    let mut acc = 0u64;
    print!("clear height of air runs (m): ");
    for q in [0.1, 0.25, 0.5, 0.75, 0.9] {
        let target = (q * runs as f64) as u64;
        acc = 0;
        for (k, v) in &total.runs {
            acc += v;
            if acc >= target {
                print!("p{:.0} {:.1}  ", q * 100.0, *k as f32 * 0.1);
                break;
            }
        }
    }
    let _ = acc;
    println!("({runs} runs)");
    total.mouths.retain(|m| m.0 >= 60);
    total.mouths.sort_by_key(|m| std::cmp::Reverse(behind(m)));
    println!("{} chunk columns with mouths; largest:", total.mouths.len());
    let mut shown = 0;
    for m in &total.mouths {
        // Camera on open ground in front of the mouth: walk outwards until the ground lies
        // below the cave floor, then 4 m further, 1.6 m above the ground; looking in.
        let (dx, dz) = (m.4 as f32, m.5 as f32);
        let mut cam = None;
        for k in 1..=60 {
            let t = k as f32 * 0.25;
            let (x, z) = (m.1 + dx * t, m.3 + dz * t);
            if with.surface_height_m(x, z) < m.2 + 0.3 {
                let (x, z) = (x + dx * 4.0, z + dz * 4.0);
                cam = Some((x, with.surface_height_m(x, z).max(m.2) + 1.6, z));
                break;
            }
        }
        let Some((cx, cy, cz)) = cam else { continue };
        let yaw = (-dx).atan2(-dz).to_degrees();
        println!(
            "  {:5} voxels, {:4.0} m3 behind  floor ({:.1}, {:.1}, {:.1}) out ({}, {})  camera {:.1},{:.1},{:.1},{:.0},-5",
            m.0,
            behind(m) as f64 * 1e-3,
            m.1,
            m.2,
            m.3,
            m.4,
            m.5,
            cx,
            cy,
            cz,
            yaw
        );
        shown += 1;
        if shown == 15 {
            break;
        }
    }
    Ok(())
}
