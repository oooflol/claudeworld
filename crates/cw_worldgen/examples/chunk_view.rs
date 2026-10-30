//! Generates chunks from a plan and either renders a vertical cross-section PNG or measures
//! generation throughput.
//!
//! ```text
//! cargo run --release -p cw_worldgen --example chunk_view -- --seed 1 \
//!     --section x0,z,width,y0,height --out section.png      (metres; one pixel is 0.2 m)
//! cargo run --release -p cw_worldgen --example chunk_view -- --seed 1 --bench [--threads 8]
//! ```

use cw_core::coords::ChunkPos;
use cw_data::MaterialRegistry;
use cw_voxel::ChunkSource;
use cw_worldgen::{PlanChunkSource, WorldConfig, WorldPlan, WorldgenData};
use rayon::prelude::*;
use std::sync::Arc;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut seed = 1u64;
    let mut section: Option<Vec<f32>> = None;
    let mut out = String::from("section.png");
    let mut bench = false;
    let mut threads = 8usize;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--seed" => seed = args.next().ok_or("--seed needs a value")?.parse()?,
            "--section" => {
                let v = args.next().ok_or("--section needs x0,z,width,y0,height")?;
                section = Some(v.split(',').map(str::parse).collect::<Result<_, _>>()?);
            }
            "--out" => out = args.next().ok_or("--out needs a value")?,
            "--bench" => bench = true,
            "--threads" => threads = args.next().ok_or("--threads needs a value")?.parse()?,
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let registry = MaterialRegistry::load_bundled()?;
    let data = WorldgenData::load_bundled(&registry)?;
    let config = WorldConfig {
        seed,
        ..WorldConfig::default()
    };
    let t = Instant::now();
    let plan = Arc::new(WorldPlan::generate(&config, &registry, &data)?);
    println!("plan {:.1} s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let source = PlanChunkSource::new(plan.clone(), &registry, &data)?;
    println!("chunk source ready in {:.2} s", t.elapsed().as_secs_f64());

    if let Some(s) = section {
        let [x0, z, width, y0, height] = <[f32; 5]>::try_from(s).map_err(|_| "need 5 numbers")?;
        render_section(&source, &registry, x0, z, width, y0, height, &out)?;
    }
    if bench {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()?;
        pool.install(|| run_bench(&source, &plan));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_section(
    source: &PlanChunkSource,
    registry: &MaterialRegistry,
    x0: f32,
    z: f32,
    width: f32,
    y0: f32,
    height: f32,
    out: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let px = 0.2f32;
    let (w, h) = ((width / px) as usize, (height / px) as usize);
    let chunk_m = 3.2f32;
    let (cx0, cx1) = (
        (x0 / chunk_m).floor() as i32,
        ((x0 + width) / chunk_m).ceil() as i32,
    );
    let (cy0, cy1) = (
        (y0 / chunk_m).floor() as i32,
        ((y0 + height) / chunk_m).ceil() as i32,
    );
    let cz = (z / chunk_m).floor() as i32;
    let lz = (((z / chunk_m) - cz as f32) * 32.0) as u32;
    let t = Instant::now();
    let coords: Vec<(i32, i32)> = (cy0..cy1)
        .flat_map(|cy| (cx0..cx1).map(move |cx| (cx, cy)))
        .collect();
    let chunks: Vec<_> = coords
        .par_iter()
        .map(|&(cx, cy)| source.generate_chunk(ChunkPos::new(cx, cy, cz)))
        .collect();
    println!(
        "{} chunks in {:.2} s",
        chunks.len(),
        t.elapsed().as_secs_f64()
    );
    let mut pixels = vec![[0u8; 3]; w * h];
    for (k, chunk) in chunks.iter().enumerate() {
        let (cx, cy) = coords[k];
        for ly in 0..32u32 {
            for lx in 0..32u32 {
                let (xm, ym) = (
                    (cx as f32 * 32.0 + lx as f32 + 0.5) * 0.1,
                    (cy as f32 * 32.0 + ly as f32 + 0.5) * 0.1,
                );
                let (ix, iy) = (((xm - x0) / px) as i64, ((ym - y0) / px) as i64);
                if ix < 0 || iy < 0 || ix as usize >= w || iy as usize >= h {
                    continue;
                }
                let v = chunk.as_ref().map_or(cw_voxel::Voxel::AIR, |c| {
                    c.get(cw_core::glam::UVec3::new(lx, ly, lz))
                });
                let color = if v.is_air() {
                    [190, 215, 240]
                } else {
                    registry.get(v.material()).map_or([255, 0, 255], |m| {
                        [m.color_srgb.0, m.color_srgb.1, m.color_srgb.2]
                    })
                };
                pixels[(h - 1 - iy as usize) * w + ix as usize] = color;
            }
        }
    }
    let file = std::io::BufWriter::new(std::fs::File::create(out)?);
    let mut enc = png::Encoder::new(file, w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let flat: Vec<u8> = pixels.iter().flatten().copied().collect();
    enc.write_header()?.write_image_data(&flat)?;
    println!("wrote {out}");
    Ok(())
}

fn run_bench(source: &PlanChunkSource, plan: &WorldPlan) {
    let (w, h) = plan.cells();
    let cell = plan.config().plan_cell_m;
    let sea = plan.config().sea_level_m;
    // A square of land columns around the middle of the island, 40 x 40 chunks.
    let (cx0, cz0) = (
        ((w as f32 * cell) / 3.2 * 0.5) as i32 - 20,
        ((h as f32 * cell) / 3.2 * 0.5) as i32 - 20,
    );
    let surface: Vec<ChunkPos> = (0..40)
        .flat_map(|dz| (0..40).map(move |dx| (cx0 + dx, cz0 + dz)))
        .flat_map(|(cx, cz)| {
            let top = source
                .surface_height_m((cx as f32 + 0.5) * 3.2, (cz as f32 + 0.5) * 3.2)
                .max(sea);
            let cy = (top / 3.2) as i32;
            // The surface shell: three chunks around the terrain, the way the streamer loads.
            (cy - 1..=cy + 1).map(move |y| ChunkPos::new(cx, y, cz))
        })
        .collect();
    let deep: Vec<ChunkPos> = (0..40)
        .flat_map(|dz| (0..40).map(move |dx| (cx0 + dx, cz0 + dz)))
        .flat_map(|(cx, cz)| (2..6).map(move |y| ChunkPos::new(cx, y, cz)))
        .collect();
    for (name, set) in [("surface", &surface), ("deep", &deep)] {
        // Chunks of the same column batched, the way the streamer asks for them.
        let mut columns: Vec<(i32, i32, Vec<i32>)> = Vec::new();
        for p in set.iter() {
            match columns.last_mut() {
                Some((cx, cz, ys)) if *cx == p.0.x && *cz == p.0.z => ys.push(p.0.y),
                _ => columns.push((p.0.x, p.0.z, vec![p.0.y])),
            }
        }
        for (mode, grouped) in [("per chunk", false), ("per column", true)] {
            let run = || -> (usize, usize) {
                if grouped {
                    columns
                        .par_iter()
                        .map(|(cx, cz, ys)| {
                            let (mut nonair, mut bytes) = (0, 0);
                            source.generate_column_chunks(*cx, *cz, ys, &mut |_, c| {
                                if let Some(c) = c {
                                    nonair += 1;
                                    bytes += c.memory_bytes();
                                }
                            });
                            (nonair, bytes)
                        })
                        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
                } else {
                    set.par_iter()
                        .map(|&p| {
                            source
                                .generate_chunk(p)
                                .map_or((0, 0), |c| (1, c.memory_bytes()))
                        })
                        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
                }
            };
            // Warm-up pass, then timed.
            let _ = run();
            let t = Instant::now();
            let (nonair, bytes) = run();
            let s = t.elapsed().as_secs_f64();
            println!(
                "{name} ({mode}): {} chunks ({} non-air, {:.1} MiB) in {:.3} s = {:.0} chunks/s on {} threads",
                set.len(),
                nonair,
                bytes as f64 / 1048576.0,
                s,
                set.len() as f64 / s,
                rayon::current_num_threads()
            );
        }
    }
}
