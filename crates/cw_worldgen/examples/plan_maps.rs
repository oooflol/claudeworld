//! Generates a world plan and writes review maps as PNGs plus a printed summary.
//!
//! `cargo run --release -p cw_worldgen --example plan_maps -- --seed 1 --out <dir>`

use cw_data::MaterialRegistry;
use cw_worldgen::{
    FLAG_CHANNEL, FLAG_LAKE, FLAG_OCEAN, FLAG_RIVER, WorldConfig, WorldPlan, WorldgenData,
};
use std::path::{Path, PathBuf};
use std::time::Instant;

type Rgb = [u8; 3];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter("cw_worldgen=info")
        .init();
    let mut seed = 1u64;
    let mut out = PathBuf::from("plan_maps");
    let mut size = 4096.0f32;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--seed" => seed = args.next().ok_or("--seed needs a value")?.parse()?,
            "--out" => out = PathBuf::from(args.next().ok_or("--out needs a value")?),
            "--size" => size = args.next().ok_or("--size needs a value")?.parse()?,
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    std::fs::create_dir_all(&out)?;

    let registry = MaterialRegistry::load_bundled()?;
    let data = WorldgenData::load_bundled(&registry)?;
    let config = WorldConfig {
        seed,
        size_m: (size, size),
        ..WorldConfig::default()
    };
    let started = Instant::now();
    let plan = WorldPlan::generate(&config, &registry, &data)?;
    println!("plan generated in {:.2} s", started.elapsed().as_secs_f64());
    for (stage, s) in plan.timings() {
        println!("  {stage:<12} {s:.2} s");
    }
    println!(
        "plan memory: {:.1} MiB",
        plan.memory_bytes() as f64 / (1024.0 * 1024.0)
    );
    println!("content hash: {:#018x}", plan.content_hash());
    println!("{}", plan.summary());

    let source =
        cw_worldgen::PlanChunkSource::new(std::sync::Arc::new(plan.clone()), &registry, &data)?;
    println!("ore bodies: {}", source.ore_bodies().len());
    let mut by_material: std::collections::BTreeMap<String, f64> =
        std::collections::BTreeMap::new();
    for o in source.ore_tonnage() {
        println!(
            "  {:<14} {:>4} bodies, {:>12.0} t of {}",
            o.name, o.bodies, o.tonnes, o.material
        );
        *by_material.entry(o.material).or_default() += o.tonnes;
    }
    for (m, t) in &by_material {
        println!("total {m}: {t:.0} t");
    }

    let (w, h) = plan.cells();
    let sea = config.sea_level_m;
    let height = plan.height_grid();
    let flags = plan.flags_grid();

    // Shaded relief with water overlay.
    let shade = |i: usize, j: usize| -> f32 {
        let at = |di: i64, dj: i64| height.at_clamped(i as i64 + di, j as i64 + dj);
        // Light from the north-west.
        let dx = at(1, 0) - at(-1, 0);
        let dz = at(0, 1) - at(0, -1);
        (0.62 - 0.0075 * (dx + dz) * 4.0 / config.plan_cell_m).clamp(0.2, 1.1)
    };
    let hypsometric = |elev: f32| -> Rgb {
        let t = (elev / 430.0).clamp(0.0, 1.0);
        let stops: [(f32, Rgb); 5] = [
            (0.0, [86, 128, 70]),
            (0.25, [130, 150, 80]),
            (0.5, [160, 140, 100]),
            (0.75, [140, 125, 115]),
            (1.0, [245, 245, 245]),
        ];
        lerp_stops(&stops, t)
    };
    save(&out, "relief.png", w, h, |i, j| {
        let c = j * w + i;
        let f = flags.data[c];
        let hv = height.data[c];
        if f & FLAG_OCEAN != 0 {
            let d = ((sea - hv) / 40.0).clamp(0.0, 1.0);
            return mul(
                lerp_rgb([70, 120, 190], [20, 50, 120], d),
                0.85 + 0.15 * shade(i, j),
            );
        }
        if f & (FLAG_LAKE | FLAG_RIVER) != 0 {
            return [50, 100, 190];
        }
        mul(hypsometric(hv - sea), shade(i, j))
    })?;

    // Water: rivers and lakes on pale relief.
    save(&out, "water.png", w, h, |i, j| {
        let c = j * w + i;
        let f = flags.data[c];
        let base = 0.35 + 0.45 * shade(i, j);
        if f & FLAG_OCEAN != 0 {
            return [30, 60, 120];
        }
        if f & FLAG_LAKE != 0 {
            return [60, 130, 230];
        }
        if f & FLAG_RIVER != 0 {
            return [20, 60, 255];
        }
        if f & FLAG_CHANNEL != 0 {
            return [90, 90, 255];
        }
        let v = (base * 255.0) as u8;
        [v, v, v]
    })?;

    // Discharge (log).
    let q = plan.discharge_grid();
    let qmax = q.data.iter().fold(1e-3f32, |a, &b| a.max(b));
    save(&out, "discharge.png", w, h, |i, j| {
        let v = q.at(i, j).max(1e-4);
        let t = ((v.ln() - 1e-4f32.ln()) / (qmax.ln() - 1e-4f32.ln())).clamp(0.0, 1.0);
        viridis(t)
    })?;

    // Categorical maps.
    let biome_colors: Vec<Rgb> = data
        .biomes
        .biomes
        .iter()
        .map(|b| [b.color_srgb.0, b.color_srgb.1, b.color_srgb.2])
        .collect();
    let biome = plan.biome_grid();
    save(&out, "biomes.png", w, h, |i, j| {
        let c = biome_colors
            .get(usize::from(biome.at(i, j)))
            .copied()
            .unwrap_or([255, 0, 255]);
        mul(c, 0.7 + 0.3 * shade(i, j))
    })?;
    let rock = plan.rock_grid();
    save(&out, "rock_provinces.png", w, h, |i, j| {
        let palette: [Rgb; 8] = [
            [200, 120, 120],
            [90, 90, 100],
            [220, 190, 120],
            [140, 180, 200],
            [150, 200, 140],
            [200, 150, 210],
            [210, 210, 120],
            [120, 120, 200],
        ];
        mul(
            palette[usize::from(rock.at(i, j)) % 8],
            0.7 + 0.3 * shade(i, j),
        )
    })?;

    // Sediment depth.
    let sed = plan.sediment_grid();
    let smax = sed.data.iter().fold(1.0f32, |a, &b| a.max(b));
    save(&out, "sediment.png", w, h, |i, j| {
        if flags.at(i, j) & FLAG_OCEAN != 0 {
            return [30, 40, 70];
        }
        viridis((sed.at(i, j) / smax).sqrt().clamp(0.0, 1.0))
    })?;

    // Climate.
    let temp = plan.temperature_grid();
    let (tmin, tmax) = min_max(&temp.data);
    save(&out, "temperature.png", w, h, |i, j| {
        let t = (temp.at(i, j) - tmin) / (tmax - tmin).max(1.0);
        lerp_stops(
            &[
                (0.0, [50, 80, 220]),
                (0.5, [240, 240, 200]),
                (1.0, [220, 60, 40]),
            ],
            t,
        )
    })?;
    let precip = plan.precipitation_grid();
    let pmax = {
        let mut land: Vec<f32> = precip
            .data
            .iter()
            .zip(&flags.data)
            .filter(|(_, f)| **f & FLAG_OCEAN == 0)
            .map(|(p, _)| *p)
            .collect();
        land.sort_by(f32::total_cmp);
        land[land.len() * 98 / 100].max(1.0)
    };
    save(&out, "precipitation.png", w, h, |i, j| {
        if flags.at(i, j) & FLAG_OCEAN != 0 {
            return [30, 40, 70];
        }
        lerp_stops(
            &[
                (0.0, [240, 230, 190]),
                (0.5, [90, 170, 190]),
                (1.0, [20, 40, 140]),
            ],
            precip.at(i, j) / pmax,
        )
    })?;
    println!("precipitation range 0..{pmax:.0} mm/yr, temperature {tmin:.1}..{tmax:.1} K");
    println!("maps written to {}", out.display());
    Ok(())
}

fn min_max(v: &[f32]) -> (f32, f32) {
    v.iter()
        .fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)))
}

fn mul(c: Rgb, f: f32) -> Rgb {
    [0, 1, 2].map(|k| (f32::from(c[k]) * f).clamp(0.0, 255.0) as u8)
}

fn lerp_rgb(a: Rgb, b: Rgb, t: f32) -> Rgb {
    [0, 1, 2].map(|k| (f32::from(a[k]) + (f32::from(b[k]) - f32::from(a[k])) * t) as u8)
}

fn lerp_stops(stops: &[(f32, Rgb)], t: f32) -> Rgb {
    let t = t.clamp(0.0, 1.0);
    for pair in stops.windows(2) {
        if t <= pair[1].0 {
            let f = (t - pair[0].0) / (pair[1].0 - pair[0].0).max(1e-6);
            return lerp_rgb(pair[0].1, pair[1].1, f);
        }
    }
    stops[stops.len() - 1].1
}

fn viridis(t: f32) -> Rgb {
    lerp_stops(
        &[
            (0.0, [68, 1, 84]),
            (0.25, [59, 82, 139]),
            (0.5, [33, 145, 140]),
            (0.75, [94, 201, 98]),
            (1.0, [253, 231, 37]),
        ],
        t,
    )
}

fn save(
    dir: &Path,
    name: &str,
    w: usize,
    h: usize,
    f: impl Fn(usize, usize) -> Rgb,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut pixels = Vec::with_capacity(w * h * 3);
    for j in 0..h {
        for i in 0..w {
            pixels.extend_from_slice(&f(i, j));
        }
    }
    let file = std::io::BufWriter::new(std::fs::File::create(dir.join(name))?);
    let mut enc = png::Encoder::new(file, w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(&pixels)?;
    Ok(())
}
