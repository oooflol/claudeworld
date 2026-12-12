//! Erosion fast-forward (`--erosion-years N`): a synthetic alluvial valley (a meandering sand
//! channel in a loam floodplain over gravel and granite, hills at the sides) under hydro, erosion
//! and granular matter, driven by storms, with before / after height maps and the conservation
//! check of every sediment material.
//!
//! Time is compressed: a year is `storms_per_year` design storms, each followed by a recession,
//! and the dry weeks between them are not simulated (nothing moves then). Everything else is
//! the real simulation at 20 Hz.

use anyhow::{Context, Result};
use cw_core::coords::VoxelPos;
use cw_data::MaterialRegistry;
use cw_sim::Sim;
use cw_sim_granular::Granular;
use cw_sim_hydro::{Edge, Hydro, HydroConfig, HydroHandle, InflowSource, RiverCrossing};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Voxels per metre.
const VOXELS_PER_M: f64 = 10.0;
/// Height of the world in voxels (25.6 m).
const HEIGHT_VOXELS: i32 = 256;
/// Ground height at the upstream edge in metres.
const UPSTREAM_GROUND_M: f64 = 12.0;
/// Valley slope along the flow (m/m).
const VALLEY_SLOPE: f64 = 0.01;
/// Half width of the flat floodplain in metres.
const FLOODPLAIN_HALF_M: f64 = 30.0;
/// Slope of the hills beside the floodplain (m/m).
const HILL_SLOPE: f64 = 0.2;
/// Channel: bed half width and depth in metres, meander amplitude and wavelength.
const CHANNEL_HALF_WIDTH_M: f64 = 1.6;
const CHANNEL_DEPTH_M: f64 = 1.0;
const MEANDER_AMPLITUDE_M: f64 = 9.0;
const MEANDER_WAVELENGTH_M: f64 = 70.0;
/// Thickness of the layers under the floodplain surface in metres: loam, sand, gravel.
const LOAM_M: f64 = 1.0;
const SAND_M: f64 = 1.2;
const GRAVEL_M: f64 = 1.0;

/// Options of the fast-forward.
#[derive(Clone, Debug)]
pub struct Options {
    /// Simulated years (storm years, see the module docs).
    pub years: f64,
    /// Design storms per year.
    pub storms_per_year: u32,
    /// Peak rain of a design storm in mm/h.
    pub storm_peak_mm_h: f64,
    /// Duration of a design storm in minutes.
    pub storm_minutes: f64,
    /// Simulated minutes after each storm.
    pub recession_minutes: f64,
    /// Base flow of the river in m3/s.
    pub base_flow_m3_s: f64,
    /// Drainage area of the river at the upstream edge in m2 (sets the flood hydrograph).
    pub catchment_m2: f64,
    /// Scene size in metres (square, multiple of 12.8 m).
    pub size_m: f32,
    /// Prefix of the PNG height maps (`<prefix>_before.png`, `_after.png`, `_diff.png`).
    pub png_prefix: Option<PathBuf>,
    /// Seed.
    pub seed: u64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            years: 1.0,
            storms_per_year: 4,
            storm_peak_mm_h: 80.0,
            storm_minutes: 20.0,
            recession_minutes: 5.0,
            base_flow_m3_s: 0.5,
            catchment_m2: 1.0e6,
            size_m: 128.0,
            png_prefix: None,
            seed: 1,
        }
    }
}

/// Centreline of the channel in metres at `x_m`.
fn centre_z_m(x_m: f64, size_m: f64) -> f64 {
    0.5 * size_m + MEANDER_AMPLITUDE_M * (std::f64::consts::TAU * x_m / MEANDER_WAVELENGTH_M).sin()
}

/// Floodplain / hill surface in metres at `(x, z)`, without the channel.
fn ground_m(x_m: f64, z_m: f64, size_m: f64) -> f64 {
    let valley = UPSTREAM_GROUND_M - VALLEY_SLOPE * x_m;
    let off = (z_m - 0.5 * size_m).abs();
    valley + HILL_SLOPE * (off - FLOODPLAIN_HALF_M).max(0.0)
}

/// Builds the valley.
pub fn build_scene(registry: &MaterialRegistry, size_m: f32) -> Result<VoxelWorld> {
    let n = (f64::from(size_m) * VOXELS_PER_M) as i32;
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(n, HEIGHT_VOXELS, n),
    ));
    let id = |name: &str| -> Result<Voxel> {
        Ok(Voxel::from_material(
            registry
                .id_of(name)
                .with_context(|| format!("no material `{name}`"))?,
        ))
    };
    let (granite, gravel, sand, loam) = (id("granite")?, id("gravel")?, id("sand")?, id("loam")?);
    let size = f64::from(size_m);
    for x in 0..n {
        let xm = (f64::from(x) + 0.5) / VOXELS_PER_M;
        let zc = centre_z_m(xm, size);
        // Runs of equal columns along z are written as boxes.
        for z in 0..n {
            let zm = (f64::from(z) + 0.5) / VOXELS_PER_M;
            let mut surface = ground_m(xm, zm, size);
            let on_floodplain = (zm - 0.5 * size).abs() <= FLOODPLAIN_HALF_M + 15.0;
            let dist = (zm - zc).abs();
            let in_channel = dist < CHANNEL_HALF_WIDTH_M;
            if in_channel {
                surface -= CHANNEL_DEPTH_M;
            }
            let top = (surface * VOXELS_PER_M).round() as i32;
            let loam_m = if in_channel || !on_floodplain {
                // Hills carry a thin loam mantle; the channel has none.
                if in_channel { 0.0 } else { 0.6 }
            } else {
                LOAM_M
            };
            // Layers of the alluvium follow the undisturbed floodplain surface.
            let plain = (ground_m(xm, zm, size) * VOXELS_PER_M).round() as i32;
            let loam_bottom = if on_floodplain {
                plain - (LOAM_M * VOXELS_PER_M) as i32
            } else {
                top - (loam_m * VOXELS_PER_M) as i32
            };
            let sand_bottom = loam_bottom - (SAND_M * VOXELS_PER_M) as i32;
            let gravel_bottom = sand_bottom - (GRAVEL_M * VOXELS_PER_M) as i32;
            let (x, z) = (x, z);
            if on_floodplain {
                world.fill_box(
                    VoxelPos::new(x, 0, z),
                    VoxelPos::new(x + 1, gravel_bottom, z + 1),
                    granite,
                );
                world.fill_box(
                    VoxelPos::new(x, gravel_bottom, z),
                    VoxelPos::new(x + 1, sand_bottom.min(top), z + 1),
                    gravel,
                );
                if sand_bottom < top {
                    world.fill_box(
                        VoxelPos::new(x, sand_bottom, z),
                        VoxelPos::new(x + 1, loam_bottom.min(top), z + 1),
                        sand,
                    );
                }
                if loam_bottom < top {
                    world.fill_box(
                        VoxelPos::new(x, loam_bottom, z),
                        VoxelPos::new(x + 1, top, z + 1),
                        loam,
                    );
                }
            } else {
                world.fill_box(
                    VoxelPos::new(x, 0, z),
                    VoxelPos::new(x + 1, loam_bottom, z + 1),
                    granite,
                );
                world.fill_box(
                    VoxelPos::new(x, loam_bottom, z),
                    VoxelPos::new(x + 1, top, z + 1),
                    loam,
                );
            }
        }
    }
    // The generated scene is the initial state, not an edit.
    let _ = world.take_edited_chunks();
    Ok(world)
}

/// The river of the scene: enters at the west border along the channel.
struct Valley {
    size_m: f64,
    base_flow_m3_s: f64,
    catchment_m2: f64,
}

impl InflowSource for Valley {
    fn crossings(&self, min_m: (f64, f64), _max_m: (f64, f64)) -> Vec<RiverCrossing> {
        let bed = ground_m(min_m.0 + 0.2, 0.5 * self.size_m, self.size_m) - CHANNEL_DEPTH_M;
        vec![RiverCrossing {
            edge: Edge::West,
            along_m: centre_z_m(min_m.0 + 0.2, self.size_m),
            half_width_m: CHANNEL_HALF_WIDTH_M,
            discharge_m3_s: self.base_flow_m3_s,
            // The stage of the base flow: 0.3 m over the bed.
            surface_m: bed + 0.3,
            catchment_area_m2: self.catchment_m2,
        }]
    }
}

/// Surface height in metres of every voxel column (x fastest).
pub fn surface_map(world: &VoxelWorld, size_m: f32) -> Vec<f32> {
    let n = (f64::from(size_m) * VOXELS_PER_M) as i32;
    let mut out = Vec::with_capacity((n * n) as usize);
    for z in 0..n {
        for x in 0..n {
            let mut top = 0;
            for y in (0..HEIGHT_VOXELS).rev() {
                if !world.get(VoxelPos::new(x, y, z)).is_air() {
                    top = y + 1;
                    break;
                }
            }
            out.push(top as f32 / VOXELS_PER_M as f32);
        }
    }
    out
}

/// Voxels per material over the whole world.
fn census(world: &VoxelWorld, registry: &MaterialRegistry, size_m: f32) -> Vec<(String, u64)> {
    let n = (f64::from(size_m) * VOXELS_PER_M) as i32;
    let mut counts: std::collections::BTreeMap<usize, u64> = std::collections::BTreeMap::new();
    for z in 0..n {
        for y in 0..HEIGHT_VOXELS {
            for x in 0..n {
                let v = world.get(VoxelPos::new(x, y, z));
                if !v.is_air() {
                    *counts.entry(v.material().index()).or_insert(0) += 1;
                }
            }
        }
    }
    counts
        .into_iter()
        .filter_map(|(i, c)| {
            cw_core::ids::MaterialId::from_index(i)
                .and_then(|id| registry.get(id))
                .map(|m| (m.name.clone(), c))
        })
        .collect()
}

/// Colour relief of a height map: hillshade (sun from the north-west) times a hypsometric
/// tint, as RGBA8.
pub(crate) fn relief_png(heights: &[f32], n: usize, path: &Path, lo: f32, hi: f32) -> Result<()> {
    let mut rgba = vec![255u8; n * n * 4];
    let at = |x: usize, z: usize| heights[z.min(n - 1) * n + x.min(n - 1)];
    for z in 0..n {
        for x in 0..n {
            let gx = (at(x + 1, z) - at(x.saturating_sub(1), z)) / 0.2;
            let gz = (at(x, z + 1) - at(x, z.saturating_sub(1))) / 0.2;
            let nl = (gx * gx + gz * gz + 1.0).sqrt();
            let shade = ((-0.5 * (-gx) - 0.5 * (-gz) + std::f32::consts::FRAC_1_SQRT_2) / nl * 1.2)
                .clamp(0.25, 1.0);
            let t = ((at(x, z) - lo) / (hi - lo)).clamp(0.0, 1.0);
            let (r, g, b) = (
                0.35 + 0.5 * t,
                0.45 + 0.35 * (1.0 - (2.0 * t - 1.0).abs()),
                0.3 + 0.4 * t,
            );
            let i = (z * n + x) * 4;
            rgba[i] = (r * shade * 255.0) as u8;
            rgba[i + 1] = (g * shade * 255.0) as u8;
            rgba[i + 2] = (b * shade * 255.0) as u8;
        }
    }
    write_png(path, n as u32, &rgba)
}

/// Difference map: erosion in red, deposition in blue, saturating at `range` metres.
pub(crate) fn diff_png(
    before: &[f32],
    after: &[f32],
    n: usize,
    path: &Path,
    range: f32,
) -> Result<()> {
    let mut rgba = vec![255u8; n * n * 4];
    for i in 0..n * n {
        let d = (after[i] - before[i]) / range;
        let (r, g, b) = if d < 0.0 {
            (1.0, 1.0 + d.max(-1.0), 1.0 + d.max(-1.0))
        } else {
            (1.0 - d.min(1.0), 1.0 - d.min(1.0), 1.0)
        };
        rgba[i * 4] = (r * 255.0) as u8;
        rgba[i * 4 + 1] = (g * 255.0) as u8;
        rgba[i * 4 + 2] = (b * 255.0) as u8;
    }
    write_png(path, n as u32, &rgba)
}

pub(crate) fn write_png(path: &Path, n: u32, rgba: &[u8]) -> Result<()> {
    let file =
        std::fs::File::create(path).with_context(|| format!("cannot create {}", path.display()))?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), n, n);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().context("png header")?;
    writer.write_image_data(rgba).context("png data")?;
    Ok(())
}

/// Runs the fast-forward and prints the report.
pub fn run(o: &Options, registry: &MaterialRegistry) -> Result<()> {
    let started = Instant::now();
    let mut world = build_scene(registry, o.size_m)?;
    let n = (f64::from(o.size_m) * VOXELS_PER_M) as usize;
    println!(
        "valley: {:.0} x {:.0} m, {} chunks, built in {:.1} s",
        o.size_m,
        o.size_m,
        world.chunk_count(),
        started.elapsed().as_secs_f64()
    );
    let before_map = surface_map(&world, o.size_m);
    let before_census = census(&world, registry, o.size_m);

    let gpu = cw_gpu::HeadlessGpu::new_blocking(cw_gpu::GpuConfig {
        optional_features: wgpu::Features::TIMESTAMP_QUERY,
        ..cw_gpu::GpuConfig::default()
    })
    .context("no GPU for the hydro subsystem")?;
    let mut cfg = HydroConfig {
        window_cells: ((f64::from(o.size_m) / 0.4) as u32).div_ceil(8) * 8,
        evaporation_mm_per_day: 0.0,
        ..HydroConfig::default()
    };
    cfg.weather.storm_interval_mean_days = 1.0e9;
    // Debugging switches for A / B runs.
    cfg.erosion = std::env::var("EROSION_OFF").is_err();
    let (mut hydro, handle) = Hydro::new(gpu.device, gpu.queue, cfg, o.seed)
        .context("cannot create the hydro subsystem")?;
    hydro.set_inflow_source(Arc::new(Valley {
        size_m: f64::from(o.size_m),
        base_flow_m3_s: o.base_flow_m3_s,
        catchment_m2: o.catchment_m2,
    }));
    let granular = Granular::new();
    let granular_handle = granular.handle();
    if std::env::var("EROSION_NO_MOISTURE").is_err() {
        granular_handle.set_soil_moisture(handle.moisture_source());
    }
    let mut sim = Sim::new(o.seed);
    sim.add_subsystem(Box::new(granular), 1);
    sim.add_subsystem(Box::new(hydro), 1);
    let centre = f64::from(o.size_m) * 0.5;
    handle.set_focus(centre, centre);

    let dt = cw_core::time::TICK_DT_S;
    let storm_ticks = (o.storm_minutes * 60.0 / dt) as u64;
    let recession_ticks = (o.recession_minutes * 60.0 / dt) as u64;
    let storms = (o.years * f64::from(o.storms_per_year)).round().max(1.0) as u32;
    // A few minutes of base flow first so the channel is full when the first storm arrives.
    let warm_ticks = (180.0 / dt) as u64;
    let mut tick_ms: Vec<f64> = Vec::new();
    let progress = std::env::var("EROSION_PROGRESS").is_ok();
    let mut run_ticks = |sim: &mut Sim, world: &mut VoxelWorld, ticks: u64| {
        for _ in 0..ticks {
            sim.tick(world, registry);
            tick_ms.push(sim.stats().last_tick_ms);
            if progress && tick_ms.len().is_multiple_of(1000) {
                let g = granular_handle.stats();
                let h = handle.stats();
                println!(
                    "tick {}: {:.1} ms; granular {} busy of {} chunks, {} grains, {} wedges; hydro wet {} cells, substeps {}, deepest {:.2} m, rain {:.0} mm/h",
                    tick_ms.len(),
                    tick_ms[tick_ms.len() - 1000..].iter().sum::<f64>() / 1000.0,
                    g.busy_chunks,
                    g.scanned_chunks,
                    g.grains,
                    g.wedge_failures_total,
                    h.wet_cells,
                    h.substeps,
                    h.max_depth_m,
                    h.rain_mm_h
                );
            }
        }
    };
    run_ticks(&mut sim, &mut world, warm_ticks);
    for k in 0..storms {
        handle.trigger_storm(o.storm_peak_mm_h, o.storm_minutes * 60.0);
        run_ticks(&mut sim, &mut world, storm_ticks + recession_ticks);
        let l = handle.sediment();
        let s = handle.stats();
        println!(
            "storm {}/{}: {:.0} s wall, rain {:.0} m3, out {:.0} m3, edits +{} -{} voxels, wedge failures {}",
            k + 1,
            storms,
            started.elapsed().as_secs_f64(),
            s.rain_m3,
            s.boundary_out_m3,
            l.added_voxels.iter().sum::<u64>(),
            l.removed_voxels.iter().sum::<u64>(),
            granular_handle.stats().wedge_failures_total
        );
    }
    // Let the granular matter settle and settle the debts.
    run_ticks(&mut sim, &mut world, 200);
    handle.request_sediment_totals();
    run_ticks(&mut sim, &mut world, 1);
    let ledger = handle.sediment();
    let after_map_live = surface_map(&world, o.size_m);

    // Conservation of every sediment material: the identity of the ledger and the census of the
    // voxels of the world (before the window is flushed).
    println!("--- sediment (BU = 1.6e-7 m3, voxel = 6250 BU)");
    let mut all_ok = true;
    let reg_params = cw_sim_hydro::SedimentParams::new(registry).context("params")?;
    let after_census = census(&world, registry, o.size_m);
    let count_of = |c: &[(String, u64)], name: &str| -> i128 {
        c.iter()
            .find(|(n, _)| n == name)
            .map_or(0, |(_, v)| i128::from(*v))
    };
    for (c, ch) in reg_params.channels().iter().enumerate() {
        let name = registry
            .get(ch.material)
            .map_or("?".to_owned(), |m| m.name.clone());
        let identity = i128::from(ledger.grid_suspended_bu[c])
            + i128::from(ledger.grid_pending_bu[c])
            + 6250
                * (i128::from(ledger.debt_voxels[c]) + i128::from(ledger.added_voxels[c])
                    - i128::from(ledger.removed_voxels[c]))
            + i128::from(ledger.border_out_bu[c])
            - i128::from(ledger.border_in_bu[c])
            + i128::from(ledger.exited_suspended_bu[c])
            + i128::from(ledger.exited_pending_bu[c])
            + i128::from(ledger.abandoned_bu[c]);
        let census_delta = count_of(&after_census, &name) - count_of(&before_census, &name);
        let edits = i128::from(ledger.added_voxels[c]) - i128::from(ledger.removed_voxels[c]);
        // Debris of granular failures is not an edit of the bed; moved voxels conserve the
        // census, so the difference must be zero.
        let ok = identity == 0 && census_delta == edits;
        all_ok &= ok;
        if ledger.added_voxels[c] + ledger.removed_voxels[c] > 0
            || ledger.grid_suspended_bu[c] > 0
            || census_delta != 0
        {
            println!(
                "{name:8} removed {:7} added {:7} voxels, owed {:4}, suspended {:9} BU, out {:10} BU; identity {} census change {} (edits {}) {}",
                ledger.removed_voxels[c],
                ledger.added_voxels[c],
                ledger.debt_voxels[c],
                ledger.grid_suspended_bu[c],
                ledger.border_out_bu[c],
                identity,
                census_delta,
                edits,
                if ok { "exact" } else { "MISMATCH" }
            );
        }
    }
    println!(
        "sediment conservation: {}",
        if all_ok { "exact" } else { "BROKEN" }
    );
    // Height change statistics.
    let (mut eroded, mut deposited, mut max_down, mut max_up, mut changed) =
        (0.0f64, 0.0f64, 0.0f32, 0.0f32, 0u64);
    for (a, b) in before_map.iter().zip(&after_map_live) {
        let d = b - a;
        if d.abs() > 1.0e-4 {
            changed += 1;
        }
        if d < 0.0 {
            eroded += f64::from(-d);
            max_down = max_down.max(-d);
        } else {
            deposited += f64::from(d);
            max_up = max_up.max(d);
        }
    }
    let column_m2 = 0.01;
    println!(
        "surface change: {changed} columns; lowered by up to {max_down:.2} m ({:.1} m3 total), raised by up to {max_up:.2} m ({:.1} m3 total)",
        eroded * column_m2,
        deposited * column_m2
    );
    let g = granular_handle.stats();
    println!(
        "granular: {} wedge failures, {} grains in flight",
        g.wedge_failures_total, g.grains
    );
    let mut sorted = tick_ms.clone();
    sorted.sort_by(f64::total_cmp);
    let pct = |p: f64| sorted[((sorted.len() - 1) as f64 * p).round() as usize];
    println!(
        "{} ticks ({:.1} simulated minutes) in {:.0} s; tick ms p50 {:.2} p95 {:.2} max {:.1}; hydro gpu {:?}, sediment gpu {:?}",
        sorted.len(),
        sorted.len() as f64 * dt / 60.0,
        started.elapsed().as_secs_f64(),
        pct(0.5),
        pct(0.95),
        sorted.last().copied().unwrap_or(0.0),
        handle.gpu_timing(),
        handle.sediment_gpu_timing(),
    );
    report_hydro(&handle);
    for sub in &sim.stats().subsystems {
        println!(
            "  {}: avg {:.3} ms, max {:.1} ms",
            sub.name, sub.avg_ms, sub.max_ms
        );
    }
    for (name, report) in sim.check_invariants(&world) {
        if !report.violations.is_empty() {
            println!("INVARIANT VIOLATIONS in {name}: {:?}", report.violations);
        }
    }
    if let Some(prefix) = &o.png_prefix {
        let lo = before_map.iter().copied().fold(f32::MAX, f32::min);
        let hi = before_map.iter().copied().fold(f32::MIN, f32::max);
        let p = |suffix: &str| PathBuf::from(format!("{}_{suffix}.png", prefix.display()));
        relief_png(&before_map, n, &p("before"), lo, hi)?;
        relief_png(&after_map_live, n, &p("after"), lo, hi)?;
        diff_png(&before_map, &after_map_live, n, &p("diff"), 1.0)?;
        println!(
            "height maps: {}_{{before,after,diff}}.png",
            prefix.display()
        );
    }
    Ok(())
}

fn report_hydro(handle: &HydroHandle) {
    let s = handle.stats();
    println!(
        "hydro: ledger exact: {}, rain {:.0} m3, inflow {:.0} m3, out {:.0} m3",
        s.ledger_ok, s.rain_m3, s.inflow_m3, s.boundary_out_m3
    );
}
