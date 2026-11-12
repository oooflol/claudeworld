//! Bank regression scenario (`--bank-scenario`): a straight then bending channel cut through
//! 1.5 m of loam into a sand bed, a flood that fills it to about bankfull for hours of simulated
//! time and a recession, under hydro, erosion and granular matter. Reports how far the bank
//! edges retreated, the granular wedge failures, how far the thalweg moved, the conservation of
//! every sediment channel and the tick times, and writes before / after height maps and a cross
//! section at fixed stations.
//!
//! The scenario is the regression test of task F (bank failure and lateral erosion): a flood
//! that only moved the bed, as in the first storm of the real terrain, fails it.

use crate::erosion::{diff_png, relief_png};
use anyhow::{Context, Result};
use cw_core::coords::VoxelPos;
use cw_data::MaterialRegistry;
use cw_sim::Sim;
use cw_sim_granular::Granular;
use cw_sim_hydro::{Edge, Hydro, HydroConfig, InflowSource, RiverCrossing};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// Voxels per metre.
const VPM: f64 = 10.0;
/// Height of the world in voxels.
const HEIGHT_VOXELS: i32 = 200;
/// Floodplain height at the upstream edge in metres.
const PLAIN_M: f64 = 12.0;
/// Slope of the valley along the flow (m/m).
const SLOPE: f64 = 0.004;
/// Thickness of the loam of the floodplain (the height of the banks) in metres.
const LOAM_M: f64 = 1.5;
/// Thickness of the sand under the loam in metres.
const SAND_M: f64 = 2.0;
/// Half width of the channel in metres.
const HALF_WIDTH_M: f64 = 2.0;
/// Extra depth of the trough in the middle of the channel in metres (it gives the thalweg).
const TROUGH_M: f64 = 0.3;
/// Amplitude of the bend in metres.
const BEND_AMPLITUDE_M: f64 = 7.0;
/// Level of the bank face, as a fraction of the bank height from its toe (mid-bank), at which
/// the position of the face is read from a profile.
const EDGE_FRACTION: f64 = 0.5;

/// Options of the scenario.
#[derive(Clone, Debug)]
pub struct Options {
    /// Side of the square scene in metres.
    pub size_m: f32,
    /// Length of the straight reach before the bend in metres.
    pub straight_m: f64,
    /// Length of the bend in metres.
    pub bend_m: f64,
    /// Simulated minutes of constant rain over the catchment (the flood).
    pub flood_minutes: f64,
    /// Simulated minutes after the rain stopped.
    pub recession_minutes: f64,
    /// Rain over the catchment in mm/h (0: the river carries `base_flow_m3_s` and nothing else).
    pub rain_mm_h: f64,
    /// Drainage area of the river at the upstream edge in m2.
    pub catchment_m2: f64,
    /// Base flow of the river in m3/s.
    pub base_flow_m3_s: f64,
    /// Prefix of the PNG outputs (`_before`, `_after`, `_diff`, `_sections`).
    pub png_prefix: Option<PathBuf>,
    /// Seed.
    pub seed: u64,
}

impl Options {
    /// The full scenario: 2 hours of flood at bankfull and 30 minutes of recession over a reach
    /// of 64 m.
    pub fn full() -> Self {
        Self {
            size_m: 64.0,
            straight_m: 24.0,
            bend_m: 36.0,
            flood_minutes: 120.0,
            recession_minutes: 30.0,
            rain_mm_h: 30.0,
            catchment_m2: 3.6e6,
            base_flow_m3_s: 0.3,
            png_prefix: None,
            seed: 1,
        }
    }

    /// A short flood on a small reach: the river carries a bankfull discharge from the start.
    pub fn quick() -> Self {
        Self {
            size_m: 32.0,
            straight_m: 12.0,
            bend_m: 18.0,
            flood_minutes: 3.0,
            recession_minutes: 0.0,
            rain_mm_h: 0.0,
            catchment_m2: 1.0e6,
            base_flow_m3_s: 9.0,
            png_prefix: None,
            seed: 1,
        }
    }
}

/// Centreline of the channel in metres at `x_m`.
fn centre_z_m(o: &Options, x_m: f64) -> f64 {
    let size = f64::from(o.size_m);
    if x_m <= o.straight_m {
        0.5 * size
    } else {
        let t = ((x_m - o.straight_m) / o.bend_m).min(1.0);
        0.5 * size + BEND_AMPLITUDE_M * (std::f64::consts::PI * t).sin()
    }
}

/// Floodplain surface in metres at `x_m`.
fn plain_m(x_m: f64) -> f64 {
    PLAIN_M - SLOPE * x_m
}

/// Builds the reach: granite, sand, loam, a channel cut through the loam into the sand.
fn build(o: &Options, registry: &MaterialRegistry) -> Result<VoxelWorld> {
    let n = (f64::from(o.size_m) * VPM) as i32;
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
    let (granite, sand, loam) = (id("granite")?, id("sand")?, id("loam")?);
    for x in 0..n {
        let xm = (f64::from(x) + 0.5) / VPM;
        let zc = centre_z_m(o, xm);
        let plain = (plain_m(xm) * VPM).round() as i32;
        let loam_bottom = plain - (LOAM_M * VPM) as i32;
        let sand_bottom = loam_bottom - (SAND_M * VPM) as i32;
        for z in 0..n {
            let zm = (f64::from(z) + 0.5) / VPM;
            let dist = (zm - zc).abs();
            let (loam_top, sand_top) = if dist < HALF_WIDTH_M {
                // The channel: no loam, the sand bed has a trough in the middle.
                let trough = TROUGH_M * (1.0 - (dist / HALF_WIDTH_M).powi(2));
                (0, loam_bottom - (trough * VPM).round() as i32)
            } else {
                (plain, loam_bottom)
            };
            world.fill_box(
                VoxelPos::new(x, 0, z),
                VoxelPos::new(x + 1, sand_bottom, z + 1),
                granite,
            );
            world.fill_box(
                VoxelPos::new(x, sand_bottom, z),
                VoxelPos::new(x + 1, sand_top, z + 1),
                sand,
            );
            if loam_top > 0 {
                world.fill_box(
                    VoxelPos::new(x, loam_bottom, z),
                    VoxelPos::new(x + 1, loam_top, z + 1),
                    loam,
                );
            }
        }
    }
    let _ = world.take_edited_chunks();
    Ok(world)
}

/// The river enters at the west border along the channel.
struct Reach {
    o: Options,
}

impl InflowSource for Reach {
    fn crossings(&self, min_m: (f64, f64), _max_m: (f64, f64)) -> Vec<RiverCrossing> {
        let x = min_m.0 + 0.2;
        let bed = plain_m(x) - LOAM_M;
        vec![RiverCrossing {
            edge: Edge::West,
            along_m: centre_z_m(&self.o, x),
            half_width_m: HALF_WIDTH_M,
            discharge_m3_s: self.o.base_flow_m3_s,
            surface_m: if self.o.rain_mm_h > 0.0 {
                bed + 0.3
            } else {
                bed + 1.2
            },
            catchment_area_m2: self.o.catchment_m2,
        }]
    }
}

/// Surface height in metres of every voxel column (x fastest).
fn surface_map(world: &VoxelWorld, n: i32) -> Vec<f32> {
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
            out.push(top as f32 / VPM as f32);
        }
    }
    out
}

/// What a station profile shows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Station {
    /// Metres along the flow.
    pub x_m: f64,
    /// z of the top edge of the bank on the -z and the +z side, in metres.
    pub edge_z_m: [f64; 2],
    /// z of the lowest bed point (mean of the columns at the minimum) in metres.
    pub thalweg_z_m: f64,
}

/// Profile of the surface across the channel at station `x_m` (a row of voxel columns).
fn profile(map: &[f32], n: i32, x_m: f64) -> Vec<f32> {
    let x = ((x_m * VPM) as i32).clamp(0, n - 1);
    (0..n).map(|z| map[(z * n + x) as usize]).collect()
}

/// The stations of a profile: top edges of the banks and thalweg.
fn measure(o: &Options, map: &[f32], n: i32, x_m: f64) -> Station {
    let p = profile(map, n, x_m);
    let zc = centre_z_m(o, x_m);
    let plain = plain_m(x_m);
    let level = (plain - LOAM_M * (1.0 - EDGE_FRACTION)) as f32;
    let z_of = |i: usize| (i as f64 + 0.5) / VPM;
    let centre = ((zc * VPM) as usize).min(p.len() - 1);
    // From the middle of the channel outwards: the first column at the edge level.
    let mut edge = [zc - HALF_WIDTH_M, zc + HALF_WIDTH_M];
    for i in (0..=centre).rev() {
        if p[i] >= level {
            edge[0] = z_of(i);
            break;
        }
    }
    if let Some(i) = (centre..p.len()).find(|&i| p[i] >= level) {
        edge[1] = z_of(i);
    }
    // Thalweg: the lowest columns between the two edges.
    let lo = ((edge[0] * VPM) as usize).min(p.len() - 1);
    let hi = ((edge[1] * VPM) as usize).min(p.len() - 1);
    let min = p[lo..=hi].iter().copied().fold(f32::MAX, f32::min);
    let (mut sum, mut count) = (0.0, 0.0);
    for (i, &h) in p.iter().enumerate().take(hi + 1).skip(lo) {
        if h <= min + 1.0e-4 {
            sum += z_of(i);
            count += 1.0;
        }
    }
    Station {
        x_m,
        edge_z_m: edge,
        thalweg_z_m: sum / count,
    }
}

/// Numbers of a run.
#[derive(Clone, Debug)]
pub struct Report {
    /// Stations before and after.
    pub before: Vec<Station>,
    /// Stations after the run.
    pub after: Vec<Station>,
    /// Largest retreat of the face of the outer bank at mid-bank height at the stations of the
    /// bend, in metres.
    pub bend_retreat_m: f64,
    /// Largest retreat of the inner bank face at the stations of the bend, in metres.
    pub inner_retreat_m: f64,
    /// Mean lowering of the floodplain more than 3 m from the original banks, in metres; raised
    /// cells count as 0 so that deposits cannot cancel a stripped area.
    pub floodplain_lowering_m: f64,
    /// Largest retreat of a bank top edge anywhere, in metres.
    pub max_retreat_m: f64,
    /// Largest movement of the thalweg at a station in metres.
    pub thalweg_shift_m: f64,
    /// Granular wedge failures during the run.
    pub wedge_failures: u64,
    /// Voxels removed and added by the bed edits, per material name.
    pub edits: Vec<(String, u64, u64)>,
    /// Whether the identity of every sediment channel holds exactly (and the voxel census
    /// agrees with the edits).
    pub conservation_exact: bool,
    /// Hash of the final voxel world.
    pub world_hash: u64,
    /// Deepest water of the run in metres.
    pub max_depth_m: f64,
    /// Tick times in ms: p50, p95, max.
    pub tick_ms: [f64; 3],
    /// Simulated minutes.
    pub minutes: f64,
    /// Lines for the console.
    pub lines: Vec<String>,
}

/// Largest mean lowering of the floodplain that the full scenario accepts, in metres: 0.05 m is
/// half a voxel, rain splash and one voxel of local scour are not stripping, a floodplain
/// that loses half a voxel everywhere is.
#[cfg(test)]
const FLOODPLAIN_LOWERING_LIMIT_M: f64 = 0.05;
/// Lowering of a floodplain column, in metres, above which it counts as stripped in the report.
const STRIPPED_DROP_M: f64 = 0.2;
/// Cell size of the hydro grid in metres.
const CELL_M: f64 = 0.4;

/// Runs the scenario.
pub fn run(o: &Options, registry: &MaterialRegistry) -> Result<Report> {
    let started = Instant::now();
    let mut world = build(o, registry)?;
    let n = (f64::from(o.size_m) * VPM) as i32;
    let before_map = surface_map(&world, n);
    let census = |world: &VoxelWorld,
                  grains: &[cw_sim_granular::GrainView]|
     -> std::collections::BTreeMap<String, i128> {
        let mut c = std::collections::BTreeMap::new();
        for z in 0..n {
            for y in 0..HEIGHT_VOXELS {
                for x in 0..n {
                    let v = world.get(VoxelPos::new(x, y, z));
                    if !v.is_air()
                        && let Some(m) = registry.get(v.material())
                    {
                        *c.entry(m.name.clone()).or_insert(0i128) += 1;
                    }
                }
            }
        }
        // grains in flight are matter that has left the voxels for the moment
        for g in grains {
            if let Some(m) = registry.get(g.material) {
                *c.entry(m.name.clone()).or_insert(0i128) += 1;
            }
        }
        c
    };
    let census_before = census(&world, &[]);

    let gpu = cw_gpu::HeadlessGpu::new_blocking(cw_gpu::GpuConfig {
        optional_features: wgpu::Features::TIMESTAMP_QUERY,
        ..cw_gpu::GpuConfig::default()
    })
    .context("no GPU for the hydro subsystem")?;
    let mut cfg = HydroConfig {
        window_cells: ((f64::from(o.size_m) / CELL_M) as u32).div_ceil(8) * 8,
        evaporation_mm_per_day: 0.0,
        ..HydroConfig::default()
    };
    cfg.weather.storm_interval_mean_days = 1.0e9;
    let (mut hydro, handle) = Hydro::new(gpu.device, gpu.queue, cfg, o.seed)
        .context("cannot create the hydro subsystem")?;
    hydro.set_inflow_source(Arc::new(Reach { o: o.clone() }));
    let granular = Granular::new();
    let granular_handle = granular.handle();
    granular_handle.grains(); // enable the snapshots of the grains in flight
    granular_handle.set_soil_moisture(handle.moisture_source());
    let mut sim = Sim::new(o.seed);
    sim.add_subsystem(Box::new(granular), 1);
    sim.add_subsystem(Box::new(hydro), 1);
    handle.set_focus(0.5 * f64::from(o.size_m), 0.5 * f64::from(o.size_m));

    let dt = cw_core::time::TICK_DT_S;
    let mut tick_ms: Vec<f64> = Vec::new();
    let mut max_depth = 0.0f64;
    let mut run_ticks = |sim: &mut Sim, world: &mut VoxelWorld, ticks: u64| {
        for t in 0..ticks {
            sim.tick(world, registry);
            tick_ms.push(sim.stats().last_tick_ms);
            if t % 200 == 0 {
                max_depth = max_depth.max(handle.stats().max_depth_m);
            }
        }
    };
    // Warm-up: the river fills the channel.
    run_ticks(&mut sim, &mut world, (120.0 / dt) as u64);
    let wedges_start = granular_handle.stats().wedge_failures_total;
    if o.rain_mm_h > 0.0 {
        handle.set_rain_override_mm_h(Some(o.rain_mm_h));
    }
    run_ticks(&mut sim, &mut world, (o.flood_minutes * 60.0 / dt) as u64);
    if o.rain_mm_h > 0.0 {
        handle.set_rain_override_mm_h(Some(0.0));
    }
    run_ticks(
        &mut sim,
        &mut world,
        (o.recession_minutes * 60.0 / dt) as u64,
    );
    // Settle the debts and the debris.
    run_ticks(&mut sim, &mut world, 600);
    handle.request_sediment_totals();
    run_ticks(&mut sim, &mut world, 1);
    let ledger = handle.sediment();
    let wedge_failures = granular_handle.stats().wedge_failures_total - wedges_start;
    let after_map = surface_map(&world, n);
    let census_after = census(&world, &granular_handle.grains()[..]);

    let mut lines = Vec::new();
    let mut conservation_exact = true;
    let params = cw_sim_hydro::SedimentParams::new(registry).context("params")?;
    let mut edits = Vec::new();
    for (c, ch) in params.channels().iter().enumerate() {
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
        let delta = census_after.get(&name).copied().unwrap_or(0)
            - census_before.get(&name).copied().unwrap_or(0);
        let net = i128::from(ledger.added_voxels[c]) - i128::from(ledger.removed_voxels[c]);
        let ok = identity == 0 && delta == net;
        conservation_exact &= ok;
        if ledger.added_voxels[c] + ledger.removed_voxels[c] > 0 || delta != 0 {
            lines.push(format!(
                "{name:8} removed {:6} added {:6} voxels, border in {:.0} out {:.0} voxels, left in suspension {:.0}, identity {identity}, census change {delta} (edits {net}) {}",
                ledger.removed_voxels[c],
                ledger.added_voxels[c],
                ledger.border_in_bu[c] as f64 / 6250.0,
                ledger.border_out_bu[c] as f64 / 6250.0,
                ledger.grid_suspended_bu[c] as f64 / 6250.0,
                if ok { "exact" } else { "MISMATCH" }
            ));
        }
        edits.push((name, ledger.removed_voxels[c], ledger.added_voxels[c]));
    }

    // Stations: one in the straight, three in the first half of the bend (outer bank on the -z
    // side) and three in the second (outer bank on the +z side).
    let xs = [
        0.5 * o.straight_m,
        o.straight_m + 0.15 * o.bend_m,
        o.straight_m + 0.25 * o.bend_m,
        o.straight_m + 0.35 * o.bend_m,
        o.straight_m + 0.65 * o.bend_m,
        o.straight_m + 0.75 * o.bend_m,
        o.straight_m + 0.85 * o.bend_m,
    ];
    let before: Vec<Station> = xs.iter().map(|&x| measure(o, &before_map, n, x)).collect();
    let after: Vec<Station> = xs.iter().map(|&x| measure(o, &after_map, n, x)).collect();
    let (mut bend_retreat, mut inner_retreat, mut max_retreat, mut thalweg_shift) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (k, (b, a)) in before.iter().zip(&after).enumerate() {
        // retreat of each face: movement away from the channel
        let side = [b.edge_z_m[0] - a.edge_z_m[0], a.edge_z_m[1] - b.edge_z_m[1]];
        max_retreat = max_retreat.max(side[0]).max(side[1]);
        // the bend turns towards +z in its first half (outer bank on the -z side), back in the
        // second half (outer bank on the +z side)
        if k > 0 {
            let outer = if k <= 3 { 0 } else { 1 };
            bend_retreat = bend_retreat.max(side[outer]);
            inner_retreat = inner_retreat.max(side[1 - outer]);
        }
        thalweg_shift = thalweg_shift.max((a.thalweg_z_m - b.thalweg_z_m).abs());
        lines.push(format!(
            "station x {:.1} m: mid-bank faces {:.2} / {:.2} -> {:.2} / {:.2} m, thalweg {:.2} -> {:.2} m",
            b.x_m,
            b.edge_z_m[0],
            b.edge_z_m[1],
            a.edge_z_m[0],
            a.edge_z_m[1],
            b.thalweg_z_m,
            a.thalweg_z_m
        ));
    }
    // The floodplain away from the banks: mean lowering, so that a stripped plain cannot pass
    // for a retreating bank.
    // Only lowering counts: deposits elsewhere on the plain must not cancel a stripped area.
    let (mut lowered, mut count, mut stripped) = (0.0f64, 0u64, 0u64);
    for z in 0..n {
        for x in 50..n - 50 {
            let xm = (f64::from(x) + 0.5) / VPM;
            let zm = (f64::from(z) + 0.5) / VPM;
            if (zm - centre_z_m(o, xm)).abs() > HALF_WIDTH_M + 3.0 {
                let i = (z * n + x) as usize;
                let drop_m = f64::from(before_map[i] - after_map[i]).max(0.0);
                lowered += drop_m;
                count += 1;
                if drop_m > STRIPPED_DROP_M {
                    stripped += 1;
                }
            }
        }
    }
    let floodplain_lowering = lowered / count.max(1) as f64;
    let stripped_m2 = stripped as f64 / (VPM * VPM);
    lines.push(format!(
        "floodplain (more than 3 m from the banks) lowered by {floodplain_lowering:.3} m on average \
         (lowering only), {stripped_m2:.0} m2 lowered by more than {STRIPPED_DROP_M} m"
    ));
    let mut sorted = tick_ms.clone();
    sorted.sort_by(f64::total_cmp);
    let pct = |p: f64| sorted[((sorted.len() - 1) as f64 * p).round() as usize];
    let tick_stats = [pct(0.5), pct(0.95), sorted.last().copied().unwrap_or(0.0)];
    lines.push(format!(
        "{} ticks ({:.1} simulated minutes) in {:.0} s; tick ms p50 {:.2} p95 {:.2} max {:.1}; hydro gpu {:?}, sediment gpu {:?}",
        sorted.len(),
        sorted.len() as f64 * dt / 60.0,
        started.elapsed().as_secs_f64(),
        tick_stats[0],
        tick_stats[1],
        tick_stats[2],
        handle.gpu_timing(),
        handle.sediment_gpu_timing(),
    ));
    for sub in &sim.stats().subsystems {
        lines.push(format!(
            "  {}: avg {:.3} ms, max {:.1} ms",
            sub.name, sub.avg_ms, sub.max_ms
        ));
    }
    for (name, report) in sim.check_invariants(&world) {
        if !report.violations.is_empty() {
            lines.push(format!(
                "INVARIANT VIOLATIONS in {name}: {:?}",
                report.violations
            ));
            conservation_exact = false;
        }
    }
    lines.push(format!(
        "hydro ledger exact: {}; deepest water {:.2} m",
        handle.stats().ledger_ok,
        max_depth
    ));
    if !handle.stats().ledger_ok {
        conservation_exact = false;
    }
    if let Some(prefix) = &o.png_prefix {
        let p = |suffix: &str| PathBuf::from(format!("{}_{suffix}.png", prefix.display()));
        let nn = n as usize;
        let lo = before_map.iter().copied().fold(f32::MAX, f32::min);
        let hi = before_map.iter().copied().fold(f32::MIN, f32::max);
        relief_png(&before_map, nn, &p("before"), lo, hi)?;
        relief_png(&after_map, nn, &p("after"), lo, hi)?;
        diff_png(&before_map, &after_map, nn, &p("diff"), 0.5)?;
        sections_png(o, &before_map, &after_map, n, &xs, &p("sections"))?;
        lines.push(format!(
            "maps: {}_{{before,after,diff,sections}}.png",
            prefix.display()
        ));
    }
    Ok(Report {
        before,
        after,
        bend_retreat_m: bend_retreat,
        inner_retreat_m: inner_retreat,
        floodplain_lowering_m: floodplain_lowering,
        max_retreat_m: max_retreat,
        thalweg_shift_m: thalweg_shift,
        wedge_failures,
        edits,
        conservation_exact,
        world_hash: world.content_hash(),
        max_depth_m: max_depth,
        tick_ms: tick_stats,
        minutes: sorted.len() as f64 * dt / 60.0,
        lines,
    })
}

/// Cross sections at the stations, side by side: before in grey, after in red, 12 m wide around
/// the centre of the channel, 5 m high.
fn sections_png(
    o: &Options,
    before: &[f32],
    after: &[f32],
    n: i32,
    xs: &[f64],
    path: &std::path::Path,
) -> Result<()> {
    let (pw, ph) = (480usize, 300usize);
    let width = pw * xs.len();
    let mut img = vec![255u8; width * ph * 4];
    let put = |img: &mut Vec<u8>, x: usize, y: usize, c: [u8; 3]| {
        if x < width && y < ph {
            let i = (y * width + x) * 4;
            img[i..i + 3].copy_from_slice(&c);
        }
    };
    for (k, &x_m) in xs.iter().enumerate() {
        let zc = centre_z_m(o, x_m);
        let top = plain_m(x_m) + 0.5;
        for (map, colour) in [(before, [120u8, 120, 120]), (after, [200u8, 40, 40])] {
            let p = profile(map, n, x_m);
            for px in 0..pw {
                let z = zc - 6.0 + 12.0 * px as f64 / pw as f64;
                let i = ((z * VPM) as usize).min(p.len() - 1);
                let h = f64::from(p[i]);
                let py = ((top - h) / 5.0 * ph as f64).clamp(0.0, ph as f64 - 1.0) as usize;
                for dy in 0..3 {
                    put(&mut img, k * pw + px, (py + dy).min(ph - 1), colour);
                }
            }
        }
        for y in 0..ph {
            put(&mut img, k * pw, y, [0, 0, 0]);
        }
    }
    let file =
        std::fs::File::create(path).with_context(|| format!("cannot create {}", path.display()))?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), width as u32, ph as u32);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().context("png header")?;
    writer.write_image_data(&img).context("png data")?;
    Ok(())
}

/// Prints a report.
pub fn print(r: &Report) {
    for l in &r.lines {
        println!("{l}");
    }
    let removed: u64 = r.edits.iter().map(|e| e.1).sum();
    let added: u64 = r.edits.iter().map(|e| e.2).sum();
    println!(
        "{:.0} simulated minutes, deepest water {:.2} m, {removed} voxels removed and {added} added, tick ms p50 {:.2} p95 {:.2} max {:.1}, {} stations",
        r.minutes,
        r.max_depth_m,
        r.tick_ms[0],
        r.tick_ms[1],
        r.tick_ms[2],
        r.before.len().min(r.after.len())
    );
    println!(
        "bank retreat: outer face at the bend {:.2} m, inner {:.2} m, anywhere {:.2} m, floodplain lowered {:.3} m; wedge failures {}; thalweg moved {:.2} m; conservation {}; world hash {:016x}",
        r.bend_retreat_m,
        r.inner_retreat_m,
        r.max_retreat_m,
        r.floodplain_lowering_m,
        r.wedge_failures,
        r.thalweg_shift_m,
        if r.conservation_exact {
            "exact"
        } else {
            "BROKEN"
        },
        r.world_hash
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn registry() -> MaterialRegistry {
        MaterialRegistry::load_bundled().expect("materials")
    }

    /// The short flood on the small reach: it runs, conserves every channel exactly and is
    /// bit-identical across two runs.
    #[test]
    fn a_short_flood_on_a_small_reach_conserves_and_repeats() {
        let reg = registry();
        let o = Options::quick();
        let (a, b) = match (run(&o, &reg), run(&o, &reg)) {
            (Ok(a), Ok(b)) => (a, b),
            (Err(e), _) | (_, Err(e)) if format!("{e:#}").contains("GPU") => {
                eprintln!("no GPU ({e:#}); skipping");
                return;
            }
            (Err(e), _) | (_, Err(e)) => panic!("{e:#}"),
        };
        print(&a);
        assert!(a.conservation_exact, "{:?}", a.lines);
        assert_eq!(a.world_hash, b.world_hash, "two runs differ");
        assert_eq!(a.edits, b.edits);
        assert_eq!(a.wedge_failures, b.wedge_failures);
        assert_eq!(a.before, b.before);
        assert_eq!(a.after, b.after);
        assert!(a.max_depth_m > 0.5, "the channel carried water");
        let removed: u64 = a.edits.iter().map(|e| e.1).sum();
        assert!(removed > 0, "the flood moved sediment");
    }

    /// Two hours of bankfull flood and half an hour of recession over the 64 m reach: the
    /// regression test of the bank rules (`cargo test -p cw_headless -- --ignored`).
    #[test]
    #[ignore = "simulates 2.5 hours (about 20 minutes of wall time)"]
    fn the_full_flood_retreats_the_banks_and_moves_the_thalweg() {
        let reg = registry();
        let r = run(&Options::full(), &reg).expect("scenario");
        print(&r);
        assert!(r.conservation_exact);
        assert!(
            r.floodplain_lowering_m < FLOODPLAIN_LOWERING_LIMIT_M,
            "the floodplain was stripped: {:.3} m",
            r.floodplain_lowering_m
        );
        assert!(
            r.bend_retreat_m >= CELL_M,
            "no bank retreated by a cell: {:.2} m",
            r.bend_retreat_m
        );
        assert!(r.wedge_failures >= 1, "no wedge failure on a bank");
        assert!(r.thalweg_shift_m >= 0.1, "the thalweg did not move");
    }
}
