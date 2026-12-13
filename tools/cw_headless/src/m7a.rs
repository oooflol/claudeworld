//! The M7a acceptance demos (`--m7-water-year`, `--m7-greening`, `--m7-erosion`): climate, hydro,
//! soil and plants fast-forwarded over small synthetic scenes, with CSV time series, a summary and
//! the exactness checks of every ledger.
//!
//! Time is compressed the way the plant layer allows: the game day is `day_s` seconds of
//! simulated time instead of 2400 s (plants, snow melt and evaporation run at game time, see
//! M7a decision 3); rain, hydro and granular matter stay physical, at 20 Hz. Every run prints the
//! compression it used.

use anyhow::{Context, Result, bail};
use cw_core::coords::VoxelPos;
use cw_data::{MaterialRegistry, PlantRegistry};
use cw_gpu::{GpuConfig, HeadlessGpu};
use cw_sim::Sim;
use cw_sim::climate::ClimatePort;
use cw_sim_climate::{Climate, ClimateConfig, ClimateHandle, UniformClimatology};
use cw_sim_granular::{Granular, GranularHandle};
use cw_sim_hydro::{Hydro, HydroConfig, HydroHandle};
use cw_sim_plants::soil::SoilColumn;
use cw_sim_plants::{Habitat, Plants, PlantsConfig, PlantsHandle};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Voxels per metre.
const VPM: i32 = 10;
/// Simulated seconds per tick.
const TICK_S: f64 = cw_core::time::TICK_DT_S;
/// Seconds per game day on a real clock.
const GAME_DAY_S: f64 = 86_400.0;
/// Edge of a plant cell in voxels.
const CELL_VOXELS: i32 = 4;

/// Which demo to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Demo {
    /// A scripted game year of climate, hydro and plants.
    WaterYear,
    /// A wet valley against a dry control.
    Greening,
    /// A forested slope against a deforested one under the same storm.
    Erosion,
}

/// Options of a demo run.
#[derive(Clone, Debug)]
pub struct Options {
    /// The demo.
    pub demo: Demo,
    /// Output directory (default `target/demo/m7a/<demo>`).
    pub out: Option<PathBuf>,
    /// Seed.
    pub seed: u64,
    /// Short variant for smoke tests.
    pub quick: bool,
}

/// Runs the demo.
pub fn run(o: &Options, registry: &Arc<MaterialRegistry>) -> Result<()> {
    let dir = o.out.clone().unwrap_or_else(|| {
        PathBuf::from(match o.demo {
            Demo::WaterYear => "target/demo/m7a/water",
            Demo::Greening => "target/demo/m7a/greening",
            Demo::Erosion => "target/demo/m7a/erosion",
        })
    });
    std::fs::create_dir_all(&dir).with_context(|| format!("cannot create {}", dir.display()))?;
    match o.demo {
        Demo::WaterYear => water_year(o, registry, &dir),
        Demo::Greening => greening(o, registry, &dir),
        Demo::Erosion => erosion(o, registry, &dir),
    }
}

// ---------------------------------------------------------------------------------------------
// Shared pieces
// ---------------------------------------------------------------------------------------------

/// A small CSV writer: the header once, then rows.
struct Csv {
    text: String,
}

impl Csv {
    fn new(header: &str) -> Self {
        Self {
            text: format!("{header}\n"),
        }
    }

    fn row(&mut self, fields: &[String]) {
        self.text.push_str(&fields.join(","));
        self.text.push('\n');
    }

    fn save(&self, path: &Path) -> Result<()> {
        std::fs::write(path, &self.text).with_context(|| format!("cannot write {}", path.display()))
    }
}

fn id_voxel(registry: &MaterialRegistry, name: &str) -> Result<Voxel> {
    Ok(Voxel::from_material(
        registry
            .id_of(name)
            .with_context(|| format!("no material `{name}`"))?,
    ))
}

/// A world of loam over granite whose surface is `top_voxels(x, z)`; `loam_voxels` thick.
fn loam_world(
    registry: &MaterialRegistry,
    size_voxels: i32,
    height_voxels: i32,
    loam_voxels: i32,
    top_voxels: impl Fn(i32, i32) -> i32,
) -> Result<VoxelWorld> {
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(size_voxels, height_voxels, size_voxels),
    ));
    let (granite, loam) = (id_voxel(registry, "granite")?, id_voxel(registry, "loam")?);
    for x in 0..size_voxels {
        for z in 0..size_voxels {
            let top = top_voxels(x, z);
            world.fill_box(
                VoxelPos::new(x, 0, z),
                VoxelPos::new(x + 1, top - loam_voxels, z + 1),
                granite,
            );
            world.fill_box(
                VoxelPos::new(x, top - loam_voxels, z),
                VoxelPos::new(x + 1, top, z + 1),
                loam,
            );
        }
    }
    // The generated scene is the initial state, not an edit.
    let _ = world.take_edited_chunks();
    Ok(world)
}

/// Fertile soil that pays for a full stand of any species (micrograms).
fn rich_soil() -> SoilColumn {
    SoilColumn {
        available_ug: [0, 400_000_000, 40_000_000, 400_000_000],
        organic_ug: [600_000_000, 40_000_000, 4_000_000, 4_000_000],
    }
}

/// Plants may live in these cells only (the scene's rectangle, so seeds stay on the valley).
struct RectHabitat {
    min: (i32, i32),
    max: (i32, i32),
}

impl Habitat for RectHabitat {
    fn is_habitable(&self, cell: (i32, i32)) -> bool {
        cell.0 >= self.min.0 && cell.0 < self.max.0 && cell.1 >= self.min.1 && cell.1 < self.max.1
    }
}

/// Everything the three demos wire together.
struct Rig {
    sim: Sim,
    world: VoxelWorld,
    registry: Arc<MaterialRegistry>,
    plant_registry: Arc<PlantRegistry>,
    hydro: HydroHandle,
    plants: PlantsHandle,
    climate: Option<ClimateHandle>,
    granular: Option<GranularHandle>,
    ticks: u64,
    _gpu: HeadlessGpu,
}

/// What a rig is made of.
struct RigSpec {
    window_cells: u32,
    focus_m: (f64, f64),
    /// Seconds per game day of the climate and the plants.
    day_s: f64,
    /// Climate subsystem (seasons, rain field, the water cycle); otherwise the hydro's own
    /// storms and the plants run without a climate port.
    climate: bool,
    /// A constant sea-level air temperature in K (no seasons), with a climate.
    fixed_temperature_k: Option<f64>,
    /// Latitude, mean temperature and annual rain of the uniform climatology.
    climatology: UniformClimatology,
    start_day: f64,
    granular: bool,
    erosion: bool,
    roots: bool,
    /// Soil saturation when a cell enters the window.
    entry_saturation: f64,
    /// Voxel stands (materials attached to the plants).
    materialize: bool,
    /// Game days per plant update (`period_ticks` ticks).
    plant_period_ticks: u32,
    /// Plants' time factor override (game seconds per second); `None` = `86400 / day_s`.
    plant_time_factor: Option<f64>,
    seed: u64,
}

impl RigSpec {
    fn new(seed: u64) -> Self {
        Self {
            window_cells: 64,
            focus_m: (25.6, 25.6),
            day_s: 100.0,
            climate: true,
            fixed_temperature_k: None,
            climatology: UniformClimatology::default(),
            start_day: 60.0,
            granular: false,
            // The hydro publishes its soil moisture mirror (which the plants and granular
            // matter read) only with the sediment bed on, as in the app.
            erosion: true,
            roots: false,
            entry_saturation: 0.6,
            materialize: false,
            plant_period_ticks: 100,
            plant_time_factor: None,
            seed,
        }
    }
}

type PlantSetup<'a> = &'a mut dyn FnMut(&mut Plants, &PlantRegistry);

/// Builds the subsystems in the order granular, climate, hydro, plants (the plants read both the
/// hydro's soil moisture and the climate's air; the climate posts the rain the hydro reads).
fn build_rig(
    spec: &RigSpec,
    world: VoxelWorld,
    registry: &Arc<MaterialRegistry>,
    setup: PlantSetup<'_>,
) -> Result<Rig> {
    let gpu = HeadlessGpu::new_blocking(GpuConfig::default()).context("no GPU for the hydro")?;
    let plant_registry = Arc::new(PlantRegistry::load_bundled(registry).context("plants.ron")?);
    let mut sim = Sim::new(spec.seed);
    let port = ClimatePort::new();
    let mut climate_handle = None;
    let (mut plants, plants_handle) = Plants::new(
        Arc::clone(&plant_registry),
        PlantsConfig {
            period_ticks: spec.plant_period_ticks,
            time_factor: spec.plant_time_factor.unwrap_or(GAME_DAY_S / spec.day_s),
            check_every_periods: 20,
            ..PlantsConfig::default()
        },
    );
    if spec.materialize {
        plants
            .set_materials(Arc::clone(registry))
            .map_err(|e| anyhow::anyhow!("plants: {e}"))?;
    }
    setup(&mut plants, &plant_registry);
    let roots = spec.roots.then(|| plants_handle.root_cohesion_source());

    let mut granular_handle = None;
    if spec.granular {
        let mut granular = Granular::new();
        if let Some(r) = &roots {
            granular.set_root_cohesion(r.clone());
        }
        granular_handle = Some(granular.handle());
        sim.add_subsystem(Box::new(granular), 1);
    }
    if spec.climate {
        let mut cfg = ClimateConfig::bundled().context("climate.ron")?;
        cfg.start_day = spec.start_day;
        cfg.day_length_s = spec.day_s;
        cfg.storm.day_length_s = spec.day_s;
        // Evaporation runs at game time like the plants (a game year evaporates a real year's
        // worth), whatever the compression.
        cfg.evaporation_time_scale = GAME_DAY_S / spec.day_s;
        // Only the storms the script starts.
        cfg.storm.storm_interval_mean_days = 1.0e9;
        cfg.cloudburst.interval_mean_days = 0.0;
        cfg.drought.interval_mean_days = 0.0;
        let (mut climate, handle) = Climate::new(cfg, Arc::new(spec.climatology), spec.seed);
        climate.set_port(port.clone());
        if let Some(t) = spec.fixed_temperature_k {
            climate.set_fixed_sea_level_temperature_k(Some(t));
        }
        sim.add_subsystem(Box::new(climate), 1);
        climate_handle = Some(handle);
    }
    let mut cfg = HydroConfig {
        window_cells: spec.window_cells,
        evaporation_mm_per_day: 0.0,
        entry_saturation: spec.entry_saturation,
        erosion: spec.erosion,
        ..HydroConfig::default()
    };
    cfg.weather.storm_interval_mean_days = 1.0e9;
    let (mut hydro, hydro_handle) =
        Hydro::new(gpu.device.clone(), gpu.queue.clone(), cfg, spec.seed)
            .context("cannot create the hydro subsystem")?;
    if spec.climate {
        hydro.set_climate(port.clone());
    }
    if let Some(r) = &roots {
        hydro.set_root_cohesion(r.clone());
    }
    let moisture = hydro_handle.moisture_source();
    sim.add_subsystem(Box::new(hydro), 1);
    hydro_handle.set_focus(spec.focus_m.0, spec.focus_m.1);
    if let Some(g) = &granular_handle {
        g.set_soil_moisture(hydro_handle.moisture_source());
    }
    plants.set_soil_moisture(moisture);
    if spec.climate {
        plants.set_climate(port.clone());
    }
    sim.add_subsystem(Box::new(plants), 1);
    Ok(Rig {
        sim,
        world,
        registry: Arc::clone(registry),
        plant_registry,
        hydro: hydro_handle,
        plants: plants_handle,
        climate: climate_handle,
        granular: granular_handle,
        ticks: 0,
        _gpu: gpu,
    })
}

impl Rig {
    fn run(&mut self, ticks: u64) {
        for _ in 0..ticks {
            self.sim.tick(&mut self.world, &self.registry);
            self.ticks += 1;
        }
    }

    /// Every subsystem's `invariants()`; the violations as text (empty = exact).
    fn violations(&self) -> Vec<String> {
        let mut out = Vec::new();
        for (name, report) in self.sim.check_invariants(&self.world) {
            out.extend(
                report
                    .violations
                    .into_iter()
                    .map(|v| format!("{name}: {v}")),
            );
        }
        let h = self.hydro.stats();
        if !h.ledger_ok {
            out.push(format!("hydro ledger: {:?}", h.violation));
        }
        out
    }
}

/// Voxel columns whose top voxel is one of `plant_materials`, and the voxels of those materials,
/// over `y_lo..y_hi`.
fn plant_cover(
    world: &VoxelWorld,
    n: i32,
    y_lo: i32,
    y_hi: i32,
    plant_materials: &[usize],
) -> (u64, u64) {
    let (mut columns, mut voxels) = (0u64, 0u64);
    for z in 0..n {
        for x in 0..n {
            let mut topped = false;
            for y in (y_lo..y_hi).rev() {
                let v = world.get(VoxelPos::new(x, y, z));
                if v.is_air() {
                    continue;
                }
                let is_plant = plant_materials.contains(&v.material().index());
                if !topped {
                    columns += u64::from(is_plant);
                    topped = true;
                }
                voxels += u64::from(is_plant);
            }
        }
    }
    (columns, voxels)
}

/// Material indices of every plant material of the data (foliage, trunk, fruit).
fn plant_material_indices(plants: &PlantRegistry, registry: &MaterialRegistry) -> Vec<usize> {
    let mut out = Vec::new();
    for s in plants.species() {
        let names = [
            Some(s.foliage_material.as_str()),
            s.trunk_material.as_deref(),
            s.fruit_material.as_deref(),
        ];
        for name in names.into_iter().flatten() {
            if let Some(id) = registry.id_of(name) {
                out.push(id.index());
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Top-down colour map of the scene: the albedo of the top voxel, shaded by the slope.
fn top_view_png(
    world: &VoxelWorld,
    registry: &MaterialRegistry,
    n: i32,
    y_hi: i32,
    path: &Path,
) -> Result<()> {
    let nu = n as usize;
    let mut tops = vec![0i32; nu * nu];
    let mut colours = vec![[0u8; 3]; nu * nu];
    for z in 0..n {
        for x in 0..n {
            for y in (0..y_hi).rev() {
                let v = world.get(VoxelPos::new(x, y, z));
                if !v.is_air() {
                    tops[z as usize * nu + x as usize] = y;
                    colours[z as usize * nu + x as usize] =
                        registry.get(v.material()).map_or([128, 128, 128], |m| {
                            [m.color_srgb.0, m.color_srgb.1, m.color_srgb.2]
                        });
                    break;
                }
            }
        }
    }
    let mut rgba = vec![255u8; nu * nu * 4];
    for z in 0..nu {
        for x in 0..nu {
            let at = |x: usize, z: usize| tops[z.min(nu - 1) * nu + x.min(nu - 1)];
            let gx = (at(x + 1, z) - at(x.saturating_sub(1), z)) as f32;
            let gz = (at(x, z + 1) - at(x, z.saturating_sub(1))) as f32;
            let shade = (0.8 - 0.12 * (gx + gz)).clamp(0.45, 1.0);
            let c = colours[z * nu + x];
            let i = (z * nu + x) * 4;
            for k in 0..3 {
                rgba[i + k] = (f32::from(c[k]) * shade).min(255.0) as u8;
            }
        }
    }
    crate::erosion::write_png(path, n as u32, &rgba)
}

fn fmt(x: f64) -> String {
    format!("{x:.6}")
}

// ---------------------------------------------------------------------------------------------
// Demo 1: a scripted game year of the water cycle
// ---------------------------------------------------------------------------------------------

/// The smallest lag `k` (in ticks) for which what the climate booked as delivered, evaporated and
/// transpired at its update at tick `U` equals the hydro's own totals after tick `U - 1 - k`:
/// the hydro posts its flows after the climate has ticked, and the climate books them at its
/// next update. `None` when no lag up to 40 ticks matches exactly.
fn coupling_lag(
    hist: &[cw_sim_hydro::Ledger],
    snap: &cw_sim_climate::ClimateSnapshot,
) -> Option<usize> {
    let u = snap.tick as usize;
    (0..=40).find(|&k| {
        u.checked_sub(1 + k)
            .and_then(|i| hist.get(i))
            .is_some_and(|h| {
                h.rain_hu == snap.ledger.to_hydro_hu
                    && h.evaporated_hu == snap.ledger.evaporated_hu
                    && h.transpired_hu == snap.ledger.transpired_hu
            })
    })
}

fn water_year(o: &Options, registry: &Arc<MaterialRegistry>, dir: &Path) -> Result<()> {
    let started = Instant::now();
    let day_s = if o.quick { 10.0 } else { 100.0 };
    let year_days = 120.0;
    let total_ticks = (year_days * day_s / TICK_S) as u64;
    let n = 512;
    let world = loam_world(registry, n, 192, 40, |x, _| 100 + x / 32)?;
    let mut spec = RigSpec::new(o.seed);
    spec.day_s = day_s;
    spec.start_day = 60.0;
    let (min_cell, max_cell) = ((54, 54), (74, 74));
    let mut rig = build_rig(&spec, world, registry, &mut |plants, reg| {
        if let Some(grass) = reg.id_of("meadow_grass") {
            for x in min_cell.0..max_cell.0 {
                for z in min_cell.1..max_cell.1 {
                    plants.layer_mut().add_column((x, z), rich_soil());
                    plants.layer_mut().plant((x, z), grass, 50_000);
                }
            }
        }
        plants.set_habitat(Some(Arc::new(RectHabitat {
            min: (32, 32),
            max: (96, 96),
        })));
    })?;
    let climate = rig.climate.clone().context("climate")?;
    println!(
        "water year: {year_days} game days of {day_s} s ({total_ticks} ticks, {:.1} simulated min), \
         plants and evaporation at game time (x{:.0}), storms and hydro physical",
        total_ticks as f64 * TICK_S / 60.0,
        GAME_DAY_S / day_s
    );
    // A storm every ten game days: 60 mm/h peak, `6 * day_s` long (10 minutes on the 100 s day).
    // The coldest days of the year are around day 102 (the solstice at day 90 plus the lag of
    // 0.1 year), so the storms of days 90, 100 and 110 fall as snow. The last storm is over two
    // days before the end so that every flow has landed when the books are read.
    let storm_every = (10.0 * day_s / TICK_S) as u64;
    let storm_s = 6.0 * day_s;
    let sample_every = if o.quick { 200 } else { 1200 };
    let check_every = sample_every * 10;
    let mut csv = Csv::new(
        "tick,day_of_year,temperature_k,snow_mm,precipitation_mm_h,cloud_mm,hydro_surface_m3,hydro_soil_m3,\
         rain_m3,evaporated_m3,transpired_m3,drained_m3,border_out_m3,climate_stores_m3,\
         climate_border_net_m3,plants_biomass_kg,plants_vegetated_columns,violations",
    );
    let (mut t_min, mut t_max) = (f64::MAX, f64::MIN);
    let (mut snow_max, mut snow_day) = (0.0f64, 0.0f64);
    let mut snow_final = 0.0;
    let mut checks = 0u32;
    let mut failures: Vec<String> = Vec::new();
    // Daily means of the air temperature at the meadow.
    let mut day_sum = 0.0;
    let mut day_n = 0u32;
    let mut daily_means: Vec<f64> = Vec::new();
    let ticks_per_day = (day_s / TICK_S) as u64;
    // The hydro's water books after every tick, to line them up with the climate's updates.
    let mut hist: Vec<cw_sim_hydro::Ledger> = Vec::with_capacity(total_ticks as usize + 200);
    let (mut link_checks, mut link_exact, mut max_lag) = (0u32, 0u32, 0usize);
    for t in 0..total_ticks {
        let last_storm_tick = total_ticks - (2.0 * day_s / TICK_S) as u64;
        if t % storm_every == storm_every - 1 && t < last_storm_tick {
            climate.trigger_storm(60.0, storm_s);
        }
        rig.run(1);
        hist.push(rig.hydro.ledger());
        if t % 20 == 0 {
            let snap = climate.snapshot();
            if let Some(r) = snap.reading_at(25.6, 25.6) {
                day_sum += f64::from(r.temperature_k);
                day_n += 1;
            }
        }
        if (t + 1) % ticks_per_day == 0 {
            daily_means.push(day_sum / f64::from(day_n.max(1)));
            day_sum = 0.0;
            day_n = 0;
        }
        if (t + 1) % sample_every == 0 {
            let snap = climate.snapshot();
            link_checks += 1;
            if let Some(k) = coupling_lag(&hist, &snap) {
                link_exact += 1;
                max_lag = max_lag.max(k);
            }
            let reading = snap.reading_at(25.6, 25.6);
            let h = rig.hydro.stats();
            let hl = rig.hydro.ledger();
            let p = rig.plants.snapshot();
            let temp = reading.map_or(f64::NAN, |r| f64::from(r.temperature_k));
            let snow = reading.map_or(0.0, |r| f64::from(r.snow_mm));
            if temp.is_finite() {
                t_min = t_min.min(temp);
                t_max = t_max.max(temp);
            }
            if snow > snow_max {
                snow_max = snow;
                snow_day = snap.day_of_year;
            }
            snow_final = snow;
            let hu = cw_sim::units::HU_M3;
            let mut bad = String::new();
            if (t + 1) % check_every == 0 {
                checks += 1;
                let v = rig.violations();
                if !v.is_empty() {
                    bad = v.join(" | ").replace(',', ";");
                    failures.extend(v);
                }
            }
            csv.row(&[
                (t + 1).to_string(),
                fmt(snap.day_of_year),
                fmt(temp),
                fmt(snow),
                fmt(reading.map_or(0.0, |r| f64::from(r.precipitation_mm_h))),
                fmt(reading.map_or(0.0, |r| f64::from(r.cloud_mm))),
                fmt(h.surface_m3),
                fmt(h.soil_m3),
                fmt(hl.rain_hu as f64 * hu),
                fmt(hl.evaporated_hu as f64 * hu),
                fmt(hl.transpired_hu as f64 * hu),
                fmt(hl.drained_hu as f64 * hu),
                fmt(hl.boundary_out_hu as f64 * hu),
                fmt(snap.stores.total_hu() as f64 * hu),
                fmt(snap.ledger.border_net_hu() as f64 * hu),
                fmt(p.species.iter().map(|s| s.biomass_kg).sum()),
                p.vegetated_columns.to_string(),
                bad,
            ]);
        }
    }
    // Let the last flows land (the climate books them at its next update, at most 20 ticks).
    for _ in 0..60 {
        rig.run(1);
        hist.push(rig.hydro.ledger());
    }
    csv.save(&dir.join("water_year.csv"))?;
    checks += 1;
    let v = rig.violations();
    failures.extend(v);

    // The books at the climate's last update, with the hydro's totals of the matching tick.
    let snap = climate.snapshot();
    let cl = snap.ledger;
    let lag = coupling_lag(&hist, &snap);
    let hl = match lag {
        Some(k) => hist[snap.tick as usize - 1 - k].clone(),
        None => rig.hydro.ledger(),
    };
    let hu = cw_sim::units::HU_M3;
    // The whole system in integers: the water in the climate's stores and in the hydro window
    // equals what crossed the outer borders (the couplings between the two cancel).
    let imports = (cl.import_relax_hu
        + cl.import_event_hu
        + cl.import_overdraft_hu
        + cl.import_late_hu
        + cl.entered_hu) as i128;
    let exports = (cl.export_relax_hu + cl.export_late_hu + cl.exited_hu) as i128;
    let hydro_in = (hl.entered_surface_hu
        + hl.entered_soil_hu
        + hl.inflow_hu
        + hl.added_hu
        + hl.exchange_in_hu) as i128;
    let hydro_out = (hl.drained_hu
        + hl.boundary_out_hu
        + hl.exited_surface_hu
        + hl.exited_soil_hu
        + hl.exchange_out_hu) as i128;
    let stored = snap.stores.total_hu() as i128 + hl.total_hu as i128;
    let d_rain = hl.rain_hu as i128 - cl.to_hydro_hu as i128;
    let d_evap = cl.evaporated_hu as i128 - hl.evaporated_hu as i128;
    let d_transp = cl.transpired_hu as i128 - hl.transpired_hu as i128;
    let residual =
        stored - (imports - exports + hydro_in - hydro_out) - (d_evap + d_transp + d_rain);

    let mut daily_min = f64::MAX;
    let mut daily_max = f64::MIN;
    for &m in &daily_means {
        daily_min = daily_min.min(m);
        daily_max = daily_max.max(m);
    }
    let p = rig.plants.snapshot();
    let mut s = String::new();
    let _ = writeln!(s, "M7a water year (seed {})", o.seed);
    let _ = writeln!(
        s,
        "run: {total_ticks} ticks = {year_days} game days of {day_s} s; {:.0} s wall; {} invariant checks",
        started.elapsed().as_secs_f64(),
        checks
    );
    let _ = writeln!(
        s,
        "seasons: daily mean air temperature {daily_min:.1} K to {daily_max:.1} K (swing {:.1} K); instantaneous {t_min:.1} to {t_max:.1} K",
        daily_max - daily_min
    );
    let _ = writeln!(
        s,
        "snow: peak {snow_max:.1} mm of water on day {snow_day:.1}; at the end {snow_final:.2} mm"
    );
    let _ = writeln!(
        s,
        "water (m3): rain {:.4}, evaporated {:.4}, transpired from the soil {:.4} (plants asked {:.4}), drained {:.4}, out of the border {:.4}",
        hl.rain_hu as f64 * hu,
        hl.evaporated_hu as f64 * hu,
        hl.transpired_hu as f64 * hu,
        p.transpired_m3,
        hl.drained_hu as f64 * hu,
        hl.boundary_out_hu as f64 * hu
    );
    let _ = writeln!(
        s,
        "climate (m3): to the ground {:.3}, evaporated {:.3}, transpired {:.3}, border import {:.3} export {:.3} (net {:.3}), stores {:.4}",
        cl.to_hydro_hu as f64 * hu,
        cl.evaporated_hu as f64 * hu,
        cl.transpired_hu as f64 * hu,
        imports as f64 * hu,
        exports as f64 * hu,
        cl.border_net_hu() as f64 * hu,
        snap.stores.total_hu() as f64 * hu
    );
    let _ = writeln!(
        s,
        "identities (HU, integers): climate transpired - hydro soil debit = {d_transp}; rain delivered - rain booked = {d_rain}; \
         evaporation climate - hydro = {d_evap}; whole-system residual = {residual}\n\
         coupling: at {link_exact} of {link_checks} sampled climate updates the climate's delivered rain, evaporation and transpiration equal the hydro's booked totals exactly (lag up to {max_lag} ticks); final lag {lag:?} ticks"
    );
    let _ = writeln!(
        s,
        "plants: {:.3} kg living at the end, {} vegetated columns; ledger {}",
        p.species.iter().map(|x| x.biomass_kg).sum::<f64>(),
        p.vegetated_columns,
        if p.ledger_ok { "exact" } else { "BROKEN" }
    );
    let coupled = link_exact == link_checks && d_rain == 0 && d_evap == 0 && d_transp == 0;
    let verdict_closed = failures.is_empty() && residual == 0 && coupled;
    let _ = writeln!(
        s,
        "ledgers: {} ({} violations){}",
        if failures.is_empty() {
            "exact at every check"
        } else {
            "BROKEN"
        },
        failures.len(),
        if verdict_closed {
            "; closed water cycle: exact"
        } else {
            ""
        }
    );
    for f in failures.iter().take(10) {
        let _ = writeln!(s, "  violation: {f}");
    }
    print!("{s}");
    std::fs::write(dir.join("summary.txt"), &s)?;
    if !verdict_closed {
        bail!("the water year did not close exactly");
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Demo 2: greening, wet against dry
// ---------------------------------------------------------------------------------------------

/// What one valley run measured.
struct GreeningResult {
    biomass_kg: f64,
    vegetated_columns: u64,
    cover_columns: u64,
    plant_voxels: u64,
    violations: usize,
    checks: u32,
    transpired_soil_m3: f64,
    rain_m3: f64,
    soil_n_g_m2: f64,
}

fn greening_run(
    name: &str,
    wet: bool,
    o: &Options,
    registry: &Arc<MaterialRegistry>,
    dir: &Path,
    csv: &mut Csv,
) -> Result<GreeningResult> {
    let day_s = if o.quick { 20.0 } else { 120.0 };
    let season_days = if o.quick { 12.0 } else { 60.0 };
    let total_ticks = (season_days * day_s / TICK_S) as u64;
    let n = 512;
    // A bare loam valley floor: a 0.5 % slope along x inside a rim 1 m high (a closed bowl, so
    // that the rain soaks in instead of running off the map), loam 0.2 m thick over granite (a
    // thin soil, so that the rain of a season changes its saturation: 0.2 m x porosity 0.47
    // holds 94 mm).
    let world = loam_world(registry, n, 192, 2, |x, z| {
        let edge = x.min(z).min(n - 1 - x).min(n - 1 - z);
        100 + x / 200 + if edge < 10 { 10 } else { 0 }
    })?;
    let mut spec = RigSpec::new(o.seed);
    spec.window_cells = 128;
    spec.focus_m = (25.6, 25.6);
    spec.day_s = day_s;
    // A mild constant climate, as a season of growth: no winter inside the demo.
    spec.fixed_temperature_k = Some(290.0);
    spec.materialize = true;
    spec.entry_saturation = 0.3;
    spec.plant_period_ticks = 50;
    let plant_names = ["meadow_grass", "wildflower", "berry_bush", "oak"];
    let mut rig = build_rig(&spec, world, registry, &mut |plants, reg| {
        let cells = n / CELL_VOXELS;
        let grass = reg.id_of(plant_names[0]);
        let flower = reg.id_of(plant_names[1]);
        let bush = reg.id_of(plant_names[2]);
        let oak = reg.id_of(plant_names[3]);
        // Founders: a strip of grass and flowers along the high (west) edge, a few bushes and
        // young oaks beside it. Everything else is bare soil that has to be colonised.
        for z in 0..cells {
            for x in 2..6 {
                if let Some(g) = grass {
                    plants.layer_mut().add_column((x, z), rich_soil());
                    plants.layer_mut().plant((x, z), g, 30_000);
                    if let Some(f) = flower
                        && (x + z) % 5 == 0
                    {
                        plants.layer_mut().plant((x, z), f, 4_000);
                    }
                }
            }
        }
        for k in 0..8 {
            let cell = (8 + (k % 2) * 2, 8 + k * 14);
            plants.layer_mut().add_column(cell, rich_soil());
            if let Some(b) = bush {
                plants.layer_mut().plant(cell, b, 40_000);
            }
            if k % 2 == 0
                && let Some(t) = oak
            {
                let cell = (10, 8 + k * 14);
                plants.layer_mut().add_column(cell, rich_soil());
                plants.layer_mut().plant(cell, t, 60_000);
            }
        }
        plants.set_habitat(Some(Arc::new(RectHabitat {
            min: (0, 0),
            max: (cells, cells),
        })));
    })?;
    let climate = rig.climate.clone().context("climate")?;
    let plant_mats = plant_material_indices(&rig.plant_registry, registry);
    let (y_lo, y_hi) = (90, 150);
    // The founders' voxels appear in the first updates.
    rig.run(spec.plant_period_ticks as u64 * 2);
    top_view_png(
        &rig.world,
        registry,
        n,
        y_hi,
        &dir.join(format!("{name}_before.png")),
    )?;
    let (c0, v0) = plant_cover(&rig.world, n, y_lo, y_hi, &plant_mats);
    println!(
        "{name}: {season_days} game days of {day_s} s ({total_ticks} ticks); at the start {} plant voxels, cover {:.2} %",
        v0,
        100.0 * c0 as f64 / f64::from(n * n)
    );
    let wet_every = (2.0 * day_s / TICK_S) as u64;
    let sample_every = if o.quick { 400 } else { 2000 };
    let check_every = sample_every * 4;
    let mut checks = 0;
    let mut violations = 0usize;
    let mut first_violations: Vec<String> = Vec::new();
    for t in 0..total_ticks {
        // Wet valley: an 80 mm/h storm of `1.7 * day_s` seconds every two game days (about
        // 3 mm each, 90 mm in the season: the rain of a wet season squeezed into the compressed
        // clock). The dry control gets none.
        if wet && t % wet_every == wet_every / 2 {
            climate.trigger_storm(80.0, 1.7 * day_s);
        }
        rig.run(1);
        if (t + 1) % sample_every == 0 {
            let check = (t + 1) % check_every == 0;
            let (cover, voxels) = if (t + 1) % (sample_every * 8) == 0 {
                plant_cover(&rig.world, n, y_lo, y_hi, &plant_mats)
            } else {
                (0, 0)
            };
            let mut bad = 0usize;
            if check {
                checks += 1;
                let v = rig.violations();
                bad = v.len();
                violations += bad;
                first_violations.extend(v.into_iter().take(3));
            }
            let p = rig.plants.snapshot();
            let h = rig.hydro.stats();
            let hl = rig.hydro.ledger();
            csv.row(&[
                name.to_owned(),
                (t + 1).to_string(),
                fmt(p.game_days),
                fmt(p.species.iter().map(|s| s.biomass_kg).sum()),
                p.vegetated_columns.to_string(),
                cover.to_string(),
                voxels.to_string(),
                fmt(f64::from(p.mean_available_g_m2[1] as f32)),
                fmt(h.soil_m3),
                fmt(hl.rain_hu as f64 * cw_sim::units::HU_M3),
                fmt(hl.transpired_hu as f64 * cw_sim::units::HU_M3),
                bad.to_string(),
            ]);
        }
    }
    rig.run(spec.plant_period_ticks as u64 * 2);
    checks += 1;
    let v = rig.violations();
    violations += v.len();
    first_violations.extend(v.into_iter().take(3));
    top_view_png(
        &rig.world,
        registry,
        n,
        y_hi,
        &dir.join(format!("{name}_after.png")),
    )?;
    let (cover, voxels) = plant_cover(&rig.world, n, y_lo, y_hi, &plant_mats);
    let p = rig.plants.snapshot();
    let hl = rig.hydro.ledger();
    for f in &first_violations {
        println!("  violation: {f}");
    }
    Ok(GreeningResult {
        biomass_kg: p.species.iter().map(|s| s.biomass_kg).sum(),
        vegetated_columns: p.vegetated_columns,
        cover_columns: cover,
        plant_voxels: voxels,
        violations,
        checks,
        transpired_soil_m3: hl.transpired_hu as f64 * cw_sim::units::HU_M3,
        rain_m3: hl.rain_hu as f64 * cw_sim::units::HU_M3,
        soil_n_g_m2: p.mean_available_g_m2[1],
    })
}

fn greening(o: &Options, registry: &Arc<MaterialRegistry>, dir: &Path) -> Result<()> {
    let started = Instant::now();
    let mut csv = Csv::new(
        "run,tick,game_days,living_biomass_kg,vegetated_columns,cover_voxel_columns,plant_voxels,\
         mean_available_n_g_m2,hydro_soil_m3,rain_m3,transpired_from_soil_m3,violations",
    );
    let wet = greening_run("wet", true, o, registry, dir, &mut csv)?;
    let dry = greening_run("dry", false, o, registry, dir, &mut csv)?;
    csv.save(&dir.join("greening.csv"))?;
    let area = 51.2 * 51.2;
    let mut s = String::new();
    let _ = writeln!(
        s,
        "M7a greening: wet valley against dry control (seed {})",
        o.seed
    );
    for (name, r) in [("wet", &wet), ("dry", &dry)] {
        let _ = writeln!(
            s,
            "{name}: living biomass {:.2} kg, {} vegetated columns, {} plant voxels, plants cover {:.2} % of the {area:.0} m2 (top voxel); rain {:.2} m3, transpired from the soil {:.3} m3, mean available N {:.3} g/m2; {} ledger checks, {} violations",
            r.biomass_kg,
            r.vegetated_columns,
            r.plant_voxels,
            100.0 * r.cover_columns as f64 / (512.0 * 512.0),
            r.rain_m3,
            r.transpired_soil_m3,
            r.soil_n_g_m2,
            r.checks,
            r.violations
        );
    }
    // Greener means more biomass and plant voxels, and colonised ground: more than 20 % more
    // vegetated columns than the dry control.
    let greener = wet.biomass_kg > 1.2 * dry.biomass_kg
        && wet.plant_voxels > dry.plant_voxels
        && wet.vegetated_columns as f64 > 1.2 * dry.vegetated_columns as f64;
    let _ = writeln!(
        s,
        "wet / dry: biomass x{:.2}, vegetated columns x{:.2}, plant voxels x{:.2}, cover x{:.2}: {}",
        wet.biomass_kg / dry.biomass_kg.max(1e-9),
        wet.vegetated_columns as f64 / (dry.vegetated_columns.max(1) as f64),
        wet.plant_voxels as f64 / (dry.plant_voxels.max(1) as f64),
        wet.cover_columns as f64 / (dry.cover_columns.max(1) as f64),
        if greener {
            "the wet valley is measurably greener"
        } else {
            "NOT measurably greener"
        }
    );
    let _ = writeln!(
        s,
        "ledgers (C, N, P, K, water; hydro, climate): {}; {:.0} s wall; maps: {}/{{wet,dry}}_{{before,after}}.png",
        if wet.violations + dry.violations == 0 {
            "exact at every check"
        } else {
            "BROKEN"
        },
        started.elapsed().as_secs_f64(),
        dir.display()
    );
    print!("{s}");
    std::fs::write(dir.join("summary.txt"), &s)?;
    if wet.violations + dry.violations > 0 || !greener {
        bail!("greening demo failed its acceptance (see summary)");
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Demo 3: forested against deforested slope under the same storm
// ---------------------------------------------------------------------------------------------

/// What one slope run measured.
struct SlopeResult {
    name: &'static str,
    removed_voxels: u64,
    added_voxels: u64,
    lowered_m3: f64,
    net_loss_m3: f64,
    exported_m3: f64,
    wedge_failures: u64,
    loam_lost_voxels: i64,
    sediment_exact: bool,
    violations: usize,
    cohesion_pa: f64,
}

/// One slope run: a loam hill, forest stands (or none) with or without the root cohesion
/// connected, the same storm.
fn erosion_run(
    name: &'static str,
    forested: bool,
    roots_connected: bool,
    o: &Options,
    registry: &Arc<MaterialRegistry>,
    csv: &mut Csv,
) -> Result<SlopeResult> {
    let started = Instant::now();
    let size_m = if o.quick { 25.6 } else { 51.2 };
    let n = (size_m * f64::from(VPM)) as i32;
    let cells = n / CELL_VOXELS;
    // A V-shaped loam gully: the floor falls to the east at 15 %, the sides rise at 30 % (so the
    // rain of the whole slope runs together in the floor), loam 1.2 m over granite.
    let top_at = move |x: i32, z: i32| {
        150 - (f64::from(x) * 0.15) as i32 + (f64::from((z - n / 2).abs()) * 0.3) as i32
    };
    let world = loam_world(registry, n, 256, 12, top_at)?;
    let mut spec = RigSpec::new(o.seed);
    spec.climate = false;
    spec.granular = true;
    spec.erosion = true;
    spec.roots = roots_connected;
    spec.window_cells = (cells as u32).div_ceil(8) * 8;
    spec.focus_m = (size_m * 0.5, size_m * 0.5);
    spec.entry_saturation = 0.5;
    // 0.25 game days per update: the roots of a felled forest decay in simulated minutes.
    spec.plant_period_ticks = 100;
    spec.plant_time_factor = Some(0.25 * GAME_DAY_S / (100.0 * TICK_S));
    let mut rig = build_rig(&spec, world, registry, &mut |plants, reg| {
        for z in 0..cells {
            for x in 0..cells {
                plants.layer_mut().add_column((x, z), rich_soil());
                for (sp, share) in [("oak", 0.7), ("berry_bush", 0.6), ("meadow_grass", 0.8)] {
                    if let Some(id) = reg.id_of(sp)
                        && let Some(species) = reg.get(id)
                    {
                        let mg = (species.max_biomass_mg_per_cell() * share) as u64;
                        plants.layer_mut().plant((x, z), id, mg);
                    }
                }
            }
        }
    })?;
    let handle = rig.hydro.clone();
    let granular = rig.granular.clone().context("granular")?;
    let source = rig.plants.root_cohesion_source();
    let dt = TICK_S;
    // Two periods: the stands' roots are in the field.
    rig.run(250);
    let decay_days = if o.quick { 60.0 } else { 240.0 };
    if !forested {
        rig.plants.fell_all();
    }
    rig.run((decay_days / 0.25) as u64 * 100);
    let mean_cohesion_pa = {
        let mut sum = 0.0;
        let mut count = 0u32;
        for z in (0..n).step_by(8) {
            for x in (0..n).step_by(8) {
                sum += f64::from(source.cohesion_pa_at_voxel(x, z));
                count += 1;
            }
        }
        sum / f64::from(count)
    };
    let before_map = surface_map(&rig.world, n, 256);
    let loam = registry.id_of("loam").context("loam")?.index();
    let loam_before = count_material(&rig.world, n, 256, loam);
    let census_before = census(&rig.world, registry, n, 256);
    let wedges_before = granular.stats().wedge_failures_total;
    let sed_before = handle.sediment();
    println!(
        "{name}: roots {:.0} Pa on average after {decay_days} game days ({:.0} s wall so far)",
        mean_cohesion_pa,
        started.elapsed().as_secs_f64()
    );
    // The storm: 120 mm/h at the peak for 20 minutes (a 1-in-50-year storm; the M4 demos use 80),
    // then 5 minutes of recession.
    let (storm_s, recession_s) = if o.quick {
        (300.0, 120.0)
    } else {
        (1200.0, 300.0)
    };
    handle.trigger_storm(120.0, storm_s);
    let storm_ticks = ((storm_s + recession_s) / dt) as u64;
    let sample_every = 200u64;
    let mut violations = 0usize;
    let mut v_text: Vec<String> = Vec::new();
    for k in 0..storm_ticks / sample_every {
        rig.run(sample_every);
        let h = handle.stats();
        let l = handle.sediment();
        csv.row(&[
            name.to_owned(),
            ((k + 1) * sample_every).to_string(),
            fmt(h.rain_mm_h),
            h.wet_cells.to_string(),
            fmt(h.max_depth_m),
            (l.removed_voxels.iter().sum::<u64>() - sed_before.removed_voxels.iter().sum::<u64>())
                .to_string(),
            (l.added_voxels.iter().sum::<u64>() - sed_before.added_voxels.iter().sum::<u64>())
                .to_string(),
            (granular.stats().wedge_failures_total - wedges_before).to_string(),
        ]);
        if (k + 1) % 20 == 0 {
            let v = rig.violations();
            violations += v.len();
            v_text.extend(v.into_iter().take(2));
        }
    }
    // Let granular matter settle and settle the debts.
    rig.run(200);
    handle.request_sediment_totals();
    rig.run(1);
    let ledger = handle.sediment();
    let after_map = surface_map(&rig.world, n, 256);
    let census_after = census(&rig.world, registry, n, 256);
    let loam_after = count_material(&rig.world, n, 256, loam);
    let v = rig.violations();
    violations += v.len();
    v_text.extend(v.into_iter().take(2));

    // Exactness of the sediment books, as in `--erosion-years`.
    let params = cw_sim_hydro::SedimentParams::new(registry).context("sediment parameters")?;
    let count_of = |c: &std::collections::BTreeMap<usize, u64>, m: usize| -> i128 {
        c.get(&m).map_or(0, |v| i128::from(*v))
    };
    let mut sediment_exact = true;
    for (c, ch) in params.channels().iter().enumerate() {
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
        let m = ch.material.index();
        let census_delta = count_of(&census_after, m) - count_of(&census_before, m);
        let edits = i128::from(ledger.added_voxels[c]) - i128::from(ledger.removed_voxels[c]);
        sediment_exact &= identity == 0 && census_delta == edits;
    }
    let (mut lowered, mut net) = (0.0f64, 0.0f64);
    for (a, b) in before_map.iter().zip(&after_map) {
        let d = f64::from(b - a);
        net += d;
        if d < 0.0 {
            lowered -= d;
        }
    }
    // A voxel column is 0.1 m x 0.1 m.
    let column_m2 = 0.01;
    let out_bu: u64 = ledger.border_out_bu.iter().sum();
    let result = SlopeResult {
        name,
        removed_voxels: ledger.removed_voxels.iter().sum::<u64>()
            - sed_before.removed_voxels.iter().sum::<u64>(),
        added_voxels: ledger.added_voxels.iter().sum::<u64>()
            - sed_before.added_voxels.iter().sum::<u64>(),
        lowered_m3: lowered * column_m2,
        net_loss_m3: -net * column_m2,
        exported_m3: out_bu as f64 * 1.6e-7,
        wedge_failures: granular.stats().wedge_failures_total - wedges_before,
        loam_lost_voxels: loam_before as i64 - loam_after as i64,
        sediment_exact,
        violations,
        cohesion_pa: mean_cohesion_pa,
    };
    for t in v_text.iter().take(4) {
        println!("  violation: {t}");
    }
    println!(
        "{name}: done in {:.0} s wall",
        started.elapsed().as_secs_f64()
    );
    Ok(result)
}

fn census(
    world: &VoxelWorld,
    _registry: &MaterialRegistry,
    n: i32,
    height: i32,
) -> std::collections::BTreeMap<usize, u64> {
    let mut counts = std::collections::BTreeMap::new();
    for z in 0..n {
        for y in 0..height {
            for x in 0..n {
                let v = world.get(VoxelPos::new(x, y, z));
                if !v.is_air() {
                    *counts.entry(v.material().index()).or_insert(0) += 1;
                }
            }
        }
    }
    counts
}

fn surface_map(world: &VoxelWorld, n: i32, height: i32) -> Vec<f32> {
    let mut out = Vec::with_capacity((n * n) as usize);
    for z in 0..n {
        for x in 0..n {
            let mut top = 0;
            for y in (0..height).rev() {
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

fn count_material(world: &VoxelWorld, n: i32, height: i32, material_index: usize) -> u64 {
    let mut count = 0;
    for z in 0..n {
        for y in 0..height {
            for x in 0..n {
                let v = world.get(VoxelPos::new(x, y, z));
                count += u64::from(!v.is_air() && v.material().index() == material_index);
            }
        }
    }
    count
}

fn erosion(o: &Options, registry: &Arc<MaterialRegistry>, dir: &Path) -> Result<()> {
    let started = Instant::now();
    let mut csv = Csv::new(
        "run,tick_in_storm,rain_mm_h,wet_cells,max_depth_m,removed_voxels,added_voxels,wedge_failures",
    );
    let forested = erosion_run("forested", true, true, o, registry, &mut csv)?;
    let deforested = erosion_run("deforested", false, true, o, registry, &mut csv)?;
    // The control that isolates the roots: the same forest, its cohesion not connected to the
    // hydro and granular matter.
    let blind = erosion_run(
        "forest_without_root_cohesion",
        true,
        false,
        o,
        registry,
        &mut csv,
    )?;
    csv.save(&dir.join("erosion.csv"))?;
    let mut s = String::new();
    let _ = writeln!(
        s,
        "M7a erosion: the same storm on a forested, a deforested and a root-blind forested slope (seed {})",
        o.seed
    );
    for r in [&forested, &deforested, &blind] {
        let _ = writeln!(
            s,
            "{:30} roots {:6.0} Pa; bed removed {:6} voxels, deposited {:6}; surface lowered {:.3} m3, net loss {:.3} m3, out of the border {:.3} m3; loam lost {} voxels; wedge failures {}; sediment books {}; {} violations",
            r.name,
            r.cohesion_pa,
            r.removed_voxels,
            r.added_voxels,
            r.lowered_m3,
            r.net_loss_m3,
            r.exported_m3,
            r.loam_lost_voxels,
            r.wedge_failures,
            if r.sediment_exact { "exact" } else { "BROKEN" },
            r.violations
        );
    }
    let ratio = deforested.net_loss_m3 / forested.net_loss_m3.max(1e-9);
    let ratio_removed = deforested.removed_voxels as f64 / (forested.removed_voxels.max(1)) as f64;
    let blind_ratio = blind.net_loss_m3 / deforested.net_loss_m3.max(1e-9);
    let more = deforested.net_loss_m3 > 1.2 * forested.net_loss_m3
        && deforested.removed_voxels > forested.removed_voxels;
    let _ = writeln!(
        s,
        "deforested / forested: net soil loss x{ratio:.2}, bed voxels removed x{ratio_removed:.2}: {}; forest without root cohesion / deforested: x{blind_ratio:.2} (the roots account for the difference when near 1)",
        if more {
            "the deforested slope erodes measurably more"
        } else {
            "NOT measurably more"
        }
    );
    let exact = [&forested, &deforested, &blind]
        .iter()
        .all(|r| r.sediment_exact && r.violations == 0);
    let _ = writeln!(
        s,
        "ledgers (water, sediment, C N P K): {}; {:.0} s wall",
        if exact {
            "exact at every check"
        } else {
            "BROKEN"
        },
        started.elapsed().as_secs_f64()
    );
    print!("{s}");
    std::fs::write(dir.join("summary.txt"), &s)?;
    if !more || !exact {
        bail!("erosion demo failed its acceptance (see summary)");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The short water year closes every ledger exactly and writes its files. Needs a GPU
    /// (skipped without).
    #[test]
    #[allow(clippy::expect_used)]
    fn the_quick_water_year_closes_its_books() {
        if HeadlessGpu::new_blocking(GpuConfig::default()).is_err() {
            eprintln!("no GPU adapter; skipping");
            return;
        }
        let registry = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
        let dir = std::env::temp_dir().join(format!("cw_m7a_test_{}", std::process::id()));
        let o = Options {
            demo: Demo::WaterYear,
            out: Some(dir.clone()),
            seed: 3,
            quick: true,
        };
        run(&o, &registry).expect("the water year closes");
        let summary = std::fs::read_to_string(dir.join("summary.txt")).expect("summary");
        assert!(summary.contains("closed water cycle: exact"), "{summary}");
        assert!(dir.join("water_year.csv").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
