//! App side of the hydro subsystem (`cw_sim_hydro`): registration, the plan-based river inflow,
//! the debug panel with the minimap, the storm trigger, the scripted storm and the save of the
//! water that is held outside the voxels.

use anyhow::{Context, Result};
use cw_sim_hydro::{
    Edge, Hydro, HydroConfig, HydroHandle, InflowSource, RiverCrossing, SedimentParams, StoreEntry,
    WeatherConfig,
};
use cw_worldgen::{FLAG_CHANNEL, FLAG_RIVER, WorldPlan};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

/// `--set` key: frames after the first frame at which a scripted storm starts (0 = none).
pub const STORM_AT_KEY: &str = "storm_at";
/// `--set` key: peak intensity of the scripted storm in mm/h (default 80).
pub const STORM_MM_H_KEY: &str = "storm_mm_h";
/// `--set` key: duration of the scripted storm in seconds (default 600).
pub const STORM_S_KEY: &str = "storm_s";
/// `--set` key: minimap mode from the start (0 depth, 1 speed, 2 soil moisture, 3 ground).
pub const MAP_KEY: &str = "hydro_map";
/// `--set` key: 1 turns the hydro off.
pub const OFF_KEY: &str = "hydro_off";
/// `--set` key: constant rain in mm/h instead of the weather.
pub const RAIN_KEY: &str = "rain_mm_h";
/// `--set` key: window size in cells.
pub const CELLS_KEY: &str = "hydro_cells";
/// `--set` key: simulation speed multiplier (any positive number).
pub const SPEED_KEY: &str = "sim_speed";

/// All `--set` keys of this module (so the render settings parser skips them).
pub const KEYS: [&str; 8] = [
    STORM_AT_KEY,
    STORM_MM_H_KEY,
    STORM_S_KEY,
    MAP_KEY,
    OFF_KEY,
    RAIN_KEY,
    CELLS_KEY,
    SPEED_KEY,
];

/// Distance in metres by which the window stays inside the loaded radius.
const MARGIN_M: f32 = 8.0;
/// File names inside the save directory.
/// Water, superseded voxel water and soil moisture held outside the voxels (binary, written at
/// every autosave checkpoint and on exit).
const STATE_FILE: &str = "hydro_state.bin";
/// The older format of the water store (read if there is no state file).
const LEGACY_STORE_FILE: &str = "hydro_store.ron";
const WEATHER_FILE: &str = "weather.ron";

/// Looks up a `--set` value.
pub fn override_value(overrides: &[(String, f32)], key: &str) -> Option<f32> {
    overrides
        .iter()
        .rev()
        .find(|(k, _)| k == key)
        .map(|(_, v)| *v)
}

/// Rivers of the world plan that flow into the window, found on its border.
pub struct PlanInflow {
    plan: Arc<WorldPlan>,
    upstream: OnceLock<Upstream>,
}

/// Reverse of the plan's drainage forest in compressed form.
struct Upstream {
    offsets: Vec<u32>,
    sources: Vec<u32>,
}

impl PlanInflow {
    /// Inflow from the rivers of `plan`.
    pub fn new(plan: Arc<WorldPlan>) -> Self {
        Self {
            plan,
            upstream: OnceLock::new(),
        }
    }

    fn upstream(&self) -> &Upstream {
        self.upstream.get_or_init(|| {
            let flow_to = self.plan.flow_to_grid();
            let n = flow_to.data.len();
            let mut offsets = vec![0u32; n + 1];
            for (c, &r) in flow_to.data.iter().enumerate() {
                if r as usize != c {
                    offsets[r as usize + 1] += 1;
                }
            }
            for i in 0..n {
                offsets[i + 1] += offsets[i];
            }
            let mut fill = offsets.clone();
            let mut sources = vec![0u32; offsets[n] as usize];
            for (c, &r) in flow_to.data.iter().enumerate() {
                if r as usize != c {
                    sources[fill[r as usize] as usize] = c as u32;
                    fill[r as usize] += 1;
                }
            }
            Upstream { offsets, sources }
        })
    }

    /// Number of plan cells draining through `cell` (itself included).
    fn upstream_cells(&self, cell: usize) -> usize {
        let up = self.upstream();
        let mut stack = vec![cell as u32];
        let mut count = 0;
        while let Some(c) = stack.pop() {
            count += 1;
            let (a, b) = (up.offsets[c as usize], up.offsets[c as usize + 1]);
            stack.extend_from_slice(&up.sources[a as usize..b as usize]);
        }
        count
    }
}

impl InflowSource for PlanInflow {
    fn crossings(&self, min_m: (f64, f64), max_m: (f64, f64)) -> Vec<RiverCrossing> {
        let plan = &self.plan;
        let cell_m = f64::from(plan.config().plan_cell_m);
        let (w, h) = plan.cells();
        let flags = plan.flags_grid();
        let flow_to = plan.flow_to_grid();
        let (size_x, size_z) = (
            f64::from(plan.config().size_m.0),
            f64::from(plan.config().size_m.1),
        );
        let cell_at = |x: f64, z: f64| -> Option<(usize, usize)> {
            if x < 0.0 || z < 0.0 || x >= size_x || z >= size_z {
                return None;
            }
            Some((
                ((x / cell_m) as usize).min(w - 1),
                ((z / cell_m) as usize).min(h - 1),
            ))
        };
        let inside = |x: f64, z: f64| x > min_m.0 && x < max_m.0 && z > min_m.1 && z < max_m.1;
        let mut out = Vec::new();
        for edge in [Edge::West, Edge::East, Edge::North, Edge::South] {
            let (lo, hi) = match edge {
                Edge::West | Edge::East => (min_m.1, max_m.1),
                Edge::North | Edge::South => (min_m.0, max_m.0),
            };
            // Points just outside the border, one per plan cell along it.
            let outside = |t: f64| -> (f64, f64) {
                match edge {
                    Edge::West => (min_m.0 - 0.5 * cell_m, t),
                    Edge::East => (max_m.0 + 0.5 * cell_m, t),
                    Edge::North => (t, min_m.1 - 0.5 * cell_m),
                    Edge::South => (t, max_m.1 + 0.5 * cell_m),
                }
            };
            let mut t = lo + 0.5 * cell_m;
            while t < hi {
                let (x, z) = outside(t);
                let Some((i, j)) = cell_at(x, z) else {
                    t += cell_m;
                    continue;
                };
                let c = flags.idx(i, j);
                if flags.data[c] & FLAG_CHANNEL != 0 {
                    let r = flow_to.data[c] as usize;
                    let (ri, rj) = (r % w, r / w);
                    let (rx, rz) = ((ri as f64 + 0.5) * cell_m, (rj as f64 + 0.5) * cell_m);
                    let discharge = f64::from(plan.discharge_grid().data[c]);
                    let surface = plan.water_grid().data[c];
                    if r != c && inside(rx, rz) && discharge > 0.0 && !surface.is_nan() {
                        // Channel width: the contiguous wet cells along the border.
                        let wet = |s: f64| -> bool {
                            let (px, pz) = outside(s);
                            cell_at(px, pz).is_some_and(|(a, b)| flags.at(a, b) & FLAG_RIVER != 0)
                        };
                        let mut half = 0.5;
                        let mut s = t - cell_m;
                        while half < 12.0 && wet(s) {
                            half += 1.0;
                            s -= cell_m;
                        }
                        let mut s = t + cell_m;
                        while half < 24.0 && wet(s) {
                            half += 1.0;
                            s += cell_m;
                        }
                        let area = self.upstream_cells(c) as f64 * cell_m * cell_m;
                        out.push(RiverCrossing {
                            edge,
                            along_m: t,
                            half_width_m: (half * cell_m * 0.5).max(cell_m * 0.5),
                            discharge_m3_s: discharge,
                            surface_m: f64::from(surface),
                            catchment_area_m2: area,
                        });
                    }
                }
                t += cell_m;
            }
        }
        out
    }
}

/// The hydro subsystem as the app uses it.
pub struct HydroTool {
    /// Thread-safe handle.
    pub handle: HydroHandle,
    store_path: PathBuf,
    texture: Option<egui::TextureHandle>,
    texture_tick: u64,
    map_mode: Option<u32>,
    storm_peak_mm_h: f64,
    storm_minutes: f64,
    scripted: Option<(u32, f64, f64)>,
    frames: u32,
    /// Scattering per sediment unit and metre of depth of each sediment channel (1/m per BU),
    /// in the channel order of the simulation, for the turbidity of the water look.
    sediment_scatter_m_per_bu: [f32; 8],
}

/// The scattering per sediment unit of every sediment channel of `registry` (the granular
/// materials, in the channel order of [`SedimentParams`]).
fn sediment_scatter(registry: &cw_data::MaterialRegistry) -> [f32; 8] {
    let mut k = [0.0f32; 8];
    let Ok(params) = SedimentParams::new(registry) else {
        return k;
    };
    for (slot, c) in k.iter_mut().zip(params.channels()) {
        *slot = cw_render::sediment_scatter_m_per_bu(c.diameter_m as f32, c.porosity as f32);
    }
    k
}

/// Cells per side of the hydro window: it reaches as far as the streamer loads chunks (a river
/// crossing the border of the window must find loaded columns there), in whole chunk widths:
/// 184 m around the camera for the default 192 m radius, i.e. 920 cells.
pub fn window_cells(overrides: &[(String, f32)], loaded_radius_m: f32) -> u32 {
    let default_cells = ((2.0 * (loaded_radius_m - MARGIN_M) / 0.4) as u32 / 8 * 8)
        .clamp(64, HydroConfig::default().window_cells);
    override_value(overrides, CELLS_KEY).map_or(default_cells, |c| c as u32)
}

/// Creates the subsystem for the world in `dir`.
#[allow(clippy::too_many_arguments)]
pub fn create(
    device: wgpu::Device,
    queue: wgpu::Queue,
    seed: u64,
    dir: &Path,
    plan: Arc<WorldPlan>,
    overrides: &[(String, f32)],
    focus_m: (f64, f64),
    loaded_radius_m: f32,
    registry: &cw_data::MaterialRegistry,
) -> Result<Option<(Hydro, HydroTool)>> {
    if override_value(overrides, OFF_KEY).is_some_and(|v| v > 0.5) {
        return Ok(None);
    }
    let mut cfg = HydroConfig::default();
    let weather_path = dir.join(WEATHER_FILE);
    if weather_path.exists() {
        let text = std::fs::read_to_string(&weather_path)
            .with_context(|| format!("cannot read {}", weather_path.display()))?;
        cfg.weather = ron::from_str::<WeatherConfig>(&text)
            .with_context(|| format!("cannot parse {}", weather_path.display()))?;
    }
    cfg.window_cells = window_cells(overrides, loaded_radius_m);
    cfg.erosion =
        override_value(overrides, crate::sim_erosion::EROSION_KEY).is_none_or(|v| v > 0.5);
    let (mut hydro, handle) =
        Hydro::new(device, queue, cfg, seed).context("cannot create the hydro")?;
    hydro.set_inflow_source(Arc::new(PlanInflow::new(plan)));
    let store_path = dir.join(STATE_FILE);
    let legacy_path = dir.join(LEGACY_STORE_FILE);
    if store_path.exists() {
        let bytes = std::fs::read(&store_path)
            .with_context(|| format!("cannot read {}", store_path.display()))?;
        hydro
            .load_state(&bytes)
            .with_context(|| format!("cannot parse {}", store_path.display()))?;
        tracing::info!(bytes = bytes.len(), "loaded the hydro state");
    } else if legacy_path.exists() {
        let text = std::fs::read_to_string(&legacy_path)
            .with_context(|| format!("cannot read {}", legacy_path.display()))?;
        let entries: Vec<StoreEntry> = ron::from_str(&text)
            .with_context(|| format!("cannot parse {}", legacy_path.display()))?;
        tracing::info!(entries = entries.len(), "loaded stored water");
        hydro.load_store(&entries);
    }
    handle.set_focus(focus_m.0, focus_m.1);
    if let Some(mm_h) = override_value(overrides, RAIN_KEY) {
        handle.set_rain_override_mm_h(Some(f64::from(mm_h)));
    }
    let map_mode = override_value(overrides, MAP_KEY).map(|v| v as u32);
    handle.set_minimap_mode(map_mode);
    let scripted = override_value(overrides, STORM_AT_KEY)
        .filter(|&f| f > 0.5)
        .map(|f| {
            (
                f as u32,
                f64::from(override_value(overrides, STORM_MM_H_KEY).unwrap_or(80.0)),
                f64::from(override_value(overrides, STORM_S_KEY).unwrap_or(600.0)),
            )
        });
    Ok(Some((
        hydro,
        HydroTool {
            handle,
            store_path,
            texture: None,
            texture_tick: u64::MAX,
            map_mode,
            storm_peak_mm_h: 80.0,
            storm_minutes: 10.0,
            scripted,
            frames: 0,
            sediment_scatter_m_per_bu: sediment_scatter(registry),
        },
    )))
}

impl HydroTool {
    /// Once per rendered frame: moves the window with the camera and runs the scripted storm.
    pub fn frame(&mut self, camera_x_m: f64, camera_z_m: f64) {
        self.frames += 1;
        self.handle.set_focus(camera_x_m, camera_z_m);
        if let Some((at, peak, duration)) = self.scripted
            && self.frames >= at
        {
            self.handle.trigger_storm(peak, duration);
            self.scripted = None;
        }
        // The periodic checkpoint goes next to the autosave of the chunks.
        if let Some(bytes) = self.handle.take_checkpoint()
            && let Err(e) = self.write_state(&bytes)
        {
            tracing::error!("cannot save the hydro state: {e:#}");
        }
    }

    /// Writes the state file atomically (a crash never leaves half a file).
    fn write_state(&self, bytes: &[u8]) -> Result<()> {
        let tmp = self.store_path.with_extension("bin.tmp");
        std::fs::write(&tmp, bytes).with_context(|| format!("cannot write {}", tmp.display()))?;
        std::fs::rename(&tmp, &self.store_path)
            .with_context(|| format!("cannot replace {}", self.store_path.display()))
    }

    /// The hydro grid as the renderer binds it (the simulation's GPU buffers, no copy), once the
    /// window exists.
    pub fn water_grid(&self) -> Option<cw_render::WaterGrid> {
        let view = self.handle.grid_view()?;
        Some(cw_render::WaterGrid {
            ground_depth: view.buffers.ground_depth.clone(),
            flux: view.buffers.flux.clone(),
            cells: view.cells,
            origin_slot: view.origin_slot,
            origin_cell: view.origin_cell,
            cell_size_m: view.cell_size_m,
            soil: Some(cw_render::SoilBuffers {
                water: view.buffers.soil_water.clone(),
                params: view.buffers.soil_params.clone(),
            }),
            sediment: view.buffers.sediment.as_ref().map(|(buffer, channels)| {
                cw_render::SedimentBuffers {
                    buffer: buffer.clone(),
                    channels: *channels,
                    scatter_m_per_bu: self.sediment_scatter_m_per_bu,
                }
            }),
        })
    }

    /// Rain as a 0 to 1 intensity for the water look (60 mm/h and more count as heavy).
    pub fn rain_intensity(&self) -> f32 {
        (self.handle.stats().rain_mm_h / 60.0).clamp(0.0, 1.0) as f32
    }

    /// Writes the water held outside the voxels next to the save (call after `flush_and_stop`).
    pub fn save_store(&self) -> Result<()> {
        let bytes = self
            .handle
            .take_checkpoint()
            .context("the hydro produced no final state")?;
        self.write_state(&bytes)
    }

    /// The latest minimap enlarged by `factor` (nearest neighbour), as `(size, RGBA)`.
    pub fn minimap_rgba(&self, factor: u32) -> Option<(u32, Vec<u8>)> {
        let m = self.handle.minimap()?;
        let f = factor.max(1) as usize;
        let dim = m.dim as usize;
        let mut out = vec![0u8; dim * f * dim * f * 4];
        for y in 0..dim * f {
            for x in 0..dim * f {
                let src = ((y / f) * dim + x / f) * 4;
                let dst = (y * dim * f + x) * 4;
                out[dst..dst + 4].copy_from_slice(&m.rgba[src..src + 4]);
            }
        }
        Some(((dim * f) as u32, out))
    }

    /// The "Hydro" section of the debug window.
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        let s = self.handle.stats();
        ui.separator();
        ui.label(format!(
            "Hydro: tick {}  rain {:.1} mm/h{}   substeps {}  gpu {}  cpu {:.2} ms",
            s.tick,
            s.rain_mm_h,
            if s.storm_active { " (storm)" } else { "" },
            s.substeps,
            s.gpu_ms.map_or("n/a".to_owned(), |g| format!("{g:.2} ms")),
            s.cpu_ms
        ));
        ui.label(format!(
            "  surface {:.1} m3, soil {:.1} m3, held outside {:.3} m3; wet cells {}, deepest {:.2} m; columns {} ({} blocked), rivers in {}",
            s.surface_m3, s.soil_m3, s.store_m3, s.wet_cells, s.max_depth_m, s.columns, s.blocked_columns, s.river_crossings
        ));
        ui.label(format!(
            "  rain {:.1} m3, inflow {:.1} m3, evaporated {:.3} m3, drained {:.4} m3, out {:.1} m3, ledger {}",
            s.rain_m3,
            s.inflow_m3,
            s.evaporated_m3,
            s.drained_m3,
            s.boundary_out_m3,
            if s.ledger_ok { "exact" } else { "BROKEN" }
        ));
        ui.horizontal(|ui| {
            ui.label("Map:");
            for (label, mode) in [
                ("off", None),
                ("depth", Some(0)),
                ("speed", Some(1)),
                ("moisture", Some(2)),
                ("ground", Some(3)),
            ] {
                if ui.selectable_label(self.map_mode == mode, label).clicked() {
                    self.map_mode = mode;
                    self.handle.set_minimap_mode(mode);
                }
            }
        });
        ui.horizontal(|ui| {
            ui.add(egui::Slider::new(&mut self.storm_peak_mm_h, 5.0..=200.0).text("mm/h"));
            ui.add(egui::Slider::new(&mut self.storm_minutes, 1.0..=180.0).text("min"));
            if ui.button("Storm now").clicked() {
                self.handle
                    .trigger_storm(self.storm_peak_mm_h, self.storm_minutes * 60.0);
            }
        });
        if self.map_mode.is_some()
            && let Some(m) = self.handle.minimap()
        {
            let image =
                egui::ColorImage::from_rgba_unmultiplied([m.dim as usize, m.dim as usize], &m.rgba);
            match self.texture.as_mut() {
                Some(tex) if self.texture_tick != m.tick => {
                    tex.set(image, egui::TextureOptions::NEAREST);
                }
                None => {
                    self.texture = Some(ui.ctx().load_texture(
                        "hydro minimap",
                        image,
                        egui::TextureOptions::NEAREST,
                    ));
                }
                _ => {}
            }
            self.texture_tick = m.tick;
            if let Some(tex) = &self.texture {
                ui.image((tex.id(), egui::vec2(300.0, 300.0)));
                ui.label(format!(
                    "  window {:.0} m, from cell {:?} (tick {})",
                    f64::from(m.dim) * 4.0 * cw_sim::units::CELL_SIZE_M,
                    m.origin_cell,
                    m.tick
                ));
            }
        }
    }
}
