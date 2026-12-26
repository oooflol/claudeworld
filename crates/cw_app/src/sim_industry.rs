//! App side of the industry (`cw_sim_chem`): registration, the industrial testbench of the lab,
//! the drawing of machines and pipes as `DynamicBox`es, hot reload of `machines.ron` and
//! `reactions.ron`, the "Industry" panel and `machines.ron` in the world directory. What a player
//! does at the machines is in `machine_ops` and `machine_build`, their looks in `machine_visuals`.

use crate::machine_bodies::MachineBodies;
use anyhow::{Context, Result};
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::coords::VoxelPos;
use cw_core::glam::{DVec3, Quat, Vec3};
use cw_core::ids::MaterialId;
use cw_data::{
    GasRegistry, MachineDef, MachineRegistry, MachineRole, MaterialRegistry, Phase,
    ReactionRegistry,
};
use cw_render::DynamicBox;
use cw_render_smooth::machines;
use cw_sim_chem::{
    Charge, Industry, IndustryConfig, IndustryHandle, IndustrySave, IndustrySnapshot, MachineId,
    MachineSnapshot,
};
use cw_ui::{IndustryMachineRow, IndustryPanelData, IndustryPanelOutput};
use cw_voxel::{Voxel, VoxelWorld};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// `--set` key: 1 turns the industry off (default 0, on).
pub const OFF_KEY: &str = "industry_off";
/// All `--set` keys of this module (so the render settings parser skips them).
pub const KEYS: [&str; 1] = [OFF_KEY];

/// The save next to the world's other files.
pub const SAVE_FILE: &str = "machines.ron";
/// The machines go on working, so they are saved this often, s.
const SAVE_EVERY_S: f64 = 10.0;
/// Embers of a banked fire, K, and what a fire at full draught adds to it.
const EMBERS_K: f32 = 1050.0;
const DRAUGHT_K: f32 = 300.0;

/// First id of the machine boxes (so they never collide with other dynamic boxes' seeds).
const BOX_ID_BASE: u32 = 0x5000_0000;
/// First id of the pipe and wire beams.
const BEAM_ID_BASE: u32 = 0x5800_0000;
/// Half thickness of a pipe beam in metres.
const PIPE_HALF_M: f32 = 0.025;
/// Half thickness of a power wire in metres.
const WIRE_HALF_M: f32 = 0.012;
/// Conductance of a placed pipe in mol/(s Pa).
pub const PIPE_CONDUCTANCE: f64 = 5.0e-6;
/// Machines hotter than this glow and light their surroundings (K): the onset of a visible dull
/// red glow.
pub const GLOW_FROM_K: f32 = 800.0;
/// Temperature span (K) over which the glow grows from nothing to full (a bloomery at about
/// 1330 K glows nearly fully).
const GLOW_SPAN_K: f32 = 600.0;

/// The glow of a machine at `temp_k` centred at `pos_m` (world metres); none below
/// [`GLOW_FROM_K`].
fn machine_glow(pos_m: [f64; 3], temp_k: f32) -> Option<cw_render::PointLight> {
    if !temp_k.is_finite() || temp_k <= GLOW_FROM_K {
        return None;
    }
    let glow = ((temp_k - GLOW_FROM_K) / GLOW_SPAN_K).clamp(0.0, 1.5);
    let g = glow.min(1.0);
    Some(cw_render::PointLight {
        position_m: pos_m,
        radius_m: 4.0 + 6.0 * g,
        color: [1.0, 0.28 + 0.27 * g, 0.05 + 0.09 * g],
        intensity: 0.4 + 3.6 * glow,
        flicker: 0.35,
    })
}

/// Share of the maximum pressure above which a vessel is drawn with an alarm light.
const ALARM_PRESSURE_FRACTION: f64 = 0.8;
/// Share of the temperature range above which a machine glows.
const GLOW_FRACTION: f64 = 0.25;
/// Share of the temperature range above which it glows white-hot.
const WHITE_HOT_FRACTION: f64 = 0.7;
/// Colours of the indicators and of a burst vessel (sRGB), matched to the nearest material.
const GLOW_SRGB: (u8, u8, u8) = (255, 120, 20);
const WHITE_HOT_SRGB: (u8, u8, u8) = (255, 225, 140);
const ALARM_SRGB: (u8, u8, u8) = (230, 30, 30);
const READY_SRGB: (u8, u8, u8) = (70, 200, 80);
const BURST_SRGB: (u8, u8, u8) = (38, 34, 32);
const WIRE_SRGB: (u8, u8, u8) = (196, 120, 60);

/// Hydrogen the "Test Overpressure" button pushes into the tank, in µmol (60 mol: past the
/// rating of a 20 L tank at 5 MPa).
const OVERPRESSURE_UMOL: u64 = 60_000_000;
/// Ore and fuel the "Load Furnace" button adds, in mg (the stoichiometric ratio of the data).
const FURNACE_ORE_MG: u64 = 200_000;
const FURNACE_FUEL_MG: u64 = 44_000;

/// A level pad of gravel for the lab bench, in voxels (x, z of the minimum corner and size).
#[derive(Clone, Copy, Debug)]
pub struct Pad {
    /// Minimum corner (x, z), voxels.
    pub min_voxel: (i32, i32),
    /// Size (x, z), voxels.
    pub size_voxels: (i32, i32),
}

/// The pad next to the lab stream: 8 x 4 m of meadow west of the water.
pub const LAB_PAD: Pad = Pad {
    min_voxel: (170, 40),
    size_voxels: (80, 40),
};

/// Levels the pad to the height of its centre column and covers it with `surface`. Returns the
/// voxel row of the first air voxel above the pad (where machines stand).
pub fn lay_pad(world: &mut VoxelWorld, pad: Pad, surface: MaterialId) -> i32 {
    let bounds = world.bounds();
    let (cx, cz) = (
        pad.min_voxel.0 + pad.size_voxels.0 / 2,
        pad.min_voxel.1 + pad.size_voxels.1 / 2,
    );
    let top_of = |world: &VoxelWorld, x: i32, z: i32| {
        (bounds.min.0.y..bounds.max.0.y)
            .rev()
            .find(|&y| !world.get(VoxelPos::new(x, y, z)).is_air())
            .unwrap_or(bounds.min.0.y)
    };
    let level = top_of(world, cx, cz);
    let solid = Voxel::from_material(surface);
    for z in pad.min_voxel.1..pad.min_voxel.1 + pad.size_voxels.1 {
        for x in pad.min_voxel.0..pad.min_voxel.0 + pad.size_voxels.0 {
            let top = top_of(world, x, z);
            // Cut what rises above the pad, fill what falls below it, one gravel layer on top.
            for y in (level + 1)..=top.max(level + 1) + 30 {
                world.set(VoxelPos::new(x, y, z), Voxel::AIR);
            }
            for y in top.min(level).saturating_sub(1)..=level {
                world.set(VoxelPos::new(x, y, z), solid);
            }
        }
    }
    level + 1
}

/// Height of a burst machine, as a share of what it was.
pub const BURST_HEIGHT: f32 = 0.7;

/// How one machine definition is drawn.
#[derive(Clone, Copy, Debug)]
pub struct Skin {
    /// Nearest material to its colour.
    pub body: MaterialId,
    /// Half its size, m.
    pub half_m: Vec3,
    max_temp_k: f64,
    max_pressure_pa: f64,
}

/// The materials of the indicators, chosen once by colour.
#[derive(Clone, Copy, Debug)]
struct Palette {
    glow: MaterialId,
    white_hot: MaterialId,
    alarm: MaterialId,
    burst: MaterialId,
    wire: MaterialId,
    pipe: MaterialId,
}

/// The solid (non-granular, non-fluid) material whose colour is nearest to `rgb`.
fn nearest_material(materials: &MaterialRegistry, rgb: (u8, u8, u8)) -> MaterialId {
    let dist = |c: (u8, u8, u8)| {
        let d = |a: u8, b: u8| (i32::from(a) - i32::from(b)).pow(2);
        d(c.0, rgb.0) + d(c.1, rgb.1) + d(c.2, rgb.2)
    };
    materials
        .iter()
        .filter(|(_, m)| m.phase == Phase::Solid)
        .min_by_key(|(id, m)| (dist(m.color_srgb), id.0))
        .map_or(MaterialId::AIR, |(id, _)| id)
}

/// The skin of every definition, in order.
pub fn skins_for(machines: &MachineRegistry, materials: &MaterialRegistry) -> Vec<Skin> {
    machines
        .iter()
        .map(|d| {
            let [x, y, z] = d.size_voxels.map(f32::from);
            Skin {
                body: nearest_material(
                    materials,
                    (d.color_srgb[0], d.color_srgb[1], d.color_srgb[2]),
                ),
                half_m: Vec3::new(x, y, z) * (VOXEL_SIZE_M * 0.5),
                max_temp_k: f64::from(d.max_temp_k),
                max_pressure_pa: f64::from(d.max_pressure_pa),
            }
        })
        .collect()
}

/// The machines of the lab testbench.
#[derive(Clone, Copy, Debug)]
struct Bench {
    furnace: MachineId,
    tank: MachineId,
}

/// How far the player can reach to inspect, load or connect a placed machine, m.
pub const MACHINE_REACH_M: f64 = 5.0;

/// An inventory-coupled action requested from the survival machine HUD.
#[derive(Clone, Copy, Debug)]
pub enum MachineHudAction {
    /// Move `mg` of `material` from the player's inventory into machine `id`.
    Load {
        id: MachineId,
        material: MaterialId,
        mg: u64,
    },
    /// Move `mg` of `material` out of machine `id` into the player's inventory.
    Extract {
        id: MachineId,
        material: MaterialId,
        mg: u64,
    },
}

/// The industry as the app uses it.
pub struct IndustryTool {
    /// Commands and statistics.
    pub handle: IndustryHandle,
    materials: Arc<MaterialRegistry>,
    machines: Arc<MachineRegistry>,
    skins: Vec<Skin>,
    palette: Palette,
    names: Vec<String>,
    bench: Option<Bench>,
    /// Pending pipe (`true`) or power (`false`) link source selected by the player.
    link_source: Option<(MachineId, bool)>,
    reload_error: Option<String>,
    ambient_k: f64,
    /// `None`: nothing is saved (no world directory, or a save that could not be read and is
    /// left as it is).
    save_path: Option<PathBuf>,
    save_age_s: f64,
}

/// Where the industry is created.
#[derive(Clone, Copy, Debug)]
pub struct Site<'a> {
    /// World directory with the save (`None`: nothing is loaded or saved).
    pub dir: Option<&'a Path>,
    /// Game seconds per second of hand work (`tools.ron`), which tended fires keep up with.
    pub game_time_factor: f64,
}

/// Creates the industry subsystem with the saved machines of the site, or `None` when
/// `--set industry_off=1`.
pub fn create(
    overrides: &[(String, f32)],
    materials: &Arc<MaterialRegistry>,
    site: Site<'_>,
) -> Result<Option<(Industry, IndustryTool)>> {
    if crate::sim_hydro::override_value(overrides, OFF_KEY).is_some_and(|v| v > 0.5) {
        return Ok(None);
    }
    let gases = Arc::new(GasRegistry::load_bundled().context("cannot load the gases")?);
    let machines = Arc::new(MachineRegistry::load_bundled().context("cannot load the machines")?);
    let reactions =
        ReactionRegistry::load_bundled(materials, &gases).context("cannot load the reactions")?;
    let config = IndustryConfig {
        fire_time_factor: site.game_time_factor.max(1.0),
        ..IndustryConfig::default()
    };
    let ambient_k = config.ambient_k;
    let (industry, handle) = Industry::new(
        Arc::clone(materials),
        gases,
        Arc::clone(&machines),
        &reactions,
        config,
    )
    .map_err(|e| anyhow::anyhow!("cannot create the industry: {e}"))?;
    let save_path = site.dir.map(|d| d.join(SAVE_FILE));
    let save_path = save_path.filter(|p| match load(p, &handle) {
        Ok(()) => true,
        Err(e) => {
            tracing::error!("cannot load {}, it is left as it is: {e:#}", p.display());
            false
        }
    });
    let tool = IndustryTool {
        handle,
        materials: Arc::clone(materials),
        machines: Arc::clone(&machines),
        skins: skins_for(&machines, materials),
        palette: Palette {
            glow: nearest_material(materials, GLOW_SRGB),
            white_hot: nearest_material(materials, WHITE_HOT_SRGB),
            alarm: nearest_material(materials, ALARM_SRGB),
            burst: nearest_material(materials, BURST_SRGB),
            wire: nearest_material(materials, WIRE_SRGB),
            pipe: nearest_material(materials, (130, 134, 140)),
        },
        names: machines.iter().map(|d| d.display_name.clone()).collect(),
        bench: None,
        link_source: None,
        reload_error: None,
        ambient_k,
        save_path,
        save_age_s: 0.0,
    };
    Ok(Some((industry, tool)))
}

/// Restores the machines saved at `path`, if there are any.
fn load(path: &Path, handle: &IndustryHandle) -> Result<()> {
    if !path.exists() {
        return Ok(());
    }
    let save = IndustrySave::from_ron(&std::fs::read_to_string(path)?)?;
    handle.restore(&save)?;
    tracing::info!(machines = save.machines.len(), path = %path.display(), "machines loaded");
    Ok(())
}

/// Minimum corner of a machine in world metres.
pub fn corner_m(pos: VoxelPos) -> DVec3 {
    pos.0.as_dvec3() * f64::from(VOXEL_SIZE_M)
}

/// Size of a machine in metres.
pub fn size_m(def: &MachineDef) -> Vec3 {
    Vec3::from_array(def.size_voxels.map(f32::from)) * VOXEL_SIZE_M
}

/// Temperature of what glows in a machine, K: its fire, or the chamber when that is hotter.
pub fn ember_temp_k(m: &MachineSnapshot, max_power_in_w: f32) -> f32 {
    let draught = (m.burn_w as f32 / max_power_in_w.max(1.0)).clamp(0.0, 1.0);
    let fire = if m.lit {
        EMBERS_K + DRAUGHT_K * draught
    } else {
        0.0
    };
    fire.max(m.temp_k as f32)
}

impl IndustryTool {
    /// Places the lab testbench on the pad whose surface voxel row is `floor_y`: a bloomery
    /// smelting hematite with charcoal, and a boiler whose steam drives a turbine (wired to an
    /// electrolyzer) and feeds the electrolyzer, which fills a pressure tank; the turbine
    /// exhausts through a vented pipe. The plant is pre-warmed so it runs at once.
    pub fn build_lab_testbench(&mut self, pad: Pad, floor_y: i32) -> Result<()> {
        let h = &self.handle;
        let (x0, z0) = pad.min_voxel;
        let at = |dx: i32, dz: i32| VoxelPos::new(x0 + dx, floor_y, z0 + dz);
        let furnace = h.place_machine("bloomery_furnace", at(4, 24))?;
        let boiler = h.place_machine("boiler", at(4, 4))?;
        let turbine = h.place_machine("steam_turbine", at(20, 4))?;
        let electrolyzer = h.place_machine("electrolyzer", at(36, 4))?;
        let tank = h.place_machine("pressure_tank", at(50, 4))?;
        let exhaust = h.place_machine("gas_pipe", at(23, 17))?;
        h.connect_pipe(boiler, turbine, PIPE_CONDUCTANCE);
        h.connect_pipe(turbine, exhaust, PIPE_CONDUCTANCE);
        h.connect_pipe(boiler, electrolyzer, PIPE_CONDUCTANCE);
        h.connect_pipe(electrolyzer, tank, PIPE_CONDUCTANCE);
        h.connect_power(turbine, electrolyzer);
        h.set_vent(exhaust, true);
        h.set_vent(furnace, true);
        h.load_solid(boiler, h.material_id("water")?, 2_000_000);
        h.set_firebox_w(boiler, 20_000.0);
        // Pre-warmed (heating the walls from cold takes game minutes); steam condenses on cold
        // pipework, so the plant starts hot.
        h.add_heat_j(boiler, 1.7e7);
        h.add_heat_j(turbine, 2.0e6);
        h.add_heat_j(electrolyzer, 1.0e6);
        h.add_heat_j(tank, 2.6e6);
        self.bench = Some(Bench { furnace, tank });
        self.load_furnace();
        Ok(())
    }

    /// Loads ore and charcoal into the bench furnace and heats it (a fresh charge).
    fn load_furnace(&self) {
        let (Some(b), h) = (self.bench, &self.handle) else {
            return;
        };
        if let (Ok(ore), Ok(fuel)) = (h.material_id("hematite"), h.material_id("charcoal")) {
            h.load_solid(b.furnace, ore, FURNACE_ORE_MG);
            h.load_solid(b.furnace, fuel, FURNACE_FUEL_MG);
            h.add_heat_j(b.furnace, 1.5e8);
        }
    }

    /// Pushes hydrogen into the bench tank beyond its rating.
    fn test_overpressure(&self) {
        let Some(b) = self.bench else { return };
        if let Ok(h2) = self.handle.gas_index("H2") {
            self.handle.load_gas(b.tank, h2, OVERPRESSURE_UMOL);
        }
    }

    /// Reloads `machines.ron` and `reactions.ron`: the running machines take the new rules and
    /// limits at the next tick, the drawing the new sizes and colours. On failure nothing
    /// changes and the error is returned (and shown in the panel).
    pub fn reload(&mut self) -> Result<()> {
        let result = (|| -> Result<(Arc<MachineRegistry>, Vec<Skin>)> {
            let gases = GasRegistry::load_bundled().context("gases")?;
            let machines = Arc::new(MachineRegistry::load_bundled().context("machines")?);
            let reactions =
                ReactionRegistry::load_bundled(&self.materials, &gases).context("reactions")?;
            self.handle
                .reload(Arc::clone(&machines), &reactions)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let skins = skins_for(&machines, &self.materials);
            Ok((machines, skins))
        })();
        match result {
            Ok((machines, skins)) => {
                self.skins = skins;
                self.names = machines.iter().map(|d| d.display_name.clone()).collect();
                self.machines = machines;
                self.reload_error = None;
                Ok(())
            }
            Err(e) => {
                self.reload_error = Some(format!("{e:#}"));
                Err(e)
            }
        }
    }

    /// Writes the machines to the world directory (persistent worlds only).
    pub fn save(&mut self) {
        self.save_age_s = 0.0;
        let Some(path) = self.save_path.as_deref() else {
            return;
        };
        let write = || -> Result<()> {
            let text = self.handle.to_save().to_ron()?;
            let tmp = path.with_extension("ron.tmp");
            std::fs::write(&tmp, text)?;
            std::fs::rename(&tmp, path)?;
            Ok(())
        };
        if let Err(e) = write() {
            tracing::error!("cannot save the machines to {}: {e:#}", path.display());
        }
    }

    /// Saves the working machines now and then.
    pub fn frame(&mut self, dt_s: f64) {
        self.save_age_s += dt_s;
        if self.save_age_s >= SAVE_EVERY_S {
            if self.handle.snapshot().machines.is_empty() {
                self.save_age_s = 0.0;
            } else {
                self.save();
            }
        }
    }

    /// The placed machines as obstacles of the player.
    pub fn bodies(&self) -> MachineBodies {
        MachineBodies::new(self.handle.clone(), Arc::clone(&self.materials))
    }

    /// The machine definitions.
    pub fn definitions(&self) -> &Arc<MachineRegistry> {
        &self.machines
    }

    /// Places a machine built of `built_of` (mg) at `pos` and links it to its neighbours. Fires
    /// draw and turbines exhaust through their vent, so it is open; a boiler's is shut.
    pub fn place_built(
        &self,
        name: &str,
        pos: VoxelPos,
        built_of: Vec<(MaterialId, u64)>,
    ) -> Result<MachineId> {
        let id = self.handle.place_built(name, pos, built_of)?;
        let role = self.machines.get(name).map(|d| d.role);
        if let Some(MachineRole::Kiln | MachineRole::Furnace | MachineRole::Turbine) = role {
            self.handle.set_vent(id, true);
        }
        crate::machine_links::link_new(self, id);
        Ok(id)
    }

    /// Nearest placed machine hit by the ray `(eye_m, forward)` within `max_m`, if any.
    pub fn pick(&self, eye_m: DVec3, forward: DVec3, max_m: f64) -> Option<(MachineId, f64)> {
        let snap = self.handle.snapshot();
        snap.machines
            .iter()
            .filter_map(|m| {
                let skin = self.skins.get(usize::from(m.def_id.0))?;
                let min = corner_m(m.pos_voxel);
                let size = skin.half_m * 2.0;
                let top = machines::top_m(
                    self.machines.iter().nth(usize::from(m.def_id.0))?.role,
                    size,
                );
                let max = min + size.with_y(top).as_dvec3();
                ray_aabb(eye_m, forward, min, max, max_m).map(|t| (t, m.id))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.0.cmp(&b.1.0)))
            .map(|(t, id)| (id, t))
    }

    /// Survival HUD overlay for the machine under the crosshair: status, firebox/vent controls,
    /// pipe/power linking, and exact-mass solid loading/extraction with the player's inventory.
    pub fn machine_hud(
        &mut self,
        ctx: &egui::Context,
        target: MachineId,
        inv_materials: &[(MaterialId, u64)],
        actions: &mut Vec<MachineHudAction>,
    ) {
        let snap = self.handle.snapshot();
        let Some(m) = snap.machine(target) else {
            return;
        };
        let def = self.machines.get(&m.def_name);
        let title = def.map_or(m.def_name.as_str(), |d| d.display_name.as_str());
        egui::Area::new(egui::Id::new("machine_hud"))
            .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-12.0, 12.0))
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.strong(format!("{title} #{}", m.id.0));
                    ui.label(format!(
                        "{:.0} K  |  {:.1} kPa  |  in {:.0} W  out {:.0} W",
                        m.temp_k,
                        m.pressure_pa * 1.0e-3,
                        m.power_in_w,
                        m.power_out_w
                    ));
                    if m.ruptured {
                        ui.colored_label(egui::Color32::LIGHT_RED, "RUPTURED");
                    }
                    ui.horizontal(|ui| {
                        if let Some(d) = def
                            && matches!(
                                d.role,
                                MachineRole::Kiln | MachineRole::Furnace | MachineRole::Boiler
                            )
                        {
                            let label = if m.lit {
                                "Put the fire out"
                            } else {
                                "Light the fire"
                            };
                            if ui.button(label).clicked() {
                                self.handle.set_lit(m.id, !m.lit);
                            }
                            ui.label(format!("fuel {:.2} kg", m.fuel_mg as f64 * 1.0e-6));
                        }
                        let vent_label = if m.vent_open {
                            "Close vent"
                        } else {
                            "Open vent"
                        };
                        if ui.button(vent_label).clicked() {
                            self.handle.set_vent(m.id, !m.vent_open);
                        }
                    });
                    // Pipe and power linking between two placed machines.
                    ui.horizontal(|ui| {
                        if let Some((src, is_pipe)) = self.link_source {
                            if src != m.id {
                                let kind = if is_pipe { "pipe" } else { "power" };
                                if ui
                                    .button(format!("Connect {kind} from #{}", src.0))
                                    .clicked()
                                {
                                    if is_pipe {
                                        self.handle.connect_pipe(src, m.id, PIPE_CONDUCTANCE);
                                    } else {
                                        self.handle.connect_power(src, m.id);
                                    }
                                    self.link_source = None;
                                }
                            }
                            if ui.button("Cancel link").clicked() {
                                self.link_source = None;
                            }
                        } else {
                            if ui.button("Link pipe").clicked() {
                                self.link_source = Some((m.id, true));
                            }
                            if ui.button("Link power").clicked() {
                                self.link_source = Some((m.id, false));
                            }
                        }
                    });
                    if !m.solids_mg.is_empty() {
                        ui.separator();
                        ui.label("Chamber solids:");
                        for &(mat, mg) in &m.solids_mg {
                            let name = self
                                .materials
                                .get(mat)
                                .map_or("?", |d| d.display_name.as_str());
                            ui.horizontal(|ui| {
                                ui.label(format!("{name}: {:.2} kg", mg as f64 * 1.0e-6));
                                if ui.button("Take all").clicked() {
                                    actions.push(MachineHudAction::Extract {
                                        id: m.id,
                                        material: mat,
                                        mg,
                                    });
                                }
                            });
                        }
                    }
                    if !inv_materials.is_empty() && !m.ruptured {
                        ui.separator();
                        ui.label("Load from inventory:");
                        for &(mat, mg) in inv_materials.iter().take(6) {
                            let name = self
                                .materials
                                .get(mat)
                                .map_or("?", |d| d.display_name.as_str());
                            ui.horizontal(|ui| {
                                ui.label(format!("{name} ({:.1} kg)", mg as f64 * 1.0e-6));
                                let step1 = mg.min(1_000_000);
                                if ui.button("+1 kg").clicked() {
                                    actions.push(MachineHudAction::Load {
                                        id: m.id,
                                        material: mat,
                                        mg: step1,
                                    });
                                }
                                if mg >= 5_000_000 && ui.button("+5 kg").clicked() {
                                    actions.push(MachineHudAction::Load {
                                        id: m.id,
                                        material: mat,
                                        mg: 5_000_000,
                                    });
                                }
                            });
                        }
                    }
                });
            });
    }

    /// Moves what the machine panel asked for, exactly: a load the machine refuses goes back, and
    /// what comes out is what was there.
    pub fn apply_hud_action(&self, action: MachineHudAction, inventory: &mut cw_game::Inventory) {
        match action {
            MachineHudAction::Load { id, material, mg } => {
                if inventory.take(material, mg).is_err() {
                    return;
                }
                let burns = self.handle.snapshot().machine(id).is_some_and(|m| m.lit);
                let charge = Charge {
                    chamber: vec![(material, mg)],
                    hearth: Vec::new(),
                };
                if self.handle.charge(id, &charge) {
                    self.handle.set_lit(id, burns);
                } else if let Err(e) = inventory.add(material, mg) {
                    tracing::error!(mg, "cannot give a refused load back: {e}");
                }
            }
            MachineHudAction::Extract { id, material, mg } => {
                let taken = self.handle.withdraw(id, material, mg);
                if let Err(e) = inventory.add(material, taken) {
                    tracing::error!(taken, "cannot take from the machine: {e}");
                }
            }
        }
    }

    /// Appends the boxes of the machines (a body, an indicator light if hot or near the limit,
    /// a collapsed charred body if ruptured), the pipes and the power wires. With `only_burst`
    /// (the smooth renderer draws the others as meshes) those that burst alone.
    pub fn append_boxes(&self, only_burst: bool, out: &mut Vec<DynamicBox>) {
        let snap = self.handle.snapshot();
        if only_burst {
            let burst = IndustrySnapshot {
                machines: (snap.machines.iter().filter(|m| m.ruptured).cloned()).collect(),
                ..IndustrySnapshot::default()
            };
            append_machine_boxes(&burst, &self.skins, &self.palette, self.ambient_k, out);
            return;
        }
        append_machine_boxes(&snap, &self.skins, &self.palette, self.ambient_k, out);
    }

    /// The power producers placed micro-devices can be wired to: every machine that makes
    /// power now or has fed a tap before (so its bus stays known), at the centre of its body,
    /// with the energy its tap delivered so far.
    pub fn generators(&self) -> Vec<cw_sim_industry::Generator> {
        let snap = self.handle.snapshot();
        snap.machines
            .iter()
            .filter(|m| !m.ruptured && (m.power_out_w > 0.0 || m.exported_j > 0.0))
            .map(|m| {
                let half = self
                    .skins
                    .get(usize::from(m.def_id.0))
                    .map_or(Vec3::ZERO, |s| s.half_m);
                let corner = corner_m(m.pos_voxel);
                cw_sim_industry::Generator {
                    id: m.id.0,
                    pos_m: corner + half.as_dvec3(),
                    output_w: m.power_out_w,
                    delivered_j: m.exported_j,
                }
            })
            .collect()
    }

    /// Asks each generator's power tap for what the placed micro-devices want.
    pub fn set_power_taps(&self, taps: &[cw_sim_industry::TapDemand]) {
        for t in taps {
            self.handle
                .set_power_tap_w(MachineId(t.generator), t.demand_w);
        }
    }

    /// Appends the glow of the fires (furnaces, kilns, boilers) in their mouths: above
    /// [`GLOW_FROM_K`] dull red, turning orange-yellow, brighter and wider as it gets hotter.
    pub fn append_lights(&self, out: &mut Vec<cw_render::PointLight>) {
        let snap = self.handle.snapshot();
        for m in snap.machines.iter().filter(|m| !m.ruptured) {
            let Some(def) = self.machines.get(&m.def_name) else {
                continue;
            };
            let size = size_m(def);
            let foot = corner_m(m.pos_voxel) + (0.5 * size).with_y(0.0).as_dvec3();
            let at = foot + machines::mouth_m(size).as_dvec3();
            out.extend(machine_glow(
                at.to_array(),
                ember_temp_k(m, def.max_power_in_w),
            ));
        }
    }

    /// The material a placement preview is drawn in: green where the machine can stand, else red.
    pub fn signal(&self, ok: bool) -> MaterialId {
        nearest_material(&self.materials, if ok { READY_SRGB } else { ALARM_SRGB })
    }

    /// The "Industry" section.
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        let snap = self.handle.snapshot();
        let rows = snap
            .machines
            .iter()
            .map(|m| IndustryMachineRow {
                id: m.id.0,
                display_name: self
                    .names
                    .get(usize::from(m.def_id.0))
                    .cloned()
                    .unwrap_or_else(|| m.def_name.clone()),
                temp_k: m.temp_k,
                pressure_pa: m.pressure_pa,
                power_in_w: m.power_in_w,
                power_out_w: m.power_out_w,
                vent_open: m.vent_open,
                ruptured: m.ruptured,
            })
            .collect();
        let data = IndustryPanelData {
            machines: rows,
            pipe_links: snap.pipe_links,
            power_links: snap.power_links,
            ruptures: snap.ruptures.len(),
            ledger: cw_ui::ledger_status(snap.tick > 0, snap.ledger_ok),
            details: snap.violations.join("; "),
            reload_error: self.reload_error.clone(),
        };
        let out = cw_ui::industry_section(ui, &data);
        self.apply(&snap, &out);
    }

    fn apply(&self, snap: &IndustrySnapshot, out: &IndustryPanelOutput) {
        if out.load_furnace {
            self.load_furnace();
        }
        if out.test_overpressure {
            self.test_overpressure();
        }
        let mut toggle = out.toggle_vent_of.clone();
        if out.toggle_furnace_vent
            && let Some(b) = self.bench
        {
            toggle.push(b.furnace.0);
        }
        for id in toggle {
            if let Some(m) = snap.machine(MachineId(id)) {
                self.handle.set_vent(m.id, !m.vent_open);
            }
        }
    }
}

fn heat_fraction(m: &MachineSnapshot, skin: &Skin, ambient_k: f64) -> f64 {
    ((m.temp_k - ambient_k) / (skin.max_temp_k - ambient_k).max(1.0)).clamp(0.0, 1.0)
}

/// Appends the boxes of a snapshot (see [`IndustryTool::append_boxes`]).
fn append_machine_boxes(
    snap: &IndustrySnapshot,
    skins: &[Skin],
    palette: &Palette,
    ambient_k: f64,
    out: &mut Vec<DynamicBox>,
) {
    let centre = |m: &MachineSnapshot, skin: &Skin| {
        DVec3::new(
            m.pos_voxel.0.x as f64 * f64::from(VOXEL_SIZE_M) + f64::from(skin.half_m.x),
            m.pos_voxel.0.y as f64 * f64::from(VOXEL_SIZE_M) + f64::from(skin.half_m.y),
            m.pos_voxel.0.z as f64 * f64::from(VOXEL_SIZE_M) + f64::from(skin.half_m.z),
        )
    };
    let find = |id: MachineId| {
        let m = snap.machine(id)?;
        let skin = skins.get(usize::from(m.def_id.0))?;
        Some((m, skin))
    };
    for m in &snap.machines {
        let Some(skin) = skins.get(usize::from(m.def_id.0)) else {
            continue;
        };
        let c = centre(m, skin);
        let box_id = BOX_ID_BASE.wrapping_add((m.id.0 as u32).wrapping_mul(4));
        if m.ruptured {
            // A burst vessel: charred, slumped and tilted.
            let mut half = skin.half_m;
            half.y *= BURST_HEIGHT;
            let drop = f64::from(skin.half_m.y - half.y);
            out.push(DynamicBox::new(
                c - DVec3::new(0.0, drop, 0.0),
                half,
                Quat::from_rotation_z(0.18),
                palette.burst,
                box_id,
            ));
            continue;
        }
        out.push(DynamicBox::new(
            c,
            skin.half_m,
            Quat::IDENTITY,
            skin.body,
            box_id,
        ));
        let pressure_fraction = m.pressure_pa / skin.max_pressure_pa.max(1.0);
        let heat = heat_fraction(m, skin, ambient_k);
        let light = if pressure_fraction > ALARM_PRESSURE_FRACTION {
            Some(palette.alarm)
        } else if heat > WHITE_HOT_FRACTION {
            Some(palette.white_hot)
        } else if heat > GLOW_FRACTION {
            Some(palette.glow)
        } else {
            None
        };
        if let Some(material) = light {
            let r = (skin.half_m.min_element() * 0.45).clamp(0.03, 0.12);
            out.push(DynamicBox::new(
                c + DVec3::new(0.0, f64::from(skin.half_m.y + r), 0.0),
                Vec3::splat(r),
                Quat::IDENTITY,
                material,
                box_id.wrapping_add(1),
            ));
        }
    }
    let mut beam = |a: DVec3, b: DVec3, half: f32, material: MaterialId, id: u32| {
        let d = b - a;
        let len = d.length();
        if len < 1e-6 {
            return;
        }
        out.push(DynamicBox::new(
            (a + b) * 0.5,
            Vec3::new(len as f32 * 0.5, half, half),
            Quat::from_rotation_arc(Vec3::X, (d / len).as_vec3()),
            material,
            id,
        ));
    };
    for (i, &(a, b)) in snap.pipes.iter().enumerate() {
        let (Some((ma, sa)), Some((mb, sb))) = (find(a), find(b)) else {
            continue;
        };
        // Pipes run at a height every machine has: the lower of 0.25 m and the box centres.
        let y = f64::from(0.25_f32.min(sa.half_m.y).min(sb.half_m.y));
        let (mut ca, mut cb) = (centre(ma, sa), centre(mb, sb));
        ca.y = ma.pos_voxel.0.y as f64 * f64::from(VOXEL_SIZE_M) + y;
        cb.y = mb.pos_voxel.0.y as f64 * f64::from(VOXEL_SIZE_M) + y;
        beam(
            ca,
            cb,
            PIPE_HALF_M,
            palette.pipe,
            BEAM_ID_BASE.wrapping_add(i as u32),
        );
    }
    for (i, &(a, b)) in snap.power_pairs.iter().enumerate() {
        let (Some((ma, sa)), Some((mb, sb))) = (find(a), find(b)) else {
            continue;
        };
        // Wires run over the tops of the machines.
        let (mut ca, mut cb) = (centre(ma, sa), centre(mb, sb));
        ca.y += f64::from(sa.half_m.y) + 0.04;
        cb.y += f64::from(sb.half_m.y) + 0.04;
        beam(
            ca,
            cb,
            WIRE_HALF_M,
            palette.wire,
            BEAM_ID_BASE.wrapping_add(0x1_0000 + i as u32),
        );
    }
}

/// Slab ray-AABB intersection in `[0, max_m]`, returning the nearest entry distance.
pub(crate) fn ray_aabb(o: DVec3, d: DVec3, min: DVec3, max: DVec3, max_m: f64) -> Option<f64> {
    let mut tmin = 0.0f64;
    let mut tmax = max_m;
    for axis in 0..3 {
        let dir = d[axis];
        if dir.abs() < 1.0e-12 {
            if o[axis] < min[axis] || o[axis] > max[axis] {
                return None;
            }
        } else {
            let inv = 1.0 / dir;
            let (mut t0, mut t1) = ((min[axis] - o[axis]) * inv, (max[axis] - o[axis]) * inv);
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmax < tmin {
                return None;
            }
        }
    }
    Some(tmin)
}

/// A flat stone world whose industry ticks, for the tests of the machine modules.
#[cfg(test)]
pub mod rig {
    use super::*;
    use cw_voxel::VoxelBounds;

    /// The world, its simulation and the tool.
    pub struct Rig {
        /// Ground at y = 0 for 3.2 m around the origin.
        pub world: VoxelWorld,
        /// The materials.
        pub materials: Arc<MaterialRegistry>,
        /// The tool under test.
        pub tool: IndustryTool,
        sim: cw_sim::Sim,
    }

    impl Rig {
        /// A rig with the machines saved in `dir`, its fires at the pace of the game.
        pub fn new(dir: Option<&Path>) -> Self {
            let materials = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
            let site = Site {
                dir,
                game_time_factor: 36.0,
            };
            let made = create(&[], &materials, site).expect("create");
            let (industry, tool) = made.expect("on by default");
            let mut sim = cw_sim::Sim::new(3);
            sim.add_subsystem(Box::new(industry), 1);
            let mut world = VoxelWorld::new(VoxelBounds::new(
                VoxelPos::new(-64, -32, -64),
                VoxelPos::new(64, 64, 64),
            ));
            for (x, y, z) in
                (-2..2).flat_map(|x| (-1..2).flat_map(move |y| (-2..2).map(move |z| (x, y, z))))
            {
                world.mark_loaded_air(cw_core::coords::ChunkPos::new(x, y, z));
            }
            let stone = cw_sim_industry::refractory_insulator(&materials).expect("stone");
            for x in -32..32 {
                for z in -32..32 {
                    world.set(VoxelPos::new(x, -1, z), Voxel::from_material(stone));
                }
            }
            Self {
                world,
                materials,
                tool,
                sim,
            }
        }

        /// Runs `n` ticks; the books must close after them.
        pub fn run(&mut self, n: usize) -> Arc<IndustrySnapshot> {
            for _ in 0..n {
                self.sim.tick(&mut self.world, &self.materials);
            }
            let snap = self.tool.handle.snapshot();
            assert!(snap.ledger_ok, "{:?}", snap.violations);
            snap
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn machines_glow_above_800_k_scaled_by_temperature() {
        let at = [1.0, 2.0, 3.0];
        assert!(machine_glow(at, 650.0).is_none());
        assert!(machine_glow(at, GLOW_FROM_K).is_none());
        assert!(machine_glow(at, f32::NAN).is_none());
        let warm = machine_glow(at, 900.0).expect("glows");
        let bloomery = machine_glow(at, 1326.0).expect("glows");
        assert!(bloomery.intensity > warm.intensity && bloomery.radius_m > warm.radius_m);
        // Hotter is yellower: more green relative to red.
        assert!(bloomery.color[1] > warm.color[1]);
        assert_eq!(bloomery.position_m, at);
    }

    const NOWHERE: Site<'_> = Site {
        dir: None,
        game_time_factor: 1.0,
    };

    fn tool() -> (Industry, IndustryTool) {
        let materials = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
        create(&[], &materials, NOWHERE)
            .expect("create")
            .expect("on by default")
    }

    fn kiln_pos() -> VoxelPos {
        VoxelPos::new(100, 50, 100)
    }

    /// Runs a few ticks so the queued placements show in the snapshot.
    fn settle(industry: Industry) {
        use cw_core::coords::ChunkPos;
        let materials = MaterialRegistry::load_bundled().expect("materials");
        let mut sim = cw_sim::Sim::new(3);
        sim.add_subsystem(Box::new(industry), 1);
        let mut world = VoxelWorld::new(cw_voxel::VoxelBounds::new(
            VoxelPos::new(-64, -64, -64),
            VoxelPos::new(512, 512, 512),
        ));
        world.mark_loaded_air(ChunkPos::new(0, 0, 0));
        for _ in 0..3 {
            sim.tick(&mut world, &materials);
        }
    }

    #[test]
    fn pick_hits_a_placed_machine_and_misses_off_axis_or_far() {
        let (industry, tool) = tool();
        let id = tool
            .place_built("kiln", kiln_pos(), Vec::new())
            .expect("place");
        settle(industry);
        let c = DVec3::new(100.0, 50.0, 100.0) * f64::from(VOXEL_SIZE_M) + DVec3::splat(0.1);
        let eye = c - DVec3::new(0.0, 0.0, 3.0);
        let (hit, t) = tool.pick(eye, DVec3::Z, MACHINE_REACH_M).expect("hit");
        assert_eq!(hit, id);
        assert!(t > 0.0 && t < MACHINE_REACH_M);
        let high = eye + DVec3::new(0.0, 20.0, 0.0);
        assert!(tool.pick(high, DVec3::Z, MACHINE_REACH_M).is_none());
        let far = eye - DVec3::new(0.0, 0.0, 10.0);
        assert!(tool.pick(far, DVec3::Z, MACHINE_REACH_M).is_none());
    }

    #[test]
    fn survival_placement_opens_the_vent_of_a_kiln_but_not_a_boiler() {
        let (industry, tool) = tool();
        let kiln = tool
            .place_built("kiln", kiln_pos(), Vec::new())
            .expect("kiln");
        let boiler = tool
            .place_built("boiler", VoxelPos::new(200, 50, 200), Vec::new())
            .expect("boiler");
        assert!(tool.place_built("nope", kiln_pos(), Vec::new()).is_err());
        settle(industry);
        let snap = tool.handle.snapshot();
        assert!(snap.machine(kiln).expect("kiln").vent_open);
        assert!(!snap.machine(boiler).expect("boiler").vent_open);
    }

    #[test]
    fn a_world_keeps_its_machines_and_a_broken_save_is_left_alone() {
        let dir = std::env::temp_dir().join(format!("cw_machines_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join(SAVE_FILE);
        let mut r = rig::Rig::new(Some(&dir));
        let place = |r: &rig::Rig, name: &str, x: i32| {
            let id = r
                .tool
                .place_built(name, VoxelPos::new(x, 0, 0), vec![(MaterialId(1), 7)]);
            id.expect("place")
        };
        let bloomery = place(&r, "bloomery_furnace", 0);
        let boiler = place(&r, "boiler", 10);
        let turbine = place(&r, "steam_turbine", 20);
        let tank = place(&r, "pressure_tank", 30);
        let h = r.tool.handle.clone();
        for id in [bloomery, boiler] {
            let charge = h.plan_charge(id, &|_| 100_000_000, None);
            assert!(!charge.is_empty() && h.charge(id, &charge));
        }
        h.set_vent(boiler, true);
        h.load_gas(tank, h.gas_index("H2").expect("gas"), 5_000);
        h.connect_power(turbine, tank);
        let before = r.run(40);
        r.tool.save();
        let mut again = rig::Rig::new(Some(&dir));
        assert_eq!(again.tool.handle.to_save(), h.to_save());
        let after = again.run(1);
        r.run(1);
        assert_eq!(after.pipes, before.pipes);
        assert_eq!(after.pipes, vec![(boiler, turbine)]);
        assert_eq!(after.power_pairs, vec![(turbine, tank)]);
        for m in &before.machines {
            let n = after.machine(m.id).expect("saved");
            assert_eq!(
                (&n.def_name, n.pos_voxel, n.vent_open, n.lit),
                (&m.def_name, m.pos_voxel, m.vent_open, m.lit)
            );
        }
        assert!(after.machine(bloomery).expect("bloomery").temp_k > 300.0);
        // Both go on alike.
        assert_eq!(again.tool.handle.to_save(), h.to_save());
        // A save that cannot be read is neither used nor overwritten.
        std::fs::write(&path, "(version: 1, machines: [oops").expect("write");
        let mut broken = rig::Rig::new(Some(&dir));
        assert!(broken.run(1).machines.is_empty());
        broken.tool.save();
        let text = std::fs::read_to_string(&path).expect("read");
        assert!(text.ends_with("oops"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn industry_off_creates_nothing() {
        let materials = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
        let off = vec![(OFF_KEY.to_owned(), 1.0)];
        assert!(create(&off, &materials, NOWHERE).expect("create").is_none());
    }

    #[test]
    fn nearest_material_is_a_solid_close_in_colour() {
        let materials = MaterialRegistry::load_bundled().expect("materials");
        let id = nearest_material(&materials, (150, 98, 70));
        assert_ne!(id, MaterialId::AIR);
        assert_eq!(materials.get(id).expect("material").phase, Phase::Solid);
    }

    #[test]
    fn the_testbench_runs_and_draws_machines_and_pipes() {
        use cw_core::coords::ChunkPos;
        use cw_sim::Sim;
        use cw_voxel::VoxelBounds;
        let materials = MaterialRegistry::load_bundled().expect("materials");
        let (industry, mut tool) = tool();
        tool.build_lab_testbench(LAB_PAD, 100).expect("bench");
        let mut sim = Sim::new(3);
        sim.add_subsystem(Box::new(industry), 1);
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(-64, -64, -64),
            VoxelPos::new(512, 512, 512),
        ));
        world.mark_loaded_air(ChunkPos::new(0, 0, 0));
        for _ in 0..10 {
            sim.tick(&mut world, &materials);
        }
        let mut boxes = Vec::new();
        tool.append_boxes(false, &mut boxes);
        let snap = tool.handle.snapshot();
        assert_eq!(snap.machines.len(), 6);
        assert_eq!(snap.pipes.len(), 4);
        // 6 bodies, 4 pipes, 1 wire and at least the glowing furnace and boiler.
        assert!(boxes.len() > 6 + 4 + 1, "{} boxes", boxes.len());
        assert!(snap.ledger_ok, "{:?}", snap.violations);
    }

    #[test]
    fn a_ruptured_tank_is_drawn_burst() {
        use cw_core::coords::ChunkPos;
        use cw_sim::Sim;
        use cw_voxel::VoxelBounds;
        let materials = MaterialRegistry::load_bundled().expect("materials");
        let (industry, mut tool) = tool();
        tool.build_lab_testbench(LAB_PAD, 100).expect("bench");
        let mut sim = Sim::new(3);
        sim.add_subsystem(Box::new(industry), 1);
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(-64, -64, -64),
            VoxelPos::new(512, 512, 512),
        ));
        world.mark_loaded_air(ChunkPos::new(0, 0, 0));
        sim.tick(&mut world, &materials);
        tool.test_overpressure();
        for _ in 0..5 {
            sim.tick(&mut world, &materials);
        }
        let snap = tool.handle.snapshot();
        assert_eq!(snap.ruptures.len(), 1, "{:?}", snap.ruptures);
        let mut boxes = Vec::new();
        tool.append_boxes(false, &mut boxes);
        assert!(
            boxes
                .iter()
                .any(|b| b.material == tool.palette.burst && b.rotation != Quat::IDENTITY)
        );
    }

    #[test]
    fn reload_keeps_the_machines_and_accepts_unchanged_data() {
        let (_industry, mut tool) = tool();
        tool.reload().expect("same data reloads");
        assert!(tool.reload_error.is_none());
    }
}
