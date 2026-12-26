//! The player in the app: wiring of `cw_game::Player` to the keyboard, the camera, the
//! simulation tick and the save directory (M6 task A).
//!
//! Input is sampled once per frame and applied at the next tick, so the same inputs give the
//! same world. The tick runs after the simulation's subsystems (see
//! `SimHost::advance`), the camera sits at the interpolated eye in survival mode, and in fly
//! mode the body just follows the camera so that a save or a switch starts from where it is.

use crate::app::Options;
use crate::audio::{Cue, Step, Surface};
use crate::camera::FlyCamera;
use crate::camera_smoother::{CameraSmoother, EyeTick, Stride, eye_at};
use crate::machine_bodies::MachineBodies;
use crate::micro_sculpt::{Mass, SculptHands};
use anyhow::{Context, Result};
use cw_audio::SfxKind;
use cw_core::coords::VoxelPos;
use cw_core::glam::DVec3;
use cw_core::ids::MaterialId;
use cw_core::time::TICK_DT_S;
use cw_data::{
    GasRegistry, MaterialRegistry, MaterialRole, PlayerData, ReactionRegistry, RecipesData,
    ToolsData,
};
use cw_game::{
    ActionEnv, DigBlock, DigStatus, DrinkStatus, EatError, HeatSource, InjuryCause, InteractEnv,
    InventoryError, LiveEnv, Mode, NeedsParams, PlaceBlock, Player, PlayerAction, PlayerEvent,
    PlayerInput, PlayerSave, PlayerScript, ScriptAction, Stash, SurfaceWater, ToolItem, Weather,
};
use cw_physics::{BodyObstacle, MaterialClasses};
use cw_sim::{AirPort, CouplingPort, SimEvent, SoilMoisture};
use cw_sim_structural::{ReportQueue, StructuralReport, StructuralView};
use cw_voxel::{BURNING_STATE_BIT, UnloadedPolicy, Voxel, VoxelWorld};
use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use winit::keyboard::KeyCode;

/// Key that switches between survival and fly mode.
pub const TOGGLE_KEY: KeyCode = KeyCode::KeyV;
/// Key that picks up the body under the crosshair whole (a log, a loose rock; ADR 0009).
pub const LIFT_KEY: KeyCode = KeyCode::KeyG;
/// Key that roasts food at the fire under the crosshair.
pub const ROAST_KEY: KeyCode = KeyCode::KeyC;
/// How far away a fire can be to roast at it, m: as far as a machine can be tended.
const ROAST_REACH_M: f32 = crate::machine_build::REACH_M as f32;
/// Materials on the number keys.
const PLACE_SLOTS: usize = 9;
/// How long a notice stays, ticks.
const NOTICE_TICKS: u64 = 80;
/// Ticks between looks for water along the aim.
const LOOK_EVERY_TICKS: u64 = 4;
/// Height above the ground of a new player at the spawn point, in metres (the body settles).
const SPAWN_CLEARANCE_M: f64 = 1.0;
/// Frames between saves of the player file while playing (a save is a small file).
const SAVE_EVERY_FRAMES: u32 = 600;
/// Initial view of a new survival player, yaw and pitch in degrees.
const SPAWN_VIEW_DEG: (f32, f32) = (30.0, -12.0);
/// Eye positions kept from the last ticks for the camera (`SimHost::display_tick` lies up to
/// two ticks behind the newest state).
const EYE_HISTORY: usize = 4;
/// Ticks between the audible strokes of a dig in progress, and at least between any two.
const STROKE_TICKS: u64 = 9;
const MIN_STROKE_TICKS: u64 = 4;
/// Loudness of a stroke that has not taken anything away yet.
const STROKE_GAIN: f32 = 0.6;
/// A body that comes loose is a falling tree if it is at least this high, voxels, and this share
/// of it is wood and leaves.
const TREE_HEIGHT_VOXELS: i32 = 15;
const TREE_SHARE: f32 = 0.7;
/// A loose item this far under the surface still sticks out of the water, m.
const WADING_M: f32 = 0.1;
/// Bodies within this distance of the player (metres, to the bounding sphere) are handed to the
/// character controller as obstacles.
const NEAR_BODIES_M: f64 = 5.0;

/// The weather in the open at a place, world metres.
type WeatherAt = Box<dyn Fn(f64, f64) -> Weather + Send>;

/// The player and everything the app needs to drive it.
pub struct PlayerTool {
    player: Player,
    classes: MaterialClasses,
    registry: Arc<MaterialRegistry>,
    tools: ToolsData,
    recipes: RecipesData,
    /// Lights the fuel around a voxel through the fire's ignition request (the fire starter);
    /// none without an atmosphere.
    ignite: Option<Box<dyn Fn([i32; 3]) + Send>>,
    input: PlayerInput,
    /// Save directory (`None` for the test scene, which has no player file).
    dir: Option<PathBuf>,
    frames_since_save: u32,
    /// `--player-script`: the inputs by tick, and the number of ticks run with the world loaded.
    script: Option<(PlayerScript, u64)>,
    /// The script tick whose actions were carried out last (a frozen body repeats its tick).
    actions_done: Option<u64>,
    /// `shot`, `mark` and `end` of the script, for the demo harness.
    notes: Vec<DemoNote>,
    /// The script waits (a demo starts it when the world is ready).
    script_hold: bool,
    /// The eye after the last few survival ticks, by the tick number of the state (oldest
    /// first); emptied by a mode switch.
    eye_history: VecDeque<EyeTick>,
    /// Steps, stride and sprint of the drawn view, and how far its eye is from the body's.
    smoother: CameraSmoother,
    view_offset_m: DVec3,
    footsteps: u64,
    /// The step of the last frame, and what else there is to hear, until the app plays them.
    step: Option<Step>,
    cues: Vec<Cue>,
    /// Tick of the last audible stroke.
    stroke_tick: u64,
    sprint_fov_kick_deg: f32,
    /// Number of the last tick.
    now_tick: u64,
    /// A message and the tick it goes away.
    notice: Option<(String, u64)>,
    /// What the hands can do to the thing under the crosshair.
    hand_prompt: Option<String>,
    water_ahead: bool,
    /// The raw food the player could roast at the fire under the crosshair.
    roastable: Option<MaterialId>,
    /// The physics world of the structural subsystem, through its view: the bodies near the
    /// player in, the player's capsule out and the hits on it back (see [`PlayerTool::tick`]).
    structural: Option<StructuralView>,
    /// The placed machines, solid to the walking player.
    machines: Option<MachineBodies>,
    /// This player's own queue of the structural reports (body digs and lifts to credit).
    reports: Option<ReportQueue>,
    /// Axe strokes into bodies and lifts in flight (ADR 0009).
    felling: cw_game::Felling,
    /// The lift key went down since the last tick, and whether it was down at the last sample.
    lift_pressed: bool,
    lift_down: bool,
    /// Scratch for the bodies near the player.
    bodies: Vec<BodyObstacle>,
    /// The atmosphere's port: the air at the head in, breath and body heat out.
    air: AirPort,
    /// The hydro's coupling port (the player's lane) and its surface field, when there is a
    /// hydro: drinking, urine and floating in the hydro window.
    hydro: Option<CouplingPort>,
    moisture: Option<Arc<dyn SoilMoisture>>,
    /// Density of the water the player floats in, kg/m3.
    water_density_kg_m3: f32,
    /// Injury data of the player (the fall).
    injury: cw_data::InjuryData,
    /// Wind and rain where the player is (none: a calm dry day).
    weather: Option<WeatherAt>,
    /// Scratch for the hot machines near the player.
    fires: Vec<HeatSource>,
}

impl PlayerTool {
    /// Starts the player of a world and returns the camera it implies.
    ///
    /// - A saved player (`player.ron`) gives position, velocity, mode and view, unless `--camera`
    ///   says where to be. Old worlds without the file start a new player at the spawn point.
    /// - `--survival` starts in survival mode; otherwise the saved mode, and fly mode (the
    ///   free camera of the earlier milestones) for a world without a player file.
    /// - `spawn_ground_m` is the deterministic spawn point of the world on the ground;
    ///   `fly_camera` is the free camera the app would start with.
    pub fn start(
        opts: &Options,
        registry: &Arc<MaterialRegistry>,
        spawn_ground_m: DVec3,
        fly_camera: FlyCamera,
        dir: Option<&Path>,
    ) -> Result<(Self, FlyCamera)> {
        let data = PlayerData::load_bundled().context("cannot load player.ron")?;
        let tools = ToolsData::load_bundled(registry).context("cannot load tools.ron")?;
        let recipes =
            RecipesData::load_bundled(registry, &tools).context("cannot load recipes.ron")?;
        let machine_defs =
            cw_data::MachineRegistry::load_bundled().context("cannot load machines.ron")?;
        recipes
            .validate_machines(&machine_defs)
            .map_err(anyhow::Error::msg)?;
        let script = opts
            .player_script
            .as_deref()
            .map(|path| {
                let text = std::fs::read_to_string(path)
                    .with_context(|| format!("cannot read {}", path.display()))?;
                PlayerScript::parse(&text).with_context(|| format!("{}", path.display()))
            })
            .transpose()?;
        let saved = dir.and_then(|d| match PlayerSave::read(d) {
            Ok(saved) => saved,
            Err(e) => {
                tracing::warn!("ignoring the player file: {e}");
                None
            }
        });
        let mode = if opts.survival {
            Mode::Survival
        } else {
            saved.as_ref().map_or(Mode::Fly, |s| s.mode)
        };
        let eye_height_m = f64::from(data.body.eye_height_m);
        let eye_offset = DVec3::new(0.0, eye_height_m, 0.0);
        let (player, camera) = match (opts.camera, saved.as_ref()) {
            (None, Some(s)) => {
                let player = if s.mode == mode {
                    Player::from_save(&data, s)
                } else {
                    Player::new(&data, DVec3::from_array(s.position_m), mode)
                };
                let camera = FlyCamera::new(player.eye_m(), s.yaw_deg, s.pitch_deg);
                (player, camera)
            }
            (None, None) if mode == Mode::Survival => {
                let feet = spawn_ground_m + DVec3::new(0.0, SPAWN_CLEARANCE_M, 0.0);
                let camera = FlyCamera::new(feet + eye_offset, SPAWN_VIEW_DEG.0, SPAWN_VIEW_DEG.1);
                (Player::new(&data, feet, mode), camera)
            }
            _ => {
                let player = Player::new(&data, fly_camera.position_m - eye_offset, mode);
                (player, fly_camera)
            }
        };
        tracing::info!(mode = ?player.mode(), feet = ?player.body().position_m, "player ready");
        let (player, camera) = match script.as_ref().and_then(PlayerScript::start_m) {
            Some(feet) => (
                Player::new(&data, feet, mode),
                FlyCamera::new(
                    feet + eye_offset,
                    camera.yaw.to_degrees(),
                    camera.pitch.to_degrees(),
                ),
            ),
            None => (player, camera),
        };
        // The inventory comes with the player file (not into a scripted run, which starts clean).
        let mut player = player;
        if script.is_none()
            && let Some(s) = saved.as_ref()
            && let Err(e) = player.restore_inventory(s, registry, &tools)
        {
            tracing::warn!("starting with an empty inventory: {e}");
        }
        if crate::sim_hydro::override_value(&opts.overrides, crate::hud_demo::DEMO_KEY)
            .is_some_and(|v| v > 0.5)
        {
            crate::hud_demo::grant(&mut player, registry, &tools);
        }
        // Needs and health: the data, the gas registry and the day length factor of the tools.
        let gases = GasRegistry::load_bundled().context("cannot load gases.ron")?;
        let reactions = ReactionRegistry::load_bundled(registry, &gases)
            .context("cannot load reactions.ron")?;
        let params = Arc::new(
            NeedsParams::new(
                &data,
                &gases,
                registry,
                &reactions,
                f64::from(tools.game_time_factor),
            )
            .context("cannot build the needs from player.ron")?,
        );
        let water_density_kg_m3 = registry
            .get(params.water_material)
            .map_or(1000.0, |m| m.density_kg_m3);
        let spawn = spawn_ground_m + DVec3::new(0.0, SPAWN_CLEARANCE_M, 0.0);
        player.enable_life(Arc::clone(&params), spawn);
        if script.is_none()
            && let Some(s) = saved.as_ref()
            && let Err(e) = player.restore_life(s, registry)
        {
            tracing::warn!("starting with new needs: {e}");
        }
        Ok((
            Self {
                player,
                classes: MaterialClasses::from_registry(registry),
                registry: Arc::clone(registry),
                tools,
                recipes,
                ignite: None,
                input: PlayerInput::default(),
                dir: dir.map(Path::to_path_buf),
                frames_since_save: 0,
                script: script.map(|s| (s, 0)),
                actions_done: None,
                notes: Vec::new(),
                script_hold: false,
                eye_history: VecDeque::with_capacity(EYE_HISTORY),
                smoother: CameraSmoother::default(),
                view_offset_m: DVec3::ZERO,
                footsteps: 0,
                step: None,
                cues: Vec::new(),
                stroke_tick: 0,
                sprint_fov_kick_deg: data.movement.sprint_fov_kick_deg,
                now_tick: 0,
                notice: None,
                hand_prompt: None,
                water_ahead: false,
                roastable: None,
                structural: None,
                machines: None,
                reports: None,
                felling: cw_game::Felling::new(),
                lift_pressed: false,
                lift_down: false,
                bodies: Vec::new(),
                air: AirPort::new(),
                hydro: None,
                moisture: None,
                water_density_kg_m3,
                injury: data.injury,
                weather: None,
                fires: Vec::new(),
            },
            camera,
        ))
    }

    /// Holds the script (it neither moves the body nor counts ticks) or lets it run.
    pub fn hold_script(&mut self, hold: bool) {
        self.script_hold = hold;
    }

    /// The `shot`, `mark` and `end` notes of the script since the last call.
    pub fn take_notes(&mut self) -> Vec<DemoNote> {
        std::mem::take(&mut self.notes)
    }

    /// The state of the player for the time series of a demo (see [`DemoSample`]).
    pub fn demo_sample(&self) -> DemoSample {
        let p = &self.player;
        let body = p.body();
        let mut sample = DemoSample {
            script_tick: self.script.as_ref().map_or(0, |(_, t)| *t),
            feet_m: body.position_m.to_array(),
            tool: p
                .active_tool()
                .and_then(|i| p.inventory().tools().get(i))
                .map_or_else(|| "hand".to_owned(), |t| t.tool.clone()),
            inventory_mg: p
                .inventory()
                .materials()
                .map(|(id, mg)| (self.material_name(id).to_owned(), mg))
                .collect(),
            tool_mg: p.inventory().tools().iter().map(ToolItem::mass_mg).sum(),
            total_mg: self
                .registry
                .iter()
                .map(|(id, m)| (m.name.clone(), p.inventory().total_material_mg(id)))
                .filter(|(_, mg)| *mg > 0)
                .collect(),
            craft: p.inventory().job().map(|j| j.recipe.clone()),
            dig: match p.dig_status() {
                DigStatus::Idle => "idle",
                DigStatus::Digging { .. } => "digging",
                DigStatus::Blocked(DigBlock::NothingThere) => "nothing_in_reach",
                DigStatus::Blocked(DigBlock::NotLoaded) => "not_loaded",
                DigStatus::Blocked(DigBlock::NotDiggable(_)) => "not_diggable",
                DigStatus::Blocked(DigBlock::TooHard { .. }) => "too_hard",
            },
            ..DemoSample::default()
        };
        if let Some(life) = p.life() {
            let (n, params) = (life.needs(), life.params());
            let air = params.sense(self.air.view().as_ref().filter(|_| self.air.connected()));
            sample.alive_life = true;
            sample.health_hp = life.health_hp();
            sample.deaths = life.deaths();
            sample.o2_store_l = n.o2_store_umol as f64 * 22.414e-6;
            sample.core_k = n.core_k;
            sample.w_per_kg = params.w_per_kg;
            sample.water_kg = life.water_total_w() as f64 / params.w_per_kg;
            sample.reserve_kg = n.water_w as f64 / params.w_per_kg;
            sample.bladder_kg = n.bladder_w as f64 / params.w_per_kg;
            sample.energy_mj = n.energy_store_j as f64 * 1.0e-6;
            sample.gut_g = n.gut_mg() as f64 * 1.0e-3;
            sample.head_o2_kpa = air.o2_pressure_pa * 1.0e-3;
            sample.head_temperature_k = air.temperature_k;
            if let Some(v) = self.air.view().filter(|_| self.air.connected()) {
                let total: f64 = v.umol.iter().map(|&u| f64::from(u)).sum();
                if total > 0.0 {
                    sample.head_o2_pct = 100.0 * f64::from(v.umol[params.slot_o2]) / total;
                    sample.head_co2_pct = 100.0 * f64::from(v.umol[params.slot_co2]) / total;
                }
            }
            sample.totals = Some(n.totals);
            sample.stash_mg = life
                .stashes()
                .iter()
                .filter(|s| !s.waste)
                .map(Stash::mass_mg)
                .sum();
            sample.waste_mg = life
                .stashes()
                .iter()
                .filter(|s| s.waste)
                .map(Stash::mass_mg)
                .sum();
            sample.damage_hp_per_s = life.recent_damage_hp().iter().sum();
        }
        sample
    }

    /// The hands on bodies (ADR 0009): credits the structural reports of this player's earlier
    /// strokes and lifts, then, when a body is nearer than the voxels under the crosshair,
    /// chops it while the dig button is held (the world dig is suppressed) and lifts it on the
    /// lift key. Returns the events for the simulation.
    fn bodies_tick(
        &mut self,
        world: &VoxelWorld,
        unloaded: UnloadedPolicy,
        input: &mut PlayerInput,
    ) -> Vec<SimEvent> {
        let lift = std::mem::take(&mut self.lift_pressed);
        self.hand_prompt = self.water_ahead.then(|| "[E] Drink".to_owned());
        let mut notice = None;
        let mut struck = None;
        let Some(view) = self.structural.as_ref() else {
            return Vec::new();
        };
        let registry = &*self.registry;
        if let Some(reports) = &self.reports {
            for r in reports.take() {
                match r {
                    StructuralReport::Detached {
                        body, source_cells, ..
                    } => {
                        let (lo, hi) = (source_cells.min.0, source_cells.max.0);
                        if hi.y - lo.y >= TREE_HEIGHT_VOXELS
                            && is_tree(&view.body_materials(body), registry)
                        {
                            let foot = (lo + hi).as_dvec3() * 0.5;
                            let at_m = foot.with_y(f64::from(lo.y))
                                * f64::from(cw_core::consts::VOXEL_SIZE_M);
                            self.cues.push(Cue::at(SfxKind::TreeFall, at_m));
                        }
                    }
                    StructuralReport::Dug {
                        request, removed, ..
                    } => {
                        if let Err(e) = self.felling.on_dug(
                            request,
                            &removed,
                            self.player.inventory_mut(),
                            registry,
                        ) {
                            tracing::warn!(%e, "chips of a body stroke not credited");
                        }
                    }
                    StructuralReport::Taken {
                        request, voxels, ..
                    } => {
                        let log = self.felling.on_taken(
                            request,
                            voxels.as_deref(),
                            self.player.inventory_mut(),
                            registry,
                        );
                        if let Some(log) = log {
                            tracing::info!(
                                voxels = log.voxels,
                                mass_kg = log.mass_mg() as f64 / 1.0e6,
                                "picked up a log"
                            );
                            notice = Some(format!(
                                "Carrying a log of {:.1} kg",
                                log.mass_mg() as f64 / 1.0e6
                            ));
                        }
                    }
                    _ => {}
                }
            }
        }
        if self.player.mode() != Mode::Survival {
            self.felling.reset();
            return Vec::new();
        }
        let tool = self.player.resolved_tool(registry, &self.tools);
        let aim = cw_game::Aim::from_view(self.player.eye_m(), input.yaw_rad, input.pitch_rad);
        let voxel_m = cw_game::pick(world, registry, &aim, tool.reach_m, unloaded)
            .map_or(f32::MAX, |h| h.distance_m);
        let target = view
            .pick(aim.eye_m, aim.forward, tool.reach_m, 1.0)
            .filter(|p| p.distance_m < voxel_m)
            .and_then(|p| {
                Some(cw_game::BodyTarget {
                    body: p.body,
                    local_m: p.local_point_m,
                    material: view.material_at(p.body, p.local_point_m, p.local_dir)?,
                    mass_kg: view.body_mass_kg(p.body)?,
                })
            });
        let mut events = Vec::new();
        if target.is_some() && input.dig {
            input.dig = false;
        }
        match self
            .felling
            .chop_tick(registry, &tool, target.as_ref(), self.input.dig, TICK_DT_S)
        {
            Ok(Some(e)) => {
                events.push(e);
                if let Some(t) = &target {
                    struck = Some(t.material);
                    let work_j =
                        cw_game::Felling::stroke_work_j(registry, &self.tools, &tool, t.material);
                    self.player.wear_active_tool(work_j, &self.tools);
                }
            }
            Ok(None) => {}
            Err(block) => tracing::debug!(?block, "the tool does not cut this body"),
        }
        if let Some(t) = &target
            && t.mass_kg <= self.player.carry().max_carry_kg
        {
            self.hand_prompt = Some(format!("[G] Pick up  ({:.0} kg)", t.mass_kg));
        }
        if lift && let Some(t) = &target {
            match self.felling.lift(self.player.carry(), t) {
                Ok(e) => events.push(e),
                Err(cw_game::LiftBlock::TooHeavy { mass_kg, max_kg }) => {
                    notice = Some(format!(
                        "Too heavy to lift: {mass_kg:.0} kg (at most {max_kg:.0} kg); cut it smaller"
                    ));
                }
            }
        }
        if let Some(material) = struck {
            self.stroke_sound(material, None, true);
        }
        if let Some(text) = notice {
            self.notify(text);
        }
        events
    }

    /// Lets a stroke on `material` sound (`done`: it took something away), not more often than an
    /// arm can swing.
    fn stroke_sound(&mut self, material: MaterialId, at_m: Option<DVec3>, done: bool) {
        let (every, gain) = if done {
            (MIN_STROKE_TICKS, 1.0)
        } else {
            (STROKE_TICKS, STROKE_GAIN)
        };
        if self.now_tick < self.stroke_tick + every {
            return;
        }
        if let Some(cue) = Cue::stroke(&self.registry, material) {
            self.stroke_tick = self.now_tick;
            self.cues.push(Cue { at_m, gain, ..cue });
        }
    }

    /// The voxel under the crosshair within reach of the tool in hand, and its material.
    fn aimed_voxel(
        &self,
        world: &VoxelWorld,
        unloaded: UnloadedPolicy,
    ) -> Option<(VoxelPos, MaterialId)> {
        let tool = self.player.resolved_tool(&self.registry, &self.tools);
        let eye_m = self.player.eye_m();
        let aim = cw_game::Aim::from_view(eye_m, self.input.yaw_rad, self.input.pitch_rad);
        let hit = cw_game::pick(world, &self.registry, &aim, tool.reach_m, unloaded)?;
        Some((hit.voxel, world.get(hit.voxel).material()))
    }

    /// The step of this frame and the cues since the last call.
    pub fn take_sounds(&mut self) -> (Option<Step>, Vec<Cue>) {
        (self.step.take(), std::mem::take(&mut self.cues))
    }

    /// Connects the player to the physics world of the structural subsystem: debris blocks,
    /// carries and hurts the player from now on.
    pub fn attach_structural(&mut self, view: StructuralView) {
        self.reports = Some(view.subscribe_reports());
        self.structural = Some(view);
    }

    /// Makes the placed machines solid: the player walks around them from now on.
    pub fn attach_machines(&mut self, machines: MachineBodies) {
        self.machines = Some(machines);
    }

    /// Exposes the player to a weather: `weather` gives it at a place (world metres x, z).
    pub fn attach_weather(&mut self, weather: impl Fn(f64, f64) -> Weather + Send + 'static) {
        self.weather = Some(Box::new(weather));
    }

    /// Connects the player to the atmosphere's air port (the one given to `Atmos::set_air_port`).
    pub fn attach_air(&mut self, port: AirPort) {
        self.air = port;
    }

    /// Connects the fire starter to the fire's ignition request: `ignite` lights the fuel around
    /// the voxel it is given (absolute voxel coordinates).
    pub fn attach_ignition(&mut self, ignite: impl Fn([i32; 3]) + Send + 'static) {
        self.ignite = Some(Box::new(ignite));
    }

    /// Connects the player to the hydro: its coupling port and its surface field.
    pub fn attach_hydro(&mut self, port: CouplingPort, moisture: Arc<dyn SoilMoisture>) {
        self.hydro = Some(port);
        self.moisture = Some(moisture);
    }

    /// Whether the player is in fly mode (the camera is free and the debug brush works).
    pub fn is_fly(&self) -> bool {
        self.player.mode() == Mode::Fly
    }

    /// The feet and the half width (m) of the walking body under the eye at `eye_m`, for the
    /// vegetation it pushes aside; `None` in fly mode.
    pub fn walking_feet(&self, eye_m: DVec3) -> Option<(DVec3, f32)> {
        if self.is_fly() {
            return None;
        }
        let p = self.player.params();
        Some((
            eye_m - self.view_offset_m - DVec3::new(0.0, p.eye_height_m, 0.0),
            p.half_width_m as f32,
        ))
    }

    /// How far the bare hand reaches, m.
    pub fn hand_reach_m(&self) -> f32 {
        self.tools.hand.reach_m
    }

    /// Samples the keys for the next tick: W/S/A/D walk, Shift sprints, or swims down in water,
    /// Space jumps or swims up. Nothing is pressed while the mouse is not grabbed.
    pub fn sample_input(
        &mut self,
        keys: &HashSet<KeyCode>,
        view: (f32, f32),
        buttons: (bool, bool),
        grabbed: bool,
    ) {
        let (yaw_rad, pitch_rad) = view;
        let (dig, place) = buttons;
        if self.script.is_some() {
            return;
        }
        let lift = grabbed && keys.contains(&LIFT_KEY);
        self.lift_pressed |= lift && !self.lift_down;
        self.lift_down = lift;
        let axis = |pos: &[KeyCode], neg: &[KeyCode]| {
            let held = |ks: &[KeyCode]| ks.iter().any(|k| keys.contains(k));
            f32::from(u8::from(held(pos))) - f32::from(u8::from(held(neg)))
        };
        let shift = keys.contains(&KeyCode::ShiftLeft) || keys.contains(&KeyCode::ShiftRight);
        self.input = if grabbed {
            PlayerInput {
                forward: axis(&[KeyCode::KeyW], &[KeyCode::KeyS]),
                right: axis(&[KeyCode::KeyD], &[KeyCode::KeyA]),
                yaw_rad,
                pitch_rad,
                dig,
                place,
                sprint: shift,
                drink: keys.contains(&KeyCode::KeyE),
                jump: keys.contains(&KeyCode::Space),
                swim_down: shift,
            }
        } else {
            PlayerInput {
                yaw_rad,
                pitch_rad,
                ..PlayerInput::default()
            }
        };
    }

    /// One simulation tick of the player (after the subsystems of the tick); `next_tick` is the
    /// tick number of the state it leaves.
    ///
    /// The structural subsystem has stepped the bodies just before (tick N). The controller
    /// moves against the bodies as they are now, then publishes the capsule at the pose it
    /// resolved, which the physics world puts into rapier in tick N + 1 (one tick late), and
    /// takes the hits of tick N's bodies on the capsule it had been given. Then the hands: dig
    /// and place with the world of the tick; the events of the edits are returned to be emitted
    /// for the next tick.
    pub fn tick(&mut self, world: &mut VoxelWorld, next_tick: u64) -> Vec<SimEvent> {
        let unloaded = if world.edits_need_loaded() {
            UnloadedPolicy::Hit
        } else {
            UnloadedPolicy::Air
        };
        let mut build_events: Vec<SimEvent> = Vec::new();
        self.now_tick = next_tick;
        if self.script_hold {
            self.input = PlayerInput::default();
        } else if let Some((script, tick)) = self.script.as_mut() {
            let (feet, eye) = (self.player.body().position_m, self.player.eye_m());
            self.input = script.input_for(*tick, feet, eye);
            if self.actions_done != Some(*tick) {
                self.actions_done = Some(*tick);
                for action in script.actions_at(*tick) {
                    run_script_action(
                        &mut self.player,
                        &self.registry,
                        action,
                        (world, unloaded, next_tick),
                        (&mut self.notes, &mut build_events),
                    );
                }
            }
        }
        let feet = self.player.body().position_m;
        self.bodies.clear();
        if let Some(view) = &self.structural {
            view.bodies_near(feet, NEAR_BODIES_M, &mut self.bodies);
            let hits = view.take_player_hits();
            self.player.apply_hits(&hits);
        }
        self.fires.clear();
        if let Some(machines) = &mut self.machines {
            machines.append_near(feet, NEAR_BODIES_M, &mut self.bodies);
            if let Some(life) = self.player.life() {
                let x = &life.params().data.exposure;
                let (reach_m, min_k) = (f64::from(x.fire_reach_m), f64::from(x.fire_min_k));
                let chest = 0.5 * (feet + self.player.eye_m());
                machines.append_heat(chest, reach_m, min_k, &mut self.fires);
            }
        }
        {
            let water = SurfaceWater::new(
                world,
                &self.classes,
                self.moisture.as_deref(),
                self.water_density_kg_m3,
            );
            self.player.tick(
                &self.input,
                world,
                &self.classes,
                &water,
                &self.bodies,
                TICK_DT_S as f32,
            );
        }
        let registry_arc = Arc::clone(&self.registry);
        let registry = &*registry_arc;
        // Needs, health, drinking and death, before the hands (a dead player digs nothing).
        let mut life_events = {
            let env = LiveEnv {
                registry,
                classes: &self.classes,
                unloaded,
                air: &self.air,
                hydro: self.hydro.as_ref(),
                moisture: self.moisture.as_deref(),
                injury: self.injury,
                weather: (self.weather.as_ref())
                    .map_or_else(Weather::default, |at| at(feet.x, feet.z)),
                heat_sources: &self.fires,
            };
            self.player.live(&self.input, world, &env, TICK_DT_S as f32)
        };
        // Eating and crafting: the actions asked for since the last tick, then the job.
        self.player.act(
            &ActionEnv {
                registry,
                tools: &self.tools,
                recipes: &self.recipes,
            },
            TICK_DT_S as f32,
        );
        self.look_for_water(world, unloaded);
        self.look_for_fire(world, unloaded);
        let mut input = self.input;
        let mut body_events = self.bodies_tick(world, unloaded, &mut input);
        let displace = |w: &VoxelWorld, cells: &[VoxelPos]| -> Option<Vec<(VoxelPos, Voxel)>> {
            cw_sim_structural::displace_liquid(w, registry, cells)
        };
        let env = InteractEnv {
            registry,
            tools: &self.tools,
            // In a streamed world the unloaded is unknown, not air: nothing is dug through it.
            unloaded,
            displace: Some(&displace),
        };
        let digging = input.dig && !self.is_fly();
        let aimed = digging.then(|| self.aimed_voxel(world, unloaded)).flatten();
        let mut edits = self.player.interact(&input, world, env, TICK_DT_S as f32);
        if let Some((voxel, material)) = aimed {
            let took = |e: &SimEvent| matches!(e, SimEvent::VoxelsRemoved { .. });
            let done = edits.iter().any(took);
            if done || matches!(self.player.dig_status(), DigStatus::Digging { .. }) {
                let at_m = voxel.center_world_m().as_dvec3();
                self.stroke_sound(material, Some(at_m), done);
            }
        }
        edits.append(&mut body_events);
        edits.append(&mut life_events);
        edits.append(&mut build_events);
        if let Some(view) = &self.structural {
            view.set_player_capsule(self.player.capsule());
        }
        if !self.script_hold
            && let Some((_, tick)) = self.script.as_mut()
            && !self.player.report().frozen
        {
            *tick += 1;
        }
        if self.player.mode() == Mode::Survival {
            if self.eye_history.len() == EYE_HISTORY {
                self.eye_history.pop_front();
            }
            let body = self.player.body();
            self.eye_history.push_back(EyeTick {
                tick: next_tick,
                eye_m: self.player.eye_m(),
                grounded: body.grounded,
                speed_m_s: f64::from(body.velocity_m_s.x.hypot(body.velocity_m_s.z)),
                sprinting: self.player.is_sprinting(),
            });
        } else {
            self.eye_history.clear();
        }
        for event in self.player.take_events() {
            match event {
                PlayerEvent::Landed {
                    impact_speed_m_s,
                    injurious,
                } => tracing::info!(impact_speed_m_s, injurious, "player landed"),
                PlayerEvent::Died {
                    hazard,
                    position_m,
                    voxels_dropped,
                    stash_mg,
                } => tracing::warn!(
                    cause = hazard.label(),
                    ?position_m,
                    voxels_dropped,
                    stash_mg,
                    "the player died"
                ),
                PlayerEvent::Respawned { position_m } => {
                    tracing::info!(?position_m, "the player starts a new life")
                }
                PlayerEvent::Ate { material, mass_mg } => tracing::info!(
                    food = self.material_name(material),
                    mass_g = mass_mg as f64 / 1.0e3,
                    "the player ate"
                ),
                PlayerEvent::Roasted(r) => {
                    let grams = |mg: u64| mg as f64 / 1.0e3;
                    let (raw, into) = (self.display_name(r.raw), self.display_name(r.into));
                    let text = format!(
                        "Roasted {:.0} g of {}: {:.0} g of {}",
                        grams(r.raw_mg),
                        raw.to_lowercase(),
                        grams(r.into_mg),
                        into.to_lowercase()
                    );
                    tracing::info!("{text}");
                    self.cues.push(Cue::hand(SfxKind::Sizzle));
                    self.notify(text);
                }
                PlayerEvent::CraftStarted { recipe } => {
                    tracing::info!(recipe = self.recipe_name(recipe), "crafting started")
                }
                PlayerEvent::Crafted { recipe } => {
                    tracing::info!(recipe = self.recipe_name(recipe), "crafted")
                }
                PlayerEvent::CraftCancelled { recipe } => {
                    tracing::info!(recipe = self.recipe_name(recipe), "crafting cancelled")
                }
                PlayerEvent::Ignite { voxel } => {
                    if let Some(ignite) = &self.ignite {
                        ignite(voxel);
                    }
                }
                PlayerEvent::ToolBroke { tool } => {
                    tracing::info!(tool, "a tool broke");
                    self.cues.push(Cue::hand(SfxKind::ToolBreak));
                    let next = self.player.active_tool();
                    let next = next.and_then(|i| self.player.inventory().tools().get(i));
                    let next = next.map_or("your hands", |t| self.tool_name(&t.tool));
                    self.notify(format!("{} broke, now using {next}", self.tool_name(&tool)));
                }
                PlayerEvent::Injured {
                    energy_j,
                    damage_fraction,
                    cause,
                } => match cause {
                    InjuryCause::Impact { body_mass_kg } => tracing::info!(
                        energy_j,
                        damage_fraction,
                        body_mass_kg,
                        "player hit by a body"
                    ),
                    InjuryCause::Crush { body_mass_kg } => tracing::info!(
                        energy_j,
                        damage_fraction,
                        body_mass_kg,
                        "player crushed by a body"
                    ),
                },
            }
        }
        edits
    }

    /// Once per frame: puts the camera at the eye at `display_tick` (see
    /// `SimHost::display_tick`) in survival mode, or lets the body follow the camera in fly
    /// mode. Saves the player file now and then.
    pub fn frame(&mut self, camera: &mut FlyCamera, display_tick: f64, follow_only: bool) {
        if self.is_fly() || follow_only {
            self.player.follow_camera(camera.position_m);
            self.smoother = CameraSmoother::default();
            self.view_offset_m = DVec3::ZERO;
        } else {
            let eye = eye_at(&self.eye_history, display_tick).unwrap_or_else(|| EyeTick {
                eye_m: self.player.eye_m(),
                ..EyeTick::default()
            });
            let time_s = display_tick * TICK_DT_S;
            camera.position_m = self.smoother.frame(&eye, camera.yaw, time_s);
            self.view_offset_m = camera.position_m - eye.eye_m;
            if self.smoother.stride().footstep_triggered {
                self.footsteps += 1;
                let report = self.player.report();
                self.step = report.ground_material.map(|material| Step {
                    material,
                    immersion: report.immersion,
                    feet_y_m: self.player.body().position_m.y,
                    sprinting: self.player.is_sprinting(),
                });
            }
            if self.script.is_some() {
                camera.yaw = self.input.yaw_rad;
                camera.pitch = self.input.pitch_rad;
            }
        }
        self.frames_since_save += 1;
        if self.frames_since_save >= SAVE_EVERY_FRAMES {
            self.save(camera);
        }
    }

    /// How much the sprint widens the vertical field of view now, in degrees.
    pub fn fov_kick_deg(&self) -> f32 {
        self.sprint_fov_kick_deg * self.smoother.sprint_share()
    }

    /// The stride of the walk at the last frame: its phase, and whether a foot came down.
    pub fn stride(&self) -> Stride {
        self.smoother.stride()
    }

    /// Switches between survival and fly mode.
    pub fn toggle(&mut self, camera: &FlyCamera) {
        self.player.toggle_mode(camera.position_m);
        self.eye_history.clear();
        tracing::info!(mode = ?self.player.mode(), "player mode");
        self.save(camera);
    }

    /// Writes the player file (persistent worlds only).
    pub fn save(&mut self, camera: &FlyCamera) {
        self.frames_since_save = 0;
        let Some(dir) = self.dir.as_deref() else {
            return;
        };
        let save = self.player.to_save(
            camera.yaw.to_degrees(),
            camera.pitch.to_degrees(),
            &self.registry,
        );
        if let Err(e) = save.write(dir) {
            tracing::error!("cannot save the player: {e}");
        }
    }

    /// Puts `mass_mg` of a material the player gathered into the inventory.
    pub fn receive(&mut self, material: cw_core::ids::MaterialId, mass_mg: u64) {
        if let Err(e) = self.player.inventory_mut().add(material, mass_mg) {
            tracing::error!(?material, mass_mg, "cannot take the harvest: {e}");
        }
    }

    /// Game seconds per second of hand work (`tools.ron`).
    pub fn game_time_factor(&self) -> f64 {
        f64::from(self.tools.game_time_factor)
    }

    /// Takes the tool in hand: hand, then the tools of the inventory in turn.
    pub fn cycle_tool(&mut self) {
        self.player.cycle_tool();
    }

    /// Selects the `slot`-th material of the inventory (in id order) for placing.
    pub fn select_slot(&mut self, slot: usize) {
        let id = self
            .player
            .inventory()
            .materials()
            .nth(slot)
            .map(|(id, _)| id);
        if id.is_some() {
            self.player.select_material(id);
        }
    }

    fn recipe_name(&self, index: usize) -> &str {
        self.recipes
            .recipes
            .get(index)
            .map_or("?", |r| r.display_name.as_str())
    }

    /// Roasts a portion of raw food at the fire under the crosshair (the C key), if there is one
    /// and food to roast.
    pub fn roast(&mut self) {
        if let Some(raw) = self.roastable {
            self.player.queue_action(PlayerAction::Roast(raw));
        }
    }

    /// What the fire under the crosshair is good for, for the prompt.
    pub fn roast_prompt(&self) -> Option<String> {
        let raw = self.roastable.filter(|_| !self.is_fly())?;
        Some(format!(
            "[C] Roast {}",
            self.display_name(raw).to_lowercase()
        ))
    }

    /// Now and then: whether there is a fire along the aim, and raw food for it.
    fn look_for_fire(&mut self, world: &VoxelWorld, unloaded: UnloadedPolicy) {
        if !self.now_tick.is_multiple_of(LOOK_EVERY_TICKS) {
            return;
        }
        let registry = &*self.registry;
        let raw = (self.player.inventory().materials())
            .map(|(id, _)| id)
            .find(|id| registry.get(*id).is_some_and(|m| m.roasts_to.is_some()));
        let life = self.player.life().filter(|_| !self.is_fly());
        let (Some(raw), Some(life)) = (raw, life) else {
            self.roastable = None;
            return;
        };
        let min_k = f64::from(life.params().data.exposure.fire_min_k);
        let aim = cw_game::Aim::from_view(
            self.player.eye_m(),
            self.input.yaw_rad,
            self.input.pitch_rad,
        );
        let hit = cw_game::pick(world, registry, &aim, ROAST_REACH_M, unloaded);
        let burns = |v: Voxel| v.state() & BURNING_STATE_BIT != 0;
        let mut at_fire = hit.as_ref().is_some_and(|h| burns(world.get(h.voxel)));
        let ground_m = f64::from(hit.map_or(ROAST_REACH_M, |h| h.distance_m));
        let dir = aim.forward.as_dvec3();
        let machine =
            (self.machines.as_mut()).and_then(|m| m.look_at(aim.eye_m, dir, ground_m, min_k));
        if let Some((_, hot)) = machine {
            at_fire = hot;
        }
        self.roastable = at_fire.then_some(raw);
    }

    /// Eats a bite of the most nourishing food of the inventory (the X key).
    pub fn eat_best_food(&mut self) {
        let params = self.player.life().map(cw_game::Life::params_arc);
        let Some(params) = params else {
            return;
        };
        let food = self
            .player
            .inventory()
            .materials()
            .map(|(id, _)| id)
            .filter(|id| params.foods.contains_key(id))
            .max_by(|a, b| {
                let j_kg = |id| self.registry.get(id).and_then(|m| m.food_energy_j_kg);
                let (a, b) = (j_kg(*a), j_kg(*b));
                a.unwrap_or(0.0).total_cmp(&b.unwrap_or(0.0))
            });
        if let Some(id) = food {
            self.player.queue_action(PlayerAction::Eat(id));
        }
    }

    /// Cancels the crafting job (the B key).
    pub fn cancel_craft(&mut self) {
        self.player.queue_action(PlayerAction::CancelCraft);
    }

    fn display_name(&self, id: MaterialId) -> &str {
        (self.registry.get(id)).map_or("?", |m| m.display_name.as_str())
    }

    /// The name shown for a tool item called `name`.
    fn tool_name<'a>(&'a self, name: &'a str) -> &'a str {
        (self.tools.tool(name)).map_or(name, |d| d.display_name.as_str())
    }

    fn material_name(&self, id: cw_core::ids::MaterialId) -> &str {
        self.registry.get(id).map_or("?", |m| m.name.as_str())
    }

    /// The HUD of the walking player: vitals, the tool in hand, the materials to place and what the
    /// hands do; with the `pack` open also the inventory, the crafting and the machine panels.
    pub fn hud(
        &mut self,
        ctx: &egui::Context,
        industry: Option<&mut crate::sim_industry::IndustryTool>,
        pack: bool,
    ) {
        if self.is_fly() {
            return;
        }
        self.player_hud(ctx);
        if !pack {
            return;
        }
        let mut actions: Vec<PlayerAction> = Vec::new();
        let mut place_machine = None;
        self.inventory_hud(ctx, &mut actions);
        self.crafting_hud(ctx, &mut actions, &mut place_machine);
        for a in actions {
            self.player.queue_action(a);
        }
        if let Some(idx) = place_machine {
            self.place_carried_machine(idx, industry.as_deref());
        }
        if let Some(ind) = industry {
            self.machine_hud(ctx, ind);
        }
    }

    fn player_hud(&self, ctx: &egui::Context) {
        let p = &self.player;
        let warnings = self.warnings();
        let vitals = p.life().map(|life| {
            let (n, params) = (life.needs(), life.params());
            let h = &params.data.heat;
            // Attention starts half way from the set point to where the body is harmed.
            let half_way = |harm_k: f32| 0.5 * (h.set_point_k + harm_k) - 273.15;
            cw_ui::PlayerVitals {
                health: (life.health_hp() / life.max_hp()) as f32,
                air: n.o2_fraction(params) as f32,
                water: n.water_fraction(params) as f32,
                energy: n.energy_fraction(params) as f32,
                sprinting: p.is_sprinting(),
                core_c: (n.core_k - 273.15) as f32,
                comfort_c: (half_way(h.hypothermia_k), half_way(h.hyperthermia_k)),
                sheltered: life.is_under_cover(),
                warmed: life.is_by_a_fire(),
                warnings: &warnings,
            }
        });
        let slots: Vec<_> = (p.inventory().materials().take(PLACE_SLOTS))
            .filter_map(|(id, mg)| {
                let m = self.registry.get(id)?;
                let (r, g, b) = m.color_srgb;
                Some(cw_ui::PlaceSlot {
                    name: &m.display_name,
                    color_srgb: [r, g, b],
                    mass_kg: mg as f64 / cw_game::MG_PER_KG,
                    selected: p.selected_material() == Some(id),
                })
            })
            .collect();
        let tool = p.resolved_tool(&self.registry, &self.tools);
        let in_hand = p.active_tool().and_then(|i| p.inventory().tools().get(i));
        let work = self.work_line();
        cw_ui::player_hud(
            ctx,
            &cw_ui::PlayerHudData {
                vitals,
                tool: cw_ui::HandTool {
                    name: in_hand.map_or("Hand", |t| self.tool_name(&t.tool)),
                    hardness_mohs: tool.hardness_mohs,
                    dig_rate_kg_s: tool.dig_rate_kg_s,
                    wear: tool.wear_fraction,
                },
                slots: &slots,
                work: work.as_ref().map(|(text, share)| (text.as_str(), *share)),
                notice: (self.notice.as_ref())
                    .filter(|(_, until)| self.now_tick < *until)
                    .map(|(text, _)| text.as_str()),
            },
        );
    }

    /// What hurts, and a load that slows the walk.
    fn warnings(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(life) = self.player.life() {
            for hazard in cw_game::Hazard::ALL {
                if life.recent_damage_hp()[hazard.index()] > 0.05 {
                    out.push(format!("Hurting: {}", hazard.label()));
                }
            }
        }
        let factor = self.player.carry_speed_factor();
        if factor < 1.0 {
            out.push(format!("Overloaded: {:.0}% speed", factor * 100.0));
        }
        out
    }

    /// The dig with its progress, why there is none, or how drinking goes.
    fn work_line(&self) -> Option<(String, Option<f32>)> {
        let p = &self.player;
        match p.dig_status() {
            DigStatus::Digging {
                progress,
                material,
                voxels,
                ..
            } => {
                let more = if voxels == 1 {
                    String::new()
                } else {
                    format!("  ({voxels} voxels)")
                };
                let text = format!("Digging {}{more}", self.display_name(material));
                return Some((text, Some(progress)));
            }
            DigStatus::Blocked(block) => return Some((self.block_text(block), None)),
            DigStatus::Idle => {}
        }
        if let Some(Err(why)) = p.last_place()
            && self.input.place
            && self.recent_place_failure(why)
        {
            return Some((place_text(why), None));
        }
        let drink = match p.life()?.drink_status() {
            DrinkStatus::Drinking => "Drinking",
            DrinkStatus::Full => "You cannot drink more",
            DrinkStatus::Idle | DrinkStatus::NoWater => return None,
        };
        Some((drink.to_owned(), None))
    }

    /// Shows `text` for a moment.
    fn notify(&mut self, text: String) {
        self.notice = Some((text, self.now_tick + NOTICE_TICKS));
    }

    /// What the hands can do to what the player looks at, for the prompt under the crosshair.
    pub fn hand_prompt(&self) -> Option<String> {
        self.hand_prompt.clone().filter(|_| !self.is_fly())
    }

    /// Whether walking hands reach `at_m` only through surface water, which they would drink.
    pub fn is_under_water(&self, at_m: [f32; 3]) -> bool {
        let voxel = |m: f32| (m / cw_core::consts::VOXEL_SIZE_M).floor() as i32;
        let surface = (self.moisture.as_deref())
            .and_then(|m| m.water_surface_at_voxel(voxel(at_m[0]), voxel(at_m[2])));
        !self.is_fly()
            && surface.is_some_and(|s| s * cw_core::consts::VOXEL_SIZE_M > at_m[1] + WADING_M)
    }

    /// Now and then: whether there is water to drink along the aim.
    fn look_for_water(&mut self, world: &VoxelWorld, unloaded: UnloadedPolicy) {
        if !self.now_tick.is_multiple_of(LOOK_EVERY_TICKS) {
            return;
        }
        let p = &self.player;
        self.water_ahead = p.mode() == Mode::Survival
            && !p.report().eye_submerged
            && p.life().is_some_and(|life| {
                let params = life.params();
                cw_game::find_drink_target(
                    world,
                    &self.registry,
                    &self.classes,
                    params.water_material,
                    self.moisture.as_deref(),
                    &cw_game::Aim::from_view(p.eye_m(), self.input.yaw_rad, self.input.pitch_rad),
                    params.data.water.drink_reach_m,
                    unloaded,
                )
                .is_some()
            });
    }

    /// The inventory (left, top): the materials with their masses, the tools and the body's books.
    fn inventory_hud(&self, ctx: &egui::Context, actions: &mut Vec<PlayerAction>) {
        let p = &self.player;
        let inv = p.inventory();
        let foods = p.life().map(cw_game::Life::params_arc);
        egui::Area::new(egui::Id::new("inventory_hud"))
            .anchor(egui::Align2::LEFT_TOP, egui::vec2(14.0, 14.0))
            .show(ctx, |ui| {
                cw_ui::dark_glass(ui).show(ui, |ui| {
                    cw_ui::section_header(ui, &format!("Inventory  {:.2} kg", inv.mass_kg()));
                    for (slot, (id, mg)) in inv.materials().enumerate() {
                        ui.horizontal(|ui| {
                            let text = format!(
                                "{}  {}  {:.2} kg",
                                slot + 1,
                                self.display_name(id),
                                mg as f64 / cw_game::MG_PER_KG
                            );
                            let mut text = egui::RichText::new(text);
                            if p.selected_material() == Some(id) {
                                text = text.strong();
                            }
                            ui.label(text);
                            if foods.as_ref().is_some_and(|f| f.foods.contains_key(&id))
                                && ui.small_button("Eat").clicked()
                            {
                                actions.push(PlayerAction::Eat(id));
                            }
                        });
                    }
                    for (i, t) in inv.tools().iter().enumerate() {
                        let head = t.head_material().map_or("?", |m| self.display_name(m));
                        let mut text = format!("{} (head: {head})", self.tool_name(&t.tool));
                        if let Some(left) = t.wear_fraction(&self.tools) {
                            text += &format!("  {:.0}%", (left * 100.0).ceil());
                        }
                        let mut text = egui::RichText::new(text);
                        if p.active_tool() == Some(i) {
                            text = text.strong();
                        }
                        ui.label(text);
                    }
                    if let Some(life) = p.life() {
                        ui.separator();
                        self.body_books(ui, life);
                    }
                });
            });
    }

    /// The gut, the air at the head and the stashes, in the inventory panel.
    fn body_books(&self, ui: &mut egui::Ui, life: &cw_game::Life) {
        let params = life.params();
        let air = params.sense(self.air.view().as_ref().filter(|_| self.air.connected()));
        ui.label(format!(
            "Gut {:.1} g of {:.0} g  (X eats the richest food)",
            life.needs().gut_mg() as f64 / 1.0e3,
            params.gut_capacity_mg as f64 / 1.0e3
        ));
        match self.player.last_eat() {
            Some(Err(EatError::GutFull)) => {
                ui.label("You cannot eat more");
            }
            Some(Err(EatError::NotFood)) => {
                ui.label("That is not food");
            }
            _ => {}
        }
        ui.label(format!(
            "Air here: O2 {:.1} kPa, {:.0} °C",
            air.o2_pressure_pa / 1000.0,
            air.temperature_k - 273.15,
        ));
        ui.label(format!(
            "Shelter {:.0} %, clothes {:.0} % wet",
            100.0 * life.shelter(),
            100.0 * life.needs().wetness(params)
        ));
        if !life.stashes().is_empty() {
            ui.label(format!(
                "{} stash(es) lie where you died",
                life.stashes().len()
            ));
        }
    }

    /// The crafting panel (right, bottom): the recipes the inventory can make now with their
    /// time and inputs and a button to start them; the job in progress with its progress and a
    /// cancel button. Buttons need the mouse (Tab); X eats and B cancels from the keyboard.
    fn crafting_hud(
        &self,
        ctx: &egui::Context,
        actions: &mut Vec<PlayerAction>,
        place_machine: &mut Option<usize>,
    ) {
        let p = &self.player;
        let inv = p.inventory();
        let factor = self.tools.game_time_factor;
        let describe = |r: &cw_data::RecipeDef| {
            r.inputs
                .iter()
                .map(|i| {
                    let what = match &i.what {
                        MaterialRole::Material(n) | MaterialRole::Tag(n) => n.as_str(),
                    };
                    format!("{:.2} kg {what}", i.mass_kg)
                })
                .collect::<Vec<_>>()
                .join(" + ")
        };
        egui::Area::new(egui::Id::new("crafting_hud"))
            .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-14.0, -14.0))
            .show(ctx, |ui| {
                cw_ui::dark_glass(ui).show(ui, |ui| {
                    ui.label("Crafting  (Tab closes, B cancels)");
                    if !inv.machines().is_empty() {
                        ui.separator();
                        ui.label("Carried machines");
                        for (i, item) in inv.machines().iter().enumerate() {
                            ui.horizontal(|ui| {
                                ui.label(format!(
                                    "{}  {:.1} kg",
                                    item.machine,
                                    item.mass_mg() as f64 * 1.0e-6
                                ));
                                if ui.button("Place").clicked() {
                                    *place_machine = Some(i);
                                }
                            });
                        }
                        ui.separator();
                    }
                    if let Some(job) = inv.job() {
                        let name = self
                            .recipes
                            .recipe(&job.recipe)
                            .map_or(job.recipe.as_str(), |r| r.display_name.as_str());
                        ui.label(format!(
                            "{name}  {:.0} s of {:.0} s",
                            job.elapsed_us as f64 * 1.0e-6,
                            job.total_us as f64 * 1.0e-6
                        ));
                        ui.add(egui::ProgressBar::new(job.progress()).desired_width(220.0));
                        if ui.button("Cancel (inputs come back)").clicked() {
                            actions.push(PlayerAction::CancelCraft);
                        }
                        return;
                    }
                    let can = cw_game::craftable(&self.recipes, inv, &self.registry);
                    if can.is_empty() {
                        ui.label("Nothing can be made from what you carry");
                    }
                    for &i in &can {
                        let r = &self.recipes.recipes[i];
                        ui.horizontal(|ui| {
                            if ui.button(&r.display_name).clicked() {
                                actions.push(PlayerAction::Craft(r.name.clone()));
                            }
                            ui.label(format!(
                                "{:.0} s: {}",
                                self.recipes.game_time_s(r, factor),
                                describe(r)
                            ));
                        });
                    }
                    let others = self.recipes.recipes.len() - can.len();
                    if others > 0 && !can.is_empty() {
                        ui.label(format!("{others} more need other materials"));
                    }
                    if let Some(e) = p.last_craft_error() {
                        ui.colored_label(egui::Color32::LIGHT_RED, e);
                    }
                });
            });
    }

    /// Places the carried machine `idx` 1.5 m in front of the player's feet on the floor. The
    /// item goes back to the inventory if there is no industry or the placement fails.
    fn place_carried_machine(
        &mut self,
        idx: usize,
        industry: Option<&crate::sim_industry::IndustryTool>,
    ) {
        let Some(item) = self.player.inventory_mut().take_machine(idx) else {
            return;
        };
        let placed = industry.is_some_and(|ind| {
            let feet = self.player.body().position_m;
            let (s, c) = f64::from(self.input.yaw_rad).sin_cos();
            let at = feet + DVec3::new(s, 0.0, c) * 1.5;
            let v = |m: f64| (m / f64::from(cw_core::consts::VOXEL_SIZE_M)).floor() as i32;
            let pos = VoxelPos::new(v(at.x), v(at.y), v(at.z));
            match ind.place_built(&item.machine, pos, item.parts.clone()) {
                Ok(_) => true,
                Err(e) => {
                    tracing::warn!("cannot place {}: {e}", item.machine);
                    false
                }
            }
        });
        if placed {
            self.cues.push(Cue::hand(SfxKind::MachinePlace));
        } else {
            self.player.inventory_mut().add_machine(item);
        }
    }

    /// The HUD of the machine under the crosshair, and the exact-mass moves it asks for.
    fn machine_hud(&mut self, ctx: &egui::Context, ind: &mut crate::sim_industry::IndustryTool) {
        use crate::sim_industry::MACHINE_REACH_M;
        let aim = cw_game::Aim::from_view(
            self.player.eye_m(),
            self.input.yaw_rad,
            self.input.pitch_rad,
        );
        let Some((id, _)) = ind.pick(aim.eye_m, aim.forward.as_dvec3(), MACHINE_REACH_M) else {
            return;
        };
        let loose: Vec<_> = self.player.inventory().materials().collect();
        let mut actions = Vec::new();
        ind.machine_hud(ctx, id, &loose, &mut actions);
        for a in actions {
            ind.apply_hud_action(a, self.player.inventory_mut());
        }
    }

    /// Whether to show why the last place attempt failed (only the ones the player can act on).
    fn recent_place_failure(&self, why: PlaceBlock) -> bool {
        matches!(
            why,
            PlaceBlock::NotEnough { .. } | PlaceBlock::InsideBody | PlaceBlock::NoRoomForLiquid
        )
    }

    fn block_text(&self, block: DigBlock) -> String {
        match block {
            DigBlock::NothingThere => "Nothing in reach".to_string(),
            DigBlock::NotLoaded => "Not loaded yet".to_string(),
            DigBlock::NotDiggable(m) => format!("{} cannot be dug", self.display_name(m)),
            DigBlock::TooHard {
                material,
                voxel_hardness,
                tool_hardness,
            } => format!(
                "{} is too hard: hardness {voxel_hardness:.1}, the tool has {tool_hardness:.1}",
                self.display_name(material)
            ),
        }
    }

    /// The player section of the debug window.
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        match self.player.mode() {
            Mode::Fly => {
                ui.label(format!(
                    "Mode: FLY (needs and damage suspended, debug brush on). {:?} switches to survival",
                    TOGGLE_KEY
                ));
                ui.collapsing("Give a tool (debug: makes mass from nothing)", |ui| {
                    let defs: Vec<_> = self
                        .tools
                        .tools
                        .iter()
                        .map(|d| (d.name.clone(), d.display_name.clone()))
                        .collect();
                    for (name, display) in defs {
                        if ui.button(display).clicked()
                            && let Some(def) = self.tools.tool(&name)
                            && let Some(item) = ToolItem::with_hardest_head(def, &self.registry)
                        {
                            self.player.inventory_mut().add_tool(item);
                        }
                    }
                });
            }
            Mode::Survival => {
                let p = &self.player;
                let b = p.body();
                let r = p.report();
                ui.label(format!(
                    "Mode: SURVIVAL ({:?} flies). feet {:.2}, {:.2}, {:.2} m  v {:.2}, {:.2}, {:.2} m/s",
                    TOGGLE_KEY,
                    b.position_m.x,
                    b.position_m.y,
                    b.position_m.z,
                    b.velocity_m_s.x,
                    b.velocity_m_s.y,
                    b.velocity_m_s.z
                ));
                ui.label(format!(
                    "  {}{}{}  immersed {:.0} %",
                    if r.frozen {
                        "WAITING FOR THE WORLD TO LOAD  "
                    } else if b.grounded {
                        "on the ground  "
                    } else {
                        "in the air  "
                    },
                    if r.swimming { "swimming  " } else { "" },
                    if r.eye_submerged {
                        "head under water"
                    } else {
                        ""
                    },
                    r.immersion * 100.0
                ));
                ui.label(format!(
                    "  {} footsteps, stride {:.2}{}",
                    self.footsteps,
                    self.stride().phase,
                    if p.is_sprinting() { ", sprinting" } else { "" }
                ));
            }
        }
    }
}

/// The player, shared between the frame (input, camera, debug window) and the simulation tick,
/// which may run on its own thread. Every method locks for its own duration only, and none
/// waits for the world while holding the lock.
#[derive(Clone)]
pub struct SharedPlayer(Arc<Mutex<PlayerTool>>);

impl SharedPlayer {
    /// Shares a player.
    pub fn new(tool: PlayerTool) -> Self {
        Self(Arc::new(Mutex::new(tool)))
    }

    fn tool(&self) -> MutexGuard<'_, PlayerTool> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// See [`PlayerTool::attach_structural`].
    pub fn attach_structural(&self, view: StructuralView) {
        self.tool().attach_structural(view);
    }

    /// See [`PlayerTool::attach_machines`].
    pub fn attach_machines(&self, machines: MachineBodies) {
        self.tool().attach_machines(machines);
    }

    /// See [`PlayerTool::attach_weather`].
    pub fn attach_weather(&self, weather: impl Fn(f64, f64) -> Weather + Send + 'static) {
        self.tool().attach_weather(weather);
    }

    /// See [`PlayerTool::attach_air`].
    pub fn attach_air(&self, port: AirPort) {
        self.tool().attach_air(port);
    }

    /// See [`PlayerTool::attach_hydro`].
    pub fn attach_hydro(&self, port: CouplingPort, moisture: Arc<dyn SoilMoisture>) {
        self.tool().attach_hydro(port, moisture);
    }

    /// See [`PlayerTool::is_fly`].
    pub fn is_fly(&self) -> bool {
        self.tool().is_fly()
    }

    /// See [`PlayerTool::walking_feet`].
    pub fn walking_feet(&self, eye_m: DVec3) -> Option<(DVec3, f32)> {
        self.tool().walking_feet(eye_m)
    }

    /// See [`PlayerTool::is_under_water`].
    pub fn is_under_water(&self, at_m: [f32; 3]) -> bool {
        self.tool().is_under_water(at_m)
    }

    /// See [`PlayerTool::hand_reach_m`].
    pub fn hand_reach_m(&self) -> f32 {
        self.tool().hand_reach_m()
    }

    /// See [`PlayerTool::receive`].
    pub fn receive(&self, material: cw_core::ids::MaterialId, mass_mg: u64) {
        self.tool().receive(material, mass_mg);
    }

    /// The player's hands for the sculpting workspace; `free`: sculpting costs nothing even in
    /// survival mode (the lab).
    pub fn sculpt_hands(&self, free: bool) -> PlayerHands<'_> {
        PlayerHands { player: self, free }
    }

    /// Game seconds per second of hand work (`tools.ron`).
    pub fn game_time_factor(&self) -> f64 {
        self.tool().game_time_factor()
    }

    /// Runs `f` with the player's hands at a machine: free in fly mode or when `free`, and
    /// reaching for `brush` first then.
    pub fn with_hands<R>(
        &self,
        free: bool,
        brush: MaterialId,
        f: impl FnOnce(&mut crate::machine_ops::Hands<'_>) -> R,
    ) -> R {
        let mut guard = self.tool();
        let tool = &mut *guard;
        let free = free || tool.is_fly();
        let selected = if free {
            Some(brush)
        } else {
            tool.player.selected_material()
        };
        f(&mut crate::machine_ops::Hands {
            free,
            selected,
            registry: &tool.registry,
            recipes: &tool.recipes,
            inventory: tool.player.inventory_mut(),
        })
    }

    /// See [`PlayerTool::sample_input`].
    pub fn sample_input(
        &self,
        keys: &HashSet<KeyCode>,
        view: (f32, f32),
        buttons: (bool, bool),
        grabbed: bool,
    ) {
        self.tool().sample_input(keys, view, buttons, grabbed);
    }

    /// See [`PlayerTool::cycle_tool`].
    pub fn cycle_tool(&self) {
        self.tool().cycle_tool();
    }

    /// See [`PlayerTool::eat_best_food`].
    pub fn eat_best_food(&self) {
        self.tool().eat_best_food();
    }

    /// See [`PlayerTool::cancel_craft`].
    pub fn cancel_craft(&self) {
        self.tool().cancel_craft();
    }

    /// See [`PlayerTool::attach_ignition`].
    pub fn attach_ignition(&self, ignite: impl Fn([i32; 3]) + Send + 'static) {
        self.tool().attach_ignition(ignite);
    }

    /// See [`PlayerTool::select_slot`].
    pub fn select_slot(&self, slot: usize) {
        self.tool().select_slot(slot);
    }

    /// See [`PlayerTool::hud`].
    pub fn hud(
        &self,
        ctx: &egui::Context,
        industry: Option<&mut crate::sim_industry::IndustryTool>,
        pack: bool,
    ) {
        self.tool().hud(ctx, industry, pack);
    }

    /// See [`PlayerTool::roast`].
    pub fn roast(&self) {
        self.tool().roast();
    }

    /// See [`PlayerTool::roast_prompt`].
    pub fn roast_prompt(&self) -> Option<String> {
        self.tool().roast_prompt()
    }

    /// See [`PlayerTool::hand_prompt`].
    pub fn hand_prompt(&self) -> Option<String> {
        self.tool().hand_prompt()
    }

    /// See [`PlayerTool::fov_kick_deg`].
    pub fn fov_kick_deg(&self) -> f32 {
        self.tool().fov_kick_deg()
    }

    /// See [`PlayerTool::frame`].
    pub fn frame(&self, camera: &mut FlyCamera, display_tick: f64, follow_only: bool) {
        self.tool().frame(camera, display_tick, follow_only);
    }

    /// See [`PlayerTool::toggle`].
    pub fn toggle(&self, camera: &FlyCamera) {
        self.tool().toggle(camera);
    }

    /// See [`PlayerTool::take_sounds`].
    pub fn take_sounds(&self) -> (Option<Step>, Vec<Cue>) {
        self.tool().take_sounds()
    }

    /// See [`PlayerTool::hold_script`].
    pub fn hold_script(&self, hold: bool) {
        self.tool().hold_script(hold);
    }

    /// See [`PlayerTool::take_notes`].
    pub fn take_notes(&self) -> Vec<DemoNote> {
        self.tool().take_notes()
    }

    /// See [`PlayerTool::demo_sample`].
    pub fn demo_sample(&self) -> DemoSample {
        self.tool().demo_sample()
    }

    /// See [`PlayerTool::save`].
    pub fn save(&self, camera: &FlyCamera) {
        self.tool().save(camera);
    }

    /// See [`PlayerTool::ui`].
    pub fn ui(&self, ui: &mut egui::Ui) {
        self.tool().ui(ui);
    }

    /// The hook that ticks the player after every simulation tick.
    pub fn after_tick(&self) -> crate::sim_host::AfterTick {
        let player = self.clone();
        Box::new(move |world: &mut VoxelWorld, next_tick: u64| player.tool().tick(world, next_tick))
    }
}

/// The player as the sculpting workspace sees them.
pub struct PlayerHands<'a> {
    player: &'a SharedPlayer,
    free: bool,
}

impl SculptHands for PlayerHands<'_> {
    fn is_free(&self) -> bool {
        self.free || self.player.is_fly()
    }

    fn exchange(&self, take: &[Mass], give: &[Mass]) -> Result<(), (MaterialId, InventoryError)> {
        let mut tool = self.player.tool();
        tool.player.inventory_mut().exchange(take, give)
    }

    fn wield(&self, tool: ToolItem, chips: &[Mass]) {
        for &(material, mass_mg) in chips {
            self.player.receive(material, mass_mg);
        }
        self.player.tool().player.wield(tool);
    }

    fn hand_reach_m(&self) -> f32 {
        self.player.hand_reach_m()
    }

    fn dig_time_factor(&self) -> f32 {
        self.player.tool().tools.game_time_factor
    }
}

/// Whether a body of these voxels per material is a tree: mostly wood and leaves, and some wood.
fn is_tree(voxels: &[(MaterialId, u32)], registry: &MaterialRegistry) -> bool {
    let of = |surface: Surface| -> u32 {
        let same = |id: &MaterialId| registry.get(*id).map(Surface::of) == Some(surface);
        let counts = voxels.iter().filter(|(id, _)| same(id));
        counts.map(|(_, n)| n).sum()
    };
    let all: u32 = voxels.iter().map(|(_, n)| n).sum();
    let wood = of(Surface::Wood);
    wood > 0 && (wood + of(Surface::Foliage)) as f32 >= TREE_SHARE * all as f32
}

/// What to tell the player when a place attempt failed.
fn place_text(why: PlaceBlock) -> String {
    match why {
        PlaceBlock::NotEnough { have_mg, need_mg } => format!(
            "Not enough to place: {:.2} kg of {:.2} kg for a voxel",
            have_mg as f64 / 1.0e6,
            need_mg as f64 / 1.0e6
        ),
        PlaceBlock::InsideBody => "Not into your own body".to_string(),
        PlaceBlock::NoRoomForLiquid => "The water has nowhere to go".to_string(),
        PlaceBlock::NoSelection => "Nothing selected (1-9)".to_string(),
        other => format!("{other:?}"),
    }
}

/// The state of the player at one moment, for the time series of a demo (`m6_demo`).
#[derive(Clone, Debug, Default)]
pub struct DemoSample {
    /// Ticks the script has run (not counting the ticks the body was frozen).
    pub script_tick: u64,
    /// Feet in world metres.
    pub feet_m: [f64; 3],
    /// The tool in hand (`hand` or a definition name).
    pub tool: String,
    /// Material name and mass in mg of the loose inventory.
    pub inventory_mg: Vec<(String, u64)>,
    /// Mass of the tools' parts in mg.
    pub tool_mg: u64,
    /// Material name and mass in mg counting tool parts and the inputs of a crafting job (the
    /// ledger of a material).
    pub total_mg: Vec<(String, u64)>,
    /// The recipe being crafted.
    pub craft: Option<String>,
    /// What the dig is doing: `idle`, `digging`, or why it is blocked.
    pub dig: &'static str,
    /// There is a life (needs and health) to report.
    pub alive_life: bool,
    /// Health in hp.
    pub health_hp: f64,
    /// Deaths so far.
    pub deaths: u32,
    /// Oxygen in the body's store in litres at STP.
    pub o2_store_l: f64,
    /// Core temperature in K.
    pub core_k: f64,
    /// Water units `W` per kg (the world's exact currency of water).
    pub w_per_kg: f64,
    /// Water of the body (reserve, bladder, in flight) in kg.
    pub water_kg: f64,
    /// Water reserve in kg.
    pub reserve_kg: f64,
    /// Water in the bladder in kg.
    pub bladder_kg: f64,
    /// Energy store in MJ.
    pub energy_mj: f64,
    /// Food in the gut in g.
    pub gut_g: f64,
    /// Oxygen partial pressure at the head in kPa.
    pub head_o2_kpa: f64,
    /// Oxygen mole fraction at the head in per cent.
    pub head_o2_pct: f64,
    /// CO2 mole fraction at the head in per cent.
    pub head_co2_pct: f64,
    /// Gas temperature at the head in K.
    pub head_temperature_k: f64,
    /// Damage rate of the last tick in hp/s, all sources.
    pub damage_hp_per_s: f64,
    /// The totals of the needs model.
    pub totals: Option<cw_game::NeedsTotals>,
    /// Mass of the stashes lying in the world (not waste), in mg.
    pub stash_mg: u64,
    /// Mass of the waste piles, in mg.
    pub waste_mg: u64,
}

/// Carries out one action of the player script (`cw_game::ScriptAction`): names are looked up in
/// the data, an unknown one is logged and skipped. `Shot`, `Mark` and `End` go to the notes for
/// the demo harness; `Build` edits the world and its event goes to `events`.
fn run_script_action(
    player: &mut Player,
    registry: &MaterialRegistry,
    action: &ScriptAction,
    (world, unloaded, tick): (&mut VoxelWorld, UnloadedPolicy, u64),
    (notes, events): (&mut Vec<DemoNote>, &mut Vec<SimEvent>),
) {
    let material = |name: &str| {
        let id = registry.id_of(name);
        if id.is_none() {
            tracing::warn!(name, "player script: unknown material");
        }
        id
    };
    match action {
        ScriptAction::Eat(name) => {
            if let Some(id) = material(name) {
                player.queue_action(PlayerAction::Eat(id));
            }
        }
        ScriptAction::Craft(name) => player.queue_action(PlayerAction::Craft(name.clone())),
        ScriptAction::CancelCraft => player.queue_action(PlayerAction::CancelCraft),
        ScriptAction::Tool(name) => {
            if !player.select_tool_named(name.as_deref()) {
                tracing::warn!(?name, "player script: no such tool in the inventory");
            }
        }
        ScriptAction::Select(name) => {
            if let Some(id) = material(name) {
                player.select_material(Some(id));
            }
        }
        ScriptAction::Build {
            lo,
            hi,
            material: name,
        } => {
            if let Some(id) = material(name) {
                let (placed, event) = player.build_box(world, registry, unloaded, (*lo, *hi), id);
                tracing::info!(name, placed, ?lo, ?hi, "player script: build");
                events.extend(event);
            }
        }
        ScriptAction::Shot(name) => notes.push(DemoNote::Shot(name.clone(), tick)),
        ScriptAction::Mark(name) => notes.push(DemoNote::Mark(name.clone(), tick)),
        ScriptAction::End => notes.push(DemoNote::End(tick)),
    }
}

/// What the player script tells the demo harness (`shot`, `mark`, `end`), with the tick of the
/// state it was said in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DemoNote {
    /// A screenshot called so.
    Shot(String, u64),
    /// A named event.
    Mark(String, u64),
    /// The run ends.
    End(u64),
}

/// A walking player at the origin with empty hands, for tests.
#[cfg(test)]
pub(crate) fn test_player(registry: &Arc<MaterialRegistry>) -> PlayerTool {
    let opts = Options {
        survival: true,
        ..Options::default()
    };
    let fly = FlyCamera::new(DVec3::ZERO, 0.0, 0.0);
    let started = PlayerTool::start(&opts, registry, DVec3::ZERO, fly, None);
    started.expect("player").0
}

#[cfg(test)]
#[allow(clippy::expect_used)]
impl PlayerTool {
    /// Where the feet are, m.
    pub(crate) fn feet_m(&self) -> DVec3 {
        self.player.body().position_m
    }

    /// The horizontal direction walking forwards goes.
    pub(crate) fn walk_dir(&self) -> DVec3 {
        let yaw = f64::from(self.input.yaw_rad);
        DVec3::new(yaw.sin(), 0.0, yaw.cos())
    }

    /// Holds the walking keys: shares of full speed to the right and forwards.
    pub(crate) fn steer(&mut self, right: f32, forward: f32) {
        (self.input.right, self.input.forward) = (right, forward);
    }

    /// Turns the view, radians.
    pub(crate) fn look(&mut self, yaw_rad: f32, pitch_rad: f32) {
        (self.input.yaw_rad, self.input.pitch_rad) = (yaw_rad, pitch_rad);
    }

    /// Runs `f` with hands that need no stock.
    pub(crate) fn with_free_hands<R>(
        &mut self,
        f: impl FnOnce(&mut crate::machine_ops::Hands<'_>) -> R,
    ) -> R {
        f(&mut crate::machine_ops::Hands {
            free: true,
            selected: None,
            registry: &self.registry,
            recipes: &self.recipes,
            inventory: self.player.inventory_mut(),
        })
    }

    /// Whether the player is sheltered, and warmed by a fire.
    pub(crate) fn comfort(&self) -> (bool, bool) {
        let life = self.player.life().expect("life");
        (life.is_under_cover(), life.is_by_a_fire())
    }

    /// How wet the clothes are, 0 to 1.
    pub(crate) fn wetness(&self) -> f64 {
        let life = self.player.life().expect("life");
        life.needs().wetness(life.params())
    }

    /// Mass of a material in the inventory, mg.
    pub(crate) fn carried_mg(&self, id: MaterialId) -> u64 {
        self.player.inventory().material_mg(id)
    }

    /// The last message.
    pub(crate) fn notice(&self) -> Option<&str> {
        self.notice.as_ref().map(|(text, _)| text.as_str())
    }

    /// Health, HP.
    pub(crate) fn health_hp(&self) -> Option<f64> {
        self.player.life().map(|l| l.health_hp())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_voxel::VoxelBounds;

    fn registry() -> Arc<MaterialRegistry> {
        Arc::new(MaterialRegistry::load_bundled().expect("materials"))
    }

    fn material(registry: &MaterialRegistry, surface: Surface) -> MaterialId {
        let found = registry.iter().find(|(_, m)| Surface::of(m) == surface);
        found.expect("material").0
    }

    /// A player on flat ground of the loosest surface, and that ground.
    fn on_soft_ground() -> (PlayerTool, FlyCamera, VoxelWorld) {
        let registry = registry();
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(-64, -32, -64),
            VoxelPos::new(64, 64, 64),
        ));
        let ground = registry.iter().find(|(_, m)| {
            m.phase == cw_data::Phase::Granular && m.tags.iter().any(|t| t == "soil")
        });
        let ground = Voxel::from_material(ground.expect("soil").0);
        world.fill_box(
            VoxelPos::new(-64, -20, -64),
            VoxelPos::new(64, 0, 64),
            ground,
        );
        let opts = Options {
            survival: true,
            ..Options::default()
        };
        let fly = FlyCamera::new(DVec3::ZERO, 0.0, 0.0);
        let (tool, camera) =
            PlayerTool::start(&opts, &registry, DVec3::ZERO, fly, None).expect("player");
        (tool, camera, world)
    }

    /// Runs `ticks` ticks with a frame each; the steps and cues of all of them.
    fn run(
        (tool, camera, world): &mut (PlayerTool, FlyCamera, VoxelWorld),
        ticks: u64,
    ) -> (Vec<Step>, Vec<Cue>) {
        let (mut steps, mut cues) = (Vec::new(), Vec::new());
        for _ in 0..ticks {
            let tick = tool.now_tick + 1;
            tool.tick(world, tick);
            tool.frame(camera, tick as f64, false);
            let (step, mut new) = tool.take_sounds();
            steps.extend(step);
            cues.append(&mut new);
        }
        (steps, cues)
    }

    #[test]
    fn walking_sounds_and_standing_does_not() {
        let mut rig = on_soft_ground();
        let (steps, cues) = run(&mut rig, 60);
        assert!(steps.is_empty() && cues.is_empty(), "{steps:?} {cues:?}");
        rig.0.input.forward = 1.0;
        let (steps, _) = run(&mut rig, 60);
        assert!(!steps.is_empty());
        let on = Surface::of(rig.0.registry.get(steps[0].material).expect("ground"));
        assert_eq!(on, Surface::Soft);
        assert!(!steps[0].sprinting);
    }

    #[test]
    fn digging_sounds_like_the_ground_and_no_faster_than_an_arm() {
        let mut rig = on_soft_ground();
        run(&mut rig, 30);
        rig.0.input.pitch_rad = -1.5;
        rig.0.input.dig = true;
        let ticks = 80;
        let (_, cues) = run(&mut rig, ticks);
        assert!(!cues.is_empty());
        assert!(
            cues.iter()
                .all(|c| c.kind == SfxKind::DigSoft && c.at_m.is_some())
        );
        assert!(cues.len() as u64 <= ticks / MIN_STROKE_TICKS + 1);
        assert!(cues.iter().any(|c| c.gain == 1.0), "something came off");
    }

    #[test]
    fn a_tree_is_wood_and_leaves_and_a_boulder_or_a_bush_is_none() {
        let registry = registry();
        let of = |s| material(&registry, s);
        let (wood, leaves) = (of(Surface::Wood), of(Surface::Foliage));
        let rock = of(Surface::Hard);
        assert!(is_tree(
            &[(wood, 300), (leaves, 900), (rock, 40)],
            &registry
        ));
        assert!(!is_tree(&[(rock, 900), (wood, 100)], &registry));
        assert!(!is_tree(&[(leaves, 500)], &registry));
        assert!(!is_tree(&[], &registry));
    }
}
