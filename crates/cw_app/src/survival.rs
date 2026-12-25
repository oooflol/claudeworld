//! The player in the app: wiring of `cw_game::Player` to the keyboard, the camera, the
//! simulation tick and the save directory (M6 task A).
//!
//! Input is sampled once per frame and applied at the next tick, so the same inputs give the
//! same world. The tick runs after the simulation's subsystems (see
//! `SimHost::advance`), the camera sits at the interpolated eye in survival mode, and in fly
//! mode the body just follows the camera so that a save or a switch starts from where it is.

use crate::app::Options;
use crate::camera::FlyCamera;
use crate::micro_sculpt::{Mass, SculptHands};
use anyhow::{Context, Result};
use cw_core::coords::VoxelPos;
use cw_core::glam::DVec3;
use cw_core::ids::MaterialId;
use cw_core::time::TICK_DT_S;
use cw_data::{
    GasRegistry, MaterialRegistry, MaterialRole, PlayerData, ReactionRegistry, RecipesData,
    ToolsData,
};
use cw_game::{
    ActionEnv, DigBlock, DigStatus, DrinkStatus, EatError, InjuryCause, InteractEnv,
    InventoryError, LiveEnv, Mode, NeedsParams, PlaceBlock, Player, PlayerAction, PlayerEvent,
    PlayerInput, PlayerSave, PlayerScript, ScriptAction, Stash, SurfaceWater, ToolItem,
};
use cw_physics::{BodyObstacle, MaterialClasses};
use cw_sim::{AirPort, CouplingPort, SimEvent, SoilMoisture};
use cw_sim_structural::{ReportQueue, StructuralReport, StructuralView};
use cw_voxel::{UnloadedPolicy, Voxel, VoxelWorld};
use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use winit::keyboard::KeyCode;

/// Key that switches between survival and fly mode.
pub const TOGGLE_KEY: KeyCode = KeyCode::KeyV;
/// Key that picks up the body under the crosshair whole (a log, a loose rock; ADR 0009).
pub const LIFT_KEY: KeyCode = KeyCode::KeyG;
/// Height above the ground of a new player at the spawn point, in metres (the body settles).
const SPAWN_CLEARANCE_M: f64 = 1.0;
/// Frames between saves of the player file while playing (a save is a small file).
const SAVE_EVERY_FRAMES: u32 = 600;
/// Initial view of a new survival player, yaw and pitch in degrees.
const SPAWN_VIEW_DEG: (f32, f32) = (30.0, -12.0);
/// Eye positions kept from the last ticks for the camera (`SimHost::display_tick` lies up to
/// two ticks behind the newest state).
const EYE_HISTORY: usize = 4;
/// Bodies within this distance of the player (metres, to the bounding sphere) are handed to the
/// character controller as obstacles.
const NEAR_BODIES_M: f64 = 5.0;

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
    eye_history: VecDeque<(u64, DVec3)>,
    /// The physics world of the structural subsystem, through its view: the bodies near the
    /// player in, the player's capsule out and the hits on it back (see [`PlayerTool::tick`]).
    structural: Option<StructuralView>,
    /// This player's own queue of the structural reports (body digs and lifts to credit).
    reports: Option<ReportQueue>,
    /// Axe strokes into bodies and lifts in flight (ADR 0009).
    felling: cw_game::Felling,
    /// The lift key went down since the last tick, and whether it was down at the last sample.
    lift_pressed: bool,
    lift_down: bool,
    /// The mouse is free to use the panels.
    mouse_free: bool,
    /// The outcome of the last lift, for the HUD.
    last_lift: Option<String>,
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
                structural: None,
                reports: None,
                felling: cw_game::Felling::new(),
                lift_pressed: false,
                lift_down: false,
                mouse_free: false,
                last_lift: None,
                bodies: Vec::new(),
                air: AirPort::new(),
                hydro: None,
                moisture: None,
                water_density_kg_m3,
                injury: data.injury,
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
        let Some(view) = self.structural.as_ref() else {
            return Vec::new();
        };
        let registry = &*self.registry;
        if let Some(reports) = &self.reports {
            for r in reports.take() {
                match r {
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
                            self.last_lift = Some(format!(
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
            Ok(Some(e)) => events.push(e),
            Ok(None) => {}
            Err(block) => tracing::debug!(?block, "the tool does not cut this body"),
        }
        if lift && let Some(t) = &target {
            match self.felling.lift(self.player.carry(), t) {
                Ok(e) => events.push(e),
                Err(cw_game::LiftBlock::TooHeavy { mass_kg, max_kg }) => {
                    self.last_lift = Some(format!(
                        "Too heavy to lift: {mass_kg:.0} kg (at most {max_kg:.0} kg); cut it smaller"
                    ));
                }
            }
        }
        events
    }

    /// Connects the player to the physics world of the structural subsystem: debris blocks,
    /// carries and hurts the player from now on.
    pub fn attach_structural(&mut self, view: StructuralView) {
        self.reports = Some(view.subscribe_reports());
        self.structural = Some(view);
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
            eye_m - DVec3::new(0.0, p.eye_height_m, 0.0),
            p.half_width_m as f32,
        ))
    }

    /// How far the bare hand reaches, m.
    pub fn hand_reach_m(&self) -> f32 {
        self.tools.hand.reach_m
    }

    /// Samples the keys for the next tick: W/S/A/D walk, Ctrl sprints, Space jumps or swims up,
    /// Shift swims down. Nothing is pressed while the mouse is not grabbed.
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
        self.mouse_free = !grabbed;
        self.input = if grabbed {
            PlayerInput {
                forward: axis(&[KeyCode::KeyW], &[KeyCode::KeyS]),
                right: axis(&[KeyCode::KeyD], &[KeyCode::KeyA]),
                yaw_rad,
                pitch_rad,
                dig,
                place,
                sprint: keys.contains(&KeyCode::ControlLeft)
                    || keys.contains(&KeyCode::ControlRight),
                drink: keys.contains(&KeyCode::KeyE),
                jump: keys.contains(&KeyCode::Space),
                swim_down: keys.contains(&KeyCode::ShiftLeft)
                    || keys.contains(&KeyCode::ShiftRight),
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
        if let Some(view) = &self.structural {
            let feet = self.player.body().position_m;
            view.bodies_near(feet, NEAR_BODIES_M, &mut self.bodies);
            let hits = view.take_player_hits();
            self.player.apply_hits(&hits);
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
        let mut edits = self.player.interact(&input, world, env, TICK_DT_S as f32);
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
            self.eye_history.push_back((next_tick, self.player.eye_m()));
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
        } else {
            camera.position_m =
                eye_at(&self.eye_history, display_tick).unwrap_or_else(|| self.player.eye_m());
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

    /// Eats a bite of the first food of the inventory (the X key).
    pub fn eat_first_food(&mut self) {
        let params = self.player.life().map(cw_game::Life::params_arc);
        let Some(params) = params else {
            return;
        };
        let food = self
            .player
            .inventory()
            .materials()
            .map(|(id, _)| id)
            .find(|id| params.foods.contains_key(id));
        if let Some(id) = food {
            self.player.queue_action(PlayerAction::Eat(id));
        }
    }

    /// Cancels the crafting job (the B key).
    pub fn cancel_craft(&mut self) {
        self.player.queue_action(PlayerAction::CancelCraft);
    }

    fn material_name(&self, id: cw_core::ids::MaterialId) -> &str {
        self.registry.get(id).map_or("?", |m| m.name.as_str())
    }

    /// The inventory and the dig, drawn over the world in survival mode: the inventory list at
    /// the bottom left, the progress of the dig under the crosshair.
    pub fn hud(
        &mut self,
        ctx: &egui::Context,
        industry: Option<&mut crate::sim_industry::IndustryTool>,
    ) {
        if self.is_fly() {
            return;
        }
        let mut actions: Vec<PlayerAction> = Vec::new();
        let p = &self.player;
        if let Some(life) = p.life() {
            self.needs_hud(ctx, life);
        }
        let foods = p.life().map(cw_game::Life::params_arc);
        let inv = p.inventory();
        egui::Area::new(egui::Id::new("inventory_hud"))
            .anchor(egui::Align2::LEFT_BOTTOM, egui::vec2(12.0, -12.0))
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    let factor = p.carry_speed_factor();
                    ui.label(format!(
                        "Inventory  {:.2} kg  (walking speed x{:.2})",
                        inv.mass_kg(),
                        factor
                    ));
                    for (slot, (id, mg)) in inv.materials().enumerate() {
                        let mark = if p.selected_material() == Some(id) {
                            ">"
                        } else {
                            " "
                        };
                        ui.horizontal(|ui| {
                            ui.label(format!(
                                "{mark} {}  {}  {:.2} kg",
                                slot + 1,
                                self.material_name(id),
                                mg as f64 / 1.0e6
                            ));
                            if foods.as_ref().is_some_and(|f| f.foods.contains_key(&id))
                                && ui.small_button("Eat").clicked()
                            {
                                actions.push(PlayerAction::Eat(id));
                            }
                        });
                    }
                    if let Some(job) = inv.job() {
                        ui.label(format!(
                            "Crafting: {} kg held",
                            job.mass_mg() as f64 / 1.0e6
                        ));
                    }
                    for (i, t) in inv.tools().iter().enumerate() {
                        let mark = if p.active_tool() == Some(i) { ">" } else { " " };
                        let head = t.head_material().map_or("?", |m| self.material_name(m));
                        let name = self
                            .tools
                            .tool(&t.tool)
                            .map_or(t.tool.as_str(), |d| d.display_name.as_str());
                        ui.label(format!("{mark} {name} (head: {head})"));
                    }
                    let tool = p.resolved_tool(&self.registry, &self.tools);
                    ui.label(format!(
                        "In hand: {}  hardness {:.1}, {:.2} kg/s, {}x{}x{}  (Q changes)",
                        match p.active_tool().and_then(|i| inv.tools().get(i)) {
                            Some(t) => t.tool.as_str(),
                            None => "hand",
                        },
                        tool.hardness_mohs,
                        tool.dig_rate_kg_s,
                        tool.footprint_voxels.0,
                        tool.footprint_voxels.1,
                        tool.footprint_voxels.2
                    ));
                    ui.label(format!(
                        "Place: {}  (1-9 selects, right button places)",
                        p.selected_material()
                            .map_or("nothing selected", |m| self.material_name(m))
                    ));
                });
            });
        let mut place_machine = None;
        self.crafting_hud(ctx, &mut actions, &mut place_machine);
        for a in actions {
            self.player.queue_action(a);
        }
        if let Some(idx) = place_machine {
            self.place_carried_machine(idx, industry.as_deref());
        }
        if let Some(ind) = industry
            && self.player.mode() == Mode::Survival
            && self.mouse_free
        {
            self.machine_hud(ctx, ind);
        }
        let p = &self.player;
        let (text, fraction) = match p.dig_status() {
            DigStatus::Idle => match p.last_place() {
                Some(Err(why)) if self.recent_place_failure(why) => (place_text(why), None),
                _ => return,
            },
            DigStatus::Blocked(block) => (self.block_text(block), None),
            DigStatus::Digging {
                progress,
                time_s,
                material,
                voxels,
                ..
            } => (
                format!(
                    "Digging {}  {:.0} %  ({voxels} voxel{}, {time_s:.1} s)",
                    self.material_name(material),
                    progress * 100.0,
                    if voxels == 1 { "" } else { "s" }
                ),
                Some(progress),
            ),
        };
        egui::Area::new(egui::Id::new("dig_hud"))
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 40.0))
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.label(text);
                    if let Some(f) = fraction {
                        ui.add(egui::ProgressBar::new(f).desired_width(180.0));
                    }
                });
            });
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
            .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-12.0, -12.0))
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.label("Crafting  (Tab frees the mouse, B cancels)");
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
        if !placed {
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

    /// The bars of health, oxygen, core temperature, water and energy (tasks C and D), the air
    /// at the head, the gut and what is hurting.
    fn needs_hud(&self, ctx: &egui::Context, life: &cw_game::Life) {
        let n = life.needs();
        let params = life.params();
        let air = params.sense(self.air.view().as_ref().filter(|_| self.air.connected()));
        egui::Area::new(egui::Id::new("needs_hud"))
            .anchor(egui::Align2::LEFT_TOP, egui::vec2(12.0, 12.0))
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    let bar = |ui: &mut egui::Ui,
                               label: &str,
                               f: f64,
                               color: egui::Color32,
                               text: String| {
                        ui.horizontal(|ui| {
                            ui.add_sized([62.0, 14.0], egui::Label::new(label));
                            ui.add(
                                egui::ProgressBar::new(f.clamp(0.0, 1.0) as f32)
                                    .desired_width(150.0)
                                    .fill(color)
                                    .text(text),
                            );
                        });
                    };
                    let hp = life.health_hp();
                    bar(
                        ui,
                        "Health",
                        hp / life.max_hp(),
                        egui::Color32::from_rgb(200, 50, 50),
                        format!("{hp:.0}"),
                    );
                    let o2 = n.o2_fraction(params);
                    bar(
                        ui,
                        "Air",
                        o2,
                        egui::Color32::from_rgb(70, 140, 220),
                        format!("{:.0} %", o2 * 100.0),
                    );
                    let h = &params.data.heat;
                    let span = f64::from(h.hyperthermia_k - h.hypothermia_k);
                    bar(
                        ui,
                        "Body",
                        (n.core_k - f64::from(h.hypothermia_k) + span) / (3.0 * span),
                        egui::Color32::from_rgb(220, 150, 50),
                        format!("{:.1} C", n.core_k - 273.15),
                    );
                    let water = n.water_fraction(params);
                    bar(
                        ui,
                        "Water",
                        water,
                        egui::Color32::from_rgb(60, 180, 200),
                        format!("{:.0} %", water * 100.0),
                    );
                    let energy = n.energy_fraction(params);
                    bar(
                        ui,
                        "Energy",
                        energy,
                        egui::Color32::from_rgb(210, 190, 60),
                        format!("{:.0} %", energy * 100.0),
                    );
                    ui.label(format!(
                        "Gut {:.1} g of {:.0} g  (X eats the first food)",
                        n.gut_mg() as f64 / 1.0e3,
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
                        "Air here: O2 {:.1} kPa, {:.0} C{}",
                        air.o2_pressure_pa / 1000.0,
                        air.temperature_k - 273.15,
                        if air.from_atmosphere {
                            ""
                        } else {
                            " (standard air)"
                        }
                    ));
                    for hz in cw_game::Hazard::ALL {
                        let d = life.recent_damage_hp()[hz.index()];
                        if d > 0.05 {
                            ui.colored_label(
                                egui::Color32::LIGHT_RED,
                                format!("hurting: {}  {d:.1}", hz.label()),
                            );
                        }
                    }
                    match life.drink_status() {
                        DrinkStatus::Idle => {
                            ui.label("E drinks from the water you look at");
                        }
                        DrinkStatus::Drinking => {
                            ui.label("Drinking");
                        }
                        DrinkStatus::NoWater => {
                            ui.label("No water in reach");
                        }
                        DrinkStatus::Full => {
                            ui.label("You cannot drink more");
                        }
                    }
                    if !life.stashes().is_empty() {
                        ui.label(format!(
                            "{} stash(es) lie where you died",
                            life.stashes().len()
                        ));
                    }
                });
            });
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
            DigBlock::NotDiggable(m) => format!("{} cannot be dug", self.material_name(m)),
            DigBlock::TooHard {
                material,
                voxel_hardness,
                tool_hardness,
            } => format!(
                "{} is too hard: hardness {voxel_hardness:.1}, the tool has {tool_hardness:.1}",
                self.material_name(material)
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
                ui.label("  W A S D walk, Ctrl sprint, Space jump / swim up, Shift swim down");
                ui.label("  left button digs (hold), right button places, Q tool, 1-9 material, E drinks, X eats, B cancels crafting");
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

    /// See [`PlayerTool::eat_first_food`].
    pub fn eat_first_food(&self) {
        self.tool().eat_first_food();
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
    ) {
        self.tool().hud(ctx, industry);
    }

    /// See [`PlayerTool::frame`].
    pub fn frame(&self, camera: &mut FlyCamera, display_tick: f64, follow_only: bool) {
        self.tool().frame(camera, display_tick, follow_only);
    }

    /// See [`PlayerTool::toggle`].
    pub fn toggle(&self, camera: &FlyCamera) {
        self.tool().toggle(camera);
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

/// The eye at a fractional tick number, interpolated between the two recorded ticks around it
/// and held at the oldest or newest outside them; `None` without a record.
fn eye_at(history: &VecDeque<(u64, DVec3)>, tick: f64) -> Option<DVec3> {
    let (&(first_tick, first), &(last_tick, last)) = (history.front()?, history.back()?);
    if tick <= first_tick as f64 {
        return Some(first);
    }
    if tick >= last_tick as f64 {
        return Some(last);
    }
    history
        .iter()
        .zip(history.iter().skip(1))
        .find(|(_, (b, _))| tick <= *b as f64)
        .map(|(&(ta, a), &(tb, b))| {
            let span = (tb - ta) as f64;
            a.lerp(b, (tick - ta as f64) / span)
        })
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_eye_is_interpolated_between_recorded_ticks_and_held_outside() {
        let history: VecDeque<(u64, DVec3)> = [
            (10, DVec3::new(0.0, 0.0, 0.0)),
            (11, DVec3::new(1.0, 0.0, 0.0)),
            (12, DVec3::new(3.0, 0.0, 0.0)),
        ]
        .into_iter()
        .collect();
        assert_eq!(eye_at(&VecDeque::new(), 5.0), None);
        assert_eq!(eye_at(&history, 9.0), Some(DVec3::ZERO));
        assert_eq!(eye_at(&history, 10.5), Some(DVec3::new(0.5, 0.0, 0.0)));
        assert_eq!(eye_at(&history, 11.5), Some(DVec3::new(2.0, 0.0, 0.0)));
        assert_eq!(eye_at(&history, 12.0), Some(DVec3::new(3.0, 0.0, 0.0)));
        assert_eq!(eye_at(&history, 14.0), Some(DVec3::new(3.0, 0.0, 0.0)));
    }
}
