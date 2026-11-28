//! The player in the app: wiring of `cw_game::Player` to the keyboard, the camera, the
//! simulation tick and the save directory (M6 task A).
//!
//! Input is sampled once per frame and applied at the next tick, so the same inputs give the
//! same world. The tick runs after the simulation's subsystems (see
//! `SimHost::advance`), the camera sits at the interpolated eye in survival mode, and in fly
//! mode the body just follows the camera so that a save or a switch starts from where it is.

use crate::app::Options;
use crate::camera::FlyCamera;
use anyhow::{Context, Result};
use cw_core::coords::VoxelPos;
use cw_core::glam::DVec3;
use cw_core::time::TICK_DT_S;
use cw_data::{MaterialRegistry, PlayerData, ToolsData};
use cw_game::{
    DigBlock, DigStatus, InjuryCause, InteractEnv, Mode, PlaceBlock, Player, PlayerEvent,
    PlayerInput, PlayerSave, PlayerScript, ToolItem,
};
use cw_physics::{BodyObstacle, MaterialClasses, VoxelWater};
use cw_sim::SimEvent;
use cw_sim_structural::StructuralView;
use cw_voxel::{UnloadedPolicy, Voxel, VoxelWorld};
use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use winit::keyboard::KeyCode;

/// Key that switches between survival and fly mode.
pub const TOGGLE_KEY: KeyCode = KeyCode::KeyV;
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
    input: PlayerInput,
    /// Save directory (`None` for the test scene, which has no player file).
    dir: Option<PathBuf>,
    frames_since_save: u32,
    /// `--player-script`: the inputs by tick, and the number of ticks run with the world loaded.
    script: Option<(PlayerScript, u64)>,
    /// The eye after the last few survival ticks, by the tick number of the state (oldest
    /// first); emptied by a mode switch.
    eye_history: VecDeque<(u64, DVec3)>,
    /// The physics world of the structural subsystem, through its view: the bodies near the
    /// player in, the player's capsule out and the hits on it back (see [`PlayerTool::tick`]).
    structural: Option<StructuralView>,
    /// Scratch for the bodies near the player.
    bodies: Vec<BodyObstacle>,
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
        Ok((
            Self {
                player,
                classes: MaterialClasses::from_registry(registry),
                registry: Arc::clone(registry),
                tools,
                input: PlayerInput::default(),
                dir: dir.map(Path::to_path_buf),
                frames_since_save: 0,
                script: script.map(|s| (s, 0)),
                eye_history: VecDeque::with_capacity(EYE_HISTORY),
                structural: None,
                bodies: Vec::new(),
            },
            camera,
        ))
    }

    /// Connects the player to the physics world of the structural subsystem: debris blocks,
    /// carries and hurts the player from now on.
    pub fn attach_structural(&mut self, view: StructuralView) {
        self.structural = Some(view);
    }

    /// Whether the player is in fly mode (the camera is free and the debug brush works).
    pub fn is_fly(&self) -> bool {
        self.player.mode() == Mode::Fly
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
        let axis = |pos: &[KeyCode], neg: &[KeyCode]| {
            let held = |ks: &[KeyCode]| ks.iter().any(|k| keys.contains(k));
            f32::from(u8::from(held(pos))) - f32::from(u8::from(held(neg)))
        };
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
        let water = VoxelWater::new(world, &self.classes);
        if let Some((script, tick)) = self.script.as_mut() {
            self.input = script.input_at(*tick);
        }
        if let Some(view) = &self.structural {
            let feet = self.player.body().position_m;
            view.bodies_near(feet, NEAR_BODIES_M, &mut self.bodies);
            let hits = view.take_player_hits();
            self.player.apply_hits(&hits);
        }
        self.player.tick(
            &self.input,
            world,
            &self.classes,
            &water,
            &self.bodies,
            TICK_DT_S as f32,
        );
        let registry = &*self.registry;
        let displace = |w: &VoxelWorld, cells: &[VoxelPos]| -> Option<Vec<(VoxelPos, Voxel)>> {
            cw_sim_structural::displace_liquid(w, registry, cells)
        };
        let env = InteractEnv {
            registry,
            tools: &self.tools,
            // In a streamed world the unloaded is unknown, not air: nothing is dug through it.
            unloaded: if world.edits_need_loaded() {
                UnloadedPolicy::Hit
            } else {
                UnloadedPolicy::Air
            },
            displace: Some(&displace),
        };
        let edits = self
            .player
            .interact(&self.input, world, env, TICK_DT_S as f32);
        if let Some(view) = &self.structural {
            view.set_player_capsule(self.player.capsule());
        }
        if let Some((_, tick)) = self.script.as_mut()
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

    fn material_name(&self, id: cw_core::ids::MaterialId) -> &str {
        self.registry.get(id).map_or("?", |m| m.name.as_str())
    }

    /// The inventory and the dig, drawn over the world in survival mode: the inventory list at
    /// the bottom left, the progress of the dig under the crosshair.
    pub fn hud(&self, ctx: &egui::Context) {
        if self.is_fly() {
            return;
        }
        let p = &self.player;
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
                        ui.label(format!(
                            "{mark} {}  {}  {:.2} kg",
                            slot + 1,
                            self.material_name(id),
                            mg as f64 / 1.0e6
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
                ui.label("  left button digs (hold), right button places, Q tool, 1-9 material");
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

    /// See [`PlayerTool::is_fly`].
    pub fn is_fly(&self) -> bool {
        self.tool().is_fly()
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

    /// See [`PlayerTool::select_slot`].
    pub fn select_slot(&self, slot: usize) {
        self.tool().select_slot(slot);
    }

    /// See [`PlayerTool::hud`].
    pub fn hud(&self, ctx: &egui::Context) {
        self.tool().hud(ctx);
    }

    /// See [`PlayerTool::frame`].
    pub fn frame(&self, camera: &mut FlyCamera, display_tick: f64, follow_only: bool) {
        self.tool().frame(camera, display_tick, follow_only);
    }

    /// See [`PlayerTool::toggle`].
    pub fn toggle(&self, camera: &FlyCamera) {
        self.tool().toggle(camera);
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
