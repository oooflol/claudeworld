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
use cw_core::glam::DVec3;
use cw_core::time::TICK_DT_S;
use cw_data::{MaterialRegistry, PlayerData};
use cw_game::{InjuryCause, Mode, Player, PlayerEvent, PlayerInput, PlayerSave, PlayerScript};
use cw_physics::{BodyObstacle, MaterialClasses, VoxelWater};
use cw_sim_structural::StructuralView;
use cw_voxel::VoxelWorld;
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
        registry: &MaterialRegistry,
        spawn_ground_m: DVec3,
        fly_camera: FlyCamera,
        dir: Option<&Path>,
    ) -> Result<(Self, FlyCamera)> {
        let data = PlayerData::load_bundled().context("cannot load player.ron")?;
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
            saved.map_or(Mode::Fly, |s| s.mode)
        };
        let eye_height_m = f64::from(data.body.eye_height_m);
        let eye_offset = DVec3::new(0.0, eye_height_m, 0.0);
        let (player, camera) = match (opts.camera, saved) {
            (None, Some(s)) => {
                let player = if s.mode == mode {
                    Player::from_save(&data, &s)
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
        Ok((
            Self {
                player,
                classes: MaterialClasses::from_registry(registry),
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
    pub fn sample_input(&mut self, keys: &HashSet<KeyCode>, yaw_rad: f32, grabbed: bool) {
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
                sprint: keys.contains(&KeyCode::ControlLeft)
                    || keys.contains(&KeyCode::ControlRight),
                jump: keys.contains(&KeyCode::Space),
                swim_down: keys.contains(&KeyCode::ShiftLeft)
                    || keys.contains(&KeyCode::ShiftRight),
            }
        } else {
            PlayerInput {
                yaw_rad,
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
    /// takes the hits of tick N's bodies on the capsule it had been given.
    pub fn tick(&mut self, world: &VoxelWorld, next_tick: u64) {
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
        let save = self
            .player
            .to_save(camera.yaw.to_degrees(), camera.pitch.to_degrees());
        if let Err(e) = save.write(dir) {
            tracing::error!("cannot save the player: {e}");
        }
    }

    /// The player section of the debug window.
    pub fn ui(&self, ui: &mut egui::Ui) {
        let p = &self.player;
        match p.mode() {
            Mode::Fly => {
                ui.label(format!(
                    "Mode: FLY (needs and damage suspended, debug brush on). {:?} switches to survival",
                    TOGGLE_KEY
                ));
            }
            Mode::Survival => {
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
    pub fn sample_input(&self, keys: &HashSet<KeyCode>, yaw_rad: f32, grabbed: bool) {
        self.tool().sample_input(keys, yaw_rad, grabbed);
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
        Box::new(move |world: &VoxelWorld, next_tick: u64| player.tool().tick(world, next_tick))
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
