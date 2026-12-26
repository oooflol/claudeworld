//! `--player-script`: a player with the character controller on the generated scene, driven by
//! the input script of `cw_game::PlayerScript`. The player ticks after the subsystems of every
//! tick, exactly as in the app (`SimHost::advance`).

use anyhow::{Context, Result};
use cw_core::coords::VoxelPos;
use cw_core::glam::DVec3;
use cw_data::{MaterialRegistry, PlayerData};
use cw_game::{InjuryCause, Mode, Player, PlayerEvent, PlayerScript};
use cw_physics::{BodyObstacle, MaterialClasses, VoxelWater};
use cw_sim_structural::StructuralView;
use cw_voxel::VoxelWorld;

/// Where the scripted player lives and what it has done.
pub struct ScriptedPlayer {
    script: PlayerScript,
    player: Player,
    classes: MaterialClasses,
    hash: u64,
    landings: u32,
    injuries: u32,
    /// Injuries by bodies hitting or crushing the player.
    body_injuries: u32,
    structural: Option<StructuralView>,
    bodies: Vec<BodyObstacle>,
}

/// Height of the first non-air voxel under the top of the world at (x, z), in metres, scanning
/// down through free voxels.
fn surface_m(world: &VoxelWorld, classes: &MaterialClasses, x_m: f64, z_m: f64) -> f64 {
    let vs = f64::from(cw_core::consts::VOXEL_SIZE_M);
    let b = world.bounds();
    let (vx, vz) = ((x_m / vs).floor() as i32, (z_m / vs).floor() as i32);
    for y in (b.min.0.y..b.max.0.y).rev() {
        let id = world.get(VoxelPos::new(vx, y, vz)).material();
        if classes.class(id) == cw_physics::MaterialClass::Solid {
            return f64::from(y + 1) * vs;
        }
    }
    f64::from(b.min.0.y) * vs
}

impl ScriptedPlayer {
    /// Reads the script and puts the player at its `start`, or just above the surface in the
    /// middle of the scene.
    pub fn new(path: &str, world: &VoxelWorld, registry: &MaterialRegistry) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("cannot read {path}"))?;
        let script = PlayerScript::parse(&text).with_context(|| path.to_owned())?;
        let data = PlayerData::load_bundled().context("cannot load player.ron")?;
        let classes = MaterialClasses::from_registry(registry);
        let start = script.start_m().unwrap_or_else(|| {
            let size = (world.bounds().max.0 - world.bounds().min.0).as_dvec3()
                * f64::from(cw_core::consts::VOXEL_SIZE_M);
            let (x, z) = (size.x * 0.5, size.z * 0.5);
            DVec3::new(x, surface_m(world, &classes, x, z) + 0.5, z)
        });
        Ok(Self {
            script,
            player: Player::new(&data, start, Mode::Survival),
            classes,
            hash: 0,
            landings: 0,
            injuries: 0,
            body_injuries: 0,
            structural: None,
            bodies: Vec::new(),
        })
    }

    /// Lets the player collide with the debris of the structural subsystem.
    pub fn attach_structural(&mut self, view: StructuralView) {
        self.structural = Some(view);
    }

    /// One player tick (call after `Sim::tick`).
    pub fn tick(&mut self, tick: u64, world: &VoxelWorld) {
        let water = VoxelWater::new(world, &self.classes);
        if let Some(view) = &self.structural {
            view.bodies_near(self.player.body().position_m, 5.0, &mut self.bodies);
            self.player.apply_hits(&view.take_player_hits());
        }
        self.player.tick(
            &self.script.input_at(tick),
            world,
            &self.classes,
            &water,
            &self.bodies,
            cw_core::time::TICK_DT_S as f32,
        );
        if let Some(view) = &self.structural {
            view.set_player_capsule(self.player.capsule());
        }
        for e in self.player.take_events() {
            match e {
                PlayerEvent::Landed { injurious, .. } => {
                    self.landings += 1;
                    self.injuries += u32::from(injurious);
                }
                // The headless player has no life (needs and health are the app's, task C).
                PlayerEvent::Died { .. }
                | PlayerEvent::Respawned { .. }
                | PlayerEvent::Ate { .. }
                | PlayerEvent::Roasted(_)
                | PlayerEvent::CraftStarted { .. }
                | PlayerEvent::Crafted { .. }
                | PlayerEvent::CraftCancelled { .. }
                | PlayerEvent::Ignite { .. }
                | PlayerEvent::ToolBroke { .. } => {}
                PlayerEvent::Injured {
                    energy_j,
                    damage_fraction,
                    cause,
                } => {
                    self.body_injuries += 1;
                    let kind = match cause {
                        InjuryCause::Impact { .. } => "hit",
                        InjuryCause::Crush { .. } => "crushed",
                    };
                    println!(
                        "tick {tick:5}: player {kind} by a body, {energy_j:.0} J, damage {damage_fraction:.2}"
                    );
                }
            }
        }
        self.hash = cw_core::rng::derive_seed(self.hash, &[self.player.pose_hash()]);
    }

    /// A line for the progress output.
    pub fn line(&self) -> String {
        let b = self.player.body();
        let r = self.player.report();
        format!(
            "player: feet {:.3}, {:.3}, {:.3} m  v {:.2}, {:.2}, {:.2} m/s  {}{}{}",
            b.position_m.x,
            b.position_m.y,
            b.position_m.z,
            b.velocity_m_s.x,
            b.velocity_m_s.y,
            b.velocity_m_s.z,
            if r.frozen {
                "frozen (chunks not loaded)"
            } else if b.grounded {
                "grounded"
            } else {
                "airborne"
            },
            if r.swimming { " swimming" } else { "" },
            if r.stepped_up { " stepped up" } else { "" },
        )
    }

    /// The summary at the end: final pose and the hash of every pose of the run.
    pub fn summary(&self) -> String {
        format!(
            "{} | landings {} (injurious {}), hurt by bodies {} | pose hash {:016x}",
            self.line(),
            self.landings,
            self.injuries,
            self.body_injuries,
            self.hash
        )
    }
}
