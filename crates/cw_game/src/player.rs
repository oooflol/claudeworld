//! The player: body, mode and per-tick input.

use crate::save::PlayerSave;
use cw_core::glam::{DVec3, Vec2, Vec3};
use cw_data::{InjuryData, PlayerData};
use cw_physics::{
    BodyObstacle, CharacterInput, CharacterParams, CharacterState, MaterialClasses, PlayerCapsule,
    PlayerHit, StepReport, WaterPort, step_character,
};
use cw_voxel::VoxelWorld;
use serde::{Deserialize, Serialize};

/// A landing slower than this is not reported as an event, in m/s (stepping off a kerb, a
/// jump of a few centimetres).
pub const LANDING_REPORT_MIN_M_S: f32 = 1.0;

/// How the player moves through the world.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mode {
    /// A body with a character controller: gravity, collision, swimming. The default of a
    /// survival world.
    Survival,
    /// The free camera with the debug brush, for development. Suspends needs and damage.
    Fly,
}

/// What the player asks for during one tick. The app samples it once per frame and applies it
/// at the next tick, so the same inputs give the same world.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlayerInput {
    /// Forward (+1) or back (-1) along the view direction on the ground plane.
    pub forward: f32,
    /// Right (+1) or left (-1) of the view direction.
    pub right: f32,
    /// Yaw of the view in radians: 0 looks along +z, positive turns towards +x.
    pub yaw_rad: f32,
    /// Move at sprint speed.
    pub sprint: bool,
    /// Jump, or swim up.
    pub jump: bool,
    /// Swim down.
    pub swim_down: bool,
}

impl PlayerInput {
    /// The controller input: the keys turned into a world direction by the yaw.
    pub fn to_character(&self) -> CharacterInput {
        let (s, c) = self.yaw_rad.sin_cos();
        // Forward is (sin, cos); right is forward x up, which is (-cos, sin) on the plane.
        let wish = Vec2::new(s, c) * self.forward + Vec2::new(-c, s) * self.right;
        CharacterInput {
            wish,
            sprint: self.sprint,
            jump: self.jump,
            swim_down: self.swim_down,
        }
    }
}

/// What hurt the player in a blunt impact.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InjuryCause {
    /// A body hit the player (a falling block, a rolling boulder).
    Impact {
        /// Mass of the body in kg.
        body_mass_kg: f32,
    },
    /// A body pinned the player against the world.
    Crush {
        /// Mass of the body in kg.
        body_mass_kg: f32,
    },
}

/// Something that happened to the player during a tick, for the health model of task C and the
/// sounds later.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PlayerEvent {
    /// Blunt injury from debris: the energy absorbed is above the injury threshold of the data
    /// (`injury.impact_injury_energy_j`). Falls are [`PlayerEvent::Landed`].
    Injured {
        /// Energy the contact absorbed in joules.
        energy_j: f32,
        /// The damage as a fraction of the whole health (`InjuryData::damage_fraction`, not
        /// clamped: above one is more than a lethal blow).
        damage_fraction: f32,
        /// What hurt the player.
        cause: InjuryCause,
    },
    /// The body landed. `injurious` when the speed is above the data's fall injury speed.
    Landed {
        /// Vertical speed at contact in m/s.
        impact_speed_m_s: f32,
        /// Above `injury.fall_injury_speed_m_s`.
        injurious: bool,
    },
}

/// The player: a body, a mode and the data that shaped the body.
#[derive(Clone, Debug)]
pub struct Player {
    mode: Mode,
    body: CharacterState,
    previous_position_m: DVec3,
    params: CharacterParams,
    injury: InjuryData,
    capsule_max_speed_m_s: f32,
    report: StepReport,
    events: Vec<PlayerEvent>,
}

impl Player {
    /// A player with the feet at `feet_m`, at rest (it settles on the ground as soon as the
    /// chunks under it are loaded).
    pub fn new(data: &PlayerData, feet_m: DVec3, mode: Mode) -> Self {
        Self {
            mode,
            body: CharacterState::new(feet_m),
            previous_position_m: feet_m,
            params: CharacterParams::from_data(data),
            injury: data.injury,
            capsule_max_speed_m_s: data.debris.capsule_max_speed_m_s,
            report: StepReport::default(),
            events: Vec::new(),
        }
    }

    /// A player restored from its file.
    pub fn from_save(data: &PlayerData, save: &PlayerSave) -> Self {
        let mut p = Self::new(data, DVec3::from_array(save.position_m), save.mode);
        p.body.velocity_m_s = Vec3::from_array(save.velocity_m_s);
        p
    }

    /// The state to write to the player file; `yaw_deg` and `pitch_deg` are the view, which the
    /// camera owns.
    pub fn to_save(&self, yaw_deg: f32, pitch_deg: f32) -> PlayerSave {
        PlayerSave::new(
            self.mode,
            self.body.position_m,
            self.body.velocity_m_s,
            yaw_deg,
            pitch_deg,
        )
    }

    /// The current mode.
    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// The body state (feet position, velocity, grounded).
    pub fn body(&self) -> &CharacterState {
        &self.body
    }

    /// Dimensions and speeds of the body.
    pub fn params(&self) -> &CharacterParams {
        &self.params
    }

    /// What the last tick reported (immersion, ground material, frozen).
    pub fn report(&self) -> &StepReport {
        &self.report
    }

    /// Eye position at the last tick.
    pub fn eye_m(&self) -> DVec3 {
        self.body.eye_m(&self.params)
    }

    /// Eye position `alpha` (0 to 1) of the way from the previous tick to the last one, for
    /// drawing between ticks.
    pub fn eye_interpolated_m(&self, alpha: f32) -> DVec3 {
        let feet = self
            .previous_position_m
            .lerp(self.body.position_m, f64::from(alpha.clamp(0.0, 1.0)));
        feet + DVec3::new(0.0, self.params.eye_height_m, 0.0)
    }

    /// Switches to the other mode. Entering fly mode keeps the body where it is; entering
    /// survival mode drops the body from where the camera is (`eye_m`), at rest.
    pub fn toggle_mode(&mut self, eye_m: DVec3) {
        match self.mode {
            Mode::Survival => self.mode = Mode::Fly,
            Mode::Fly => {
                self.mode = Mode::Survival;
                let feet = eye_m - DVec3::new(0.0, self.params.eye_height_m, 0.0);
                self.body = CharacterState::new(feet);
                self.previous_position_m = feet;
            }
        }
    }

    /// In fly mode: keeps the body under the camera, so a save and a switch to survival start
    /// from where the camera is.
    pub fn follow_camera(&mut self, eye_m: DVec3) {
        let feet = eye_m - DVec3::new(0.0, self.params.eye_height_m, 0.0);
        self.body.position_m = feet;
        self.previous_position_m = feet;
    }

    /// The player's capsule for the physics world (survival mode only; the pose after the last
    /// tick, which the physics world uses in its next tick).
    pub fn capsule(&self) -> Option<PlayerCapsule> {
        (self.mode == Mode::Survival).then_some(PlayerCapsule {
            feet_m: self.body.position_m,
            radius_m: self.params.half_width_m as f32,
            height_m: self.params.height_m as f32,
            max_speed_m_s: self.capsule_max_speed_m_s,
        })
    }

    /// Takes the hits of bodies on the capsule (`PlayerHit`, from the physics world): those with
    /// an energy above the injury threshold become [`PlayerEvent::Injured`]. Nothing happens in
    /// fly mode (damage is suspended).
    pub fn apply_hits(&mut self, hits: &[PlayerHit]) {
        if self.mode != Mode::Survival {
            return;
        }
        for hit in hits {
            if hit.energy_j >= self.injury.impact_injury_energy_j {
                self.events.push(PlayerEvent::Injured {
                    energy_j: hit.energy_j,
                    damage_fraction: self.injury.damage_fraction(hit.energy_j),
                    cause: InjuryCause::Impact {
                        body_mass_kg: hit.mass_kg,
                    },
                });
            }
        }
    }

    /// One 20 Hz tick. Does nothing in fly mode. `bodies` are the rigid bodies near the player
    /// after the tick's physics step (the controller treats the heavy ones as obstacles, see
    /// `cw_physics::character`). The events of the tick are kept until [`Player::take_events`].
    pub fn tick(
        &mut self,
        input: &PlayerInput,
        world: &VoxelWorld,
        classes: &MaterialClasses,
        water: &dyn WaterPort,
        bodies: &[BodyObstacle],
        dt_s: f32,
    ) {
        self.previous_position_m = self.body.position_m;
        if self.mode != Mode::Survival {
            return;
        }
        self.report = step_character(
            &mut self.body,
            &input.to_character(),
            &self.params,
            world,
            classes,
            water,
            bodies,
            dt_s,
        );
        if let Some(speed) = self.report.impact_speed_m_s
            && speed >= LANDING_REPORT_MIN_M_S
        {
            self.events.push(PlayerEvent::Landed {
                impact_speed_m_s: speed,
                injurious: speed > self.injury.fall_injury_speed_m_s,
            });
        }
        if let Some(crush) = self.report.crush
            && crush.energy_j >= self.injury.impact_injury_energy_j
        {
            self.events.push(PlayerEvent::Injured {
                energy_j: crush.energy_j,
                damage_fraction: self.injury.damage_fraction(crush.energy_j),
                cause: InjuryCause::Crush {
                    body_mass_kg: crush.mass_kg,
                },
            });
        }
    }

    /// The events since the last call, oldest first.
    pub fn take_events(&mut self) -> Vec<PlayerEvent> {
        std::mem::take(&mut self.events)
    }

    /// A hash of the mode and the exact pose, for determinism tests.
    pub fn pose_hash(&self) -> u64 {
        self.body.pose_hash() ^ u64::from(self.mode == Mode::Fly)
    }
}
