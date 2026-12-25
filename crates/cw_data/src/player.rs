//! The player body and its movement (`assets/data/player.ron`).
//!
//! Dimensions, mass and speeds of an adult human, with sources in the data file. The character
//! controller (`cw_physics::character`) reads them; no number of the body is hard-coded there.

use crate::error::DataError;
use crate::needs::NeedsData;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use thiserror::Error;

/// The body of the player.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BodyData {
    /// Width and depth of the collision box in metres.
    pub width_m: f32,
    /// Height of the collision box in metres.
    pub height_m: f32,
    /// Height of the eye above the feet in metres.
    pub eye_height_m: f32,
    /// Mass of the body in kg (without the inventory).
    pub mass_kg: f32,
    /// Effective density of the body for buoyancy in kg/m3 (see the data file: the
    /// uniform-prism model of the controller).
    pub density_kg_m3: f32,
}

/// How the body moves.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MovementData {
    /// Walking speed in m/s.
    pub walk_speed_m_s: f32,
    /// Sprinting speed as a multiple of the walking speed.
    #[serde(default = "sprint_speed_mult")]
    pub sprint_speed_mult: f32,
    /// Metabolic rate of sprinting as a multiple of walking's.
    #[serde(default = "sprint_energy_mult")]
    pub sprint_energy_mult: f32,
    /// Fraction of the energy store at or below which the body is too exhausted to sprint.
    #[serde(default = "sprint_min_energy_fraction")]
    pub sprint_min_energy_fraction: f32,
    /// Widening of the vertical field of view at a full sprint, in degrees.
    #[serde(default = "sprint_fov_kick_deg")]
    pub sprint_fov_kick_deg: f32,
    /// Acceleration of the walk on the ground in m/s2.
    #[serde(default = "ground_accel_m_s2")]
    pub ground_accel_m_s2: f32,
    /// Deceleration of the walk on the ground in m/s2.
    #[serde(default = "ground_decel_m_s2")]
    pub ground_decel_m_s2: f32,
    /// Overlap of a corner with the body's width up to which the walk slides past it, in metres.
    #[serde(default = "corner_slide_m")]
    pub corner_slide_m: f32,
    /// Height of the centre of mass gained by a standing jump in metres (the take-off speed is
    /// `sqrt(2 g h)`).
    pub jump_height_m: f32,
    /// Highest ledge climbed automatically while walking on the ground, in metres.
    pub step_up_height_m: f32,
    /// Swimming speed on the surface in m/s.
    pub swim_speed_m_s: f32,
    /// Speed of swimming up or down in m/s.
    pub swim_vertical_speed_m_s: f32,
}

impl MovementData {
    /// Sprinting speed in m/s.
    pub fn sprint_speed_m_s(&self) -> f32 {
        self.walk_speed_m_s * self.sprint_speed_mult
    }
}

const fn sprint_speed_mult() -> f32 {
    1.65
}
const fn sprint_energy_mult() -> f32 {
    2.4
}
const fn sprint_min_energy_fraction() -> f32 {
    0.05
}
const fn sprint_fov_kick_deg() -> f32 {
    6.0
}
const fn ground_accel_m_s2() -> f32 {
    10.0
}
const fn ground_decel_m_s2() -> f32 {
    14.0
}
const fn corner_slide_m() -> f32 {
    0.15
}

/// When the body is hurt.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InjuryData {
    /// Landing speed above which a fall injures, in m/s.
    pub fall_injury_speed_m_s: f32,
    /// Energy of a blunt impact (a body hitting the player, a crush) below which nothing is
    /// injured, in joules.
    pub impact_injury_energy_j: f32,
    /// Energy of a blunt impact at which the damage is the whole health, in joules. The damage
    /// grows in proportion to the energy above [`InjuryData::impact_injury_energy_j`]
    /// ([`InjuryData::damage_fraction`]).
    pub impact_lethal_energy_j: f32,
}

impl InjuryData {
    /// The damage of an impact of `energy_j` as a fraction of the whole health: zero up to the
    /// injury threshold, then proportional to the excess, one at the lethal energy. Not clamped:
    /// a value above one means more than a lethal blow (the health model clamps it).
    pub fn damage_fraction(&self, energy_j: f32) -> f32 {
        let excess = (energy_j - self.impact_injury_energy_j).max(0.0);
        excess / (self.impact_lethal_energy_j - self.impact_injury_energy_j)
    }
}

/// How the body meets rigid-body debris (task A2).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DebrisData {
    /// Heaviest body the player pushes aside, in kg. The character controller lets the player
    /// move through the bodies up to this mass (the kinematic capsule of the physics world
    /// pushes them); heavier bodies block, carry and crush the player.
    pub max_push_mass_kg: f32,
    /// Speed above which the capsule's motion is not passed on to the bodies it pushes, in
    /// m/s: a step-up or a push-out moves the player in one tick and must not fling a body.
    pub capsule_max_speed_m_s: f32,
}

/// What the player can carry (inventory, M6 task B).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CarryData {
    /// Total carried mass (materials and tools) above which walking slows, in kg. The speed
    /// falls linearly from full at this mass to zero at twice it.
    pub limit_kg: f32,
    /// Heaviest single object (a log, a rock that came loose) the player can pick up whole, in
    /// kg (ADR 0009). Heavier bodies must be cut smaller first.
    pub max_carry_kg: f32,
}

impl CarryData {
    /// The factor on the walking speed for a carried mass of `mass_kg`: 1 up to the limit,
    /// falling linearly to 0 at twice the limit.
    pub fn speed_factor(&self, mass_kg: f64) -> f32 {
        let limit = f64::from(self.limit_kg);
        (1.0 - (mass_kg - limit) / limit).clamp(0.0, 1.0) as f32
    }
}

/// Contents of `player.ron`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlayerData {
    /// The body.
    pub body: BodyData,
    /// Movement.
    pub movement: MovementData,
    /// Injuries.
    pub injury: InjuryData,
    /// Debris.
    pub debris: DebrisData,
    /// Carrying.
    pub carry: CarryData,
    /// Needs, health and death (task C).
    pub needs: NeedsData,
}

/// Errors loading the player data.
#[derive(Debug, Error)]
pub enum PlayerDataError {
    /// Reading or parsing the file failed.
    #[error(transparent)]
    Data(#[from] DataError),
    /// A value is out of its range.
    #[error("{} (player): {message}", file.display())]
    Invalid {
        /// The file.
        file: PathBuf,
        /// What is wrong.
        message: String,
    },
}

fn positive(name: &str, v: f32) -> Result<(), String> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(format!("{name} must be positive and finite, got {v}"))
    }
}

impl PlayerData {
    /// Checks every value against its physical range.
    pub fn validate(&self) -> Result<(), String> {
        let (b, m, i, d) = (&self.body, &self.movement, &self.injury, &self.debris);
        positive("body.width_m", b.width_m)?;
        positive("body.height_m", b.height_m)?;
        positive("body.eye_height_m", b.eye_height_m)?;
        positive("body.mass_kg", b.mass_kg)?;
        positive("body.density_kg_m3", b.density_kg_m3)?;
        positive("movement.walk_speed_m_s", m.walk_speed_m_s)?;
        positive("movement.sprint_speed_mult", m.sprint_speed_mult)?;
        positive("movement.sprint_energy_mult", m.sprint_energy_mult)?;
        positive("movement.ground_accel_m_s2", m.ground_accel_m_s2)?;
        positive("movement.ground_decel_m_s2", m.ground_decel_m_s2)?;
        positive("movement.jump_height_m", m.jump_height_m)?;
        positive("movement.step_up_height_m", m.step_up_height_m)?;
        positive("movement.swim_speed_m_s", m.swim_speed_m_s)?;
        positive(
            "movement.swim_vertical_speed_m_s",
            m.swim_vertical_speed_m_s,
        )?;
        positive("injury.fall_injury_speed_m_s", i.fall_injury_speed_m_s)?;
        positive("injury.impact_injury_energy_j", i.impact_injury_energy_j)?;
        positive("injury.impact_lethal_energy_j", i.impact_lethal_energy_j)?;
        positive("debris.max_push_mass_kg", d.max_push_mass_kg)?;
        positive("debris.capsule_max_speed_m_s", d.capsule_max_speed_m_s)?;
        positive("carry.limit_kg", self.carry.limit_kg)?;
        positive("carry.max_carry_kg", self.carry.max_carry_kg)?;
        if i.impact_lethal_energy_j <= i.impact_injury_energy_j {
            return Err("injury.impact_lethal_energy_j must exceed the injury energy".into());
        }
        if d.capsule_max_speed_m_s < m.sprint_speed_m_s() {
            return Err("debris.capsule_max_speed_m_s must not be below the sprint speed".into());
        }
        if b.width_m > 2.0 || b.height_m > 3.0 {
            return Err("the body box is larger than 2 m x 3 m".into());
        }
        self.needs.validate(i.fall_injury_speed_m_s)?;
        if b.eye_height_m >= b.height_m {
            return Err("body.eye_height_m must be below body.height_m".into());
        }
        if b.mass_kg > 300.0 {
            return Err("body.mass_kg above 300 kg".into());
        }
        if m.sprint_speed_mult < 1.0 || m.sprint_energy_mult < 1.0 {
            return Err("movement: sprinting must not be slower or easier than walking".into());
        }
        if !(0.0..1.0).contains(&m.sprint_min_energy_fraction) {
            return Err("movement.sprint_min_energy_fraction must be within 0..1".into());
        }
        if !(0.0..=30.0).contains(&m.sprint_fov_kick_deg) {
            return Err("movement.sprint_fov_kick_deg must be within 0..=30".into());
        }
        if !(0.0..=b.width_m * 0.5).contains(&m.corner_slide_m) {
            return Err("movement.corner_slide_m must be within half the body width".into());
        }
        if m.step_up_height_m >= b.height_m * 0.5 {
            return Err("movement.step_up_height_m must be below half the body height".into());
        }
        if m.jump_height_m > 3.0 || m.sprint_speed_m_s() > 20.0 {
            return Err("jump height above 3 m or sprint above 20 m/s".into());
        }
        Ok(())
    }

    /// Parses and validates RON text (`origin` only names the file in errors).
    pub fn parse(text: &str, origin: &Path) -> Result<Self, PlayerDataError> {
        let data: Self = ron::from_str(text).map_err(|source| DataError::Parse {
            path: origin.to_path_buf(),
            source: Box::new(source),
        })?;
        data.validate()
            .map_err(|message| PlayerDataError::Invalid {
                file: origin.to_path_buf(),
                message,
            })?;
        Ok(data)
    }

    /// Loads and validates a player file.
    pub fn load_file(path: &Path) -> Result<Self, PlayerDataError> {
        let text = std::fs::read_to_string(path).map_err(|source| DataError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::parse(&text, path)
    }

    /// Loads `assets/data/player.ron`.
    pub fn load_bundled() -> Result<Self, PlayerDataError> {
        Self::load_file(&crate::assets_dir().join("data").join("player.ron"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bundled_file_is_valid_and_damage_is_proportional_to_the_excess() {
        let data = PlayerData::load_bundled().expect("bundled player.ron");
        let i = data.injury;
        assert_eq!(i.damage_fraction(i.impact_injury_energy_j * 0.5), 0.0);
        assert_eq!(i.damage_fraction(i.impact_injury_energy_j), 0.0);
        assert!((i.damage_fraction(i.impact_lethal_energy_j) - 1.0).abs() < 1e-6);
        let mid = 0.5 * (i.impact_injury_energy_j + i.impact_lethal_energy_j);
        assert!((i.damage_fraction(mid) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn a_lethal_energy_not_above_the_injury_energy_is_rejected() {
        let mut data = PlayerData::load_bundled().expect("bundled player.ron");
        data.injury.impact_lethal_energy_j = data.injury.impact_injury_energy_j;
        assert!(data.validate().is_err());
    }
}
