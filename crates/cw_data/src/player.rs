//! The player body and its movement (`assets/data/player.ron`).
//!
//! Dimensions, mass and speeds of an adult human, with sources in the data file. The character
//! controller (`cw_physics::character`) reads them; no number of the body is hard-coded there.

use crate::error::DataError;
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
    /// Sprinting speed in m/s.
    pub sprint_speed_m_s: f32,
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

/// When the body is hurt.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InjuryData {
    /// Landing speed above which a fall injures, in m/s.
    pub fall_injury_speed_m_s: f32,
}

/// Contents of `player.ron`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlayerData {
    /// The body.
    pub body: BodyData,
    /// Movement.
    pub movement: MovementData,
    /// Injuries.
    pub injury: InjuryData,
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
        let (b, m, i) = (&self.body, &self.movement, &self.injury);
        positive("body.width_m", b.width_m)?;
        positive("body.height_m", b.height_m)?;
        positive("body.eye_height_m", b.eye_height_m)?;
        positive("body.mass_kg", b.mass_kg)?;
        positive("body.density_kg_m3", b.density_kg_m3)?;
        positive("movement.walk_speed_m_s", m.walk_speed_m_s)?;
        positive("movement.sprint_speed_m_s", m.sprint_speed_m_s)?;
        positive("movement.jump_height_m", m.jump_height_m)?;
        positive("movement.step_up_height_m", m.step_up_height_m)?;
        positive("movement.swim_speed_m_s", m.swim_speed_m_s)?;
        positive(
            "movement.swim_vertical_speed_m_s",
            m.swim_vertical_speed_m_s,
        )?;
        positive("injury.fall_injury_speed_m_s", i.fall_injury_speed_m_s)?;
        if b.width_m > 2.0 || b.height_m > 3.0 {
            return Err("the body box is larger than 2 m x 3 m".into());
        }
        if b.eye_height_m >= b.height_m {
            return Err("body.eye_height_m must be below body.height_m".into());
        }
        if b.mass_kg > 300.0 {
            return Err("body.mass_kg above 300 kg".into());
        }
        if m.sprint_speed_m_s < m.walk_speed_m_s {
            return Err("movement.sprint_speed_m_s must not be below the walking speed".into());
        }
        if m.step_up_height_m >= b.height_m * 0.5 {
            return Err("movement.step_up_height_m must be below half the body height".into());
        }
        if m.jump_height_m > 3.0 || m.sprint_speed_m_s > 20.0 {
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
