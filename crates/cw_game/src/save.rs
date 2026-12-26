//! The player file: `player.ron` next to the world metadata, versioned.

use crate::inventory::InventorySave;
use crate::life::LifeSave;
use crate::player::Mode;
use cw_core::glam::{DVec3, Vec3};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use thiserror::Error;

/// File name inside the save directory.
pub const PLAYER_FILE: &str = "player.ron";
/// The version this build writes and the highest it reads. A new version needs a migration of
/// the older ones here. Version 2 (M6 task B) adds the inventory and the selection; a version 1
/// file has none of them and reads as an empty inventory (the fields have defaults). Version 3
/// (M6 task C) adds the life (needs, health, stashes, the spawn point); an older file has none
/// and starts a new life at the spawn point of the world. Version 4 (M6 task D) adds the gut,
/// the energy store and the residue to the needs, the crafting job to the inventory and the
/// waste flag to a stash; a version 3 file reads with an empty gut, a full store and no job.
/// Version 5 (R11 stage 3) adds the water in the clothes and the books of fire, drying and
/// roasting; an older file reads with dry clothes.
pub const PLAYER_FILE_VERSION: u32 = 5;

/// Errors reading or writing the player file.
#[derive(Debug, Error)]
pub enum PlayerFileError {
    /// The file could not be read or written.
    #[error("cannot access {}: {source}", path.display())]
    Io {
        /// The file.
        path: PathBuf,
        /// Underlying error.
        source: std::io::Error,
    },
    /// The file is not valid RON for the schema.
    #[error("cannot parse {}: {message}", path.display())]
    Parse {
        /// The file.
        path: PathBuf,
        /// What the parser said.
        message: String,
    },
    /// The file was written by a newer build.
    #[error("{} has version {found}, this build reads up to {supported}", path.display())]
    Version {
        /// The file.
        path: PathBuf,
        /// Version found.
        found: u32,
        /// Highest version this build reads.
        supported: u32,
    },
    /// A number in the file is not finite.
    #[error("{} holds a value that is not finite", path.display())]
    NotFinite {
        /// The file.
        path: PathBuf,
    },
}

/// Contents of `player.ron`. Position and velocity of the body, the mode, and the view angles.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlayerSave {
    /// Format version, see [`PLAYER_FILE_VERSION`].
    pub version: u32,
    /// The mode the player was in.
    pub mode: Mode,
    /// Centre of the feet in world metres.
    pub position_m: [f64; 3],
    /// Velocity in m/s.
    pub velocity_m_s: [f32; 3],
    /// Yaw of the view in degrees.
    pub yaw_deg: f32,
    /// Pitch of the view in degrees.
    pub pitch_deg: f32,
    /// What the player carries (version 2; empty in a version 1 file).
    #[serde(default)]
    pub inventory: InventorySave,
    /// Index of the tool in hand among the inventory's tools; none is the bare hand.
    #[serde(default)]
    pub active_tool: Option<usize>,
    /// Name of the material that placing uses.
    #[serde(default)]
    pub selected_material: Option<String>,
    /// Needs, health, stashes and the spawn point (version 3; absent in older files).
    #[serde(default)]
    pub life: Option<LifeSave>,
}

/// Reads only the version, so a newer file with a different layout reports its version instead
/// of a confusing parse error.
#[derive(Deserialize)]
struct VersionProbe {
    version: u32,
}

impl PlayerSave {
    /// A file for the current version.
    pub fn new(
        mode: Mode,
        position_m: DVec3,
        velocity_m_s: Vec3,
        yaw_deg: f32,
        pitch_deg: f32,
    ) -> Self {
        Self {
            version: PLAYER_FILE_VERSION,
            mode,
            position_m: position_m.to_array(),
            velocity_m_s: velocity_m_s.to_array(),
            yaw_deg,
            pitch_deg,
            inventory: InventorySave::default(),
            active_tool: None,
            selected_material: None,
            life: None,
        }
    }

    /// Path of the player file in a save directory.
    pub fn path(dir: &Path) -> PathBuf {
        dir.join(PLAYER_FILE)
    }

    fn finite(&self) -> bool {
        self.position_m.iter().all(|v| v.is_finite())
            && self.velocity_m_s.iter().all(|v| v.is_finite())
            && self.yaw_deg.is_finite()
            && self.pitch_deg.is_finite()
            && self.life.as_ref().is_none_or(|l| {
                l.needs.core_k.is_finite()
                    && l.health_hp.is_finite()
                    && l.spawn_point_m.iter().all(|v| v.is_finite())
                    && l.stashes
                        .iter()
                        .all(|s| s.position_m.iter().all(|v| v.is_finite()))
            })
    }

    /// Writes the file atomically (a crash never leaves half a file).
    pub fn write(&self, dir: &Path) -> Result<(), PlayerFileError> {
        let path = Self::path(dir);
        let text =
            ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default()).map_err(|e| {
                PlayerFileError::Parse {
                    path: path.clone(),
                    message: e.to_string(),
                }
            })?;
        let tmp = path.with_extension("ron.tmp");
        let io = |p: &Path| {
            let p = p.to_path_buf();
            move |source| PlayerFileError::Io { path: p, source }
        };
        std::fs::write(&tmp, text).map_err(io(&tmp))?;
        std::fs::rename(&tmp, &path).map_err(io(&path))
    }

    /// Reads the player file of a save directory. `Ok(None)` when there is none (a world from
    /// before the player existed: the caller starts a new player at the spawn point).
    pub fn read(dir: &Path) -> Result<Option<Self>, PlayerFileError> {
        let path = Self::path(dir);
        let text = match std::fs::read_to_string(&path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(source) => return Err(PlayerFileError::Io { path, source }),
        };
        Self::parse(&text, &path).map(Some)
    }

    /// Parses the text of a player file (`origin` names it in errors).
    pub fn parse(text: &str, origin: &Path) -> Result<Self, PlayerFileError> {
        let parse_error = |e: ron::error::SpannedError| PlayerFileError::Parse {
            path: origin.to_path_buf(),
            message: e.to_string(),
        };
        let probe: VersionProbe = ron::from_str(text).map_err(parse_error)?;
        if probe.version > PLAYER_FILE_VERSION {
            return Err(PlayerFileError::Version {
                path: origin.to_path_buf(),
                found: probe.version,
                supported: PLAYER_FILE_VERSION,
            });
        }
        let save: Self = ron::from_str(text).map_err(parse_error)?;
        if !save.finite() {
            return Err(PlayerFileError::NotFinite {
                path: origin.to_path_buf(),
            });
        }
        Ok(save)
    }
}
