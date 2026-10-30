//! `meta.ron`: save-wide metadata.

use cw_core::time::SimTick;
use serde::{Deserialize, Serialize};

/// The `meta.ron` format version written by this build (and the highest one it reads).
pub const META_FORMAT_VERSION: u32 = 1;

/// Contents of `<save>/meta.ron`.
///
/// `materials` is the save's material table: the index of a name is the *file id* used inside
/// region files. The table is append-only, so file ids never change once a save exists.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SaveMeta {
    /// Save format version (see the crate README for migration rules).
    pub format_version: u32,
    /// Opaque world configuration (seed, size, sea level, ...) owned by the caller.
    pub world_config: ron::Value,
    /// Simulation tick at which the world was created.
    pub created_tick: SimTick,
    /// Simulation tick at which the save was last written.
    pub last_saved_tick: SimTick,
    /// Material names; index = file id.
    pub materials: Vec<String>,
}

impl SaveMeta {
    /// Metadata for a new world created at tick 0. `materials` is filled in by
    /// [`WorldSave::create`](crate::WorldSave::create).
    pub fn new(world_config: ron::Value) -> Self {
        Self {
            format_version: META_FORMAT_VERSION,
            world_config,
            created_tick: SimTick(0),
            last_saved_tick: SimTick(0),
            materials: Vec::new(),
        }
    }
}

/// Reads only the version field, so a newer file with a different layout still reports its
/// version instead of a confusing parse error.
#[derive(Deserialize)]
pub(crate) struct VersionProbe {
    pub format_version: u32,
}
