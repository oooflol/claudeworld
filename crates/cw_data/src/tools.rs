//! Tools and the hand (`assets/data/tools.ron`, M6 task B).
//!
//! A tool is made of a head and a handle, each a material named either directly or by a tag
//! (`Tag("stone")`: any solid material that carries the tag). The hardness of a tool is the
//! `hardness_mohs` of its head material, so one tool definition gives a harder or softer tool
//! depending on the material it is made of. The code never names a material: it reads the
//! role, the tags and the properties.

use crate::error::DataError;
use crate::material::{Material, Phase};
use crate::registry::MaterialRegistry;
use cw_core::ids::MaterialId;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Which materials may fill a part of a tool.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MaterialRole {
    /// Exactly this material (by name).
    Material(String),
    /// Any solid material that carries this tag.
    Tag(String),
}

impl MaterialRole {
    /// Whether `material` can fill this role. Only solids and loose grains can (a tool part has
    /// a hardness): a solid is worked as it is, and the grains are the pebbles and cobbles of a
    /// granular material that is knapped (gravel), whose hardness is that of the stones.
    pub fn matches(&self, material: &Material) -> bool {
        matches!(material.phase, Phase::Solid | Phase::Granular)
            && match self {
                Self::Material(name) => &material.name == name,
                Self::Tag(tag) => material.tags.iter().any(|t| t == tag),
            }
    }
}

fn one_voxel() -> (u8, u8, u8) {
    (1, 1, 1)
}

/// What using a tool does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ToolAction {
    /// The tool digs where the crosshair points (the dig button).
    #[default]
    Dig,
    /// The tool lights the voxel at the crosshair through the fire's ignition request (the dig
    /// button). It digs nothing: its dig rate and footprint are not used.
    Ignite,
}

/// The bare hand: the tool a player has when nothing else is selected.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HandDef {
    /// Hardness on the Mohs scale: a solid harder than this cannot be dug by hand.
    pub hardness_mohs: f32,
    /// Dig rate on soft material in kg/s.
    pub dig_rate_kg_s: f32,
    /// Reach from the eye in metres.
    pub reach_m: f32,
}

/// A tool definition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolDef {
    /// Stable snake_case key.
    pub name: String,
    /// Name shown to the player.
    pub display_name: String,
    /// What the head may be made of; its `hardness_mohs` is the hardness of the tool.
    pub head: MaterialRole,
    /// Mass of the head in kg.
    pub head_mass_kg: f32,
    /// What the handle may be made of.
    pub handle: MaterialRole,
    /// Mass of the handle in kg.
    pub handle_mass_kg: f32,
    /// Dig rate on soft material (granular, or a solid of hardness near zero) in kg/s.
    pub dig_rate_kg_s: f32,
    /// Reach from the eye in metres.
    pub reach_m: f32,
    /// Voxels taken by one dig: two sides in the plane of the face that was hit and the depth
    /// into the material. `(2, 2, 1)` is a shovel.
    #[serde(default = "one_voxel")]
    pub footprint_voxels: (u8, u8, u8),
    /// What the dig button does with the tool in hand.
    #[serde(default)]
    pub action: ToolAction,
    /// A chopping tool (ADR 0009): instead of its footprint, one stroke cuts the voxels of the
    /// hit voxel's material whose centres lie within this radius of the hit point (an axe on a
    /// trunk); on a rigid body it digs the same sphere out of the body. Metres.
    #[serde(default)]
    pub chop_radius_m: Option<f32>,
    /// Work the tool can do before it breaks, in joules (see [`WearData`]); absent: it does not
    /// wear.
    #[serde(default)]
    pub durability_j: Option<f32>,
}

/// How much of a tool's durability its work takes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WearData {
    /// Joules per kg and Mohs of a solid that is cut.
    pub solid_j_per_kg_mohs: f32,
    /// Joules per kg of a granular material that is scooped.
    pub granular_j_per_kg: f32,
}

impl Default for WearData {
    fn default() -> Self {
        Self {
            solid_j_per_kg_mohs: 2.0,
            granular_j_per_kg: 1.0,
        }
    }
}

impl WearData {
    /// Durability taken by digging `mass_kg` of `material`, in joules (none by liquids and
    /// gases, which are not dug).
    pub fn work_j(&self, material: &Material, mass_kg: f64) -> f64 {
        let per_kg = match material.phase {
            Phase::Solid => self.solid_j_per_kg_mohs * material.hardness_mohs.unwrap_or(0.0),
            Phase::Granular => self.granular_j_per_kg,
            Phase::Liquid | Phase::Gas => 0.0,
        };
        mass_kg * f64::from(per_kg)
    }
}

/// Contents of `tools.ron`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolsData {
    /// Game time factor of digging: the physical dig rates are multiplied by it, as the needs'
    /// rates are by the day length factor (M6 decision 1: a 40-minute day, factor 36).
    pub game_time_factor: f32,
    /// What work wears the tools.
    #[serde(default)]
    pub wear: WearData,
    /// The hand.
    pub hand: HandDef,
    /// The tools, in the order of the file.
    pub tools: Vec<ToolDef>,
}

/// Errors loading the tool data.
#[derive(Debug, Error)]
pub enum ToolsError {
    /// Reading or parsing the file failed.
    #[error(transparent)]
    Data(#[from] DataError),
    /// A value is out of its range or a role matches nothing.
    #[error("{} (tools): {message}", file.display())]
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

/// Largest footprint side or depth in voxels (a shovel is 2).
pub const MAX_FOOTPRINT_VOXELS: u8 = 8;
/// Smallest chop radius in metres (half a voxel: one voxel per stroke at least).
pub const MIN_CHOP_RADIUS_M: f32 = 0.05;
/// Largest chop radius in metres.
pub const MAX_CHOP_RADIUS_M: f32 = 0.5;

impl ToolsData {
    /// Checks every value, and that each role matches at least one material of `materials`.
    pub fn validate(&self, materials: &MaterialRegistry) -> Result<(), String> {
        let h = &self.hand;
        positive("hand.hardness_mohs", h.hardness_mohs)?;
        positive("game_time_factor", self.game_time_factor)?;
        positive("hand.dig_rate_kg_s", h.dig_rate_kg_s)?;
        positive("hand.reach_m", h.reach_m)?;
        positive("wear.solid_j_per_kg_mohs", self.wear.solid_j_per_kg_mohs)?;
        positive("wear.granular_j_per_kg", self.wear.granular_j_per_kg)?;
        let mut seen: Vec<&str> = Vec::new();
        for t in &self.tools {
            let n = &t.name;
            if n.is_empty() || !n.chars().all(|c| c.is_ascii_lowercase() || c == '_') {
                return Err(format!("tool name `{n}` is not snake_case"));
            }
            if seen.contains(&n.as_str()) {
                return Err(format!("tool `{n}` is defined twice"));
            }
            seen.push(n);
            positive(&format!("{n}.head_mass_kg"), t.head_mass_kg)?;
            positive(&format!("{n}.handle_mass_kg"), t.handle_mass_kg)?;
            positive(&format!("{n}.dig_rate_kg_s"), t.dig_rate_kg_s)?;
            positive(&format!("{n}.reach_m"), t.reach_m)?;
            if let Some(j) = t.durability_j {
                positive(&format!("{n}.durability_j"), j)?;
            }
            let (a, b, d) = t.footprint_voxels;
            if [a, b, d]
                .iter()
                .any(|&s| s == 0 || s > MAX_FOOTPRINT_VOXELS)
            {
                return Err(format!(
                    "{n}.footprint_voxels must be within 1..={MAX_FOOTPRINT_VOXELS}"
                ));
            }
            if let Some(r) = t.chop_radius_m
                && !(r.is_finite() && (MIN_CHOP_RADIUS_M..=MAX_CHOP_RADIUS_M).contains(&r))
            {
                return Err(format!(
                    "{n}.chop_radius_m must be within {MIN_CHOP_RADIUS_M}..={MAX_CHOP_RADIUS_M} m, got {r}"
                ));
            }
            for (part, role) in [("head", &t.head), ("handle", &t.handle)] {
                let mut candidates = materials.iter().filter(|(_, m)| role.matches(m));
                match candidates.next() {
                    None => {
                        return Err(format!("{n}.{part} {role:?} matches no solid material"));
                    }
                    Some(_) if part == "head" => {
                        if materials
                            .iter()
                            .filter(|(_, m)| role.matches(m))
                            .any(|(_, m)| m.hardness_mohs.is_none_or(|h| h <= 0.0))
                        {
                            return Err(format!(
                                "{n}.head {role:?} matches a material without a positive hardness"
                            ));
                        }
                    }
                    Some(_) => {}
                }
            }
        }
        Ok(())
    }

    /// Parses and validates RON text (`origin` only names the file in errors).
    pub fn parse(
        text: &str,
        origin: &Path,
        materials: &MaterialRegistry,
    ) -> Result<Self, ToolsError> {
        let data: Self = ron::from_str(text).map_err(|source| DataError::Parse {
            path: origin.to_path_buf(),
            source: Box::new(source),
        })?;
        data.validate(materials)
            .map_err(|message| ToolsError::Invalid {
                file: origin.to_path_buf(),
                message,
            })?;
        Ok(data)
    }

    /// Loads and validates a tools file.
    pub fn load_file(path: &Path, materials: &MaterialRegistry) -> Result<Self, ToolsError> {
        let text = std::fs::read_to_string(path).map_err(|source| DataError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::parse(&text, path, materials)
    }

    /// Loads `assets/data/tools.ron`.
    pub fn load_bundled(materials: &MaterialRegistry) -> Result<Self, ToolsError> {
        Self::load_file(
            &crate::assets_dir().join("data").join("tools.ron"),
            materials,
        )
    }

    /// The tool called `name`.
    pub fn tool(&self, name: &str) -> Option<&ToolDef> {
        self.tools.iter().find(|t| t.name == name)
    }

    /// The materials that can be the head of `tool`, in id order.
    pub fn head_candidates(&self, tool: &ToolDef, materials: &MaterialRegistry) -> Vec<MaterialId> {
        materials
            .iter()
            .filter(|(_, m)| tool.head.matches(m))
            .map(|(id, _)| id)
            .collect()
    }
}
