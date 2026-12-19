//! Recipes for crafting by hand (`assets/data/recipes.ron`, M6 task D).
//!
//! A recipe takes masses of materials from the inventory over time and gives one thing back: a
//! tool, or a mass of a material. Each input names its material by name or by tag (a
//! [`MaterialRole`], as the parts of a tool do) and a mass in kg; the code reads roles and
//! properties, never a material. Crafting is exact: the inputs of a tool recipe become the parts
//! of the tool at exactly the masses given, and a recipe that makes a material gives back exactly
//! the mass it took, so the inventory's ledger closes.

use crate::error::DataError;
use crate::registry::MaterialRegistry;
use crate::tools::{MaterialRole, ToolsData};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Which part of a tool an input becomes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PartKind {
    /// The working end of the tool (its material gives the tool's hardness).
    Head,
    /// The handle.
    Handle,
}

/// What a recipe makes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RecipeOutput {
    /// A tool of the definition of that name in `tools.ron`. The inputs are its parts: one
    /// `Head` and one `Handle`, each a role equal to the tool's own and of the tool's mass.
    Tool(String),
    /// A mass of the material of that name, equal to the mass of all the inputs (matter is
    /// neither made nor lost). The inputs have no `part`.
    Material(String),
    /// A placeable machine of the definition of that name in `machines.ron`. The inputs become
    /// its held wall materials until placed. The inputs have no `part`.
    Machine(String),
}

/// What the recipe times mean.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RecipeTime {
    /// Seconds of real work, which the game runs at game time: a recipe takes its time divided
    /// by `ToolsData::game_time_factor` (the day length factor, as digging does, M6 decision 5).
    Physical,
    /// Seconds of game time, as they are.
    Game,
}

/// One input of a recipe.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecipeInput {
    /// The part of the tool this becomes (tool recipes only).
    #[serde(default)]
    pub part: Option<PartKind>,
    /// What it may be made of.
    pub what: MaterialRole,
    /// Mass in kg.
    pub mass_kg: f32,
}

/// A recipe.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecipeDef {
    /// Stable snake_case key.
    pub name: String,
    /// Name shown to the player.
    pub display_name: String,
    /// What it takes.
    pub inputs: Vec<RecipeInput>,
    /// What it makes.
    pub output: RecipeOutput,
    /// How long it takes, in seconds (see [`RecipesData::time`]).
    pub time_s: f32,
}

/// Contents of `recipes.ron`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecipesData {
    /// What `time_s` of every recipe means.
    pub time: RecipeTime,
    /// The recipes, in the order of the file.
    pub recipes: Vec<RecipeDef>,
}

/// Errors loading the recipes.
#[derive(Debug, Error)]
pub enum RecipesError {
    /// Reading or parsing the file failed.
    #[error(transparent)]
    Data(#[from] DataError),
    /// A recipe is wrong.
    #[error("{} (recipe `{recipe}`): {message}", file.display())]
    Invalid {
        /// The file.
        file: PathBuf,
        /// The recipe.
        recipe: String,
        /// What is wrong.
        message: String,
    },
}

/// Largest mass of one input in kg (a sanity bound on the data: hand-crafting stays in hands).
const MAX_INPUT_KG: f32 = 50.0;

fn kg_to_mg(kg: f32) -> u64 {
    (f64::from(kg) * 1.0e6).round() as u64
}

impl RecipeDef {
    /// The mass of an input in milligrams (an integer: the inventory counts in mg).
    pub fn input_mg(input: &RecipeInput) -> u64 {
        kg_to_mg(input.mass_kg)
    }

    fn validate(&self, materials: &MaterialRegistry, tools: &ToolsData) -> Result<(), String> {
        if self.name.is_empty()
            || !self
                .name
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        {
            return Err("name is not snake_case".into());
        }
        if !(self.time_s.is_finite() && self.time_s > 0.0) {
            return Err(format!("time_s must be positive, got {}", self.time_s));
        }
        if self.inputs.is_empty() {
            return Err("has no inputs".into());
        }
        for i in &self.inputs {
            if !(i.mass_kg.is_finite() && i.mass_kg > 0.0 && i.mass_kg <= MAX_INPUT_KG) {
                return Err(format!(
                    "input mass must be within (0, {MAX_INPUT_KG}] kg, got {}",
                    i.mass_kg
                ));
            }
            if Self::input_mg(i) == 0 {
                return Err("an input is below one milligram".into());
            }
            let matches_something = materials.iter().any(|(id, m)| {
                id != cw_core::ids::MaterialId::AIR
                    && match &i.what {
                        MaterialRole::Material(n) => &m.name == n,
                        MaterialRole::Tag(t) => m.tags.iter().any(|x| x == t),
                    }
            });
            if !matches_something {
                return Err(format!("input {:?} matches no material", i.what));
            }
        }
        match &self.output {
            RecipeOutput::Tool(name) => {
                let def = tools
                    .tool(name)
                    .ok_or_else(|| format!("output tool `{name}` is not in tools.ron"))?;
                if self.inputs.len() != 2 {
                    return Err("a tool recipe has two inputs, a head and a handle".into());
                }
                for (kind, role, mass_kg) in [
                    (PartKind::Head, &def.head, def.head_mass_kg),
                    (PartKind::Handle, &def.handle, def.handle_mass_kg),
                ] {
                    let mut with_part = self.inputs.iter().filter(|i| i.part == Some(kind));
                    let (Some(input), None) = (with_part.next(), with_part.next()) else {
                        return Err(format!("needs exactly one input for the {kind:?}"));
                    };
                    if &input.what != role {
                        return Err(format!(
                            "the {kind:?} input {:?} is not the role {role:?} of the tool",
                            input.what
                        ));
                    }
                    if Self::input_mg(input) != kg_to_mg(mass_kg) {
                        return Err(format!(
                            "the {kind:?} input is {} kg, the tool is made of {mass_kg} kg",
                            input.mass_kg
                        ));
                    }
                }
            }
            RecipeOutput::Material(name) => {
                if materials.id_of(name).is_none() {
                    return Err(format!("output material `{name}` does not exist"));
                }
                if self.inputs.iter().any(|i| i.part.is_some()) {
                    return Err("a material recipe has no tool parts".into());
                }
            }
            RecipeOutput::Machine(name) => {
                if name.is_empty()
                    || !name
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
                {
                    return Err(format!("output machine `{name}` must be snake_case"));
                }
                if self.inputs.iter().any(|i| i.part.is_some()) {
                    return Err("a machine recipe has no tool parts".into());
                }
            }
        }
        Ok(())
    }

    /// Total mass of the inputs in milligrams.
    pub fn input_total_mg(&self) -> u64 {
        self.inputs.iter().map(Self::input_mg).sum()
    }
}

impl RecipesData {
    /// Checks every recipe against the materials and the tools.
    pub fn validate(&self, materials: &MaterialRegistry, tools: &ToolsData) -> Result<(), String> {
        let mut seen: Vec<&str> = Vec::new();
        for r in &self.recipes {
            r.validate(materials, tools)
                .map_err(|m| format!("recipe `{}`: {m}", r.name))?;
            if seen.contains(&r.name.as_str()) {
                return Err(format!("recipe `{}` is defined twice", r.name));
            }
            seen.push(&r.name);
        }
        Ok(())
    }

    /// Checks every `RecipeOutput::Machine` against `machines`.
    pub fn validate_machines(&self, machines: &crate::MachineRegistry) -> Result<(), String> {
        for r in &self.recipes {
            if let RecipeOutput::Machine(name) = &r.output
                && machines.get(name).is_none()
            {
                return Err(format!(
                    "recipe `{}`: output machine `{name}` is not in machines.ron",
                    r.name
                ));
            }
        }
        Ok(())
    }

    /// Parses and validates RON text (`origin` only names the file in errors).
    pub fn parse(
        text: &str,
        origin: &Path,
        materials: &MaterialRegistry,
        tools: &ToolsData,
    ) -> Result<Self, RecipesError> {
        let data: Self = ron::from_str(text).map_err(|source| DataError::Parse {
            path: origin.to_path_buf(),
            source: Box::new(source),
        })?;
        data.validate(materials, tools)
            .map_err(|message| RecipesError::Invalid {
                file: origin.to_path_buf(),
                recipe: String::new(),
                message,
            })?;
        Ok(data)
    }

    /// Loads and validates a recipes file.
    pub fn load_file(
        path: &Path,
        materials: &MaterialRegistry,
        tools: &ToolsData,
    ) -> Result<Self, RecipesError> {
        let text = std::fs::read_to_string(path).map_err(|source| DataError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::parse(&text, path, materials, tools)
    }

    /// Loads `assets/data/recipes.ron`.
    pub fn load_bundled(
        materials: &MaterialRegistry,
        tools: &ToolsData,
    ) -> Result<Self, RecipesError> {
        Self::load_file(
            &crate::assets_dir().join("data").join("recipes.ron"),
            materials,
            tools,
        )
    }

    /// The recipe called `name`.
    pub fn recipe(&self, name: &str) -> Option<&RecipeDef> {
        self.recipes.iter().find(|r| r.name == name)
    }

    /// Seconds of game time a recipe takes: its `time_s`, divided by the day length factor when
    /// the times are physical.
    pub fn game_time_s(&self, recipe: &RecipeDef, game_time_factor: f32) -> f32 {
        match self.time {
            RecipeTime::Physical => recipe.time_s / game_time_factor,
            RecipeTime::Game => recipe.time_s,
        }
    }
}
