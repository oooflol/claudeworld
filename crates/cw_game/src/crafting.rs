//! Crafting by hand (M6 task D, ADR 0006).
//!
//! A recipe (`assets/data/recipes.ron`) takes masses of materials from the inventory over time
//! and makes a tool or a material. [`start`] picks the materials for each input from what the
//! inventory holds, takes their masses out of the loose materials and holds them in a
//! [`CraftJob`] inside the inventory (so the mass, the ledger of every material and the drop at a
//! death all still count them); [`advance`] runs the job in game time; [`cancel`] gives the held
//! masses back. A finished tool keeps exactly the masses it was made of as its parts. Nothing
//! here makes or loses a milligram.
//!
//! **Choosing the materials.** An input names a role (a material or a tag). Among the loose
//! materials of the inventory that fit it and hold at least the mass (after the earlier inputs
//! of the same recipe have taken theirs), the head of a tool takes the hardest (the lowest id
//! among equals: a better head, and the same answer every time) and every other input the
//! lowest id. The player does not choose between two fitting materials yet.

use crate::inventory::{CraftJob, HeldInput, Inventory, InventoryError, JobOutput, PartRole};
use cw_core::ids::MaterialId;
use cw_data::{
    MaterialRegistry, MaterialRole, PartKind, RecipeDef, RecipeOutput, RecipesData, ToolsData,
};
use std::collections::BTreeMap;
use thiserror::Error;

/// Why a recipe cannot be started.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum CraftError {
    /// A job is running; one at a time.
    #[error("another job is running")]
    Busy,
    /// No recipe of that name.
    #[error("there is no recipe `{0}`")]
    UnknownRecipe(String),
    /// The inventory cannot pay an input.
    #[error("input {input} of the recipe is missing: {needed_mg} mg of a material that fits")]
    MissingInput {
        /// Index of the input in the recipe.
        input: usize,
        /// Mass it needs in milligrams.
        needed_mg: u64,
    },
    /// The recipe's output names something the data does not have (the loader checks this).
    #[error("the recipe makes `{0}`, which does not exist")]
    BadOutput(String),
    /// The inventory refused (overflow).
    #[error(transparent)]
    Inventory(#[from] InventoryError),
}

fn role_fits(role: &MaterialRole, part: Option<PartKind>, m: &cw_data::Material) -> bool {
    if part.is_some() {
        return role.matches(m);
    }
    match role {
        MaterialRole::Material(name) => &m.name == name,
        MaterialRole::Tag(tag) => m.tags.iter().any(|t| t == tag),
    }
}

/// The materials a recipe would take from this inventory, one per input in the order of the
/// recipe, or the first input that cannot be paid.
pub fn pick_inputs(
    recipe: &RecipeDef,
    inventory: &Inventory,
    registry: &MaterialRegistry,
) -> Result<Vec<MaterialId>, CraftError> {
    let mut left: BTreeMap<MaterialId, u64> = inventory.materials().collect();
    let mut picked = Vec::with_capacity(recipe.inputs.len());
    for (i, input) in recipe.inputs.iter().enumerate() {
        let need = RecipeDef::input_mg(input);
        let hardness = |id: MaterialId| {
            registry
                .get(id)
                .and_then(|m| m.hardness_mohs)
                .unwrap_or(0.0)
        };
        let mut best: Option<MaterialId> = None;
        for (&id, &mg) in &left {
            let fits = registry
                .get(id)
                .is_some_and(|m| role_fits(&input.what, input.part, m));
            if !fits || mg < need {
                continue;
            }
            best = match best {
                // The head takes the hardest; the first of equals stays (ids ascend).
                Some(b) if input.part == Some(PartKind::Head) && hardness(id) > hardness(b) => {
                    Some(id)
                }
                None => Some(id),
                keep => keep,
            };
        }
        let id = best.ok_or(CraftError::MissingInput {
            input: i,
            needed_mg: need,
        })?;
        if let Some(mg) = left.get_mut(&id) {
            *mg -= need;
        }
        picked.push(id);
    }
    Ok(picked)
}

/// Whether the inventory can start the recipe now.
pub fn can_craft(recipe: &RecipeDef, inventory: &Inventory, registry: &MaterialRegistry) -> bool {
    inventory.job().is_none() && pick_inputs(recipe, inventory, registry).is_ok()
}

/// The recipes the inventory can make now, by index into the recipe list.
pub fn craftable(
    recipes: &RecipesData,
    inventory: &Inventory,
    registry: &MaterialRegistry,
) -> Vec<usize> {
    recipes
        .recipes
        .iter()
        .enumerate()
        .filter(|(_, r)| can_craft(r, inventory, registry))
        .map(|(i, _)| i)
        .collect()
}

/// Microseconds of game time.
fn us(s: f64) -> u64 {
    (s * 1.0e6).round().max(1.0) as u64
}

/// Starts the recipe called `name`: holds its inputs and begins the job.
pub fn start(
    inventory: &mut Inventory,
    recipes: &RecipesData,
    tools: &ToolsData,
    registry: &MaterialRegistry,
    name: &str,
) -> Result<(), CraftError> {
    if inventory.job().is_some() {
        return Err(CraftError::Busy);
    }
    let recipe = recipes
        .recipe(name)
        .ok_or_else(|| CraftError::UnknownRecipe(name.to_string()))?;
    let picked = pick_inputs(recipe, inventory, registry)?;
    let held = recipe
        .inputs
        .iter()
        .zip(picked)
        .map(|(input, material)| HeldInput {
            part: input.part.map(|p| match p {
                PartKind::Head => PartRole::Head,
                PartKind::Handle => PartRole::Handle,
            }),
            material,
            mass_mg: RecipeDef::input_mg(input),
        })
        .collect();
    let output = match &recipe.output {
        RecipeOutput::Tool(t) => JobOutput::Tool(t.clone()),
        RecipeOutput::Material(m) => JobOutput::Material(
            registry
                .id_of(m)
                .ok_or_else(|| CraftError::BadOutput(m.clone()))?,
        ),
        RecipeOutput::Machine(m) => JobOutput::Machine(m.clone()),
    };
    let total_us = us(f64::from(
        recipes.game_time_s(recipe, tools.game_time_factor),
    ));
    inventory.start_job(CraftJob {
        recipe: recipe.name.clone(),
        output,
        held,
        total_us,
        elapsed_us: 0,
    })?;
    Ok(())
}

/// Cancels the running job; its inputs go back into the inventory. Returns the recipe's name.
pub fn cancel(inventory: &mut Inventory) -> Option<String> {
    inventory.cancel_job().map(|j| j.recipe)
}

/// Runs the job for `dt_s` seconds of game time (a tick). Returns the name of the recipe when it
/// finishes.
pub fn advance(
    inventory: &mut Inventory,
    dt_s: f64,
) -> Option<(String, crate::inventory::Crafted)> {
    let name = inventory.job()?.recipe.clone();
    inventory.advance_job(us(dt_s)).map(|made| (name, made))
}
