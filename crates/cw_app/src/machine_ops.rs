//! What a player does at a placed machine (R10 Stage 1): build it from what they carry, charge
//! and light it, collect what it made, take it apart. Every move is exact: what leaves the
//! inventory is what the machine is given, to the milligram, and the other way round. In fly mode
//! and the lab everything is free and nothing reaches the inventory.

use crate::micro_sculpt::refusal;
use crate::sim_industry::IndustryTool;
use cw_core::coords::VoxelPos;
use cw_core::ids::MaterialId;
use cw_data::{MaterialRegistry, RecipeDef, RecipeOutput, RecipesData};
use cw_game::{Inventory, MachineItem, pick_inputs};
use cw_sim_chem::MachineId;
use std::collections::BTreeMap;

/// Stock of every material that free hands offer, in mg (1000 t: more than any machine holds).
const FREE_STOCK_MG: u64 = 1_000_000_000_000;
/// Out of a machine that still works, nothing under this is taken, in mg.
const WORTH_COLLECTING_MG: u64 = 250_000;

/// The hands at the machine: what the player carries, or anything at all when they are free.
pub struct Hands<'a> {
    /// Fly mode or the lab: nothing is taken from or given to the inventory.
    pub free: bool,
    /// What the player carries.
    pub inventory: &'a mut Inventory,
    /// The material in hand: a charge with it goes first.
    pub selected: Option<MaterialId>,
    /// The materials.
    pub registry: &'a MaterialRegistry,
    /// The recipes; those that make machines are the build costs.
    pub recipes: &'a RecipesData,
}

impl Hands<'_> {
    fn stock_mg(&self, id: MaterialId) -> u64 {
        if self.free {
            FREE_STOCK_MG
        } else {
            self.inventory.material_mg(id)
        }
    }

    fn take(&mut self, masses: &[(MaterialId, u64)]) -> Result<(), String> {
        if self.free {
            return Ok(());
        }
        (self.inventory.exchange(masses, &[])).map_err(|(id, e)| refusal(self.registry, id, &e))
    }

    fn give(&mut self, masses: &[(MaterialId, u64)]) {
        if !self.free
            && let Err((id, e)) = self.inventory.exchange(&[], masses)
        {
            tracing::error!("mass lost: {}", refusal(self.registry, id, &e));
        }
    }

    /// The masses as text: `6.36 kg Iron ingot, 1.06 kg Slag`.
    fn list<'m>(&self, masses: impl IntoIterator<Item = (&'m MaterialId, &'m u64)>) -> String {
        let one = |(id, mg): (&MaterialId, &u64)| {
            let name = (self.registry.get(*id)).map_or("?", |m| m.display_name.as_str());
            format!("{:.2} kg {name}", *mg as f64 * 1.0e-6)
        };
        masses.into_iter().map(one).collect::<Vec<_>>().join(", ")
    }
}

/// The recipe that makes machine `name`: its build cost.
fn build_recipe<'a>(recipes: &'a RecipesData, name: &str) -> Option<&'a RecipeDef> {
    let makes = |r: &&RecipeDef| matches!(&r.output, RecipeOutput::Machine(n) if n == name);
    recipes.recipes.iter().find(makes)
}

/// What building machine `name` takes, as text, and whether the hands can pay it.
pub fn price(hands: &Hands<'_>, name: &str) -> (String, bool) {
    if hands.free {
        return ("free".into(), true);
    }
    if hands.inventory.machines().iter().any(|m| m.machine == name) {
        return ("carried".into(), true);
    }
    let Some(recipe) = build_recipe(hands.recipes, name) else {
        return ("no recipe".into(), false);
    };
    let inputs = recipe.inputs.iter().map(|i| {
        let (cw_data::MaterialRole::Material(n) | cw_data::MaterialRole::Tag(n)) = &i.what;
        format!("{:.0} kg {}", i.mass_kg, n.replace('_', " "))
    });
    let text = inputs.collect::<Vec<_>>().join(" + ");
    (
        text,
        pick_inputs(recipe, hands.inventory, hands.registry).is_ok(),
    )
}

/// The masses machine `name` is built of, taken out of the hands: a carried machine first, else
/// the inputs of its recipe.
fn pay(hands: &mut Hands<'_>, name: &str) -> Result<Vec<(MaterialId, u64)>, String> {
    if hands.free {
        return Ok(Vec::new());
    }
    let carried = (hands.inventory.machines().iter()).position(|m| m.machine == name);
    if let Some(item) = carried.and_then(|i| hands.inventory.take_machine(i)) {
        return Ok(item.parts);
    }
    let recipe = build_recipe(hands.recipes, name).ok_or("nobody knows how to build this")?;
    let picked = pick_inputs(recipe, hands.inventory, hands.registry)
        .map_err(|_| format!("it takes {}", price(hands, name).0))?;
    let mut parts = BTreeMap::new();
    for (id, input) in picked.into_iter().zip(&recipe.inputs) {
        *parts.entry(id).or_insert(0) += RecipeDef::input_mg(input);
    }
    let parts: Vec<_> = parts.into_iter().collect();
    hands.take(&parts)?;
    Ok(parts)
}

/// Builds machine `name` at `pos` out of the hands and links it to its neighbours.
pub fn build(
    industry: &IndustryTool,
    name: &str,
    pos: VoxelPos,
    hands: &mut Hands<'_>,
) -> Result<MachineId, String> {
    let parts = pay(hands, name)?;
    match industry.place_built(name, pos, parts.clone()) {
        Ok(id) => Ok(id),
        Err(e) => {
            if !parts.is_empty() {
                hands.inventory.add_machine(MachineItem {
                    machine: name.to_owned(),
                    parts,
                });
            }
            Err(format!("{e:#}"))
        }
    }
}

/// Takes machine `id` apart: what was in it and what it was built of go to the hands.
pub fn dismantle(industry: &IndustryTool, id: MachineId, hands: &mut Hands<'_>) -> String {
    let Some(back) = industry.handle.remove(id) else {
        return "it is gone already".into();
    };
    let masses: Vec<_> = back.iter().map(|(id, mg)| (*id, *mg)).collect();
    hands.give(&masses);
    if masses.is_empty() || hands.free {
        "machine removed".into()
    } else {
        format!("taken apart: {}", hands.list(&back))
    }
}

/// The use key at machine `id`: takes what is finished, else charges it from the hands and
/// lights its fire. Returns what to tell the player.
pub fn use_machine(industry: &IndustryTool, id: MachineId, hands: &mut Hands<'_>) -> String {
    let handle = &industry.handle;
    let snap = handle.snapshot();
    let Some(m) = snap.machine(id) else {
        return "it is not ready yet".into();
    };
    if m.ruptured {
        return "it has burst: take it apart".into();
    }
    let made: u64 = m.products_mg.iter().map(|p| p.1).sum();
    let works = m.lit && m.charged;
    if made >= if works { WORTH_COLLECTING_MG } else { 1 } {
        return collect(industry, id, hands);
    }
    let charge = handle.plan_charge(id, &|material| hands.stock_mg(material), hands.selected);
    if !charge.is_empty() {
        let masses = charge.masses();
        if let Err(why) = hands.take(&masses) {
            return why;
        }
        if !handle.charge(id, &charge) {
            hands.give(&masses);
            return "it takes nothing now".into();
        }
        // The same material may go into the chamber and the fire.
        let mut total = BTreeMap::new();
        for (material, mg) in masses {
            *total.entry(material).or_insert(0) += mg;
        }
        let lit = handle.set_lit(id, true);
        let fire = if lit { "" } else { "; it needs fuel to burn" };
        return format!("loaded {}{fire}", hands.list(&total));
    }
    if !m.lit && handle.set_lit(id, true) {
        return "the fire is lit".into();
    }
    // What is left is the ash of the hearth.
    let ash = collect(industry, id, hands);
    if !ash.is_empty() {
        ash
    } else if m.lit {
        "it is charged and burning".into()
    } else {
        "you carry nothing it can use".into()
    }
}

/// Takes the products and the ash out; empty when there are none.
fn collect(industry: &IndustryTool, id: MachineId, hands: &mut Hands<'_>) -> String {
    let out = industry.handle.collect(id);
    let masses: Vec<_> = out.iter().map(|(id, mg)| (*id, *mg)).collect();
    hands.give(&masses);
    if masses.is_empty() {
        return String::new();
    }
    format!("collected {}", hands.list(&out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim_industry::rig::Rig;
    use cw_data::ToolsData;

    const KG: u64 = 1_000_000;

    struct Player {
        rig: Rig,
        inventory: Inventory,
        recipes: RecipesData,
        selected: Option<MaterialId>,
    }

    impl Player {
        fn with(stock: &[(&str, u64)]) -> Self {
            let rig = Rig::new(None);
            let tools = ToolsData::load_bundled(&rig.materials).expect("tools");
            let recipes = RecipesData::load_bundled(&rig.materials, &tools).expect("recipes");
            let mut p = Self {
                rig,
                inventory: Inventory::new(),
                recipes,
                selected: None,
            };
            for (name, kg) in stock {
                let id = p.id(name);
                p.inventory.add(id, kg * KG).expect("add");
            }
            p
        }

        fn id(&self, name: &str) -> MaterialId {
            self.rig.tool.handle.material_id(name).expect("material")
        }

        fn has(&self, name: &str) -> u64 {
            self.inventory.material_mg(self.id(name))
        }

        fn act<R>(&mut self, f: impl FnOnce(&IndustryTool, &mut Hands<'_>) -> R) -> R {
            let mut hands = Hands {
                free: false,
                inventory: &mut self.inventory,
                selected: self.selected,
                registry: &self.rig.materials,
                recipes: &self.recipes,
            };
            f(&self.rig.tool, &mut hands)
        }

        fn build(&mut self, name: &str, x: i32) -> Result<MachineId, String> {
            let at = VoxelPos::new(x, 0, 0);
            let id = self.act(|industry, hands| build(industry, name, at, hands));
            self.rig.run(1);
            id
        }

        fn use_it(&mut self, id: MachineId) -> String {
            let note = self.act(|industry, hands| use_machine(industry, id, hands));
            self.rig.run(1);
            note
        }
    }

    #[test]
    fn ore_and_charcoal_from_the_inventory_come_back_as_iron() {
        // A stone the recipe of the bloomery takes.
        let stock = [
            ("clay", 35),
            ("granite", 20),
            ("hematite", 6),
            ("charcoal", 20),
        ];
        let mut p = Player::with(&stock);
        let start_mg = p.inventory.mass_mg();
        let id = p.build("bloomery_furnace", 0).expect("build");
        assert_eq!(p.has("clay"), 0, "the build cost is paid");
        let loaded = p.use_it(id);
        assert!(
            loaded.contains("Hematite") || loaded.contains("ematite"),
            "{loaded}"
        );
        let (ore, fuel) = (p.has("hematite"), p.has("charcoal"));
        assert!(ore < 6 * KG && fuel < 20 * KG, "{ore} {fuel}");
        // It fires itself up and works its charge off.
        let mut done = false;
        for _ in 0..600 {
            let snap = p.rig.run(20);
            let m = snap.machine(id).expect("bloomery");
            done = !m.charged && !m.products_mg.is_empty();
            if done {
                break;
            }
        }
        assert!(done, "the smelt ends");
        let note = p.use_it(id);
        assert!(note.starts_with("collected"), "{note}");
        let smelted = (6 * KG - ore) as f64;
        let iron = p.has("iron_ingot") as f64;
        assert!(
            (iron / smelted - 0.6359).abs() < 0.002,
            "{iron} of {smelted}"
        );
        assert!(p.has("slag") > 0);

        // Everything is where the books say: taken apart, the player has what they started with
        // less exactly what went into the air.
        p.act(|industry, hands| dismantle(industry, id, hands));
        let snap = p.rig.run(1);
        assert!(snap.machines.is_empty());
        let loaded: u128 = snap.ledger.loaded_solid_mg.values().sum();
        let extracted: u128 = snap.ledger.extracted_solid_mg.values().sum();
        assert_eq!(p.has("clay"), 35 * KG);
        assert_eq!(p.has("granite"), 20 * KG);
        let missing = u128::from(start_mg - p.inventory.mass_mg());
        assert_eq!(missing, loaded - extracted);
        assert!(missing > 0, "carbon left as gas");
    }

    #[test]
    fn building_costs_the_recipe_or_a_carried_machine() {
        let mut p = Player::with(&[("clay", 10), ("iron_ingot", 21)]);
        assert!(
            p.build("kiln", 0)
                .expect_err("too little")
                .contains("20 kg clay")
        );
        assert_eq!(p.has("clay"), 10 * KG);
        assert!(p.build("no_such_machine", 0).is_err());
        let parts = vec![(p.id("clay"), 20 * KG)];
        p.inventory.add_machine(MachineItem {
            machine: "kiln".into(),
            parts,
        });
        let kiln = p.build("kiln", 0).expect("the carried one");
        assert!(p.inventory.machines().is_empty());
        let turbine = p.build("steam_turbine", 8).expect("from ingots");
        assert_eq!(p.has("iron_ingot"), KG);
        for id in [kiln, turbine] {
            p.act(|industry, hands| dismantle(industry, id, hands));
        }
        assert_eq!((p.has("clay"), p.has("iron_ingot")), (30 * KG, 21 * KG));
        assert!(p.rig.run(1).machines.is_empty());
        let again = p.act(|industry, hands| dismantle(industry, kiln, hands));
        assert!(again.contains("gone"));
    }

    #[test]
    fn the_hand_picks_the_charge_and_empty_hands_do_nothing() {
        let mut p = Player::with(&[("clay", 20), ("oak_wood", 8), ("limestone", 2)]);
        let id = p.build("kiln", 0).expect("build");
        p.selected = Some(p.id("oak_wood"));
        let note = p.use_it(id);
        assert!(note.starts_with("loaded"), "{note}");
        assert_eq!(p.has("limestone"), 2 * KG, "the wood in hand went first");
        let mut empty = Player::with(&[("clay", 20)]);
        let id = empty.build("kiln", 0).expect("build");
        assert_eq!(empty.use_it(id), "you carry nothing it can use");
        assert!(!empty.rig.run(1).machine(id).expect("kiln").lit);
    }

    #[test]
    fn free_hands_charge_from_nothing_and_take_nothing() {
        let mut p = Player::with(&[]);
        let mut hands = Hands {
            free: true,
            inventory: &mut p.inventory,
            selected: None,
            registry: &p.rig.materials,
            recipes: &p.recipes,
        };
        let at = VoxelPos::new(0, 0, 0);
        let id = build(&p.rig.tool, "bloomery_furnace", at, &mut hands).expect("free");
        p.rig.run(1);
        let mut hands = Hands {
            free: true,
            inventory: &mut p.inventory,
            selected: None,
            registry: &p.rig.materials,
            recipes: &p.recipes,
        };
        assert!(use_machine(&p.rig.tool, id, &mut hands).starts_with("loaded"));
        assert!(p.rig.run(3).machine(id).expect("bloomery").lit);
        dismantle(
            &p.rig.tool,
            id,
            &mut Hands {
                free: true,
                inventory: &mut p.inventory,
                selected: None,
                registry: &p.rig.materials,
                recipes: &p.recipes,
            },
        );
        assert_eq!(p.inventory.mass_mg(), 0);
        p.rig.run(1);
    }
}
