//! Crafting by hand (M6 task D): recipes are exact in mass, one that is missing an input cannot
//! run, cancelling gives the inputs back, and the fire starter lights the voxel at the crosshair.
//! Materials are chosen by their tags and properties, not by name, except where a test needs one
//! of the bundled materials as an example.
#![allow(clippy::expect_used)]

use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::DVec3;
use cw_core::ids::MaterialId;
use cw_core::rng::Pcg32;
use cw_data::{MaterialRegistry, PlayerData, RecipesData, ToolsData};
use cw_game::{
    ActionEnv, CraftError, Crafted, InteractEnv, Inventory, Mode, PartRole, Player, PlayerAction,
    PlayerEvent, PlayerInput, advance_craft, can_craft, cancel_craft, craftable, start_craft,
};
use cw_voxel::{UnloadedPolicy, Voxel, VoxelBounds, VoxelWorld};
use std::path::Path;

const DT_S: f32 = 0.05;

struct Data {
    reg: MaterialRegistry,
    tools: ToolsData,
    recipes: RecipesData,
}

fn data() -> Data {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let tools = ToolsData::load_bundled(&reg).expect("tools");
    let recipes = RecipesData::load_bundled(&reg, &tools).expect("recipes");
    Data {
        reg,
        tools,
        recipes,
    }
}

fn id(d: &Data, name: &str) -> MaterialId {
    d.reg.id_of(name).expect(name)
}

fn start(d: &Data, inv: &mut Inventory, recipe: &str) -> Result<(), CraftError> {
    start_craft(inv, &d.recipes, &d.tools, &d.reg, recipe)
}

/// Runs the job to its end in ticks; returns the ticks it took and what it made.
fn finish(inv: &mut Inventory) -> (u32, Crafted) {
    for tick in 1..=1_000_000u32 {
        if let Some((_, made)) = advance_craft(inv, f64::from(DT_S)) {
            return (tick, made);
        }
    }
    panic!("the job does not end");
}

#[test]
fn a_recipe_is_exact_in_mass_and_a_tool_keeps_the_masses_it_was_made_of() {
    let d = data();
    let (gravel, oak) = (id(&d, "gravel"), id(&d, "oak_wood"));
    let mut inv = Inventory::new();
    inv.add(gravel, 1_500_000).expect("add");
    inv.add(oak, 1_000_000).expect("add");
    let total = inv.mass_mg();
    start(&d, &mut inv, "stone_axe").expect("the axe: 1 kg of a knappable rock and 0.3 kg of wood");
    // The inputs left the loose materials exactly and are held; the mass and the ledger of
    // each material still count them.
    assert_eq!(inv.material_mg(gravel), 500_000);
    assert_eq!(inv.material_mg(oak), 700_000);
    assert_eq!(inv.job().expect("job").mass_mg(), 1_300_000);
    assert_eq!(inv.mass_mg(), total);
    assert_eq!(inv.total_material_mg(gravel), 1_500_000);
    assert_eq!(inv.total_material_mg(oak), 1_000_000);
    // Crafting runs at game time: 3600 s of work over the factor 36 is 100 s, 2000 ticks.
    let (ticks, made) = finish(&mut inv);
    assert_eq!(ticks, 2000);
    assert_eq!(made, Crafted::Tool("stone_axe".to_string()));
    let tool = &inv.tools()[0];
    assert_eq!(tool.tool, "stone_axe");
    // Head first, with exactly the recipe's masses.
    assert_eq!(
        tool.parts
            .iter()
            .map(|p| (p.role, p.material, p.mass_mg))
            .collect::<Vec<_>>(),
        vec![
            (PartRole::Head, gravel, 1_000_000),
            (PartRole::Handle, oak, 300_000)
        ]
    );
    assert!(inv.job().is_none());
    assert_eq!(inv.mass_mg(), total, "no milligram made or lost");
    assert_eq!(inv.total_material_mg(gravel), 1_500_000);
    assert_eq!(inv.total_material_mg(oak), 1_000_000);
    // The hardness of the tool is that of the material of its head (gravel: 6).
    let head = d
        .reg
        .get(tool.head_material().expect("head"))
        .expect("material");
    assert_eq!(head.hardness_mohs, Some(6.0));
}

#[test]
fn a_recipe_that_makes_a_material_gives_back_exactly_what_it_took() {
    let d = data();
    let text = "(time: Game, recipes: [(name: \"crush\", display_name: \"Crush\",
        inputs: [(what: Material(\"basalt\"), mass_kg: 2.0), (what: Tag(\"wood\"), mass_kg: 0.5)],
        output: Material(\"gravel\"), time_s: 4.0)])";
    let recipes = RecipesData::parse(text, Path::new("t.ron"), &d.reg, &d.tools).expect("parse");
    let (basalt, oak, gravel) = (id(&d, "basalt"), id(&d, "oak_wood"), id(&d, "gravel"));
    let mut inv = Inventory::new();
    inv.add(basalt, 2_100_000).expect("add");
    inv.add(oak, 500_000).expect("add");
    let total = inv.mass_mg();
    start_craft(&mut inv, &recipes, &d.tools, &d.reg, "crush").expect("start");
    let (ticks, made) = finish(&mut inv);
    assert_eq!(ticks, 80, "4 s of game time");
    assert_eq!(made, Crafted::Material(gravel, 2_500_000));
    assert_eq!(inv.material_mg(gravel), 2_500_000);
    assert_eq!(inv.material_mg(basalt), 100_000);
    assert_eq!(inv.material_mg(oak), 0);
    assert_eq!(inv.mass_mg(), total);
}

#[test]
fn a_recipe_missing_an_input_cannot_run() {
    let d = data();
    let (gravel, oak, basalt) = (id(&d, "gravel"), id(&d, "oak_wood"), id(&d, "basalt"));
    // A milligram short of the stone.
    let mut inv = Inventory::new();
    inv.add(gravel, 999_999).expect("add");
    inv.add(oak, 5_000_000).expect("add");
    let before = inv.clone();
    let axe = d.recipes.recipe("stone_axe").expect("axe");
    assert!(!can_craft(axe, &inv, &d.reg));
    assert_eq!(
        start(&d, &mut inv, "stone_axe"),
        Err(CraftError::MissingInput {
            input: 0,
            needed_mg: 1_000_000
        })
    );
    assert_eq!(inv, before, "a refused recipe changes nothing");
    // No wood at all.
    let mut inv = Inventory::new();
    inv.add(gravel, 5_000_000).expect("add");
    assert_eq!(
        start(&d, &mut inv, "stone_axe"),
        Err(CraftError::MissingInput {
            input: 1,
            needed_mg: 300_000
        })
    );
    // Gravel is a knappable rock but not a stone for the pick (its head role is the `stone`
    // tag): the pick needs basalt, granite and the like, which gravel is not.
    inv.add(oak, 5_000_000).expect("add");
    assert!(start(&d, &mut inv, "stone_pick").is_err());
    inv.add(basalt, 800_000).expect("add");
    start(&d, &mut inv, "stone_pick").expect("a stone and wood");
    // The shovel takes two wood inputs from one stock: 1.2 kg in all.
    let mut inv = Inventory::new();
    inv.add(oak, 1_000_000).expect("add");
    assert_eq!(
        start(&d, &mut inv, "wooden_shovel"),
        Err(CraftError::MissingInput {
            input: 1,
            needed_mg: 700_000
        })
    );
    inv.add(oak, 200_000).expect("add");
    start(&d, &mut inv, "wooden_shovel").expect("1.2 kg of wood");
    // One job at a time, and the recipe must exist.
    assert_eq!(start(&d, &mut inv, "wooden_shovel"), Err(CraftError::Busy));
    let mut inv = Inventory::new();
    assert_eq!(
        start(&d, &mut inv, "philosophers_stone"),
        Err(CraftError::UnknownRecipe("philosophers_stone".to_string()))
    );
    // What the inventory can make is listed.
    let mut inv = Inventory::new();
    inv.add(oak, 1_200_000).expect("add");
    let names: Vec<&str> = craftable(&d.recipes, &inv, &d.reg)
        .into_iter()
        .map(|i| d.recipes.recipes[i].name.as_str())
        .collect();
    assert_eq!(names, vec!["wooden_shovel", "fire_starter"]);
}

#[test]
fn the_head_of_a_tool_is_the_hardest_material_that_fits() {
    let d = data();
    let (gravel, basalt, oak, limestone) = (
        id(&d, "gravel"),
        id(&d, "basalt"),
        id(&d, "oak_wood"),
        id(&d, "limestone"),
    );
    let hardness = |m| {
        d.reg
            .get(m)
            .and_then(|x| x.hardness_mohs)
            .expect("hardness")
    };
    assert_eq!(hardness(gravel), hardness(basalt), "a tie: the lowest id");
    let mut inv = Inventory::new();
    inv.add(gravel, 2_000_000).expect("add");
    inv.add(basalt, 2_000_000).expect("add");
    inv.add(oak, 1_000_000).expect("add");
    start(&d, &mut inv, "stone_axe").expect("start");
    let held = &inv.job().expect("job").held;
    assert_eq!(held[0].material, basalt.min(gravel));
    // A softer stone is not preferred for a head.
    let mut inv = Inventory::new();
    inv.add(limestone, 2_000_000).expect("add");
    inv.add(basalt, 2_000_000).expect("add");
    inv.add(oak, 1_000_000).expect("add");
    start(&d, &mut inv, "stone_pick").expect("start");
    assert_eq!(inv.job().expect("job").held[0].material, basalt);
}

#[test]
fn cancelling_returns_the_inputs() {
    let d = data();
    let (gravel, oak) = (id(&d, "gravel"), id(&d, "oak_wood"));
    let mut inv = Inventory::new();
    inv.add(gravel, 1_200_000).expect("add");
    inv.add(oak, 450_000).expect("add");
    let before = inv.clone();
    start(&d, &mut inv, "stone_axe").expect("start");
    for _ in 0..700 {
        assert!(advance_craft(&mut inv, f64::from(DT_S)).is_none());
    }
    let progress = inv.job().expect("job").progress();
    assert!((progress - 0.35).abs() < 1e-3, "{progress}");
    assert_eq!(cancel_craft(&mut inv).as_deref(), Some("stone_axe"));
    assert_eq!(inv, before, "every milligram is back, and no tool was made");
    assert!(inv.tools().is_empty() && inv.job().is_none());
    assert_eq!(cancel_craft(&mut inv), None);
    // After a cancel the same recipe can start again, from the beginning.
    start(&d, &mut inv, "stone_axe").expect("again");
    assert_eq!(inv.job().expect("job").elapsed_us, 0);
}

#[test]
fn random_crafting_never_makes_or_loses_a_milligram() {
    let d = data();
    let mats: Vec<MaterialId> = ["gravel", "basalt", "oak_wood", "limestone", "granite"]
        .iter()
        .map(|n| id(&d, n))
        .collect();
    let mut rng = Pcg32::new(7, 1);
    let mut inv = Inventory::new();
    let mut added = [0u64; 5];
    let (mut started, mut finished, mut cancelled) = (0, 0, 0);
    for _ in 0..4000 {
        match rng.next_u32() % 6 {
            0 | 1 => {
                let i = (rng.next_u32() % 5) as usize;
                let mg = u64::from(rng.next_u32() % 1_500_000);
                inv.add(mats[i], mg).expect("add");
                added[i] += mg;
            }
            2 | 3 => {
                let name =
                    &d.recipes.recipes[(rng.next_u32() as usize) % d.recipes.recipes.len()].name;
                started += usize::from(start(&d, &mut inv, name).is_ok());
            }
            4 => {
                for _ in 0..(rng.next_u32() % 600) {
                    finished += usize::from(advance_craft(&mut inv, f64::from(DT_S)).is_some());
                }
            }
            _ => cancelled += usize::from(cancel_craft(&mut inv).is_some()),
        }
        for (k, &m) in mats.iter().enumerate() {
            assert_eq!(inv.total_material_mg(m), added[k], "material {k}");
        }
        assert_eq!(inv.mass_mg(), added.iter().sum::<u64>());
    }
    assert!(
        started > 10 && finished > 3 && cancelled > 3,
        "{started} {finished} {cancelled}"
    );
}

#[test]
fn a_job_in_progress_is_saved_and_a_death_drops_what_it_holds() {
    let d = data();
    let (gravel, oak) = (id(&d, "gravel"), id(&d, "oak_wood"));
    let mut inv = Inventory::new();
    inv.add(gravel, 1_200_000).expect("add");
    inv.add(oak, 450_000).expect("add");
    start(&d, &mut inv, "stone_axe").expect("start");
    for _ in 0..100 {
        advance_craft(&mut inv, f64::from(DT_S));
    }
    let save = inv.to_save(&d.reg);
    let back = Inventory::from_save(&save, &d.reg, |n| d.tools.tool(n).is_some()).expect("load");
    assert_eq!(back, inv);
    assert!(Inventory::from_save(&save, &d.reg, |_| false).is_err());
    // An inventory file of an older build has no job.
    let old = cw_game::InventorySave {
        job: None,
        ..save.clone()
    };
    assert!(
        Inventory::from_save(&old, &d.reg, |_| true)
            .expect("old")
            .job()
            .is_none()
    );
    // A death takes the held materials with the rest (the drop is `Inventory::drain_all`).
    let all = inv.drain_all();
    assert_eq!(all.get(&gravel), Some(&1_200_000));
    assert_eq!(all.get(&oak), Some(&450_000));
    assert!(inv.job().is_none() && inv.mass_mg() == 0);
}

#[test]
fn the_fire_starter_lights_the_voxel_at_the_crosshair() {
    let d = data();
    let data = PlayerData::load_bundled().expect("player");
    let oak = id(&d, "oak_wood");
    let floor = id(&d, "granite");
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(64, 64, 64),
    ));
    for z in 0..2 {
        for y in 0..2 {
            for x in 0..2 {
                world.mark_loaded_air(ChunkPos::new(x, y, z));
            }
        }
    }
    world.set_edits_need_loaded(true);
    world.fill_box(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(64, 20, 64),
        Voxel::from_material(floor),
    );
    let mut player = Player::new(&data, DVec3::new(3.25, 2.0, 3.25), Mode::Survival);
    player.inventory_mut().add(oak, 400_000).expect("wood");
    let env = ActionEnv {
        registry: &d.reg,
        tools: &d.tools,
        recipes: &d.recipes,
    };
    // Craft it: 600 s of work at game time 36 is 16.7 s.
    player.queue_action(PlayerAction::Craft("fire_starter".to_string()));
    let mut crafted = false;
    for _ in 0..400 {
        player.act(&env, DT_S);
        crafted |= player
            .take_events()
            .iter()
            .any(|e| matches!(e, PlayerEvent::Crafted { .. }));
        if crafted {
            break;
        }
    }
    assert!(crafted, "the fire starter is made");
    assert_eq!(player.inventory().tools().len(), 1);
    assert_eq!(player.inventory().loose_mass_mg(), 100_000);
    // Take it in hand and look at the floor: the dig button lights the voxel under the
    // crosshair, and digs nothing.
    player.cycle_tool();
    let input = PlayerInput {
        pitch_rad: -std::f32::consts::FRAC_PI_2,
        dig: true,
        ..PlayerInput::default()
    };
    let ienv = InteractEnv {
        registry: &d.reg,
        tools: &d.tools,
        unloaded: UnloadedPolicy::Hit,
        displace: None,
    };
    let mut lit = Vec::new();
    for _ in 0..45 {
        let sim = player.interact(&input, &mut world, ienv, DT_S);
        assert!(sim.is_empty(), "nothing is dug");
        lit.extend(player.take_events().into_iter().filter_map(|e| match e {
            PlayerEvent::Ignite { voxel } => Some(voxel),
            _ => None,
        }));
    }
    // Once at the press and once more after a second of holding.
    assert_eq!(lit.len(), 3, "{lit:?}");
    assert_eq!(lit[0], [32, 19, 32]);
    assert_eq!(world.get(VoxelPos::new(32, 19, 32)).material(), floor);
    // The button released, nothing is lit.
    let idle = PlayerInput::default();
    player.interact(&idle, &mut world, ienv, DT_S);
    assert!(player.take_events().is_empty());
}

#[test]
fn a_machine_recipe_conserves_mass_saves_and_drains() {
    let d = data();
    let clay = id(&d, "clay");
    let mut inv = Inventory::new();
    inv.add(clay, 25_000_000).expect("add");
    let total = inv.mass_mg();
    start(&d, &mut inv, "kiln").expect("the kiln needs 20 kg of clay");
    assert_eq!(inv.total_material_mg(clay), 25_000_000);
    for _ in 0..100 {
        advance_craft(&mut inv, f64::from(DT_S));
    }
    // The job in progress survives a save and a load.
    let save = inv.to_save(&d.reg);
    let back = Inventory::from_save(&save, &d.reg, |n| d.tools.tool(n).is_some()).expect("load");
    assert_eq!(back, inv);
    let (_, made) = finish(&mut inv);
    assert_eq!(made, Crafted::Machine("kiln".to_string()));
    assert_eq!(inv.machines().len(), 1);
    assert_eq!(inv.machines()[0].machine, "kiln");
    assert_eq!(inv.mass_mg(), total, "no milligram made or lost");
    assert_eq!(inv.total_material_mg(clay), 25_000_000);
    // The finished machine round-trips too.
    let save = inv.to_save(&d.reg);
    let back = Inventory::from_save(&save, &d.reg, |n| d.tools.tool(n).is_some()).expect("load");
    assert_eq!(back, inv);
    // A death drops the walls of the machine with the rest.
    let all = inv.drain_all();
    assert_eq!(all.get(&clay), Some(&25_000_000));
    assert!(inv.machines().is_empty() && inv.mass_mg() == 0);
}
