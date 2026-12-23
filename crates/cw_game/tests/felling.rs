//! Felling, cutting and carrying (Round-5 Stage 3, ADR 0009), headless. The axe and the wood are
//! chosen from the data by their properties (a tool with a chop radius, a solid tagged `wood`),
//! not by name.
#![allow(clippy::expect_used)] // test helpers, not `#[test]` functions

use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::{DVec3, Vec3};
use cw_core::ids::MaterialId;
use cw_data::{MaterialRegistry, Phase, PlayerData, ToolsData};
use cw_game::{
    ActiveTool, Aim, BodyTarget, DigBlock, Felling, Hands, InteractEnv, Interaction, Inventory,
    LiftBlock, ToolItem, chop_cells,
};
use cw_sim::SimEvent;
use cw_voxel::{UnloadedPolicy, Voxel, VoxelBounds, VoxelWorld};

struct Rig {
    reg: MaterialRegistry,
    tools: ToolsData,
    data: PlayerData,
    axe: ActiveTool,
    wood: MaterialId,
    soil: MaterialId,
}

fn rig() -> Rig {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let tools = ToolsData::load_bundled(&reg).expect("tools");
    let data = PlayerData::load_bundled().expect("player data");
    let def = tools
        .tools
        .iter()
        .find(|t| t.chop_radius_m.is_some())
        .expect("a tool that chops");
    let item = ToolItem::with_hardest_head(def, &reg).expect("an axe item");
    let axe = ActiveTool::of_item(&item, &tools, &reg).expect("resolves");
    let wood = reg
        .iter()
        .find(|(_, m)| m.phase == Phase::Solid && m.tags.iter().any(|t| t == "wood"))
        .map(|(id, _)| id)
        .expect("a wood");
    let soil = reg
        .iter()
        .find(|(_, m)| m.phase == Phase::Granular)
        .map(|(id, _)| id)
        .expect("a soil");
    Rig {
        reg,
        tools,
        data,
        axe,
        wood,
        soil,
    }
}

/// Soil below y = 20 and a 9 x 9 voxel post of wood from it up to y = 60, at x, z in 28..37.
fn post_world(r: &Rig) -> VoxelWorld {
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
    world.fill_box(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(64, 20, 64),
        Voxel::from_material(r.soil),
    );
    world.fill_box(
        VoxelPos::new(28, 20, 28),
        VoxelPos::new(37, 60, 37),
        Voxel::from_material(r.wood),
    );
    world
}

#[test]
fn an_axe_stroke_takes_a_sphere_of_the_hit_wood_and_credits_its_exact_mass() {
    let r = rig();
    let mut world = post_world(&r);
    let mut inv = Inventory::new();
    let radius = r.axe.chop_radius_m.expect("chops");
    // Look at the post's -x face at the height of the soil, so the sphere reaches into it.
    let aim = Aim {
        eye_m: DVec3::new(2.6, 2.05, 3.25),
        forward: Vec3::X,
    };
    let target = VoxelPos::new(28, 20, 32);
    let expected = chop_cells(&world, target, radius);
    assert!(
        expected.len() >= 4,
        "a sphere, not one voxel: {}",
        expected.len()
    );
    assert!(
        expected.iter().all(|p| world.get(*p).material() == r.wood),
        "only the hit material"
    );
    assert!(
        expected
            .iter()
            .all(|p| (p.0 - target.0).as_vec3().length() <= radius / 0.1),
        "within the radius"
    );
    let env = InteractEnv {
        registry: &r.reg,
        tools: &r.tools,
        unloaded: UnloadedPolicy::Hit,
        displace: None,
    };
    let plan = cw_game::plan_dig(&world, &env, &r.axe, &aim).expect("plan");
    assert_eq!(plan.target, target);
    assert_eq!(plan.voxels.len(), expected.len());
    let mut it = Interaction::new();
    let mut event = None;
    for _ in 0..100_000 {
        let mut hands = Hands {
            world: &mut world,
            inventory: &mut inv,
            env,
        };
        if let Some(e) = it.dig_tick(&mut hands, &r.axe, &aim, true, 0.05) {
            event = Some(e);
            break;
        }
    }
    assert!(matches!(event, Some(SimEvent::VoxelsRemoved { .. })));
    assert_eq!(
        inv.material_mg(r.wood),
        r.reg.voxel_mass_mg(r.wood) * expected.len() as u64
    );
    assert_eq!(
        inv.material_mg(r.soil),
        0,
        "the soil next to it is untouched"
    );
    assert!(expected.iter().all(|p| world.get(*p).is_air()));
}

#[test]
fn a_stroke_on_a_body_is_a_reported_dig_credited_once() {
    let r = rig();
    let mut f = Felling::new();
    let mut inv = Inventory::new();
    let target = BodyTarget {
        body: 9,
        local_m: Vec3::new(0.1, -0.25, 0.0),
        material: r.wood,
        mass_kg: 120.0,
    };
    let mut event = None;
    let mut ticks = 0;
    while event.is_none() {
        event = f
            .chop_tick(&r.reg, &r.axe, Some(&target), true, 0.05)
            .expect("the axe cuts wood");
        ticks += 1;
        assert!(ticks < 100_000);
    }
    let Some(SimEvent::DigBody {
        body,
        x_mm,
        y_mm,
        radius_mm,
        request,
        ..
    }) = event
    else {
        panic!("a body dig: {event:?}");
    };
    assert_eq!((body, x_mm, y_mm, radius_mm), (9, 100, -250, 120));
    assert_ne!(request, 0);
    assert!(ticks > 1, "a stroke takes time");
    // The report credits the removed voxels exactly, once.
    let removed = [(r.wood, 31u32)];
    let mg = f
        .on_dug(request, &removed, &mut inv, &r.reg)
        .expect("credit");
    assert_eq!(mg, Some(31 * r.reg.voxel_mass_mg(r.wood)));
    assert_eq!(inv.material_mg(r.wood), 31 * r.reg.voxel_mass_mg(r.wood));
    assert_eq!(f.on_dug(request, &removed, &mut inv, &r.reg), Ok(None));
    assert_eq!(f.on_dug(0, &removed, &mut inv, &r.reg), Ok(None));
    assert_eq!(inv.material_mg(r.wood), 31 * r.reg.voxel_mass_mg(r.wood));
    // The hand without a chop radius cannot cut a material harder than itself.
    let hand = ActiveTool::hand(&r.tools);
    let hard = r
        .reg
        .iter()
        .filter(|(_, m)| m.phase == Phase::Solid)
        .find(|(_, m)| m.hardness_mohs.unwrap_or(0.0) > hand.hardness_mohs)
        .map(|(id, _)| id)
        .expect("a hard solid");
    let rock = BodyTarget {
        material: hard,
        ..target
    };
    assert!(matches!(
        f.chop_tick(&r.reg, &hand, Some(&rock), true, 0.05),
        Err(DigBlock::TooHard { .. })
    ));
}

#[test]
fn a_light_log_is_carried_whole_with_its_exact_mass_and_a_heavy_one_is_refused() {
    let r = rig();
    let carry = r.data.carry;
    let mut f = Felling::new();
    let mut inv = Inventory::new();
    let heavy = BodyTarget {
        body: 3,
        local_m: Vec3::ZERO,
        material: r.wood,
        mass_kg: carry.max_carry_kg * 1.5,
    };
    assert!(matches!(
        f.lift(&carry, &heavy),
        Err(LiftBlock::TooHeavy { .. })
    ));
    let light = BodyTarget {
        mass_kg: carry.max_carry_kg * 0.5,
        ..heavy
    };
    let Ok(SimEvent::TakeBody {
        body,
        request,
        max_mass_g,
    }) = f.lift(&carry, &light)
    else {
        panic!("a take");
    };
    assert_eq!(body, 3);
    assert_eq!(
        max_mass_g,
        (f64::from(carry.max_carry_kg) * 1000.0).floor() as u32
    );
    assert_eq!(f.in_flight(), 1);
    let voxels = [(r.wood, 600u32), (r.soil, 2)];
    let log = f
        .on_taken(request, Some(&voxels), &mut inv, &r.reg)
        .expect("taken");
    let expect_mg = 600 * r.reg.voxel_mass_mg(r.wood) + 2 * r.reg.voxel_mass_mg(r.soil);
    assert_eq!(log.mass_mg(), expect_mg);
    assert_eq!(log.voxels, 602);
    assert_eq!(
        inv.mass_mg(),
        expect_mg,
        "the log counts in the carried mass"
    );
    assert_eq!(
        inv.total_material_mg(r.wood),
        600 * r.reg.voxel_mass_mg(r.wood)
    );
    assert_eq!(f.in_flight(), 0);
    assert!(
        f.on_taken(request, Some(&voxels), &mut inv, &r.reg)
            .is_none()
    );
    // A refused take adds nothing.
    let Ok(SimEvent::TakeBody { request: r2, .. }) = f.lift(&carry, &light) else {
        panic!("a take");
    };
    assert!(f.on_taken(r2, None, &mut inv, &r.reg).is_none());
    assert_eq!(inv.logs().len(), 1);
    // The log survives a save and is dropped with the rest on death.
    let save = inv.to_save(&r.reg);
    let back = Inventory::from_save(&save, &r.reg, |_| true).expect("load");
    assert_eq!(back, inv);
    let all = inv.drain_all();
    assert_eq!(all.values().sum::<u64>(), expect_mg);
    assert!(inv.logs().is_empty());
}
