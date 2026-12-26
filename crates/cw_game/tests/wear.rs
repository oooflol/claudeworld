//! Tools wear with the work they do, break at the end of it and leave their mass behind.
#![allow(clippy::expect_used)] // test helpers, not `#[test]` functions

use cw_core::coords::VoxelPos;
use cw_core::glam::{DVec3, Vec3};
use cw_core::ids::MaterialId;
use cw_data::{MaterialRegistry, Phase, PlayerData, ToolsData};
use cw_game::{
    ActiveTool, BodyTarget, Efficiency, Felling, InteractEnv, MG_PER_KG, Mode, PartRole, Player,
    PlayerEvent, PlayerInput, SculptedStats, ToolItem, ToolPart, dig_work_j,
};
use cw_voxel::{UnloadedPolicy, Voxel, VoxelBounds, VoxelWorld};

const DT_S: f32 = 0.05;

struct Rig {
    reg: MaterialRegistry,
    tools: ToolsData,
    player: Player,
    world: VoxelWorld,
    wood: MaterialId,
    rock: MaterialId,
}

/// The player in front of a wall of `wood` or rock, looking at it.
fn rig(wall_of_wood: bool) -> Rig {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let tools = ToolsData::load_bundled(&reg).expect("tools");
    let data = PlayerData::load_bundled().expect("player data");
    let tagged = |tag: &str| {
        let is = |m: &cw_data::Material| {
            m.phase == Phase::Solid && m.tags.iter().any(|t| t == tag) && m.hardness_mohs.is_some()
        };
        reg.iter().find(|(_, m)| is(m)).expect("a material").0
    };
    let (wood, rock) = (tagged("wood"), tagged("rock"));
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(64, 64, 64),
    ));
    let wall = if wall_of_wood { wood } else { rock };
    world.fill_box(
        VoxelPos::new(20, 0, 0),
        VoxelPos::new(64, 64, 64),
        Voxel::from_material(wall),
    );
    let player = Player::new(&data, DVec3::new(1.6, 1.0, 3.25), Mode::Survival);
    Rig {
        reg,
        tools,
        player,
        world,
        wood,
        rock,
    }
}

impl Rig {
    fn axe(&self, durability_j: f32) -> ToolItem {
        ToolItem {
            tool: "Sculpted Axe".into(),
            parts: vec![
                ToolPart {
                    role: PartRole::Head,
                    material: self.rock,
                    mass_mg: 800_001,
                },
                ToolPart {
                    role: PartRole::Handle,
                    material: self.wood,
                    mass_mg: 200_003,
                },
            ],
            sculpted: Some(SculptedStats {
                hardness_mohs: 9.0,
                dig_rate_kg_s: 1.0,
                reach_m: 2.3,
                footprint_voxels: (1, 1, 1),
                chop_radius_m: None,
                efficiency: Efficiency::default(),
                durability_j,
            }),
            worn_j: 0.0,
        }
    }

    /// Digs until `voxels` more are in the inventory; returns the events.
    fn dig(&mut self, voxels: u64) -> Vec<PlayerEvent> {
        let input = PlayerInput {
            yaw_rad: std::f32::consts::FRAC_PI_2,
            dig: true,
            ..PlayerInput::default()
        };
        let mut dug = 0;
        for _ in 0..20_000 {
            let env = InteractEnv {
                registry: &self.reg,
                tools: &self.tools,
                unloaded: UnloadedPolicy::Air,
                displace: None,
            };
            let events = self.player.interact(&input, &mut self.world, env, DT_S);
            dug += events.len() as u64;
            if dug == voxels {
                return self.player.take_events();
            }
        }
        panic!("dug {dug} of {voxels} voxels");
    }

    fn fraction(&self) -> Option<f32> {
        self.player
            .resolved_tool(&self.reg, &self.tools)
            .wear_fraction
    }
}

#[test]
fn mining_and_chopping_wear_a_sculpted_tool_by_mass_and_hardness() {
    for of_wood in [false, true] {
        let mut r = rig(of_wood);
        let wall = if of_wood { r.wood } else { r.rock };
        let m = r.reg.get(wall).expect("the wall");
        let voxel_j = r.reg.voxel_mass_mg(wall) as f64 / MG_PER_KG
            * f64::from(m.hardness_mohs.expect("hard"))
            * f64::from(r.tools.wear.solid_j_per_kg_mohs);
        let axe = r.axe(10.0 * voxel_j as f32);
        r.player.wield(axe);
        assert_eq!(r.fraction(), Some(1.0));
        assert!(r.dig(3).is_empty());
        let left = r.fraction().expect("it wears");
        assert!((left - 0.7).abs() < 1e-4, "{left}");
    }
}

#[test]
fn a_stroke_into_a_felled_trunk_wears_like_the_wood_of_its_sphere() {
    let mut r = rig(true);
    let axe = r.axe(1.0e4);
    r.player.wield(axe);
    let tool = ActiveTool {
        chop_radius_m: Some(0.12),
        ..r.player.resolved_tool(&r.reg, &r.tools)
    };
    let target = BodyTarget {
        body: 1,
        local_m: Vec3::ZERO,
        material: r.wood,
        mass_kg: 100.0,
    };
    let mut felling = Felling::new();
    while felling
        .chop_tick(&r.reg, &tool, Some(&target), true, 0.05)
        .expect("cuts")
        .is_none()
    {}
    let work_j = Felling::stroke_work_j(&r.reg, &r.tools, &tool, r.wood);
    let voxels = work_j / dig_work_j(&r.reg, &r.tools, r.wood);
    assert!((7.0..7.5).contains(&voxels), "{voxels}");
    r.player.wear_active_tool(work_j, &r.tools);
    let left = r.fraction().expect("it wears");
    assert!((f64::from(left) - (1.0 - work_j / 1.0e4)).abs() < 1e-5);
}

#[test]
fn wear_survives_the_save_and_an_older_file_has_none() {
    let mut r = rig(false);
    let axe = r.axe(1.0e4);
    r.player.wield(axe);
    r.dig(5);
    let worn = r.fraction().expect("it wears");
    assert!(worn < 1.0);
    let save = r.player.to_save(0.0, 0.0, &r.reg);
    let text = ron::to_string(&save).expect("writes");
    let read = |text: &str| ron::from_str::<cw_game::PlayerSave>(text).expect("reads");
    let mut back = rig(false);
    (back.player)
        .restore_inventory(&read(&text), &r.reg, &r.tools)
        .expect("restores");
    assert_eq!(back.fraction(), Some(worn));
    assert_eq!(back.player.inventory(), r.player.inventory());
    let field = format!(",worn_j:{:?}", r.player.inventory().tools()[0].worn_j);
    assert!(text.contains(&field), "{text}");
    (back.player)
        .restore_inventory(&read(&text.replace(&field, "")), &r.reg, &r.tools)
        .expect("restores");
    assert_eq!(back.fraction(), Some(1.0));
    let mut bad = save;
    bad.inventory.tools[0].worn_j = f32::NAN;
    assert!(
        (back.player)
            .restore_inventory(&bad, &r.reg, &r.tools)
            .is_err()
    );
}

#[test]
fn a_worn_out_tool_breaks_into_its_mass_and_the_next_one_is_in_hand() {
    let mut r = rig(false);
    let voxel_j = dig_work_j(&r.reg, &r.tools, r.rock) as f32;
    let (weak, strong) = (r.axe(1.5 * voxel_j), r.axe(2.5 * voxel_j));
    r.player.wield(weak);
    r.player.inventory_mut().add_tool(strong);
    let (rock_mg, wood_mg) = {
        let inv = r.player.inventory();
        (inv.total_material_mg(r.rock), inv.total_material_mg(r.wood))
    };
    assert!(r.dig(1).is_empty());
    let broke = PlayerEvent::ToolBroke {
        tool: "Sculpted Axe".into(),
    };
    assert_eq!(r.dig(1), std::slice::from_ref(&broke));
    assert_eq!(r.player.inventory().tools().len(), 1);
    assert_eq!(r.player.active_tool(), Some(0), "the next tool");
    assert_eq!(r.fraction(), Some(1.0));
    assert_eq!(r.dig(3), [broke]);
    assert_eq!(r.player.active_tool(), None, "the hand after the last");
    let inv = r.player.inventory();
    let dug_mg = 5 * r.reg.voxel_mass_mg(r.rock);
    assert_eq!(inv.total_material_mg(r.rock), rock_mg + dug_mg);
    assert_eq!(inv.material_mg(r.wood), wood_mg, "the handles are loose");
}

#[test]
fn the_hand_never_wears_and_a_defined_tool_only_if_the_data_say_so() {
    let mut r = rig(false);
    r.player.wear_active_tool(1.0e12, &r.tools);
    assert_eq!((r.fraction(), r.player.active_tool()), (None, None));
    assert!(r.player.take_events().is_empty());
    r.tools.tools[0].durability_j = None;
    let def = r.tools.tools[0].clone();
    let item = ToolItem::with_hardest_head(&def, &r.reg).expect("a tool");
    r.player.wield(item);
    r.player.wear_active_tool(1.0e12, &r.tools);
    assert_eq!((r.fraction(), r.player.active_tool()), (None, Some(0)));
    r.tools.tools[0].durability_j = Some(100.0);
    r.player.wear_active_tool(25.0, &r.tools);
    assert_eq!(r.fraction(), Some(0.75));
    r.player.wear_active_tool(75.0, &r.tools);
    assert_eq!(r.player.active_tool(), None);
}
