//! Sculpted tools: carried, saved, cycled and dug with by their own figures.
#![allow(clippy::expect_used)] // test helpers, not `#[test]` functions

use cw_core::glam::DVec3;
use cw_core::ids::MaterialId;
use cw_data::{Material, MaterialRegistry, Phase, PlayerData, ToolsData};
use cw_game::{
    ActiveTool, Efficiency, Inventory, InventoryError, Mode, PartRole, Player, SculptedStats,
    ToolItem, ToolPart, voxel_dig_time_s,
};

fn data() -> (MaterialRegistry, ToolsData, Player) {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let tools = ToolsData::load_bundled(&reg).expect("tools");
    let data = PlayerData::load_bundled().expect("player");
    let player = Player::new(&data, DVec3::ZERO, Mode::Survival);
    (reg, tools, player)
}

fn find(reg: &MaterialRegistry, ok: impl Fn(&Material) -> bool) -> MaterialId {
    reg.iter().find(|(_, m)| ok(m)).expect("a material").0
}

fn tagged(reg: &MaterialRegistry, tag: &str) -> MaterialId {
    find(reg, |m| {
        m.phase == Phase::Solid && m.tags.iter().any(|t| t == tag)
    })
}

fn axe(head: MaterialId) -> ToolItem {
    ToolItem {
        tool: "Sculpted Axe".into(),
        parts: vec![ToolPart {
            role: PartRole::Head,
            material: head,
            mass_mg: 800_000,
        }],
        sculpted: Some(SculptedStats {
            hardness_mohs: 7.0,
            dig_rate_kg_s: 0.1,
            reach_m: 2.3,
            footprint_voxels: (1, 1, 1),
            chop_radius_m: Some(0.12),
            efficiency: Efficiency {
                wood: 1.5,
                rock: 0.5,
                soil: 0.75,
            },
            durability_j: 5.0e4,
        }),
        worn_j: 0.0,
    }
}

#[test]
fn a_sculpted_tool_works_by_its_own_figures() {
    let (reg, tools, mut player) = data();
    let (wood, rock) = (tagged(&reg, "wood"), tagged(&reg, "rock"));
    let soil = find(&reg, |m| m.phase == Phase::Granular);
    let def = ToolItem::with_hardest_head(&tools.tools[0], &reg).expect("a tool");
    player.inventory_mut().add_tool(def);
    player.wield(axe(rock));
    assert_eq!(player.active_tool(), Some(1), "in hand at once");
    let tool = player.resolved_tool(&reg, &tools);
    assert_eq!(tool.hardness_mohs, 7.0);
    assert_eq!(tool.dig_rate_kg_s, 0.1 * tools.game_time_factor);
    let even = ActiveTool {
        efficiency: Efficiency::default(),
        ..tool
    };
    for (m, factor) in [(wood, 1.5), (rock, 0.5), (soil, 0.75)] {
        let time = |t| voxel_dig_time_s(&reg, m, t).expect("diggable");
        assert!((time(&even) / time(&tool) - factor).abs() < 1e-6);
    }
    // Q goes round the hand and both tools.
    let mut seen = Vec::new();
    for _ in 0..3 {
        player.cycle_tool();
        seen.push(player.active_tool());
    }
    assert_eq!(seen, [None, Some(0), Some(1)]);
}

#[test]
fn a_sculpted_tool_survives_the_save_and_a_broken_one_is_refused() {
    let (reg, tools, mut player) = data();
    player.wield(axe(tagged(&reg, "rock")));
    let save = player.to_save(0.0, 0.0, &reg);
    let (.., mut back) = data();
    back.restore_inventory(&save, &reg, &tools).expect("load");
    assert_eq!(back.inventory(), player.inventory());
    assert_eq!(back.active_tool(), Some(0));
    let mut bad = save;
    for t in &mut bad.inventory.tools {
        t.sculpted.as_mut().expect("sculpted").dig_rate_kg_s = 0.0;
    }
    assert!(back.restore_inventory(&bad, &reg, &tools).is_err());
}

#[test]
fn an_exchange_is_exact_and_all_or_nothing() {
    let (a, b) = (MaterialId(1), MaterialId(2));
    let mut inv = Inventory::new();
    inv.add(a, 100).expect("add");
    inv.exchange(&[(a, 30)], &[(b, 5)]).expect("enough");
    assert_eq!((inv.material_mg(a), inv.material_mg(b)), (70, 5));
    let before = inv.clone();
    let short = inv.exchange(&[(a, 70), (b, 6)], &[]);
    assert!(matches!(
        short,
        Err((m, InventoryError::NotEnough { have_mg: 5, wanted_mg: 6 })) if m == b
    ));
    assert_eq!(inv, before, "a refused exchange changes nothing");
    assert!(inv.exchange(&[], &[(a, u64::MAX)]).is_err());
    assert_eq!(inv, before);
    inv.exchange(&[(a, 70), (b, 5)], &[]).expect("all of it");
    assert_eq!(inv.materials().count(), 0);
}
