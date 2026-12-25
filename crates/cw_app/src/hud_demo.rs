//! `--set hud_demo=1`: puts a worn sculpted axe and some materials into the player's hands for
//! pictures of the HUD (a debug grant: the mass comes from nothing).

use crate::micro_sculpt::take_tool_item;
use cw_data::{MaterialRegistry, Phase, ToolsData};
use cw_game::Player;
use cw_sim_industry::{Blueprint, compile_tool};

/// `--set` key of the demo.
pub const DEMO_KEY: &str = "hud_demo";
/// All `--set` keys of this module (so the render settings parser skips them).
pub const KEYS: [&str; 1] = [DEMO_KEY];
/// Share of the axe's durability that is used up.
const WORN: f64 = 0.38;
/// Kinds of ground carried, and the mass of the first, kg; every next one is this much heavier.
const MATERIALS: usize = 4;
const MASS_KG: f64 = 2.6;

/// Grants the tool and the materials.
pub fn grant(player: &mut Player, registry: &MaterialRegistry, tools: &ToolsData) {
    let blueprint = Blueprint::KnappedAxe.build(registry).ok();
    if let Some(grid) = blueprint
        && let Some(tool) = compile_tool(&grid, registry)
    {
        let (item, _) = take_tool_item(&tool, &grid, registry, tools.hand.reach_m);
        player.wield(item);
        player.wear_active_tool(WORN * f64::from(tool.durability_j), tools);
    }
    let kinds = registry
        .iter()
        .filter(|(_, m)| m.phase == Phase::Granular)
        .take(MATERIALS);
    for (i, (id, _)) in kinds.enumerate() {
        let mass_mg = (MASS_KG * (i + 1) as f64 * cw_game::MG_PER_KG) as u64;
        // An empty inventory has room for it.
        if player.inventory_mut().add(id, mass_mg).is_ok() && player.selected_material().is_none() {
            player.select_material(Some(id));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::glam::DVec3;

    #[test]
    fn the_axe_is_in_hand_and_partly_worn() {
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let tools = ToolsData::load_bundled(&registry).expect("tools");
        let data = cw_data::PlayerData::load_bundled().expect("player");
        let mut p = Player::new(&data, DVec3::ZERO, cw_game::Mode::Survival);
        grant(&mut p, &registry, &tools);
        let left = p.resolved_tool(&registry, &tools).wear_fraction;
        assert!(left.is_some_and(|w| (f64::from(w) - (1.0 - WORN)).abs() < 1e-3));
        assert_eq!(p.inventory().materials().count(), MATERIALS);
        assert!(p.selected_material().is_some());
    }
}
