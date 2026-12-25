//! Sculpted shapes as tools and as mass: what an edit takes from the player and gives back, and
//! the inventory item a finished shape becomes.

use cw_core::ids::MaterialId;
use cw_data::MaterialRegistry;
use cw_game::{Efficiency, InventoryError, PartRole, SculptedStats, ToolItem, ToolPart};
use cw_sim_industry::{CompiledTool, MicroGrid, ToolArchetype};
use std::collections::BTreeMap;

/// Micro-voxels of a world voxel (1 cm in 10 cm).
const CELLS_PER_VOXEL: u64 = 1000;
/// Voxels a sculpted shovel takes, and the kerf of a sculpted axe, m (as those of `tools.ron`).
const SCOOP_VOXELS: (u8, u8, u8) = (2, 2, 1);
const CHOP_RADIUS_M: f32 = 0.12;

/// A mass of a material, mg.
pub type Mass = (MaterialId, u64);

/// The player's side of the workspace.
pub trait SculptHands {
    /// Sculpting costs nothing (fly mode, the lab).
    fn is_free(&self) -> bool;
    /// Takes and gives loose materials, all or nothing; an error names the material.
    fn exchange(&self, take: &[Mass], give: &[Mass]) -> Result<(), (MaterialId, InventoryError)>;
    /// Puts `tool` into the player's hand and the `chips` left over into the inventory.
    fn wield(&self, tool: ToolItem, chips: &[Mass]);
    /// Reach of the bare hand, m.
    fn hand_reach_m(&self) -> f32;
    /// Game time factor of dig rates.
    fn dig_time_factor(&self) -> f32;
}

/// Mass of one micro-voxel, mg: 1000 of them weigh one world voxel.
fn cell_mg(registry: &MaterialRegistry, id: MaterialId) -> u64 {
    (registry.voxel_mass_mg(id) + CELLS_PER_VOXEL / 2) / CELLS_PER_VOXEL
}

fn cells_by_material(grid: &MicroGrid) -> BTreeMap<MaterialId, u64> {
    let mut out = BTreeMap::new();
    for id in grid.cells().iter().flatten() {
        *out.entry(*id).or_insert(0) += 1;
    }
    out
}

/// What turning `before` into `after` takes from the inventory and gives back to it.
pub fn edit_masses(
    before: &MicroGrid,
    after: &MicroGrid,
    registry: &MaterialRegistry,
) -> (Vec<Mass>, Vec<Mass>) {
    let (old, new) = (cells_by_material(before), cells_by_material(after));
    let more = |a: &BTreeMap<MaterialId, u64>, b: &BTreeMap<MaterialId, u64>| {
        a.iter()
            .filter_map(|(id, n)| {
                let extra = n.saturating_sub(b.get(id).copied().unwrap_or(0));
                (extra > 0).then(|| (*id, extra * cell_mg(registry, *id)))
            })
            .collect()
    };
    (more(&new, &old), more(&old, &new))
}

/// Why an edit is refused, for the strip.
pub fn refusal(registry: &MaterialRegistry, id: MaterialId, why: &InventoryError) -> String {
    let name = registry.get(id).map_or("?", |m| m.display_name.as_str());
    match why {
        InventoryError::NotEnough { have_mg, wanted_mg } => format!(
            "not enough {name}: {:.1} g needed, {:.1} g carried",
            *wanted_mg as f64 * 1.0e-3,
            *have_mg as f64 * 1.0e-3
        ),
        other => format!("{name}: {other}"),
    }
}

/// The item `tool` (compiled from `grid`) becomes in the hand, and the loose chips that are not
/// part of it. Together they weigh exactly what stood in the workspace.
pub fn take(
    tool: &CompiledTool,
    grid: &MicroGrid,
    registry: &MaterialRegistry,
    hand_reach_m: f32,
) -> (ToolItem, Vec<Mass>) {
    let mut parts: Vec<ToolPart> = tool
        .materials
        .iter()
        .map(|m| ToolPart {
            role: if m.head {
                PartRole::Head
            } else {
                PartRole::Handle
            },
            material: m.material,
            mass_mg: u64::from(m.voxels) * cell_mg(registry, m.material),
        })
        .collect();
    // The working edge first: its material names the head.
    parts.sort_by_key(|p| (p.role != PartRole::Head, p.material != tool.head_material));
    let mut loose = cells_by_material(grid);
    for m in &tool.materials {
        if let Some(n) = loose.get_mut(&m.material) {
            *n -= u64::from(m.voxels);
        }
    }
    let chips = loose
        .into_iter()
        .filter(|(_, n)| *n > 0)
        .map(|(id, n)| (id, n * cell_mg(registry, id)))
        .collect();
    let item = ToolItem {
        tool: format!("Sculpted {}", tool.archetype.label()),
        parts,
        sculpted: Some(SculptedStats {
            hardness_mohs: tool.effective_hardness,
            dig_rate_kg_s: tool.dig_rate_kg_s,
            reach_m: hand_reach_m + tool.length_m,
            footprint_voxels: match tool.archetype {
                ToolArchetype::Shovel => SCOOP_VOXELS,
                _ => (1, 1, 1),
            },
            chop_radius_m: (tool.archetype == ToolArchetype::Axe).then_some(CHOP_RADIUS_M),
            efficiency: Efficiency {
                wood: tool.wood_mult,
                rock: tool.rock_mult,
                soil: tool.soil_mult,
            },
            durability_j: tool.durability_j,
        }),
        worn_j: 0.0,
    };
    (item, chips)
}
