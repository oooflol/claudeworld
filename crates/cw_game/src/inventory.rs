//! The inventory: material mass in integer milligrams, plus tool items (M6 task B).
//!
//! Everything the player carries is a mass of some material. Digging moves the mass of a voxel
//! (`MaterialRegistry::voxel_mass_mg`, an integer) from the world into the inventory and placing
//! moves it back, so `voxels x voxel mass + inventory` is conserved exactly per material. A tool
//! item keeps the masses of the materials it was made of; they count in the inventory's mass.

use cw_core::ids::MaterialId;
use cw_data::{MaterialRegistry, ToolDef};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

/// Milligrams in a kilogram.
pub const MG_PER_KG: f64 = 1.0e6;

/// Errors of inventory moves and of loading a saved inventory.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum InventoryError {
    /// A take asked for more than the inventory holds.
    #[error("the inventory holds {have_mg} mg of the material, {wanted_mg} mg were asked for")]
    NotEnough {
        /// Mass held in milligrams.
        have_mg: u64,
        /// Mass asked for in milligrams.
        wanted_mg: u64,
    },
    /// The total mass overflowed 64 bits (about 1.8e13 tonnes).
    #[error("the inventory mass overflows")]
    Overflow,
    /// A saved inventory names a material the registry does not have.
    #[error("the saved inventory names the unknown material `{0}`")]
    UnknownMaterial(String),
    /// A saved tool names a tool the data does not have.
    #[error("the saved inventory names the unknown tool `{0}`")]
    UnknownTool(String),
}

/// What a part of a tool is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PartRole {
    /// The working end: its material gives the tool its hardness.
    Head,
    /// The handle.
    Handle,
}

/// One part of a tool item: a mass of a material.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ToolPart {
    /// Head or handle.
    pub role: PartRole,
    /// What it is made of.
    pub material: MaterialId,
    /// Its mass in milligrams.
    pub mass_mg: u64,
}

/// A tool the player holds: a definition from `tools.ron` (by name) and the masses it was made
/// of. The hardness of the tool is that of the head's material.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolItem {
    /// Name of the tool definition (`ToolDef::name`).
    pub tool: String,
    /// The parts, head first.
    pub parts: Vec<ToolPart>,
}

fn kg_to_mg(kg: f32) -> u64 {
    (f64::from(kg) * MG_PER_KG).round() as u64
}

impl ToolItem {
    /// A tool of definition `def` with the given head and handle materials and the masses of the
    /// definition. (Crafting, which takes the masses from the inventory, comes in task D; this
    /// builds the item itself.)
    pub fn new(def: &ToolDef, head: MaterialId, handle: MaterialId) -> Self {
        Self {
            tool: def.name.clone(),
            parts: vec![
                ToolPart {
                    role: PartRole::Head,
                    material: head,
                    mass_mg: kg_to_mg(def.head_mass_kg),
                },
                ToolPart {
                    role: PartRole::Handle,
                    material: handle,
                    mass_mg: kg_to_mg(def.handle_mass_kg),
                },
            ],
        }
    }

    /// A tool of definition `def` made of the hardest material that fits its head role (the
    /// lowest id among equals) and the first that fits its handle role, or `None` if either
    /// role matches nothing. A debug grant of the app uses it; crafting (task D) chooses from
    /// the inventory instead.
    pub fn with_hardest_head(def: &ToolDef, registry: &MaterialRegistry) -> Option<Self> {
        let hardness = |m: &cw_data::Material| m.hardness_mohs.unwrap_or(0.0);
        let head = registry
            .iter()
            .filter(|(_, m)| def.head.matches(m))
            .fold(None::<(MaterialId, f32)>, |best, (id, m)| match best {
                Some((_, h)) if h >= hardness(m) => best,
                _ => Some((id, hardness(m))),
            })?
            .0;
        let handle = registry.iter().find(|(_, m)| def.handle.matches(m))?.0;
        Some(Self::new(def, head, handle))
    }

    /// The material of the head, which gives the hardness.
    pub fn head_material(&self) -> Option<MaterialId> {
        self.parts
            .iter()
            .find(|p| p.role == PartRole::Head)
            .map(|p| p.material)
    }

    /// Total mass of the parts in milligrams.
    pub fn mass_mg(&self) -> u64 {
        self.parts.iter().map(|p| p.mass_mg).sum()
    }
}

/// The player's inventory.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Inventory {
    materials: BTreeMap<MaterialId, u64>,
    tools: Vec<ToolItem>,
}

impl Inventory {
    /// An empty inventory.
    pub fn new() -> Self {
        Self::default()
    }

    /// Mass held of a material, in milligrams.
    pub fn material_mg(&self, id: MaterialId) -> u64 {
        self.materials.get(&id).copied().unwrap_or(0)
    }

    /// The materials held (loose, not in tools) in id order, each with its mass in milligrams.
    pub fn materials(&self) -> impl Iterator<Item = (MaterialId, u64)> + '_ {
        self.materials.iter().map(|(&id, &mg)| (id, mg))
    }

    /// The tools held.
    pub fn tools(&self) -> &[ToolItem] {
        &self.tools
    }

    /// Adds `mass_mg` of a material.
    pub fn add(&mut self, id: MaterialId, mass_mg: u64) -> Result<(), InventoryError> {
        if mass_mg == 0 {
            return Ok(());
        }
        let held = self.materials.entry(id).or_insert(0);
        *held = held.checked_add(mass_mg).ok_or(InventoryError::Overflow)?;
        Ok(())
    }

    /// Takes `mass_mg` of a material; nothing changes when the inventory holds less.
    pub fn take(&mut self, id: MaterialId, mass_mg: u64) -> Result<(), InventoryError> {
        let have_mg = self.material_mg(id);
        let left = have_mg
            .checked_sub(mass_mg)
            .ok_or(InventoryError::NotEnough {
                have_mg,
                wanted_mg: mass_mg,
            })?;
        if left == 0 {
            self.materials.remove(&id);
        } else {
            self.materials.insert(id, left);
        }
        Ok(())
    }

    /// Empties the inventory and returns everything it held as masses per material, tool parts
    /// included (a death drops the materials of the tools).
    pub fn drain_all(&mut self) -> BTreeMap<MaterialId, u64> {
        let mut all = std::mem::take(&mut self.materials);
        for part in std::mem::take(&mut self.tools)
            .iter()
            .flat_map(|t| &t.parts)
        {
            *all.entry(part.material).or_insert(0) += part.mass_mg;
        }
        all.retain(|_, mg| *mg > 0);
        all
    }

    /// Adds a tool item.
    pub fn add_tool(&mut self, tool: ToolItem) {
        self.tools.push(tool);
    }

    /// Mass of all loose materials in milligrams.
    pub fn loose_mass_mg(&self) -> u64 {
        self.materials.values().sum()
    }

    /// Total mass in milligrams: loose materials and the parts of the tools.
    pub fn mass_mg(&self) -> u64 {
        self.loose_mass_mg() + self.tools.iter().map(ToolItem::mass_mg).sum::<u64>()
    }

    /// Total mass in kilograms.
    pub fn mass_kg(&self) -> f64 {
        self.mass_mg() as f64 / MG_PER_KG
    }

    /// Mass of a material in milligrams counting the parts of tools made of it (the ledger of a
    /// material: voxels x voxel mass + this is constant).
    pub fn total_material_mg(&self, id: MaterialId) -> u64 {
        self.material_mg(id)
            + self
                .tools
                .iter()
                .flat_map(|t| t.parts.iter())
                .filter(|p| p.material == id)
                .map(|p| p.mass_mg)
                .sum::<u64>()
    }

    /// The inventory as it is written to the player file (materials by name, so a save survives
    /// a change of the material ids).
    pub fn to_save(&self, registry: &MaterialRegistry) -> InventorySave {
        let name = |id: MaterialId| {
            registry
                .get(id)
                .map_or_else(|| format!("#{}", id.0), |m| m.name.clone())
        };
        InventorySave {
            materials: self.materials().map(|(id, mg)| (name(id), mg)).collect(),
            tools: self
                .tools
                .iter()
                .map(|t| ToolSave {
                    tool: t.tool.clone(),
                    parts: t
                        .parts
                        .iter()
                        .map(|p| (p.role, name(p.material), p.mass_mg))
                        .collect(),
                })
                .collect(),
        }
    }

    /// Restores an inventory from the player file. `known_tool` says whether a tool name is in
    /// the tool data. An unknown material or tool is an error: the caller decides what to do
    /// with the player (mass is never dropped silently).
    pub fn from_save(
        save: &InventorySave,
        registry: &MaterialRegistry,
        known_tool: impl Fn(&str) -> bool,
    ) -> Result<Self, InventoryError> {
        let id_of = |name: &str| {
            registry
                .id_of(name)
                .ok_or_else(|| InventoryError::UnknownMaterial(name.to_string()))
        };
        let mut inv = Self::new();
        for (name, mg) in &save.materials {
            inv.add(id_of(name)?, *mg)?;
        }
        for t in &save.tools {
            if !known_tool(&t.tool) {
                return Err(InventoryError::UnknownTool(t.tool.clone()));
            }
            let parts = t
                .parts
                .iter()
                .map(|(role, name, mass_mg)| {
                    Ok(ToolPart {
                        role: *role,
                        material: id_of(name)?,
                        mass_mg: *mass_mg,
                    })
                })
                .collect::<Result<Vec<_>, InventoryError>>()?;
            inv.tools.push(ToolItem {
                tool: t.tool.clone(),
                parts,
            });
        }
        Ok(inv)
    }
}

/// A tool item in the player file.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolSave {
    /// Name of the tool definition.
    pub tool: String,
    /// Role, material name and mass in milligrams of each part.
    pub parts: Vec<(PartRole, String, u64)>,
}

/// The inventory in the player file (version 2). Materials are named, not numbered.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InventorySave {
    /// Loose materials: name and mass in milligrams, in id order.
    #[serde(default)]
    pub materials: Vec<(String, u64)>,
    /// The tools.
    #[serde(default)]
    pub tools: Vec<ToolSave>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn registry() -> MaterialRegistry {
        MaterialRegistry::load_bundled().expect("materials")
    }

    #[test]
    fn add_and_take_are_exact_and_refuse_to_overdraw() {
        let mut inv = Inventory::new();
        let id = MaterialId(3);
        inv.add(id, 1_000).expect("add");
        inv.add(id, 234).expect("add");
        assert_eq!(inv.material_mg(id), 1_234);
        assert_eq!(
            inv.take(id, 2_000),
            Err(InventoryError::NotEnough {
                have_mg: 1_234,
                wanted_mg: 2_000
            })
        );
        assert_eq!(inv.material_mg(id), 1_234, "a refused take changes nothing");
        inv.take(id, 1_234).expect("take all");
        assert_eq!(inv.materials().count(), 0, "an empty entry is removed");
        assert_eq!(inv.mass_mg(), 0);
    }

    #[test]
    fn tools_count_in_the_mass_and_the_material_ledger() {
        let reg = registry();
        let tools = cw_data::ToolsData::load_bundled(&reg).expect("tools");
        let def = &tools.tools[0];
        let head = tools.head_candidates(def, &reg)[0];
        let handle = reg
            .iter()
            .find(|(_, m)| def.handle.matches(m))
            .map(|(id, _)| id)
            .expect("a handle material");
        let item = ToolItem::new(def, head, handle);
        let mut inv = Inventory::new();
        inv.add_tool(item.clone());
        inv.add(head, 5_000).expect("add");
        assert_eq!(inv.mass_mg(), item.mass_mg() + 5_000);
        assert!(inv.total_material_mg(head) >= 5_000 + item.parts[0].mass_mg);
        assert_eq!(item.head_material(), Some(head));
    }

    #[test]
    fn the_save_round_trips_and_names_materials() {
        let reg = registry();
        let tools = cw_data::ToolsData::load_bundled(&reg).expect("tools");
        let def = &tools.tools[0];
        let head = tools.head_candidates(def, &reg)[0];
        let mut inv = Inventory::new();
        inv.add(head, 42).expect("add");
        inv.add_tool(ToolItem::new(def, head, head));
        let save = inv.to_save(&reg);
        assert!(
            save.materials[0]
                .0
                .chars()
                .all(|c| c.is_ascii_lowercase() || c == '_')
        );
        let back = Inventory::from_save(&save, &reg, |n| tools.tool(n).is_some()).expect("load");
        assert_eq!(back, inv);
        let mut bad = save.clone();
        bad.materials[0].0 = "no_such_material".to_string();
        assert_eq!(
            Inventory::from_save(&bad, &reg, |_| true),
            Err(InventoryError::UnknownMaterial("no_such_material".into()))
        );
        assert!(matches!(
            Inventory::from_save(&save, &reg, |_| false),
            Err(InventoryError::UnknownTool(_))
        ));
    }
}
