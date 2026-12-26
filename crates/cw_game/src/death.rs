//! Death (M6 task C, ADR 0006): the inventory goes back into the world.
//!
//! Nothing is deleted. Every material the player carried (loose, and the parts of the tools)
//! becomes whole voxels at the death spot, placed with the re-voxelisation rule of
//! `cw_physics::place_voxels` (the cell the spot rounds to, else the nearest free cell in a fixed
//! order); the remainder under one voxel mass, and anything that could not be placed, is a
//! **stash** with its position that the player picks up by walking to it. So per material
//! `voxels x voxel mass + stash + inventory` is exactly what it was before the death.

use crate::inventory::Inventory;
use cw_core::coords::VoxelPos;
use cw_core::glam::{DQuat, DVec3};
use cw_core::ids::MaterialId;
use cw_data::{MaterialRegistry, Phase};
use cw_physics::place_voxels;
use cw_sim::{SimEvent, VoxelBox};
use cw_voxel::{Voxel, VoxelWorld};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Mass left where the player died, below one voxel of each material (and what the world had no
/// room for).
#[derive(Clone, Debug, PartialEq)]
pub struct Stash {
    /// Where it lies, in world metres.
    pub position_m: [f64; 3],
    /// Mass per material in milligrams.
    pub materials: BTreeMap<MaterialId, u64>,
    /// What the body returned to the world (the residue of its food): a pile that is not picked
    /// up again. A stash of a death is not waste.
    pub waste: bool,
}

impl Stash {
    /// Total mass in milligrams.
    pub fn mass_mg(&self) -> u64 {
        self.materials.values().sum()
    }
}

/// A stash in the player file; materials by name.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StashSave {
    /// Where it lies, in world metres.
    pub position_m: [f64; 3],
    /// Name and mass in milligrams of each material, in id order.
    pub materials: Vec<(String, u64)>,
    /// A pile of waste, not picked up (version 4; older files have none).
    #[serde(default)]
    pub waste: bool,
}

impl Stash {
    /// The stash as written to the player file.
    pub fn to_save(&self, registry: &MaterialRegistry) -> StashSave {
        StashSave {
            position_m: self.position_m,
            materials: self
                .materials
                .iter()
                .map(|(&id, &mg)| {
                    (
                        registry
                            .get(id)
                            .map_or_else(|| format!("#{}", id.0), |m| m.name.clone()),
                        mg,
                    )
                })
                .collect(),
            waste: self.waste,
        }
    }

    /// The stash from the player file; `None` if it names a material the registry does not have
    /// (the caller reports it rather than dropping the mass silently).
    pub fn from_save(save: &StashSave, registry: &MaterialRegistry) -> Option<Self> {
        let mut materials = BTreeMap::new();
        for (name, mg) in &save.materials {
            *materials.entry(registry.id_of(name)?).or_insert(0) += *mg;
        }
        Some(Self {
            position_m: save.position_m,
            materials,
            waste: save.waste,
        })
    }
}

/// What a drop did.
#[derive(Clone, Debug, Default)]
pub struct DropReport {
    /// Voxels written into the world per material.
    pub voxels: BTreeMap<MaterialId, u32>,
    /// What was left as a stash (None when nothing was).
    pub stash: Option<Stash>,
    /// Events for the simulations.
    pub events: Vec<SimEvent>,
    /// Largest distance of a voxel from the spot it rounds to, in voxels (the pile's spread).
    pub max_displacement_voxels: f32,
}

/// Empties the inventory into the world at `at_m` (world metres, where the player died: the
/// feet).
pub fn drop_inventory(
    world: &mut VoxelWorld,
    registry: &MaterialRegistry,
    inventory: &mut Inventory,
    at_m: DVec3,
) -> DropReport {
    let held = inventory.drain_all();
    let mut report = DropReport::default();
    let mut stash: BTreeMap<MaterialId, u64> = BTreeMap::new();
    let mut voxels: Vec<Voxel> = Vec::new();
    for (&material, &mg) in &held {
        let vm = registry.voxel_mass_mg(material);
        let whole = if vm == 0 { 0 } else { mg / vm };
        for _ in 0..whole {
            voxels.push(crate::interaction::laid_voxel(registry, material));
        }
        let rest = mg - whole * vm;
        if rest > 0 {
            *stash.entry(material).or_insert(0) += rest;
        }
    }
    if !voxels.is_empty() {
        // All voxels want the spot of the feet; the placement rule spreads them over the
        // nearest free cells, so the pile grows around it.
        let centers = vec![DVec3::ZERO; voxels.len()];
        let origin = at_m + DVec3::new(0.0, 0.05, 0.0);
        let bounds = world.bounds();
        let placement = place_voxels(
            &voxels,
            &centers,
            origin,
            DQuat::IDENTITY,
            &mut |p: VoxelPos| {
                bounds.contains(p)
                    && (!world.edits_need_loaded() || world.is_loaded(p.chunk()))
                    && registry
                        .get(world.get(p).material())
                        .is_some_and(|m| m.phase == Phase::Gas)
            },
        );
        match placement {
            Some(placement) => {
                report.max_displacement_voxels = placement.max_displacement_voxels;
                let mut region: Option<VoxelBox> = None;
                for (pos, voxel) in placement.cells {
                    if world.set(pos, voxel) {
                        *report.voxels.entry(voxel.material()).or_insert(0) += 1;
                        let single = VoxelBox::single(pos);
                        region = Some(region.map_or(single, |r| r.union(single)));
                    } else {
                        // A blocked edit (an unloaded chunk): the mass stays with the player.
                        *stash.entry(voxel.material()).or_insert(0) +=
                            registry.voxel_mass_mg(voxel.material());
                    }
                }
                if let Some(r) = region {
                    let m = cw_core::glam::IVec3::splat(crate::interaction::EVENT_MARGIN_VOXELS);
                    report.events.push(SimEvent::VoxelsAdded {
                        region: VoxelBox::new(VoxelPos(r.min.0 - m), VoxelPos(r.max.0 + m)),
                    });
                }
            }
            None => {
                // No room within the search radius: everything is a stash.
                for v in &voxels {
                    *stash.entry(v.material()).or_insert(0) += registry.voxel_mass_mg(v.material());
                }
            }
        }
    }
    if !stash.is_empty() {
        report.stash = Some(Stash {
            position_m: at_m.to_array(),
            materials: stash,
            waste: false,
        });
    }
    report
}
