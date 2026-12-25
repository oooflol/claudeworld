//! Harvesting the understory by hand (R8 stage 3): picking berries off a bush or clearing a
//! shrub takes real living biomass out of the stands under it, with its exact C, N, P and K.
//!
//! What may be taken is decided from the species data only: trees (a `Tree` growth form, or for
//! species without a morphology a trunk, no fruit and a canopy of 3 m or more, the rule of the
//! voxel plans) are never harvested this way; berry picking takes from species with a
//! `fruit_material`, and only their fruit share (`fruit_fraction` of the morphology), so a
//! picked bush lives on; clearing takes from every non-tree stand. The mass is returned as the
//! species' own material: the fruit when picking, the trunk (woody stems) or else the foliage
//! when clearing. Biomass that stands in the world as voxels is left alone (it is chopped or
//! picked there). The elements leave the layer as `harvested`, so the ledger stays exact.

use super::{Cell, PlantLayer};
use crate::soil::ELEMENTS;
use cw_core::ids::MaterialId;
use cw_data::{GrowthForm, MaterialRegistry, PlantSpecies, SpeciesId};

/// Edge of a cell in metres (4 voxels of 0.1 m).
const CELL_M: f64 = super::CELL_VOXELS as f64 * cw_core::consts::VOXEL_SIZE_M as f64;
/// Largest radius a harvest reaches, m (an arm's sweep, not a field).
pub const MAX_HARVEST_RADIUS_M: f64 = 3.0;
/// Species without a morphology with a canopy at least this tall (and a trunk, and no fruit)
/// are trees (the rule of the voxel plans).
const TREE_MIN_HEIGHT_M: f32 = 3.0;

/// What one species gave to a harvest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HarvestedPart {
    /// The species it came from.
    pub species: SpeciesId,
    /// The material it is, from the species data.
    pub material: MaterialId,
    /// Dry biomass in milligrams.
    pub mass_mg: u64,
    /// Carbon, nitrogen, phosphorus and potassium in it, micrograms.
    pub elements_ug: [u64; ELEMENTS],
}

/// The yield of [`PlantLayer::harvest_understory_at`], one part per species, in the order the
/// stands were met (nearest cell first, tallest stand first).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UnderstoryHarvest {
    /// The parts.
    pub parts: Vec<HarvestedPart>,
}

impl UnderstoryHarvest {
    /// Whether nothing was taken.
    pub fn is_empty(&self) -> bool {
        self.parts.iter().all(|p| p.mass_mg == 0)
    }

    /// The whole dry mass in milligrams.
    pub fn mass_mg(&self) -> u64 {
        self.parts.iter().map(|p| p.mass_mg).sum()
    }

    /// The whole dry mass in kilograms.
    pub fn mass_kg(&self) -> f64 {
        self.mass_mg() as f64 * 1.0e-6
    }

    /// The elements of all parts, micrograms.
    pub fn elements_ug(&self) -> [u64; ELEMENTS] {
        let mut out = [0; ELEMENTS];
        for p in &self.parts {
            for e in 0..ELEMENTS {
                out[e] += p.elements_ug[e];
            }
        }
        out
    }

    fn add(&mut self, species: SpeciesId, material: MaterialId, mg: u64, ug: [u64; ELEMENTS]) {
        let part = match self.parts.iter_mut().find(|p| p.species == species) {
            Some(p) => p,
            None => {
                self.parts.push(HarvestedPart {
                    species,
                    material,
                    mass_mg: 0,
                    elements_ug: [0; ELEMENTS],
                });
                let last = self.parts.len() - 1;
                &mut self.parts[last]
            }
        };
        part.mass_mg += mg;
        for e in 0..ELEMENTS {
            part.elements_ug[e] += ug[e];
        }
    }
}

/// Whether the species is a tree (never harvested from the understory).
fn is_tree(s: &PlantSpecies) -> bool {
    match &s.morphology {
        Some(m) => m.form == GrowthForm::Tree,
        None => {
            s.trunk_material.is_some()
                && s.fruit_material.is_none()
                && s.canopy_height_m >= TREE_MIN_HEIGHT_M
        }
    }
}

/// The material a harvest of `s` yields, or `None` when this kind of harvest takes nothing
/// from it (or its material is unknown).
fn yield_material(
    s: &PlantSpecies,
    materials: &MaterialRegistry,
    prefer_fruit: bool,
) -> Option<MaterialId> {
    if is_tree(s) {
        return None;
    }
    let name = if prefer_fruit {
        s.fruit_material.as_deref()?
    } else {
        s.trunk_material.as_deref().unwrap_or(&s.foliage_material)
    };
    materials.id_of(name)
}

/// The biomass of a stand of `s` that one harvest may take at most, mg: its fruit share when
/// picking (all of it for a species without a morphology, which has no such number), the whole
/// stand when clearing.
fn harvestable_mg(s: &PlantSpecies, biomass_mg: u64, prefer_fruit: bool) -> u64 {
    match &s.morphology {
        Some(m) if prefer_fruit => (biomass_mg as f64 * f64::from(m.fruit_fraction)) as u64,
        _ => biomass_mg,
    }
}

/// The cells within `radius_m` of `(x_m, z_m)` (by their centres; the cell under the point
/// always), nearest first, ties by cell.
fn cells_near(x_m: f64, z_m: f64, radius_m: f64) -> Vec<Cell> {
    let cell = |m: f64| (m / CELL_M).floor() as i32;
    let home = (cell(x_m), cell(z_m));
    let mut out: Vec<(f64, Cell)> = Vec::new();
    for cz in cell(z_m - radius_m)..=cell(z_m + radius_m) {
        for cx in cell(x_m - radius_m)..=cell(x_m + radius_m) {
            let dx = (f64::from(cx) + 0.5) * CELL_M - x_m;
            let dz = (f64::from(cz) + 0.5) * CELL_M - z_m;
            let d2 = dx * dx + dz * dz;
            if (cx, cz) == home || d2 <= radius_m * radius_m {
                out.push((d2, (cx, cz)));
            }
        }
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    out.into_iter().map(|(_, c)| c).collect()
}

impl PlantLayer {
    /// Takes up to `max_kg` of living understory biomass from the cells within `radius_m`
    /// (at most [`MAX_HARVEST_RADIUS_M`]) of the world position `(x_m, z_m)`: from fruit-bearing
    /// species when `prefer_fruit` (picking berries, at most the fruit share of a stand), else from every non-tree stand (clearing
    /// a shrub). Only biomass not standing as voxels is taken; the biomass and its exact
    /// elements leave the stands and are booked as `harvested`, and are returned to the
    /// caller, who owns them now. A cell without such stands gives nothing: no mass is ever
    /// made. Deterministic: nearest cell first, tallest stand first.
    pub fn harvest_understory_at(
        &mut self,
        materials: &MaterialRegistry,
        x_m: f64,
        z_m: f64,
        radius_m: f64,
        max_kg: f64,
        prefer_fruit: bool,
    ) -> UnderstoryHarvest {
        let mut out = UnderstoryHarvest::default();
        if !(x_m.is_finite() && z_m.is_finite() && max_kg.is_finite() && max_kg > 0.0) {
            return out;
        }
        let radius = if radius_m.is_finite() {
            radius_m.clamp(0.0, MAX_HARVEST_RADIUS_M)
        } else {
            0.0
        };
        let mut left = (max_kg * 1.0e6).min(u64::MAX as f64).floor() as u64;
        let registry = &self.params.registry;
        let yields: Vec<Option<MaterialId>> = registry
            .species()
            .iter()
            .map(|s| yield_material(s, materials, prefer_fruit))
            .collect();
        for cell in cells_near(x_m, z_m, radius) {
            if left == 0 {
                break;
            }
            let i = self.slice_of(cell);
            let Some(col) = self.slices[i].get_mut(&cell) else {
                continue;
            };
            for stand in &mut col.stands {
                if left == 0 {
                    break;
                }
                let Some(material) = yields.get(stand.species.index()).copied().flatten() else {
                    continue;
                };
                let Some(species) = self.params.registry.get(stand.species) else {
                    continue;
                };
                let take = stand
                    .biomass_mg
                    .saturating_sub(stand.placed_mass_mg())
                    .min(harvestable_mg(species, stand.biomass_mg, prefer_fruit))
                    .min(left);
                if take == 0 {
                    continue;
                }
                let mut taken = [0u64; ELEMENTS];
                for e in 0..ELEMENTS {
                    let amount = if take >= stand.biomass_mg {
                        stand.living_ug[e]
                    } else {
                        (u128::from(stand.living_ug[e]) * u128::from(take)
                            / u128::from(stand.biomass_mg)) as u64
                    };
                    stand.living_ug[e] -= amount;
                    taken[e] = amount;
                    self.books.ledger.harvested[e] += u128::from(amount);
                }
                stand.biomass_mg -= take;
                left -= take;
                out.add(stand.species, material, take, taken);
            }
            col.stands.retain(|s| s.biomass_mg > 0);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_nearest_cells_come_first() {
        let cells = cells_near(1.0, 1.0, 0.5);
        assert_eq!(cells[0], (2, 2), "the cell under the point");
        assert!(cells.len() >= 4 && cells.len() <= 9, "{cells:?}");
        assert_eq!(cells_near(-0.1, 0.1, 0.0), vec![(-1, 0)]);
        // Same input, same order.
        assert_eq!(cells_near(3.3, -7.9, 1.2), cells_near(3.3, -7.9, 1.2));
    }
}
