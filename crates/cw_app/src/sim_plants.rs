//! App side of the plants (`cw_sim_plants`): registration, the initial patches and the habitat
//! of the lab, and the "Plants & Soil" panel.

use anyhow::{Context, Result};
use cw_data::{MaterialRegistry, PlantRegistry};
use cw_sim_plants::{Cell, Controls, Habitat, Plants, PlantsConfig, PlantsHandle};
use cw_worldgen::LabTerrain;
use cw_worldgen::lab::terrain::Zone;
use std::sync::Arc;

/// `--set` key: 1 turns the plants off (default 0, on).
pub const OFF_KEY: &str = "plants_off";
/// All `--set` keys of this module (so the render settings parser skips them).
pub const KEYS: [&str; 1] = [OFF_KEY];

/// Edge of a hydro cell in metres.
const CELL_M: f32 = 0.4;

/// A round patch of one species in the lab, planted before the simulation starts.
struct Patch {
    species: &'static str,
    centre_m: (f32, f32),
    radius_m: f32,
    /// Dry biomass per cell in mg.
    biomass_mg: u64,
    /// The lab diorama already has this plant as voxels.
    drawn_by_scene: bool,
}

/// The lab meadow: grass with flowers between the trees and bushes of the diorama (their
/// positions are those of the voxel flora of `cw_worldgen`'s lab scene).
const LAB_PATCHES: [Patch; 10] = [
    Patch {
        species: "meadow_grass",
        centre_m: (12.0, 28.0),
        radius_m: 7.0,
        biomass_mg: 10_000,
        drawn_by_scene: false,
    },
    Patch {
        species: "meadow_grass",
        centre_m: (10.0, 12.0),
        radius_m: 4.0,
        biomass_mg: 10_000,
        drawn_by_scene: false,
    },
    Patch {
        species: "wildflower",
        centre_m: (10.0, 26.0),
        radius_m: 2.0,
        biomass_mg: 3_000,
        drawn_by_scene: false,
    },
    Patch {
        species: "wildflower",
        centre_m: (16.0, 32.0),
        radius_m: 2.0,
        biomass_mg: 3_000,
        drawn_by_scene: false,
    },
    Patch {
        species: "berry_bush",
        centre_m: (13.0, 30.0),
        radius_m: 0.4,
        biomass_mg: 30_000,
        drawn_by_scene: true,
    },
    Patch {
        species: "berry_bush",
        centre_m: (19.0, 33.0),
        radius_m: 0.4,
        biomass_mg: 30_000,
        drawn_by_scene: true,
    },
    Patch {
        species: "berry_bush",
        centre_m: (11.0, 14.0),
        radius_m: 0.4,
        biomass_mg: 30_000,
        drawn_by_scene: true,
    },
    Patch {
        species: "oak",
        centre_m: (9.0, 36.0),
        radius_m: 0.4,
        biomass_mg: 20_000,
        drawn_by_scene: true,
    },
    Patch {
        species: "oak",
        centre_m: (15.0, 41.0),
        radius_m: 0.4,
        biomass_mg: 20_000,
        drawn_by_scene: true,
    },
    Patch {
        species: "oak",
        centre_m: (6.0, 24.0),
        radius_m: 0.4,
        biomass_mg: 20_000,
        drawn_by_scene: true,
    },
];

/// Plants one cell of a patch. The trees and bushes of the lab are drawn by its diorama
/// (`cw_worldgen::lab`), so those stands take part in the ecology without placing voxels; the
/// meadow (grass and flowers) and every seedling are drawn by the plants themselves.
fn plant_patch_cell(
    plants: &mut Plants,
    patch: &Patch,
    cell: Cell,
    id: cw_data::SpeciesId,
) -> bool {
    if patch.drawn_by_scene {
        plants
            .layer_mut()
            .plant_without_voxels(cell, id, patch.biomass_mg)
            > 0
    } else {
        plants.layer_mut().plant(cell, id, patch.biomass_mg) > 0
    }
}

/// Plants only establish on the meadow zone of the lab (not in the stream, on its banks or on
/// the rock).
struct LabHabitat(LabTerrain);

impl Habitat for LabHabitat {
    fn is_habitable(&self, cell: Cell) -> bool {
        let (x, z) = (
            (cell.0 as f32 + 0.5) * CELL_M,
            (cell.1 as f32 + 0.5) * CELL_M,
        );
        self.0.zone(x, z, 0.0) == Zone::Meadow
    }
}

/// The plants as the app uses them.
pub struct PlantsTool {
    /// Controls and statistics.
    pub handle: PlantsHandle,
    controls: Controls,
    override_temperature: bool,
    override_moisture: bool,
    override_light: bool,
    temperature_c: f32,
    moisture: f32,
    light: f32,
}

/// Creates the plant subsystem, or `None` when `--set plants_off=1`. In the lab it plants the
/// initial patches and limits seeds to the meadow.
pub fn create(
    overrides: &[(String, f32)],
    materials: &Arc<MaterialRegistry>,
    lab: bool,
) -> Result<Option<(Plants, PlantsTool)>> {
    if crate::sim_hydro::override_value(overrides, OFF_KEY).is_some_and(|v| v > 0.5) {
        return Ok(None);
    }
    let registry =
        Arc::new(PlantRegistry::load_bundled(materials).context("cannot load the plant data")?);
    let (mut plants, handle) = Plants::new(Arc::clone(&registry), PlantsConfig::default());
    // Stands are drawn as voxels (grass greens bare soil, bushes and saplings grow) and chopping,
    // picking and fire are read back from the world.
    plants
        .set_materials(Arc::clone(materials))
        .map_err(|e| anyhow::anyhow!("cannot attach the materials to the plants: {e}"))?;
    if lab {
        let habitat = LabHabitat(LabTerrain::new());
        let mut planted = 0usize;
        for patch in &LAB_PATCHES {
            let Some(id) = registry.id_of(patch.species) else {
                tracing::warn!(
                    species = patch.species,
                    "lab patch names an unknown species"
                );
                continue;
            };
            let r = (patch.radius_m / CELL_M).ceil() as i32;
            let (cx, cz) = (
                (patch.centre_m.0 / CELL_M).floor() as i32,
                (patch.centre_m.1 / CELL_M).floor() as i32,
            );
            for dz in -r..=r {
                for dx in -r..=r {
                    let (x, z) = (cx + dx, cz + dz);
                    let (mx, mz) = (
                        (x as f32 + 0.5) * CELL_M - patch.centre_m.0,
                        (z as f32 + 0.5) * CELL_M - patch.centre_m.1,
                    );
                    if mx * mx + mz * mz <= patch.radius_m * patch.radius_m
                        && habitat.is_habitable((x, z))
                        && plant_patch_cell(&mut plants, patch, (x, z), id)
                    {
                        planted += 1;
                    }
                }
            }
        }
        tracing::info!(planted, "lab plants planted");
        plants.set_habitat(Some(Arc::new(habitat)));
    }
    let tool = PlantsTool {
        handle,
        controls: Controls::default(),
        override_temperature: false,
        override_moisture: false,
        override_light: false,
        temperature_c: 15.0,
        moisture: 0.5,
        light: 1.0,
    };
    Ok(Some((plants, tool)))
}

impl PlantsTool {
    /// The "Plants & Soil" section: vegetated columns, biomass per species, soil nutrients, the
    /// ledger, and overrides of the temperature, soil moisture and light (so a wet and a dry
    /// meadow can be compared at fast time).
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        let s = self.handle.snapshot();
        egui::CollapsingHeader::new("Plants & Soil")
            .default_open(true)
            .show(ui, |ui| {
                if s.periods == 0 {
                    ui.label("waiting for the first update (run the clock)");
                }
                ui.label(format!(
                    "{} vegetated of {} soil columns, {:.1} game days",
                    s.vegetated_columns, s.soil_columns, s.game_days
                ));
                for sp in &s.species {
                    ui.label(format!(
                        "  {}: {:.3} kg in {} columns",
                        sp.display_name, sp.biomass_kg, sp.columns
                    ));
                }
                ui.label(format!(
                    "soil mean: N {:.2}  P {:.3}  K {:.2} g/m2 available",
                    s.mean_available_g_m2[1], s.mean_available_g_m2[2], s.mean_available_g_m2[3]
                ));
                ui.label(format!(
                    "litter mean: C {:.0}  N {:.1} g/m2   transpired {:.4} m3",
                    s.mean_organic_g_m2[0], s.mean_organic_g_m2[1], s.transpired_m3
                ));
                if !s.ledger_checked {
                    ui.label("ledger: not checked yet");
                } else if s.ledger_ok {
                    ui.colored_label(egui::Color32::LIGHT_GREEN, "ledger OK (C N P K, water)");
                } else {
                    ui.colored_label(
                        egui::Color32::LIGHT_RED,
                        format!("ledger DRIFT: {}", s.violations.join("; ")),
                    );
                }
                let mut changed = false;
                changed |= ui
                    .checkbox(&mut self.override_temperature, "set air temperature")
                    .changed();
                if self.override_temperature {
                    changed |= ui
                        .add(egui::Slider::new(&mut self.temperature_c, -20.0..=45.0).text("C"))
                        .changed();
                }
                changed |= ui
                    .checkbox(&mut self.override_moisture, "set soil saturation")
                    .changed();
                if self.override_moisture {
                    changed |= ui
                        .add(egui::Slider::new(&mut self.moisture, 0.0..=1.0).text("saturation"))
                        .changed();
                }
                changed |= ui.checkbox(&mut self.override_light, "set light").changed();
                if self.override_light {
                    changed |= ui
                        .add(egui::Slider::new(&mut self.light, 0.0..=1.0).text("light"))
                        .changed();
                }
                if changed {
                    self.controls = Controls {
                        temperature_k: self
                            .override_temperature
                            .then(|| f64::from(self.temperature_c) + 273.15),
                        moisture: self.override_moisture.then_some(self.moisture),
                        light: self.override_light.then_some(self.light),
                    };
                    self.handle.set_controls(self.controls);
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lab_patches_name_real_species_and_plant_on_the_meadow() {
        let materials = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
        let (plants, _tool) = create(&[], &materials, true)
            .expect("create")
            .expect("on by default");
        let reg = plants.layer().registry();
        for p in &LAB_PATCHES {
            assert!(reg.id_of(p.species).is_some(), "{}", p.species);
        }
        let layer = plants.layer();
        assert!(layer.column_count() > 100);
        for name in ["meadow_grass", "wildflower", "berry_bush", "oak"] {
            let id = reg.id_of(name).expect("species");
            assert!(layer.total_biomass_mg(id) > 0, "{name} was planted");
        }
        assert!(layer.check().is_empty());
    }

    #[test]
    fn plants_off_creates_nothing() {
        let materials = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
        let off = vec![(OFF_KEY.to_owned(), 1.0)];
        assert!(create(&off, &materials, true).expect("create").is_none());
    }
}
