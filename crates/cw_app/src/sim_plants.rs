//! App side of the plants (`cw_sim_plants`): registration, the initial patches and the habitat
//! of the lab, and the "Plants & Soil" panel.

use anyhow::{Context, Result};
use cw_core::glam::DVec3;
use cw_data::{MaterialRegistry, PlantRegistry};
use cw_sim_plants::{Cell, Controls, Habitat, Plants, PlantsConfig, PlantsHandle};
use cw_worldgen::lab::terrain::Zone;
use cw_worldgen::{LabTerrain, WorldPlan};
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

/// Whether a world-plan point `(x, z)` is dry, gentle, snow-free vegetated ground.
pub(crate) fn is_vegetated_ground(plan: &WorldPlan, x: f32, z: f32, max_slope: f32) -> bool {
    let (w, d) = plan.config().size_m;
    if x < 8.0 || z < 8.0 || x >= w - 8.0 || z >= d - 8.0 {
        return false;
    }
    let h = plan.height_m(x, z);
    let wl = plan.water_level_m(x, z);
    if !wl.is_nan() && wl > h {
        return false;
    }
    if plan.slope(x, z) > max_slope {
        return false;
    }
    let id = usize::from(plan.biome_id(x, z));
    let Some(name) = plan.biome_names().get(id) else {
        return false;
    };
    !matches!(
        name.as_str(),
        "ocean" | "beach" | "ice_cap" | "bare_rock" | "desert"
    )
}

/// Seeds only establish on dry, gentle, vegetated ground of the world plan.
struct WorldHabitat(Arc<WorldPlan>);

impl Habitat for WorldHabitat {
    fn is_habitable(&self, cell: Cell) -> bool {
        let (x, z) = (
            (cell.0 as f32 + 0.5) * CELL_M,
            (cell.1 as f32 + 0.5) * CELL_M,
        );
        is_vegetated_ground(&self.0, x, z, 0.65)
    }
}

/// Radius around spawn seeded with live herbaceous forage for the real world's animals, m.
const WORLD_FORAGE_RADIUS_M: f32 = 100.0;
/// Stride in hydro cells when seeding world forage (every 2nd cell = 0.8 m grid, fast startup).
const WORLD_FORAGE_STRIDE: i32 = 2;
/// Initial dry biomass per seeded world forage column, mg (~0.06 kg/m^2).
const WORLD_FORAGE_BIOMASS_MG: u64 = 10_000;

/// Stride in hydro cells of the fruit bushes seeded in the world (2 m): the hand picking a drawn
/// berry bush reaches one or two of them.
const WORLD_BUSH_STRIDE: i32 = 5;
/// Initial dry biomass of a seeded bush, mg (the nitrogen of its 0.16 m^2 of soil allows a little
/// more next to the forage).
const WORLD_BUSH_BIOMASS_MG: u64 = 30_000;

/// Plants `biomass_mg` of a species in every `stride`-th habitable cell within the forage radius
/// of `spawn_m`, without voxels. Returns the number of cells planted.
fn seed_around(
    plants: &mut Plants,
    habitat: &dyn Habitat,
    spawn_m: DVec3,
    id: cw_data::SpeciesId,
    stride: i32,
    biomass_mg: u64,
) -> usize {
    let r = (WORLD_FORAGE_RADIUS_M / CELL_M).ceil() as i32;
    let (cx, cz) = (
        (spawn_m.x as f32 / CELL_M).floor() as i32,
        (spawn_m.z as f32 / CELL_M).floor() as i32,
    );
    let r2 = WORLD_FORAGE_RADIUS_M * WORLD_FORAGE_RADIUS_M;
    let mut planted = 0;
    for z in (cz - r..=cz + r).step_by(stride.max(1) as usize) {
        for x in (cx - r..=cx + r).step_by(stride.max(1) as usize) {
            let (mx, mz) = (
                (x as f32 + 0.5) * CELL_M - spawn_m.x as f32,
                (z as f32 + 0.5) * CELL_M - spawn_m.z as f32,
            );
            if mx * mx + mz * mz <= r2
                && habitat.is_habitable((x, z))
                && plants
                    .layer_mut()
                    .plant_without_voxels((x, z), id, biomass_mg)
                    > 0
            {
                planted += 1;
            }
        }
    }
    planted
}

/// Lets seeds establish only on the vegetated ground of the world `plan`.
pub fn set_world_habitat(plants: &mut Plants, plan: Arc<WorldPlan>) {
    plants.set_habitat(Some(Arc::new(WorldHabitat(plan))));
}

/// Seeds live herbaceous forage (`plant_without_voxels`, so
/// worldgen's micro-voxel ground cover is untouched) around `spawn_m` for real-world wildlife, and
/// the fruit bushes behind the berry bushes the renderer draws there (what `H` picks).
pub fn populate_world(plants: &mut Plants, plan: Arc<WorldPlan>, spawn_m: DVec3) -> usize {
    let (herb, bush) = {
        let reg = plants.layer().registry();
        let first = |f: &dyn Fn(&cw_data::PlantSpecies) -> bool| {
            reg.iter().find(|(_, s)| f(s)).map(|(id, _)| id)
        };
        (
            first(&|s| s.edible_fraction > 0.0 && s.trunk_material.is_none()),
            first(&|s| s.fruit_material.is_some()),
        )
    };
    let habitat = WorldHabitat(plan);
    let mut seed = |id: Option<cw_data::SpeciesId>, stride, biomass_mg| {
        id.map_or(0, |id| {
            seed_around(plants, &habitat, spawn_m, id, stride, biomass_mg)
        })
    };
    let forage = seed(herb, WORLD_FORAGE_STRIDE, WORLD_FORAGE_BIOMASS_MG);
    let bushes = seed(bush, WORLD_BUSH_STRIDE, WORLD_BUSH_BIOMASS_MG);
    tracing::info!(
        forage,
        bushes,
        "world forage and fruit bushes seeded near spawn"
    );
    forage + bushes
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
                    cw_ui::stat_row(
                        ui,
                        &format!("  {}", sp.display_name),
                        &format!(
                            "{} in {} columns",
                            cw_ui::format_quantity(sp.biomass_kg, "kg", 3),
                            sp.columns
                        ),
                    );
                }
                ui.label(format!(
                    "soil mean: N {:.2}  P {:.3}  K {:.2} g/m2 available",
                    s.mean_available_g_m2[1], s.mean_available_g_m2[2], s.mean_available_g_m2[3]
                ));
                ui.label(format!(
                    "litter mean: C {:.0}  N {:.1} g/m2   transpired {:.4} m3",
                    s.mean_organic_g_m2[0], s.mean_organic_g_m2[1], s.transpired_m3
                ));
                cw_ui::ledger_badge(
                    ui,
                    "ledger (C N P K, water)",
                    cw_ui::ledger_status(s.ledger_checked, s.ledger_ok),
                    &s.violations.join("; "),
                );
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

    struct Everywhere;
    impl Habitat for Everywhere {
        fn is_habitable(&self, _cell: Cell) -> bool {
            true
        }
    }

    #[test]
    fn every_place_near_the_spawn_has_a_fruit_bush_within_reach() {
        let materials = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
        let (mut plants, _tool) = create(&[], &materials, false)
            .expect("create")
            .expect("on by default");
        let bush = plants.layer().registry().id_of("berry_bush").expect("bush");
        let spawn = DVec3::new(2000.3, 180.0, 1999.9);
        let n = seed_around(
            &mut plants,
            &Everywhere,
            spawn,
            bush,
            WORLD_BUSH_STRIDE,
            WORLD_BUSH_BIOMASS_MG,
        );
        assert!((7_000..9_000).contains(&n), "{n}");
        for (dx, dz) in [(0.0, 0.0), (31.3, -20.7), (-64.9, 5.2), (1.1, 88.8)] {
            let h = plants.layer_mut().harvest_understory_at(
                &materials,
                spawn.x + dx,
                spawn.z + dz,
                1.5,
                0.25,
                true,
            );
            assert!(h.mass_mg() > 1_000, "{h:?}");
        }
        assert!(plants.layer().check().is_empty());
    }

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
