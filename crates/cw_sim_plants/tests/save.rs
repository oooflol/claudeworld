//! The plant layer as a save: exact round trip, the same future, and what is refused.

#![allow(clippy::expect_used)]

use cw_core::coords::{ChunkPos, VoxelPos};
use cw_data::{MaterialRegistry, PlantRegistry};
use cw_sim_plants::{
    Column, Environment, Moisture, PlantLayer, PlantsConfig, PlantsSave, PlantsSaveError,
    SoilColumn,
};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use std::sync::Arc;

const PERIOD: u32 = 4;

fn layer(with_materials: bool) -> PlantLayer {
    let materials = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
    let reg = Arc::new(PlantRegistry::load_bundled(&materials).expect("plants"));
    let cfg = PlantsConfig {
        period_ticks: PERIOD,
        time_factor: 0.05 * 86_400.0 / 0.2,
        ..PlantsConfig::default()
    };
    let mut layer = PlantLayer::new(reg, cfg);
    if with_materials {
        layer.set_materials(materials).expect("materials attach");
    }
    layer
}

fn world() -> VoxelWorld {
    let materials = MaterialRegistry::load_bundled().expect("materials");
    let mut w = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(-64, -64, -64),
        VoxelPos::new(64, 256, 64),
    ));
    for x in -2..2 {
        for y in -2..8 {
            for z in -2..2 {
                w.mark_loaded_air(ChunkPos::new(x, y, z));
            }
        }
    }
    let loam = materials.id_of("loam").expect("loam");
    w.fill_box(
        VoxelPos::new(-64, -64, -64),
        VoxelPos::new(64, 0, 64),
        Voxel::from_material(loam),
    );
    w
}

fn env() -> Environment<'static> {
    Environment {
        temperature_k: 290.0,
        light: 1.0,
        moisture: Moisture::Uniform(0.6),
    }
}

/// Every species on rich soil after some game time, with voxels in the world, a chopped tree, a
/// felled stand (dead roots), soot, manure and water on its way to the climate.
fn lived_in() -> (PlantLayer, VoxelWorld) {
    let (mut layer, mut world) = (layer(true), world());
    let species: Vec<_> = layer.registry().iter().map(|(id, _)| id).collect();
    for x in -8..8 {
        for z in -8..8 {
            let soil = SoilColumn {
                available_ug: [0, 400_000_000, 40_000_000, 400_000_000],
                organic_ug: [600_000_000, 40_000_000, 4_000_000, 4_000_000],
            };
            layer.add_column((x, z), soil);
            let of = (x + 8 + 16 * (z + 8)) as usize % species.len();
            layer.plant((x, z), species[of], 80_000);
            layer.plant((x, z), species[(of + 3) % species.len()], 40_000);
        }
    }
    layer.plant_without_voxels((20, 20), species[0], 10_000);
    for period in 0..12u64 {
        layer.update_all(period * u64::from(PERIOD), &env(), 7);
        layer.materialize_all(&mut world);
        if period == 6 {
            let chopped: Vec<[i32; 3]> = (layer.columns())
                .flat_map(|(_, c)| {
                    c.stands
                        .iter()
                        .flat_map(|s| s.placed().iter().map(|p| p.pos))
                })
                .step_by(3)
                .collect();
            assert!(!chopped.is_empty());
            for [x, y, z] in chopped {
                world.set(VoxelPos::new(x, y, z), Voxel::AIR);
            }
        }
    }
    let gone = layer.column((0, 0)).expect("column").stands[0].species;
    assert!(layer.fell((0, 0), gone) > 0);
    layer.update_all(12 * u64::from(PERIOD), &env(), 7);
    layer.add_pollution((3, 3), 12_345);
    layer.deposit_organic((40, -40), [9, 8, 7, 6]);
    let v = layer.check();
    assert!(v.is_empty(), "{v:?}");
    (layer, world)
}

fn columns(layer: &PlantLayer) -> Vec<((i32, i32), Column)> {
    layer.columns().map(|(c, col)| (c, col.clone())).collect()
}

#[test]
fn a_reloaded_layer_is_the_same_layer_with_the_same_future() {
    let (mut a, mut world_a) = lived_in();
    let text = a.to_save(13).to_ron().expect("text");
    let mut b = layer(true);
    let save = PlantsSave::from_ron(&text).expect("save");
    assert_eq!(save.column_count(), a.column_count());
    assert_eq!(b.restore(&save).expect("restore"), 13);

    assert_eq!(columns(&a), columns(&b), "stands and soil");
    assert_eq!(a.ledger(), b.ledger());
    assert_eq!(a.water(), b.water());
    assert_eq!(a.state_hash(), b.state_hash());
    assert!(b.check().is_empty());
    assert_eq!(b.to_save(13).to_ron().expect("text"), text, "same text");
    let voxels: usize = (b.columns())
        .flat_map(|(_, c)| c.stands.iter().map(|s| s.placed().len()))
        .sum();
    assert!(voxels > 0, "the plants know their voxels");

    // The voxels are saved with the chunks, so both layers stand in the same world.
    let mut world_b = world();
    for (_, column) in columns(&a) {
        for p in column.stands.iter().flat_map(|s| s.placed()) {
            let at = VoxelPos::new(p.pos[0], p.pos[1], p.pos[2]);
            world_b.set(at, world_a.get(at));
        }
    }
    for period in 14..20u64 {
        let tick = period * u64::from(PERIOD);
        for (l, w) in [(&mut a, &mut world_a), (&mut b, &mut world_b)] {
            l.update_all(tick, &env(), 7);
            l.materialize_all(w);
        }
    }
    assert_eq!(a.state_hash(), b.state_hash(), "the same future");
    assert!(b.check().is_empty());
}

#[test]
fn a_changed_plant_shape_redraws_the_plant_and_keeps_its_mass() {
    let (a, _) = lived_in();
    // Without materials there are no plans: every stand forgets its voxels.
    let mut b = layer(false);
    b.restore(&a.to_save(1)).expect("restore");
    assert!(b.check().is_empty());
    assert_eq!(a.totals(), b.totals());
    assert!((b.columns()).all(|(_, c)| c.stands.iter().all(|s| s.placed().is_empty())));
}

#[test]
fn a_broken_save_is_refused_and_changes_nothing() {
    let (a, _) = lived_in();
    let text = a.to_save(1).to_ron().expect("text");
    let cut = &text[..text.len() / 2];
    assert!(matches!(
        PlantsSave::from_ron(cut),
        Err(PlantsSaveError::Format(_))
    ));
    let newer = text.replacen("version:1", "version:99", 1);
    assert!(matches!(
        PlantsSave::from_ron(&newer),
        Err(PlantsSaveError::Version { found: 99 })
    ));
    let mut b = layer(true);
    b.add_column((1, 1), SoilColumn::default());
    let before = b.state_hash();
    let name = a.registry().species()[0].name.clone();
    let renamed = text.replacen(&format!("\"{name}\""), "\"unheard_of\"", 1);
    let save = PlantsSave::from_ron(&renamed).expect("save");
    assert!(matches!(
        b.restore(&save),
        Err(PlantsSaveError::UnknownSpecies(_))
    ));
    // A microgram that nobody booked.
    let forged = text.replacen("organic_in:(9,", "organic_in:(8,", 1);
    assert!(forged != text);
    let save = PlantsSave::from_ron(&forged).expect("save");
    assert!(matches!(
        b.restore(&save),
        Err(PlantsSaveError::Inconsistent(_))
    ));
    assert_eq!(b.state_hash(), before);
}
