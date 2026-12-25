//! Hand harvests of the understory (R8 stage 3): real biomass and its exact C, N, P, K leave the
//! stands and the ledger stays closed.

#![allow(clippy::expect_used)]

use cw_core::coords::{ChunkPos, VoxelPos};
use cw_data::{MaterialRegistry, PlantRegistry, SpeciesId};
use cw_sim::Sim;
use cw_sim_plants::soil::ELEMENTS;
use cw_sim_plants::{
    HarvestRequest, PlantLayer, Plants, PlantsConfig, SoilColumn, UnderstoryHarvest,
};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use std::sync::Arc;

struct Fixture {
    layer: PlantLayer,
    mats: Arc<MaterialRegistry>,
    reg: Arc<PlantRegistry>,
}

fn rich() -> SoilColumn {
    SoilColumn {
        available_ug: [0, 400_000_000, 40_000_000, 400_000_000],
        organic_ug: [600_000_000, 40_000_000, 4_000_000, 4_000_000],
    }
}

/// 6 x 6 cells (2.4 m) of rich soil with nothing on it.
fn fixture() -> Fixture {
    let mats = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
    let reg = Arc::new(PlantRegistry::load_bundled(&mats).expect("plants"));
    let mut layer = PlantLayer::new(Arc::clone(&reg), PlantsConfig::default());
    for z in 0..6 {
        for x in 0..6 {
            layer.add_column((x, z), rich());
        }
    }
    Fixture { layer, mats, reg }
}

impl Fixture {
    fn id(&self, name: &str) -> SpeciesId {
        self.reg.id_of(name).expect("species")
    }

    /// Harvests and checks the books: what left the living plants is what was returned and what
    /// the ledger calls harvested, element by element, and the mass likewise.
    fn harvest(&mut self, at: (f64, f64), radius: f64, kg: f64, fruit: bool) -> UnderstoryHarvest {
        let mass = |l: &PlantLayer| -> u64 {
            l.columns()
                .flat_map(|(_, c)| c.stands.iter())
                .map(|s| s.biomass_mg)
                .sum()
        };
        let (mg0, living0, out0) = (
            mass(&self.layer),
            self.layer.totals().living,
            self.layer.ledger().harvested,
        );
        let h = self
            .layer
            .harvest_understory_at(&self.mats, at.0, at.1, radius, kg, fruit);
        let ug = h.elements_ug();
        for e in 0..ELEMENTS {
            let got = u128::from(ug[e]);
            assert_eq!(living0[e] - self.layer.totals().living[e], got, "{e}");
            assert_eq!(self.layer.ledger().harvested[e] - out0[e], got, "{e}");
        }
        assert_eq!(mg0 - mass(&self.layer), h.mass_mg());
        let v = self.layer.check();
        assert!(v.is_empty(), "{v:?}");
        h
    }
}

#[test]
fn picking_takes_the_fruit_share_of_the_bush_only() {
    let mut f = fixture();
    let (bush, grass, oak) = (f.id("berry_bush"), f.id("meadow_grass"), f.id("oak"));
    let planted = f.layer.plant((2, 2), bush, 200_000);
    let grass_mg = f.layer.plant((2, 2), grass, 50_000);
    f.layer.plant((3, 2), oak, 80_000);
    let h = f.harvest((1.0, 1.0), 1.0, 5.0, true);
    assert_eq!(h.parts.len(), 1);
    let part = h.parts[0];
    assert_eq!(part.species, bush);
    assert_eq!(Some(part.material), f.mats.id_of("berries"));
    let share = f
        .reg
        .get(bush)
        .and_then(|s| s.morphology.as_ref())
        .map(|m| f64::from(m.fruit_fraction))
        .expect("morphology");
    assert_eq!(part.mass_mg, (planted as f64 * share) as u64);
    assert!(part.elements_ug.iter().all(|&ug| ug > 0));
    // The bush lives on, the others are untouched.
    assert_eq!(f.layer.biomass_mg((2, 2), bush), planted - part.mass_mg);
    assert_eq!(f.layer.biomass_mg((2, 2), grass), grass_mg);
}

#[test]
fn clearing_takes_whole_stands_but_never_trees() {
    let mut f = fixture();
    let (bush, oak) = (f.id("berry_bush"), f.id("oak"));
    let bush_mg = f.layer.plant((2, 2), bush, 200_000);
    let oak_mg = f.layer.plant((2, 2), oak, 80_000);
    let h = f.harvest((1.0, 1.0), 1.0, 5.0, false);
    assert_eq!(h.mass_mg(), bush_mg);
    assert_eq!(Some(h.parts[0].material), f.mats.id_of("oak_wood"));
    assert_eq!(f.layer.biomass_mg((2, 2), bush), 0);
    assert_eq!(f.layer.biomass_mg((2, 2), oak), oak_mg);
}

#[test]
fn the_limit_holds_and_partial_harvests_add_up_to_the_whole() {
    let mut f = fixture();
    let bush = f.id("berry_bush");
    let planted = f.layer.plant((2, 2), bush, 200_000) + f.layer.plant((3, 2), bush, 100_000);
    let living = f.layer.totals().living;
    let (mut mg, mut ug) = (0, [0u128; ELEMENTS]);
    // Odd amounts, so the elements round at every step.
    for _ in 0..100 {
        let h = f.harvest((1.0, 1.0), 1.0, 0.007_013, false);
        assert!(h.mass_mg() <= 7_013);
        mg += h.mass_mg();
        for (sum, part) in ug.iter_mut().zip(h.elements_ug()) {
            *sum += u128::from(part);
        }
    }
    assert_eq!(mg, planted, "everything, and nothing more");
    assert_eq!(ug, living, "no microgram lost to rounding");
}

#[test]
fn nothing_there_or_a_bad_request_gives_nothing() {
    let mut f = fixture();
    let grass = f.id("meadow_grass");
    f.layer.plant((2, 2), grass, 50_000);
    assert!(f.harvest((1.0, 1.0), 1.0, 5.0, true).is_empty(), "no fruit");
    assert!(f.harvest((500.0, 1.0), 1.0, 5.0, false).is_empty());
    for (x, r, kg) in [
        (f64::NAN, 1.0, 1.0),
        (1.0, 1.0, f64::NAN),
        (1.0, 1.0, -1.0),
        (1.0, 1.0, 0.0),
    ] {
        assert!(f.harvest((x, 1.0), r, kg, false).is_empty());
    }
}

#[test]
fn biomass_standing_as_voxels_stays_in_the_world() {
    let mut f = fixture();
    f.layer
        .set_materials(Arc::clone(&f.mats))
        .expect("materials attach");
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
    w.fill_box(
        VoxelPos::new(-64, -64, -64),
        VoxelPos::new(64, 0, 64),
        Voxel::from_material(f.mats.id_of("loam").expect("loam")),
    );
    let bush = f.id("berry_bush");
    for z in 0..6 {
        for x in 0..6 {
            f.layer.plant((x, z), bush, 600_000);
        }
    }
    f.layer.materialize_all(&mut w);
    let placed = |l: &PlantLayer| -> u64 {
        l.columns()
            .flat_map(|(_, c)| c.stands.iter())
            .map(|s| s.placed_mass_mg())
            .sum()
    };
    let before = placed(&f.layer);
    assert!(before > 0, "some bush stands as voxels");
    f.harvest((1.2, 1.2), 3.0, 1000.0, false);
    assert_eq!(placed(&f.layer), before);
    assert_eq!(
        f.layer.total_biomass_mg(bush),
        before,
        "only voxels are left"
    );
}

#[test]
fn requests_through_the_handle_are_served_once_in_order() {
    let mats = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
    let reg = Arc::new(PlantRegistry::load_bundled(&mats).expect("plants"));
    let run = || {
        let (mut plants, handle) = Plants::new(Arc::clone(&reg), PlantsConfig::default());
        plants.set_materials(Arc::clone(&mats)).expect("materials");
        let bush = reg.id_of("berry_bush").expect("bush");
        plants.layer_mut().add_column((2, 2), rich());
        plants
            .layer_mut()
            .plant_without_voxels((2, 2), bush, 200_000);
        let mut sim = Sim::new(3);
        sim.add_subsystem(Box::new(plants), 1);
        let mut w = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(-64, -64, -64),
            VoxelPos::new(64, 64, 64),
        ));
        for (id, prefer_fruit) in [(7, true), (8, false), (9, false)] {
            handle.request_harvest(HarvestRequest {
                id,
                x_m: 1.0,
                z_m: 1.0,
                radius_m: 0.5,
                max_kg: 1.0,
                prefer_fruit,
            });
        }
        assert!(handle.take_harvests().is_empty(), "served by a tick");
        sim.tick(&mut w, &mats);
        let results = handle.take_harvests();
        assert!(handle.take_harvests().is_empty(), "handed over once");
        let checks = sim.check_invariants(&w);
        assert!(checks.iter().all(|(_, r)| r.is_ok()), "{checks:?}");
        results
    };
    let results = run();
    assert_eq!(results.iter().map(|r| r.id).collect::<Vec<_>>(), [7, 8, 9]);
    let mg: Vec<u64> = results.iter().map(|r| r.harvest.mass_mg()).collect();
    assert!(mg[0] > 0 && mg[1] > mg[0] && mg[2] == 0, "{mg:?}");
    assert_eq!(run(), results, "deterministic");
}
