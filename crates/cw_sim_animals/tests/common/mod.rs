//! Scene helpers shared by the animal integration tests: a flat loaded world, a meadow of real
//! plants registered before the animals, and the exact combined books.

#![allow(dead_code, clippy::expect_used, clippy::needless_range_loop)]

use cw_core::coords::{ChunkPos, VoxelPos};
use cw_data::{AnimalRegistry, MaterialRegistry, PlantRegistry};
use cw_sim::{ForagePort, Sim};
use cw_sim_animals::{AnimalId, AnimalSpeciesId, Animals, AnimalsConfig, AnimalsHandle};
use cw_sim_plants::soil::ELEMENTS;
use cw_sim_plants::{Plants, PlantsConfig, PlantsHandle, SoilColumn};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use glam::DVec3;
use std::sync::Arc;

pub const PERIOD: u32 = 10;
/// One game day lasts 200 ticks (10 s).
pub const FAST: f64 = 86_400.0 / 10.0;

pub fn materials() -> MaterialRegistry {
    MaterialRegistry::load_bundled().expect("materials")
}

pub fn animals_reg() -> AnimalRegistry {
    AnimalRegistry::load_bundled().expect("animals")
}

pub fn species(reg: &AnimalRegistry, name: &str) -> AnimalSpeciesId {
    reg.id_of(name).expect("species")
}

/// A 64 m square of loaded air with a flat ground whose top face is at y = 0.
pub fn world(mats: &MaterialRegistry, pond: bool) -> VoxelWorld {
    let mut w = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(-320, -32, -320),
        VoxelPos::new(320, 64, 320),
    ));
    for x in -10..10 {
        for y in -1..2 {
            for z in -10..10 {
                w.mark_loaded_air(ChunkPos::new(x, y, z));
            }
        }
    }
    let soil = Voxel::from_material(mats.id_of("topsoil").expect("topsoil"));
    w.fill_box(
        VoxelPos::new(-320, -8, -320),
        VoxelPos::new(320, 0, 320),
        soil,
    );
    if pond {
        let water = Voxel::from_material(mats.id_of("water").expect("water"));
        w.fill_box(
            VoxelPos::new(30, -5, -150),
            VoxelPos::new(150, 0, 150),
            water,
        );
    }
    w
}

pub fn rich() -> SoilColumn {
    SoilColumn {
        available_ug: [0, 400_000_000, 40_000_000, 400_000_000],
        organic_ug: [600_000_000, 40_000_000, 4_000_000, 4_000_000],
    }
}

pub struct Opts {
    pub seed: u64,
    /// Half side of the meadow in cells of 0.4 m (0: no plants).
    pub meadow: i32,
    pub needs_water: bool,
    pub pond: bool,
    /// Game seconds per simulated second.
    pub factor: f64,
}

impl Default for Opts {
    fn default() -> Self {
        Self {
            seed: 3,
            meadow: 15,
            needs_water: false,
            pond: false,
            factor: FAST,
        }
    }
}

pub struct Scene {
    pub sim: Sim,
    pub world: VoxelWorld,
    pub mats: MaterialRegistry,
    pub plants: PlantsHandle,
    pub animals: AnimalsHandle,
    pub reg: AnimalRegistry,
    pub ids: Vec<AnimalId>,
}

/// A meadow, and the animals set up by `populate`.
pub fn scene(
    o: &Opts,
    populate: impl FnOnce(&mut Animals, &AnimalRegistry) -> Vec<AnimalId>,
) -> Scene {
    let mut ids = Vec::new();
    let mut s = scene_from(o, |plants, animals| {
        let grass = plants.layer().registry().id_of("meadow_grass");
        let grass = grass.expect("grass");
        for x in -o.meadow..o.meadow {
            for z in -o.meadow..o.meadow {
                plants.layer_mut().add_column((x, z), rich());
                plants.layer_mut().plant((x, z), grass, 100_000);
            }
        }
        ids = populate(animals, &animals_reg());
    });
    s.ids = ids;
    s
}

/// Plants (registered first), then the animals, both set up by `fill`.
pub fn scene_from(o: &Opts, fill: impl FnOnce(&mut Plants, &mut Animals)) -> Scene {
    let mats = materials();
    let preg = Arc::new(PlantRegistry::load_bundled(&mats).expect("plants"));
    let reg = animals_reg();
    let port = ForagePort::new();
    let pcfg = PlantsConfig {
        period_ticks: PERIOD,
        time_factor: o.factor,
        check_every_periods: 1,
        ..PlantsConfig::default()
    };
    let (mut plants, plants_handle) = Plants::new(Arc::clone(&preg), pcfg);
    plants.set_forage(port.clone());
    let acfg = AnimalsConfig {
        time_factor: o.factor,
        needs_water: o.needs_water,
        ..AnimalsConfig::default()
    };
    let (mut animals, animals_handle) = Animals::new(&reg, acfg, port);
    fill(&mut plants, &mut animals);
    let mut sim = Sim::new(o.seed);
    sim.add_subsystem(Box::new(plants), 1);
    sim.add_subsystem(Box::new(animals), 1);
    Scene {
        sim,
        world: world(&mats, o.pond),
        mats,
        plants: plants_handle,
        animals: animals_handle,
        reg,
        ids: Vec::new(),
    }
}

impl Scene {
    pub fn run(&mut self, ticks: u32) {
        for _ in 0..ticks {
            self.sim.tick(&mut self.world, &self.mats);
        }
    }

    /// Runs on to the end of the current plant period (where the plants publish).
    pub fn run_to_period_end(&mut self) {
        while !self.sim.tick_index().0.is_multiple_of(u64::from(PERIOD)) {
            self.run(1);
        }
    }

    /// Runs `periods` plant periods and checks the combined books after each.
    pub fn run_checked(&mut self, periods: u32) {
        for _ in 0..periods {
            self.run(PERIOD);
            self.assert_exact();
        }
    }

    /// Plants and animals together close to the microgram: every tick the animals' books
    /// match their bodies, what the plants gave up is what the animals received, and what the
    /// animals gave the soil is what the plants booked (less what is still on its way).
    pub fn assert_exact(&mut self) {
        self.run_to_period_end();
        let r = self.sim.check_invariants(&self.world);
        assert!(r.iter().all(|(_, r)| r.is_ok()), "{r:?}");
        let p = self.plants.snapshot();
        assert!(p.ledger_checked && p.ledger_ok, "{:?}", p.violations);
        let a = self.animals.snapshot();
        assert!(a.ledger_ok);
        for e in 0..ELEMENTS {
            assert_eq!(p.ledger.grazed[e], a.ledger.foraged_in_ug[e], "grazed {e}");
            assert_eq!(
                p.ledger.organic_in[e] + a.ledger.deposit_in_transit_ug[e],
                a.ledger.deposited_out_ug[e],
                "deposited {e}"
            );
        }
    }

    pub fn grass_kg(&self) -> f64 {
        self.plants
            .snapshot()
            .species
            .iter()
            .find(|s| s.name == "meadow_grass")
            .map_or(0.0, |s| s.biomass_kg)
    }

    pub fn view(&self, id: AnimalId) -> Option<cw_sim_animals::AnimalView> {
        self.animals
            .snapshot()
            .animals
            .iter()
            .find(|v| v.id == id)
            .copied()
    }
}

pub fn adult(reg: &AnimalRegistry, name: &str) -> f64 {
    f64::from(reg.get(species(reg, name)).expect("species").max_age_days) * 0.3
}

pub fn spawn_at(a: &mut Animals, reg: &AnimalRegistry, name: &str, x: f64, z: f64) -> AnimalId {
    a.spawn(species(reg, name), DVec3::new(x, 0.5, z), adult(reg, name))
        .expect("spawn")
}
