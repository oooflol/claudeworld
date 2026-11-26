//! A scene for the fire tests: a granite ground, a window, the bundled reaction (optionally with
//! a faster burn rate), the atmosphere and the simulation.

#![allow(dead_code, clippy::expect_used, clippy::needless_range_loop)]

use super::headless;
use cw_core::coords::VoxelPos;
use cw_data::{GasRegistry, MaterialRegistry, ReactionRegistry};
use cw_sim::Sim;
use cw_sim_atmos::config::AmbientConfig;
use cw_sim_atmos::fire::FireTables;
use cw_sim_atmos::{Atmos, AtmosConfig, AtmosHandle, GasTables, SLOTS};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use std::path::Path;

pub const GROUND: i32 = 160;

pub fn p(x: i32, y: i32, z: i32) -> VoxelPos {
    VoxelPos::new(x, y, z)
}

/// The bundled reaction with its burn rate multiplied (a real log burns for hours).
pub fn reaction_text(rate_factor: f64) -> String {
    let text = std::fs::read_to_string(cw_data::assets_dir().join("data").join("reactions.ron"))
        .expect("reactions.ron");
    text.replace(
        "burn_rate_kg_m2s: 0.015",
        &format!("burn_rate_kg_m2s: {}", 0.015 * rate_factor),
    )
}

pub struct Scene {
    pub reg: MaterialRegistry,
    pub gases: GasRegistry,
    pub reactions: ReactionRegistry,
    pub tables: FireTables,
    pub world: VoxelWorld,
    pub sim: Sim,
    pub handle: AtmosHandle,
    pub ticks: u64,
    pub _gpu: cw_gpu::HeadlessGpu,
}

impl Scene {
    /// A granite ground; `carve` edits the world before the simulation starts.
    pub fn new(
        rate_factor: f64,
        carve: impl FnOnce(&mut VoxelWorld, &MaterialRegistry),
    ) -> Option<Self> {
        Self::custom(rate_factor, 1.0e-6, carve)
    }

    /// As [`Scene::new`] with another window size (cells) and the plume switched on or off.
    pub fn windowed(
        rate_factor: f64,
        window: [u32; 3],
        plume: bool,
        carve: impl FnOnce(&mut VoxelWorld, &MaterialRegistry),
    ) -> Option<Self> {
        Self::build(rate_factor, 1.0e-6, window, plume, carve)
    }

    /// As [`Scene::new`] (the plume is off: these scenes test the burning and the gas model) with smoke particles of the given diameter (larger ones settle fast).
    pub fn custom(
        rate_factor: f64,
        soot_diameter_m: f64,
        carve: impl FnOnce(&mut VoxelWorld, &MaterialRegistry),
    ) -> Option<Self> {
        Self::build(rate_factor, soot_diameter_m, [32, 24, 32], false, carve)
    }

    fn build(
        rate_factor: f64,
        soot_diameter_m: f64,
        window: [u32; 3],
        plume: bool,
        carve: impl FnOnce(&mut VoxelWorld, &MaterialRegistry),
    ) -> Option<Self> {
        let gpu = headless()?;
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let gas_text =
            std::fs::read_to_string(cw_data::assets_dir().join("data").join("gases.ron"))
                .expect("gases.ron")
                .replace(
                    "diameter_m: 1.0e-6",
                    &format!("diameter_m: {soot_diameter_m}"),
                );
        let gases = GasRegistry::parse(&gas_text, Path::new("gases-test.ron")).expect("gases");
        let text = reaction_text(rate_factor);
        let reactions =
            ReactionRegistry::parse(&text, Path::new("fire-test.ron"), &reg, &gases).expect("r");
        let gas_tables = GasTables::new(&gases);
        let tables = FireTables::new(&reactions, &gases, &reg, &gas_tables).expect("fire tables");
        let mut world = VoxelWorld::new(VoxelBounds::new(p(0, 0, 0), p(1024, 320, 1024)));
        let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
        world.fill_box(p(0, 0, 0), p(1024, GROUND, 1024), granite);
        carve(&mut world, &reg);
        let cfg = AtmosConfig {
            window_cells: window,
            fire_plume: plume,
            ambient: AmbientConfig {
                sea_level_y_m: 0.0,
                ..AmbientConfig::default()
            },
            ..AtmosConfig::default()
        };
        let (mut atmos, handle) =
            Atmos::new(gpu.device.clone(), gpu.queue.clone(), cfg, &gases, &reg).expect("atmos");
        atmos
            .set_reactions(&reactions, &gases, &reg)
            .expect("reactions");
        let mut sim = Sim::new(3);
        sim.add_subsystem(Box::new(atmos), 1);
        // From now on the handle's summary of the fire is kept up to date.
        let _ = handle.fire_summary();
        Some(Self {
            reg,
            gases,
            reactions,
            tables,
            world,
            sim,
            handle,
            ticks: 0,
            _gpu: gpu,
        })
    }

    pub fn run(&mut self, focus_m: [f64; 3], n: u64) {
        self.handle.set_focus(focus_m[0], focus_m[1], focus_m[2]);
        for _ in 0..n {
            self.sim.tick(&mut self.world, &self.reg);
        }
        self.ticks += n;
    }

    pub fn id(&self, name: &str) -> cw_core::ids::MaterialId {
        self.reg.id_of(name).expect("material")
    }

    pub fn slot(&self, name: &str) -> usize {
        self.gases.id_of(name).expect("species").index()
    }
}

/// Carves a sealed box of `cells` (minimum, size) in the ground and puts fuel voxels in it.
pub fn box_scene(
    rate_factor: f64,
    min: [i32; 3],
    size: [i32; 3],
    fuel: &[[i32; 3]],
) -> Option<Scene> {
    Scene::new(rate_factor, |world, reg| {
        world.fill_box(
            p(min[0] * 8, min[1] * 8, min[2] * 8),
            p(
                (min[0] + size[0]) * 8,
                (min[1] + size[1]) * 8,
                (min[2] + size[2]) * 8,
            ),
            Voxel::AIR,
        );
        let wood = Voxel::from_material(reg.id_of("oak_wood").expect("oak"));
        for f in fuel {
            world.set(p(f[0], f[1], f[2]), wood);
        }
    })
}

/// Atoms of each element (micromoles of atoms) in the gas of the whole window, from a snapshot.
pub fn window_atoms(scene: &Scene) -> Vec<u128> {
    let snap = scene.handle.snapshot().expect("snapshot").expect("window");
    let mut moles = [0u64; SLOTS];
    for c in 0..snap.grid.moles.len() / SLOTS {
        for s in 0..SLOTS {
            moles[s] += u64::from(snap.grid.moles[c * SLOTS + s]);
        }
    }
    scene.tables.element_umol(&moles)
}
