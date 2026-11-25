//! The atmosphere subsystem over a voxel world: statics from voxels, scrolling and the store,
//! persistence, edits, the ledger and determinism.

#![allow(clippy::expect_used, clippy::needless_range_loop)]

mod common;

use common::headless;
use cw_core::coords::{ChunkPos, VoxelPos};
use cw_data::{GasRegistry, MaterialRegistry};
use cw_sim::Sim;
use cw_sim_atmos::config::AmbientConfig;
use cw_sim_atmos::scan::{ScanTables, scan_chunk};
use cw_sim_atmos::{Atmos, AtmosConfig, AtmosHandle, AtmosState, CellState, SLOTS};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};

const SIZE_XZ: i32 = 1024;
const SIZE_Y: i32 = 320;
/// Top of the granite in voxels (16 m).
const GROUND: i32 = 160;
/// The sealed cave: cells 5..8 x 10..13 x 5..8, i.e. voxels 40..64 x 80..104 x 40..64.
const CAVE_MIN: [i32; 3] = [5, 10, 5];

struct Scene {
    reg: MaterialRegistry,
    world: VoxelWorld,
    sim: Sim,
    handle: AtmosHandle,
    _gpu: cw_gpu::HeadlessGpu,
}

fn config() -> AtmosConfig {
    AtmosConfig {
        window_cells: [32, 24, 32],
        ambient: AmbientConfig {
            sea_level_y_m: 0.0,
            ..AmbientConfig::default()
        },
        // These tests are about the gas: the cave air would otherwise trade heat with the rock.
        heat_interval_ticks: 0,
        ..AtmosConfig::default()
    }
}

fn world_with_cave() -> (MaterialRegistry, VoxelWorld) {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(SIZE_XZ, SIZE_Y, SIZE_XZ),
    ));
    let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
    world.fill_box(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(SIZE_XZ, GROUND, SIZE_XZ),
        granite,
    );
    world.fill_box(
        VoxelPos::new(40, 80, 40),
        VoxelPos::new(64, 104, 64),
        Voxel::AIR,
    );
    (reg, world)
}

fn scene(state: Option<&[u8]>) -> Option<Scene> {
    let gpu = headless()?;
    let (reg, mut world) = world_with_cave();
    let _ = world.take_edited_chunks();
    let gases = GasRegistry::load_bundled().expect("gases");
    let (mut atmos, handle) = Atmos::new(
        gpu.device.clone(),
        gpu.queue.clone(),
        config(),
        &gases,
        &reg,
    )
    .expect("atmos");
    if let Some(bytes) = state {
        atmos.load_state(bytes).expect("state");
    }
    let mut sim = Sim::new(3);
    sim.add_subsystem(Box::new(atmos), 1);
    Some(Scene {
        reg,
        world,
        sim,
        handle,
        _gpu: gpu,
    })
}

impl Scene {
    fn run(&mut self, ticks: u32) {
        for _ in 0..ticks {
            self.sim.tick(&mut self.world, &self.reg);
        }
    }

    fn focus(&self, x_m: f64) {
        self.handle.set_focus(x_m, 9.0, 5.2);
    }

    /// The states of the cave cells (a 3 x 3 x 3 block), `None` where outside the window.
    fn cave(&self) -> Vec<Option<(CellState, u32)>> {
        let snap = self.handle.snapshot().expect("snapshot").expect("window");
        let mut out = Vec::new();
        for z in 0..3 {
            for y in 0..3 {
                for x in 0..3 {
                    out.push(snap.cell([CAVE_MIN[0] + x, CAVE_MIN[1] + y, CAVE_MIN[2] + z]));
                }
            }
        }
        out
    }

    /// Takes the oxygen out of the cave and puts carbon dioxide in (a fire that burned there).
    fn foul_the_cave(&self) {
        for z in 0..3 {
            for y in 0..3 {
                for x in 0..3 {
                    let mut d = [0i32; SLOTS];
                    d[1] = -2_000_000; // O2
                    d[3] = 1_500_000; // CO2
                    self.handle.add_source(
                        [CAVE_MIN[0] + x, CAVE_MIN[1] + y, CAVE_MIN[2] + z],
                        d,
                        50_000,
                    );
                }
            }
        }
    }
}

#[test]
fn statics_follow_the_voxels() {
    let (reg, mut world) = world_with_cave();
    let gases = GasRegistry::load_bundled().expect("gases");
    let gas = ScanTables::new(&reg, &gases).expect("tables");
    // The cave occupies voxels 40..64: chunk (1, 2, 1) holds its cells 5..8 x 10..12 (chunk
    // cells 1..4 x 2..4 x 1..4); the cells are fully gas and bounded by granite.
    let scans = scan_chunk(&world, &gas, ChunkPos::new(1, 2, 1));
    let cell = |x: usize, y: usize, z: usize| scans[(z * 4 + y) * 4 + x];
    // Cell (1, 2, 1) of the chunk is the cave's lowest corner cell: full of gas, its +x face
    // open to the next cave cell, its -x face towards granite.
    let c = cell(1, 2, 1);
    assert_eq!(c.volume_voxels, 512);
    assert_eq!(c.open_plus[0], 64);
    assert_eq!(
        cell(3, 2, 1).open_plus[0],
        0,
        "the east wall of the cave is granite"
    );
    assert_eq!(cell(0, 0, 0).volume_voxels, 0, "granite holds no gas");
    // Digging one voxel out of the east wall opens a single voxel face: the voxel (64, 90, 50)
    // is cell (8, 11, 6), the cave cell next to it is (7, 11, 6).
    world.set(VoxelPos::new(64, 90, 50), Voxel::AIR);
    let scans = scan_chunk(&world, &gas, ChunkPos::new(1, 2, 1));
    assert_eq!(scans[(2 * 4 + 3) * 4 + 3].open_plus[0], 1);
    let next = scan_chunk(&world, &gas, ChunkPos::new(2, 2, 1));
    assert_eq!(
        next[(2 * 4 + 3) * 4].volume_voxels,
        1,
        "the dug voxel is a cell with one gas voxel"
    );
}

#[test]
fn sealed_cave_keeps_its_air_through_a_scroll_round_trip() {
    let Some(mut s) = scene(None) else { return };
    s.focus(5.2);
    s.run(30);
    s.foul_the_cave();
    s.run(30);
    let before = s.cave();
    assert!(before.iter().all(Option::is_some));
    let before: Vec<(CellState, u32)> = before.into_iter().flatten().collect();
    for (state, vox) in &before {
        assert_eq!(*vox, 512);
        // Less oxygen and more carbon dioxide than ambient air.
        assert!(state.moles[3] > 1_500_000, "carbon dioxide was added");
    }
    // Walk 80 m away: the cave leaves the window and its air goes to the store.
    s.focus(85.0);
    s.run(40);
    assert!(
        s.cave().iter().all(Option::is_none),
        "the cave left the window"
    );
    let stats = s.handle.stats();
    assert!(
        stats.store_cells >= 27,
        "the cave air is held outside ({} cells)",
        stats.store_cells
    );
    s.run(20);
    // And back.
    s.focus(5.2);
    s.run(60);
    let after: Vec<(CellState, u32)> = s.cave().into_iter().flatten().collect();
    assert_eq!(after.len(), 27, "the cave is in the window again");
    assert_eq!(
        after, before,
        "the air of the sealed cave changed while it was away"
    );
    let ledger = s.handle.ledger();
    assert!(ledger.is_exact(), "{:?}", ledger.violations);
    assert!(ledger.checks > 5);
    assert!(s.handle.stats().ledger_ok);
}

#[test]
fn checkpoint_restores_the_air_in_a_new_session() {
    let Some(mut s) = scene(None) else { return };
    s.focus(5.2);
    s.run(30);
    s.foul_the_cave();
    s.run(30);
    let before: Vec<(CellState, u32)> = s.cave().into_iter().flatten().collect();
    s.handle.flush_and_stop();
    s.run(2);
    assert!(s.handle.flushed());
    let bytes = s.handle.take_checkpoint().expect("checkpoint");
    let state = AtmosState::decode(&bytes).expect("decode");
    // Only the fouled cave differs from the ambient air.
    assert_eq!(state.cells.len(), 27, "{} cells stored", state.cells.len());
    drop(s);
    let Some(mut s2) = scene(Some(&bytes)) else {
        return;
    };
    s2.focus(5.2);
    s2.run(40);
    let after: Vec<(CellState, u32)> = s2.cave().into_iter().flatten().collect();
    assert_eq!(after, before);
    assert!(s2.handle.ledger().is_exact());
}

#[test]
fn digging_an_entrance_lets_the_air_mix_and_the_ledger_stays_exact() {
    let Some(mut s) = scene(None) else { return };
    s.focus(5.2);
    s.run(20);
    s.foul_the_cave();
    s.run(20);
    let co2_before: u64 = s
        .cave()
        .iter()
        .flatten()
        .map(|(c, _)| u64::from(c.moles[3]))
        .sum();
    // A shaft from the cave roof to the surface.
    s.world.fill_box(
        VoxelPos::new(50, 104, 50),
        VoxelPos::new(54, GROUND, 54),
        Voxel::AIR,
    );
    s.run(400);
    let co2_after: u64 = s
        .cave()
        .iter()
        .flatten()
        .map(|(c, _)| u64::from(c.moles[3]))
        .sum();
    assert!(
        co2_after < co2_before,
        "carbon dioxide leaves through the shaft ({co2_before} -> {co2_after})"
    );
    let ledger = s.handle.ledger();
    assert!(ledger.is_exact(), "{:?}", ledger.violations);
    let stats = s.handle.stats();
    assert_eq!(stats.saturations, 0);
}

fn run_scenario() -> Option<(u64, u64)> {
    let mut s = scene(None)?;
    s.focus(5.2);
    s.run(20);
    s.foul_the_cave();
    s.run(20);
    s.world.fill_box(
        VoxelPos::new(50, 104, 50),
        VoxelPos::new(54, GROUND, 54),
        Voxel::AIR,
    );
    s.run(100);
    s.focus(85.0);
    s.run(40);
    s.focus(5.2);
    s.run(40);
    let grid = s
        .handle
        .snapshot()
        .expect("snapshot")
        .expect("window")
        .grid
        .hash();
    Some((s.sim.state_hash(&s.world), grid))
}

#[test]
fn identical_runs_give_identical_state() {
    let Some(a) = run_scenario() else { return };
    let Some(b) = run_scenario() else { return };
    assert_eq!(a, b);
}
