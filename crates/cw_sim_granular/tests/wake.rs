//! Waking: a granular chunk that sleeps is woken by an edit in the neighbouring chunk that
//! undermines it, and is not woken by edits that cannot matter.
#![allow(clippy::expect_used)]

use cw_core::coords::{ChunkPos, VoxelPos};
use cw_data::MaterialRegistry;
use cw_sim::Sim;
use cw_sim_granular::Granular;
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};

fn setup() -> (Sim, VoxelWorld, MaterialRegistry, Voxel, Voxel) {
    let reg = MaterialRegistry::load_bundled().expect("bundled materials");
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(-64, -64, -64),
        VoxelPos::new(128, 128, 128),
    ));
    let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
    let sand = Voxel::from_material(reg.id_of("sand").expect("sand"));
    world.fill_box(
        VoxelPos::new(-32, -32, -32),
        VoxelPos::new(96, 0, 96),
        granite,
    );
    let mut sim = Sim::new(3);
    sim.add_subsystem(Box::new(Granular::new()), 1);
    (sim, world, reg, sand, granite)
}

fn settle(sim: &mut Sim, world: &mut VoxelWorld, reg: &MaterialRegistry) {
    for _ in 0..60 {
        sim.tick(world, reg);
    }
}

#[test]
fn undermining_edit_in_the_neighbour_chunk_wakes_a_sleeping_chunk() {
    let (mut sim, mut world, reg, sand, _) = setup();
    // A flat sand slab straddling the border between chunks x = 0 and x = 1.
    world.fill_box(VoxelPos::new(20, 0, 8), VoxelPos::new(44, 4, 16), sand);
    settle(&mut sim, &mut world, &reg);
    assert!(
        !sim.active().contains(ChunkPos::new(0, 0, 0)),
        "the slab is at rest and chunk (0,0,0) sleeps"
    );
    assert_eq!(world.get(VoxelPos::new(31, 3, 12)), sand);

    // Dig away the part in chunk x = 1 (an edit at local x = 0, on the border).
    world.fill_box(
        VoxelPos::new(32, 0, 8),
        VoxelPos::new(44, 4, 16),
        Voxel::AIR,
    );
    sim.tick(&mut world, &reg);
    assert!(
        sim.active().contains(ChunkPos::new(0, 0, 0)),
        "the edit at the border woke the sleeping neighbour"
    );
    settle(&mut sim, &mut world, &reg);
    assert_ne!(
        world.get(VoxelPos::new(31, 3, 12)),
        sand,
        "the exposed sand face slid"
    );
}

#[test]
fn edit_far_from_the_border_leaves_the_neighbour_asleep() {
    let (mut sim, mut world, reg, sand, _) = setup();
    world.fill_box(VoxelPos::new(20, 0, 8), VoxelPos::new(44, 4, 16), sand);
    settle(&mut sim, &mut world, &reg);
    // A speck of sand far inside chunk x = 1, more than a chunk half away from chunk x = 0.
    world.set(VoxelPos::new(60, 10, 12), sand);
    sim.tick(&mut world, &reg);
    assert!(!sim.active().contains(ChunkPos::new(0, 0, 0)));
}
