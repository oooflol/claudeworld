//! The simulation edit log: which edits change a material and which chunk borders they touch.
#![allow(clippy::expect_used)]

use cw_core::coords::{BrickPos, ChunkPos, VoxelPos};
use cw_core::glam::IVec3;
use cw_core::ids::MaterialId;
use cw_voxel::{Brick, Voxel, VoxelBounds, VoxelWorld};

fn vox(m: u16) -> Voxel {
    Voxel::from_material(MaterialId(m))
}

fn world() -> VoxelWorld {
    VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(-100, -100, -100),
        VoxelPos::new(100, 100, 100),
    ))
}

#[test]
fn aux_only_edits_are_not_material_changes_and_interior_edits_reach_no_neighbour() {
    let mut w = world();
    w.set(VoxelPos::new(16, 16, 16), vox(3));
    let _ = w.take_edit_log();

    w.set(VoxelPos::new(16, 16, 16), vox(3).with_aux(9));
    let log = w.take_edit_log();
    assert_eq!(log.len(), 1);
    assert_eq!(log[0].0, ChunkPos::new(0, 0, 0));
    assert!(log[0].1.material_changed.is_none());
    assert_eq!(log[0].1.changed.neighbour_offsets(12), vec![IVec3::ZERO]);
}

#[test]
fn material_change_at_a_border_reaches_only_the_neighbour_across_it() {
    let mut w = world();
    w.set(VoxelPos::new(31, 5, 5), vox(4));
    let log = w.take_edit_log();
    let m = log[0].1.material_changed.expect("material changed");
    assert_eq!(m.neighbour_offsets(1), vec![IVec3::ZERO, IVec3::X]);
    assert_eq!(m.neighbour_offsets(32).len(), 27);
}

#[test]
fn brick_write_changing_only_aux_is_not_a_material_change() {
    let mut w = world();
    let mut b = Brick::uniform(vox(4));
    w.set_brick(BrickPos::new(0, 0, 0), b.clone());
    let _ = w.take_edit_log();
    b.set_index(0, vox(4).with_aux(1));
    w.set_brick(BrickPos::new(0, 0, 0), b);
    let log = w.take_edit_log();
    assert_eq!(log.len(), 1);
    assert!(log[0].1.material_changed.is_none());
}
