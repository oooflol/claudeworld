//! Canopy-permeable matter (foliage, berries) is transparent to the top-down ground scan: an
//! overhanging crown does not raise the ground of the columns under it, and water poured on a
//! cell under a crown lands on the soil, exactly.
#![allow(clippy::expect_used)] // test helpers

use cw_core::coords::VoxelPos;
use cw_data::MaterialRegistry;
use cw_sim::units::W_PER_FILL;
use cw_sim_hydro::columns::{MaterialTables, pour_cell, scan_column};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};

fn p(x: i32, y: i32, z: i32) -> VoxelPos {
    VoxelPos::new(x, y, z)
}

const SOIL_TOP: i32 = 64;
const CROWN_Y: i32 = SOIL_TOP + 20; // 2 m above the soil

fn world(reg: &MaterialRegistry, crown: Option<&str>) -> VoxelWorld {
    let mut w = VoxelWorld::new(VoxelBounds::new(p(0, 0, 0), p(32, 128, 32)));
    let loam = Voxel::from_material(reg.id_of("loam").expect("loam"));
    w.fill_box(p(0, 0, 0), p(32, SOIL_TOP, 32), loam);
    if let Some(name) = crown {
        let v = Voxel::from_material(reg.id_of(name).expect("crown material"));
        w.fill_box(p(12, CROWN_Y, 12), p(15, CROWN_Y + 1, 15), v);
    }
    w
}

#[test]
fn an_overhanging_crown_does_not_raise_the_ground() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let tables = MaterialTables::new(&reg).expect("tables");
    let bare = scan_column(&world(&reg, None), &tables, 0, 0, 8);
    let crowned = scan_column(&world(&reg, Some("foliage")), &tables, 0, 0, 8);
    assert!(bare.ready && crowned.ready);
    for lz in 0..32 {
        for lx in 0..32 {
            assert_eq!(crowned.ground_y(lx, lz), SOIL_TOP, "column {lx},{lz}");
            assert_eq!(crowned.ground_y(lx, lz), bare.ground_y(lx, lz));
        }
    }
    assert_eq!(crowned.cell(3, 3), bare.cell(3, 3));
    // A solid that is not canopy-permeable at the same place does raise the ground.
    let rock = scan_column(&world(&reg, Some("granite")), &tables, 0, 0, 8);
    assert_eq!(rock.ground_y(13, 13), CROWN_Y + 1);
}

#[test]
fn rain_under_a_crown_lands_on_the_soil_exactly() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let tables = MaterialTables::new(&reg).expect("tables");
    let mut w = world(&reg, Some("foliage"));
    let profile = scan_column(&w, &tables, 0, 0, 8);
    // Cell (3, 3) covers voxels 12..16 and holds the crown: two voxels of water over 16 columns.
    let w_total = 16 * 2 * 255 * W_PER_FILL;
    let poured = pour_cell(&mut w, &tables, &profile, 3, 3, w_total).expect("ready");
    assert_eq!(poured.replaced_w, 0);
    assert_eq!(poured.placed_w, w_total);
    let water = tables.water();
    let mut fill_steps = 0u64;
    let mut crown_voxels = 0;
    for z in 12..16 {
        for x in 12..16 {
            for y in SOIL_TOP..SOIL_TOP + 4 {
                let v = w.get(p(x, y, z));
                if v.material() == water {
                    assert!(y < SOIL_TOP + 2, "water above the soil layer at y {y}");
                    fill_steps += u64::from(if v.aux() == 0 { 255 } else { v.aux() });
                }
            }
            if w.get(p(x, CROWN_Y, z)).material() != Voxel::AIR.material() {
                crown_voxels += 1;
            }
        }
    }
    assert_eq!(fill_steps * W_PER_FILL, w_total);
    assert_eq!(crown_voxels, 9, "the crown is untouched");
    // The scan finds exactly what was poured.
    let after = scan_column(&w, &tables, 0, 0, 8);
    assert_eq!(after.cell(3, 3).water_w, w_total);
}
