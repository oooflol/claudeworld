//! Phase changes as edits of the voxel world (ADR 0005, task B).
//!
//! The GPU decides when the matter of a cell holds the latent heat of its next phase change; the
//! functions here carry it out on the voxels of the cell, one voxel at a time, in a fixed order
//! (the topmost exposed voxel first) so that the result does not depend on thread timing:
//!
//! - [`melt_voxel`]: a voxel of a meltable material becomes the liquid it melts to (a voxel
//!   filled to the level that its mass makes), which the voxel water then lets flow;
//! - [`boil_steps`]: fill steps are taken from a liquid voxel, they become vapour in the gas;
//! - [`place_liquid`]: condensed vapour becomes liquid voxels.
//!
//! The unit of liquid is a fill step of a voxel, 1/255 of 1 dm3.

use crate::heat::{HeatTables, Transition};
use cw_core::coords::VoxelPos;
use cw_sim::units::{FULL_FILL, fill_of_aux};
use cw_voxel::{Voxel, VoxelWorld};

/// Voxels along one side of a cell.
const SIDE: i32 = 8;

/// The voxel positions of a cell, top layer first (then rows of z, then x): the order phase
/// changes visit them in.
fn top_down(cell: [i32; 3]) -> impl Iterator<Item = VoxelPos> {
    let (x0, y0, z0) = (cell[0] * SIDE, cell[1] * SIDE, cell[2] * SIDE);
    (0..SIDE).rev().flat_map(move |dy| {
        (0..SIDE)
            .flat_map(move |dz| (0..SIDE).map(move |dx| VoxelPos::new(x0 + dx, y0 + dy, z0 + dz)))
    })
}

/// Whether a voxel of the material is gas (nothing there).
fn is_gas(heat: &HeatTables, v: Voxel) -> bool {
    heat.materials
        .get(v.material().index())
        .is_some_and(|m| !m.matter)
}

/// Whether one of the six neighbours of the voxel is gas.
fn exposed(world: &VoxelWorld, heat: &HeatTables, p: VoxelPos) -> bool {
    [
        [1, 0, 0],
        [-1, 0, 0],
        [0, 1, 0],
        [0, -1, 0],
        [0, 0, 1],
        [0, 0, -1],
    ]
    .iter()
    .any(|d| {
        is_gas(
            heat,
            world.get(VoxelPos::new(p.0.x + d[0], p.0.y + d[1], p.0.z + d[2])),
        )
    })
}

/// The first voxel of the cell (top down) with this material that has a gas neighbour; failing
/// that, the first with the material.
fn pick(
    world: &VoxelWorld,
    heat: &HeatTables,
    cell: [i32; 3],
    material: usize,
) -> Option<VoxelPos> {
    let mut first = None;
    for p in top_down(cell) {
        if world.get(p).material().index() != material {
            continue;
        }
        if exposed(world, heat, p) {
            return Some(p);
        }
        first.get_or_insert(p);
    }
    first
}

/// Melts one voxel of the transition's material in the cell. Returns `false` when there is no
/// such voxel or the edit was blocked (an unloaded chunk).
pub fn melt_voxel(
    world: &mut VoxelWorld,
    heat: &HeatTables,
    tr: &Transition,
    cell: [i32; 3],
) -> bool {
    let Some(p) = pick(world, heat, cell, tr.material) else {
        return false;
    };
    let Some(product) = cw_core::ids::MaterialId::from_index(tr.product_material) else {
        return false;
    };
    let mut v = Voxel::from_material(product);
    if tr.product_fill > 0 {
        v = v.with_aux(tr.product_fill);
    }
    world.set(p, v)
}

/// Takes up to `steps` fill steps of liquid from one voxel of the material in the cell. Returns
/// the steps taken (0 when there is none or the edit was blocked).
pub fn boil_steps(
    world: &mut VoxelWorld,
    heat: &HeatTables,
    material: usize,
    cell: [i32; 3],
    steps: u32,
) -> u32 {
    let Some(p) = pick(world, heat, cell, material) else {
        return 0;
    };
    let v = world.get(p);
    let fill = u32::from(fill_of_aux(v.aux()));
    let take = steps.min(fill);
    let left = fill - take;
    let new = if left == 0 {
        Voxel::AIR
    } else {
        v.with_aux(left as u8)
    };
    if world.set(p, new) { take } else { 0 }
}

/// Fill steps of liquid (of any voxel of the material) in the cell.
pub fn liquid_steps(world: &VoxelWorld, material: usize, cell: [i32; 3]) -> u32 {
    top_down(cell)
        .map(|p| world.get(p))
        .filter(|v| v.material().index() == material)
        .map(|v| u32::from(fill_of_aux(v.aux())))
        .sum()
}

/// Puts `steps` fill steps of the liquid into the cell: first into voxels of the liquid that
/// are not full, then into gas voxels, topmost first (the voxel water lets it fall). Returns
/// the steps placed.
pub fn place_liquid(
    world: &mut VoxelWorld,
    heat: &HeatTables,
    liquid: usize,
    cell: [i32; 3],
    steps: u32,
) -> u32 {
    let Some(material) = cw_core::ids::MaterialId::from_index(liquid) else {
        return 0;
    };
    let mut left = steps;
    for pass in 0..2 {
        for p in top_down(cell) {
            if left == 0 {
                return steps;
            }
            let v = world.get(p);
            let (fill, base) = if pass == 0 && v.material() == material {
                (u32::from(fill_of_aux(v.aux())), v)
            } else if pass == 1 && is_gas(heat, v) {
                (0, Voxel::from_material(material))
            } else {
                continue;
            };
            let add = left.min(u32::from(FULL_FILL) - fill);
            if add == 0 {
                continue;
            }
            if world.set(p, base.with_aux((fill + add) as u8)) {
                left -= add;
            }
        }
    }
    steps - left
}
