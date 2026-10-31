//! Re-voxelisation: writing a settled body back onto the voxel grid.

use cw_core::consts::VOXEL_SIZE_M;
use cw_core::coords::VoxelPos;
use cw_core::glam::{DQuat, DVec3, IVec3};
use cw_voxel::Voxel;
use rustc_hash::FxHashSet;
use std::sync::OnceLock;

/// Largest search radius (in voxels) for a free cell when a voxel's rounded cell is taken.
pub const MAX_PLACEMENT_SEARCH_RADIUS: i32 = 12;

/// Where every voxel of a body goes.
#[derive(Clone, Debug, PartialEq)]
pub struct Placement {
    /// One entry per body voxel: the target cell and the exact voxel value (material, state,
    /// aux and temperature are preserved). Cells are pairwise distinct.
    pub cells: Vec<(VoxelPos, Voxel)>,
    /// Number of voxels that did not land in the cell their rotated position rounds to
    /// (they went to the nearest free cell instead).
    pub displaced: u32,
    /// Largest displacement of a voxel from its rounded cell, in voxels.
    pub max_displacement_voxels: f32,
}

/// Offsets within [`MAX_PLACEMENT_SEARCH_RADIUS`], nearest first (squared distance, then
/// lexicographic), excluding the zero offset.
fn offsets() -> &'static [IVec3] {
    static OFFSETS: OnceLock<Vec<IVec3>> = OnceLock::new();
    OFFSETS.get_or_init(|| {
        let r = MAX_PLACEMENT_SEARCH_RADIUS;
        let mut v = Vec::new();
        for z in -r..=r {
            for y in -r..=r {
                for x in -r..=r {
                    let o = IVec3::new(x, y, z);
                    let d2 = o.length_squared();
                    if d2 > 0 && d2 <= r * r {
                        v.push(o);
                    }
                }
            }
        }
        v.sort_by_key(|o| (o.length_squared(), o.x, o.y, o.z));
        v
    })
}

/// Computes the placement of `voxels` whose body-local centres (metres) are given by
/// `local_centers_m`, for a body at `translation_m` with `rotation`.
///
/// Each voxel goes to the cell its rotated centre falls into. When that cell is not free
/// (`is_free` false, or already taken by an earlier voxel of this body) the nearest free cell is
/// used, searching in a fixed order, so the result is deterministic. Returns `None` when some
/// voxel finds no free cell within [`MAX_PLACEMENT_SEARCH_RADIUS`]; nothing is placed then.
pub fn place_voxels(
    voxels: &[Voxel],
    local_centers_m: &[DVec3],
    translation_m: DVec3,
    rotation: DQuat,
    is_free: &mut dyn FnMut(VoxelPos) -> bool,
) -> Option<Placement> {
    debug_assert_eq!(voxels.len(), local_centers_m.len());
    let mut taken: FxHashSet<IVec3> = FxHashSet::default();
    taken.reserve(voxels.len());
    let mut cells = Vec::with_capacity(voxels.len());
    let mut displaced = 0u32;
    let mut max_disp2 = 0i32;
    for (voxel, local) in voxels.iter().zip(local_centers_m) {
        let p = translation_m + rotation * *local;
        let want = (p / f64::from(VOXEL_SIZE_M)).floor().as_ivec3();
        let mut ok = |c: IVec3| !taken.contains(&c) && is_free(VoxelPos(c));
        let cell = if ok(want) {
            want
        } else {
            let found = offsets().iter().map(|o| want + *o).find(|&c| ok(c))?;
            displaced += 1;
            max_disp2 = max_disp2.max((found - want).length_squared());
            found
        };
        taken.insert(cell);
        cells.push((VoxelPos(cell), *voxel));
    }
    Some(Placement {
        cells,
        displaced,
        max_displacement_voxels: (max_disp2 as f32).sqrt(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::ids::MaterialId;

    fn v() -> Voxel {
        Voxel::from_material(MaterialId(3))
    }

    #[test]
    fn identity_pose_places_voxels_exactly() {
        let voxels = vec![v(); 3];
        let centers: Vec<DVec3> = (0..3)
            .map(|i| DVec3::new(0.05 + 0.1 * f64::from(i), 0.05, 0.05))
            .collect();
        let p = place_voxels(
            &voxels,
            &centers,
            DVec3::new(1.0, 2.0, 3.0),
            DQuat::IDENTITY,
            &mut |_| true,
        )
        .unwrap();
        assert_eq!(p.displaced, 0);
        assert_eq!(p.cells[0].0, VoxelPos::new(10, 20, 30));
        assert_eq!(p.cells[2].0, VoxelPos::new(12, 20, 30));
    }

    #[test]
    fn blocked_cells_go_to_the_nearest_free_cell() {
        let voxels = vec![v(); 2];
        let centers = vec![DVec3::splat(0.05); 2];
        // Both voxels want cell (0,0,0): the second must move to a distinct neighbour.
        let p = place_voxels(&voxels, &centers, DVec3::ZERO, DQuat::IDENTITY, &mut |_| {
            true
        })
        .unwrap();
        assert_eq!(p.cells[0].0, VoxelPos::new(0, 0, 0));
        assert_ne!(p.cells[1].0, p.cells[0].0);
        assert_eq!(p.displaced, 1);
        assert_eq!(p.max_displacement_voxels, 1.0);
        // Blocking everything below y = 0 keeps voxels out of it.
        let p = place_voxels(&voxels, &centers, DVec3::ZERO, DQuat::IDENTITY, &mut |c| {
            c.0.y >= 0
        })
        .unwrap();
        assert!(p.cells.iter().all(|(c, _)| c.0.y >= 0));
    }

    #[test]
    fn no_free_cell_means_no_placement() {
        let voxels = vec![v()];
        let centers = vec![DVec3::splat(0.05)];
        assert!(
            place_voxels(&voxels, &centers, DVec3::ZERO, DQuat::IDENTITY, &mut |_| {
                false
            })
            .is_none()
        );
    }
}
