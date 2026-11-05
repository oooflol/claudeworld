//! Water displaced by re-voxelised debris.
//!
//! Debris that comes to rest in a pond occupies voxels that hold water. The water is not
//! deleted: every displaced fill step is moved to a cell that can take it, first straight up the
//! column (water rises to the surface above the debris), then to the nearest free cell around
//! it. Fill is conserved exactly. The automaton of `cw_sim_fluid3d` (or, in the hydro window,
//! the hydro's promotion of sky-exposed water) spreads the bump afterwards.

use crate::terrain::Props;
use cw_core::coords::VoxelPos;
use cw_core::glam::IVec3;
use cw_voxel::{Voxel, VoxelWorld};
use rustc_hash::FxHashSet;
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// Fill level of a full liquid voxel.
const FULL: u32 = 255;
/// Voxels searched straight up for room.
const MAX_UP_VOXELS: i32 = 96;
/// Search radius in voxels around a displaced cell when the column above is blocked.
const SEARCH_RADIUS_VOXELS: i32 = 10;

fn fill_of(v: Voxel) -> u32 {
    match v.aux() {
        0 => FULL,
        a => u32::from(a),
    }
}

/// Offsets within the search radius, nearest first, upper cells before lower ones.
fn offsets() -> &'static [IVec3] {
    static OFFSETS: OnceLock<Vec<IVec3>> = OnceLock::new();
    OFFSETS.get_or_init(|| {
        let r = SEARCH_RADIUS_VOXELS;
        let mut v = Vec::new();
        for z in -r..=r {
            for y in -r..=r {
                for x in -r..=r {
                    let o = IVec3::new(x, y, z);
                    if o != IVec3::ZERO && o.length_squared() <= r * r {
                        v.push(o);
                    }
                }
            }
        }
        v.sort_by_key(|o| (o.length_squared(), -o.y, o.x, o.z));
        v
    })
}

/// Where the water of the cells in `placed` that hold liquid goes: the voxels to write (before
/// the debris is written over `placed`). `None` when some water finds no room (nothing may be
/// written then).
pub(crate) fn plan_displacement(
    world: &VoxelWorld,
    props: &Props,
    placed: &[VoxelPos],
) -> Option<Vec<(VoxelPos, Voxel)>> {
    let placed_set: FxHashSet<IVec3> = placed.iter().map(|p| p.0).collect();
    let bounds = world.bounds();
    let streamed = world.edits_need_loaded();
    // Cells already written by this plan.
    let mut writes: BTreeMap<(i32, i32, i32), Voxel> = BTreeMap::new();
    for &c in placed {
        let v = world.get(c);
        if !props.is_liquid(v) {
            continue;
        }
        let material = v.material();
        let mut left = fill_of(v);
        // Room of a cell for this liquid: (current fill, capacity).
        let room = |writes: &BTreeMap<(i32, i32, i32), Voxel>, p: IVec3| -> Option<(u32, u32)> {
            if placed_set.contains(&p)
                || !bounds.contains(VoxelPos(p))
                || (streamed && !world.is_loaded(VoxelPos(p).chunk()))
            {
                return None;
            }
            let cur = writes
                .get(&(p.x, p.y, p.z))
                .copied()
                .unwrap_or_else(|| world.get(VoxelPos(p)));
            if cur.is_air() {
                Some((0, FULL))
            } else if props.is_liquid(cur) && cur.material() == material {
                let f = fill_of(cur);
                Some((f, FULL - f))
            } else {
                None
            }
        };
        let put = |writes: &mut BTreeMap<(i32, i32, i32), Voxel>,
                   p: IVec3,
                   fill: u32,
                   cap: u32,
                   left: &mut u32| {
            let n = (*left).min(cap);
            if n > 0 {
                let v = Voxel::from_material(material).with_aux((fill + n) as u8);
                writes.insert((p.x, p.y, p.z), v);
                *left -= n;
            }
        };
        // Straight up: through water that is full already, into the first cell with room. A
        // solid or granular voxel ends the climb (a roof), a cell of the debris is passed.
        let mut dy = 1;
        while left > 0 && dy <= MAX_UP_VOXELS {
            let p = c.0 + IVec3::new(0, dy, 0);
            if placed_set.contains(&p) {
                dy += 1;
                continue;
            }
            if !bounds.contains(VoxelPos(p)) {
                break;
            }
            match room(&writes, p) {
                Some((f, cap)) if cap > 0 => put(&mut writes, p, f, cap, &mut left),
                Some(_) => {}
                None => {
                    let cur = writes
                        .get(&(p.x, p.y, p.z))
                        .copied()
                        .unwrap_or_else(|| world.get(VoxelPos(p)));
                    // A different liquid is passed, anything else blocks.
                    if !props.is_liquid(cur) {
                        break;
                    }
                }
            }
            dy += 1;
        }
        // Around the cell: nearest first.
        if left > 0 {
            for o in offsets() {
                let p = c.0 + *o;
                if let Some((f, cap)) = room(&writes, p)
                    && cap > 0
                {
                    put(&mut writes, p, f, cap, &mut left);
                    if left == 0 {
                        break;
                    }
                }
            }
        }
        if left > 0 {
            return None;
        }
    }
    Some(
        writes
            .into_iter()
            .map(|((x, y, z), v)| (VoxelPos::new(x, y, z), v))
            .collect(),
    )
}
