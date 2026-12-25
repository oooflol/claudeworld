//! Exact ray casting against a [`MicroGrid`] (Amanatides and Woo's voxel traversal), so a
//! component can be sculpted by pointing at its micro-voxels.
//!
//! Coordinates are grid cells: the grid fills `[0, 32]^3` and cell `(x, y, z)` fills
//! `[x, x + 1] x [y, y + 1] x [z, z + 1]`.

use crate::micro_grid::{MICRO_DIM, MicroGrid};

/// Edge of the grid in cells.
const DIM: f64 = MICRO_DIM as f64;

/// What a ray met first.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MicroRayHit {
    /// The filled cell, or the empty bottom cell above the work surface where the ray met it.
    pub cell: [u8; 3],
    /// The empty cell a new voxel on the hit face goes into (`None`: outside the grid, or the
    /// ray started inside `cell`).
    pub adjacent: Option<[u8; 3]>,
    /// Outward normal of the entry face (zero if the ray started inside `cell`).
    pub normal: [i8; 3],
    /// Distance from the origin to the hit, in lengths of the direction vector.
    pub t: f32,
}

/// The first filled cell of `grid` along the ray, or the bare work surface `y = 0` inside the
/// grid's footprint when the ray meets no filled cell. `None` if it meets neither, or the ray is
/// not finite or has no direction. `dir_local` need not be a unit vector.
pub fn raycast_micro_grid(
    grid: &MicroGrid,
    origin_local: [f32; 3],
    dir_local: [f32; 3],
) -> Option<MicroRayHit> {
    let origin = origin_local.map(f64::from);
    let dir = dir_local.map(f64::from);
    if !origin.iter().chain(&dir).all(|v| v.is_finite()) || dir == [0.0; 3] {
        return None;
    }
    filled_cell(grid, origin, dir).or_else(|| work_surface(origin, dir))
}

/// The ray's stay inside the grid: entry and exit distance and the axis it enters through
/// (`None`: it starts inside).
fn clip_to_grid(origin: [f64; 3], dir: [f64; 3]) -> Option<(f64, f64, Option<usize>)> {
    let (mut enter, mut exit, mut axis) = (0.0, f64::INFINITY, None);
    for i in 0..3 {
        if dir[i] == 0.0 {
            if !(0.0..DIM).contains(&origin[i]) {
                return None;
            }
            continue;
        }
        let (a, b) = (-origin[i] / dir[i], (DIM - origin[i]) / dir[i]);
        // `>=` so a ray that starts exactly on a face it points into still enters through it.
        if a.min(b) >= enter {
            enter = a.min(b);
            axis = Some(i);
        }
        exit = exit.min(a.max(b));
    }
    (enter < exit).then_some((enter, exit, axis))
}

fn filled_cell(grid: &MicroGrid, origin: [f64; 3], dir: [f64; 3]) -> Option<MicroRayHit> {
    let (enter, _, mut axis) = clip_to_grid(origin, dir)?;
    let step: [i32; 3] = dir.map(|d| i32::from(d > 0.0) - i32::from(d < 0.0));
    let last = MICRO_DIM as i32 - 1;
    let mut cell: [i32; 3] = std::array::from_fn(|i| {
        if axis == Some(i) {
            // On the face itself: no rounding may put it one cell off.
            if step[i] > 0 { 0 } else { last }
        } else {
            ((origin[i] + enter * dir[i]).floor() as i32).clamp(0, last)
        }
    });
    let mut t = enter;
    loop {
        // In `0..32` here, so the casts cannot truncate.
        let at = cell.map(|c| c as u8);
        if grid.get((at[0], at[1], at[2])).is_some() {
            let mut normal = [0i8; 3];
            let mut adjacent = None;
            if let Some(a) = axis {
                normal[a] = -step[a] as i8;
                let mut before = cell;
                before[a] -= step[a];
                adjacent = (0..=last)
                    .contains(&before[a])
                    .then(|| before.map(|c| c as u8));
            }
            return Some(MicroRayHit {
                cell: at,
                adjacent,
                normal,
                t: t as f32,
            });
        }
        // The nearest face ahead; computed from the cell each time, so no error builds up.
        let mut next = (f64::INFINITY, 0);
        for i in (0..3).filter(|&i| step[i] != 0) {
            let face = f64::from(cell[i] + i32::from(step[i] > 0));
            let ti = (face - origin[i]) / dir[i];
            if ti < next.0 {
                next = (ti, i);
            }
        }
        let i = next.1;
        cell[i] += step[i];
        if !(0..=last).contains(&cell[i]) {
            return None;
        }
        t = next.0.max(t);
        axis = Some(i);
    }
}

fn work_surface(origin: [f64; 3], dir: [f64; 3]) -> Option<MicroRayHit> {
    if origin[1] < 0.0 || dir[1] >= 0.0 {
        return None;
    }
    let t = -origin[1] / dir[1];
    let (x, z) = (origin[0] + t * dir[0], origin[2] + t * dir[2]);
    if !(0.0..DIM).contains(&x) || !(0.0..DIM).contains(&z) {
        return None;
    }
    let cell = [x as u8, 0, z as u8];
    Some(MicroRayHit {
        cell,
        adjacent: Some(cell),
        normal: [0, 1, 0],
        t: t as f32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::ids::MaterialId;

    fn grid(cells: &[(u8, u8, u8)]) -> MicroGrid {
        let mut g = MicroGrid::default();
        for c in cells {
            g.set(*c, Some(MaterialId(3))).expect("cell");
        }
        g
    }

    #[test]
    fn all_six_faces_of_a_voxel_give_their_normal_and_adjacent_cell() {
        let g = grid(&[(10, 12, 14)]);
        let centre = [10.5f32, 12.5, 14.5];
        for axis in 0..3 {
            for sign in [1i8, -1] {
                let mut origin = centre;
                origin[axis] += 50.0 * f32::from(sign);
                let mut dir = [0.0; 3];
                dir[axis] = -f32::from(sign);
                let hit = raycast_micro_grid(&g, origin, dir).expect("hit");
                let mut normal = [0; 3];
                normal[axis] = sign;
                let mut adjacent = [10u8, 12, 14];
                adjacent[axis] = adjacent[axis].wrapping_add_signed(sign);
                assert_eq!(hit.cell, [10, 12, 14]);
                assert_eq!(hit.normal, normal);
                assert_eq!(hit.adjacent, Some(adjacent));
                assert!((hit.t - 49.5).abs() < 1e-4, "{}", hit.t);
            }
        }
    }

    #[test]
    fn faces_on_the_grid_boundary_have_no_adjacent_cell() {
        let g = grid(&[(0, 5, 5), (31, 31, 31)]);
        let hit = raycast_micro_grid(&g, [-4.0, 5.5, 5.5], [1.0, 0.0, 0.0]).expect("hit");
        assert_eq!(
            (hit.cell, hit.normal, hit.adjacent),
            ([0, 5, 5], [-1, 0, 0], None)
        );
        let top = raycast_micro_grid(&g, [31.5, 40.0, 31.5], [0.0, -2.0, 0.0]).expect("hit");
        assert_eq!((top.cell, top.adjacent), ([31, 31, 31], None));
        // `t` counts lengths of the direction vector.
        assert!((top.t - 4.0).abs() < 1e-5);
    }

    #[test]
    fn the_nearer_voxel_hides_the_farther_one() {
        let g = grid(&[(20, 3, 3), (8, 3, 3)]);
        let from_low = raycast_micro_grid(&g, [-1.0, 3.5, 3.5], [1.0, 0.0, 0.0]).expect("hit");
        assert_eq!(from_low.cell, [8, 3, 3]);
        let from_high = raycast_micro_grid(&g, [33.0, 3.5, 3.5], [-1.0, 0.0, 0.0]).expect("hit");
        assert_eq!(from_high.cell, [20, 3, 3]);
        // From between them, and from inside one.
        let between = raycast_micro_grid(&g, [12.0, 3.5, 3.5], [1.0, 0.0, 0.0]).expect("hit");
        assert_eq!(
            (between.cell, between.adjacent),
            ([20, 3, 3], Some([19, 3, 3]))
        );
        let inside = raycast_micro_grid(&g, [8.5, 3.5, 3.5], [1.0, 0.0, 0.0]).expect("hit");
        assert_eq!(
            (inside.cell, inside.normal, inside.adjacent, inside.t),
            ([8, 3, 3], [0, 0, 0], None, 0.0)
        );
    }

    #[test]
    fn the_empty_work_surface_is_hit_inside_its_footprint_only() {
        let g = MicroGrid::default();
        let hit = raycast_micro_grid(&g, [4.25, 20.0, 9.75], [0.0, -1.0, 0.0]).expect("surface");
        assert_eq!((hit.cell, hit.adjacent), ([4, 0, 9], Some([4, 0, 9])));
        assert_eq!(hit.normal, [0, 1, 0]);
        // A slanted ray from outside the box onto the plate.
        let slant = raycast_micro_grid(&g, [-8.0, 16.0, 5.5], [1.0, -1.0, 0.0]).expect("surface");
        assert_eq!(slant.adjacent, Some([8, 0, 5]));
        for (origin, dir) in [
            ([-0.5, 20.0, 5.0], [0.0, -1.0, 0.0]),
            ([5.0, 20.0, 32.5], [0.0, -1.0, 0.0]),
            ([5.0, 20.0, 5.0], [0.0, 1.0, 0.0]),
            ([5.0, -3.0, 5.0], [0.0, 1.0, 0.0]),
            ([-8.0, 4.0, 5.0], [1.0, -1.0, 0.0]),
            ([5.0, 20.0, 5.0], [0.0, 0.0, 0.0]),
            ([5.0, f32::NAN, 5.0], [0.0, -1.0, 0.0]),
        ] {
            assert_eq!(
                raycast_micro_grid(&g, origin, dir),
                None,
                "{origin:?} {dir:?}"
            );
        }
    }

    #[test]
    fn a_filled_cell_wins_over_the_surface_behind_it_and_a_miss_falls_through() {
        let g = grid(&[(4, 0, 4)]);
        let on = raycast_micro_grid(&g, [4.5, 9.0, 4.5], [0.0, -1.0, 0.0]).expect("voxel");
        assert_eq!((on.cell, on.adjacent), ([4, 0, 4], Some([4, 1, 4])));
        let beside = raycast_micro_grid(&g, [5.5, 9.0, 4.5], [0.0, -1.0, 0.0]).expect("surface");
        assert_eq!(beside.adjacent, Some([5, 0, 4]));
    }

    /// Against brute force: the nearest filled cell by slab test, from many directions.
    #[test]
    fn slanted_rays_agree_with_a_brute_force_search() {
        let cells: Vec<(u8, u8, u8)> = (0..200u32)
            .map(|i| {
                let h = |k: u32| (i.wrapping_mul(k * 2_654_435) >> 9) as u8 % 32;
                (h(13), h(5), h(23))
            })
            .collect();
        let g = grid(&cells);
        let slab = |c: (u8, u8, u8), o: [f64; 3], d: [f64; 3]| {
            let (mut lo, mut hi) = (0.0f64, f64::INFINITY);
            for (i, v) in [c.0, c.1, c.2].into_iter().enumerate() {
                let (a, b) = (
                    (f64::from(v) - o[i]) / d[i],
                    (f64::from(v) + 1.0 - o[i]) / d[i],
                );
                lo = lo.max(a.min(b));
                hi = hi.min(a.max(b));
            }
            (lo < hi).then_some(lo)
        };
        let mut hits = 0;
        for i in 0..600u32 {
            let a = i as f32 * 0.61;
            let origin = [
                16.0 + 45.0 * a.cos(),
                3.0 + (i % 40) as f32,
                16.0 + 45.0 * a.sin(),
            ];
            let target = [
                (i % 31) as f32 + 0.37,
                (i % 29) as f32 + 0.71,
                (i % 23) as f32 + 0.13,
            ];
            let dir: [f32; 3] = std::array::from_fn(|k| target[k] - origin[k]);
            let (o, d) = (origin.map(f64::from), dir.map(f64::from));
            let best = cells
                .iter()
                .filter_map(|c| slab(*c, o, d))
                .fold(f64::INFINITY, f64::min);
            let hit = raycast_micro_grid(&g, origin, dir)
                .filter(|h| g.get((h.cell[0], h.cell[1], h.cell[2])).is_some());
            assert_eq!(hit.is_some(), best.is_finite(), "ray {i}");
            if let Some(h) = hit {
                hits += 1;
                assert!(
                    (f64::from(h.t) - best).abs() < 1e-5,
                    "ray {i}: {h:?} {best}"
                );
            }
        }
        assert!(hits > 50, "{hits}");
    }
}
