//! Bakes the visible surface of a micro grid into a small triangle mesh: only faces that open
//! onto an empty cell or the grid boundary, merged greedily into rectangles of one material.
//! Positions are metres from the minimum corner of the occupied bounding box, so a compiled
//! component renders in the world as one mesh at no voxel cost.

use crate::micro_grid::{MICRO_DIM, MicroGrid};
use cw_core::ids::MaterialId;
use cw_data::MaterialRegistry;

/// One mesh vertex.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MicroVertex {
    /// Position in metres from the minimum corner of the bounding box.
    pub position_m: [f32; 3],
    /// Outward unit normal (axis aligned).
    pub normal: [f32; 3],
    /// Base colour of the material, sRGB.
    pub color_srgb: [u8; 3],
    /// Material of the face (the renderer finds the faces of a glowing thermal node by it).
    pub material: MaterialId,
}

/// The baked surface of a component.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MicroMesh {
    /// Vertices, four per merged quad.
    pub vertices: Vec<MicroVertex>,
    /// Triangle list, counter-clockwise seen from outside.
    pub indices: Vec<u32>,
    /// Size of the occupied bounding box in metres (zero for an empty grid).
    pub bounds_m: [f32; 3],
}

impl MicroMesh {
    /// Number of triangles.
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

/// Bakes the exposed faces of `grid`, coloured from `registry`.
pub fn bake_micro_mesh(grid: &MicroGrid, registry: &MaterialRegistry) -> MicroMesh {
    let n = MICRO_DIM as i32;
    let at = |p: [i32; 3]| -> Option<MaterialId> {
        if p.iter().all(|v| (0..n).contains(v)) {
            grid.get((p[0] as u8, p[1] as u8, p[2] as u8))
        } else {
            None
        }
    };
    let Some((lo, hi)) = occupied_bounds(grid) else {
        return MicroMesh::default();
    };
    let cell_m = grid.cell_m();
    let mut mesh = MicroMesh {
        bounds_m: std::array::from_fn(|i| (hi[i] - lo[i]) as f32 * cell_m),
        ..MicroMesh::default()
    };
    let mut mask: Vec<Option<MaterialId>> = vec![None; MICRO_DIM * MICRO_DIM];
    for axis in 0..3 {
        let (u_axis, v_axis) = ((axis + 1) % 3, (axis + 2) % 3);
        for sign in [1i32, -1] {
            for slice in 0..n {
                // Faces of cells in this slice that open towards `sign`.
                for v in 0..n {
                    for u in 0..n {
                        let mut p = [0; 3];
                        p[axis] = slice;
                        p[u_axis] = u;
                        p[v_axis] = v;
                        let mut q = p;
                        q[axis] += sign;
                        mask[(v * n + u) as usize] = at(p).filter(|_| at(q).is_none());
                    }
                }
                let plane = slice + i32::from(sign > 0);
                greedy(&mut mask, |u0, v0, w, h, m| {
                    let corner = |du: i32, dv: i32| {
                        let mut c = [0i32; 3];
                        c[axis] = plane;
                        c[u_axis] = u0 + du;
                        c[v_axis] = v0 + dv;
                        std::array::from_fn(|i| (c[i] - lo[i]) as f32 * cell_m)
                    };
                    let mut normal = [0.0; 3];
                    normal[axis] = sign as f32;
                    let color = registry.get(m).map_or((255, 0, 255), |mat| mat.color_srgb);
                    let base = mesh.vertices.len() as u32;
                    for (du, dv) in [(0, 0), (w, 0), (w, h), (0, h)] {
                        mesh.vertices.push(MicroVertex {
                            position_m: corner(du, dv),
                            normal,
                            color_srgb: [color.0, color.1, color.2],
                            material: m,
                        });
                    }
                    // u x v = +axis, so (0, 1, 2) is counter-clockwise seen from +axis.
                    let order = if sign > 0 {
                        [0, 1, 2, 0, 2, 3]
                    } else {
                        [0, 2, 1, 0, 3, 2]
                    };
                    mesh.indices.extend(order.iter().map(|o| base + o));
                });
            }
        }
    }
    mesh
}

/// Inclusive-exclusive bounds of the occupied cells, `None` if the grid is empty.
fn occupied_bounds(grid: &MicroGrid) -> Option<([i32; 3], [i32; 3])> {
    let mut lo = [i32::MAX; 3];
    let mut hi = [i32::MIN; 3];
    for (i, c) in grid.cells().iter().enumerate() {
        if c.is_some() {
            let p = crate::micro_grid::cell_pos(i);
            for (k, v) in [p.0, p.1, p.2].into_iter().enumerate() {
                lo[k] = lo[k].min(i32::from(v));
                hi[k] = hi[k].max(i32::from(v) + 1);
            }
        }
    }
    (lo[0] != i32::MAX).then_some((lo, hi))
}

/// Greedy rectangle merge of a 32 x 32 mask (rows `v`, columns `u`); clears it as it goes.
fn greedy(mask: &mut [Option<MaterialId>], mut emit: impl FnMut(i32, i32, i32, i32, MaterialId)) {
    let n = MICRO_DIM;
    for v in 0..n {
        let mut u = 0;
        while u < n {
            let Some(m) = mask[v * n + u] else {
                u += 1;
                continue;
            };
            let mut w = 1;
            while u + w < n && mask[v * n + u + w] == Some(m) {
                w += 1;
            }
            let mut h = 1;
            while v + h < n && (0..w).all(|k| mask[(v + h) * n + u + k] == Some(m)) {
                h += 1;
            }
            for dv in 0..h {
                for du in 0..w {
                    mask[(v + dv) * n + u + du] = None;
                }
            }
            emit(u as i32, v as i32, w as i32, h as i32, m);
            u += w;
        }
    }
}
