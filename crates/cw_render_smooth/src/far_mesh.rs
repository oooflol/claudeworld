//! Smooth triangle mesh of the plan height field ([`FarTerrainData`]) out to the horizon.
//!
//! One grid for the whole plan: heights and colours are sampled bilinearly at a stride chosen so
//! the grid has at most [`MAX_GRID`] vertices per side, normals come from the sampled surface.
//! The terrain mesh always sits at the bare `height_m` (river and sea beds stay under the water);
//! cells with a water level get a separate [`WaterMesh`] at `water_level_m`, drawn by the
//! transparent water pass. Vertices hold absolute world metres; the renderer shifts the meshes by
//! the (f64) camera position every frame.

use crate::mesher::{ChunkMesh, MaterialTable, Vertex, WaterMesh, WaterVertex};
use cw_core::glam::Vec3;
use cw_render::FarTerrainData;

/// Largest number of grid cells per side.
pub const MAX_GRID: usize = 512;

/// The far terrain: opaque ground at `height_m` and the water surface above wet cells.
#[derive(Clone, Debug, Default)]
pub struct FarMesh {
    /// Terrain at the bare height field (never lifted to the water level).
    pub terrain: ChunkMesh,
    /// Water surface at `water_level_m` over the cells that have one.
    pub water: WaterMesh,
}

/// Samples a per-cell map bilinearly at world position `(x, z)` (cell centres at half cells).
fn bilinear(data: &FarTerrainData, map: &[f32], x: f32, z: f32) -> f32 {
    let (w, h) = data.cells;
    let u = (x / data.cell_m - 0.5).clamp(0.0, (w - 1) as f32);
    let v = (z / data.cell_m - 0.5).clamp(0.0, (h - 1) as f32);
    let (i, j) = (
        (u.floor() as usize).min(w - 2),
        (v.floor() as usize).min(h - 2),
    );
    let (fu, fv) = (u - i as f32, v - j as f32);
    let at = |i: usize, j: usize| map[j * w + i];
    let top = at(i, j) * (1.0 - fu) + at(i + 1, j) * fu;
    let bottom = at(i, j + 1) * (1.0 - fu) + at(i + 1, j + 1) * fu;
    top * (1.0 - fv) + bottom * fv
}

/// Builds the far terrain and water meshes. Returns empty meshes when the data is degenerate.
pub fn build_far_mesh(data: &FarTerrainData, table: &MaterialTable) -> FarMesh {
    let (w, h) = data.cells;
    if w < 2 || h < 2 || data.height_m.len() != w * h {
        return FarMesh::default();
    }
    let stride_cells = w.max(h).div_ceil(MAX_GRID).max(1);
    let step_m = stride_cells as f32 * data.cell_m;
    let (size_x, size_z) = (w as f32 * data.cell_m, h as f32 * data.cell_m);
    let (nx, nz) = (
        (size_x / step_m).ceil() as usize + 1,
        (size_z / step_m).ceil() as usize + 1,
    );
    let has_water = data.water_level_m.len() == w * h;

    // Ground height, water level (NaN = dry) and colour per grid vertex.
    let mut height = vec![0.0f32; nx * nz];
    let mut level_at = vec![f32::NAN; nx * nz];
    let mut color = vec![[0.0f32; 3]; nx * nz];
    let mut rough = vec![0.0f32; nx * nz];
    for j in 0..nz {
        for i in 0..nx {
            let (x, z) = (
                (i as f32 * step_m).min(size_x),
                (j as f32 * step_m).min(size_z),
            );
            let k = j * nx + i;
            let ground = bilinear(data, &data.height_m, x, z);
            // The water level of the nearest cell (NaN = dry) decides wet or dry.
            let (ci, cj) = (
                ((x / data.cell_m) as usize).min(w - 1),
                ((z / data.cell_m) as usize).min(h - 1),
            );
            let level = if has_water {
                data.water_level_m[cj * w + ci]
            } else {
                f32::NAN
            };
            height[k] = ground;
            if level.is_finite() && level > ground {
                level_at[k] = level;
            }
            // Ground colour: the four nearest cells' materials blended bilinearly.
            let (u, v) = (
                (x / data.cell_m - 0.5).clamp(0.0, (w - 1) as f32),
                (z / data.cell_m - 0.5).clamp(0.0, (h - 1) as f32),
            );
            let (i0, j0) = (
                (u.floor() as usize).min(w - 2),
                (v.floor() as usize).min(h - 2),
            );
            let (fu, fv) = (u - i0 as f32, v - j0 as f32);
            let (mut c, mut r) = (Vec3::ZERO, 0.0f32);
            for (di, dj, wt) in [
                (0, 0, (1.0 - fu) * (1.0 - fv)),
                (1, 0, fu * (1.0 - fv)),
                (0, 1, (1.0 - fu) * fv),
                (1, 1, fu * fv),
            ] {
                let m = table.entry(usize::from(data.surface_material[(j0 + dj) * w + i0 + di]));
                c += Vec3::from(m.color) * wt;
                r += m.roughness * wt;
            }
            color[k] = c.to_array();
            rough[k] = r;
        }
    }

    let mut mesh = ChunkMesh::default();
    mesh.vertices.reserve(nx * nz);
    for j in 0..nz {
        for i in 0..nx {
            let k = j * nx + i;
            let at = |i: usize, j: usize| height[j.min(nz - 1) * nx + i.min(nx - 1)];
            let normal = {
                let dx = at(i + 1, j) - at(i.saturating_sub(1), j);
                let dz = at(i, j + 1) - at(i, j.saturating_sub(1));
                let span_x = (i + 1).min(nx - 1) - i.saturating_sub(1);
                let span_z = (j + 1).min(nz - 1) - j.saturating_sub(1);
                Vec3::new(
                    -dx / (span_x.max(1) as f32 * step_m),
                    1.0,
                    -dz / (span_z.max(1) as f32 * step_m),
                )
                .normalize()
            };
            mesh.vertices.push(Vertex {
                pos: [
                    (i as f32 * step_m).min(size_x),
                    height[k],
                    (j as f32 * step_m).min(size_z),
                ],
                normal: normal.to_array(),
                color: color[k],
                roughness: rough[k],
            });
        }
    }
    mesh.indices.reserve((nx - 1) * (nz - 1) * 6);
    for j in 0..nz - 1 {
        for i in 0..nx - 1 {
            let a = (j * nx + i) as u32;
            let (b, c, d) = (a + 1, a + nx as u32 + 1, a + nx as u32);
            // Counter-clockwise seen from above (+y): x to the right, z towards the viewer.
            mesh.indices.extend_from_slice(&[a, d, c, a, c, b]);
        }
    }
    let water = build_far_water(&level_at, (nx, nz), step_m, (size_x, size_z));
    FarMesh {
        terrain: mesh,
        water,
    }
}

/// Water surface over the grid vertices that have a level. A quad is drawn when any corner is
/// wet; its dry corners take the highest level of the wet vertices around them, so the sheet runs
/// under the shore (the opaque ground hides that part and the shader fades the water out where the
/// column of water above the ground gets thin).
fn build_far_water(
    level_at: &[f32],
    (nx, nz): (usize, usize),
    step_m: f32,
    (size_x, size_z): (f32, f32),
) -> WaterMesh {
    let mut mesh = WaterMesh::default();
    if !level_at.iter().any(|l| l.is_finite()) {
        return mesh;
    }
    // Dry vertices next to a wet one inherit its (highest) level.
    let mut level = level_at.to_vec();
    for j in 0..nz {
        for i in 0..nx {
            if level_at[j * nx + i].is_finite() {
                continue;
            }
            let mut best = f32::NAN;
            for dj in -1i32..=1 {
                for di in -1i32..=1 {
                    let (ni, nj) = (i as i32 + di, j as i32 + dj);
                    if ni < 0 || nj < 0 || ni >= nx as i32 || nj >= nz as i32 {
                        continue;
                    }
                    let l = level_at[nj as usize * nx + ni as usize];
                    if l.is_finite() && (best.is_nan() || l > best) {
                        best = l;
                    }
                }
            }
            level[j * nx + i] = best;
        }
    }
    let mut index_of = vec![u32::MAX; nx * nz];
    for j in 0..nz - 1 {
        for i in 0..nx - 1 {
            let corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)];
            if !corners
                .iter()
                .any(|&(ci, cj)| level_at[cj * nx + ci].is_finite())
            {
                continue;
            }
            let mut quad = [0u32; 4];
            for (q, &(ci, cj)) in quad.iter_mut().zip(&corners) {
                let k = cj * nx + ci;
                if index_of[k] == u32::MAX {
                    index_of[k] = mesh.vertices.len() as u32;
                    mesh.vertices.push(WaterVertex {
                        pos: [
                            (ci as f32 * step_m).min(size_x),
                            level[k],
                            (cj as f32 * step_m).min(size_z),
                        ],
                    });
                }
                *q = index_of[k];
            }
            // Counter-clockwise seen from above (+y).
            mesh.indices
                .extend_from_slice(&[quad[0], quad[3], quad[2], quad[0], quad[2], quad[1]]);
        }
    }
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesher::MaterialEntry;

    fn table() -> MaterialTable {
        let m = |c: f32| MaterialEntry {
            solid: true,
            color: [c; 3],
            roughness: 0.8,
            cover: false,
            liquid: false,
        };
        MaterialTable::new(vec![m(0.0), m(0.3), m(0.6)])
    }

    #[test]
    fn builds_a_valid_smooth_grid_with_water() {
        let (w, h) = (64usize, 48usize);
        let height_m: Vec<f32> = (0..w * h).map(|k| 10.0 + (k % w) as f32 * 0.5).collect();
        let water_level_m: Vec<f32> = (0..w * h)
            .map(|k| if k % w < 8 { 12.0 } else { f32::NAN })
            .collect();
        let data = FarTerrainData {
            cells: (w, h),
            cell_m: 4.0,
            height_m,
            water_level_m,
            surface_material: vec![1; w * h],
            water_material: 2,
            canopy_height_m: Vec::new(),
        };
        let far = build_far_mesh(&data, &table());
        let mesh = &far.terrain;
        assert!(mesh.is_valid());
        assert_eq!(mesh.triangle_count(), 2 * 64 * 48);
        // Every triangle faces up.
        for t in mesh.indices.chunks_exact(3) {
            let p = |i: u32| Vec3::from(mesh.vertices[i as usize].pos);
            let n = (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0]));
            assert!(n.y > 0.0, "{n:?}");
        }
        // The terrain is never lifted to the water level: it stays at the bare height field.
        for v in &mesh.vertices {
            let u = (v.pos[0] / 4.0 - 0.5).clamp(0.0, (w - 1) as f32);
            assert!((v.pos[1] - (10.0 + u * 0.5)).abs() < 1.0e-3, "{v:?}");
        }
        // The water surface sits at the level, over the wet columns (plus a shore row) only.
        let water = &far.water;
        assert!(!water.is_empty());
        assert!(
            water
                .vertices
                .iter()
                .all(|v| (v.pos[1] - 12.0).abs() < 1.0e-4 && v.pos[0] <= 10.0 * 4.0 + 1.0e-3)
        );
        for t in water.indices.chunks_exact(3) {
            let p = |i: u32| Vec3::from(water.vertices[i as usize].pos);
            assert!((p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).y > 0.0);
        }
    }

    #[test]
    fn dry_data_has_no_water() {
        let (w, h) = (16usize, 16usize);
        let data = FarTerrainData {
            cells: (w, h),
            cell_m: 4.0,
            height_m: vec![5.0; w * h],
            water_level_m: vec![f32::NAN; w * h],
            surface_material: vec![1; w * h],
            water_material: 2,
            canopy_height_m: Vec::new(),
        };
        assert!(build_far_mesh(&data, &table()).water.is_empty());
    }
}
