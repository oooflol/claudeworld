//! Smooth triangle mesh of the plan height field ([`FarTerrainData`]) out to the horizon.
//!
//! One grid for the whole plan: heights and colours are sampled bilinearly at a stride chosen so
//! the grid has at most [`MAX_GRID`] vertices per side, normals come from the sampled surface.
//! Water cells are drawn as the flat water level. Vertices hold absolute world metres; the
//! renderer shifts the mesh by the (f64) camera position every frame.

use crate::mesher::{ChunkMesh, MaterialTable, Vertex};
use cw_core::glam::Vec3;
use cw_render::FarTerrainData;

/// Largest number of grid cells per side.
pub const MAX_GRID: usize = 512;
/// Roughness of water surfaces.
const WATER_ROUGHNESS: f32 = 0.08;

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

/// Builds the far terrain mesh. Returns an empty mesh when the data is degenerate.
pub fn build_far_mesh(data: &FarTerrainData, table: &MaterialTable) -> ChunkMesh {
    let (w, h) = data.cells;
    if w < 2 || h < 2 || data.height_m.len() != w * h {
        return ChunkMesh::default();
    }
    let stride_cells = w.max(h).div_ceil(MAX_GRID).max(1);
    let step_m = stride_cells as f32 * data.cell_m;
    let (size_x, size_z) = (w as f32 * data.cell_m, h as f32 * data.cell_m);
    let (nx, nz) = (
        (size_x / step_m).ceil() as usize + 1,
        (size_z / step_m).ceil() as usize + 1,
    );
    let water = table.entry(usize::from(data.water_material));
    let has_water = data.water_level_m.len() == w * h;

    // Surface height (terrain or water level) and colour per grid vertex.
    let mut height = vec![0.0f32; nx * nz];
    let mut wet = vec![false; nx * nz];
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
            wet[k] = level.is_finite() && level > ground;
            height[k] = if wet[k] { level } else { ground };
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
            if wet[k] {
                c = Vec3::from(water.color);
                r = WATER_ROUGHNESS;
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
            let normal = if wet[k] {
                Vec3::Y
            } else {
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
        let mesh = build_far_mesh(&data, &table());
        assert!(mesh.is_valid());
        assert_eq!(mesh.triangle_count(), 2 * 64 * 48);
        // Every triangle faces up.
        for t in mesh.indices.chunks_exact(3) {
            let p = |i: u32| Vec3::from(mesh.vertices[i as usize].pos);
            let n = (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0]));
            assert!(n.y > 0.0, "{n:?}");
        }
        // Wet vertices sit at the water level and use the water colour.
        let wet = mesh
            .vertices
            .iter()
            .find(|v| (v.pos[1] - 12.0).abs() < 1.0e-4 && v.roughness < 0.1);
        assert!(wet.is_some());
    }
}
