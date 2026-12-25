//! Far terrain: the world plan's height field as the ray marcher sees it.
//!
//! The marcher draws terrain and water beyond the voxel window (and inside the window where a
//! chunk is not loaded yet) from a height field with a max-height mip chain. This module turns
//! the plain maps the caller provides into the GPU layout and into the per chunk column "top"
//! table the uploader uses to decide which unloaded chunks can contain terrain at all.

use crate::error::RenderError;
use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use rayon::prelude::*;

/// Number of mip levels of the max-height chain (level 0 = one dual cell per plan cell).
pub const FAR_MAX_LEVELS: usize = 8;
/// Marker for "no water here" in the extended water map.
const NO_WATER_M: f32 = -1.0e4;
/// Terrain detail above the plan height (the generator adds up to ~1 m) plus bicubic overshoot.
const COLUMN_TOP_MARGIN_M: f32 = 4.0;

/// Plain height-field maps of the world, for the far terrain pass.
///
/// All maps hold `cells.0 * cells.1` values, x-fastest, one per cell centre; cell `(i, j)` is
/// centred at `((i + 0.5) * cell_m, (j + 0.5) * cell_m)` metres.
#[derive(Clone, Debug)]
pub struct FarTerrainData {
    /// Map size in cells (x, z).
    pub cells: (usize, usize),
    /// Cell edge in metres.
    pub cell_m: f32,
    /// Terrain height in metres.
    pub height_m: Vec<f32>,
    /// Water surface height in metres, `NaN` where the cell is dry.
    pub water_level_m: Vec<f32>,
    /// Material of the top layer of dry ground per cell (index into the material table).
    pub surface_material: Vec<u16>,
    /// The ground below any tree canopy per cell (what the voxel terrain shows); empty means the
    /// same as `surface_material`. Only the smooth renderer's nearest far ring uses it.
    pub ground_material: Vec<u16>,
    /// Material of water surfaces.
    pub water_material: u16,
    /// Canopy height above the terrain in metres (0 = bare ground). Empty means all zeros.
    pub canopy_height_m: Vec<f32>,
}

/// One mip level of the max-height chain.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)] // width and height document the layout and are used by the tests
pub(crate) struct FarLevel {
    pub offset: u32,
    pub width: u32,
    pub height: u32,
}

/// The far terrain in GPU layout plus what the CPU needs to know about it.
pub(crate) struct FarGpu {
    /// Per cell: ground height, extended water surface, surface material (as a float), canopy
    /// top (ground height plus canopy height).
    pub cells: Vec<[f32; 4]>,
    /// All mip levels of the max-height chain, level 0 first.
    pub maxes: Vec<f32>,
    pub levels: Vec<FarLevel>,
    pub cell_m: f32,
    pub size_m: (f32, f32),
    pub max_top_m: f32,
    pub water_material: u16,
    pub nodes: (u32, u32),
    /// Highest chunk y that can contain terrain or water, per chunk column.
    pub column_top: Vec<u16>,
    pub columns: (i32, i32),
}

impl FarGpu {
    /// Highest chunk y that may hold terrain or water in chunk column `(cx, cz)` (clamped to
    /// the world, so columns outside it behave like the nearest edge column).
    pub fn column_top_chunk(&self, cx: i32, cz: i32) -> i32 {
        let x = cx.clamp(0, self.columns.0 - 1);
        let z = cz.clamp(0, self.columns.1 - 1);
        i32::from(self.column_top[(z * self.columns.0 + x) as usize])
    }
}

/// Builds the GPU layout, the max-height chain and the column table.
pub(crate) fn build(data: &FarTerrainData) -> Result<FarGpu, RenderError> {
    let (w, h) = data.cells;
    let n = w * h;
    let bad = |m: &str| Err(RenderError::InvalidFarTerrain(m.to_owned()));
    if w < 2 || h < 2 {
        return bad("the height field needs at least 2 x 2 cells");
    }
    if data.height_m.len() != n || data.water_level_m.len() != n || data.surface_material.len() != n
    {
        return bad("map sizes do not match `cells`");
    }
    if !data.canopy_height_m.is_empty() && data.canopy_height_m.len() != n {
        return bad("canopy_height_m must be empty or match `cells`");
    }
    if !(data.cell_m.is_finite() && data.cell_m > 0.0) {
        return bad("cell_m must be positive");
    }

    // Water surface extended by one cell into dry neighbours, so the bilinear water surface
    // reaches the shore and "terrain below the water surface" marks exactly the wet area.
    let water_ext: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|c| {
            let wl = data.water_level_m[c];
            if !wl.is_nan() {
                return wl;
            }
            let (i, j) = ((c % w) as i64, (c / w) as i64);
            let (mut sum, mut cnt) = (0.0f32, 0u32);
            for dj in -1..=1i64 {
                for di in -1..=1i64 {
                    let (ii, jj) = (
                        (i + di).clamp(0, w as i64 - 1),
                        (j + dj).clamp(0, h as i64 - 1),
                    );
                    let v = data.water_level_m[jj as usize * w + ii as usize];
                    if !v.is_nan() {
                        sum += v;
                        cnt += 1;
                    }
                }
            }
            if cnt == 0 {
                NO_WATER_M
            } else {
                sum / cnt as f32
            }
        })
        .collect();

    // No canopy over water or on the one-cell shoreline extension.
    let canopy_m = |c: usize| -> f32 {
        if water_ext[c] != NO_WATER_M {
            return 0.0;
        }
        data.canopy_height_m.get(c).copied().unwrap_or(0.0).max(0.0)
    };
    let cells: Vec<[f32; 4]> = (0..n)
        .map(|c| {
            [
                data.height_m[c],
                water_ext[c],
                f32::from(data.surface_material[c]),
                data.height_m[c] + canopy_m(c),
            ]
        })
        .collect();
    let top = |i: i64, j: i64| -> f32 {
        let c = j.clamp(0, h as i64 - 1) as usize * w + i.clamp(0, w as i64 - 1) as usize;
        cells[c][0].max(cells[c][1]).max(cells[c][3])
    };

    // Level 0: one dual cell per (k_i, k_j) in 0..=w x 0..=h, bounded by nodes k-1 and k.
    let (w0, h0) = (w + 1, h + 1);
    let mut level_data: Vec<Vec<f32>> = Vec::new();
    let mut dims: Vec<(usize, usize)> = vec![(w0, h0)];
    let l0: Vec<f32> = (0..w0 * h0)
        .into_par_iter()
        .map(|c| {
            let (ki, kj) = ((c % w0) as i64, (c / w0) as i64);
            top(ki - 1, kj - 1)
                .max(top(ki, kj - 1))
                .max(top(ki - 1, kj))
                .max(top(ki, kj))
        })
        .collect();
    level_data.push(l0);
    while level_data.len() < FAR_MAX_LEVELS {
        let (pw, ph) = dims[dims.len() - 1];
        if pw <= 1 && ph <= 1 {
            break;
        }
        let (nw, nh) = (pw.div_ceil(2), ph.div_ceil(2));
        let prev = &level_data[level_data.len() - 1];
        let mut next = vec![f32::MIN; nw * nh];
        for j in 0..ph {
            for i in 0..pw {
                let d = &mut next[(j / 2) * nw + i / 2];
                *d = d.max(prev[j * pw + i]);
            }
        }
        dims.push((nw, nh));
        level_data.push(next);
    }
    let mut maxes = Vec::new();
    let mut levels = Vec::new();
    for (data_l, (lw, lh)) in level_data.iter().zip(&dims) {
        levels.push(FarLevel {
            offset: maxes.len() as u32,
            width: *lw as u32,
            height: *lh as u32,
        });
        maxes.extend_from_slice(data_l);
    }
    let max_top_m = level_data[0].iter().fold(f32::MIN, |a, &b| a.max(b));

    // Column table.
    let size_m = (w as f32 * data.cell_m, h as f32 * data.cell_m);
    let chunk_m = CHUNK_SIZE as f32 * VOXEL_SIZE_M;
    let columns = (
        (size_m.0 / chunk_m).floor() as i32,
        (size_m.1 / chunk_m).floor() as i32,
    );
    let column_top: Vec<u16> = (0..columns.0 * columns.1)
        .into_par_iter()
        .map(|c| {
            let (cx, cz) = (c % columns.0, c / columns.0);
            let (x0, z0) = (cx as f32 * chunk_m, cz as f32 * chunk_m);
            // Nodes whose bilinear support touches the footprint.
            let i0 = (x0 / data.cell_m - 0.5).floor() as i64;
            let i1 = ((x0 + chunk_m) / data.cell_m - 0.5).floor() as i64 + 1;
            let j0 = (z0 / data.cell_m - 0.5).floor() as i64;
            let j1 = ((z0 + chunk_m) / data.cell_m - 0.5).floor() as i64 + 1;
            let mut m = f32::MIN;
            for j in j0..=j1 {
                for i in i0..=i1 {
                    m = m.max(top(i, j));
                }
            }
            (((m + COLUMN_TOP_MARGIN_M) / chunk_m).floor().max(0.0)) as u16
        })
        .collect();

    Ok(FarGpu {
        cells,
        maxes,
        levels,
        cell_m: data.cell_m,
        size_m,
        max_top_m,
        water_material: data.water_material,
        nodes: (w as u32, h as u32),
        column_top,
        columns,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(w: usize, h: usize, height: f32, water: f32) -> FarTerrainData {
        FarTerrainData {
            cells: (w, h),
            cell_m: 4.0,
            height_m: vec![height; w * h],
            water_level_m: vec![water; w * h],
            surface_material: vec![3; w * h],
            ground_material: Vec::new(),
            water_material: 7,
            canopy_height_m: Vec::new(),
        }
    }

    #[test]
    fn mip_chain_dimensions_and_maxima() {
        let mut d = flat(16, 16, 10.0, f32::NAN);
        d.height_m[5 * 16 + 9] = 50.0;
        let g = build(&d).expect("build");
        assert_eq!(g.levels[0].width, 17);
        assert_eq!(g.levels[1].width, 9);
        assert_eq!(g.levels[2].width, 5);
        assert_eq!(g.levels.len(), 6); // 17, 9, 5, 3, 2, 1
        // Every level's maximum covers the spike; the coarse cells around it say 50.
        for l in &g.levels {
            let slice = &g.maxes[l.offset as usize..(l.offset + l.width * l.height) as usize];
            assert_eq!(slice.iter().fold(f32::MIN, |a, &b| a.max(b)), 50.0);
        }
        assert_eq!(g.max_top_m, 50.0);
        // Dual cells of the spike node (9, 5) are k = 9..=10, 5..=6.
        for (ki, kj) in [(9, 5), (10, 5), (9, 6), (10, 6)] {
            assert_eq!(g.maxes[kj * 17 + ki], 50.0);
        }
        assert_eq!(g.maxes[0], 10.0);
        // Conservative: a level-1 cell is at least the max of its four children.
        let l1 = g.levels[1];
        for j in 0..l1.height as usize {
            for i in 0..l1.width as usize {
                let mut m = f32::MIN;
                for (di, dj) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let (ci, cj) = (2 * i + di, 2 * j + dj);
                    if ci < 17 && cj < 17 {
                        m = m.max(g.maxes[cj * 17 + ci]);
                    }
                }
                assert_eq!(g.maxes[l1.offset as usize + j * l1.width as usize + i], m);
            }
        }
    }

    #[test]
    fn water_is_extended_one_cell_into_dry_ground() {
        let mut d = flat(8, 8, 10.0, f32::NAN);
        d.water_level_m[3 * 8 + 3] = 20.0;
        let g = build(&d).expect("build");
        assert_eq!(g.cells[3 * 8 + 3][1], 20.0);
        assert_eq!(g.cells[3 * 8 + 4][1], 20.0);
        assert_eq!(g.cells[4 * 8 + 4][1], 20.0);
        assert!(g.cells[3 * 8 + 6][1] < -1000.0);
        assert_eq!(g.cells[0][2], 3.0);
    }

    #[test]
    fn column_table_covers_terrain_and_water_and_clamps() {
        let d = flat(1024, 1024, 40.0, f32::NAN);
        let g = build(&d).expect("build");
        assert_eq!(g.columns, (1280, 1280));
        // 40 m + 4 m margin = 44 m = chunk 13.
        assert_eq!(g.column_top_chunk(100, 100), 13);
        assert_eq!(g.column_top_chunk(-5, 100), 13);
        assert_eq!(g.column_top_chunk(5000, 5000), 13);
        let wet = flat(64, 64, 10.0, 80.0);
        let g = build(&wet).expect("build");
        assert_eq!(g.column_top_chunk(3, 3), 26);
    }

    #[test]
    fn canopy_is_packed_and_bounds_the_tops() {
        let mut d = flat(1024, 1024, 40.0, f32::NAN);
        d.canopy_height_m = vec![0.0; 1024 * 1024];
        d.canopy_height_m[5 * 1024 + 9] = 12.0;
        let g = build(&d).expect("build");
        assert_eq!(g.cells[5 * 1024 + 9][3], 52.0);
        assert_eq!(g.cells[5 * 1024 + 9][0], 40.0);
        assert_eq!(g.cells[0][3], 40.0);
        assert_eq!(g.max_top_m, 52.0);
        assert_eq!(g.maxes[6 * 1025 + 10], 52.0);
        // Node (9, 5) is at (38 m, 22 m) = column (11, 6): 52 m + 4 m margin = chunk 17 (3.2 m).
        assert_eq!(g.column_top_chunk(11, 6), 17);
        assert_eq!(g.column_top_chunk(100, 100), 13);
    }

    #[test]
    fn shoreline_cells_have_no_canopy() {
        let mut d = flat(8, 8, 10.0, f32::NAN);
        d.canopy_height_m = vec![5.0; 64];
        d.water_level_m[3 * 8 + 3] = 20.0;
        let g = build(&d).expect("build");
        assert_eq!(g.cells[3 * 8 + 3][3], 10.0);
        assert_eq!(g.cells[3 * 8 + 4][3], 10.0); // shoreline extension
        assert_eq!(g.cells[4 * 8 + 4][3], 10.0);
        assert_eq!(g.cells[3 * 8 + 6][3], 15.0); // dry, away from water
    }

    #[test]
    fn empty_canopy_is_bare_ground() {
        let g = build(&flat(8, 8, 10.0, f32::NAN)).expect("build");
        assert!(g.cells.iter().all(|c| c[3] == 10.0));
    }

    #[test]
    fn rejects_mismatched_canopy() {
        let mut d = flat(8, 8, 10.0, f32::NAN);
        d.canopy_height_m = vec![1.0; 3];
        assert!(build(&d).is_err());
    }

    #[test]
    fn rejects_inconsistent_maps() {
        let mut d = flat(8, 8, 10.0, f32::NAN);
        d.surface_material.pop();
        assert!(build(&d).is_err());
        assert!(build(&flat(1, 8, 1.0, 0.0)).is_err());
    }
}
