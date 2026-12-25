//! The seam between the loaded voxel terrain and the far clipmap, as the vertex shaders see it.
//!
//! One storage buffer (`seam` in `smooth_terrain.wgsl`) holds
//!
//! * per far surface set, the final ring 0 vertex heights of the clipmap ([`FarHeightGrid`]):
//!   a header `(origin x, origin z, step, n)` then `n * n` heights, [`FAR_GRID_WORDS`] words per
//!   set; `n = 0` until a clipmap is uploaded;
//! * then the [`SeamField`]: a header `(first column x, first column z, columns per side, valid)`
//!   and per chunk column of a [`FIELD_COLS`] squared window around the streaming centre the
//!   signed horizontal distance (m) from the column centre to the edge of the loaded area:
//!   positive inside, negative outside, clamped to [`FIELD_CLAMP_M`].
//!
//! `vs_main` morphs the outer ring of the voxel terrain towards the far heights and `vs_far`
//! sinks and dissolves the far terrain over the loaded area, both driven by that distance.

use crate::far_mesh::{RING_EXTENTS_M, RING_STEPS_M};
use crate::far_relief::FarHeightGrid;
use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};

/// Ring 0 vertices per side (`2 * extent / step + 1`).
pub const FAR_GRID_N: usize = (2.0 * RING_EXTENTS_M[0] / RING_STEPS_M[0]) as usize + 1;
/// Words of one far height set: header plus heights.
pub const FAR_GRID_WORDS: usize = 4 + FAR_GRID_N * FAR_GRID_N;
/// Chunk columns per side of the distance field window (614 m: a loaded radius up to about
/// 280 m fits).
pub const FIELD_COLS: usize = 192;
/// Distances beyond this many metres from the edge are stored as this value.
pub const FIELD_CLAMP_M: f32 = 32.0;
/// Chunk edge in metres.
const COLUMN_M: f32 = CHUNK_SIZE as f32 * VOXEL_SIZE_M;

/// Word offset of the far height set `set`.
pub fn far_grid_offset(set: usize) -> usize {
    set * FAR_GRID_WORDS
}

/// Word offset of the seam field (after `sets` far height sets).
pub fn field_offset(sets: usize) -> usize {
    sets * FAR_GRID_WORDS
}

/// Total words of the buffer for `sets` far height sets.
pub fn buffer_words(sets: usize) -> usize {
    field_offset(sets) + 4 + FIELD_COLS * FIELD_COLS
}

/// The GPU words of one far height set (header and heights; a grid of another size than
/// [`FAR_GRID_N`] is marked empty).
pub fn far_grid_words(grid: &FarHeightGrid) -> Vec<f32> {
    let mut out = vec![0.0f32; FAR_GRID_WORDS];
    if grid.n == FAR_GRID_N && grid.height_m.len() == FAR_GRID_N * FAR_GRID_N {
        out[..4].copy_from_slice(&[grid.origin_m.0, grid.origin_m.1, grid.step_m, grid.n as f32]);
        out[4..].copy_from_slice(&grid.height_m);
    }
    out
}

/// Signed distance to the edge of the loaded area per chunk column of a square window.
#[derive(Clone, Debug, PartialEq)]
pub struct SeamField {
    /// Chunk column `(x, z)` of the first entry.
    pub origin: (i32, i32),
    /// Row-major (`x` fastest) distances in metres, [`FIELD_COLS`] squared.
    pub dist_m: Vec<f32>,
}

impl SeamField {
    /// The field of the window of [`FIELD_COLS`] squared columns centred on column `centre`,
    /// `loaded(x, z)` telling whether a column holds loaded chunks (columns outside the window
    /// count as not loaded). Two chamfer sweeps per side (3.2 m straight, 4.5 m diagonal steps).
    pub fn build(centre: (i32, i32), loaded: impl Fn(i32, i32) -> bool) -> Self {
        let n = FIELD_COLS;
        let half = (n / 2) as i32;
        let origin = (centre.0 - half, centre.1 - half);
        let inside: Vec<bool> = (0..n * n)
            .map(|k| loaded(origin.0 + (k % n) as i32, origin.1 + (k / n) as i32))
            .collect();
        // Distance from every loaded column to the nearest unloaded one, and the other way round.
        let to_out = chamfer(&inside, true);
        let to_in = chamfer(&inside, false);
        let half_col = 0.5 * COLUMN_M;
        let dist_m = inside
            .iter()
            .enumerate()
            .map(|(k, &l)| {
                if l {
                    (to_out[k] - half_col).min(FIELD_CLAMP_M)
                } else {
                    -(to_in[k] - half_col).min(FIELD_CLAMP_M)
                }
            })
            .collect();
        Self { origin, dist_m }
    }

    /// Distance at chunk column `(x, z)`, `None` outside the window.
    pub fn at(&self, x: i32, z: i32) -> Option<f32> {
        let (i, j) = (x - self.origin.0, z - self.origin.1);
        let n = FIELD_COLS as i32;
        (i >= 0 && j >= 0 && i < n && j < n).then(|| self.dist_m[(j * n + i) as usize])
    }

    /// Smallest distance over the `size` squared columns starting at `(x, z)`; columns outside
    /// the window are ignored ([`FIELD_CLAMP_M`] if none is inside).
    pub fn min_over(&self, x: i32, z: i32, size: i32) -> f32 {
        let mut best = FIELD_CLAMP_M;
        for dz in 0..size {
            for dx in 0..size {
                if let Some(d) = self.at(x + dx, z + dz) {
                    best = best.min(d);
                }
            }
        }
        best
    }

    /// The GPU words: header then distances.
    pub fn words(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(4 + self.dist_m.len());
        out.extend_from_slice(&[
            self.origin.0 as f32,
            self.origin.1 as f32,
            FIELD_COLS as f32,
            1.0,
        ]);
        out.extend_from_slice(&self.dist_m);
        out
    }
}

/// Chamfer distance (m) from every cell whose `inside` equals `from` to the nearest cell where
/// it does not; cells beyond the window border count as not `from` when `from` is true (the
/// window edge is the edge of the loaded area), and as unreachable otherwise.
fn chamfer(inside: &[bool], from: bool) -> Vec<f32> {
    let n = FIELD_COLS;
    let far = 4.0 * FIELD_CLAMP_M + 2.0 * COLUMN_M;
    let (straight, diagonal) = (COLUMN_M, COLUMN_M * std::f32::consts::SQRT_2);
    let mut d: Vec<f32> = inside
        .iter()
        .map(|&v| if v == from { far } else { 0.0 })
        .collect();
    // A loaded column on the window border is one column from the (unloaded) outside.
    if from {
        for k in 0..n {
            for idx in [k, (n - 1) * n + k, k * n, k * n + n - 1] {
                d[idx] = d[idx].min(straight);
            }
        }
    }
    let relax = |d: &mut Vec<f32>, i: usize, j: usize, di: i64, dj: i64, step: f32| {
        let (ni, nj) = (i as i64 + di, j as i64 + dj);
        if ni < 0 || nj < 0 || ni >= n as i64 || nj >= n as i64 {
            return;
        }
        let cand = d[nj as usize * n + ni as usize] + step;
        let c = &mut d[j * n + i];
        if cand < *c {
            *c = cand;
        }
    };
    for j in 0..n {
        for i in 0..n {
            relax(&mut d, i, j, -1, 0, straight);
            relax(&mut d, i, j, -1, -1, diagonal);
            relax(&mut d, i, j, 0, -1, straight);
            relax(&mut d, i, j, 1, -1, diagonal);
        }
    }
    for j in (0..n).rev() {
        for i in (0..n).rev() {
            relax(&mut d, i, j, 1, 0, straight);
            relax(&mut d, i, j, 1, 1, diagonal);
            relax(&mut d, i, j, 0, 1, straight);
            relax(&mut d, i, j, -1, 1, diagonal);
        }
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A disc of loaded columns of `r` columns around `(500, 500)`.
    fn disc(r: i32) -> impl Fn(i32, i32) -> bool {
        move |x, z| (x - 500).pow(2) + (z - 500).pow(2) <= r * r
    }

    #[test]
    fn the_field_is_signed_zero_at_the_edge_and_clamped_inside() {
        let f = SeamField::build((500, 500), disc(40));
        // Centre: far inside (clamped).
        assert_eq!(f.at(500, 500), Some(FIELD_CLAMP_M));
        // Outermost loaded column on the x axis and its unloaded neighbour straddle zero.
        let (a, b) = (f.at(540, 500).unwrap_or(0.0), f.at(541, 500).unwrap_or(0.0));
        assert!(
            (a - 1.6).abs() < 1.0e-4 && (b + 1.6).abs() < 1.0e-4,
            "{a} {b}"
        );
        // Ten columns in: about 32 m minus the half column, up to the clamp.
        let d = f.at(530, 500).unwrap_or(0.0);
        assert!(d > 29.0 && d <= FIELD_CLAMP_M, "{d}");
        // Monotone towards the edge along the axis.
        let row: Vec<f32> = (520..=545).filter_map(|x| f.at(x, 500)).collect();
        assert!(row.windows(2).all(|w| w[1] <= w[0]), "{row:?}");
        assert!(f.at(500 + 96, 500).is_none() && f.at(500 - 96, 500).is_some());
    }

    #[test]
    fn region_minimum_and_words_layout() {
        let f = SeamField::build((500, 500), disc(40));
        assert_eq!(f.min_over(496, 496, 4), FIELD_CLAMP_M);
        assert!(f.min_over(538, 498, 4) < 0.0);
        let w = f.words();
        assert_eq!(w.len(), 4 + FIELD_COLS * FIELD_COLS);
        assert_eq!(&w[..4], &[404.0, 404.0, FIELD_COLS as f32, 1.0]);
        assert_eq!(buffer_words(2), 2 * FAR_GRID_WORDS + w.len());
    }

    #[test]
    fn a_loaded_area_reaching_the_window_border_ends_there() {
        let f = SeamField::build((0, 0), |_, _| true);
        let border = f.at(-96, 0).unwrap_or(0.0);
        assert!((border - 1.6).abs() < 1.0e-4, "{border}");
    }

    #[test]
    fn the_shader_constants_match_the_buffer_layout() {
        let wgsl = include_str!("../assets/shaders/smooth_terrain.wgsl");
        let sets = crate::far_surface::SURFACE_SETS;
        for line in [
            format!("const FAR_GRID_WORDS: u32 = {FAR_GRID_WORDS}u;"),
            format!("const SEAM_FIELD_BASE: u32 = {}u;", field_offset(sets)),
            format!("const SEAM_CLAMP_M: f32 = {FIELD_CLAMP_M:.1};"),
        ] {
            assert!(wgsl.contains(&line), "smooth_terrain.wgsl lacks `{line}`");
        }
    }

    #[test]
    fn far_grid_words_hold_the_header_and_reject_other_sizes() {
        assert_eq!(FAR_GRID_N, 193);
        let g = FarHeightGrid {
            origin_m: (8.0, 16.0),
            step_m: 4.0,
            n: FAR_GRID_N,
            height_m: vec![3.0; FAR_GRID_N * FAR_GRID_N],
        };
        let w = far_grid_words(&g);
        assert_eq!(&w[..5], &[8.0, 16.0, 4.0, FAR_GRID_N as f32, 3.0]);
        let small = FarHeightGrid {
            n: 2,
            height_m: vec![0.0; 4],
            ..g
        };
        assert!(far_grid_words(&small).iter().all(|&v| v == 0.0));
    }
}
