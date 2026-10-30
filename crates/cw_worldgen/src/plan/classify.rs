//! Stages 5 and 6: biome classification and rock provinces.

use crate::config::WorldConfig;
use crate::data::{BiomesData, GeologyData};
use crate::grid::Grid;
use crate::noise::{Fractal, cell_values, simplex, stream};
use rayon::prelude::*;

/// Slope (rise over run) of every cell from central differences.
pub fn slope_grid(height: &Grid<f32>, cell_m: f32) -> Grid<f32> {
    let (w, h) = (height.w, height.h);
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(j, row)| {
        for (i, o) in row.iter_mut().enumerate() {
            let (ii, jj) = (i as i64, j as i64);
            let dx =
                (height.at_clamped(ii + 1, jj) - height.at_clamped(ii - 1, jj)) / (2.0 * cell_m);
            let dz =
                (height.at_clamped(ii, jj + 1) - height.at_clamped(ii, jj - 1)) / (2.0 * cell_m);
            *o = (dx * dx + dz * dz).sqrt();
        }
    });
    Grid::from_vec(w, h, out)
}

/// Inputs of the biome classifier, all on the plan grid.
pub struct BiomeInputs<'a> {
    /// Terrain height (m, absolute).
    pub height: &'a Grid<f32>,
    /// Slope (rise/run).
    pub slope: &'a Grid<f32>,
    /// Drainage area (m^2).
    pub drainage_area_m2: &'a [f32],
    /// Annual mean temperature (K).
    pub temperature_k: &'a Grid<f32>,
    /// Annual precipitation (mm/yr).
    pub precipitation_mm: &'a Grid<f32>,
}

/// Assigns a biome index (position in the data table) to every cell.
pub fn biomes(cfg: &WorldConfig, data: &BiomesData, inp: &BiomeInputs<'_>) -> Grid<u8> {
    let (w, h) = (inp.height.w, inp.height.h);
    let fallback = data.biomes.len() - 1;
    let mut out = vec![0u8; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(j, row)| {
        for (i, o) in row.iter_mut().enumerate() {
            let c = j * w + i;
            let slope = inp.slope.data[c];
            let specific_area = inp.drainage_area_m2[c] / cfg.plan_cell_m;
            let wetness = (specific_area / slope.max(0.01)).max(1e-3).ln();
            let elev = inp.height.data[c] - cfg.sea_level_m;
            let t = inp.temperature_k.data[c];
            let p = inp.precipitation_mm.data[c];
            let pick = data
                .biomes
                .iter()
                .position(|b| b.conditions.matches(t, p, elev, slope, wetness))
                .unwrap_or(fallback);
            *o = pick as u8;
        }
    });
    Grid::from_vec(w, h, out)
}

/// Assigns a rock province index to every cell: weighted picks from a warped cellular noise.
pub fn provinces(cfg: &WorldConfig, data: &GeologyData) -> Grid<u8> {
    let (w, h) = cfg.cells();
    let cells = cell_values(cfg.seed, stream::PROVINCE, data.province_frequency_per_m);
    let wx = simplex(
        cfg.seed,
        stream::PROVINCE_WARP_X,
        data.province_warp_frequency_per_m,
        Fractal::Fbm,
        2,
    );
    let wz = simplex(
        cfg.seed,
        stream::PROVINCE_WARP_Z,
        data.province_warp_frequency_per_m,
        Fractal::Fbm,
        2,
    );
    let total: f32 = data.provinces.iter().map(|p| p.weight).sum();
    let mut cumulative = Vec::with_capacity(data.provinces.len());
    let mut acc = 0.0;
    for p in &data.provinces {
        acc += p.weight / total;
        cumulative.push(acc);
    }
    let mut out = vec![0u8; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(j, row)| {
        let z = (j as f32 + 0.5) * cfg.plan_cell_m;
        for (i, o) in row.iter_mut().enumerate() {
            let x = (i as f32 + 0.5) * cfg.plan_cell_m;
            let xs = x + data.province_warp_amplitude_m * wx.get_noise_2d(x, z);
            let zs = z + data.province_warp_amplitude_m * wz.get_noise_2d(x + 777.0, z - 555.0);
            let u = (cells.get_noise_2d(xs, zs) * 0.5 + 0.5).clamp(0.0, 0.999_999);
            let idx = cumulative
                .iter()
                .position(|&c| u < c)
                .unwrap_or(cumulative.len() - 1);
            *o = idx as u8;
        }
    });
    Grid::from_vec(w, h, out)
}
