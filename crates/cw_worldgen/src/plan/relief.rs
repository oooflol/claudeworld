//! Stage 1: base relief. Domain-warped fractal hills, ridged mountain ranges and a continental
//! mask that drops the finite world's edge into the sea.

use crate::config::WorldConfig;
use crate::data::ReliefData;
use crate::grid::Grid;
use crate::noise::{Fractal, simplex, smoothstep, stream};
use rayon::prelude::*;

/// Generates the initial terrain height (metres, absolute) for every plan cell.
pub fn generate(cfg: &WorldConfig, r: &ReliefData) -> Grid<f32> {
    let (w, h) = cfg.cells();
    let seed = cfg.seed;
    let warp_x = simplex(
        seed,
        stream::WARP_X,
        r.warp_frequency_per_m,
        Fractal::Fbm,
        2,
    );
    let warp_z = simplex(
        seed,
        stream::WARP_Z,
        r.warp_frequency_per_m,
        Fractal::Fbm,
        2,
    );
    let coast = simplex(
        seed,
        stream::COAST,
        r.coast_noise_frequency_per_m,
        Fractal::Fbm,
        4,
    );
    let hills = simplex(
        seed,
        stream::HILLS,
        r.hills_frequency_per_m,
        Fractal::Fbm,
        r.hills_octaves,
    );
    let mask = simplex(
        seed,
        stream::MOUNTAIN_MASK,
        r.mountain_mask_frequency_per_m,
        Fractal::Fbm,
        3,
    );
    let ridges = simplex(
        seed,
        stream::RIDGES,
        r.ridge_frequency_per_m,
        Fractal::Ridged,
        r.ridge_octaves,
    );

    let (sx, sz) = cfg.size_m;
    let cell = cfg.plan_cell_m;
    let mut data = vec![0.0f32; w * h];
    data.par_chunks_mut(w).enumerate().for_each(|(j, row)| {
        let z = (j as f32 + 0.5) * cell;
        for (i, out) in row.iter_mut().enumerate() {
            let x = (i as f32 + 0.5) * cell;
            let xw = x + r.warp_amplitude_m * warp_x.get_noise_2d(x, z);
            let zw = z + r.warp_amplitude_m * warp_z.get_noise_2d(x + 5000.0, z - 3000.0);

            // Superellipse distance to the edge: 1 in the middle, 0 at the border.
            let nx = (2.0 * x / sx - 1.0).abs();
            let nz = (2.0 * z / sz - 1.0).abs();
            let edge = 1.0 - (nx.powi(3) + nz.powi(3)).powf(1.0 / 3.0);
            let coastal = edge + r.coast_noise_amplitude * coast.get_noise_2d(x, z) - r.coast_inset;
            let land = smoothstep(-r.coast_width, r.coast_width, coastal);

            let base = -r.sea_floor_depth_m + (r.sea_floor_depth_m + r.lowland_height_m) * land;
            let hill = r.hills_amplitude_m * land * hills.get_noise_2d(xw, zw);
            let range = smoothstep(
                r.mountain_mask_threshold - r.mountain_mask_width,
                r.mountain_mask_threshold + r.mountain_mask_width,
                mask.get_noise_2d(xw, zw),
            ) * smoothstep(0.55, 1.0, land);
            let ridge = (ridges.get_noise_2d(xw, zw) * 0.5 + 0.5).clamp(0.0, 1.0);
            let elev = base + hill + range * r.mountain_height_m * ridge.powf(1.4);
            *out = cfg.sea_level_m + elev.max(-r.sea_floor_depth_m);
        }
    });
    Grid::from_vec(w, h, data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::WorldgenData;
    use cw_data::MaterialRegistry;

    #[test]
    fn edges_are_sea_and_interior_has_land() {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let data = WorldgenData::load_bundled(&reg).expect("data");
        let cfg = WorldConfig {
            size_m: (1024.0, 1024.0),
            ..WorldConfig::default()
        };
        let g = generate(&cfg, &data.terrain.relief);
        let (w, h) = (g.w, g.h);
        for i in 0..w {
            assert!(g.at(i, 0) < cfg.sea_level_m && g.at(i, h - 1) < cfg.sea_level_m);
        }
        for j in 0..h {
            assert!(g.at(0, j) < cfg.sea_level_m && g.at(w - 1, j) < cfg.sea_level_m);
        }
        let land = g.data.iter().filter(|&&v| v > cfg.sea_level_m).count();
        assert!(land > w * h / 5, "land fraction too small: {land}");
        assert!(g.data.iter().all(|v| v.is_finite()));
    }
}
