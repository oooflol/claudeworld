//! Stage 4: static climate used for biomes and runoff.
//!
//! Temperature falls linearly across the world from south to north and with elevation (lapse
//! rate). Precipitation is a one-dimensional moisture budget swept along the prevailing wind: a
//! parcel picks up moisture over the sea, loses the excess over its (temperature dependent)
//! saturation value when forced uphill, and drizzles a little everywhere. The lee of a range
//! therefore ends up dry (rain shadow).

use crate::config::WorldConfig;
use crate::data::ClimateData;
use crate::grid::Grid;
use crate::noise::{Fractal, simplex, stream};
use rayon::prelude::*;

/// Annual mean temperature (K) and precipitation (mm/yr) maps.
pub struct Climate {
    /// Annual mean air temperature at the surface.
    pub temperature_k: Grid<f32>,
    /// Annual precipitation.
    pub precipitation_mm: Grid<f32>,
}

/// Computes the climate for a terrain (`height` in absolute metres).
pub fn compute(cfg: &WorldConfig, c: &ClimateData, height: &Grid<f32>) -> Climate {
    let (w, h) = (height.w, height.h);
    let sea = cfg.sea_level_m;

    let seed = cfg.seed;
    let t_noise = simplex(
        seed,
        stream::PRECIP_TEXTURE,
        c.noise_frequency_per_m,
        Fractal::Fbm,
        3,
    );
    let p_noise = simplex(
        seed,
        stream::PRECIP_TEXTURE + 100,
        c.noise_frequency_per_m * 1.6,
        Fractal::Fbm,
        3,
    );
    let cell = cfg.plan_cell_m;

    let mut temp = vec![0.0f32; w * h];
    temp.par_chunks_mut(w).enumerate().for_each(|(j, row)| {
        let t = (j as f32 + 0.5) / h as f32;
        let sea_level_t = c.sea_level_temperature_north_k
            + (c.sea_level_temperature_south_k - c.sea_level_temperature_north_k) * t;
        for (i, out) in row.iter_mut().enumerate() {
            let elev = (height.data[j * w + i] - sea).max(0.0);
            let texture = c.temperature_noise_k
                * t_noise.get_noise_2d((i as f32 + 0.5) * cell, (j as f32 + 0.5) * cell);
            *out = sea_level_t + texture - c.lapse_rate_k_per_m * elev;
        }
    });

    let theta = c.wind_angle_deg.to_radians();
    let shift_cells = theta.tan();
    let step_km = cell / theta.cos() / 1000.0;
    let evap = 1.0 - (-c.evaporation_per_km * step_km).exp();
    let sea_moisture = |t: f32| {
        c.ocean_moisture_mm * (c.saturation_gain_per_k * (t - c.reference_temperature_k)).exp()
    };

    let mut precip = vec![0.0f32; w * h];
    let mut q: Vec<f32> = (0..h).map(|j| sea_moisture(temp[j * w])).collect();
    let mut next = vec![0.0f32; h];
    for i in 0..w {
        #[allow(clippy::needless_range_loop)]
        for j in 0..h {
            // Semi-Lagrangian upwind lookup one cell back along the wind.
            let src = (j as f32 - shift_cells).clamp(0.0, h as f32 - 1.0);
            let j0 = src.floor() as usize;
            let j1 = (j0 + 1).min(h - 1);
            let f = src - j0 as f32;
            let q_in = q[j0] * (1.0 - f) + q[j1] * f;
            let idx = j * w + i;
            if height.data[idx] < sea {
                next[j] = q_in + (sea_moisture(temp[idx]) - q_in) * evap;
            } else {
                let h_up = if i == 0 {
                    height.data[idx]
                } else {
                    let a = height.data[j0 * w + i - 1];
                    let b = height.data[j1 * w + i - 1];
                    a * (1.0 - f) + b * f
                };
                let lift = (height.data[idx] - h_up).max(0.0);
                let orographic = q_in * (1.0 - (-c.orographic_loss_per_m * lift).exp());
                let remaining = q_in - orographic;
                let drizzle = remaining * c.drizzle_per_km * step_km;
                next[j] = remaining - drizzle;
                precip[idx] = (orographic + drizzle) / step_km;
            }
        }
        std::mem::swap(&mut q, &mut next);
    }
    precip.par_chunks_mut(w).enumerate().for_each(|(j, row)| {
        for (i, p) in row.iter_mut().enumerate() {
            let texture = p_noise.get_noise_2d((i as f32 + 0.5) * cell, (j as f32 + 0.5) * cell);
            *p *= (1.0 + c.precipitation_noise_fraction * texture).max(0.1);
        }
    });
    Climate {
        temperature_k: Grid::from_vec(w, h, temp),
        precipitation_mm: Grid::from_vec(w, h, precip),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::WorldgenData;
    use cw_data::MaterialRegistry;

    fn climate_data() -> ClimateData {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        WorldgenData::load_bundled(&reg)
            .expect("data")
            .terrain
            .climate
    }

    #[test]
    fn mountain_casts_a_rain_shadow() {
        let c = ClimateData {
            wind_angle_deg: 0.0,
            ..climate_data()
        };
        let cfg = WorldConfig {
            size_m: (1024.0, 256.0),
            ..WorldConfig::default()
        };
        let (w, h) = cfg.cells();
        let mut height = Grid::new(w, h, cfg.sea_level_m + 10.0);
        for j in 0..h {
            for i in 0..w {
                // Sea at the western edge, a ridge at x = 60 %.
                let x = i as f32 / w as f32;
                let ridge = 250.0 * (-((x - 0.6) / 0.06).powi(2)).exp();
                height.data[j * w + i] = if x < 0.1 {
                    cfg.sea_level_m - 20.0
                } else {
                    cfg.sea_level_m + 10.0 + ridge
                };
            }
        }
        let climate = compute(&cfg, &c, &height);
        let row = h / 2;
        let at = |frac: f32| climate.precipitation_mm.at((frac * w as f32) as usize, row);
        assert!(
            at(0.45) > at(0.85) * 1.3,
            "windward {} vs lee {}",
            at(0.45),
            at(0.85)
        );
        assert!(climate.temperature_k.at(w / 2, 0) < climate.temperature_k.at(w / 2, h - 1));
        assert!(
            climate
                .precipitation_mm
                .data
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0)
        );
    }
}
