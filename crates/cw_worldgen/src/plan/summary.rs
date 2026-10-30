//! Human-readable statistics of a plan.

use super::{FLAG_CHANNEL, FLAG_LAKE, FLAG_OCEAN, FLAG_RIVER, WorldPlan};
use std::fmt;

/// Headline numbers of a plan, see [`WorldPlan::summary`].
#[derive(Clone, Debug, PartialEq)]
pub struct PlanSummary {
    /// Share of the world below sea level, percent.
    pub ocean_percent: f32,
    /// Share of the world above sea level, percent.
    pub land_percent: f32,
    /// Total length of river channels in kilometres.
    pub river_length_km: f32,
    /// Surface area of river water in square kilometres.
    pub river_area_km2: f32,
    /// Number of lakes (connected lake regions).
    pub lake_count: usize,
    /// Total lake surface area in square kilometres.
    pub lake_area_km2: f32,
    /// Lowest terrain point in metres.
    pub min_height_m: f32,
    /// Highest terrain point in metres.
    pub max_height_m: f32,
    /// Mean land elevation above sea level in metres.
    pub mean_land_elevation_m: f32,
    /// Mean annual precipitation over land in mm/yr.
    pub mean_land_precipitation_mm: f32,
    /// Share of land per biome, percent (name, percent).
    pub biome_percent: Vec<(String, f32)>,
    /// Share of the world per rock province, percent (name, percent).
    pub province_percent: Vec<(String, f32)>,
}

impl WorldPlan {
    /// Computes headline statistics.
    pub fn summary(&self) -> PlanSummary {
        let (w, h) = self.cells();
        let n = (w * h) as f32;
        let cell = self.config.plan_cell_m;
        let cell_km2 = cell * cell * 1e-6;
        let sea = self.config.sea_level_m;
        let mut ocean = 0usize;
        let mut lake_cells = 0usize;
        let mut river_cells = 0usize;
        let mut river_len_m = 0.0f32;
        let mut min_h = f32::MAX;
        let mut max_h = f32::MIN;
        let mut land_elev = 0.0f64;
        let mut land_precip = 0.0f64;
        let mut land = 0usize;
        let mut biome_cells = vec![0usize; self.biome_names.len()];
        let mut province_cells = vec![0usize; self.province_names.len()];
        for c in 0..w * h {
            let f = self.flags.data[c];
            let hv = self.height.data[c];
            min_h = min_h.min(hv);
            max_h = max_h.max(hv);
            if f & FLAG_OCEAN != 0 {
                ocean += 1;
            } else {
                land += 1;
                land_elev += f64::from(hv - sea);
                land_precip += f64::from(self.precipitation.data[c]);
                if let Some(b) = biome_cells.get_mut(usize::from(self.biome.data[c])) {
                    *b += 1;
                }
            }
            if let Some(p) = province_cells.get_mut(usize::from(self.rock.data[c])) {
                *p += 1;
            }
            if f & FLAG_LAKE != 0 {
                lake_cells += 1;
            }
            if f & FLAG_RIVER != 0 {
                river_cells += 1;
            }
            if f & FLAG_CHANNEL != 0 {
                let r = self.flow_to.data[c] as usize;
                let (di, dj) = ((r % w).abs_diff(c % w), (r / w).abs_diff(c / w));
                river_len_m += cell
                    * if di != 0 && dj != 0 {
                        std::f32::consts::SQRT_2
                    } else {
                        1.0
                    };
            }
        }
        let pct = |v: usize, total: f32| 100.0 * v as f32 / total.max(1.0);
        PlanSummary {
            ocean_percent: pct(ocean, n),
            land_percent: pct(land, n),
            river_length_km: river_len_m / 1000.0,
            river_area_km2: river_cells as f32 * cell_km2,
            lake_count: self.count_lakes(),
            lake_area_km2: lake_cells as f32 * cell_km2,
            min_height_m: min_h,
            max_height_m: max_h,
            mean_land_elevation_m: (land_elev / land.max(1) as f64) as f32,
            mean_land_precipitation_mm: (land_precip / land.max(1) as f64) as f32,
            biome_percent: self
                .biome_names
                .iter()
                .zip(&biome_cells)
                .map(|(name, &c)| (name.clone(), pct(c, land as f32)))
                .collect(),
            province_percent: self
                .province_names
                .iter()
                .zip(&province_cells)
                .map(|(name, &c)| (name.clone(), pct(c, n)))
                .collect(),
        }
    }

    /// Number of connected lake regions (4-connectivity).
    fn count_lakes(&self) -> usize {
        let (w, h) = self.cells();
        let mut seen = vec![false; w * h];
        let mut count = 0;
        let mut stack = Vec::new();
        for start in 0..w * h {
            if seen[start] || self.flags.data[start] & FLAG_LAKE == 0 {
                continue;
            }
            count += 1;
            seen[start] = true;
            stack.push(start);
            while let Some(c) = stack.pop() {
                let (i, j) = (c % w, c / w);
                let mut visit = |m: usize| {
                    if !seen[m] && self.flags.data[m] & FLAG_LAKE != 0 {
                        seen[m] = true;
                        stack.push(m);
                    }
                };
                if i > 0 {
                    visit(c - 1);
                }
                if i + 1 < w {
                    visit(c + 1);
                }
                if j > 0 {
                    visit(c - w);
                }
                if j + 1 < h {
                    visit(c + w);
                }
            }
        }
        count
    }
}

impl fmt::Display for PlanSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "ocean {:.1} %, land {:.1} %",
            self.ocean_percent, self.land_percent
        )?;
        writeln!(
            f,
            "terrain {:.0} m .. {:.0} m, mean land elevation {:.0} m above sea, mean land precipitation {:.0} mm/yr",
            self.min_height_m,
            self.max_height_m,
            self.mean_land_elevation_m,
            self.mean_land_precipitation_mm
        )?;
        writeln!(
            f,
            "rivers: {:.1} km of channel, {:.3} km2 of water; lakes: {} covering {:.3} km2",
            self.river_length_km, self.river_area_km2, self.lake_count, self.lake_area_km2
        )?;
        write!(f, "biomes (% of land):")?;
        for (name, p) in &self.biome_percent {
            write!(f, " {name} {p:.1};")?;
        }
        write!(f, "\nrock provinces (% of world):")?;
        for (name, p) in &self.province_percent {
            write!(f, " {name} {p:.1};")?;
        }
        Ok(())
    }
}
