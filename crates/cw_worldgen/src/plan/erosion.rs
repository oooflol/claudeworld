//! Stage 2: pre-aging erosion on the plan grid (PLAN section 10.1).
//!
//! Each step: uplift, priority-flood routing, drainage accumulation weighted by precipitation,
//! an implicit stream-power incision `dh/dt = -K A^m S` (Braun & Willett 2013; unconditionally
//! stable, processed receivers-first), sediment routing with deposition where the transport
//! capacity drops (valley floors, lake inlets, coastal plains), and hillslope diffusion with a
//! thermal talus cap.
//!
//! Ocean cells and the border are fixed base-level sinks: sediment reaching them leaves the
//! model and is reported as exported. Everything is sequential or per-cell independent, so the
//! result is bit-identical for any thread count.
//!
//! Conservation: per step `eroded = deposited + exported`, and over a run the change in total
//! terrain volume equals the uplift minus everything exported (see the tests).

use super::flow;
use crate::data::ErosionData;
use rayon::prelude::*;

/// Volumes (m^3) accumulated over a run.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ErosionStats {
    /// Rock uplift added.
    pub uplift_m3: f64,
    /// Material detached by rivers.
    pub eroded_m3: f64,
    /// Material deposited again by rivers (valley fill, lake inlets, plains).
    pub deposited_m3: f64,
    /// Sediment carried into the sea (or off the border) by rivers.
    pub exported_fluvial_m3: f64,
    /// Material that crept across the shoreline by hillslope processes.
    pub exported_hillslope_m3: f64,
}

impl ErosionStats {
    /// All material that left the model.
    pub fn exported_m3(&self) -> f64 {
        self.exported_fluvial_m3 + self.exported_hillslope_m3
    }
}

/// Depression depth below which a cell counts as part of the filled surface, not a lake.
const LAKE_EPS_M: f32 = 1e-3;

/// Grid and physical context of an erosion run.
pub struct ErosionGrid<'a> {
    /// Width in cells.
    pub w: usize,
    /// Height in cells.
    pub hgt: usize,
    /// Cell edge in metres.
    pub cell_m: f32,
    /// Sea level in metres; cells below are fixed sinks.
    pub sea_level_m: f32,
    /// Uplift rate per cell (m/year).
    pub uplift_m_per_year: &'a [f32],
    /// Relative precipitation per cell (1 = average); weights the drainage area.
    pub rain_weight: &'a [f32],
    /// Fraction of through-flowing sediment that settles in each lake cell.
    pub lake_trap_fraction: f32,
}

/// Runs the configured number of erosion steps over `h` (metres) and `sed` (alluvium thickness,
/// metres), modifying both in place.
pub fn age(h: &mut [f32], sed: &mut [f32], g: &ErosionGrid<'_>, p: &ErosionData) -> ErosionStats {
    let mut stats = ErosionStats::default();
    for _ in 0..p.steps {
        step(h, sed, g, p, &mut stats);
    }
    stats
}

/// Marks sinks: ocean cells and the border.
pub fn sinks(h: &[f32], w: usize, hgt: usize, sea_level_m: f32) -> Vec<bool> {
    (0..w * hgt)
        .map(|c| {
            let (i, j) = (c % w, c / w);
            h[c] < sea_level_m || i == 0 || j == 0 || i + 1 == w || j + 1 == hgt
        })
        .collect()
}

fn step(
    h: &mut [f32],
    sed: &mut [f32],
    g: &ErosionGrid<'_>,
    p: &ErosionData,
    stats: &mut ErosionStats,
) {
    let (w, hgt) = (g.w, g.hgt);
    let n = w * hgt;
    let area = g.cell_m * g.cell_m;
    let dt = p.dt_years;
    let sink = sinks(h, w, hgt, g.sea_level_m);

    // 1. Uplift.
    let mut uplift_m3 = 0.0f64;
    for c in 0..n {
        if !sink[c] {
            let du = g.uplift_m_per_year[c] * dt;
            h[c] += du;
            uplift_m3 += f64::from(du) * f64::from(area);
        }
    }
    stats.uplift_m3 += uplift_m3;

    // 2. Routing and drainage area.
    let routing = flow::route(h, w, hgt, &sink);
    let weighted_area: Vec<f32> = g.rain_weight.iter().map(|r| r * area).collect();
    let acc = flow::accumulate(&routing, &weighted_area);
    let filled = &routing.filled;
    let is_lake = |c: usize| filled[c] - h[c] > LAKE_EPS_M;

    // 3. Implicit stream-power incision, receivers first.
    let mut hn = h.to_vec();
    let mut eroded = vec![0.0f32; n];
    let mut run_len = vec![g.cell_m; n];
    for &cu in &routing.order {
        let c = cu as usize;
        let rc = routing.receiver[c] as usize;
        if sink[c] || rc == c {
            continue;
        }
        let (di, dj) = (
            (rc % w) as i64 - (c % w) as i64,
            (rc / w) as i64 - (c / w) as i64,
        );
        let len = g.cell_m
            * if di != 0 && dj != 0 {
                std::f32::consts::SQRT_2
            } else {
                1.0
            };
        run_len[c] = len;
        if is_lake(c) {
            continue;
        }
        let hr = if is_lake(rc) { filled[rc] } else { hn[rc] };
        let f = p.stream_power_k_per_year * dt * acc[c].powf(p.area_exponent) / len;
        hn[c] = (h[c] + f * hr) / (1.0 + f);
        eroded[c] = h[c] - hn[c];
    }

    // 4. Sediment routing, donors first. `carry` holds the volume arriving from upstream.
    let mut carry = vec![0.0f32; n];
    let cap_k = p.transport_capacity_ratio * p.stream_power_k_per_year * dt;
    for &cu in routing.order.iter().rev() {
        let c = cu as usize;
        if sink[c] {
            stats.exported_fluvial_m3 += f64::from(carry[c]);
            continue;
        }
        let rc = routing.receiver[c] as usize;
        let produced = eroded[c] * area;
        stats.eroded_m3 += f64::from(produced);
        let load = carry[c] + produced;
        let deposit = if is_lake(c) {
            let room = (filled[c] - hn[c]).max(0.0) * area;
            (g.lake_trap_fraction * load).min(room)
        } else {
            // Capacity follows the slope the water had before it incised: the implicit solver
            // lowers a strongly coupled cell almost to its receiver, which would leave no slope.
            let hr = if is_lake(rc) { filled[rc] } else { h[rc] };
            let slope = ((h[c] - hr) / run_len[c]).max(0.0);
            // Equilibrium sediment flux is the local incision rate times the upstream area.
            let capacity = cap_k * acc[c].powf(p.area_exponent) * slope * acc[c];
            ((load - capacity).max(0.0) * p.deposition_fraction)
                .min(load)
                .min(p.max_deposit_m_per_step * area)
        };
        stats.deposited_m3 += f64::from(deposit);
        hn[c] += deposit / area;
        sed[c] = (sed[c] - eroded[c]).max(0.0) + deposit / area;
        carry[rc] += load - deposit;
    }
    h.copy_from_slice(&hn);

    // 5. Hillslope diffusion and talus creep.
    let kappa_total = p.hillslope_diffusivity_m2_per_year * dt / area;
    let substeps = p
        .hillslope_substeps
        .max((kappa_total / 0.2).ceil() as u32)
        .max(1);
    let kappa = kappa_total / substeps as f32;
    let talus_diff = p.talus_slope * g.cell_m;
    let mut tmp = vec![0.0f32; n];
    for _ in 0..substeps {
        let exported = hillslope_step(h, &mut tmp, &sink, w, kappa, talus_diff, p.talus_rate);
        stats.exported_hillslope_m3 += exported * f64::from(area);
        h.copy_from_slice(&tmp);
    }
}

/// One explicit Jacobi hillslope update (4-neighbourhood). Fluxes are antisymmetric between
/// neighbours, so the sum over land cells is conserved except for what crosses into sink cells.
/// Returns the height-equivalent total that left into sinks (multiply by cell area for m^3).
fn hillslope_step(
    h: &[f32],
    out: &mut [f32],
    sink: &[bool],
    w: usize,
    kappa: f32,
    talus_diff: f32,
    talus_rate: f32,
) -> f64 {
    let hgt = h.len() / w;
    let flux = |d: f32| kappa * d + talus_rate * d.signum() * (d.abs() - talus_diff).max(0.0);
    let exported: Vec<f64> = out
        .par_chunks_mut(w)
        .enumerate()
        .map(|(j, row)| {
            let mut row_exported = 0.0f64;
            for (i, o) in row.iter_mut().enumerate() {
                let c = j * w + i;
                if sink[c] {
                    *o = h[c];
                    continue;
                }
                let mut net = 0.0f32;
                let mut visit = |m: usize| {
                    let f = flux(h[m] - h[c]);
                    net += f;
                    if sink[m] {
                        row_exported -= f64::from(f);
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
                if j + 1 < hgt {
                    visit(c + w);
                }
                *o = h[c] + net;
            }
            row_exported
        })
        .collect();
    exported.iter().sum()
}

/// Rescales the elevation above `sea_level_m` of land so the highest cell reaches `peak_m`
/// above the sea. Preserves drainage structure.
pub fn rescale_peak(h: &mut [f32], sea_level_m: f32, peak_m: f32) {
    let top = h.iter().fold(sea_level_m, |a, &b| a.max(b));
    let scale = peak_m / (top - sea_level_m).max(1.0);
    for v in h.iter_mut() {
        if *v > sea_level_m {
            *v = sea_level_m + (*v - sea_level_m) * scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::WorldgenData;
    use cw_core::rng::Pcg32;
    use cw_data::MaterialRegistry;

    fn params() -> ErosionData {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        WorldgenData::load_bundled(&reg)
            .expect("data")
            .hydrology
            .erosion
    }

    /// A noisy dome surrounded by sea.
    fn dome(n: usize, seed: u64) -> Vec<f32> {
        let mut rng = Pcg32::from_seed(seed);
        let mut h = vec![0.0f32; n * n];
        for j in 0..n {
            for i in 0..n {
                let (x, z) = (i as f32 / n as f32 - 0.5, j as f32 / n as f32 - 0.5);
                let r = (x * x + z * z).sqrt();
                h[j * n + i] = 100.0 + 300.0 * (0.4 - r).max(-0.2) * 2.5 + rng.next_f32() * 20.0;
            }
        }
        h
    }

    fn run(n: usize, steps: u32) -> (Vec<f32>, Vec<f32>, ErosionStats, f64) {
        let mut p = params();
        p.steps = steps;
        let mut h = dome(n, 7);
        let sea = 100.0;
        let before: f64 = h.iter().map(|&v| f64::from(v)).sum();
        let uplift = vec![0.004f32; n * n];
        let rain = vec![1.0f32; n * n];
        let mut sed = vec![0.0f32; n * n];
        let g = ErosionGrid {
            w: n,
            hgt: n,
            cell_m: 4.0,
            sea_level_m: sea,
            uplift_m_per_year: &uplift,
            rain_weight: &rain,
            lake_trap_fraction: 0.35,
        };
        let stats = age(&mut h, &mut sed, &g, &p);
        let after: f64 = h.iter().map(|&v| f64::from(v)).sum();
        (h, sed, stats, (after - before) * 16.0)
    }

    #[test]
    fn erosion_conserves_volume() {
        let (_, sed, s, delta_volume) = run(96, 12);
        assert!(s.eroded_m3 > 0.0 && s.deposited_m3 > 0.0, "{s:?}");
        let fluvial_gap = s.eroded_m3 - s.deposited_m3 - s.exported_fluvial_m3;
        assert!(
            fluvial_gap.abs() < 1e-3 * s.eroded_m3,
            "eroded {} != deposited {} + exported {}",
            s.eroded_m3,
            s.deposited_m3,
            s.exported_fluvial_m3
        );
        let expected = s.uplift_m3 - s.exported_m3();
        assert!(
            (delta_volume - expected).abs() < 2e-3 * s.uplift_m3,
            "volume change {delta_volume} vs uplift - exported {expected}"
        );
        assert!(sed.iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    #[test]
    fn erosion_is_deterministic() {
        let a = run(64, 6);
        let b = run(64, 6);
        assert_eq!(a.0, b.0);
        assert_eq!(a.1, b.1);
    }

    #[test]
    fn erosion_carves_valleys() {
        let (h, _, _, _) = run(96, 20);
        assert!(h.iter().all(|v| v.is_finite()));
        let original = dome(96, 7);
        let lowered = h.iter().zip(&original).filter(|(a, b)| a < b).count();
        assert!(lowered > 100, "some cells must be incised");
    }
}
