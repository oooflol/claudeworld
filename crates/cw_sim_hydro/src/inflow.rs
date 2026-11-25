//! Boundary inflow: rivers of the plan that cross the border of the hydro window.
//!
//! The plan (worldgen) knows the bankfull discharge of every river and its drainage area. At
//! the window border that discharge is injected into the edge cells that hold the river. During
//! storms the base discharge is raised by the response of the catchment to the rain: the rational
//! method `Q = C i A` (ASCE 1992) smeared in time by the SCS triangular unit hydrograph
//! (NRCS National Engineering Handbook, part 630, chapter 16) whose lag comes from the time of
//! concentration of Kirpich (1940) for a flow path length from Hack's law (1957).

use cw_sim::units::HU_M3;
use std::collections::VecDeque;

/// Border of the window a river crosses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edge {
    /// Minimum x.
    West,
    /// Maximum x.
    East,
    /// Minimum z.
    North,
    /// Maximum z.
    South,
}

/// A river entering the window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RiverCrossing {
    /// The border it crosses.
    pub edge: Edge,
    /// Coordinate along the border in world metres (z for west / east, x for north / south).
    pub along_m: f64,
    /// Half the width of the channel at the border in metres.
    pub half_width_m: f64,
    /// Discharge of the plan in m^3/s.
    pub discharge_m3_s: f64,
    /// Water surface elevation at the crossing in metres (selects the wet edge cells).
    pub surface_m: f64,
    /// Drainage area upstream of the crossing in m^2.
    pub catchment_area_m2: f64,
}

/// Where the rivers are. Implemented over the world plan by the application (`cw_sim_hydro`
/// does not depend on worldgen).
pub trait InflowSource: Send + Sync {
    /// The rivers that flow into the rectangle `min_m .. max_m` (world metres, x east, z south)
    /// across its border.
    fn crossings(&self, min_m: (f64, f64), max_m: (f64, f64)) -> Vec<RiverCrossing>;
}

/// An [`InflowSource`] without rivers.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoInflow;

impl InflowSource for NoInflow {
    fn crossings(&self, _min_m: (f64, f64), _max_m: (f64, f64)) -> Vec<RiverCrossing> {
        Vec::new()
    }
}

/// Runoff coefficient `C` of the rational method for mixed rural land (ASCE 1992: forest
/// 0.05 to 0.25, pasture 0.15 to 0.45, cultivated 0.2 to 0.6).
pub const RUNOFF_COEFFICIENT: f64 = 0.3;
/// Mean slope of the flow path for the time of concentration (m/m): a basin of moderate relief.
pub const CATCHMENT_SLOPE: f64 = 0.03;
/// Length of a rain history bin in seconds.
pub const BIN_S: f64 = 10.0;

/// Time of concentration in seconds of a catchment of `area_m2`: Kirpich (1940)
/// `t_c [min] = 0.0195 L^0.77 S^-0.385` (L in m) with Hack's law `L [km] = 1.4 A^0.6 [km^2]`.
pub fn time_of_concentration_s(area_m2: f64) -> f64 {
    let area_km2 = (area_m2 / 1.0e6).max(1.0e-4);
    let length_m = 1.4 * area_km2.powf(0.6) * 1000.0;
    0.0195 * length_m.powf(0.77) * CATCHMENT_SLOPE.powf(-0.385) * 60.0
}

/// Ordinates of the SCS triangular unit hydrograph for bins of `BIN_S` seconds: the fraction of
/// the runoff volume of a unit of excess rain that leaves the catchment in bin `k` after it
/// fell. Peak time `t_p = D/2 + 0.6 t_c`, base time `2.67 t_p`; the ordinates sum to 1.
pub fn unit_hydrograph(area_m2: f64) -> Vec<f64> {
    let tp = 0.5 * BIN_S + 0.6 * time_of_concentration_s(area_m2);
    let tb = 2.67 * tp;
    let bins = ((tb / BIN_S).ceil() as usize + 1).clamp(2, 20_000);
    let shape = |t: f64| -> f64 {
        // Triangle of unit area: peak 2 / tb at tp.
        if t <= 0.0 || t >= tb {
            0.0
        } else if t < tp {
            2.0 / tb * t / tp
        } else {
            2.0 / tb * (tb - t) / (tb - tp)
        }
    };
    let mut uh: Vec<f64> = (0..bins)
        .map(|k| shape((k as f64 + 0.5) * BIN_S) * BIN_S)
        .collect();
    let sum: f64 = uh.iter().sum();
    if sum > 0.0 {
        for v in &mut uh {
            *v /= sum;
        }
    }
    uh
}

/// Rain intensity averaged in bins of `BIN_S` seconds, newest first.
#[derive(Clone, Debug, Default)]
pub struct RainHistory {
    bins: VecDeque<f64>,
    current_index: i64,
    accumulated_m: f64,
    capacity: usize,
}

impl RainHistory {
    /// A history that keeps `capacity` bins.
    pub fn new(capacity: usize) -> Self {
        Self {
            bins: VecDeque::new(),
            current_index: 0,
            accumulated_m: 0.0,
            capacity: capacity.max(2),
        }
    }

    /// Adds `rain_m` metres of rain that fell over the simulated second range ending at
    /// `t_end_s`. Returns whether a bin was completed.
    pub fn add(&mut self, t_end_s: f64, rain_m: f64) -> bool {
        self.accumulated_m += rain_m;
        let index = (t_end_s / BIN_S).floor() as i64;
        if index <= self.current_index {
            return false;
        }
        // Completed bins (a long gap fills the missing ones with the same mean).
        let finished = (index - self.current_index) as usize;
        let mean = self.accumulated_m / (finished as f64 * BIN_S);
        for _ in 0..finished.min(self.capacity) {
            self.bins.push_front(mean);
        }
        self.bins.truncate(self.capacity);
        self.accumulated_m = 0.0;
        self.current_index = index;
        true
    }

    /// Mean intensity `k` bins ago (0 = the last completed bin) in m/s.
    pub fn bin(&self, k: usize) -> f64 {
        self.bins.get(k).copied().unwrap_or(0.0)
    }
}

/// The storm response of one catchment.
#[derive(Clone, Debug)]
pub struct Catchment {
    area_m2: f64,
    uh: Vec<f64>,
}

impl Catchment {
    /// A catchment of the given area.
    pub fn new(area_m2: f64) -> Self {
        Self {
            area_m2,
            uh: unit_hydrograph(area_m2),
        }
    }

    /// Number of rain bins the response needs.
    pub fn memory_bins(&self) -> usize {
        self.uh.len()
    }

    /// Storm runoff in m^3/s: `C A sum_k i_k u_k`.
    pub fn runoff_m3_s(&self, rain: &RainHistory) -> f64 {
        let s: f64 = self
            .uh
            .iter()
            .enumerate()
            .map(|(k, u)| rain.bin(k) * u)
            .sum();
        RUNOFF_COEFFICIENT * self.area_m2 * s
    }
}

/// One edge cell that receives river water.
#[derive(Clone, Debug)]
pub struct InflowCell {
    /// Slot of the cell.
    pub slot: u32,
    /// Index of the crossing it belongs to.
    pub crossing: usize,
    /// Share of the crossing's discharge (shares of a crossing sum to 1).
    pub share: f64,
    /// Fractional hydro units carried over between ticks.
    pub carry_hu: f64,
}

/// The inflow of the current window: crossings, their catchment responses and the cells.
#[derive(Clone, Debug, Default)]
pub struct InflowState {
    /// Crossings of the current window.
    pub crossings: Vec<RiverCrossing>,
    catchments: Vec<Catchment>,
    /// Edge cells receiving water.
    pub cells: Vec<InflowCell>,
    /// Storm runoff per crossing at the last completed rain bin, m^3/s.
    storm_m3_s: Vec<f64>,
}

impl InflowState {
    /// Builds the state for `crossings` with their edge cells.
    pub fn new(crossings: Vec<RiverCrossing>, cells: Vec<InflowCell>) -> Self {
        let catchments = crossings
            .iter()
            .map(|c| Catchment::new(c.catchment_area_m2))
            .collect();
        let storm_m3_s = vec![0.0; crossings.len()];
        Self {
            crossings,
            catchments,
            cells,
            storm_m3_s,
        }
    }

    /// Longest memory of the catchment responses in bins.
    pub fn memory_bins(&self) -> usize {
        self.catchments
            .iter()
            .map(Catchment::memory_bins)
            .max()
            .unwrap_or(2)
    }

    /// Recomputes the storm runoff (call when a rain bin completed).
    pub fn update_storm(&mut self, rain: &RainHistory) {
        for (c, q) in self.catchments.iter().zip(&mut self.storm_m3_s) {
            *q = c.runoff_m3_s(rain);
        }
    }

    /// Total discharge of crossing `i` in m^3/s (plan base plus storm runoff).
    pub fn discharge_m3_s(&self, i: usize) -> f64 {
        self.crossings[i].discharge_m3_s + self.storm_m3_s[i]
    }

    /// Whole hydro units to inject into each cell during a tick of `dt_s` seconds, as
    /// `(slot, hu)` in cell order. Fractions are carried to the next tick, so the long-run
    /// volume is exact.
    pub fn inject(&mut self, dt_s: f64) -> Vec<(u32, u32)> {
        let mut out = Vec::new();
        for k in 0..self.cells.len() {
            let q = self.discharge_m3_s(self.cells[k].crossing);
            let cell = &mut self.cells[k];
            cell.carry_hu += cell.share * q * dt_s / HU_M3;
            let whole = cell.carry_hu.floor();
            if whole >= 1.0 {
                cell.carry_hu -= whole;
                out.push((cell.slot, whole as u32));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_hydrograph_is_a_distribution_with_a_lag() {
        for area in [1.0e6, 1.0e8, 1.0e9] {
            let uh = unit_hydrograph(area);
            let sum: f64 = uh.iter().sum();
            assert!((sum - 1.0).abs() < 1e-9);
            let peak = uh
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(k, _)| k)
                .unwrap_or(0);
            let tp = 0.5 * BIN_S + 0.6 * time_of_concentration_s(area);
            assert!(
                ((peak as f64 + 0.5) * BIN_S - tp).abs() < 2.0 * BIN_S,
                "peak lag"
            );
        }
        // Bigger basins respond later.
        assert!(time_of_concentration_s(1.0e9) > 5.0 * time_of_concentration_s(1.0e7));
        // 1 km^2 about 20 minutes, 100 km^2 about 3 hours.
        let t1 = time_of_concentration_s(1.0e6) / 60.0;
        let t100 = time_of_concentration_s(1.0e8) / 3600.0;
        assert!((10.0..40.0).contains(&t1), "{t1} min");
        assert!((1.5..5.0).contains(&t100), "{t100} h");
    }

    #[test]
    fn steady_rain_gives_the_rational_method_in_the_long_run() {
        let area = 5.0e7;
        let c = Catchment::new(area);
        let mut rain = RainHistory::new(c.memory_bins());
        let i = 20.0e-3 / 3600.0; // 20 mm/h
        let mut t = 0.0;
        while t < 40.0 * 3600.0 {
            t += BIN_S;
            rain.add(t, i * BIN_S);
        }
        let q = c.runoff_m3_s(&rain);
        let expected = RUNOFF_COEFFICIENT * i * area;
        assert!((q / expected - 1.0).abs() < 0.01, "{q} vs {expected}");
    }

    #[test]
    fn storm_runoff_peaks_after_the_rain_and_conserves_volume() {
        let area = 2.0e7;
        let c = Catchment::new(area);
        let mut rain = RainHistory::new(c.memory_bins());
        let i = 50.0e-3 / 3600.0;
        let mut t = 0.0;
        let mut total_m3 = 0.0;
        let mut peak = (0.0, 0.0);
        while t < 30.0 * 3600.0 {
            t += BIN_S;
            let r = if t <= 1800.0 { i * BIN_S } else { 0.0 };
            if rain.add(t, r) {
                let q = c.runoff_m3_s(&rain);
                total_m3 += q * BIN_S;
                if q > peak.0 {
                    peak = (q, t);
                }
            }
        }
        let expected = RUNOFF_COEFFICIENT * area * i * 1800.0;
        assert!(
            (total_m3 / expected - 1.0).abs() < 0.02,
            "{total_m3} vs {expected}"
        );
        assert!(peak.1 > 1800.0, "peak after the rain stopped: {}", peak.1);
    }

    #[test]
    fn injection_carries_fractions() {
        let crossing = RiverCrossing {
            edge: Edge::West,
            along_m: 0.0,
            half_width_m: 1.0,
            discharge_m3_s: 0.3,
            surface_m: 1.0,
            catchment_area_m2: 1.0e6,
        };
        let cells = vec![
            InflowCell {
                slot: 3,
                crossing: 0,
                share: 0.25,
                carry_hu: 0.0,
            },
            InflowCell {
                slot: 4,
                crossing: 0,
                share: 0.75,
                carry_hu: 0.0,
            },
        ];
        let mut s = InflowState::new(vec![crossing], cells);
        let mut total = 0u64;
        for _ in 0..2000 {
            total += s
                .inject(0.05)
                .iter()
                .map(|&(_, hu)| u64::from(hu))
                .sum::<u64>();
        }
        let expected = 0.3 * 100.0 / HU_M3;
        assert!(
            (total as f64 - expected).abs() < 2.0,
            "{total} vs {expected}"
        );
    }
}
