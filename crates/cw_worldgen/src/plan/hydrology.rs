//! Stage 3: lakes, rivers and the water surface.
//!
//! Depressions deeper and larger than the configured minimum stay lakes with a flat surface at
//! their spill height; smaller pits are filled. Discharge is accumulated down the drainage
//! forest; cells above the river threshold get a channel whose width and depth follow
//! hydraulic-geometry power laws. Water surface heights are made non-increasing downstream by
//! construction, and the channel is stamped into the terrain so the bed lies below the water.

use super::flow;
use crate::config::WorldConfig;
use crate::data::HydrologyData;

/// Cell flag: below sea level.
pub const FLAG_OCEAN: u8 = 1;
/// Cell flag: wet cell of a river (channel centre or carved bank).
pub const FLAG_RIVER: u8 = 2;
/// Cell flag: lake.
pub const FLAG_LAKE: u8 = 4;
/// Cell flag: centre line of a river channel (the cells flow follows).
pub const FLAG_CHANNEL: u8 = 8;

const SECONDS_PER_YEAR: f32 = 365.25 * 86_400.0;
const LAKE_EPS_M: f32 = 1e-3;
/// Water shallower than this above the bed does not count as wet.
const WET_EPS_M: f32 = 0.02;

/// Output of the hydrology stage.
pub struct HydrologyResult {
    /// Upstream drainage area in m^2 for every cell.
    pub drainage_area_m2: Vec<f32>,
    /// Bankfull discharge in m^3/s for every cell.
    pub discharge_m3_s: Vec<f32>,
    /// Water surface height; NaN where there is no water.
    pub water_level_m: Vec<f32>,
    /// `FLAG_*` bits.
    pub flags: Vec<u8>,
    /// Receiver cell of every cell (itself for sinks).
    pub flow_to: Vec<u32>,
    /// Number of lakes kept.
    pub lake_count: usize,
}

/// Runs the stage; `h` is modified (pits filled, channels carved) and `sed` receives the fill.
pub fn run(
    cfg: &WorldConfig,
    p: &HydrologyData,
    precip_mm: &[f32],
    h: &mut [f32],
    sed: &mut [f32],
    w: usize,
    hgt: usize,
) -> HydrologyResult {
    let n = w * hgt;
    let sea = cfg.sea_level_m;
    let cell = cfg.plan_cell_m;
    let area = cell * cell;
    let sink = super::erosion::sinks(h, w, hgt, sea);
    let routing = flow::route(h, w, hgt, &sink);

    // Lakes: label connected depressions of equal spill level.
    let lake = classify_lakes(h, &routing.filled, &sink, w, hgt, p, sed);
    let lake_count = lake.count;

    // Discharge.
    let runoff_m3_s_per_mm =
        p.runoff_fraction * area * p.discharge_scale / (1000.0 * SECONDS_PER_YEAR);
    let weight: Vec<f32> = precip_mm
        .iter()
        .map(|&mm| mm * runoff_m3_s_per_mm)
        .collect();
    let discharge = flow::accumulate(&routing, &weight);
    let drainage_area_m2 = flow::accumulate(&routing, &vec![area; n]);

    // River geometry and monotone surface, receivers first.
    let r = &p.rivers;
    let mut is_river = vec![false; n];
    let mut ws = vec![f32::NAN; n];
    let mut depth = vec![0.0f32; n];
    let mut width = vec![0.0f32; n];
    for &cu in &routing.order {
        let c = cu as usize;
        let rc = routing.receiver[c] as usize;
        if sink[c] || rc == c || lake.is_lake[c] || discharge[c] < r.min_discharge_m3_s {
            continue;
        }
        let q = discharge[c];
        let wd =
            (r.width_coefficient * q.powf(r.width_exponent)).clamp(r.min_width_m, r.max_width_m);
        let dp = (r.depth_coefficient * q.powf(r.depth_exponent)).max(0.3);
        let ws_r = if lake.is_lake[rc] {
            routing.filled[rc]
        } else if is_river[rc] {
            ws[rc]
        } else if h[rc] < sea {
            sea
        } else {
            h[rc]
        };
        let top = h[c];
        let surface = (top - r.freeboard_fraction * dp)
            .max(ws_r)
            .min(top.max(ws_r));
        is_river[c] = true;
        ws[c] = surface;
        depth[c] = dp;
        width[c] = wd;
    }

    // Stamp channels: lower the bed with a parabolic section and remember the surface.
    let mut bed = h.to_vec();
    let mut surf = vec![f32::NAN; n];
    for c in 0..n {
        if !is_river[c] {
            continue;
        }
        let (ci, cj) = ((c % w) as f32, (c / w) as f32);
        let rc = routing.receiver[c] as usize;
        let (ri, rj) = ((rc % w) as f32, (rc / w) as f32);
        let he = (width[c] * 0.5).max(0.75 * cell);
        let mut points = vec![(ci, cj)];
        if (ri - ci).abs() > 0.5 && (rj - cj).abs() > 0.5 {
            points.push((0.5 * (ci + ri), 0.5 * (cj + rj)));
        }
        let reach = (he / cell).ceil() as i64 + 1;
        for (pi, pj) in points {
            let (i0, j0) = (pi.round() as i64, pj.round() as i64);
            for j in (j0 - reach).max(0)..=(j0 + reach).min(hgt as i64 - 1) {
                for i in (i0 - reach).max(0)..=(i0 + reach).min(w as i64 - 1) {
                    let d = ((i as f32 - pi).powi(2) + (j as f32 - pj).powi(2)).sqrt() * cell;
                    if d >= he {
                        continue;
                    }
                    let m = j as usize * w + i as usize;
                    if sink[m] || lake.is_lake[m] {
                        continue;
                    }
                    let t = d / he;
                    let level = ws[c] - depth[c] * (1.0 - t * t);
                    if level < bed[m] {
                        bed[m] = level;
                        surf[m] = ws[c];
                    }
                }
            }
        }
    }
    // Make the stamped surface monotone along the channel (receivers first).
    for &cu in &routing.order {
        let c = cu as usize;
        let rc = routing.receiver[c] as usize;
        if is_river[c] && rc != c && !surf[rc].is_nan() && surf[c] < surf[rc] {
            surf[c] = surf[rc];
        }
    }

    // Assemble outputs.
    let mut water = vec![f32::NAN; n];
    let mut flags = vec![0u8; n];
    for c in 0..n {
        h[c] = bed[c];
        if h[c] < sea {
            flags[c] |= FLAG_OCEAN;
            water[c] = sea;
        }
        if lake.is_lake[c] {
            flags[c] |= FLAG_LAKE;
            water[c] = routing.filled[c];
        } else if !surf[c].is_nan() && h[c] < surf[c] - WET_EPS_M {
            flags[c] |= FLAG_RIVER;
            water[c] = surf[c].max(if h[c] < sea { sea } else { f32::MIN });
        }
        if is_river[c] {
            flags[c] |= FLAG_CHANNEL;
        }
    }
    HydrologyResult {
        drainage_area_m2,
        discharge_m3_s: discharge,
        water_level_m: water,
        flags,
        flow_to: routing.receiver,
        lake_count,
    }
}

struct Lakes {
    is_lake: Vec<bool>,
    count: usize,
}

/// Keeps deep, large depressions as lakes and fills the rest (adding the fill to `sed`).
fn classify_lakes(
    h: &mut [f32],
    filled: &[f32],
    sink: &[bool],
    w: usize,
    hgt: usize,
    p: &HydrologyData,
    sed: &mut [f32],
) -> Lakes {
    let n = w * hgt;
    let pit: Vec<bool> = (0..n)
        .map(|c| !sink[c] && filled[c] - h[c] > LAKE_EPS_M)
        .collect();
    let mut label = vec![u32::MAX; n];
    let mut is_lake = vec![false; n];
    let mut count = 0usize;
    let mut stack: Vec<usize> = Vec::new();
    for start in 0..n {
        if !pit[start] || label[start] != u32::MAX {
            continue;
        }
        let id = start as u32;
        let mut members: Vec<usize> = Vec::new();
        let mut max_depth = 0.0f32;
        label[start] = id;
        stack.push(start);
        while let Some(c) = stack.pop() {
            members.push(c);
            max_depth = max_depth.max(filled[c] - h[c]);
            let (i, j) = (c % w, c / w);
            let mut push = |m: usize| {
                if pit[m] && label[m] == u32::MAX && (filled[m] - filled[c]).abs() < LAKE_EPS_M {
                    label[m] = id;
                    stack.push(m);
                }
            };
            if i > 0 {
                push(c - 1);
            }
            if i + 1 < w {
                push(c + 1);
            }
            if j > 0 {
                push(c - w);
            }
            if j + 1 < hgt {
                push(c + w);
            }
        }
        if max_depth >= p.lakes.min_depth_m && members.len() >= p.lakes.min_area_cells as usize {
            count += 1;
            for &c in &members {
                is_lake[c] = true;
            }
        } else {
            for &c in &members {
                sed[c] += filled[c] - h[c];
                h[c] = filled[c];
            }
        }
    }
    Lakes { is_lake, count }
}
