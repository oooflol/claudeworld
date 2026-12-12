//! Height field and zoning of the lab diorama (metres; x east, z south, y up).
//!
//! West: a gentle loam meadow. Middle: a meandering stream that widens into a basin in the
//! south. East: a terraced rock outcrop. Everything is a pure function of `(x, z)`.

use fastnoise_lite::{FastNoiseLite, NoiseType};

/// Ground height of the meadow, in metres.
pub const MEADOW_M: f32 = 10.0;
/// Water surface height of the stream and basin, in metres.
pub const WATER_LEVEL_M: f32 = 9.55;
/// Height of the outcrop above the meadow, in metres.
const OUTCROP_RISE_M: f32 = 11.0;

/// What a column of the diorama is made of near its surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Zone {
    /// Topsoil over loam.
    Meadow,
    /// Sand and gravel of the banks and the bed.
    Bank,
    /// Bare rock strata (steep outcrop faces).
    Rock,
}

/// The lab height field.
pub struct LabTerrain {
    roughness: FastNoiseLite,
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Default for LabTerrain {
    fn default() -> Self {
        Self::new()
    }
}

impl LabTerrain {
    /// Creates the height field.
    pub fn new() -> Self {
        let mut roughness = FastNoiseLite::with_seed(0x1AB);
        roughness.set_noise_type(Some(NoiseType::OpenSimplex2));
        roughness.set_frequency(Some(0.9));
        Self { roughness }
    }

    /// x of the stream centre line at `z`.
    pub fn stream_x_m(z_m: f32) -> f32 {
        28.0 + 2.5 * (z_m / 8.0).sin()
    }

    /// Half width of the stream at `z` (it opens into a basin in the south).
    pub fn stream_half_width_m(z_m: f32) -> f32 {
        1.6 + 3.2 * smoothstep(32.0, 42.0, z_m)
    }

    /// Distance from the stream edge (negative inside the channel), in metres.
    pub fn stream_edge_m(x_m: f32, z_m: f32) -> f32 {
        (x_m - Self::stream_x_m(z_m)).abs() - Self::stream_half_width_m(z_m)
    }

    /// Ground height in metres (the top of the solid).
    pub fn ground_m(&self, x: f32, z: f32) -> f32 {
        let meadow = MEADOW_M
            + 0.04 * (30.0 - x)
            + 0.25 * (x / 9.0).sin() * (z / 11.0).sin()
            + 0.05 * self.roughness.get_noise_2d(x * 2.0, z * 2.0);
        let edge = (x - 33.0 + 1.4 * (z / 5.0).sin()) / 7.0;
        let ends = smoothstep(2.0, 8.0, z) * (1.0 - smoothstep(32.0, 38.0, z));
        let rise = OUTCROP_RISE_M * smoothstep(0.0, 1.0, edge) * ends;
        // Terraces: part of the rise snaps to ledges so the face has steps and overhang lines.
        let ledged = 0.35 * rise + 0.65 * (rise / 1.6).floor() * 1.6;
        let rough =
            0.18 * self.roughness.get_noise_2d(x * 3.0, z * 3.0) * smoothstep(0.2, 2.0, rise);
        let h = meadow + ledged + rough;
        // The channel: banks rise gently from the water, the bed lies below it.
        let edge_m = Self::stream_edge_m(x, z);
        let bed = WATER_LEVEL_M - 0.6;
        let bank_cap = WATER_LEVEL_M + 0.4 + 0.35 * edge_m.max(0.0);
        let banked = h.min(bank_cap);
        bed + (banked - bed) * smoothstep(-1.0, 2.5, edge_m)
    }

    /// Zone of the column at `(x, z)` given its slope (metres per metre).
    pub fn zone(&self, x: f32, z: f32, slope: f32) -> Zone {
        if slope > 0.55 && x > 33.0 {
            Zone::Rock
        } else if Self::stream_edge_m(x, z) < 1.6 && self.ground_m(x, z) < WATER_LEVEL_M + 0.9 {
            Zone::Bank
        } else {
            Zone::Meadow
        }
    }
}
