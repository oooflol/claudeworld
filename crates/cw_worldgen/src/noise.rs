//! Seeded noise sources. Every source is a pure function of `(world seed, stream id)`.

use cw_core::rng::derive_seed;
use fastnoise_lite::{CellularReturnType, FastNoiseLite, FractalType, NoiseType};

/// Fractal flavour of a noise source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fractal {
    /// A single octave of OpenSimplex2.
    None,
    /// Fractal Brownian motion.
    Fbm,
    /// Ridged multifractal (sharp crests, output rescaled by the library to about `[-1, 1]`).
    Ridged,
}

/// Distinct stream ids so independent features never share a noise field.
pub mod stream {
    /// Relief domain warp, x component.
    pub const WARP_X: u64 = 1;
    /// Relief domain warp, z component.
    pub const WARP_Z: u64 = 2;
    /// Coastline perturbation.
    pub const COAST: u64 = 3;
    /// Hills.
    pub const HILLS: u64 = 4;
    /// Mountain mask.
    pub const MOUNTAIN_MASK: u64 = 5;
    /// Ridged mountains.
    pub const RIDGES: u64 = 6;
    /// Rock provinces (cellular).
    pub const PROVINCE: u64 = 7;
    /// Province boundary warp.
    pub const PROVINCE_WARP_X: u64 = 8;
    /// Province boundary warp.
    pub const PROVINCE_WARP_Z: u64 = 9;
    /// Climate: wind jitter (reserved for precipitation texture).
    pub const PRECIP_TEXTURE: u64 = 10;
    /// Fold surface of the strata.
    pub const FOLD: u64 = 11;
    /// Fine bedding warp.
    pub const BEDDING: u64 = 12;
    /// Cave tunnel field A.
    pub const CAVE_A: u64 = 13;
    /// Cave tunnel field B.
    pub const CAVE_B: u64 = 14;
    /// Surface detail.
    pub const DETAIL: u64 = 15;
    /// Lookup warp for province / biome boundaries.
    pub const EDGE_WARP_X: u64 = 16;
    /// Lookup warp for province / biome boundaries.
    pub const EDGE_WARP_Z: u64 = 17;
    /// Ore body enumeration.
    pub const ORES: u64 = 18;
    /// Cave chamber widening.
    pub const CAVE_WIDTH: u64 = 19;
    /// Regional thickness variation of the strata.
    pub const STRATA_THICKNESS: u64 = 20;
    /// Finer thickness variation of the strata.
    pub const STRATA_DETAIL: u64 = 21;
    /// Soil patch noise.
    pub const SOIL_PATCH: u64 = 22;
    /// Bending of the cliff riser lines.
    pub const CLIFF_WARP: u64 = 23;
    /// Retired (was the step height variation of the cliffs, which grew fins); never reuse 24.
    pub const CLIFF_STEP: u64 = 24;
    /// Notch depth and height of the overhangs.
    pub const CLIFF_NOTCH: u64 = 25;
    /// Patchiness of the cliff terraces.
    pub const CLIFF_PATCH: u64 = 26;
    /// Clump patches of herbaceous ground cover.
    pub const COVER_CLUMPS: u64 = 27;
    /// Accent patches (wildflowers, ferns) within herbaceous ground cover.
    pub const COVER_ACCENT: u64 = 28;
    /// Per-step height and riser jitter of the cliff staircase.
    pub const CLIFF_STEP_JITTER: u64 = 29;
    /// Cellular joint blocks of cliff faces.
    pub const CLIFF_JOINTS: u64 = 30;
    /// Cracks along the joints (cellular edge distance, same seed offset pattern as the blocks).
    pub const CLIFF_JOINT_CRACKS: u64 = 31;
    /// Per-boundary lenses of the strata.
    pub const STRATA_LENS: u64 = 32;
    /// Local flexure (tilt) of the strata.
    pub const STRATA_FLEXURE: u64 = 33;
    /// Horizontal domain warp of the cave tunnels (x offset).
    pub const CAVE_WARP_X: u64 = 34;
    /// Horizontal domain warp of the cave tunnels (z offset).
    pub const CAVE_WARP_Z: u64 = 35;
    /// Slow vertical wander of the cave network.
    pub const CAVE_WANDER: u64 = 36;
}

/// Builds an OpenSimplex2 noise source.
pub fn simplex(
    seed: u64,
    stream: u64,
    frequency: f32,
    fractal: Fractal,
    octaves: i32,
) -> FastNoiseLite {
    // Truncating to i32 is fine: the library seed only needs to differ per stream.
    let mut n = FastNoiseLite::with_seed(derive_seed(seed, &[0x006E_015E, stream]) as i32);
    n.set_noise_type(Some(NoiseType::OpenSimplex2));
    n.set_frequency(Some(frequency));
    match fractal {
        Fractal::None => {}
        Fractal::Fbm => {
            n.set_fractal_type(Some(FractalType::FBm));
            n.set_fractal_octaves(Some(octaves));
        }
        Fractal::Ridged => {
            n.set_fractal_type(Some(FractalType::Ridged));
            n.set_fractal_octaves(Some(octaves));
        }
    }
    n
}

/// Builds a cellular noise source whose value is constant per cell (in `[-1, 1]`).
pub fn cell_values(seed: u64, stream: u64, frequency: f32) -> FastNoiseLite {
    let mut n = FastNoiseLite::with_seed(derive_seed(seed, &[0x006E_015E, stream]) as i32);
    n.set_noise_type(Some(NoiseType::Cellular));
    n.set_frequency(Some(frequency));
    n.set_cellular_return_type(Some(CellularReturnType::CellValue));
    n.set_cellular_jitter(Some(1.0));
    n
}

/// Builds a cellular (Voronoi) noise source of `return_type` with feature `jitter` in `[0, 1]`.
pub fn cellular(
    seed: u64,
    stream: u64,
    frequency: f32,
    return_type: CellularReturnType,
    jitter: f32,
) -> FastNoiseLite {
    let mut n = FastNoiseLite::with_seed(derive_seed(seed, &[0x006E_015E, stream]) as i32);
    n.set_noise_type(Some(NoiseType::Cellular));
    n.set_frequency(Some(frequency));
    n.set_cellular_return_type(Some(return_type));
    n.set_cellular_jitter(Some(jitter));
    n
}

/// Smooth Hermite step from 0 at `e0` to 1 at `e1`.
#[inline]
pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
