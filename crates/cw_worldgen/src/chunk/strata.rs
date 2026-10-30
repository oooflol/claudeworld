//! Stratigraphic columns: which rock sits at a given elevation inside a province.

use crate::data::GeologyData;
use crate::error::WorldgenError;
use crate::noise::{Fractal, simplex, stream};
use cw_core::rng::{Pcg32, derive_seed};
use cw_data::MaterialRegistry;
use cw_voxel::Voxel;
use fastnoise_lite::FastNoiseLite;

/// A province column compiled to elevations.
struct Province {
    /// Elevation of the lower boundary of each layer above the basement, descending.
    bounds: Vec<f32>,
    /// Material of each layer; one more entry than `bounds` (the basement comes last).
    voxels: Vec<Voxel>,
    /// Elevation of the sediment/basement contact, if the province has sediments.
    contact_m: Option<f32>,
    fold_scale: f32,
}

/// All provinces plus the fold and bedding noise.
pub struct Strata {
    provinces: Vec<Province>,
    fold: FastNoiseLite,
    fold_amplitude_m: f32,
    /// Noise for the fine bedding warp (sampled on a lattice by the chunk generator).
    pub bedding: FastNoiseLite,
    /// Amplitude of the bedding warp in metres.
    pub bedding_amplitude_m: f32,
}

impl Strata {
    /// Compiles the provinces; thicknesses are drawn deterministically from the world seed.
    pub fn new(
        seed: u64,
        data: &GeologyData,
        registry: &MaterialRegistry,
    ) -> Result<Self, WorldgenError> {
        let voxel = |name: &str| {
            registry
                .id_of(name)
                .map(Voxel::from_material)
                .ok_or_else(|| WorldgenError::UnknownMaterial {
                    file: "geology.ron",
                    name: name.to_owned(),
                })
        };
        let mut provinces = Vec::with_capacity(data.provinces.len());
        for (pi, p) in data.provinces.iter().enumerate() {
            let mut rng = Pcg32::from_seed(derive_seed(seed, &[0x57A7A, pi as u64]));
            let mut draw = |range: (f32, f32)| range.0 + (range.1 - range.0) * rng.next_f32();
            let mut bounds = Vec::new();
            let mut voxels = Vec::new();
            let mut y = p.datum_m;
            for (m, r) in &p.top {
                y -= draw(*r);
                bounds.push(y);
                voxels.push(voxel(m)?);
            }
            if !p.cycle.is_empty() {
                // The cycle repeats until the contact; the last layer is clipped there.
                let mut k = 0usize;
                while y > p.basement_m {
                    let (m, r) = &p.cycle[k % p.cycle.len()];
                    y = (y - draw(*r)).max(p.basement_m);
                    bounds.push(y);
                    voxels.push(voxel(m)?);
                    k += 1;
                }
            }
            voxels.push(voxel(&p.basement)?);
            let has_sediments = !p.cycle.is_empty();
            provinces.push(Province {
                contact_m: has_sediments.then_some(p.basement_m),
                bounds,
                voxels,
                fold_scale: p.fold_scale,
            });
        }
        Ok(Self {
            provinces,
            fold: simplex(
                seed,
                stream::FOLD,
                data.fold.frequency_per_m,
                Fractal::Fbm,
                data.fold.octaves,
            ),
            fold_amplitude_m: data.fold.amplitude_m,
            bedding: simplex(
                seed,
                stream::BEDDING,
                data.fold.bedding_warp_frequency_per_m,
                Fractal::Fbm,
                2,
            ),
            bedding_amplitude_m: data.fold.bedding_warp_amplitude_m,
        })
    }

    /// Fold displacement with an explicit scale (for ore bodies following the beds).
    #[inline]
    pub fn fold_raw_m(&self, x: f32, z: f32) -> f32 {
        self.fold_amplitude_m * self.fold.get_noise_2d(x, z)
    }

    /// Largest possible fold displacement before the province scale.
    pub fn max_fold_m(&self) -> f32 {
        self.fold_amplitude_m
    }

    /// Fold scale of a province.
    pub fn fold_scale(&self, province: usize) -> f32 {
        self.provinces[province].fold_scale
    }

    /// Rock at the *fold-corrected* elevation `y_eff` (metres) in `province`.
    #[inline]
    pub fn rock(&self, province: usize, y_eff: f32) -> Voxel {
        let p = &self.provinces[province];
        // Bounds descend, so the layer index is the number of bounds above the point.
        let idx = p.bounds.partition_point(|&b| b > y_eff);
        p.voxels[idx]
    }

    /// The rock of `province` if every fold-corrected elevation in `[y_eff_lo, y_eff_hi]` falls
    /// in the same layer, `None` if a layer boundary lies inside the range.
    #[inline]
    pub fn rock_uniform(&self, province: usize, y_eff_lo: f32, y_eff_hi: f32) -> Option<Voxel> {
        let p = &self.provinces[province];
        let lowest = p.bounds.partition_point(|&b| b > y_eff_lo);
        let highest = p.bounds.partition_point(|&b| b > y_eff_hi);
        (lowest == highest).then(|| p.voxels[lowest])
    }

    /// Elevation of the sediment/basement contact of a province before folding.
    pub fn contact_m(&self, province: usize) -> Option<f32> {
        self.provinces[province].contact_m
    }

    /// Number of provinces.
    pub(crate) fn len(&self) -> usize {
        self.provinces.len()
    }
}
