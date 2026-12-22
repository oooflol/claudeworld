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
    /// Cumulative thickness change of every layer boundary per unit of the two thickness noise
    /// fields (regional, fine): boundary k moves down by `a1 n1 c1[k] + a2 n2 c2[k]`.
    stretch: Vec<(f32, f32)>,
    /// Dip of the beds: elevation change per metre east and per metre south.
    dip: (f32, f32),
    /// Per boundary: the largest independent move of the boundary in metres, signed, `sym() *
    /// min(thickness above, thickness below)` (scaled by `lens_amplitude` and the lens noise).
    lens: Vec<f32>,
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
    thickness: FastNoiseLite,
    detail: FastNoiseLite,
    lens_noise: FastNoiseLite,
    flexure: FastNoiseLite,
    lens_amplitude: f32,
    flexure_amplitude_m: f32,
    thickness_amplitude: f32,
    detail_amplitude: f32,
    /// World centre in metres: the dip pivots there so it never moves the beds far.
    centre_m: (f32, f32),
}

/// The two thickness noise values and the lens noise of a column (see [`Strata::column_variation`]).
pub type ColumnVariation = [f32; 3];

impl Strata {
    /// Compiles the provinces; thicknesses are drawn deterministically from the world seed.
    pub fn new(
        seed: u64,
        data: &GeologyData,
        registry: &MaterialRegistry,
        centre_m: (f32, f32),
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
            // Per-layer weights of the two thickness fields and the dip come from their own
            // streams, so the nominal thicknesses above are the same as without variation.
            let mut vrng = Pcg32::from_seed(derive_seed(seed, &[0x57A7B, pi as u64]));
            let mut sym = || vrng.next_f32() * 2.0 - 1.0;
            let (mut c1, mut c2, mut above) = (0.0f32, 0.0f32, p.datum_m);
            let stretch = bounds
                .iter()
                .map(|&b| {
                    let t = above - b;
                    above = b;
                    c1 += t * sym();
                    c2 += t * sym();
                    (c1, c2)
                })
                .collect();
            // Lens weights come from yet another stream, so nominal thicknesses, `stretch` and the
            // dip are unchanged by the lenses.
            let mut lrng = Pcg32::from_seed(derive_seed(seed, &[0x57A7C, pi as u64]));
            let lens = (0..bounds.len())
                .map(|k| {
                    let above = if k == 0 { p.datum_m } else { bounds[k - 1] } - bounds[k];
                    let below = bounds.get(k + 1).map_or(above, |&b| bounds[k] - b);
                    (lrng.next_f32() * 2.0 - 1.0) * above.min(below)
                })
                .collect();
            let dip_angle = (data.variation.dip_deg.0
                + (data.variation.dip_deg.1 - data.variation.dip_deg.0) * sym().abs())
            .to_radians();
            let heading = sym() * std::f32::consts::PI;
            let slope = dip_angle.tan();
            provinces.push(Province {
                contact_m: has_sediments.then_some(p.basement_m),
                bounds,
                voxels,
                fold_scale: p.fold_scale,
                stretch,
                dip: (slope * heading.cos(), slope * heading.sin()),
                lens,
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
            thickness: simplex(
                seed,
                stream::STRATA_THICKNESS,
                data.variation.thickness_frequency_per_m,
                Fractal::Fbm,
                2,
            ),
            detail: simplex(
                seed,
                stream::STRATA_DETAIL,
                data.variation.detail_frequency_per_m,
                Fractal::Fbm,
                2,
            ),
            lens_noise: simplex(
                seed,
                stream::STRATA_LENS,
                data.variation.lens_frequency_per_m,
                Fractal::Fbm,
                2,
            ),
            flexure: simplex(
                seed,
                stream::STRATA_FLEXURE,
                data.variation.flexure_frequency_per_m,
                Fractal::None,
                1,
            ),
            lens_amplitude: data.variation.lens_amplitude,
            flexure_amplitude_m: data.variation.flexure_amplitude_m,
            thickness_amplitude: data.variation.thickness_amplitude,
            detail_amplitude: data.variation.detail_amplitude,
            centre_m,
        })
    }

    /// The two thickness noise values and the lens noise at `(x, z)` metres.
    #[inline]
    pub fn column_variation(&self, x: f32, z: f32) -> ColumnVariation {
        [
            self.thickness.get_noise_2d(x, z),
            self.detail.get_noise_2d(x, z),
            if self.lens_amplitude == 0.0 {
                0.0
            } else {
                self.lens_noise.get_noise_2d(x, z)
            },
        ]
    }

    /// Elevation shift of all beds of a province at `(x, z)` from its dip and the local flexure
    /// (positive = up). The single place that feeds the fold of the near chunks and the far surface.
    #[inline]
    pub fn dip_m(&self, province: usize, x: f32, z: f32) -> f32 {
        let (dx, dz) = self.provinces[province].dip;
        let flexure = if self.flexure_amplitude_m == 0.0 {
            0.0
        } else {
            self.flexure_amplitude_m * self.flexure.get_noise_2d(x, z)
        };
        dx * (x - self.centre_m.0) + dz * (z - self.centre_m.1) + flexure
    }

    /// Largest number of layer boundaries of any province.
    pub fn max_bounds(&self) -> usize {
        self.provinces
            .iter()
            .map(|p| p.bounds.len())
            .max()
            .unwrap_or(0)
    }

    /// Number of layer boundaries of a province.
    #[inline]
    pub fn bounds_len(&self, province: usize) -> usize {
        self.provinces[province].bounds.len()
    }

    /// The layer boundaries of `province` for a column with the thickness noise `n`, written
    /// to `out` (descending; a layer that would get negative thickness is pinched out to zero).
    pub fn bounds_into(&self, province: usize, n: ColumnVariation, out: &mut Vec<f32>) {
        let p = &self.provinces[province];
        let (w1, w2, w3) = (
            self.thickness_amplitude * n[0],
            self.detail_amplitude * n[1],
            self.lens_amplitude * n[2],
        );
        out.clear();
        let mut prev = f32::MAX;
        for ((b, (c1, c2)), lens) in p.bounds.iter().zip(&p.stretch).zip(&p.lens) {
            // The lens term is per boundary (non-cumulative): contacts stop being parallel.
            let v = (b - w1 * c1 - w2 * c2 - w3 * lens).min(prev);
            out.push(v);
            prev = v;
        }
    }

    /// Rock at the fold-corrected elevation `y_eff` for boundaries from [`Strata::bounds_into`].
    #[inline]
    pub fn rock_in(&self, province: usize, bounds: &[f32], y_eff: f32) -> Voxel {
        self.provinces[province].voxels[bounds.partition_point(|&b| b > y_eff)]
    }

    /// [`Strata::rock_uniform`] for boundaries from [`Strata::bounds_into`].
    #[inline]
    pub fn rock_uniform_in(
        &self,
        province: usize,
        bounds: &[f32],
        y_eff_lo: f32,
        y_eff_hi: f32,
    ) -> Option<Voxel> {
        let lowest = bounds.partition_point(|&b| b > y_eff_lo);
        let highest = bounds.partition_point(|&b| b > y_eff_hi);
        (lowest == highest).then(|| self.provinces[province].voxels[lowest])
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

    /// Elevation of the sediment/basement contact of a province before folding.
    pub fn contact_m(&self, province: usize) -> Option<f32> {
        self.provinces[province].contact_m
    }

    /// Number of provinces.
    pub(crate) fn len(&self) -> usize {
        self.provinces.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::WorldgenData;

    fn strata() -> Strata {
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let data = WorldgenData::load_bundled(&registry).expect("data");
        Strata::new(3, &data.geology, &registry, (2048.0, 2048.0)).expect("strata")
    }

    #[test]
    fn variation_changes_thickness_and_keeps_boundaries_descending() {
        let s = strata();
        // The bundled sedimentary basin (province 2) has many layers.
        let province = 2;
        let (mut nominal, mut a, mut b) = (Vec::new(), Vec::new(), Vec::new());
        s.bounds_into(province, [0.0, 0.0, 0.0], &mut nominal);
        s.bounds_into(province, [1.0, 1.0, 1.0], &mut a);
        s.bounds_into(province, [-1.0, -1.0, -1.0], &mut b);
        assert!(nominal.len() > 10);
        assert_eq!(nominal, s.provinces[province].bounds);
        for bounds in [&nominal, &a, &b] {
            assert!(bounds.windows(2).all(|w| w[0] >= w[1]), "descending");
        }
        assert_ne!(a, nominal);
        assert_ne!(a, b);
        // Layer thickness differs between the two columns by a lot somewhere (pinch-out or swell).
        let thick = |v: &[f32]| v.windows(2).map(|w| w[0] - w[1]).collect::<Vec<_>>();
        let (ta, tb) = (thick(&a), thick(&b));
        assert!(ta.iter().zip(&tb).any(|(x, y)| (x - y).abs() > 8.0));
        assert!(
            ta.iter().chain(&tb).any(|t| *t < 0.01),
            "some layer pinches out"
        );
    }

    #[test]
    fn dip_tilts_the_beds_gently_around_the_world_centre() {
        let s = strata();
        for p in 0..s.len() {
            // At most about 1.4 degrees: 2000 m away shifts the beds by under 60 m, plus the local
            // flexure (at most its amplitude; it does not vanish at the centre).
            let flex = s.flexure_amplitude_m;
            assert!(s.dip_m(p, 2048.0, 2048.0).abs() <= flex);
            assert!(s.dip_m(p, 4048.0, 2048.0).abs() < 60.0 + flex);
            assert!(s.dip_m(p, 2048.0, 48.0).abs() < 60.0 + flex);
        }
    }

    #[test]
    fn lenses_make_neighbouring_contacts_non_parallel() {
        let s = strata();
        let province = 2;
        // Two columns 30 m apart (about one lens wavelength / 1): the lens noise differs.
        let (mut best, mut found) = (0.0f32, false);
        for i in 0..400 {
            let x = 100.0 + i as f32 * 7.3;
            let (a, b) = (
                s.column_variation(x, 500.0),
                s.column_variation(x + 30.0, 500.0),
            );
            let (mut ba, mut bb) = (Vec::new(), Vec::new());
            s.bounds_into(province, a, &mut ba);
            s.bounds_into(province, b, &mut bb);
            // Layer thickness change between the columns, per layer: differs in sign for >= 1 pair.
            let dt: Vec<f32> = ba
                .windows(2)
                .zip(bb.windows(2))
                .map(|(p, q)| (q[0] - q[1]) - (p[0] - p[1]))
                .filter(|d| d.abs() > 0.05)
                .collect();
            if dt.iter().any(|d| *d > 0.0) && dt.iter().any(|d| *d < 0.0) {
                found = true;
            }
            best = best.max(dt.iter().fold(0.0f32, |m, d| m.max(d.abs())));
        }
        assert!(
            found,
            "no pair of columns with thickening and thinning layers"
        );
        assert!(best > 1.0, "lenses barely change the thickness: {best}");
    }

    #[test]
    fn lenses_and_flexure_are_off_with_zero_amplitudes() {
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let mut data = WorldgenData::load_bundled(&registry).expect("data");
        data.geology.variation.lens_amplitude = 0.0;
        data.geology.variation.flexure_amplitude_m = 0.0;
        let s = Strata::new(3, &data.geology, &registry, (2048.0, 2048.0)).expect("strata");
        assert_eq!(s.dip_m(1, 2048.0, 2048.0), 0.0);
        assert_eq!(s.column_variation(10.0, 20.0)[2], 0.0);
    }
}
