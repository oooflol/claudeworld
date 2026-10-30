//! The world plan: coarse 2D maps for the whole world, generated once and cached.
//!
//! Pipeline (each stage in its own module): [`relief`] -> [`climate`] (preliminary, for
//! runoff) -> [`erosion`] (pre-aging) -> [`climate`] (final) -> [`hydrology`] -> [`classify`]
//! (biomes, rock provinces).

pub mod classify;
pub mod climate;
pub mod erosion;
pub mod flow;
pub mod hydrology;
mod io;
pub mod relief;
mod summary;

use crate::config::WorldConfig;
use crate::data::WorldgenData;
use crate::error::WorldgenError;
use crate::grid::Grid;
use crate::noise::smoothstep;
use cw_data::MaterialRegistry;
use std::path::Path;
use std::time::Instant;

pub use hydrology::{FLAG_CHANNEL, FLAG_LAKE, FLAG_OCEAN, FLAG_RIVER};
pub use summary::PlanSummary;

/// Coarse maps of the whole world.
///
/// All `*_m(x, z)` samplers take world coordinates in metres (x east, z south) and clamp to the
/// world edge. Map values live at cell centres.
#[derive(Clone, Debug)]
pub struct WorldPlan {
    config: WorldConfig,
    height: Grid<f32>,
    water_level: Grid<f32>,
    discharge: Grid<f32>,
    sediment: Grid<f32>,
    temperature: Grid<f32>,
    precipitation: Grid<f32>,
    biome: Grid<u8>,
    rock: Grid<u8>,
    flags: Grid<u8>,
    flow_to: Grid<u32>,
    biome_names: Vec<String>,
    province_names: Vec<String>,
    slope: Grid<f32>,
    timings: Vec<(&'static str, f64)>,
}

impl WorldPlan {
    /// Generates the plan for `config` (about 15 s in release for the default world). Stage
    /// timings are logged and available from [`WorldPlan::timings`].
    pub fn generate(
        config: &WorldConfig,
        registry: &MaterialRegistry,
        data: &WorldgenData,
    ) -> Result<WorldPlan, WorldgenError> {
        config.validate()?;
        data.validate(registry)?;
        let (w, h) = config.cells();
        let n = w * h;
        let sea = config.sea_level_m;
        let mut timings: Vec<(&'static str, f64)> = Vec::new();
        let mut clock = Instant::now();
        let mut lap = |name: &'static str, timings: &mut Vec<(&'static str, f64)>| {
            let s = clock.elapsed().as_secs_f64();
            tracing::info!(stage = name, seconds = s, "plan stage done");
            timings.push((name, s));
            clock = Instant::now();
        };

        // 1. Base relief.
        let mut height = relief::generate(config, &data.terrain.relief);
        lap("relief", &mut timings);

        // 2. Preliminary climate (runoff weights) and uplift field, then pre-aging erosion.
        let pre = climate::compute(config, &data.terrain.climate, &height);
        let mean_rain = {
            let (sum, cnt) = height
                .data
                .iter()
                .zip(&pre.precipitation_mm.data)
                .filter(|(h, _)| **h >= sea)
                .fold((0.0f64, 0u64), |(s, c), (_, p)| (s + f64::from(*p), c + 1));
            (sum / cnt.max(1) as f64).max(1.0) as f32
        };
        let rain_weight: Vec<f32> = pre
            .precipitation_mm
            .data
            .iter()
            .map(|p| (p / mean_rain).clamp(0.15, 4.0))
            .collect();
        let top = height.data.iter().fold(sea + 1.0, |a, &b| a.max(b));
        let e = &data.hydrology.erosion;
        let uplift: Vec<f32> = height
            .data
            .iter()
            .map(|&hv| {
                let shape = ((hv - sea) / (top - sea)).clamp(0.0, 1.0).powf(0.8);
                e.uplift_m_per_year
                    * (e.uplift_floor_fraction + (1.0 - e.uplift_floor_fraction) * shape)
            })
            .collect();
        lap("climate_pre", &mut timings);

        let mut sediment = vec![0.0f32; n];
        let grid = erosion::ErosionGrid {
            w,
            hgt: h,
            cell_m: config.plan_cell_m,
            sea_level_m: sea,
            uplift_m_per_year: &uplift,
            rain_weight: &rain_weight,
            lake_trap_fraction: data.hydrology.lakes.sediment_trap_fraction,
        };
        let stats = erosion::age(&mut height.data, &mut sediment, &grid, e);
        tracing::info!(?stats, "pre-aging erosion volumes");
        tracing::info!(
            peak_before_rescale_m = height.data.iter().fold(0.0f32, |a, &b| a.max(b)) - sea
        );
        erosion::rescale_peak(&mut height.data, sea, data.terrain.relief.peak_height_m);
        lap("erosion", &mut timings);

        // 3. Final climate on the eroded terrain, then hydrology.
        let climate = climate::compute(config, &data.terrain.climate, &height);
        lap("climate", &mut timings);

        let hydro = hydrology::run(
            config,
            &data.hydrology,
            &climate.precipitation_mm.data,
            &mut height.data,
            &mut sediment,
            w,
            h,
        );
        lap("hydrology", &mut timings);

        // 4. Slope, biomes, rock provinces, alluvium.
        let slope = classify::slope_grid(&height, config.plan_cell_m);
        let biome = classify::biomes(
            config,
            &data.biomes,
            &classify::BiomeInputs {
                height: &height,
                slope: &slope,
                drainage_area_m2: &hydro.drainage_area_m2,
                temperature_k: &climate.temperature_k,
                precipitation_mm: &climate.precipitation_mm,
            },
        );
        lap("biomes", &mut timings);
        let rock = classify::provinces(config, &data.geology);
        let max_sed = data.hydrology.max_alluvium_m;
        for (s, sl) in sediment.iter_mut().zip(&slope.data) {
            // Alluvium only rests on gentle ground.
            *s = (*s * (1.0 - smoothstep(0.15, 0.45, *sl))).min(max_sed);
        }
        lap("geology", &mut timings);

        Ok(WorldPlan {
            config: config.clone(),
            height,
            water_level: Grid::from_vec(w, h, hydro.water_level_m),
            discharge: Grid::from_vec(w, h, hydro.discharge_m3_s),
            sediment: Grid::from_vec(w, h, sediment),
            temperature: climate.temperature_k,
            precipitation: climate.precipitation_mm,
            biome,
            rock,
            flags: Grid::from_vec(w, h, hydro.flags),
            flow_to: Grid::from_vec(w, h, hydro.flow_to),
            biome_names: data.biomes.biomes.iter().map(|b| b.name.clone()).collect(),
            province_names: data
                .geology
                .provinces
                .iter()
                .map(|p| p.name.clone())
                .collect(),
            slope,
            timings,
        })
    }

    /// The configuration the plan was generated for.
    pub fn config(&self) -> &WorldConfig {
        &self.config
    }

    /// Plan size in cells (x, z).
    pub fn cells(&self) -> (usize, usize) {
        (self.height.w, self.height.h)
    }

    /// Stage timings of the last [`WorldPlan::generate`] in seconds (empty for loaded plans).
    pub fn timings(&self) -> &[(&'static str, f64)] {
        &self.timings
    }

    #[inline]
    fn cell_coords(&self, x: f32, z: f32) -> (f32, f32) {
        let c = self.config.plan_cell_m;
        (x / c - 0.5, z / c - 0.5)
    }

    #[inline]
    fn nearest(&self, x: f32, z: f32) -> (usize, usize) {
        let c = self.config.plan_cell_m;
        let i = ((x / c).floor() as i64).clamp(0, self.height.w as i64 - 1) as usize;
        let j = ((z / c).floor() as i64).clamp(0, self.height.h as i64 - 1) as usize;
        (i, j)
    }

    /// Terrain height in metres (bicubic). The channel beds of rivers are already carved in.
    #[inline]
    pub fn height_m(&self, x: f32, z: f32) -> f32 {
        let (fx, fz) = self.cell_coords(x, z);
        self.height.bicubic(fx, fz)
    }

    /// Water surface height in metres, or NaN where there is no water nearby.
    ///
    /// Interpolates the surface of the wet cells around the point; dry corners of the sampling
    /// window take the mean of the wet ones, so water is present exactly where the (bicubic)
    /// terrain lies below the returned level. The chunk generator uses
    /// `height_m(x, z) < water_level_m(x, z)` as the water test.
    pub fn water_level_m(&self, x: f32, z: f32) -> f32 {
        let (fx, fz) = self.cell_coords(x, z);
        let (x0, z0) = (fx.floor(), fz.floor());
        let (tx, tz) = (fx - x0, fz - z0);
        let (i, j) = (x0 as i64, z0 as i64);
        let v = [
            self.water_level.at_clamped(i, j),
            self.water_level.at_clamped(i + 1, j),
            self.water_level.at_clamped(i, j + 1),
            self.water_level.at_clamped(i + 1, j + 1),
        ];
        let (mut sum, mut cnt) = (0.0f32, 0u32);
        for &s in &v {
            if !s.is_nan() {
                sum += s;
                cnt += 1;
            }
        }
        if cnt == 0 {
            return f32::NAN;
        }
        let mean = sum / cnt as f32;
        let f = |s: f32| if s.is_nan() { mean } else { s };
        let top = f(v[0]) + (f(v[1]) - f(v[0])) * tx;
        let bottom = f(v[2]) + (f(v[3]) - f(v[2])) * tx;
        top + (bottom - top) * tz
    }

    /// Bankfull discharge in m^3/s (bilinear).
    pub fn discharge_m3_s(&self, x: f32, z: f32) -> f32 {
        let (fx, fz) = self.cell_coords(x, z);
        self.discharge.bilinear(fx, fz)
    }

    /// Alluvium (valley fill, delta) thickness in metres (bilinear).
    pub fn sediment_m(&self, x: f32, z: f32) -> f32 {
        let (fx, fz) = self.cell_coords(x, z);
        self.sediment.bilinear(fx, fz).max(0.0)
    }

    /// Annual mean temperature in kelvin (bilinear).
    pub fn temperature_k(&self, x: f32, z: f32) -> f32 {
        let (fx, fz) = self.cell_coords(x, z);
        self.temperature.bilinear(fx, fz)
    }

    /// Annual precipitation in mm/yr (bilinear).
    pub fn precipitation_mm(&self, x: f32, z: f32) -> f32 {
        let (fx, fz) = self.cell_coords(x, z);
        self.precipitation.bilinear(fx, fz)
    }

    /// Terrain slope (rise over run, bilinear).
    pub fn slope(&self, x: f32, z: f32) -> f32 {
        let (fx, fz) = self.cell_coords(x, z);
        self.slope.bilinear(fx, fz)
    }

    /// Biome index of the cell containing the point (an index into the biome table).
    pub fn biome_id(&self, x: f32, z: f32) -> u8 {
        let (i, j) = self.nearest(x, z);
        self.biome.at(i, j)
    }

    /// Rock province index of the cell containing the point.
    pub fn rock_id(&self, x: f32, z: f32) -> u8 {
        let (i, j) = self.nearest(x, z);
        self.rock.at(i, j)
    }

    /// `FLAG_*` bits of the cell containing the point.
    pub fn flags_at(&self, x: f32, z: f32) -> u8 {
        let (i, j) = self.nearest(x, z);
        self.flags.at(i, j)
    }

    /// Terrain height map (cell centres).
    pub fn height_grid(&self) -> &Grid<f32> {
        &self.height
    }

    /// Strict water surface map (NaN where dry).
    pub fn water_grid(&self) -> &Grid<f32> {
        &self.water_level
    }

    /// Bankfull discharge map in m^3/s.
    pub fn discharge_grid(&self) -> &Grid<f32> {
        &self.discharge
    }

    /// Alluvium thickness map in metres.
    pub fn sediment_grid(&self) -> &Grid<f32> {
        &self.sediment
    }

    /// Annual mean temperature map in kelvin.
    pub fn temperature_grid(&self) -> &Grid<f32> {
        &self.temperature
    }

    /// Annual precipitation map in mm/yr.
    pub fn precipitation_grid(&self) -> &Grid<f32> {
        &self.precipitation
    }

    /// Biome index map.
    pub fn biome_grid(&self) -> &Grid<u8> {
        &self.biome
    }

    /// Rock province index map.
    pub fn rock_grid(&self) -> &Grid<u8> {
        &self.rock
    }

    /// `FLAG_*` map.
    pub fn flags_grid(&self) -> &Grid<u8> {
        &self.flags
    }

    /// Receiver cell index of every cell (itself for sinks).
    pub fn flow_to_grid(&self) -> &Grid<u32> {
        &self.flow_to
    }

    /// Slope map (rise over run).
    pub fn slope_grid(&self) -> &Grid<f32> {
        &self.slope
    }

    /// Biome names in index order.
    pub fn biome_names(&self) -> &[String] {
        &self.biome_names
    }

    /// Rock province names in index order.
    pub fn province_names(&self) -> &[String] {
        &self.province_names
    }

    /// Approximate heap memory of the plan in bytes.
    pub fn memory_bytes(&self) -> usize {
        let n = self.height.data.len();
        // 7 f32 maps (incl. slope), 1 u32 map, 3 u8 maps.
        n * (7 * 4 + 4 + 3)
    }

    /// A 64-bit hash of every map, for determinism checks.
    pub fn content_hash(&self) -> u64 {
        let mut h = Hasher::new();
        h.word(self.config.hash());
        for g in [
            &self.height,
            &self.discharge,
            &self.sediment,
            &self.temperature,
            &self.precipitation,
        ] {
            for &v in &g.data {
                h.word(u64::from(v.to_bits()));
            }
        }
        for &v in &self.water_level.data {
            h.word(u64::from(if v.is_nan() {
                0x7fc0_0000
            } else {
                v.to_bits()
            }));
        }
        for g in [&self.biome, &self.rock, &self.flags] {
            for &v in &g.data {
                h.word(u64::from(v));
            }
        }
        for &v in &self.flow_to.data {
            h.word(u64::from(v));
        }
        h.finish()
    }

    /// Writes the plan to `path` (versioned binary, LZ4-compressed maps).
    pub fn save(&self, path: &Path) -> Result<(), WorldgenError> {
        io::save(self, path)
    }

    /// Reads a plan written by [`WorldPlan::save`].
    pub fn load(path: &Path) -> Result<WorldPlan, WorldgenError> {
        io::load(path)
    }
}

/// A small multiplicative hash over 64-bit words (fast; not cryptographic).
struct Hasher(u64);

impl Hasher {
    fn new() -> Self {
        Self(0x9E37_79B9_7F4A_7C15)
    }

    #[inline]
    fn word(&mut self, w: u64) {
        self.0 = (self.0 ^ w).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        self.0 ^= self.0 >> 32;
    }

    fn finish(&self) -> u64 {
        let mut z = self.0;
        z = (z ^ (z >> 33)).wrapping_mul(0xC4CE_B9FE_1A85_EC53);
        z ^ (z >> 33)
    }
}
