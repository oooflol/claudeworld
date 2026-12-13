//! The chunk generator: turns a [`WorldPlan`] into voxels for any chunk independently.
//!
//! Every voxel is a pure function of its world position and the immutable plan, so chunks can be
//! generated in any order on any thread and neighbours always agree on their shared border.
//! Smooth 3D fields (bedding warp, cave noise) are sampled on a 0.4 m lattice at absolute world
//! positions and trilinearly interpolated, which keeps chunk borders consistent and cheap.
//!
//! Per column: surface height (bicubic plan height plus at most 1 m of detail), water up to the
//! plan water surface, then from the top down snow, biome soil, alluvium and the rock of the
//! local province folded by the shared fold surface. Ore bodies replace host rock; caves are
//! carved last and never come within a configurable roof thickness of the surface or any river,
//! lake or sea bed.

mod cliffs;
mod ores;
mod stability;
mod strata;

pub use ores::{OreBody, OreTonnage};
pub use stability::{Layer, SoilProps, factor_of_safety, stable_stack};

use crate::data::{BiomeData, PatchConditions, TreeShape, WorldgenData};
use crate::error::WorldgenError;
use crate::noise::{Fractal, simplex, smoothstep, stream};
use crate::plan::{FLAG_LAKE, FLAG_OCEAN, WorldPlan};
use cliffs::{Cliffs, Terraced};
use cw_core::consts::{BRICK_SIZE, CHUNK_BRICKS, CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::ChunkPos;
use cw_data::MaterialRegistry;
use cw_voxel::{Brick, BrickArray, Chunk, ChunkSource, Voxel};
use fastnoise_lite::FastNoiseLite;
use ores::{OreContext, OreIndex};
use rayon::prelude::*;
use stability::GRAVITY_M_S2;
use std::sync::Arc;
use strata::{ColumnVariation, Strata};

const CS: usize = CHUNK_SIZE as usize;
/// Lattice spacing in voxels for interpolated 3D fields.
const LATTICE_STEP: usize = 4;
/// Lattice points per axis (covers the chunk including its far border).
const LATTICE_N: usize = CS / LATTICE_STEP + 1;
const LATTICE_LEN: usize = LATTICE_N * LATTICE_N * LATTICE_N;
/// Maximum soil layers per column (beds, snow, soil, alluvium).
const MAX_LAYERS: usize = 8;
/// Largest surface detail amplitude in metres (the spec allows up to about 1 m).
const MAX_DETAIL_M: f32 = 0.9;
/// Horizontal jitter (m) of the province and biome lookup that hides the plan-cell staircase.
const EDGE_WARP_M: f32 = 5.0;

/// Gradient of the unit surface-detail noise per metre, as a high quantile (the 99th
/// percentile, measured on the 4-octave simplex fBm: median 0.51, p90 0.92, p99 1.27). Multiplied
/// by the detail amplitude it bounds the slope the detail adds.
const DETAIL_GRADIENT_PER_M: f32 = 1.27;

/// The ground surface at a point and what covers it.
struct Surface<'a> {
    h_m: f32,
    wl: f32,
    ter: Terraced,
    /// Jittered lookup position for province and biome.
    xs: f32,
    zs: f32,
    /// Plan slope.
    slope: f32,
    biome: &'a BiomeRt,
    soil: &'a [(f32, Voxel)],
    max_soil_slope: f32,
}

/// A biome with its layers resolved to voxels.
struct BiomeRt {
    layers: Vec<(f32, Voxel)>,
    max_soil_slope: f32,
    snow_below_temp_k: Option<f32>,
    snow_depth_m: f32,
    /// Whether soil patches may replace this biome's surface.
    patchable: bool,
    /// The berry bushes of this biome.
    bushes: Option<BushRt>,
    /// The trees of this biome.
    trees: Option<TreeRt>,
}

/// Trees of a biome, resolved (see [`crate::data::TreeData`]).
struct TreeRt {
    trunk: Voxel,
    foliage: Voxel,
    cover: f32,
    cell_voxels: i32,
    min_height_voxels: i32,
    max_height_voxels: i32,
    crown_radius_voxels: i32,
    max_slope: f32,
    form: TreeShape,
}

/// Stream tags of the hashes that place the trees.
const TREE_CELL_TAG: u64 = 0x7472_6565_0001;
const TREE_SHAPE_TAG: u64 = 0x7472_6565_0002;

/// The tree a voxel column belongs to (its trunk column or a column under its crown).
#[derive(Clone, Copy)]
struct TreeHit {
    /// Index of the first voxel above the ground at the trunk.
    base_j: i32,
    /// Voxel column of the trunk.
    ax: i32,
    az: i32,
    /// Offset of this column from the trunk, in voxels.
    dx: i16,
    dz: i16,
    /// Height of the crown centre above `base_j`.
    centre: i16,
    /// Vertical and horizontal radius of the crown.
    rv: i16,
    rh: i16,
    trunk: Voxel,
    foliage: Voxel,
    /// Hash of the tree's shape stream: drives the lobes of its crown.
    shape: u64,
    /// Silhouette of the crown.
    form: TreeShape,
}

/// A cheap deterministic mix of a tree's shape hash with a few small integers (splitmix64
/// finaliser), in `0..=255`.
fn lobe_hash(shape: u64, a: i32, b: i32, c: i32) -> u32 {
    let mut z = shape
        ^ (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (b as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ (c as u64).wrapping_mul(0x1656_67B1_9E37_79F9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) & 0xFF) as u32
}

impl TreeHit {
    fn distance2(&self) -> i32 {
        i32::from(self.dx) * i32::from(self.dx) + i32::from(self.dz) * i32::from(self.dz)
    }

    /// Highest voxel index the tree reaches.
    fn top_j(&self) -> i32 {
        self.base_j + i32::from(self.centre) + i32::from(self.rv)
    }
}

/// Berry bushes of a biome, resolved (see [`crate::data::BushData`]).
struct BushRt {
    voxel: Voxel,
    cover: f32,
    cell_voxels: i32,
    fill: f32,
    tall: f32,
    max_slope: f32,
}

/// Stream tags of the hashes that place the bushes.
const BUSH_CELL_TAG: u64 = 0x6275_7368_0001;
const BUSH_COLUMN_TAG: u64 = 0x6275_7368_0002;

/// A soil patch with its layers resolved to voxels.
struct PatchRt {
    conditions: PatchConditions,
    layers: Vec<(f32, Voxel)>,
    max_soil_slope: f32,
}

/// Bed layers under water, resolved.
struct BedsRt {
    river: Vec<(f32, Voxel)>,
    lake: Vec<(f32, Voxel)>,
    ocean_shallow: Vec<(f32, Voxel)>,
    ocean_deep: Vec<(f32, Voxel)>,
    ocean_deep_below_m: f32,
}

/// Everything about one voxel column of a chunk.
#[derive(Clone, Copy)]
struct Column {
    /// Surface height in metres.
    h_m: f32,
    /// Highest solid voxel index (global).
    top_j: i32,
    /// Highest water voxel index (global); below `top_j + 1` means no water.
    water_j: i32,
    /// Highest voxel index in which caves may be carved.
    ceiling_j: i32,
    /// Highest voxel index of the water table (caves up to it are flooded).
    groundwater_j: i32,
    /// The undercut under the overhang of this column (bottom, top in metres), if any.
    notch: Option<(f32, f32)>,
    /// Thickness noise of the strata at this column.
    variation: ColumnVariation,
    /// Fold displacement of the beds (metres, including the province scale and dip).
    fold_m: f32,
    /// Unscaled fold displacement (for conformable ore bodies).
    fold_raw_m: f32,
    province: u8,
    layer_count: u8,
    /// `(cumulative depth below the surface in metres, voxel)`, top-down.
    layers: [(f32, Voxel); MAX_LAYERS],
    /// Voxels of berry bush standing on the surface of this column (0 for none) and their
    /// material.
    bush_height: u8,
    bush: Voxel,
    /// The tree whose trunk or crown covers this column, if any.
    tree: Option<TreeHit>,
}

/// The columns of one chunk column plus their strata boundaries (`stride` values each).
struct ColumnSet {
    columns: Vec<Column>,
    bounds: Vec<f32>,
    stride: usize,
}

/// Deterministic generator of chunks from a [`WorldPlan`].
pub struct PlanChunkSource {
    plan: Arc<WorldPlan>,
    strata: Strata,
    ores: OreIndex,
    ores_data: crate::data::OresData,
    host_mask: Vec<Vec<bool>>,
    water: Voxel,
    snow: Voxel,
    biomes: Vec<BiomeRt>,
    patches: Vec<PatchRt>,
    patch_noise: FastNoiseLite,
    /// Water table per plan cell (metres, `f32::MIN` = none).
    groundwater_m: Vec<f32>,
    beds: BedsRt,
    alluvium: Vec<(f32, Voxel)>,
    alluvium_min_depth_m: f32,
    max_alluvium_m: f32,
    cave_a: FastNoiseLite,
    cave_b: FastNoiseLite,
    cliffs_detail_scale: f32,
    cave_threshold: f32,
    cave_factor: Vec<f32>,
    cave_max_factor: f32,
    detail: FastNoiseLite,
    edge_warp_x: FastNoiseLite,
    edge_warp_z: FastNoiseLite,
    cave_ceiling_m: Vec<f32>,
    cliffs: Cliffs,
    /// Strength of each granular material (by material index) for the stability limit.
    soil_props: Vec<Option<SoilProps>>,
    /// Smallest dry factor of safety of generated soils.
    fs_min: f32,
    /// Whether each material (by index) is granular (no overhang may be carved into it).
    granular: Vec<bool>,
    chunks_xz: (i32, i32),
    chunks_y: i32,
    /// Height of the tallest tree of any biome in metres (chunks this far above the ground are
    /// not certainly air).
    max_tree_m: f32,
}

fn voxel_of(
    reg: &MaterialRegistry,
    file: &'static str,
    name: &str,
) -> Result<Voxel, WorldgenError> {
    reg.id_of(name)
        .map(Voxel::from_material)
        .ok_or_else(|| WorldgenError::UnknownMaterial {
            file,
            name: name.to_owned(),
        })
}

fn cumulative(
    reg: &MaterialRegistry,
    file: &'static str,
    layers: &[(String, f32)],
) -> Result<Vec<(f32, Voxel)>, WorldgenError> {
    let mut depth = 0.0;
    layers
        .iter()
        .map(|(m, d)| {
            depth += d;
            Ok((depth, voxel_of(reg, file, m)?))
        })
        .collect()
}

impl PlanChunkSource {
    /// Builds the generator for `plan`. Resolves all material names, enumerates the ore bodies
    /// and derives the cave ceiling map (a second or two for the default world).
    pub fn new(
        plan: Arc<WorldPlan>,
        registry: &MaterialRegistry,
        data: &WorldgenData,
    ) -> Result<Self, WorldgenError> {
        let cfg = plan.config().clone();
        let seed = cfg.seed;
        let strata = Strata::new(
            seed,
            &data.geology,
            registry,
            (cfg.size_m.0 * 0.5, cfg.size_m.1 * 0.5),
        )?;
        let ctx = OreContext {
            plan: &plan,
            strata: &strata,
            data: &data.ores,
            registry,
        };
        let ores = OreIndex::build(&ctx)?;

        let host_mask = data
            .ores
            .ores
            .iter()
            .map(|o| {
                registry
                    .iter()
                    .map(|(_, m)| m.tags.iter().any(|t| o.host_tags.contains(t)))
                    .collect()
            })
            .collect();

        let biomes = data
            .biomes
            .biomes
            .iter()
            .map(|b: &BiomeData| {
                Ok(BiomeRt {
                    layers: cumulative(registry, "biomes.ron", &b.surface)?,
                    max_soil_slope: b.max_soil_slope,
                    snow_below_temp_k: b.snow_below_temp_k,
                    snow_depth_m: b.snow_depth_m,
                    patchable: !b.surface.is_empty()
                        && !data.biomes.soil_patches.except_biomes.contains(&b.name),
                    bushes: b
                        .berry_bushes
                        .as_ref()
                        .map(|bush| {
                            Ok::<_, WorldgenError>(BushRt {
                                voxel: voxel_of(registry, "biomes.ron", &bush.material)?,
                                cover: bush.cover,
                                cell_voxels: i32::from(bush.cell_voxels),
                                fill: bush.fill,
                                tall: bush.tall,
                                max_slope: bush.max_slope,
                            })
                        })
                        .transpose()?,
                    trees: b
                        .trees
                        .as_ref()
                        .map(|t| {
                            Ok::<_, WorldgenError>(TreeRt {
                                trunk: voxel_of(registry, "biomes.ron", &t.trunk_material)?,
                                foliage: voxel_of(registry, "biomes.ron", &t.foliage_material)?,
                                cover: t.cover,
                                cell_voxels: i32::from(t.cell_voxels),
                                min_height_voxels: (t.min_height_m / VOXEL_SIZE_M).round() as i32,
                                max_height_voxels: (t.max_height_m / VOXEL_SIZE_M).round() as i32,
                                crown_radius_voxels: (t.crown_radius_m / VOXEL_SIZE_M).ceil()
                                    as i32,
                                max_slope: t.max_slope,
                                form: t.shape,
                            })
                        })
                        .transpose()?,
                })
            })
            .collect::<Result<Vec<_>, WorldgenError>>()?;
        let max_tree_m = data
            .biomes
            .biomes
            .iter()
            .filter_map(|b| b.trees.as_ref())
            .fold(0.0f32, |m, t| m.max(t.max_height_m));
        let patches = data
            .biomes
            .soil_patches
            .patches
            .iter()
            .map(|p| {
                Ok(PatchRt {
                    conditions: p.conditions.clone(),
                    layers: cumulative(registry, "biomes.ron", &p.surface)?,
                    max_soil_slope: p.max_soil_slope,
                })
            })
            .collect::<Result<Vec<_>, WorldgenError>>()?;
        let beds = BedsRt {
            river: cumulative(registry, "biomes.ron", &data.biomes.beds.river)?,
            lake: cumulative(registry, "biomes.ron", &data.biomes.beds.lake)?,
            ocean_shallow: cumulative(registry, "biomes.ron", &data.biomes.beds.ocean_shallow)?,
            ocean_deep: cumulative(registry, "biomes.ron", &data.biomes.beds.ocean_deep)?,
            ocean_deep_below_m: data.biomes.beds.ocean_deep_below_m,
        };
        let alluvium = data
            .biomes
            .alluvium
            .by_slope
            .iter()
            .map(|(s, m)| Ok((*s, voxel_of(registry, "biomes.ron", m)?)))
            .collect::<Result<Vec<_>, WorldgenError>>()?;

        let caves = &data.geology.caves;
        let mut cave_factor = vec![caves.default_factor; registry.len()];
        for (name, f) in &caves.factors {
            if let Some(id) = registry.id_of(name) {
                cave_factor[id.index()] = *f;
            }
        }
        let cave_max_factor = cave_factor.iter().fold(0.0f32, |a, &b| a.max(b));
        let cave_ceiling_m = cave_ceiling(&plan, caves.roof_m, caves.water_roof_m);
        let groundwater_m = groundwater_table(&plan, caves.groundwater.gradient);

        let cliffs = Cliffs::new(&plan, &data.geology, registry, seed)?;
        let soil_props = registry
            .iter()
            .map(|(_, m)| {
                m.granular.as_ref().map(|g| SoilProps {
                    cohesion_pa: g.cohesion_dry_pa,
                    tan_phi: g.angle_of_repose_deg.to_radians().tan(),
                    unit_weight_n_m3: m.density_kg_m3 * GRAVITY_M_S2,
                })
            })
            .collect::<Vec<_>>();
        let granular = soil_props.iter().map(Option::is_some).collect();
        Ok(Self {
            strata,
            ores,
            ores_data: data.ores.clone(),
            host_mask,
            water: voxel_of(registry, "hydrology.ron", &data.hydrology.water_material)?,
            snow: voxel_of(registry, "biomes.ron", &data.biomes.snow_material)?,
            biomes,
            patches,
            patch_noise: simplex(
                seed,
                stream::SOIL_PATCH,
                data.biomes.soil_patches.frequency_per_m,
                Fractal::Fbm,
                2,
            ),
            groundwater_m,
            beds,
            alluvium,
            alluvium_min_depth_m: data.biomes.alluvium.min_depth_m,
            max_alluvium_m: data.hydrology.max_alluvium_m,
            cave_a: simplex(
                seed,
                stream::CAVE_A,
                caves.frequency_per_m,
                Fractal::None,
                1,
            ),
            cave_b: simplex(
                seed,
                stream::CAVE_B,
                caves.frequency_per_m,
                Fractal::None,
                1,
            ),
            cliffs_detail_scale: data.geology.cliffs.detail_scale,
            cave_threshold: caves.threshold,
            cave_factor,
            cave_max_factor,
            detail: simplex(seed, stream::DETAIL, 0.21, Fractal::Fbm, 4),
            edge_warp_x: simplex(seed, stream::EDGE_WARP_X, 0.09, Fractal::Fbm, 2),
            edge_warp_z: simplex(seed, stream::EDGE_WARP_Z, 0.09, Fractal::Fbm, 2),
            cave_ceiling_m,
            cliffs,
            soil_props,
            fs_min: data.biomes.stability.min_factor_of_safety,
            granular,
            chunks_xz: (
                (cfg.size_m.0 / (CHUNK_SIZE as f32 * VOXEL_SIZE_M)).floor() as i32,
                (cfg.size_m.1 / (CHUNK_SIZE as f32 * VOXEL_SIZE_M)).floor() as i32,
            ),
            chunks_y: (cfg.height_m / (CHUNK_SIZE as f32 * VOXEL_SIZE_M)).floor() as i32,
            max_tree_m,
            plan,
        })
    }

    /// Height of the tallest tree of any biome in metres. Terrain bounds used to decide that a
    /// chunk is air must add it, or the top of a tall crown is cut off flat.
    pub fn max_tree_m(&self) -> f32 {
        self.max_tree_m
    }

    /// The plan this generator reads.
    pub fn plan(&self) -> &Arc<WorldPlan> {
        &self.plan
    }

    /// All ore bodies of the world.
    pub fn ore_bodies(&self) -> &[OreBody] {
        self.ores.bodies()
    }

    /// Mass per ore kind (geometric body volume times bulk density).
    pub fn ore_tonnage(&self) -> Vec<OreTonnage> {
        self.ores.tonnage(&self.ores_data)
    }

    /// The material of the ground surface at the centre of every plan cell (x-fastest, same
    /// layout as the plan maps), for drawing distant terrain: the top soil, snow or bed layer
    /// the chunk generator would put there, or the rock of the local province where the soil
    /// is stripped. Water is not included (see [`PlanChunkSource::water_material`]).
    pub fn surface_material_grid(&self) -> Vec<u16> {
        let (w, h) = self.plan.cells();
        let cell = self.plan.config().plan_cell_m;
        (0..w * h)
            .into_par_iter()
            .map_init(Vec::new, |bounds, c| {
                let (xm, zm) = (((c % w) as f32 + 0.5) * cell, ((c / w) as f32 + 0.5) * cell);
                let (vx, vz) = (
                    (xm / VOXEL_SIZE_M).floor() as i32,
                    (zm / VOXEL_SIZE_M).floor() as i32,
                );
                let pos = ChunkPos::new(vx.div_euclid(CHUNK_SIZE), 0, vz.div_euclid(CHUNK_SIZE));
                let col = self.column(
                    pos,
                    vx.rem_euclid(CHUNK_SIZE) as usize,
                    vz.rem_euclid(CHUNK_SIZE) as usize,
                );
                // Just below the surface.
                let depth = 0.05;
                let n = usize::from(col.layer_count);
                let voxel = match col.layers[..n].iter().find(|l| depth < l.0) {
                    Some(l) => l.1,
                    None => {
                        let province = usize::from(col.province);
                        self.strata.bounds_into(province, col.variation, bounds);
                        self.strata
                            .rock_in(province, bounds, col.h_m - depth - col.fold_m)
                    }
                };
                voxel.material().0
            })
            .collect()
    }

    /// The material water columns are filled with.
    pub fn water_material(&self) -> cw_core::ids::MaterialId {
        self.water.material()
    }

    /// World extent in chunks `(x, y, z)`.
    pub fn size_chunks(&self) -> (i32, i32, i32) {
        (self.chunks_xz.0, self.chunks_y, self.chunks_xz.1)
    }

    /// Surface height in metres used for a column (exposed for tests and tools): the plan
    /// height, terraced where there are cliffs, plus the small detail noise.
    pub fn surface_height_m(&self, x_m: f32, z_m: f32) -> f32 {
        self.surface(x_m, z_m).h_m
    }

    /// Strength of a granular material as the stability limit sees it (`None` if the material
    /// is not granular).
    pub fn soil_props(&self, material: cw_core::ids::MaterialId) -> Option<SoilProps> {
        self.soil_props.get(material.index()).copied().flatten()
    }

    /// The configured smallest dry factor of safety of generated soils.
    pub fn min_factor_of_safety(&self) -> f32 {
        self.fs_min
    }

    /// Deepest overhang notch (metres) allowed in a rock province.
    pub fn notch_cap_m(&self, province: usize) -> f32 {
        self.cliffs.notch_cap_m(province)
    }

    /// The ground surface at a point: the plan height, terraced where there are cliffs, plus
    /// the small detail noise, and the soil that will cover it. The soil is resolved first
    /// because loose cohesionless soil limits the roughness of the surface (see
    /// [`DETAIL_GRADIENT_PER_M`]).
    fn surface(&self, x_m: f32, z_m: f32) -> Surface<'_> {
        let base = self.plan.height_m(x_m, z_m);
        let wl = self.plan.water_level_m(x_m, z_m);
        let slope = self.plan.slope(x_m, z_m);
        // Province and biome lookups use jittered coordinates to hide the 4 m plan staircase.
        let xs = x_m + EDGE_WARP_M * self.edge_warp_x.get_noise_2d(x_m, z_m);
        let zs = z_m + EDGE_WARP_M * self.edge_warp_z.get_noise_2d(x_m, z_m);
        let near_water = if wl.is_nan() {
            1.0
        } else {
            smoothstep(0.0, 1.5, base - wl)
        };
        let ter = self.cliffs.apply(x_m, z_m, base, slope, near_water, || {
            usize::from(self.plan.rock_id(xs, zs)).min(self.strata.len() - 1)
        });
        let biome =
            &self.biomes[usize::from(self.plan.biome_id(xs, zs)).min(self.biomes.len() - 1)];
        // A soil patch (wet hollow, gravelly slope, bare ground) replaces the biome's soil.
        let (soil, max_soil_slope) = match biome.patchable.then(|| {
            let moisture = self.plan.discharge_m3_s(x_m, z_m).max(1e-6).ln() - slope.max(0.01).ln();
            let noise = self.patch_noise.get_noise_2d(x_m, z_m);
            self.patches
                .iter()
                .find(|p| p.conditions.matches(slope, moisture, noise))
        }) {
            Some(Some(p)) => (&p.layers, p.max_soil_slope),
            _ => (&biome.layers, biome.max_soil_slope),
        };
        let mut amp = MAX_DETAIL_M
            * (0.35 + 0.65 * smoothstep(0.1, 0.7, slope))
            * near_water
            * (1.0 - ter.mask * (1.0 - self.cliffs_detail_scale));
        // Loose cohesionless soil (sand, gravel) rests at its angle of repose: the surface may
        // not be rougher than the margin left by the macro slope, or the grains would slide
        // as soon as the area is simulated. Where the macro slope alone exceeds the margin the
        // soil is removed and the rock keeps its relief.
        if let Some(p) = soil
            .first()
            .and_then(|&(_, v)| self.soil_props.get(v.material().index()).copied().flatten())
            && p.cohesion_pa <= 0.0
        {
            let margin = p.tan_phi / self.fs_min - slope;
            if margin > 0.0 {
                amp = amp.min(margin / DETAIL_GRADIENT_PER_M);
            }
        }
        Surface {
            h_m: ter.height_m + amp * self.detail.get_noise_2d(x_m, z_m),
            wl,
            ter,
            xs,
            zs,
            slope,
            soil,
            max_soil_slope,
            biome,
        }
    }

    /// Conservative test for chunks that are entirely air, using only plan cells.
    fn certainly_air(&self, pos: ChunkPos) -> bool {
        let cell = self.plan.config().plan_cell_m;
        let chunk_m = CHUNK_SIZE as f32 * VOXEL_SIZE_M;
        let (x0, z0) = (pos.0.x as f32 * chunk_m, pos.0.z as f32 * chunk_m);
        let y0 = pos.0.y as f32 * chunk_m;
        let (w, h) = self.plan.cells();
        let i0 = ((x0 / cell).floor() as i64 - 2).max(0) as usize;
        let i1 = (((x0 + chunk_m) / cell).floor() as i64 + 2).clamp(0, w as i64 - 1) as usize;
        let j0 = ((z0 / cell).floor() as i64 - 2).max(0) as usize;
        let j1 = (((z0 + chunk_m) / cell).floor() as i64 + 2).clamp(0, h as i64 - 1) as usize;
        let (hg, wg) = (self.plan.height_grid(), self.plan.water_grid());
        let mut top = f32::MIN;
        for j in j0..=j1 {
            for i in i0..=i1 {
                top = top.max(
                    hg.at(i, j) + MAX_DETAIL_M + 3.0 + self.cliffs.max_rise_m() + self.max_tree_m,
                );
                let wl = wg.at(i, j);
                if !wl.is_nan() {
                    top = top.max(wl);
                }
            }
        }
        y0 > top
    }

    fn column(&self, pos: ChunkPos, lx: usize, lz: usize) -> Column {
        let vx = pos.0.x * CHUNK_SIZE + lx as i32;
        let vz = pos.0.z * CHUNK_SIZE + lz as i32;
        let (xm, zm) = (
            (vx as f32 + 0.5) * VOXEL_SIZE_M,
            (vz as f32 + 0.5) * VOXEL_SIZE_M,
        );
        let sf = self.surface(xm, zm);
        let (h_m, wl, ter, xs, zs, slope) = (sf.h_m, sf.wl, sf.ter, sf.xs, sf.zs, sf.slope);
        let top_j = (h_m * 10.0 - 0.5).floor() as i32;
        let water_j = if wl.is_nan() {
            i32::MIN
        } else {
            (wl * 10.0 - 0.5).floor() as i32
        };
        let wet = water_j > top_j;

        let province = self.plan.rock_id(xs, zs).min(self.strata.len() as u8 - 1);
        // Soil is gone from cliff faces: the clearance fades in over the first part of the mask.
        let cliff_clear = 1.0 - smoothstep(0.02, 0.25, ter.mask);
        let fold_raw_m = self.strata.fold_raw_m(xm, zm);
        let fold_m = fold_raw_m * self.strata.fold_scale(usize::from(province))
            + self.strata.dip_m(usize::from(province), xm, zm);
        let variation = self.strata.column_variation(xm, zm);

        let mut layers = [(0.0f32, Voxel::AIR); MAX_LAYERS];
        let mut n = 0usize;
        let push = |layers: &mut [(f32, Voxel); MAX_LAYERS], n: &mut usize, end: f32, v: Voxel| {
            if *n < MAX_LAYERS && end > layers.get(n.wrapping_sub(1)).map_or(0.0, |l| l.0) {
                layers[*n] = (end, v);
                *n += 1;
            }
        };
        // The soil of the column as `(thickness m, voxel)`, limited below to a stable stack.
        let mut stack = [(0.0f32, Voxel::AIR); MAX_LAYERS];
        let mut ns = 0usize;
        if wet {
            let flags = self.plan.flags_at(xs, zs);
            let bed = if flags & FLAG_LAKE != 0 {
                &self.beds.lake
            } else if flags & FLAG_OCEAN != 0 {
                if wl - h_m >= self.beds.ocean_deep_below_m {
                    &self.beds.ocean_deep
                } else {
                    &self.beds.ocean_shallow
                }
            } else {
                &self.beds.river
            };
            let mut prev = 0.0f32;
            for &(end, v) in bed {
                if ns < MAX_LAYERS && end > prev {
                    stack[ns] = (end - prev, v);
                    ns += 1;
                }
                prev = end;
            }
            let (keep, scale) = self.stable_soil(&stack[..ns], slope);
            let mut depth = 0.0f32;
            for &(d, v) in &stack[..keep] {
                depth += d * scale;
                push(&mut layers, &mut n, depth, v);
            }
        } else {
            let (biome, soil, max_soil_slope) = (sf.biome, sf.soil, sf.max_soil_slope);
            let mut depth = 0.0f32;
            if let Some(limit) = biome.snow_below_temp_k {
                let t = self.plan.temperature_k(xm, zm);
                if t < limit {
                    let cover =
                        ((limit - t) / 5.0).clamp(0.2, 1.0) * (1.0 - smoothstep(0.6, 1.4, slope));
                    let d = biome.snow_depth_m * cover;
                    if d > 0.05 {
                        // Snow is judged on its own: it must not take the soil below with it.
                        let (keep, scale) = self.stable_soil(&[(d, self.snow)], slope);
                        if keep > 0 && d * scale > 0.05 {
                            depth += d * scale;
                            push(&mut layers, &mut n, depth, self.snow);
                        }
                    }
                }
            }
            let thin = (1.0 - slope / max_soil_slope).clamp(0.0, 1.0) * cliff_clear;
            let mut prev = 0.0f32;
            for &(end, v) in soil {
                let d = (end - prev) * thin;
                prev = end;
                if d > 0.02 && ns < MAX_LAYERS {
                    stack[ns] = (d, v);
                    ns += 1;
                }
            }
            let sed = self.plan.sediment_m(xm, zm).min(self.max_alluvium_m);
            if sed >= self.alluvium_min_depth_m && cliff_clear > 0.0 && ns < MAX_LAYERS {
                let v = self
                    .alluvium
                    .iter()
                    .find(|(min_slope, _)| slope >= *min_slope)
                    .map_or(self.alluvium[self.alluvium.len() - 1].1, |e| e.1);
                stack[ns] = (sed, v);
                ns += 1;
            }
            let (keep, scale) = self.stable_soil(&stack[..ns], slope);
            for &(d, v) in &stack[..keep] {
                if d * scale > 0.02 {
                    depth += d * scale;
                    push(&mut layers, &mut n, depth, v);
                }
            }
        }
        // Berry bushes (M6 task D): on dry ground of a biome that has them, not on snow, not
        // on cliffs or steep ground.
        let mut bush_height = 0u8;
        let mut bush = Voxel::AIR;
        if !wet
            && n > 0
            && cliff_clear >= 1.0
            && layers[0].1 != self.snow
            && let Some(b) = sf.biome.bushes.as_ref()
            && slope <= b.max_slope
        {
            bush_height = self.bush_height_at(b, vx, vz);
            bush = b.voxel;
        }
        let cell = self.plan.config().plan_cell_m;
        let (w, _) = self.plan.cells();
        let ci = ((xm / cell) as usize).min(w - 1);
        let cj = ((zm / cell) as usize).min(self.cave_ceiling_m.len() / w - 1);
        Column {
            h_m,
            top_j,
            water_j,
            ceiling_j: (self.cave_ceiling_m[cj * w + ci] * 10.0).floor() as i32,
            groundwater_j: (self.groundwater_m[cj * w + ci] * 10.0 - 0.5).floor() as i32,
            notch: if wet { None } else { ter.notch },
            variation,
            fold_m,
            fold_raw_m,
            province,
            layer_count: n as u8,
            layers,
            bush_height,
            bush,
            tree: None,
        }
    }

    /// The tree anchored in cell `(cx, cz)` of the grid of biome `biome_ix`, if the cell holds one
    /// and it can stand where the hash puts it: on dry ground of that biome, not on a cliff,
    /// bare rock, steep ground or snow.
    fn tree_anchor(&self, biome_ix: usize, t: &TreeRt, cx: i32, cz: i32) -> Option<TreeHit> {
        let seed = self.plan.config().seed;
        let unit = |h: u64| (h >> 11) as f64 / (1u64 << 53) as f64;
        let cell = cw_core::rng::derive_seed(
            seed,
            &[TREE_CELL_TAG, biome_ix as u64, cx as u64, cz as u64],
        );
        if unit(cell) >= f64::from(t.cover) {
            return None;
        }
        let shape = cw_core::rng::derive_seed(
            seed,
            &[TREE_SHAPE_TAG, biome_ix as u64, cx as u64, cz as u64],
        );
        let s = t.cell_voxels;
        let ax = cx * s + (shape & 0xFFFF) as i32 % s;
        let az = cz * s + ((shape >> 16) & 0xFFFF) as i32 % s;
        let (xm, zm) = (
            (ax as f32 + 0.5) * VOXEL_SIZE_M,
            (az as f32 + 0.5) * VOXEL_SIZE_M,
        );
        let size = self.plan.config().size_m;
        if xm < 0.0 || zm < 0.0 || xm >= size.0 || zm >= size.1 {
            return None;
        }
        let sf = self.surface(xm, zm);
        if !std::ptr::eq(sf.biome, &self.biomes[biome_ix]) || sf.slope > t.max_slope {
            return None;
        }
        let top_j = (sf.h_m * 10.0 - 0.5).floor() as i32;
        let water_j = if sf.wl.is_nan() {
            i32::MIN
        } else {
            (sf.wl * 10.0 - 0.5).floor() as i32
        };
        let cliff_clear = 1.0 - smoothstep(0.02, 0.25, sf.ter.mask);
        // Soil thins out on steep ground until the rock shows: no tree roots in bare rock.
        let soil = (1.0 - sf.slope / sf.max_soil_slope).clamp(0.0, 1.0) * cliff_clear;
        let snowy = sf
            .biome
            .snow_below_temp_k
            .is_some_and(|limit| self.plan.temperature_k(xm, zm) < limit);
        if water_j > top_j || cliff_clear < 1.0 || soil < 0.3 || snowy {
            return None;
        }
        let height = t.min_height_voxels
            + ((shape >> 32) as i32 & 0xFFFF) * (t.max_height_voxels - t.min_height_voxels)
                / 0xFFFF;
        let rv = (height * 3 / 10).max(3);
        let rh = (t.crown_radius_voxels * height / t.max_height_voxels.max(1)).max(2);
        Some(TreeHit {
            base_j: top_j + 1,
            ax,
            az,
            dx: 0,
            dz: 0,
            centre: (height - rv).max(2) as i16,
            rv: rv as i16,
            rh: rh as i16,
            trunk: t.trunk,
            foliage: t.foliage,
            shape,
            form: t.form,
        })
    }

    /// Marks the columns of chunk column `(cx, cz)` that a tree covers. Anchors are looked up
    /// in the global grid cells around the chunk, so a crown that hangs over a chunk border is
    /// drawn identically by both chunks; the nearest trunk wins where crowns overlap.
    fn place_trees(&self, cx: i32, cz: i32, columns: &mut [Column]) {
        let cs = CS as i32;
        let (x0, z0) = (cx * cs, cz * cs);
        for (bi, b) in self.biomes.iter().enumerate() {
            let Some(t) = &b.trees else { continue };
            let s = t.cell_voxels;
            let reach = t.crown_radius_voxels;
            for gz in (z0 - reach).div_euclid(s)..=(z0 + cs - 1 + reach).div_euclid(s) {
                for gx in (x0 - reach).div_euclid(s)..=(x0 + cs - 1 + reach).div_euclid(s) {
                    let Some(mut hit) = self.tree_anchor(bi, t, gx, gz) else {
                        continue;
                    };
                    let (ax, az) = (hit.ax, hit.az);
                    let rh = i32::from(hit.rh);
                    for vz in (az - rh).max(z0)..=(az + rh).min(z0 + cs - 1) {
                        for vx in (ax - rh).max(x0)..=(ax + rh).min(x0 + cs - 1) {
                            hit.dx = (vx - ax) as i16;
                            hit.dz = (vz - az) as i16;
                            let d2 = hit.distance2();
                            if d2 > rh * rh {
                                continue;
                            }
                            let col = &mut columns[((vz - z0) * cs + (vx - x0)) as usize];
                            if col.tree.as_ref().is_none_or(|h| d2 < h.distance2()) {
                                col.tree = Some(hit);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Height in voxels of the berry bush standing in the column of voxel `(vx, vz)`: a hash of
    /// the seed and the cell the column is in decides whether the cell holds a bush, a hash of
    /// the column whether it is filled and how tall.
    fn bush_height_at(&self, b: &BushRt, vx: i32, vz: i32) -> u8 {
        let seed = self.plan.config().seed;
        let unit = |h: u64| (h >> 11) as f64 / (1u64 << 53) as f64;
        let (cx, cz) = (vx.div_euclid(b.cell_voxels), vz.div_euclid(b.cell_voxels));
        let cell = cw_core::rng::derive_seed(seed, &[BUSH_CELL_TAG, cx as u64, cz as u64]);
        if unit(cell) >= f64::from(b.cover) {
            return 0;
        }
        let column = cw_core::rng::derive_seed(seed, &[BUSH_COLUMN_TAG, vx as u64, vz as u64]);
        if unit(column) >= f64::from(b.fill) {
            return 0;
        }
        // The same hash gives the height: its low bits are independent of the high ones.
        if unit(column.rotate_left(32)) < f64::from(b.tall) {
            2
        } else {
            1
        }
    }
}

impl PlanChunkSource {
    /// `(layers kept, thickness scale)` of a soil stack on ground of plan slope `slope`: the
    /// dry infinite-slope factor of safety of every layer boundary is at least the configured
    /// minimum (see the `stability` module).
    fn stable_soil(&self, stack: &[(f32, Voxel)], slope: f32) -> (usize, f32) {
        if stack.is_empty() {
            return (0, 0.0);
        }
        let mut layers = [Layer {
            thickness_m: 0.0,
            props: SoilProps {
                cohesion_pa: 0.0,
                tan_phi: 0.0,
                unit_weight_n_m3: 0.0,
            },
        }; MAX_LAYERS];
        for (l, &(d, v)) in layers.iter_mut().zip(stack) {
            // A non-granular material in a soil stack (a data error) is treated as rock.
            let props = self
                .soil_props
                .get(v.material().index())
                .copied()
                .flatten()
                .unwrap_or(SoilProps {
                    cohesion_pa: 1.0e9,
                    tan_phi: 1.0,
                    unit_weight_n_m3: 2.0e4,
                });
            *l = Layer {
                thickness_m: d,
                props,
            };
        }
        stable_stack(&layers[..stack.len()], slope, self.fs_min)
    }
}

/// Fills `lat` with `amp * noise3` at the lattice nodes of the chunk (absolute positions).
fn fill_lattice(noise: &FastNoiseLite, pos: ChunkPos, amp: f32, lat: &mut [f32; LATTICE_LEN]) {
    let o = pos.0 * CHUNK_SIZE;
    for c in 0..LATTICE_N {
        for b in 0..LATTICE_N {
            for a in 0..LATTICE_N {
                let p = [
                    (o.x as f32 + (a * LATTICE_STEP) as f32) * VOXEL_SIZE_M,
                    (o.y as f32 + (b * LATTICE_STEP) as f32) * VOXEL_SIZE_M,
                    (o.z as f32 + (c * LATTICE_STEP) as f32) * VOXEL_SIZE_M,
                ];
                lat[(c * LATTICE_N + b) * LATTICE_N + a] =
                    amp * noise.get_noise_3d(p[0], p[1], p[2]);
            }
        }
    }
}

/// Per-axis interpolation table: lattice cell and weight of each voxel centre.
fn axis_weights() -> [(usize, f32); CS] {
    std::array::from_fn(|l| {
        (
            l / LATTICE_STEP,
            ((l % LATTICE_STEP) as f32 + 0.5) / LATTICE_STEP as f32,
        )
    })
}

#[inline]
fn trilinear(lat: &[f32; LATTICE_LEN], x: (usize, f32), y: (usize, f32), z: (usize, f32)) -> f32 {
    let at = |a: usize, b: usize, c: usize| lat[(c * LATTICE_N + b) * LATTICE_N + a];
    let (xi, xt) = x;
    let (yi, yt) = y;
    let (zi, zt) = z;
    let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let c00 = l(at(xi, yi, zi), at(xi + 1, yi, zi), xt);
    let c10 = l(at(xi, yi + 1, zi), at(xi + 1, yi + 1, zi), xt);
    let c01 = l(at(xi, yi, zi + 1), at(xi + 1, yi, zi + 1), xt);
    let c11 = l(at(xi, yi + 1, zi + 1), at(xi + 1, yi + 1, zi + 1), xt);
    l(l(c00, c10, yt), l(c01, c11, yt), zt)
}

/// Lowest elevation (m) up to which caves may reach in each plan cell: the minimum terrain in
/// a 5 x 5 neighbourhood minus the roof, with the thicker roof near any water.
fn cave_ceiling(plan: &WorldPlan, roof_m: f32, water_roof_m: f32) -> Vec<f32> {
    let (w, h) = plan.cells();
    let (hg, wg) = (plan.height_grid(), plan.water_grid());
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(j, row)| {
        for (i, o) in row.iter_mut().enumerate() {
            let mut m = f32::MAX;
            for dj in -2i64..=2 {
                for di in -2i64..=2 {
                    let (ii, jj) = (i as i64 + di, j as i64 + dj);
                    let height = hg.at_clamped(ii, jj);
                    let wet = !wg.at_clamped(ii, jj).is_nan();
                    m = m.min(height - if wet { water_roof_m } else { roof_m });
                }
            }
            *o = m;
        }
    });
    out
}

/// Water table per plan cell: the highest water surface reaching the cell, falling by
/// `gradient` per metre of distance (two chamfer sweeps; `f32::MIN` where none reaches). With a
/// zero gradient only the cells holding open water have a table.
fn groundwater_table(plan: &WorldPlan, gradient: f32) -> Vec<f32> {
    let (w, h) = plan.cells();
    let wg = plan.water_grid();
    let mut g: Vec<f32> = (0..w * h)
        .map(|c| {
            let v = wg.at(c % w, c / w);
            if v.is_nan() { f32::MIN } else { v }
        })
        .collect();
    if gradient <= 0.0 {
        return g;
    }
    let cell = plan.config().plan_cell_m;
    let (straight, diagonal) = (gradient * cell, gradient * cell * std::f32::consts::SQRT_2);
    let relax = |g: &mut Vec<f32>, c: usize, i: i64, j: i64, drop: f32| {
        if i >= 0 && j >= 0 && (i as usize) < w && (j as usize) < h {
            let n = g[j as usize * w + i as usize];
            if n > f32::MIN / 2.0 {
                g[c] = g[c].max(n - drop);
            }
        }
    };
    for j in 0..h as i64 {
        for i in 0..w as i64 {
            let c = j as usize * w + i as usize;
            relax(&mut g, c, i - 1, j, straight);
            relax(&mut g, c, i - 1, j - 1, diagonal);
            relax(&mut g, c, i, j - 1, straight);
            relax(&mut g, c, i + 1, j - 1, diagonal);
        }
    }
    for j in (0..h as i64).rev() {
        for i in (0..w as i64).rev() {
            let c = j as usize * w + i as usize;
            relax(&mut g, c, i + 1, j, straight);
            relax(&mut g, c, i + 1, j + 1, diagonal);
            relax(&mut g, c, i, j + 1, straight);
            relax(&mut g, c, i - 1, j + 1, diagonal);
        }
    }
    g
}

impl PlanChunkSource {
    fn in_world(&self, pos: ChunkPos) -> bool {
        let p = pos.0;
        p.x >= 0
            && p.y >= 0
            && p.z >= 0
            && p.x < self.chunks_xz.0
            && p.z < self.chunks_xz.1
            && p.y < self.chunks_y
    }

    /// The 32 x 32 column descriptions shared by every chunk of chunk column `(cx, cz)`, with
    /// the strata boundaries of each column.
    fn chunk_columns(&self, cx: i32, cz: i32) -> ColumnSet {
        let pos = ChunkPos::new(cx, 0, cz);
        let mut columns: Vec<Column> = (0..CS * CS)
            .map(|c| self.column(pos, c % CS, c / CS))
            .collect();
        self.place_trees(cx, cz, &mut columns);
        let stride = self.strata.max_bounds();
        let mut bounds = vec![0.0f32; CS * CS * stride];
        let mut scratch = Vec::with_capacity(stride);
        for (c, col) in columns.iter().enumerate() {
            self.strata
                .bounds_into(usize::from(col.province), col.variation, &mut scratch);
            bounds[c * stride..c * stride + scratch.len()].copy_from_slice(&scratch);
        }
        ColumnSet {
            columns,
            bounds,
            stride,
        }
    }

    /// Generates one chunk from the precomputed `set` of its chunk column.
    fn generate_with_columns(&self, pos: ChunkPos, set: &ColumnSet) -> Option<Chunk> {
        let columns = &set.columns[..];
        let base_j = pos.0.y * CHUNK_SIZE;
        let top_of_chunk_j = base_j + CHUNK_SIZE - 1;

        let highest = columns
            .iter()
            .map(|c| c.top_j.max(c.water_j))
            .max()
            .unwrap_or(i32::MIN);
        // A bush stands on the surface and reaches into the chunk above the last solid voxel.
        let bush_top = columns
            .iter()
            .filter(|c| c.bush_height > 0)
            .map(|c| c.top_j + i32::from(c.bush_height))
            .max()
            .unwrap_or(i32::MIN);
        let tree_top = columns
            .iter()
            .filter_map(|c| c.tree.as_ref().map(TreeHit::top_j))
            .max()
            .unwrap_or(i32::MIN);
        if highest.max(bush_top).max(tree_top) < base_j {
            return None;
        }
        let max_ceiling = columns
            .iter()
            .map(|c| c.ceiling_j)
            .max()
            .unwrap_or(i32::MIN);

        let w3 = axis_weights();
        let mut bed_lat = [0.0f32; LATTICE_LEN];
        let use_bedding = self.strata.bedding_amplitude_m > 0.0 && base_j <= highest;
        let mut warp_range = [(0.0f32, 0.0f32); CELLS * CELLS];
        if use_bedding {
            fill_lattice(
                &self.strata.bedding,
                pos,
                self.strata.bedding_amplitude_m,
                &mut bed_lat,
            );
            warp_range = lattice_column_ranges(&bed_lat);
        }

        // Dense buffer laid out [z][x][y] so each column is contiguous.
        let mut buf = vec![Voxel::AIR; CS * CS * CS];
        for lz in 0..CS {
            for lx in 0..CS {
                let col = &columns[lz * CS + lx];
                let out = &mut buf[(lz * CS + lx) * CS..(lz * CS + lx + 1) * CS];
                let warp = ColumnWarp {
                    lat: use_bedding.then_some(&bed_lat),
                    range: warp_range[(lz / LATTICE_STEP) * CELLS + lx / LATTICE_STEP],
                    weights: (w3[lx], w3[lz]),
                    w3y: &w3,
                };
                let at = (lz * CS + lx) * set.stride;
                let n = self.strata.bounds_len(usize::from(col.province));
                self.fill_column(col, base_j, out, &warp, &set.bounds[at..at + n]);
                if let Some((lo, hi)) = col.notch {
                    self.carve_notch(lo, hi, base_j, out);
                }
                if let Some(t) = &col.tree {
                    place_tree(t, base_j, out);
                }
                for k in 1..=i32::from(col.bush_height) {
                    let j = col.top_j + k;
                    if (base_j..base_j + CS as i32).contains(&j)
                        && out[(j - base_j) as usize] == Voxel::AIR
                    {
                        out[(j - base_j) as usize] = col.bush;
                    }
                }
            }
        }

        self.stamp_ores(pos, columns, &mut buf);
        if base_j <= max_ceiling {
            self.carve_caves(pos, columns, &mut buf, max_ceiling.min(top_of_chunk_j));
        }

        let mut bricks: Vec<Brick> = Vec::with_capacity(cw_core::consts::CHUNK_BRICK_VOLUME);
        let mut arr: BrickArray = [Voxel::AIR; cw_core::consts::BRICK_VOLUME];
        let bs = BRICK_SIZE as usize;
        let nb = CHUNK_BRICKS as usize;
        for bz in 0..nb {
            for by in 0..nb {
                for bx in 0..nb {
                    for lz in 0..bs {
                        for lx in 0..bs {
                            let col = ((bz * bs + lz) * CS + bx * bs + lx) * CS + by * bs;
                            let row = &buf[col..col + bs];
                            let dst = (lz * bs * bs) + lx;
                            for (ly, v) in row.iter().enumerate() {
                                arr[dst + ly * bs] = *v;
                            }
                        }
                    }
                    bricks.push(Brick::from_array(&arr));
                }
            }
        }
        let bricks: [Brick; cw_core::consts::CHUNK_BRICK_VOLUME] = bricks.try_into().ok()?;
        let chunk = Chunk::from_bricks(bricks);
        if chunk.is_all_air() {
            None
        } else {
            Some(chunk)
        }
    }

    /// Removes the rock voxels between heights `lo` and `hi` (metres) from a column: the
    /// undercut under an overhang. Granular matter is never carved (it cannot hold a roof).
    fn carve_notch(&self, lo: f32, hi: f32, base_j: i32, out: &mut [Voxel]) {
        let first = (lo * 10.0 - 0.5).floor() as i32 + 1;
        let last = (hi * 10.0 - 0.5).ceil() as i32 - 1;
        for j in first.max(base_j)..=last.min(base_j + CS as i32 - 1) {
            let slot = &mut out[(j - base_j) as usize];
            if !self
                .granular
                .get(slot.material().index())
                .copied()
                .unwrap_or(false)
            {
                *slot = Voxel::AIR;
            }
        }
    }

    /// Fills the voxels of one column of the chunk at `base_j`: water or air above the
    /// terrain, the soil layers, then rock. Gives exactly what evaluating every voxel with the
    /// layer search and the strata lookup would; the rock part is filled as a run when the
    /// bedding warp cannot move any voxel across a layer boundary.
    fn fill_column(
        &self,
        col: &Column,
        base_j: i32,
        out: &mut [Voxel],
        warp: &ColumnWarp,
        bounds: &[f32],
    ) {
        // Above the terrain.
        let solid_top = (col.top_j - base_j).min(CS as i32 - 1);
        let above_from = (solid_top + 1).max(0) as usize;
        if col.water_j >= base_j + above_from as i32 {
            let water_top = ((col.water_j - base_j) as usize).min(CS - 1);
            out[above_from..=water_top].fill(self.water);
        }
        if solid_top < 0 {
            return;
        }
        let n = usize::from(col.layer_count);
        let layers = &col.layers[..n];
        // Soil layers from the surface down until the depth passes the last layer.
        let mut rock_top = None;
        for ly in (0..=solid_top as usize).rev() {
            let y_m = ((base_j + ly as i32) as f32 + 0.5) * VOXEL_SIZE_M;
            let depth = col.h_m - y_m;
            match layers.iter().find(|l| depth < l.0) {
                Some(l) => out[ly] = l.1,
                None => {
                    rock_top = Some(ly);
                    break;
                }
            }
        }
        let Some(rock_top) = rock_top else { return };
        let y_lo = (base_j as f32 + 0.5) * VOXEL_SIZE_M;
        let y_hi = ((base_j + rock_top as i32) as f32 + 0.5) * VOXEL_SIZE_M;
        let province = usize::from(col.province);
        // Bounds of the warp over everything that can influence this column (padded for the
        // rounding of the interpolation).
        let (w_min, w_max) = if warp.lat.is_some() {
            (warp.range.0 - WARP_PAD_M, warp.range.1 + WARP_PAD_M)
        } else {
            (0.0, 0.0)
        };
        if let Some(v) = self.strata.rock_uniform_in(
            province,
            bounds,
            (y_lo - col.fold_m) - w_max,
            (y_hi - col.fold_m) - w_min,
        ) {
            out[..=rock_top].fill(v);
            return;
        }
        for (ly, slot) in out.iter_mut().enumerate().take(rock_top + 1) {
            let y_m = ((base_j + ly as i32) as f32 + 0.5) * VOXEL_SIZE_M;
            let w = match warp.lat {
                Some(lat) => trilinear(lat, warp.weights.0, warp.w3y[ly], warp.weights.1),
                None => 0.0,
            };
            *slot = self.strata.rock_in(province, bounds, y_m - col.fold_m - w);
        }
    }
}

impl ChunkSource for PlanChunkSource {
    fn generate_chunk(&self, pos: ChunkPos) -> Option<Chunk> {
        if !self.in_world(pos) || self.certainly_air(pos) {
            return None;
        }
        let set = self.chunk_columns(pos.0.x, pos.0.z);
        self.generate_with_columns(pos, &set)
    }

    fn generate_column_chunks(
        &self,
        cx: i32,
        cz: i32,
        ys: &[i32],
        sink: &mut dyn FnMut(ChunkPos, Option<Chunk>),
    ) {
        let mut columns: Option<ColumnSet> = None;
        for &y in ys {
            let pos = ChunkPos::new(cx, y, cz);
            if !self.in_world(pos) || self.certainly_air(pos) {
                sink(pos, None);
                continue;
            }
            let columns = columns.get_or_insert_with(|| self.chunk_columns(cx, cz));
            sink(pos, self.generate_with_columns(pos, columns));
        }
    }
}

/// Writes the voxels of `t` that fall in the chunk starting at voxel row `base_j` into the
/// column `out`, only where the column is air (terrain beside a tree is never overwritten).
///
/// Shape: a tall tree (at least 7 m) has a 2 x 2 trunk for the lower third of its trunk that
/// narrows to 1 x 1; the crown is an ellipsoid whose horizontal radius varies by layer (three voxels
/// thick) and by patch of columns (two by two), between 70 and 100 % of the full radius, so
/// the silhouette has lobes. Everything is a pure function of the tree and the column offset,
/// so crowns match across chunk borders.
fn place_tree(t: &TreeHit, base_j: i32, out: &mut [Voxel]) {
    let mut put = |j: i32, v: Voxel| {
        if (base_j..base_j + CS as i32).contains(&j) && out[(j - base_j) as usize] == Voxel::AIR {
            out[(j - base_j) as usize] = v;
        }
    };
    let (dx, dz) = (i32::from(t.dx), i32::from(t.dz));
    let (c, rv, rh) = (i32::from(t.centre), i32::from(t.rv), i32::from(t.rh));
    let height = c + rv;
    let on_trunk = dx == 0 && dz == 0;
    let thick = height >= 70;
    if on_trunk {
        for o in 0..=c {
            put(t.base_j + o, t.trunk);
        }
    } else if thick && (0..=1).contains(&dx) && (0..=1).contains(&dz) {
        // The wider foot starts one voxel low so it meets ground that falls away.
        for o in -1..=c / 3 {
            put(t.base_j + o, t.trunk);
        }
    }
    let d2 = dx * dx + dz * dz;
    if t.form == TreeShape::Conifer {
        place_conifer_crown(t, d2, &mut put);
        return;
    }
    for o in c - rv..=c + rv {
        let dy = o - c;
        let layer = lobe_hash(t.shape, o.div_euclid(3), 1, 1) as i32;
        // Radius factor 0.70..=1.00 in 1/256 steps (`f` of 256), on the horizontal radius only,
        // so the axis of the crown stays solid and every layer is one connected blob.
        let f = 179 + layer * 77 / 255;
        let r2 =
            (rh * rh * (rv * rv - dy * dy)) as f32 * (f * f) as f32 / (65_536.0 * (rv * rv) as f32);
        let in_core = d2 as f32 <= r2;
        // A side lobe per group of five layers: a disc of half the radius, centred half a
        // radius out, so it overlaps the core and the crown stays connected.
        let dir = (lobe_hash(t.shape, o.div_euclid(5), 2, 2) % 8) as usize;
        let r = r2.sqrt();
        let (sx, sz) = (
            (0.5 * r * LOBE_DIRS[dir].0).round() as i32,
            (0.5 * r * LOBE_DIRS[dir].1).round() as i32,
        );
        let (ex, ez) = (dx - sx, dz - sz);
        let in_lobe = (4 * (ex * ex + ez * ez)) as f32 <= r2 && r2 >= 4.0;
        if (in_core || in_lobe) && !(on_trunk && o <= c) {
            put(t.base_j + o, t.foliage);
        }
    }
}

/// Layers per whorl of a conifer crown.
const WHORL_LAYERS: i32 = 6;

/// The crown of a conifer at squared plan distance `d2` from its trunk: a cone from 30 % of the
/// tree's height to a one-voxel tip, built of whorls of [`WHORL_LAYERS`] layers. Within a whorl
/// the disc narrows towards the top, so each whorl is a flared skirt below a step in the
/// silhouette; each whorl's width varies by up to 40 % with the tree's shape hash. Every layer is
/// a filled disc around the trunk axis and the axis is solid up to the tip, so the crown is one
/// connected piece, and it is a pure function of the tree and the column offset (so it matches
/// across chunk borders).
fn place_conifer_crown(t: &TreeHit, d2: i32, put: &mut impl FnMut(i32, Voxel)) {
    let height = i32::from(t.centre) + i32::from(t.rv);
    let first = (height * 3 / 10).max(1);
    let span = (height - first).max(1) as f32;
    for o in first..=height {
        let up = height - o;
        let whorl = up / WHORL_LAYERS;
        let phase = (up % WHORL_LAYERS) as f32 / (WHORL_LAYERS - 1) as f32;
        // The lowest layer of a whorl is the widest (1.0), the top one 0.55 of that.
        let skirt = 0.55 + 0.45 * phase;
        let width = 0.6 + 0.4 * lobe_hash(t.shape, whorl, 3, 3) as f32 / 255.0;
        let cone = f32::from(t.rh) * up as f32 / span;
        let r = cone * skirt * width;
        if d2 as f32 <= r * r {
            put(t.base_j + o, t.foliage);
        }
    }
}

/// Unit directions of the crown side lobes.
const LOBE_DIRS: [(f32, f32); 8] = [
    (1.0, 0.0),
    (0.707, 0.707),
    (0.0, 1.0),
    (-0.707, 0.707),
    (-1.0, 0.0),
    (-0.707, -0.707),
    (0.0, -1.0),
    (0.707, -0.707),
];

/// Lattice cells per chunk axis.
const CELLS: usize = CS / LATTICE_STEP;

/// Bedding warp of one voxel column: the lattice, its extremes around the column and the
/// interpolation weights.
struct ColumnWarp<'a> {
    lat: Option<&'a [f32; LATTICE_LEN]>,
    /// Smallest and largest lattice value that can influence any voxel of the column.
    range: (f32, f32),
    /// Interpolation `(cell, weight)` of the column along x and z.
    weights: ((usize, f32), (usize, f32)),
    /// Interpolation along y for each voxel.
    w3y: &'a [(usize, f32); CS],
}

/// Padding in metres of the warp bounds (covers float rounding of the trilinear blend).
const WARP_PAD_M: f32 = 1e-4;

/// Smallest and largest value of the lattice nodes around each lattice column (`x`, `z` cell,
/// all `y` levels), indexed `[cell_z * CELLS + cell_x]`.
fn lattice_column_ranges(lat: &[f32; LATTICE_LEN]) -> [(f32, f32); CELLS * CELLS] {
    let mut out = [(0.0f32, 0.0f32); CELLS * CELLS];
    for cz in 0..CELLS {
        for cx in 0..CELLS {
            let (mut lo, mut hi) = (f32::MAX, f32::MIN);
            for c in cz..=cz + 1 {
                for b in 0..LATTICE_N {
                    for a in cx..=cx + 1 {
                        let v = lat[(c * LATTICE_N + b) * LATTICE_N + a];
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
            }
            out[cz * CELLS + cx] = (lo, hi);
        }
    }
    out
}

impl PlanChunkSource {
    fn stamp_ores(&self, pos: ChunkPos, columns: &[Column], buf: &mut [Voxel]) {
        let chunk_m = CHUNK_SIZE as f32 * VOXEL_SIZE_M;
        let (x0, y0, z0) = (
            pos.0.x as f32 * chunk_m,
            pos.0.y as f32 * chunk_m,
            pos.0.z as f32 * chunk_m,
        );
        let bodies = self.ores.query(x0, z0, x0 + chunk_m, z0 + chunk_m);
        for b in bodies {
            if b.y_range[1] < y0 || b.y_range[0] > y0 + chunk_m {
                continue;
            }
            let mask = &self.host_mask[b.kind];
            for lz in 0..CS {
                for lx in 0..CS {
                    let col = &columns[lz * CS + lx];
                    let (xm, zm) = (
                        x0 + (lx as f32 + 0.5) * VOXEL_SIZE_M,
                        z0 + (lz as f32 + 0.5) * VOXEL_SIZE_M,
                    );
                    if !b.overlaps_xz(xm, zm, xm, zm) {
                        continue;
                    }
                    for ly in 0..CS {
                        let slot = &mut buf[(lz * CS + lx) * CS + ly];
                        if !mask.get(slot.material().index()).copied().unwrap_or(false) {
                            continue;
                        }
                        let ym = y0 + (ly as f32 + 0.5) * VOXEL_SIZE_M;
                        if b.contains(xm, ym, zm, col.fold_raw_m) {
                            *slot = b.voxel;
                        }
                    }
                }
            }
        }
    }

    fn carve_caves(&self, pos: ChunkPos, columns: &[Column], buf: &mut [Voxel], max_j: i32) {
        let mut la = [0.0f32; LATTICE_LEN];
        let mut lb = [0.0f32; LATTICE_LEN];
        fill_lattice(&self.cave_a, pos, 1.0, &mut la);
        fill_lattice(&self.cave_b, pos, 1.0, &mut lb);
        let w3 = axis_weights();
        let base_j = pos.0.y * CHUNK_SIZE;
        let thr_max = self.cave_threshold * self.cave_max_factor;
        let bs = BRICK_SIZE as usize;
        let cells_per_brick = bs / LATTICE_STEP;
        for bz in 0..CS / bs {
            for by in 0..CS / bs {
                for bx in 0..CS / bs {
                    // Cheap rejection: over the 3 x 3 x 3 lattice nodes touching the brick, one
                    // of the two noise fields keeps one sign with magnitude above the maximum
                    // threshold, so no voxel can be in a tube.
                    let (mut min_a, mut max_a, mut min_b, mut max_b) =
                        (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
                    for c in bz * cells_per_brick..=(bz + 1) * cells_per_brick {
                        for b in by * cells_per_brick..=(by + 1) * cells_per_brick {
                            for a in bx * cells_per_brick..=(bx + 1) * cells_per_brick {
                                let i = (c * LATTICE_N + b) * LATTICE_N + a;
                                min_a = min_a.min(la[i]);
                                max_a = max_a.max(la[i]);
                                min_b = min_b.min(lb[i]);
                                max_b = max_b.max(lb[i]);
                            }
                        }
                    }
                    let clear = |lo: f32, hi: f32| lo >= thr_max || hi <= -thr_max;
                    if clear(min_a, max_a) || clear(min_b, max_b) {
                        continue;
                    }
                    for lz in bz * bs..(bz + 1) * bs {
                        for lx in bx * bs..(bx + 1) * bs {
                            let col = &columns[lz * CS + lx];
                            for ly in by * bs..(by + 1) * bs {
                                let j = base_j + ly as i32;
                                if j > max_j.min(col.ceiling_j) {
                                    break;
                                }
                                let slot = &mut buf[(lz * CS + lx) * CS + ly];
                                let factor = self
                                    .cave_factor
                                    .get(slot.material().index())
                                    .copied()
                                    .unwrap_or(0.0);
                                if factor <= 0.0 {
                                    continue;
                                }
                                let thr = self.cave_threshold * factor;
                                let a = trilinear(&la, w3[lx], w3[ly], w3[lz]);
                                if a.abs() >= thr {
                                    continue;
                                }
                                let b = trilinear(&lb, w3[lx], w3[ly], w3[lz]);
                                if b.abs() < thr {
                                    // Below the water table a cave is flooded.
                                    *slot = if j <= col.groundwater_j {
                                        self.water
                                    } else {
                                        Voxel::AIR
                                    };
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
