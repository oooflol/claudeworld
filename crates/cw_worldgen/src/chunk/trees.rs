//! Procedural forest trees: places `cw_flora` plants on a global grid and stamps them into chunks.
//!
//! The ground is cut into cells per biome; a hash of the cell decides whether it holds a tree,
//! where it stands, which species it is and how far it has grown. The grown tree is a pure
//! function of `(biome, cell)`, so it is cached in a small bounded cache: a hit or a miss never
//! changes the voxels, and every chunk that a crown overlaps stamps the identical tree.

use super::{CS, PlanChunkSource};
use crate::data::TreeData;
use crate::error::WorldgenError;
use crate::noise::smoothstep;
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::coords::ChunkPos;
use cw_core::glam::IVec3;
use cw_core::ids::MaterialId;
use cw_data::{MaterialRegistry, PlantMorphology, PlantRegistry};
use cw_flora::{EnvFactors, PlantMaterials, generate_skeleton, plant_extent, voxelize};
use cw_voxel::Voxel;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, OnceLock, PoisonError};

/// Stream tags of the hashes that place the trees.
const TREE_CELL_TAG: u64 = 0x7472_6565_0001;
const TREE_SHAPE_TAG: u64 = 0x7472_6565_0002;
const TREE_SEED_TAG: u64 = 0x7472_6565_0003;

/// Trees kept in the cache before the oldest is dropped.
const CACHE_CAPACITY: usize = 512;
/// Tree-less cells remembered before the list is reset.
const EMPTY_CAPACITY: usize = 1 << 16;
/// Horizontal reach of a tree as a share of its mature height (a wide crown of an oak or willow
/// plus the lean of its leader).
const REACH_PER_HEIGHT: f32 = 0.65;
/// Margin above the mature height in metres (leader lean, foliage above the tip).
const HEIGHT_MARGIN_M: f32 = 1.5;
/// Voxels a trunk root is extended downwards into air.
const ROOT_DEPTH: i32 = 2;

/// One species of a biome's tree list, resolved.
struct SpeciesRt {
    /// Index of the species in the `PlantRegistry` (its `SpeciesId`).
    species_index: u16,
    morph: PlantMorphology,
    mats: PlantMaterials,
    /// Cumulative weight share, the last entry is 1.
    cumulative: f32,
    /// Crown proportions of the real tree, measured once from a reference skeleton.
    shape: CrownShape,
}

/// Crown proportions of a species, as shares of the tree height.
#[derive(Clone, Copy, Debug)]
struct CrownShape {
    /// Widest horizontal reach of the foliage from the trunk axis.
    radius_per_height: f32,
    /// Height where the foliage starts.
    foliage_start_per_height: f32,
}

/// Seed and growth of the reference tree the crown proportions are measured on.
const CALIBRATION_SEED: u64 = 0x5EED;
const CALIBRATION_GROWTH_T: f32 = 0.85;

impl CrownShape {
    /// Grows a reference tree of `morph` and measures its crown against its height.
    fn measure(morph: &PlantMorphology) -> Self {
        let sk = generate_skeleton(
            morph,
            CALIBRATION_SEED,
            CALIBRATION_GROWTH_T,
            EnvFactors::default(),
        );
        let height = sk.height_m.max(0.1);
        let mut reach = 0.0f32;
        let mut start = sk.height_m;
        for seg in &sk.segments {
            if seg.end_m.y >= sk.crown_base_m {
                reach = reach.max(seg.end_m.x.hypot(seg.end_m.z));
            }
            if seg.is_terminal {
                start = start.min(seg.end_m.y);
            }
        }
        Self {
            radius_per_height: (reach + morph.foliage_cluster_radius_m) / height,
            foliage_start_per_height: (start.max(sk.crown_base_m) / height).clamp(0.0, 0.95),
        }
    }
}

/// Trees of a biome, resolved (see [`crate::data::TreeData`]).
pub(super) struct TreeRt {
    species: Vec<SpeciesRt>,
    cover: f32,
    cell_voxels: i32,
    min_growth_t: f32,
    max_growth_t: f32,
    max_slope: f32,
    /// How far (voxels) the crown of any species of this biome reaches from its trunk.
    reach_voxels: i32,
    /// Height of the tallest mature tree of this biome in metres.
    max_height_m: f32,
}

impl TreeRt {
    /// Resolves the species of `t` against the plant data: each must exist, have a morphology and
    /// resolvable materials.
    pub(super) fn new(
        t: &TreeData,
        biome: &str,
        plants: &PlantRegistry,
        mats: &MaterialRegistry,
    ) -> Result<Self, WorldgenError> {
        let bad = |message: String| WorldgenError::InvalidData {
            file: "biomes.ron",
            message: format!("{biome}: {message}"),
        };
        let total: f32 = t.species.iter().map(|(_, w)| w).sum();
        let mut acc = 0.0;
        let mut species = Vec::with_capacity(t.species.len());
        for (name, weight) in &t.species {
            let id = plants
                .id_of(name)
                .ok_or_else(|| bad(format!("tree species `{name}` is not in plants.ron")))?;
            let sp = plants
                .get(id)
                .ok_or_else(|| bad(format!("tree species `{name}` is not in plants.ron")))?;
            let morph = sp
                .morphology
                .clone()
                .ok_or_else(|| bad(format!("tree species `{name}` has no morphology")))?;
            let resolved = PlantMaterials::resolve(sp, mats)
                .ok_or_else(|| bad(format!("tree species `{name}` has unknown materials")))?;
            acc += weight / total;
            let shape = CrownShape::measure(&morph);
            species.push(SpeciesRt {
                species_index: id.0,
                morph,
                shape,
                mats: resolved,
                cumulative: acc,
            });
        }
        let max_height_m = species
            .iter()
            .fold(0.0f32, |m, s| m.max(s.morph.max_height_m));
        Ok(Self {
            species,
            cover: t.cover,
            cell_voxels: t.cell_voxels,
            min_growth_t: t.min_growth_t,
            max_growth_t: t.max_growth_t,
            max_slope: t.max_slope,
            reach_voxels: (max_height_m * REACH_PER_HEIGHT / VOXEL_SIZE_M).ceil() as i32,
            max_height_m,
        })
    }

    /// Foliage material of a distant-terrain cell when this biome has forest cover on a dry,
    /// snow-free slope of `slope` and the cell's coin flip `u` in `[0, 1)` falls under the cover
    /// (it also picks the species). Drives the ground/foliage colour mix only.
    pub(super) fn far_foliage(&self, slope: f32, u: f32) -> Option<MaterialId> {
        if slope > self.max_slope || u >= self.cover {
            return None;
        }
        let w = u / self.cover;
        self.species
            .iter()
            .find(|s| w <= s.cumulative)
            .or_else(|| self.species.last())
            .map(|s| s.mats.foliage.material())
    }

    /// Continuous canopy height in metres above the ground for a distant-terrain cell on a dry,
    /// snow-free slope of `slope` (0 above `max_slope`): the species-weighted mean tree height at
    /// mid growth, scaled by the cover and a growth jitter `v` in `[0, 1)`. Independent of the
    /// per-cell cover coin flip, so dense forests form a continuous undulating blanket.
    pub(super) fn far_canopy_height_m(&self, slope: f32, v: f32) -> f32 {
        if slope > self.max_slope {
            return 0.0;
        }
        let mut prev = 0.0;
        let mut mean_m = 0.0;
        for s in &self.species {
            mean_m += (s.cumulative - prev) * s.morph.max_height_m;
            prev = s.cumulative;
        }
        let mid_growth_t = 0.5 * (self.min_growth_t + self.max_growth_t);
        mean_m * mid_growth_t * smoothstep(0.10, 0.55, self.cover) * (0.75 + 0.25 * v)
    }
}

/// Height in metres of the tallest tree any biome can grow, with the margin for the leader.
pub(super) fn max_tree_m<'a>(trees: impl Iterator<Item = &'a TreeRt>) -> f32 {
    trees.fold(0.0f32, |m, t| m.max(t.max_height_m + HEIGHT_MARGIN_M))
}

/// A grown tree: its voxels relative to the anchor plus its absolute bounds.
pub(super) struct CachedTree {
    /// Voxel just above the ground at the trunk.
    pub anchor: IVec3,
    /// Lowest voxel the tree can occupy (absolute, roots included).
    pub min_vox: IVec3,
    /// Highest voxel the tree can occupy (absolute).
    pub max_vox: IVec3,
    /// Material of the wood (the first voxel of the list); `None` for an empty tree.
    pub wood_mat: Option<MaterialId>,
    /// Materials of the tree's foliage and fruit, which its wood may replace.
    pub soft_mats: Vec<MaterialId>,
    /// Voxels relative to `anchor`, wood first.
    pub voxels: Vec<(IVec3, Voxel)>,
}

/// A cache slot: filled once by whichever thread gets to it first, so concurrent chunks that
/// need the same tree grow it once.
type TreeSlot = Arc<OnceLock<Option<Arc<CachedTree>>>>;

/// Bounded cache of grown trees by `(biome, cell x, cell z)`. Slots are dropped oldest first;
/// cells that turned out to hold no tree are remembered separately so they neither evict grown
/// trees nor get re-evaluated.
#[derive(Default)]
pub(super) struct TreeCache {
    map: HashMap<(u32, i32, i32), TreeSlot>,
    order: VecDeque<(u32, i32, i32)>,
    empty: HashSet<(u32, i32, i32)>,
}

impl TreeCache {
    /// The slot of `key`, or `None` if the cell is known to hold no tree.
    fn slot(&mut self, key: (u32, i32, i32)) -> Option<TreeSlot> {
        if self.empty.contains(&key) {
            return None;
        }
        if let Some(slot) = self.map.get(&key) {
            return Some(slot.clone());
        }
        let slot = TreeSlot::default();
        self.map.insert(key, slot.clone());
        self.order.push_back(key);
        while self.map.len() > CACHE_CAPACITY {
            let Some(old) = self.order.pop_front() else {
                break;
            };
            self.map.remove(&old);
        }
        Some(slot)
    }

    /// Records that cell `key` holds no tree.
    fn mark_empty(&mut self, key: (u32, i32, i32)) {
        self.map.remove(&key);
        if self.empty.len() >= EMPTY_CAPACITY {
            self.empty.clear();
        }
        self.empty.insert(key);
    }
}

/// Where a tree of a grid cell stands (see `tree_anchor`).
struct TreeAnchor {
    /// Anchor voxel column.
    ax: i32,
    az: i32,
    /// Anchor in world metres (voxel centre).
    xm: f32,
    zm: f32,
    /// Shape hash: anchor offset, species pick and growth.
    shape: u64,
}

/// The ground, species and growth of a tree that can stand at its anchor.
struct TreeSite<'t> {
    ground_m: f32,
    top_j: i32,
    soil: f32,
    elev_m: f32,
    species: &'t SpeciesRt,
    growth_t: f32,
}

/// A distant tree reduced to what a box proxy needs. Stands exactly where the voxel tree of the
/// same cell grows (see [`PlanChunkSource::tree_proxies_in_radius`]).
#[derive(Clone, Debug, PartialEq)]
pub struct TreeProxy {
    /// Ground contact point in world metres `(x, ground height, z)`.
    pub anchor_m: [f32; 3],
    /// Total height in metres, as `cw_flora` grows it.
    pub height_m: f32,
    /// Fraction of the height where the live crown starts.
    pub crown_start_frac: f32,
    /// Horizontal crown radius in metres.
    pub crown_radius_m: f32,
    /// Trunk radius at the base in metres.
    pub trunk_radius_m: f32,
    /// Whether the crown is conical (a single dominant leader), else rounded.
    pub conical: bool,
    /// Material of the trunk (the foliage's if the species has no woody stem).
    pub trunk_material: MaterialId,
    /// Material of the foliage.
    pub foliage_material: MaterialId,
    /// Index of the species in the `PlantRegistry` (its `SpeciesId`).
    pub species_index: u16,
    /// Deterministic per-tree seed (yaw, lobe offsets, box ids).
    pub seed: u32,
}

/// Apical dominance from which a crown counts as conical.
const CONICAL_APICAL: f32 = 0.6;
/// Trunk base radius as a share of the height (before the root flare).
const TRUNK_RADIUS_PER_HEIGHT: f32 = 0.016;

/// Reduces a tree to a proxy from its species data, with the height and crown base `cw_flora`
/// grows for this environment.
fn proxy_of(sp: &SpeciesRt, site: &TreeSite, anchor: &TreeAnchor, env: EnvFactors) -> TreeProxy {
    let m = &sp.morph;
    let ext = plant_extent(m, site.growth_t, &env);
    let conical = m.apical_dominance >= CONICAL_APICAL;
    TreeProxy {
        anchor_m: [anchor.xm, site.ground_m, anchor.zm],
        height_m: ext.height_m,
        crown_start_frac: (ext.crown_base_m / ext.height_m).max(sp.shape.foliage_start_per_height),
        crown_radius_m: sp.shape.radius_per_height * ext.height_m,
        trunk_radius_m: TRUNK_RADIUS_PER_HEIGHT * ext.height_m * (0.5 + 0.5 * m.root_flare),
        conical,
        trunk_material: sp.mats.trunk.unwrap_or(sp.mats.foliage).material(),
        foliage_material: sp.mats.foliage.material(),
        species_index: sp.species_index,
        seed: (anchor.shape >> 16) as u32 ^ (anchor.shape as u32).rotate_left(7),
    }
}

/// Maps a hash to `[0, 1)`.
fn unit(h: u64) -> f64 {
    (h >> 11) as f64 / (1u64 << 53) as f64
}

impl PlanChunkSource {
    /// Hash that decides whether cell `(gx, gz)` of the grid of biome `biome_ix` holds a tree.
    fn tree_cell_unit(&self, biome_ix: usize, gx: i32, gz: i32) -> f64 {
        let seed = self.plan.config().seed;
        unit(cw_core::rng::derive_seed(
            seed,
            &[TREE_CELL_TAG, biome_ix as u64, gx as u64, gz as u64],
        ))
    }

    /// Fraction of the 8 cells around `(gx, gz)` that hold a tree (a cheap hash check: whether
    /// the tree can stand there is not looked at).
    fn tree_crowding(&self, biome_ix: usize, t: &TreeRt, gx: i32, gz: i32) -> f32 {
        let mut n = 0;
        for dz in -1..=1 {
            for dx in -1..=1 {
                if (dx, dz) != (0, 0)
                    && self.tree_cell_unit(biome_ix, gx + dx, gz + dz) < f64::from(t.cover)
                {
                    n += 1;
                }
            }
        }
        n as f32 / 8.0
    }

    /// Where the tree of cell `(gx, gz)` stands, if the cell holds one at all and the anchor lies
    /// inside the world: the cheap hash checks, with no terrain lookup.
    fn tree_anchor(&self, biome_ix: usize, t: &TreeRt, gx: i32, gz: i32) -> Option<TreeAnchor> {
        if self.tree_cell_unit(biome_ix, gx, gz) >= f64::from(t.cover) {
            return None;
        }
        let seed = self.plan.config().seed;
        let shape = cw_core::rng::derive_seed(
            seed,
            &[TREE_SHAPE_TAG, biome_ix as u64, gx as u64, gz as u64],
        );
        let s = t.cell_voxels;
        let ax = gx * s + (shape & 0xFFFF) as i32 % s;
        let az = gz * s + ((shape >> 16) & 0xFFFF) as i32 % s;
        let (xm, zm) = (
            (ax as f32 + 0.5) * VOXEL_SIZE_M,
            (az as f32 + 0.5) * VOXEL_SIZE_M,
        );
        let size = self.plan.config().size_m;
        if xm < 0.0 || zm < 0.0 || xm >= size.0 || zm >= size.1 {
            return None;
        }
        Some(TreeAnchor {
            ax,
            az,
            xm,
            zm,
            shape,
        })
    }

    /// Whether the tree at `anchor` can stand there (on dry ground of its biome, not on a cliff,
    /// bare rock, steep ground or snow) and, if so, its ground, species and growth.
    fn tree_site<'t>(
        &self,
        biome_ix: usize,
        t: &'t TreeRt,
        anchor: &TreeAnchor,
    ) -> Option<TreeSite<'t>> {
        let (xm, zm) = (anchor.xm, anchor.zm);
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
        let soil = self.soil_fraction(&sf, cliff_clear);
        let snowy = sf
            .biome
            .snow_below_temp_k
            .is_some_and(|limit| self.plan.temperature_k(xm, zm) < limit);
        if water_j > top_j || cliff_clear < 1.0 || soil < 0.3 || snowy {
            return None;
        }

        let pick = ((anchor.shape >> 32) & 0xFFFF) as f32 / 65_536.0;
        let species = t
            .species
            .iter()
            .find(|s| pick < s.cumulative)
            .or(t.species.last())?;
        let u = ((anchor.shape >> 48) & 0xFFFF) as f32 / 65_536.0;
        let growth_t = t.min_growth_t + u * (t.max_growth_t - t.min_growth_t);
        Some(TreeSite {
            ground_m: sf.h_m,
            top_j,
            soil,
            elev_m: sf.h_m - self.plan.config().sea_level_m,
            species,
            growth_t,
        })
    }

    /// The environment a tree of cell `(gx, gz)` grows in.
    fn tree_env(
        &self,
        biome_ix: usize,
        t: &TreeRt,
        (gx, gz): (i32, i32),
        anchor: &TreeAnchor,
        site: &TreeSite,
        with_slope: bool,
    ) -> EnvFactors {
        let slope = if with_slope {
            let h = |dx: f32, dz: f32| self.surface(anchor.xm + dx, anchor.zm + dz).h_m;
            [h(0.5, 0.0) - h(-0.5, 0.0), h(0.0, 0.5) - h(0.0, -0.5)]
        } else {
            [0.0; 2]
        };
        EnvFactors {
            crowding: self.tree_crowding(biome_ix, t, gx, gz),
            wind_m_s: [(1.5 + 0.015 * site.elev_m.max(0.0)).min(8.0), 0.4],
            slope,
            vigor: 0.7 + 0.3 * site.soil.clamp(0.0, 1.0),
        }
    }

    /// Grows the tree of cell `(gx, gz)` of biome `biome_ix`, if the cell holds one and it can
    /// stand where the hash puts it: on dry ground of that biome, not on a cliff, bare rock,
    /// steep ground or snow.
    fn grow_tree(&self, biome_ix: usize, t: &TreeRt, gx: i32, gz: i32) -> Option<CachedTree> {
        let anchor = self.tree_anchor(biome_ix, t, gx, gz)?;
        let site = self.tree_site(biome_ix, t, &anchor)?;
        let env = self.tree_env(biome_ix, t, (gx, gz), &anchor, &site, true);
        let seed = self.plan.config().seed;
        let skeleton_seed = cw_core::rng::derive_seed(
            seed,
            &[TREE_SEED_TAG, biome_ix as u64, gx as u64, gz as u64],
        );
        Some(build_tree(
            site.species,
            skeleton_seed,
            site.growth_t,
            env,
            IVec3::new(anchor.ax, site.top_j + 1, anchor.az),
        ))
    }

    /// Every tree within `max_radius_m` (horizontally) of `center_m = (x, z)` as a cheap
    /// [`TreeProxy`], without growing it: the same hash, anchor and site checks as
    /// [`Self::grow_tree`], so each proxy stands exactly where the voxel tree stands once its
    /// chunk loads. Trees whose anchor chunk column `(cx, cz)` satisfies `skip_loaded` are left
    /// out. Ordered by biome, then cell row, then cell column (deterministic).
    pub fn tree_proxies_in_radius(
        &self,
        center_m: (f32, f32),
        max_radius_m: f32,
        skip_loaded: impl Fn(i32, i32) -> bool + Sync,
    ) -> Vec<TreeProxy> {
        use rayon::prelude::*;
        let cs = CS as i32;
        let mut out = Vec::new();
        for (bi, b) in self.biomes.iter().enumerate() {
            let Some(t) = &b.trees else { continue };
            let s = t.cell_voxels;
            let cell_m = s as f32 * VOXEL_SIZE_M;
            let lo = |c: f32| ((c - max_radius_m) / cell_m).floor() as i32;
            let hi = |c: f32| ((c + max_radius_m) / cell_m).floor() as i32;
            // A cell can hold an anchor anywhere inside it: reject cells wholly outside the circle.
            let reach = max_radius_m + cell_m * std::f32::consts::SQRT_2;
            let rows: Vec<i32> = (lo(center_m.1)..=hi(center_m.1)).collect();
            // Rows run in parallel; collecting keeps the row order, so the result is deterministic.
            let per_row: Vec<Vec<TreeProxy>> = rows
                .par_iter()
                .map(|&gz| {
                    let mut row = Vec::new();
                    for gx in lo(center_m.0)..=hi(center_m.0) {
                        let mid = ((gx as f32 + 0.5) * cell_m, (gz as f32 + 0.5) * cell_m);
                        let (dx, dz) = (mid.0 - center_m.0, mid.1 - center_m.1);
                        if dx * dx + dz * dz > reach * reach {
                            continue;
                        }
                        let Some(anchor) = self.tree_anchor(bi, t, gx, gz) else {
                            continue;
                        };
                        let (dx, dz) = (anchor.xm - center_m.0, anchor.zm - center_m.1);
                        if dx * dx + dz * dz > max_radius_m * max_radius_m
                            || skip_loaded(anchor.ax.div_euclid(cs), anchor.az.div_euclid(cs))
                        {
                            continue;
                        }
                        let Some(site) = self.tree_site(bi, t, &anchor) else {
                            continue;
                        };
                        let env = self.tree_env(bi, t, (gx, gz), &anchor, &site, false);
                        row.push(proxy_of(site.species, &site, &anchor, env));
                    }
                    row
                })
                .collect();
            out.extend(per_row.into_iter().flatten());
        }
        out
    }

    /// Whether a tree that can stand has its trunk within `radius_m` (horizontally) of
    /// `(x_m, z_m)`: the same hash, anchor and site checks as [`Self::grow_tree`], no growing.
    pub(super) fn tree_trunk_near(&self, x_m: f32, z_m: f32, radius_m: f32) -> bool {
        for (bi, b) in self.biomes.iter().enumerate() {
            let Some(t) = &b.trees else { continue };
            let cell_m = t.cell_voxels as f32 * VOXEL_SIZE_M;
            let range = |c: f32| {
                ((c - radius_m) / cell_m).floor() as i32..=((c + radius_m) / cell_m).floor() as i32
            };
            for gz in range(z_m) {
                for gx in range(x_m) {
                    let Some(anchor) = self.tree_anchor(bi, t, gx, gz) else {
                        continue;
                    };
                    if (anchor.xm - x_m).hypot(anchor.zm - z_m) <= radius_m
                        && self.tree_site(bi, t, &anchor).is_some()
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// The tree of cell `(gx, gz)` from the cache, grown on a miss. Cheap hash + anchor-distance
    /// checks run before touching the cache or growing, and only actual trees are cached.
    fn cached_tree(
        &self,
        biome_ix: usize,
        t: &TreeRt,
        gx: i32,
        gz: i32,
        x0: i32,
        z0: i32,
    ) -> Option<Arc<CachedTree>> {
        if self.tree_cell_unit(biome_ix, gx, gz) >= f64::from(t.cover) {
            return None;
        }
        let seed = self.plan.config().seed;
        let shape = cw_core::rng::derive_seed(
            seed,
            &[TREE_SHAPE_TAG, biome_ix as u64, gx as u64, gz as u64],
        );
        let s = t.cell_voxels;
        let ax = gx * s + (shape & 0xFFFF) as i32 % s;
        let az = gz * s + ((shape >> 16) & 0xFFFF) as i32 % s;
        let pick = ((shape >> 32) & 0xFFFF) as f32 / 65_536.0;
        let species = t
            .species
            .iter()
            .find(|sp| pick < sp.cumulative)
            .or(t.species.last())?;
        let u = ((shape >> 48) & 0xFFFF) as f32 / 65_536.0;
        let growth_t = t.min_growth_t + u * (t.max_growth_t - t.min_growth_t);
        let max_r = (species.morph.max_height_m * growth_t.powf(0.85) * REACH_PER_HEIGHT
            / VOXEL_SIZE_M)
            .ceil() as i32
            + 12;
        let cs = CS as i32;
        if ax + max_r < x0 || ax - max_r >= x0 + cs || az + max_r < z0 || az - max_r >= z0 + cs {
            return None;
        }
        let key = (biome_ix as u32, gx, gz);
        let lock = || {
            self.tree_cache
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
        };
        let slot = lock().slot(key)?;
        let tree = slot
            .get_or_init(|| self.grow_tree(biome_ix, t, gx, gz).map(Arc::new))
            .clone();
        if tree.is_none() {
            lock().mark_empty(key);
        }
        tree
    }

    /// The trees that overlap chunk column `(cx, cz)`, in the order they are stamped: by biome,
    /// then cell row, then cell column. Cells are searched out to the crown reach of the biome,
    /// so a crown over a chunk border is seen by every chunk it overlaps.
    pub(super) fn trees_near(&self, cx: i32, cz: i32) -> Vec<Arc<CachedTree>> {
        let cs = CS as i32;
        let (x0, z0) = (cx * cs, cz * cs);
        let mut out = Vec::new();
        for (bi, b) in self.biomes.iter().enumerate() {
            let Some(t) = &b.trees else { continue };
            let (s, reach) = (t.cell_voxels, t.reach_voxels);
            for gz in (z0 - reach).div_euclid(s)..=(z0 + cs - 1 + reach).div_euclid(s) {
                for gx in (x0 - reach).div_euclid(s)..=(x0 + cs - 1 + reach).div_euclid(s) {
                    if let Some(tree) = self.cached_tree(bi, t, gx, gz, x0, z0)
                        && tree.min_vox.x < x0 + cs
                        && tree.max_vox.x >= x0
                        && tree.min_vox.z < z0 + cs
                        && tree.max_vox.z >= z0
                    {
                        out.push(tree);
                    }
                }
            }
        }
        out
    }
}

/// Grows one tree with its base at `anchor` and rasterizes it.
fn build_tree(
    s: &SpeciesRt,
    seed: u64,
    growth_t: f32,
    env: EnvFactors,
    anchor: IVec3,
) -> CachedTree {
    let skeleton = generate_skeleton(&s.morph, seed, growth_t, env);
    let voxels = voxelize(&s.morph, &skeleton, s.mats, seed, growth_t);
    let (mut lo, mut hi) = (IVec3::ZERO, IVec3::ZERO);
    for &(p, _) in &voxels {
        (lo, hi) = (lo.min(p), hi.max(p));
    }
    let wood_mat = voxels.first().map(|&(_, v)| v.material());
    let mut soft_mats: Vec<MaterialId> = Vec::new();
    for &(_, v) in &voxels {
        if Some(v.material()) != wood_mat && !soft_mats.contains(&v.material()) {
            soft_mats.push(v.material());
        }
    }
    CachedTree {
        anchor,
        min_vox: anchor + lo - IVec3::new(0, ROOT_DEPTH, 0),
        max_vox: anchor + hi,
        wood_mat,
        soft_mats,
        voxels,
    }
}

/// Stamps `trees` (in order) into the chunk buffer `buf`, laid out `[z][x][y]`. Wood replaces air
/// and the tree's own foliage and fruit; foliage and fruit only fill air, so terrain is never
/// overwritten. The lowest wood voxels also grow [`ROOT_DEPTH`] voxels down into air so a trunk
/// on a slope never floats.
pub(super) fn stamp_trees(trees: &[Arc<CachedTree>], pos: ChunkPos, buf: &mut [Voxel]) {
    let cs = CS as i32;
    let origin = pos.0 * cs;
    for tree in trees {
        if tree.max_vox.y < origin.y || tree.min_vox.y >= origin.y + cs {
            continue;
        }
        let put = |buf: &mut [Voxel], p: IVec3, v: Voxel, is_wood: bool| {
            let l = tree.anchor + p - origin;
            if l.cmplt(IVec3::ZERO).any() || l.cmpge(IVec3::splat(cs)).any() {
                return;
            }
            let at = (l.z * cs + l.x) as usize * CS + l.y as usize;
            let there = buf[at];
            if there.is_air() || is_wood && tree.soft_mats.contains(&there.material()) {
                buf[at] = v;
            }
        };
        for &(p, v) in &tree.voxels {
            let is_wood = Some(v.material()) == tree.wood_mat;
            put(buf, p, v, is_wood);
            if is_wood && p.y == 0 {
                for down in 1..=ROOT_DEPTH {
                    put(buf, p - IVec3::new(0, down, 0), v, false);
                }
            }
        }
    }
}
