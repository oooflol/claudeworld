//! Feeds the smooth renderer's instanced trees in world mode.
//!
//! Every tree within [`SMOOTH_TREE_RADIUS_M`] of the camera comes from
//! [`PlanChunkSource::tree_proxies_in_radius`] (the same placement as the voxel trees, whether
//! or not their chunk is loaded). The proxy list is rescanned when the camera has moved
//! [`REBUILD_MOVE_M`], and every [`CHOP_CHECK_INTERVAL`] the trees whose chunks are loaded are
//! checked against the voxels: a tree whose trunk base is no longer wood or foliage was chopped
//! and is left out.

use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::{DVec3, Vec3};
use cw_core::ids::MaterialId;
use cw_data::{MaterialRegistry, PlantRegistry};
use cw_render_smooth::{MaterialTable, SmoothRenderer, SmoothTreeInstance, TreeDetailTier};
use cw_voxel::VoxelWorld;
use cw_worldgen::{PlanChunkSource, TreeProxy};
use std::collections::BTreeSet;
use std::time::{Duration, Instant};

/// Radius around the camera in which trees are drawn, metres.
pub const SMOOTH_TREE_RADIUS_M: f32 = 900.0;
/// Most trees kept, nearest first.
pub const MAX_SMOOTH_TREES: usize = 12_000;
/// Horizontal camera movement that triggers a rescan, metres.
const REBUILD_MOVE_M: f64 = 24.0;
/// Time between checks for chopped trees.
const CHOP_CHECK_INTERVAL: Duration = Duration::from_millis(200);

/// A standing tree that a detached body may turn out to be (ADR 0009).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FellTarget {
    /// Stable key of the tree (its seed and anchor).
    pub key: u64,
    /// Ground anchor, world metres.
    pub anchor_m: Vec3,
    /// Height.
    pub height_m: f32,
    /// Yaw of the drawn tree.
    pub yaw: f32,
    /// Trunk radius at the base.
    pub trunk_radius_m: f32,
    /// Trunk and foliage materials.
    pub materials: [MaterialId; 2],
    /// Species index (botanical mesh).
    pub species_index: u16,
    /// The tree's seed.
    pub seed: u32,
    /// Linear RGB of the trunk and of the foliage.
    pub trunk_color: [f32; 3],
    /// Linear RGB of the foliage.
    pub foliage_color: [f32; 3],
}

/// Key of a tree: its seed and its anchor column.
pub fn tree_key(seed: u32, anchor_m: [f32; 3]) -> u64 {
    let col = |m: f32| ((m / VOXEL_SIZE_M).floor() as i32 as u32) as u64;
    (u64::from(seed) << 32) ^ (col(anchor_m[0]) << 16) ^ col(anchor_m[2]).rotate_left(40)
}

impl FellTarget {
    fn of(i: &SmoothTreeInstance, trunk: MaterialId, foliage: MaterialId) -> Self {
        Self {
            key: tree_key(i.seed, i.anchor_m),
            anchor_m: Vec3::from(i.anchor_m),
            height_m: i.height_m,
            yaw: i.yaw,
            trunk_radius_m: i.trunk_radius_m,
            materials: [trunk, foliage],
            species_index: i.species_index,
            seed: i.seed,
            trunk_color: i.trunk_color,
            foliage_color: i.foliage_color,
        }
    }
}

/// The cached tree list and what was last handed to the renderer.
pub struct SmoothTreeFeed {
    table: MaterialTable,
    proxies: Vec<TreeProxy>,
    /// Per proxy: still standing.
    alive: Vec<bool>,
    /// Felled trees (drawn as bodies and stumps instead).
    hidden: BTreeSet<u64>,
    /// Bumped by a rescan: the fell targets changed.
    pub revision: u64,
    scanned_at: Option<DVec3>,
    checked_at: Instant,
    /// Milliseconds the last scan took.
    pub last_scan_ms: f64,
}

/// Deterministic hash of `seed` to `[0, 1)`.
fn unit(seed: u32) -> f32 {
    let mut h = seed.wrapping_mul(0x9E37_79B9) ^ 0x68E3_1DA4;
    h = (h ^ (h >> 16)).wrapping_mul(0x85EB_CA6B);
    h = (h ^ (h >> 13)).wrapping_mul(0xC2B2_AE35);
    h ^= h >> 16;
    (h >> 8) as f32 / (1u32 << 24) as f32
}

impl SmoothTreeFeed {
    /// An empty feed that reads material colours from `table`.
    pub fn new(table: MaterialTable) -> Self {
        Self {
            table,
            proxies: Vec::new(),
            alive: Vec::new(),
            hidden: BTreeSet::new(),
            revision: 0,
            scanned_at: None,
            checked_at: Instant::now(),
            last_scan_ms: 0.0,
        }
    }

    /// Rescans and re-checks as needed and pushes the tree list to `renderer` when it changed.
    pub fn update(
        &mut self,
        camera_m: DVec3,
        source: &PlanChunkSource,
        world: &VoxelWorld,
        renderer: &mut SmoothRenderer,
    ) {
        let rescan = self
            .scanned_at
            .is_none_or(|at| (camera_m - at).truncate().length() > REBUILD_MOVE_M);
        if rescan {
            let started = Instant::now();
            let mut proxies = source.tree_proxies_in_radius(
                (camera_m.x as f32, camera_m.z as f32),
                SMOOTH_TREE_RADIUS_M,
                |_, _| false,
            );
            if proxies.len() > MAX_SMOOTH_TREES {
                let d2 = |p: &TreeProxy| {
                    let (dx, dz) = (
                        p.anchor_m[0] - camera_m.x as f32,
                        p.anchor_m[2] - camera_m.z as f32,
                    );
                    dx * dx + dz * dz
                };
                proxies.sort_by(|a, b| d2(a).total_cmp(&d2(b)));
                proxies.truncate(MAX_SMOOTH_TREES);
            }
            self.last_scan_ms = started.elapsed().as_secs_f64() * 1000.0;
            tracing::debug!(
                trees = proxies.len(),
                scan_ms = format!("{:.2}", self.last_scan_ms),
                "smooth trees rescanned"
            );
            self.proxies = proxies;
            self.alive.clear();
            self.revision += 1;
            self.scanned_at = Some(camera_m);
        } else if self.checked_at.elapsed() < CHOP_CHECK_INTERVAL {
            return;
        }
        self.checked_at = Instant::now();
        let alive: Vec<bool> = self
            .proxies
            .iter()
            .map(|p| {
                !self.chopped(p, world) && !self.hidden.contains(&tree_key(p.seed, p.anchor_m))
            })
            .collect();
        if alive == self.alive {
            return;
        }
        self.alive = alive;
        let instances: Vec<SmoothTreeInstance> = self
            .proxies
            .iter()
            .zip(&self.alive)
            .filter(|(_, alive)| **alive)
            .map(|(p, _)| self.instance(p))
            .collect();
        renderer.set_trees(&instances);
    }

    /// Hides the felled trees (they are drawn as bodies and stumps).
    pub fn set_hidden(&mut self, hidden: &BTreeSet<u64>) {
        if *hidden != self.hidden {
            self.hidden = hidden.clone();
            // Forces the next update to push the list.
            self.alive.clear();
            self.checked_at = Instant::now() - CHOP_CHECK_INTERVAL;
        }
    }

    /// The standing trees as fell targets.
    pub fn targets(&self) -> Vec<FellTarget> {
        self.proxies
            .iter()
            .map(|p| FellTarget::of(&self.instance(p), p.trunk_material, p.foliage_material))
            .collect()
    }

    /// Whether the voxels at the base of the tree's trunk are loaded and hold no tree material.
    fn chopped(&self, p: &TreeProxy, world: &VoxelWorld) -> bool {
        let voxel = |v: f32| (v / VOXEL_SIZE_M).floor() as i32;
        let (vx, vy, vz) = (
            voxel(p.anchor_m[0]),
            voxel(p.anchor_m[1]),
            voxel(p.anchor_m[2]),
        );
        let ys = vy - 1..=vy + 2;
        let chunk = |y: i32| {
            ChunkPos::new(
                vx.div_euclid(CHUNK_SIZE),
                y.div_euclid(CHUNK_SIZE),
                vz.div_euclid(CHUNK_SIZE),
            )
        };
        // A tree whose base is not (fully) loaded stands: nothing to check it against.
        if !ys.clone().all(|y| world.is_loaded(chunk(y))) {
            return false;
        }
        !ys.into_iter().any(|y| {
            let v = world.get(VoxelPos::new(vx, y, vz));
            self.table.is_tree_material(v.material().index())
        })
    }

    fn instance(&self, p: &TreeProxy) -> SmoothTreeInstance {
        SmoothTreeInstance {
            anchor_m: p.anchor_m,
            yaw: unit(p.seed) * std::f32::consts::TAU,
            height_m: p.height_m,
            crown_start_frac: p.crown_start_frac,
            crown_radius_m: p.crown_radius_m,
            trunk_radius_m: p.trunk_radius_m,
            trunk_color: self.table.entry(p.trunk_material.index()).color,
            foliage_color: self.table.entry(p.foliage_material.index()).color,
            conical: p.conical,
            seed: p.seed,
            species_index: p.species_index,
        }
    }
}

/// Grows the botanical species meshes of `plants` in the renderer at `tier`.
pub fn init_botanical(
    renderer: &mut SmoothRenderer,
    queue: &wgpu::Queue,
    plants: &PlantRegistry,
    materials: &MaterialRegistry,
    tier: TreeDetailTier,
) {
    renderer.set_tree_tier(queue, tier);
    renderer.init_species(queue, plants, materials);
}

/// The Lab's showcase plants as fell targets (trees with a trunk material only).
pub fn lab_targets(
    plants: &PlantRegistry,
    materials: &MaterialRegistry,
    table: &MaterialTable,
) -> Vec<FellTarget> {
    lab_instances(plants, materials, table)
        .iter()
        .filter_map(|i| {
            let sp = plants.get(cw_data::SpeciesId(i.species_index))?;
            let trunk = materials.id_of(sp.trunk_material.as_deref()?)?;
            let foliage = materials.id_of(&sp.foliage_material)?;
            Some(FellTarget::of(i, trunk, foliage))
        })
        .collect()
}

/// The Lab's showcase plants as smooth tree instances, coloured from their species materials.
pub fn lab_instances(
    plants: &PlantRegistry,
    materials: &MaterialRegistry,
    table: &MaterialTable,
) -> Vec<SmoothTreeInstance> {
    let colour = |name: &str| {
        materials
            .id_of(name)
            .map_or([0.4; 3], |id| table.entry(id.index()).color)
    };
    cw_worldgen::showcase_sites(plants)
        .into_iter()
        .filter_map(|site| {
            let sp = plants.get(cw_data::SpeciesId(site.species_index))?;
            let morph = sp.morphology.as_ref()?;
            let foliage = colour(&sp.foliage_material);
            Some(SmoothTreeInstance {
                anchor_m: site.anchor_m,
                yaw: unit(site.seed) * std::f32::consts::TAU,
                height_m: site.height_m,
                crown_start_frac: site.crown_start_frac,
                crown_radius_m: site.crown_radius_m,
                trunk_radius_m: site.trunk_radius_m,
                trunk_color: sp.trunk_material.as_deref().map_or(foliage, colour),
                foliage_color: foliage,
                conical: morph.apical_dominance >= 0.6,
                seed: site.seed,
                species_index: site.species_index,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::ids::MaterialId;
    use cw_data::MaterialRegistry;
    use cw_voxel::{Voxel, VoxelBounds};

    fn proxy() -> TreeProxy {
        TreeProxy {
            anchor_m: [5.05, 3.0, 5.05],
            height_m: 10.0,
            crown_start_frac: 0.3,
            crown_radius_m: 3.0,
            trunk_radius_m: 0.15,
            conical: false,
            trunk_material: MaterialId(0),
            foliage_material: MaterialId(0),
            species_index: 0,
            seed: 7,
        }
    }

    #[test]
    fn a_tree_is_chopped_when_its_trunk_base_is_air() {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let wood = reg.id_of("birch_wood").expect("wood");
        let table = MaterialTable::from_registry(&reg);
        let feed = SmoothTreeFeed::new(table);
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(64, 64, 64),
        ));
        let p = proxy();
        // Unloaded: stands.
        assert!(!feed.chopped(&p, &world));
        for cy in 0..2 {
            world.mark_loaded_air(ChunkPos::new(1, cy, 1));
        }
        assert!(feed.chopped(&p, &world), "loaded air: chopped");
        world.set(VoxelPos::new(50, 30, 50), Voxel::from_material(wood));
        assert!(!feed.chopped(&p, &world), "wood at the base: stands");
        world.set(VoxelPos::new(50, 30, 50), Voxel::AIR);
        assert!(feed.chopped(&p, &world));
    }

    #[test]
    fn yaw_is_deterministic_and_in_range() {
        for s in [0u32, 1, 77, u32::MAX] {
            let y = unit(s) * std::f32::consts::TAU;
            assert!((0.0..std::f32::consts::TAU).contains(&y));
            assert_eq!(unit(s), unit(s));
        }
    }
}
