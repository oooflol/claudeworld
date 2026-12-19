//! Distant tree proxies: trees of chunks that are not loaded yet, drawn as a few
//! [`DynamicBox`]es each so the forest does not end at the edge of the loaded window.
//!
//! The trees come from [`PlanChunkSource::tree_proxies_in_radius`], which runs the placement
//! checks of the voxel trees, so a proxy stands where the voxel tree appears once its chunk
//! loads. The boxes are cached and rebuilt only when the camera has moved or chunks streamed.

use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::ChunkPos;
use cw_core::glam::{DVec3, Quat, Vec3};
use cw_render::DynamicBox;
use cw_voxel::VoxelWorld;
use cw_worldgen::{PlanChunkSource, TreeProxy, WorldPlan};
use std::time::{Duration, Instant};

/// Radius around the camera in which proxies are drawn, metres.
pub const FAR_TREE_RADIUS_M: f32 = 520.0;
/// Most proxy trees kept, nearest first (bounds the box count at about 20 000).
pub const MAX_PROXY_TREES: usize = 5_000;
/// Horizontal camera movement that triggers a rebuild, metres.
const REBUILD_MOVE_M: f64 = 16.0;
/// Shortest time between rebuilds caused by streaming alone.
const STREAM_REBUILD_INTERVAL: Duration = Duration::from_millis(250);
/// Width of a proxy trunk, never thinner than this half extent so it stays visible at range.
const MIN_TRUNK_HALF_M: f32 = 0.28;
/// How deep a trunk is buried below the ground contact point so slopes never show it floating.
const TRUNK_BURY_M: f32 = 0.4;
/// Share of the crown height the trunk reaches into the crown.
const TRUNK_INTO_CROWN: f32 = 0.3;

/// The cached distant tree boxes.
pub struct FarTrees {
    /// Whether proxies are drawn (the Debug panel toggle).
    pub enabled: bool,
    boxes: Vec<DynamicBox>,
    trees: usize,
    /// Camera position and loaded chunk count of the last build.
    built_for: Option<(DVec3, usize)>,
    built_at: Instant,
}

impl FarTrees {
    /// An empty cache, enabled.
    pub fn new() -> Self {
        Self {
            enabled: true,
            boxes: Vec::new(),
            trees: 0,
            built_for: None,
            built_at: Instant::now(),
        }
    }

    /// Number of proxy trees and of boxes in the cache.
    pub fn counts(&self) -> (usize, usize) {
        (self.trees, self.boxes.len())
    }

    /// Rebuilds the cache if the camera moved more than [`REBUILD_MOVE_M`] or the loaded chunks
    /// changed (at most every [`STREAM_REBUILD_INTERVAL`]).
    pub fn update(
        &mut self,
        camera_m: DVec3,
        source: &PlanChunkSource,
        plan: &WorldPlan,
        world: &VoxelWorld,
    ) {
        if !self.enabled {
            if self.built_for.take().is_some() {
                self.boxes.clear();
                self.trees = 0;
            }
            return;
        }
        let loaded = world.loaded_chunk_count();
        let stale = match self.built_for {
            None => true,
            Some((at, count)) => {
                let moved = (camera_m - at).truncate().length() > REBUILD_MOVE_M;
                let streamed =
                    count != loaded && self.built_at.elapsed() >= STREAM_REBUILD_INTERVAL;
                moved || streamed
            }
        };
        if !stale {
            return;
        }
        let started = Instant::now();
        let chunk_m = CHUNK_SIZE as f32 * VOXEL_SIZE_M;
        // A column counts as loaded if the chunk at the terrain surface (or the one below) is.
        let column_loaded = |cx: i32, cz: i32| {
            let h = plan.height_m((cx as f32 + 0.5) * chunk_m, (cz as f32 + 0.5) * chunk_m);
            let cy = (h / chunk_m).floor() as i32;
            world.is_loaded(ChunkPos::new(cx, cy, cz))
                || world.is_loaded(ChunkPos::new(cx, cy - 1, cz))
        };
        let mut proxies = source.tree_proxies_in_radius(
            (camera_m.x as f32, camera_m.z as f32),
            FAR_TREE_RADIUS_M,
            column_loaded,
        );
        if proxies.len() > MAX_PROXY_TREES {
            let d2 = |p: &TreeProxy| {
                let (dx, dz) = (
                    p.anchor_m[0] - camera_m.x as f32,
                    p.anchor_m[2] - camera_m.z as f32,
                );
                dx * dx + dz * dz
            };
            proxies.sort_by(|a, b| d2(a).total_cmp(&d2(b)));
            proxies.truncate(MAX_PROXY_TREES);
        }
        self.boxes.clear();
        for p in &proxies {
            proxy_boxes(p, &mut self.boxes);
        }
        self.trees = proxies.len();
        self.built_for = Some((camera_m, loaded));
        self.built_at = Instant::now();
        tracing::debug!(
            trees = self.trees,
            boxes = self.boxes.len(),
            build_ms = format!("{:.2}", started.elapsed().as_secs_f64() * 1000.0),
            "far tree proxies rebuilt"
        );
    }

    /// Appends the cached boxes to `out`.
    pub fn append_boxes(&self, out: &mut Vec<DynamicBox>) {
        out.extend_from_slice(&self.boxes);
    }
}

/// Deterministic hash of `(seed, k)` to `[0, 1)`.
fn unit(seed: u32, k: u32) -> f32 {
    let mut h = seed ^ k.wrapping_mul(0x9E37_79B9);
    h = (h ^ (h >> 16)).wrapping_mul(0x85EB_CA6B);
    h = (h ^ (h >> 13)).wrapping_mul(0xC2B2_AE35);
    h ^= h >> 16;
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// Appends the boxes of one tree: a trunk and a three-box crown (stacked tiers when conical,
/// a main body with offset lobes otherwise).
fn proxy_boxes(p: &TreeProxy, out: &mut Vec<DynamicBox>) {
    let [x, y, z] = p.anchor_m;
    let id = |k: u32| p.seed.wrapping_mul(8).wrapping_add(k);
    let yaw = |extra: f32| Quat::from_rotation_y(unit(p.seed, 100) * std::f32::consts::TAU + extra);
    let crown_base = y + p.height_m * p.crown_start_frac;
    let crown_h = (y + p.height_m - crown_base).max(0.1);
    let mut put = |center: Vec3, half: Vec3, rot: Quat, material, k: u32| {
        out.push(DynamicBox::new(
            DVec3::new(
                f64::from(x) + f64::from(center.x),
                f64::from(center.y),
                f64::from(z) + f64::from(center.z),
            ),
            half,
            rot,
            material,
            id(k),
        ));
    };

    let trunk_top = crown_base + TRUNK_INTO_CROWN * crown_h;
    let trunk_bottom = y - TRUNK_BURY_M;
    put(
        Vec3::new(0.0, 0.5 * (trunk_top + trunk_bottom), 0.0),
        Vec3::new(
            p.trunk_radius_m.max(MIN_TRUNK_HALF_M),
            0.5 * (trunk_top - trunk_bottom),
            p.trunk_radius_m.max(MIN_TRUNK_HALF_M),
        ),
        yaw(0.0),
        p.trunk_material,
        0,
    );
    if p.conical {
        // Lower wide tier, middle tier and a narrow peak, each twisted against the last.
        const TIERS: [(f32, f32, f32); 3] = [(0.0, 0.5, 1.0), (0.35, 0.8, 0.68), (0.65, 1.0, 0.36)];
        for (i, (lo, hi, scale)) in TIERS.into_iter().enumerate() {
            let half_h = 0.5 * (hi - lo) * crown_h;
            let r = p.crown_radius_m * scale;
            put(
                Vec3::new(0.0, crown_base + 0.5 * (lo + hi) * crown_h, 0.0),
                Vec3::new(r, half_h, r),
                yaw(0.45 * i as f32),
                p.foliage_material,
                1 + i as u32,
            );
        }
    } else {
        let r = p.crown_radius_m;
        let mid = crown_base + 0.5 * crown_h;
        put(
            Vec3::new(0.0, mid, 0.0),
            Vec3::new(0.8 * r, 0.42 * crown_h, 0.8 * r),
            yaw(0.0),
            p.foliage_material,
            1,
        );
        for i in 0..2u32 {
            let k = 1 + i;
            let az = unit(p.seed, 10 + k) * std::f32::consts::TAU;
            let dist = (0.35 + 0.2 * unit(p.seed, 20 + k)) * r;
            let rise = (unit(p.seed, 30 + k) - 0.35) * 0.3 * crown_h;
            let size = (0.45 + 0.15 * unit(p.seed, 40 + k)) * r;
            put(
                Vec3::new(dist * az.cos(), mid + rise, dist * az.sin()),
                Vec3::new(size, 0.3 * crown_h, size),
                yaw(unit(p.seed, 50 + k) * 1.5),
                p.foliage_material,
                1 + k,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::ids::MaterialId;

    fn proxy(conical: bool, seed: u32) -> TreeProxy {
        TreeProxy {
            anchor_m: [100.0, 50.0, 200.0],
            height_m: 20.0,
            crown_start_frac: 0.3,
            crown_radius_m: 4.0,
            trunk_radius_m: 0.1,
            conical,
            trunk_material: MaterialId(9),
            foliage_material: MaterialId(8),
            seed,
        }
    }

    fn boxes(p: &TreeProxy) -> Vec<DynamicBox> {
        let mut v = Vec::new();
        proxy_boxes(p, &mut v);
        v
    }

    #[test]
    fn both_shapes_emit_valid_boxes() {
        for conical in [true, false] {
            let p = proxy(conical, 77);
            let b = boxes(&p);
            assert_eq!(b.len(), 4);
            for x in &b {
                assert!(x.half_extents_m.min_element() > 0.0, "{x:?}");
                assert!(x.center_m.is_finite() && x.rotation.is_normalized());
            }
            let trunk = &b[0];
            assert_eq!(trunk.material, p.trunk_material);
            // Rooted below the ground contact and reaching into the crown.
            assert!(
                trunk.center_m.y - f64::from(trunk.half_extents_m.y) < f64::from(p.anchor_m[1])
            );
            assert!(trunk.half_extents_m.x >= MIN_TRUNK_HALF_M);
            let crown_base = f64::from(p.anchor_m[1] + p.height_m * p.crown_start_frac);
            for c in &b[1..] {
                assert_eq!(c.material, p.foliage_material);
                assert!(c.center_m.y > crown_base - 1.0);
                assert!(
                    c.center_m.y + f64::from(c.half_extents_m.y)
                        <= f64::from(p.anchor_m[1] + p.height_m) + 1.0
                );
                assert!(c.center_m.y > trunk.center_m.y);
            }
        }
    }

    #[test]
    fn ids_are_deterministic_and_distinct() {
        let p = proxy(false, 5);
        let (a, b) = (boxes(&p), boxes(&p));
        let ids: Vec<u32> = a.iter().map(|x| x.id).collect();
        assert_eq!(ids, b.iter().map(|x| x.id).collect::<Vec<_>>());
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), ids.len());
        assert_eq!(a[2].rotation, b[2].rotation);
        assert_ne!(boxes(&proxy(false, 6))[0].id, ids[0]);
    }

    #[test]
    fn conical_crown_narrows_upwards() {
        let b = boxes(&proxy(true, 3));
        assert!(b[1].half_extents_m.x > b[2].half_extents_m.x);
        assert!(b[2].half_extents_m.x > b[3].half_extents_m.x);
        assert!(b[1].center_m.y < b[2].center_m.y && b[2].center_m.y < b[3].center_m.y);
    }
}
