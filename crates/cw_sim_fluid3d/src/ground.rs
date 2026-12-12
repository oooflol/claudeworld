//! Ground of the voxel columns: the height above the first solid or granular voxel (canopy-permeable
//! matter such as foliage excepted) found when
//! scanning down from the top of the world. Liquid above it is sky-exposed (the hydro grid owns
//! it inside the window); everything open below it is cave space and belongs to the voxel water
//! (ADR 0003).
//!
//! A scan is cached per chunk column together with a stamp of every chunk it looked at. The
//! automaton only changes liquid voxels, never the ground, so the edits it makes itself are
//! recorded with [`GroundCache::guard`] and do not invalidate anything; every other edit changes
//! a chunk's stamp and the column is scanned again.

use crate::props::Props;
use cw_core::consts::CHUNK_SIZE;
use cw_core::coords::ChunkPos;
use cw_core::glam::UVec3;
use cw_voxel::{ChunkSlot, Voxel, VoxelWorld};
use rustc_hash::FxHashMap;
use std::sync::Arc;

/// Columns per chunk column.
pub(crate) const COLUMNS: usize = (CHUNK_SIZE * CHUNK_SIZE) as usize;

/// Ground heights of one chunk column.
#[derive(Debug)]
pub struct GroundMap {
    /// Index of the first voxel above the ground per column (`lz * 32 + lx`).
    pub y: Vec<i32>,
}

/// Stamp of a chunk's content for cache validation: the edit version of a mixed chunk, the value
/// of a uniform one, a marker for an unloaded one.
pub(crate) fn chunk_stamp(world: &VoxelWorld, cp: ChunkPos) -> u64 {
    match world.slot(cp) {
        None => u64::MAX,
        Some(ChunkSlot::Uniform(v)) => (1 << 63) | u64::from(v.raw()),
        Some(ChunkSlot::Mixed(c)) => c.version(),
    }
}

struct Entry {
    /// `None`: the column cannot be scanned yet (an unloaded chunk in the way).
    map: Option<Arc<GroundMap>>,
    /// Chunks the scan looked at and their stamps.
    stamps: Vec<(ChunkPos, u64)>,
    last_used: u64,
}

/// Cache of ground maps per chunk column.
#[derive(Default)]
pub struct GroundCache {
    entries: FxHashMap<(i32, i32), Entry>,
    /// Scans done (statistics).
    pub scans: u64,
}

/// Scans the ground of a chunk column. Returns the map (if every column could be resolved) and
/// the chunks that were looked at.
fn scan(
    world: &VoxelWorld,
    props: &Props,
    ccx: i32,
    ccz: i32,
) -> (Option<GroundMap>, Vec<(ChunkPos, u64)>) {
    let bounds = world.bounds();
    let streamed = world.edits_need_loaded();
    let mut stamps = Vec::new();
    let x0 = ccx * CHUNK_SIZE;
    let z0 = ccz * CHUNK_SIZE;
    if x0 < bounds.min.0.x
        || z0 < bounds.min.0.z
        || x0 + CHUNK_SIZE > bounds.max.0.x
        || z0 + CHUNK_SIZE > bounds.max.0.z
    {
        return (None, stamps);
    }
    let cy_lo = bounds.min.0.y.div_euclid(CHUNK_SIZE);
    let cy_hi = (bounds.max.0.y - 1).div_euclid(CHUNK_SIZE);
    let mut y = vec![i32::MIN; COLUMNS];
    let mut open = COLUMNS;
    let mut seen_loaded = false;
    let mut ready = true;
    for cy in (cy_lo..=cy_hi).rev() {
        if open == 0 {
            break;
        }
        let cp = ChunkPos::new(ccx, cy, ccz);
        stamps.push((cp, chunk_stamp(world, cp)));
        let y_base = cy * CHUNK_SIZE;
        let slot = world.slot(cp);
        let uniform: Option<Voxel> = match slot {
            Some(ChunkSlot::Uniform(v)) => Some(*v),
            None if !streamed => Some(Voxel::AIR),
            _ => None,
        };
        if slot.is_none() && streamed {
            if seen_loaded {
                // A hole below loaded chunks: what is below cannot be known.
                ready = false;
                break;
            }
            continue;
        }
        seen_loaded = true;
        if let Some(v) = uniform {
            if props.is_ground(v) {
                for g in y.iter_mut().filter(|g| **g == i32::MIN) {
                    *g = y_base + CHUNK_SIZE;
                }
                open = 0;
            }
            continue;
        }
        let Some(ChunkSlot::Mixed(chunk)) = slot else {
            continue;
        };
        for lz in 0..CHUNK_SIZE {
            for lx in 0..CHUNK_SIZE {
                let k = (lz * CHUNK_SIZE + lx) as usize;
                if y[k] != i32::MIN {
                    continue;
                }
                'bricks: for by in (0..CHUNK_SIZE / 8).rev() {
                    let brick =
                        chunk.brick(UVec3::new((lx >> 3) as u32, by as u32, (lz >> 3) as u32));
                    if let Some(v) = brick.is_uniform() {
                        if props.is_ground(v) {
                            y[k] = y_base + by * 8 + 8;
                            open -= 1;
                            break 'bricks;
                        }
                        continue;
                    }
                    for ly in (0..8).rev() {
                        let v = brick.get(UVec3::new((lx & 7) as u32, ly as u32, (lz & 7) as u32));
                        if props.is_ground(v) {
                            y[k] = y_base + by * 8 + ly + 1;
                            open -= 1;
                            break 'bricks;
                        }
                    }
                }
            }
        }
    }
    if !ready {
        return (None, stamps);
    }
    for g in y.iter_mut().filter(|g| **g == i32::MIN) {
        *g = bounds.min.0.y;
    }
    (Some(GroundMap { y }), stamps)
}

impl GroundCache {
    /// The ground map of a chunk column, scanned again if any chunk it looked at changed.
    /// `None` when the column cannot be resolved (outside the world, an unloaded chunk in the
    /// way). `tick` marks the entry as used.
    pub fn get(
        &mut self,
        world: &VoxelWorld,
        props: &Props,
        cc: (i32, i32),
        tick: u64,
    ) -> Option<Arc<GroundMap>> {
        if let Some(e) = self.entries.get_mut(&cc) {
            e.last_used = tick;
            let valid = e.stamps.iter().all(|&(cp, s)| chunk_stamp(world, cp) == s);
            if valid && e.map.is_some() {
                return e.map.clone();
            }
        }
        self.scans += 1;
        let (map, stamps) = scan(world, props, cc.0, cc.1);
        let map = map.map(Arc::new);
        self.entries.insert(
            cc,
            Entry {
                map: map.clone(),
                stamps,
                last_used: tick,
            },
        );
        map
    }

    /// Records that this crate changed liquid voxels of `cp`: `before` is the stamp read just
    /// before the edit. Entries whose recorded stamp of the chunk equals `before` take the new
    /// stamp; if someone else edited the chunk in between they keep the old one and are scanned
    /// again.
    pub fn guard(&mut self, world: &VoxelWorld, cp: ChunkPos, before: u64) {
        if let Some(e) = self.entries.get_mut(&(cp.0.x, cp.0.z)) {
            let now = chunk_stamp(world, cp);
            for s in e.stamps.iter_mut().filter(|s| s.0 == cp && s.1 == before) {
                s.1 = now;
            }
        }
    }

    /// Drops entries unused for `max_age` ticks.
    pub fn evict(&mut self, tick: u64, max_age: u64) {
        self.entries
            .retain(|_, e| tick.saturating_sub(e.last_used) <= max_age);
    }

    /// Number of cached columns.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used)]
    use super::*;
    use crate::interface::Interface;
    use cw_core::coords::VoxelPos;
    use cw_data::MaterialRegistry;
    use cw_sim::WindowInfo;
    use cw_voxel::VoxelBounds;

    fn p(x: i32, y: i32, z: i32) -> VoxelPos {
        VoxelPos::new(x, y, z)
    }

    /// Flat granite ground at y 64 over 2 x 2 chunk columns, with a crown of `crown` 2 m above
    /// it that straddles the corner where the four chunk columns meet.
    fn world(reg: &MaterialRegistry, crown: Option<&str>) -> VoxelWorld {
        let mut w = VoxelWorld::new(VoxelBounds::new(p(0, 0, 0), p(64, 128, 64)));
        let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
        w.fill_box(p(0, 0, 0), p(64, 64, 64), granite);
        if let Some(name) = crown {
            let v = Voxel::from_material(reg.id_of(name).expect("crown material"));
            w.fill_box(p(28, 84, 28), p(36, 86, 36), v);
        }
        w
    }

    /// The ground maps of the four chunk columns and the number of interface faces.
    fn survey(reg: &MaterialRegistry, w: &VoxelWorld) -> (Vec<Vec<i32>>, usize) {
        let props = Props::new(reg).expect("props");
        let window = WindowInfo {
            origin_cell: (0, 0),
            cells: 16,
        };
        let mut grounds = GroundCache::default();
        let mut iface = Interface::default();
        let mut maps = Vec::new();
        for cz in 0..2 {
            for cx in 0..2 {
                iface.refresh_column(w, &props, &mut grounds, &window, (cx, cz), 0);
                maps.push(grounds.get(w, &props, (cx, cz), 0).expect("map").y.clone());
            }
        }
        (maps, iface.stats().faces)
    }

    #[test]
    fn a_canopy_makes_no_cave_and_no_interface_faces() {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let (bare_maps, bare_faces) = survey(&reg, &world(&reg, None));
        assert_eq!(bare_faces, 0);
        for name in ["foliage", "berries"] {
            let (maps, faces) = survey(&reg, &world(&reg, Some(name)));
            assert_eq!(faces, 0, "{name} canopy created faces");
            assert_eq!(maps, bare_maps, "{name} canopy changed the ground map");
        }
        // Control: a crown of rock does raise the ground and open a cave under it.
        let (maps, faces) = survey(&reg, &world(&reg, Some("granite")));
        assert_ne!(maps, bare_maps);
        assert!(faces > 0);
    }
}
