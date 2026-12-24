//! [`ChunkMirror`]: the renderer's own copy of the loaded chunks, so meshing jobs on worker threads
//! read a consistent snapshot ([`MirrorView`]) while the simulation keeps editing the world.
//!
//! The renderer already sees every change of the world ([`cw_voxel::VoxelWorld::take_dirty_chunks`])
//! and copies each changed chunk here once. Slots are shared (`Arc`) and grouped in shards of
//! [`SHARD`]^3 chunks that are copied on write, so taking a view is one `Arc` clone once it is
//! built, and a change after a view was handed out copies only the shard it falls in (a few dozen
//! pointers), never the chunk data the workers are reading.

use cw_core::coords::ChunkPos;
use cw_core::glam::IVec3;
use cw_voxel::{ChunkSlot, VoxelBounds, VoxelRead};
use rustc_hash::FxHashMap;
use std::sync::Arc;

/// Chunks per shard edge.
const SHARD: i32 = 4;
const SHARD_SHIFT: u32 = SHARD.trailing_zeros();
const SHARD_SLOTS: usize = (SHARD * SHARD * SHARD) as usize;
const _: () = assert!(SHARD == 1 << SHARD_SHIFT);

/// One shard: the slots of its chunks (`None`: not loaded).
#[derive(Clone)]
struct Shard {
    slots: [Option<Arc<ChunkSlot>>; SHARD_SLOTS],
    loaded: usize,
}

impl Default for Shard {
    fn default() -> Self {
        Self {
            slots: std::array::from_fn(|_| None),
            loaded: 0,
        }
    }
}

/// Shard of a chunk and the chunk's index inside it.
#[inline]
fn locate(pos: ChunkPos) -> (IVec3, usize) {
    let shard = pos.0 >> SHARD_SHIFT;
    let l = pos.0 & IVec3::splat(SHARD - 1);
    (shard, (l.x + SHARD * (l.y + SHARD * l.z)) as usize)
}

type Shards = FxHashMap<IVec3, Arc<Shard>>;

#[inline]
fn slot_in(shards: &Shards, pos: ChunkPos) -> Option<&ChunkSlot> {
    let (shard, i) = locate(pos);
    shards.get(&shard)?.slots[i].as_deref()
}

/// The renderer's copy of the loaded chunks (see the module docs).
pub struct ChunkMirror {
    bounds: VoxelBounds,
    shards: Shards,
    /// The view handed out since the last change (rebuilt lazily).
    view: Option<Arc<MirrorView>>,
}

impl ChunkMirror {
    /// An empty mirror of a world with these bounds.
    pub fn new(bounds: VoxelBounds) -> Self {
        Self {
            bounds,
            shards: Shards::default(),
            view: None,
        }
    }

    /// Copies the slot of `pos` (`None`: the chunk is not loaded).
    pub fn set(&mut self, pos: ChunkPos, slot: Option<&ChunkSlot>) {
        let (key, i) = locate(pos);
        if slot.is_none() && !self.shards.contains_key(&key) {
            return;
        }
        self.view = None;
        let shard = Arc::make_mut(self.shards.entry(key).or_default());
        let was = shard.slots[i].is_some();
        shard.slots[i] = slot.map(|s| Arc::new(s.clone()));
        match (was, slot.is_some()) {
            (false, true) => shard.loaded += 1,
            (true, false) => shard.loaded -= 1,
            _ => {}
        }
        if shard.loaded == 0 {
            self.shards.remove(&key);
        }
    }

    /// Forgets every chunk.
    pub fn clear(&mut self) {
        self.shards.clear();
        self.view = None;
    }

    /// A snapshot of the current contents that stays valid (and unchanged) while the mirror
    /// changes. Free while nothing changed since the last call.
    pub fn view(&mut self) -> Arc<MirrorView> {
        Arc::clone(self.view.get_or_insert_with(|| {
            Arc::new(MirrorView {
                bounds: self.bounds,
                shards: self.shards.clone(),
            })
        }))
    }
}

impl VoxelRead for ChunkMirror {
    #[inline]
    fn bounds(&self) -> VoxelBounds {
        self.bounds
    }

    #[inline]
    fn slot(&self, pos: ChunkPos) -> Option<&ChunkSlot> {
        slot_in(&self.shards, pos)
    }
}

/// An immutable snapshot of a [`ChunkMirror`] (cheap to share between threads).
pub struct MirrorView {
    bounds: VoxelBounds,
    shards: Shards,
}

impl VoxelRead for MirrorView {
    #[inline]
    fn bounds(&self) -> VoxelBounds {
        self.bounds
    }

    #[inline]
    fn slot(&self, pos: ChunkPos) -> Option<&ChunkSlot> {
        slot_in(&self.shards, pos)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::coords::VoxelPos;
    use cw_core::ids::MaterialId;
    use cw_voxel::{Voxel, VoxelWorld};

    fn world() -> VoxelWorld {
        let b = VoxelBounds::new(VoxelPos::new(-256, -64, -256), VoxelPos::new(256, 64, 256));
        let mut w = VoxelWorld::new(b);
        for cx in -8..8 {
            for cz in -8..8 {
                for cy in -2..2 {
                    w.mark_loaded_air(ChunkPos::new(cx, cy, cz));
                }
            }
        }
        w.fill_box(
            VoxelPos::new(-200, -64, -200),
            VoxelPos::new(200, 3, 200),
            Voxel::from_material(MaterialId(2)),
        );
        w.set(
            VoxelPos::new(17, 9, -33),
            Voxel::from_material(MaterialId(4)),
        );
        w
    }

    fn mirror_of(w: &VoxelWorld) -> ChunkMirror {
        let mut m = ChunkMirror::new(w.bounds());
        for p in w.chunk_positions_sorted() {
            m.set(p, w.slot(p));
        }
        m
    }

    #[test]
    fn reads_like_the_world() {
        let w = world();
        let mut m = mirror_of(&w);
        let v = m.view();
        for x in (-260..260).step_by(7) {
            for y in (-70..70).step_by(3) {
                for z in (-260..260).step_by(11) {
                    let p = VoxelPos::new(x, y, z);
                    assert_eq!(VoxelRead::get(&m, p), w.get(p), "{p:?}");
                    assert_eq!(v.get(p), w.get(p), "{p:?}");
                }
            }
        }
        for p in w.chunk_positions_sorted() {
            assert!(m.slot(p).is_some() && v.slot(p).is_some());
        }
        assert!(m.slot(ChunkPos::new(40, 0, 40)).is_none());
    }

    #[test]
    fn a_view_is_a_snapshot() {
        let mut w = world();
        let mut m = mirror_of(&w);
        let before = m.view();
        assert!(Arc::ptr_eq(&before, &m.view()), "unchanged: the same view");
        let p = VoxelPos::new(17, 9, -33);
        let cp = p.chunk();
        w.set(p, Voxel::AIR);
        m.set(cp, w.slot(cp));
        m.set(ChunkPos::new(0, 0, 0), None);
        let after = m.view();
        assert_eq!(before.get(p), Voxel::from_material(MaterialId(4)));
        assert_eq!(after.get(p), Voxel::AIR);
        assert!(before.slot(ChunkPos::new(0, 0, 0)).is_some());
        assert!(after.slot(ChunkPos::new(0, 0, 0)).is_none());
        // Unloading every chunk of a shard drops it; clearing forgets everything.
        for p in w.chunk_positions_sorted() {
            m.set(p, None);
        }
        assert!(m.shards.is_empty());
        m.set(cp, w.slot(cp));
        m.clear();
        assert!(m.slot(cp).is_none() && m.view().slot(cp).is_none());
    }
}
