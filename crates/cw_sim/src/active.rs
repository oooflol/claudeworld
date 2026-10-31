//! Chunk activity: which chunks need simulation.

use crate::context::SubsystemId;
use cw_core::coords::ChunkPos;
use std::collections::BTreeMap;

/// The set of chunks that need simulation, iterated in sorted [`ChunkPos`] order.
///
/// A chunk is woken by an edit to it or to one of its 26 neighbours (see
/// [`ActiveSet::wake_around`]). Every subsystem has one *unsettled* bit per awake chunk: a
/// wake sets the bits of all subsystems, a subsystem clears its own with
/// [`ActiveSet::settle`] when it has nothing left to do there, and the chunk goes to sleep
/// when all bits are clear. A subsystem that never settles keeps its chunks awake forever.
/// Subsystems may keep finer wake state of their own on top of this.
#[derive(Clone, Debug, Default)]
pub struct ActiveSet {
    chunks: BTreeMap<ChunkPos, u64>,
    all_mask: u64,
}

impl ActiveSet {
    /// An empty set with no subsystems (nothing can be woken until one is registered).
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a subsystem bit. Called by [`crate::Sim::add_subsystem`].
    pub(crate) fn register(&mut self, id: SubsystemId) {
        self.all_mask |= 1 << id.0;
    }

    /// Wakes one chunk for every subsystem.
    pub fn wake(&mut self, pos: ChunkPos) {
        if self.all_mask != 0 {
            self.chunks.insert(pos, self.all_mask);
        }
    }

    /// Wakes `pos` and its 26 neighbours.
    pub fn wake_around(&mut self, pos: ChunkPos) {
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    self.wake(ChunkPos::new(pos.0.x + dx, pos.0.y + dy, pos.0.z + dz));
                }
            }
        }
    }

    /// Reports that `subsystem` has nothing left to do in `pos`. The chunk sleeps once every
    /// subsystem has settled it.
    pub fn settle(&mut self, subsystem: SubsystemId, pos: ChunkPos) {
        if let Some(mask) = self.chunks.get_mut(&pos) {
            *mask &= !(1 << subsystem.0);
            if *mask == 0 {
                self.chunks.remove(&pos);
            }
        }
    }

    /// Removes a chunk (for example because it was unloaded).
    pub fn remove(&mut self, pos: ChunkPos) {
        self.chunks.remove(&pos);
    }

    /// Whether `pos` is awake.
    pub fn contains(&self, pos: ChunkPos) -> bool {
        self.chunks.contains_key(&pos)
    }

    /// Number of awake chunks.
    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    /// Whether no chunk is awake.
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// The awake chunks in ascending order.
    pub fn sorted(&self) -> Vec<ChunkPos> {
        self.chunks.keys().copied().collect()
    }

    /// Order-dependent hash of the set and its unsettled bits (part of the state hash).
    pub(crate) fn hash(&self) -> u64 {
        let mut h = crate::sim::mix(0, self.chunks.len() as u64);
        for (p, m) in &self.chunks {
            h = crate::sim::mix(h, p.0.x as u64);
            h = crate::sim::mix(h, p.0.y as u64);
            h = crate::sim::mix(h, p.0.z as u64);
            h = crate::sim::mix(h, *m);
        }
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wake_settle_and_sleep() {
        let mut set = ActiveSet::new();
        set.wake(ChunkPos::new(0, 0, 0));
        assert!(set.is_empty(), "no subsystems registered");
        set.register(SubsystemId(0));
        set.register(SubsystemId(1));
        set.wake_around(ChunkPos::new(5, 5, 5));
        assert_eq!(set.len(), 27);
        let c = ChunkPos::new(5, 5, 5);
        set.settle(SubsystemId(0), c);
        assert!(set.contains(c), "subsystem 1 has not settled");
        set.settle(SubsystemId(1), c);
        assert!(!set.contains(c));
        assert_eq!(set.len(), 26);
        let sorted = set.sorted();
        assert!(sorted.windows(2).all(|w| w[0] < w[1]));
    }
}
