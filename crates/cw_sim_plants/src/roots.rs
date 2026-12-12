//! The root cohesion the plants publish (M7a task D): a compact, immutable snapshot of one byte
//! of cohesion and one byte of root depth per hydro cell, replaced as a whole once per period.
//!
//! The hydro cell (0.4 m) is the column of the plant layer, so the snapshot is keyed by cell and
//! stored sparsely in blocks of 16 x 16 cells (6.4 m). Every block carries a hash of its bytes:
//! [`RootSnapshot::columns_signature`] combines the hashes of the blocks a region touches, so a
//! reader's cache is invalidated only when the roots near it changed.
//!
//! Cohesion is quantised to [`COHESION_STEP_PA`] (0 to 25.5 kPa in a byte), depth to
//! [`DEPTH_STEP_M`] (0 to 12.75 m).

use crate::plants::{CELL_VOXELS, Cell};
use cw_sim::RootCohesion;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

/// Pascals per step of the cohesion byte.
pub const COHESION_STEP_PA: f32 = 100.0;
/// Metres per step of the depth byte.
pub const DEPTH_STEP_M: f32 = 0.05;
/// Cells along one side of a block of the snapshot.
const BLOCK_CELLS: i32 = 16;
const BLOCK_AREA: usize = (BLOCK_CELLS * BLOCK_CELLS) as usize;

/// A hasher for the block keys: lookups are on the hot path of every granular scan and the keys
/// are two small integers. (The map is never iterated, so its order cannot matter.)
#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn write_i32(&mut self, x: i32) {
        self.0 = (self.0.rotate_left(29) ^ u64::from(x as u32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

type BlockMap = HashMap<(i32, i32), Arc<Block>, BuildHasherDefault<KeyHasher>>;

#[derive(Clone)]
struct Block {
    cohesion: [u8; BLOCK_AREA],
    depth: [u8; BLOCK_AREA],
    hash: u64,
    /// Whether `hash` is current (blocks are changed one cell at a time and sealed on publish).
    sealed: bool,
}

impl Block {
    fn new() -> Self {
        Self {
            cohesion: [0; BLOCK_AREA],
            depth: [0; BLOCK_AREA],
            hash: 0,
            sealed: false,
        }
    }

    fn seal(&mut self) {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for (&c, &d) in self.cohesion.iter().zip(&self.depth) {
            h = (h ^ (u64::from(c) | u64::from(d) << 8)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.hash = h;
        self.sealed = true;
    }
}

fn block_of(cell: Cell) -> ((i32, i32), usize) {
    (
        (
            cell.0.div_euclid(BLOCK_CELLS),
            cell.1.div_euclid(BLOCK_CELLS),
        ),
        (cell.1.rem_euclid(BLOCK_CELLS) * BLOCK_CELLS + cell.0.rem_euclid(BLOCK_CELLS)) as usize,
    )
}

/// The roots of the columns as the plant layer keeps them: the quantised cohesion and depth of
/// every cell, in blocks that a [published](RootStore::publish) snapshot shares with the store
/// (a block is copied the first time it changes after a publication). Setting a cell costs a
/// block lookup and two byte writes; publishing costs the blocks that changed and a copy of the
/// block table.
#[derive(Default)]
pub struct RootStore {
    blocks: BlockMap,
    /// Blocks changed since the last publication.
    dirty: Vec<(i32, i32)>,
}

impl RootStore {
    /// Records the root cohesion in Pa and the root depth in m of `cell` (cohesion zero clears
    /// it).
    pub fn set(&mut self, cell: Cell, cohesion_pa: f32, depth_m: f32) {
        let c = (cohesion_pa / COHESION_STEP_PA).round().clamp(0.0, 255.0) as u8;
        let d = if c == 0 {
            0
        } else {
            (depth_m / DEPTH_STEP_M).round().clamp(0.0, 255.0) as u8
        };
        let (key, i) = block_of(cell);
        let Some(block) = self.blocks.get_mut(&key) else {
            if c == 0 {
                return;
            }
            let mut b = Block::new();
            b.cohesion[i] = c;
            b.depth[i] = d;
            self.blocks.insert(key, Arc::new(b));
            self.dirty.push(key);
            return;
        };
        if block.cohesion[i] == c && block.depth[i] == d {
            return;
        }
        let b = Arc::make_mut(block);
        b.cohesion[i] = c;
        b.depth[i] = d;
        if b.sealed {
            b.sealed = false;
            self.dirty.push(key);
        }
    }

    /// The snapshot of everything set so far: blocks changed since the last call are sealed
    /// (their hash is recomputed), the others are shared with the previous snapshot.
    pub fn publish(&mut self) -> RootSnapshot {
        for key in std::mem::take(&mut self.dirty) {
            if let Some(b) = self.blocks.get_mut(&key) {
                Arc::make_mut(b).seal();
            }
        }
        RootSnapshot {
            blocks: self.blocks.clone(),
        }
    }
}

/// An immutable field of root cohesion per hydro cell, implementing [`RootCohesion`]. Cheap to
/// query from many threads (no locks).
pub struct RootSnapshot {
    blocks: BlockMap,
}

impl Default for RootSnapshot {
    fn default() -> Self {
        Self::empty()
    }
}

impl RootSnapshot {
    /// An empty snapshot (no roots anywhere).
    pub fn empty() -> Self {
        Self {
            blocks: BlockMap::default(),
        }
    }

    /// Number of 16 x 16 blocks that hold roots.
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Cohesion of `cell` in Pa (quantised).
    pub fn cohesion_pa_at_cell(&self, cell: Cell) -> f32 {
        let (key, i) = block_of(cell);
        self.blocks
            .get(&key)
            .map_or(0.0, |b| f32::from(b.cohesion[i]) * COHESION_STEP_PA)
    }

    /// Root depth of `cell` in m (quantised).
    pub fn root_depth_m_at_cell(&self, cell: Cell) -> f32 {
        let (key, i) = block_of(cell);
        self.blocks
            .get(&key)
            .map_or(0.0, |b| f32::from(b.depth[i]) * DEPTH_STEP_M)
    }
}

fn cell_of_voxel(x: i32, z: i32) -> Cell {
    (x.div_euclid(CELL_VOXELS), z.div_euclid(CELL_VOXELS))
}

impl RootCohesion for RootSnapshot {
    fn cohesion_pa_at_voxel(&self, voxel_x: i32, voxel_z: i32) -> f32 {
        self.cohesion_pa_at_cell(cell_of_voxel(voxel_x, voxel_z))
    }

    fn root_depth_m_at_voxel(&self, voxel_x: i32, voxel_z: i32) -> f32 {
        self.root_depth_m_at_cell(cell_of_voxel(voxel_x, voxel_z))
    }

    fn columns_signature(&self, x0: i32, z0: i32, x1: i32, z1: i32) -> Option<u64> {
        if x1 <= x0 || z1 <= z0 {
            return Some(0);
        }
        let (a, b) = (cell_of_voxel(x0, z0), cell_of_voxel(x1 - 1, z1 - 1));
        let mut h = 0u64;
        for bz in a.1.div_euclid(BLOCK_CELLS)..=b.1.div_euclid(BLOCK_CELLS) {
            for bx in a.0.div_euclid(BLOCK_CELLS)..=b.0.div_euclid(BLOCK_CELLS) {
                if let Some(block) = self.blocks.get(&(bx, bz)) {
                    // Position-dependent mix, so two blocks swapping contents change the sum.
                    let k = (u64::from(bx as u32) << 32 | u64::from(bz as u32))
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    h = h.wrapping_add((block.hash ^ k).wrapping_mul(0xff51_afd7_ed55_8ccd));
                }
            }
        }
        Some(h)
    }

    fn frozen(&self) -> Option<Arc<dyn RootCohesion>> {
        None
    }
}

/// The field the plant handle gives out: always the latest snapshot. Queries through it take a
/// lock, so readers call [`RootCohesion::frozen`] once per tick and query the copy.
pub(crate) struct LiveRoots {
    pub(crate) shared: Arc<std::sync::Mutex<crate::handle::Shared>>,
}

impl LiveRoots {
    fn current(&self) -> Arc<RootSnapshot> {
        Arc::clone(&crate::handle::lock(&self.shared).roots)
    }
}

impl RootCohesion for LiveRoots {
    fn cohesion_pa_at_voxel(&self, voxel_x: i32, voxel_z: i32) -> f32 {
        self.current().cohesion_pa_at_voxel(voxel_x, voxel_z)
    }

    fn root_depth_m_at_voxel(&self, voxel_x: i32, voxel_z: i32) -> f32 {
        self.current().root_depth_m_at_voxel(voxel_x, voxel_z)
    }

    fn columns_signature(&self, x0: i32, z0: i32, x1: i32, z1: i32) -> Option<u64> {
        self.current().columns_signature(x0, z0, x1, z1)
    }

    fn frozen(&self) -> Option<Arc<dyn RootCohesion>> {
        Some(self.current())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cells_round_trip_quantised_and_the_signature_follows_the_region() {
        let mut b = RootStore::default();
        b.set((3, 5), 8_000.0, 2.0);
        b.set((-1, -1), 20_049.0, 0.6);
        b.set((9, 9), 0.0, 3.0);
        let s = b.publish();
        assert_eq!(s.block_count(), 2);
        assert_eq!(s.cohesion_pa_at_cell((3, 5)), 8_000.0);
        assert!((s.root_depth_m_at_cell((3, 5)) - 2.0).abs() < 1e-6);
        assert_eq!(s.cohesion_pa_at_cell((-1, -1)), 20_000.0);
        assert_eq!(s.cohesion_pa_at_cell((9, 9)), 0.0);
        // Voxels: cell (3, 5) is voxel columns 12..16 by 20..24.
        assert_eq!(s.cohesion_pa_at_voxel(15, 20), 8_000.0);
        assert_eq!(s.cohesion_pa_at_voxel(16, 20), 0.0);
        assert_eq!(s.cohesion_pa_at_voxel(-1, -4), 20_000.0);

        let mut b2 = RootStore::default();
        b2.set((3, 5), 8_100.0, 2.0);
        b2.set((-1, -1), 20_049.0, 0.6);
        let s2 = b2.publish();
        let near = (0, 0, 64, 64);
        let far = (1000, 1000, 1064, 1064);
        let sig =
            |s: &RootSnapshot, r: (i32, i32, i32, i32)| s.columns_signature(r.0, r.1, r.2, r.3);
        assert_ne!(sig(&s, near), sig(&s2, near));
        assert_eq!(sig(&s, far), sig(&s2, far));
        assert_eq!(sig(&s, near), sig(&s, near));
    }
}
