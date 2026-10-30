//! The 4x4x4-brick chunk (32x32x32 voxels).

use crate::brick::Brick;
use crate::voxel::Voxel;
use cw_core::consts::CHUNK_BRICK_VOLUME;
use cw_core::coords::{brick_voxel_index, chunk_brick_index};
use cw_core::glam::UVec3;

/// 64 bricks plus change tracking.
///
/// Every content change increments [`Chunk::version`] and sets the dirty bit of the affected
/// brick (bit index = linear brick index inside the chunk, x-fastest).
#[derive(Clone, Debug)]
pub struct Chunk {
    bricks: [Brick; CHUNK_BRICK_VOLUME],
    version: u64,
    dirty: u64,
}

impl Default for Chunk {
    fn default() -> Self {
        Self::new()
    }
}

impl Chunk {
    /// An all-air chunk with version 0 and nothing dirty.
    pub fn new() -> Chunk {
        Chunk {
            bricks: std::array::from_fn(|_| Brick::default()),
            version: 0,
            dirty: 0,
        }
    }

    /// A clean chunk made of the given bricks: version 0, no dirty bits (the state of a chunk
    /// that was just generated or loaded from disk, as opposed to one edited at runtime).
    pub fn from_bricks(bricks: [Brick; CHUNK_BRICK_VOLUME]) -> Chunk {
        Chunk {
            bricks,
            version: 0,
            dirty: 0,
        }
    }

    /// The single value if every voxel of the chunk is equal (by content, not representation).
    pub fn uniform_value(&self) -> Option<Voxel> {
        let first = self.bricks[0].is_uniform()?;
        self.bricks[1..]
            .iter()
            .all(|b| b.is_uniform() == Some(first))
            .then_some(first)
    }

    /// Voxel at a local offset (each axis `0..32`).
    #[inline]
    pub fn get(&self, local: UVec3) -> Voxel {
        debug_assert!(local.max_element() < 32);
        self.bricks[chunk_brick_index(local >> 3)]
            .get_index(brick_voxel_index(local & UVec3::splat(7)))
    }

    /// Sets the voxel at a local offset. Returns whether the value changed; only then are the
    /// version and the dirty bit updated.
    #[inline]
    pub fn set(&mut self, local: UVec3, v: Voxel) -> bool {
        debug_assert!(local.max_element() < 32);
        let bi = chunk_brick_index(local >> 3);
        let changed = self.bricks[bi].set_index(brick_voxel_index(local & UVec3::splat(7)), v);
        if changed {
            self.mark(bi);
        }
        changed
    }

    /// The brick at a brick offset inside the chunk (each axis `0..4`).
    #[inline]
    pub fn brick(&self, local_brick: UVec3) -> &Brick {
        &self.bricks[chunk_brick_index(local_brick)]
    }

    /// The brick at a linear brick index (`0..64`).
    #[inline]
    pub fn brick_at(&self, index: usize) -> &Brick {
        &self.bricks[index]
    }

    /// Iterates `(linear brick index, brick)`.
    pub fn bricks(&self) -> impl Iterator<Item = (usize, &Brick)> {
        self.bricks.iter().enumerate()
    }

    /// Replaces a whole brick (always counts as a change).
    pub fn set_brick(&mut self, index: usize, brick: Brick) {
        self.bricks[index] = brick;
        self.mark(index);
    }

    /// Runs `f` on a brick; if it returns `true` (content changed) the brick is marked dirty.
    #[inline]
    pub fn edit_brick(&mut self, index: usize, f: impl FnOnce(&mut Brick) -> bool) -> bool {
        let changed = f(&mut self.bricks[index]);
        if changed {
            self.mark(index);
        }
        changed
    }

    /// Compacts one brick (content unchanged, so no dirty bit).
    pub fn compact_brick(&mut self, index: usize) {
        self.bricks[index].compact();
    }

    /// Compacts every brick.
    pub fn compact(&mut self) {
        for b in &mut self.bricks {
            b.compact();
        }
    }

    /// Whether every brick is uniformly [`Voxel::AIR`] (by content).
    pub fn is_all_air(&self) -> bool {
        self.bricks.iter().all(Brick::is_all_air)
    }

    /// Monotonic change counter; incremented on every content change.
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Current dirty mask without clearing it.
    pub fn dirty(&self) -> u64 {
        self.dirty
    }

    /// Returns the dirty mask (bit `i` = brick `i` changed) and clears it.
    pub fn take_dirty(&mut self) -> u64 {
        std::mem::take(&mut self.dirty)
    }

    /// Memory in bytes including the chunk header and all brick payloads.
    pub fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Chunk>()
            + self
                .bricks
                .iter()
                .map(|b| b.memory_bytes() - std::mem::size_of::<Brick>())
                .sum::<usize>()
    }

    #[inline]
    fn mark(&mut self, brick_index: usize) {
        self.dirty |= 1 << brick_index;
        self.version += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::ids::MaterialId;

    fn vox(m: u16) -> Voxel {
        Voxel::from_material(MaterialId(m))
    }

    #[test]
    fn set_get_version_and_dirty() {
        let mut c = Chunk::new();
        assert_eq!(c.version(), 0);
        let p = UVec3::new(9, 17, 31);
        assert!(c.set(p, vox(2)));
        assert_eq!(c.get(p), vox(2));
        assert_eq!(c.version(), 1);
        assert!(!c.set(p, vox(2)), "no-op set does not bump the version");
        assert_eq!(c.version(), 1);
        let bi = chunk_brick_index(UVec3::new(1, 2, 3));
        assert_eq!(c.dirty(), 1 << bi);
        assert_eq!(c.take_dirty(), 1 << bi);
        assert_eq!(c.take_dirty(), 0);
        assert_eq!(
            c.brick(UVec3::new(1, 2, 3)).get(UVec3::new(1, 1, 7)),
            vox(2)
        );
        assert!(!c.is_all_air());
        c.set(p, Voxel::AIR);
        assert!(!c.is_all_air() || c.brick_at(bi).is_all_air());
        assert!(c.is_all_air(), "content-based, even before compaction");
    }

    #[test]
    fn from_bricks_is_clean_and_uniform_value_is_by_content() {
        let c = Chunk::from_bricks(std::array::from_fn(|_| Brick::Uniform(vox(3))));
        assert_eq!(c.version(), 0);
        assert_eq!(c.dirty(), 0);
        assert_eq!(c.uniform_value(), Some(vox(3)));
        let mut c = c;
        c.set(UVec3::new(31, 0, 5), vox(4));
        assert_eq!(c.uniform_value(), None);
        c.set(UVec3::new(31, 0, 5), vox(3));
        assert_eq!(
            c.uniform_value(),
            Some(vox(3)),
            "content, not representation"
        );
    }

    #[test]
    fn set_brick_marks_dirty() {
        let mut c = Chunk::new();
        c.set_brick(63, Brick::Uniform(vox(1)));
        assert_eq!(c.take_dirty(), 1 << 63);
        assert_eq!(c.get(UVec3::splat(31)), vox(1));
    }
}
