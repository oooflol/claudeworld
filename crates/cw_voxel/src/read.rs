//! [`VoxelRead`]: read access to loaded chunks, shared by [`VoxelWorld`] and copies of it (for
//! example a renderer's snapshot that worker threads mesh from while the world keeps changing).

use crate::voxel::Voxel;
use crate::world::{ChunkSlot, VoxelBounds, VoxelWorld};
use cw_core::consts::CHUNK_SIZE;
use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::IVec3;

/// Reads chunk slots and voxels. Implementors behave like [`VoxelWorld`]: reads outside the
/// bounds and in chunks that are not loaded return [`Voxel::AIR`].
pub trait VoxelRead {
    /// The world bounds.
    fn bounds(&self) -> VoxelBounds;

    /// The storage of the chunk at `pos`, `None` if it is not loaded.
    fn slot(&self, pos: ChunkPos) -> Option<&ChunkSlot>;

    /// The voxel at `pos`; [`Voxel::AIR`] outside the bounds or in unloaded chunks.
    #[inline]
    fn get(&self, pos: VoxelPos) -> Voxel {
        if !self.bounds().contains(pos) {
            return Voxel::AIR;
        }
        let local = (pos.0 & IVec3::splat(CHUNK_SIZE - 1)).as_uvec3();
        match self.slot(pos.chunk()) {
            Some(ChunkSlot::Mixed(c)) => c.get(local),
            Some(ChunkSlot::Uniform(v)) => *v,
            None => Voxel::AIR,
        }
    }
}

impl VoxelRead for VoxelWorld {
    #[inline]
    fn bounds(&self) -> VoxelBounds {
        VoxelWorld::bounds(self)
    }

    #[inline]
    fn slot(&self, pos: ChunkPos) -> Option<&ChunkSlot> {
        VoxelWorld::slot(self, pos)
    }

    #[inline]
    fn get(&self, pos: VoxelPos) -> Voxel {
        VoxelWorld::get(self, pos)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::ids::MaterialId;

    /// A reader that only knows the slots, so `get` takes the trait's default path.
    struct Slots<'a>(&'a VoxelWorld);

    impl VoxelRead for Slots<'_> {
        fn bounds(&self) -> VoxelBounds {
            self.0.bounds()
        }
        fn slot(&self, pos: ChunkPos) -> Option<&ChunkSlot> {
            self.0.slot(pos)
        }
    }

    #[test]
    fn the_default_get_matches_the_world() {
        let bounds = VoxelBounds::new(VoxelPos::new(-64, -64, -64), VoxelPos::new(64, 64, 64));
        let mut world = VoxelWorld::new(bounds);
        world.fill_box(
            VoxelPos::new(-40, -3, -40),
            VoxelPos::new(40, 3, 40),
            Voxel::from_material(MaterialId(2)),
        );
        world.set(VoxelPos::new(5, 7, -9), Voxel::from_material(MaterialId(3)));
        let reader = Slots(&world);
        for x in (-70..70).step_by(3) {
            for y in (-70..70).step_by(5) {
                for z in (-70..70).step_by(7) {
                    let p = VoxelPos::new(x, y, z);
                    assert_eq!(VoxelRead::get(&reader, p), world.get(p), "{p:?}");
                }
            }
        }
        assert_eq!(
            VoxelRead::get(&reader, VoxelPos::new(5, 7, -9)),
            Voxel::from_material(MaterialId(3))
        );
    }
}
