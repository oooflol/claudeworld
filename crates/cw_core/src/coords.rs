//! Integer coordinate systems: voxel, brick, chunk and region.
//!
//! All conversions towards coarser levels use floor division (`div_euclid`), so negative
//! coordinates map consistently. Local offsets are always in `0..size` per axis.
//! Linear indices are x-fastest: `x + size * (y + size * z)`.

use crate::consts::{BRICK_SIZE, CHUNK_BRICKS, CHUNK_SIZE, REGION_CHUNKS, VOXEL_SIZE_M};
use glam::{IVec3, UVec3, Vec3};
use serde::{Deserialize, Serialize};

macro_rules! coord_newtype {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(pub IVec3);

        impl $name {
            /// Creates a coordinate from components.
            pub const fn new(x: i32, y: i32, z: i32) -> Self {
                Self(IVec3::new(x, y, z))
            }
        }

        impl Ord for $name {
            /// Lexicographic order by x, then y, then z (`IVec3` itself has no ordering).
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                (self.0.x, self.0.y, self.0.z).cmp(&(other.0.x, other.0.y, other.0.z))
            }
        }

        impl PartialOrd for $name {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }

        impl From<IVec3> for $name {
            fn from(v: IVec3) -> Self {
                Self(v)
            }
        }
    };
}

coord_newtype!(
    /// Position of a single voxel (10 cm cell) in world voxel units.
    VoxelPos
);
coord_newtype!(
    /// Position of an 8x8x8 voxel brick in brick units.
    BrickPos
);
coord_newtype!(
    /// Position of a 4x4x4 brick chunk in chunk units.
    ChunkPos
);
coord_newtype!(
    /// Position of a 16x16x16 chunk region in region units.
    RegionPos
);

/// Local offset to a linear x-fastest index in a cube of edge `size`.
fn linear_index(local: UVec3, size: i32) -> usize {
    let s = size as usize;
    debug_assert!(local.max_element() < size as u32);
    local.x as usize + s * (local.y as usize + s * local.z as usize)
}

/// Inverse of [`linear_index`].
fn linear_coords(index: usize, size: i32) -> UVec3 {
    let s = size as usize;
    debug_assert!(index < s * s * s);
    UVec3::new(
        (index % s) as u32,
        ((index / s) % s) as u32,
        (index / (s * s)) as u32,
    )
}

/// Linear index of a voxel offset inside a brick (`0..512`).
pub fn brick_voxel_index(local: UVec3) -> usize {
    linear_index(local, BRICK_SIZE)
}

/// Inverse of [`brick_voxel_index`].
pub fn brick_voxel_coords(index: usize) -> UVec3 {
    linear_coords(index, BRICK_SIZE)
}

/// Linear index of a voxel offset inside a chunk (`0..32768`).
pub fn chunk_voxel_index(local: UVec3) -> usize {
    linear_index(local, CHUNK_SIZE)
}

/// Inverse of [`chunk_voxel_index`].
pub fn chunk_voxel_coords(index: usize) -> UVec3 {
    linear_coords(index, CHUNK_SIZE)
}

/// Linear index of a brick offset inside a chunk (`0..64`).
pub fn chunk_brick_index(local: UVec3) -> usize {
    linear_index(local, CHUNK_BRICKS)
}

/// Inverse of [`chunk_brick_index`].
pub fn chunk_brick_coords(index: usize) -> UVec3 {
    linear_coords(index, CHUNK_BRICKS)
}

// Chunk and brick sizes are powers of two: floor division is an arithmetic shift and the local
// offset a mask (these run on every voxel lookup of the simulation).
const _: () = assert!(CHUNK_SIZE.count_ones() == 1 && CHUNK_BRICKS.count_ones() == 1);

fn local(v: IVec3, size: i32) -> UVec3 {
    (v & IVec3::splat(size - 1)).as_uvec3()
}

impl VoxelPos {
    /// The brick containing this voxel.
    pub fn brick(self) -> BrickPos {
        BrickPos(self.0.div_euclid(IVec3::splat(BRICK_SIZE)))
    }

    /// The chunk containing this voxel.
    pub fn chunk(self) -> ChunkPos {
        ChunkPos(self.0 >> CHUNK_SIZE.trailing_zeros())
    }

    /// The region containing this voxel.
    pub fn region(self) -> RegionPos {
        self.chunk().region()
    }

    /// Offset of this voxel inside its brick, each axis in `0..BRICK_SIZE`.
    pub fn local_in_brick(self) -> UVec3 {
        local(self.0, BRICK_SIZE)
    }

    /// Offset of this voxel inside its chunk, each axis in `0..CHUNK_SIZE`.
    pub fn local_in_chunk(self) -> UVec3 {
        local(self.0, CHUNK_SIZE)
    }

    /// The voxel containing the world-space point (metres). Uses floor, so negatives are exact.
    pub fn from_world_m(p: Vec3) -> Self {
        Self((p / VOXEL_SIZE_M).floor().as_ivec3())
    }

    /// World-space centre of this voxel in metres.
    pub fn center_world_m(self) -> Vec3 {
        (self.0.as_vec3() + Vec3::splat(0.5)) * VOXEL_SIZE_M
    }
}

impl BrickPos {
    /// The chunk containing this brick.
    pub fn chunk(self) -> ChunkPos {
        ChunkPos(self.0 >> CHUNK_BRICKS.trailing_zeros())
    }

    /// The region containing this brick.
    pub fn region(self) -> RegionPos {
        self.chunk().region()
    }

    /// Offset of this brick inside its chunk, each axis in `0..CHUNK_BRICKS`.
    pub fn local_in_chunk(self) -> UVec3 {
        local(self.0, CHUNK_BRICKS)
    }

    /// Minimum-corner voxel of this brick.
    pub fn origin(self) -> VoxelPos {
        VoxelPos(self.0 * BRICK_SIZE)
    }
}

impl ChunkPos {
    /// The region containing this chunk.
    pub fn region(self) -> RegionPos {
        RegionPos(self.0.div_euclid(IVec3::splat(REGION_CHUNKS)))
    }

    /// Offset of this chunk inside its region, each axis in `0..REGION_CHUNKS`.
    pub fn local_in_region(self) -> UVec3 {
        local(self.0, REGION_CHUNKS)
    }

    /// Minimum-corner voxel of this chunk.
    pub fn origin(self) -> VoxelPos {
        VoxelPos(self.0 * CHUNK_SIZE)
    }

    /// Minimum-corner brick of this chunk.
    pub fn brick_origin(self) -> BrickPos {
        BrickPos(self.0 * CHUNK_BRICKS)
    }
}

impl RegionPos {
    /// Minimum-corner chunk of this region.
    pub fn chunk_origin(self) -> ChunkPos {
        ChunkPos(self.0 * REGION_CHUNKS)
    }

    /// Minimum-corner voxel of this region.
    pub fn origin(self) -> VoxelPos {
        self.chunk_origin().origin()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn voxel() -> impl Strategy<Value = VoxelPos> {
        let r = -1_000_000..1_000_000;
        (r.clone(), r.clone(), r).prop_map(|(x, y, z)| VoxelPos::new(x, y, z))
    }

    #[test]
    fn negative_floor_division() {
        let v = VoxelPos::new(-1, -8, -9);
        assert_eq!(v.brick(), BrickPos::new(-1, -1, -2));
        assert_eq!(v.local_in_brick(), UVec3::new(7, 0, 7));
        assert_eq!(v.chunk(), ChunkPos::new(-1, -1, -1));
        assert_eq!(
            ChunkPos::new(-1, 0, -16).region(),
            RegionPos::new(-1, 0, -1)
        );
    }

    #[test]
    fn world_conversion() {
        let v = VoxelPos::from_world_m(Vec3::new(-0.05, 0.05, 0.1));
        assert_eq!(v, VoxelPos::new(-1, 0, 1));
        assert!(
            (v.center_world_m() - Vec3::new(-0.05, 0.05, 0.15))
                .abs()
                .max_element()
                < 1e-6
        );
    }

    #[test]
    fn index_bijection_exhaustive() {
        for i in 0..512 {
            assert_eq!(brick_voxel_index(brick_voxel_coords(i)), i);
        }
        for i in 0..64 {
            assert_eq!(chunk_brick_index(chunk_brick_coords(i)), i);
        }
        assert_eq!(brick_voxel_index(UVec3::new(1, 0, 0)), 1);
        assert_eq!(brick_voxel_index(UVec3::new(0, 1, 0)), 8);
        assert_eq!(brick_voxel_index(UVec3::new(0, 0, 1)), 64);
    }

    proptest! {
        #[test]
        fn voxel_chunk_round_trip(v in voxel()) {
            let back = v.chunk().origin().0 + v.local_in_chunk().as_ivec3();
            prop_assert_eq!(back, v.0);
        }

        #[test]
        fn voxel_brick_round_trip(v in voxel()) {
            let back = v.brick().origin().0 + v.local_in_brick().as_ivec3();
            prop_assert_eq!(back, v.0);
        }

        #[test]
        fn hierarchy_is_consistent(v in voxel()) {
            prop_assert_eq!(v.brick().chunk(), v.chunk());
            prop_assert_eq!(v.chunk().region(), v.region());
            let b = v.brick();
            let back = b.chunk().brick_origin().0 + b.local_in_chunk().as_ivec3();
            prop_assert_eq!(back, b.0);
            let c = v.chunk();
            let back = c.region().chunk_origin().0 + c.local_in_region().as_ivec3();
            prop_assert_eq!(back, c.0);
        }

        #[test]
        fn chunk_index_bijection(i in 0usize..32768) {
            prop_assert_eq!(chunk_voxel_index(chunk_voxel_coords(i)), i);
        }

        #[test]
        fn world_round_trip(v in voxel()) {
            prop_assert_eq!(VoxelPos::from_world_m(v.center_world_m()), v);
        }
    }
}
