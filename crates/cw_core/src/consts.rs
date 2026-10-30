//! World-scale constants (see `docs/PLAN.md` section 3).

/// Edge length of one voxel in metres.
pub const VOXEL_SIZE_M: f32 = 0.1;
/// Edge length of a brick in voxels.
pub const BRICK_SIZE: i32 = 8;
/// Edge length of a chunk in bricks.
pub const CHUNK_BRICKS: i32 = 4;
/// Edge length of a chunk in voxels.
pub const CHUNK_SIZE: i32 = 32;
/// Edge length of a region in chunks.
pub const REGION_CHUNKS: i32 = 16;
/// Maximum number of materials; material ids occupy 12 bits of a packed voxel.
pub const MAX_MATERIALS: usize = 4096;
/// Fixed simulation rate in ticks per second.
pub const TICK_RATE_HZ: u32 = 20;

/// Number of voxels in a brick.
pub const BRICK_VOLUME: usize = (BRICK_SIZE * BRICK_SIZE * BRICK_SIZE) as usize;
/// Number of voxels in a chunk.
pub const CHUNK_VOLUME: usize = (CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE) as usize;
/// Number of bricks in a chunk.
pub const CHUNK_BRICK_VOLUME: usize = (CHUNK_BRICKS * CHUNK_BRICKS * CHUNK_BRICKS) as usize;

const _: () = assert!(CHUNK_SIZE == BRICK_SIZE * CHUNK_BRICKS);
const _: () = assert!(BRICK_SIZE > 0 && CHUNK_BRICKS > 0 && REGION_CHUNKS > 0);

const _: () = assert!(MAX_MATERIALS == 1 << 12);
