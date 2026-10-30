//! CPU-side description of the GPU data layout: brick grid pointers, brick pool slots, the
//! render volume and the slot allocator. Pure functions, no GPU access, fully unit-tested.
//!
//! The shader constants in `assets/shaders/common.wgsl` are generated from the constants here
//! (see [`crate::shaders`]), so the two cannot drift apart.

use cw_core::consts::{BRICK_SIZE, BRICK_VOLUME, CHUNK_BRICKS, MAX_MATERIALS};
use cw_core::coords::BrickPos;
use cw_core::glam::{IVec3, UVec3};
use cw_core::ids::MaterialId;
use cw_data::{MaterialRegistry, Phase};
use cw_voxel::{Brick, BrickArray, VoxelBounds};

/// `u32` words of the occupancy bitmask at the start of a pool slot (512 bits).
pub const SLOT_BITMASK_WORDS: usize = BRICK_VOLUME / 32;
/// Palette entries per slot (`u16` material ids, two per word).
pub const SLOT_PALETTE_ENTRIES: usize = 16;
/// `u32` words of the palette (16 x `u16`).
pub const SLOT_PALETTE_WORDS: usize = SLOT_PALETTE_ENTRIES / 2;
/// `u32` words of 4-bit palette indices (512 x 4 bits).
pub const SLOT_INDEX_WORDS: usize = BRICK_VOLUME / 8;
/// Word offset of the palette inside a slot.
pub const SLOT_PALETTE_OFFSET: usize = SLOT_BITMASK_WORDS;
/// Word offset of the packed 4-bit indices inside a slot.
pub const SLOT_INDEX_OFFSET: usize = SLOT_PALETTE_OFFSET + SLOT_PALETTE_WORDS;
/// Word offset of the descriptor word inside a slot.
pub const SLOT_DESC_OFFSET: usize = SLOT_INDEX_OFFSET + SLOT_INDEX_WORDS;
/// Size of one pool slot in `u32` words: 16 mask + 8 palette + 64 indices + 1 descriptor = 89.
pub const SLOT_WORDS: usize = SLOT_DESC_OFFSET + 1;
/// Size of one pool slot in bytes.
pub const SLOT_BYTES: u64 = (SLOT_WORDS * 4) as u64;
/// `u32` words of one dense-fallback material record (512 x `u16`).
pub const DENSE_WORDS: usize = BRICK_VOLUME / 2;
/// Size of one dense-fallback record in bytes.
pub const DENSE_BYTES: u64 = (DENSE_WORDS * 4) as u64;
/// Slot descriptor bit: this brick has more than 16 materials; the index of its dense record
/// is stored in the slot's first palette word and the materials live in the dense pool.
pub const DESC_DENSE_FLAG: u32 = 0x8000_0000;
/// Bits of the descriptor holding the number of solid voxels (0..=512).
pub const DESC_SOLID_MASK: u32 = 0x3FF;
/// Bit offset of the dominant solid material (12 bits) in the descriptor.
pub const DESC_DOMINANT_SHIFT: u32 = 12;
/// Brick grid entry flag: the brick is uniform solid and the low 12 bits hold its material.
pub const GRID_SOLID_FLAG: u32 = 0x8000_0000;
/// Mask of the material id in a solid grid entry.
pub const GRID_MATERIAL_MASK: u32 = (MAX_MATERIALS as u32) - 1;
/// Largest number of pool slots a grid entry can address.
pub const MAX_POOL_SLOTS: u32 = GRID_SOLID_FLAG - 2;

/// Decoded brick grid entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridEntry {
    /// Nothing solid in the brick.
    Empty,
    /// Uniform solid brick of this material (no pool slot).
    Solid(MaterialId),
    /// Brick stored in this pool slot.
    Pool(u32),
}

impl GridEntry {
    /// Encodes to the `u32` stored in the GPU brick grid: `0` empty, bit 31 plus material for
    /// uniform solid, otherwise `slot + 1`.
    pub fn encode(self) -> u32 {
        match self {
            GridEntry::Empty => 0,
            GridEntry::Solid(m) => GRID_SOLID_FLAG | (u32::from(m.0) & GRID_MATERIAL_MASK),
            GridEntry::Pool(slot) => {
                debug_assert!(slot < MAX_POOL_SLOTS);
                slot + 1
            }
        }
    }

    /// Inverse of [`GridEntry::encode`].
    pub fn decode(word: u32) -> Self {
        if word == 0 {
            GridEntry::Empty
        } else if word & GRID_SOLID_FLAG != 0 {
            GridEntry::Solid(MaterialId((word & GRID_MATERIAL_MASK) as u16))
        } else {
            GridEntry::Pool(word - 1)
        }
    }
}

/// Which materials count as "solid for ray marching" (everything except gases).
#[derive(Clone, Debug)]
pub struct OpaqueTable {
    opaque: Box<[bool; MAX_MATERIALS]>,
}

impl OpaqueTable {
    /// Builds the table from the registry: every non-gas material is hit by rays.
    pub fn from_registry(registry: &MaterialRegistry) -> Self {
        let mut opaque = Box::new([false; MAX_MATERIALS]);
        for (id, material) in registry.iter() {
            opaque[id.index() & (MAX_MATERIALS - 1)] = material.phase != Phase::Gas;
        }
        Self { opaque }
    }

    /// Builds a table from an explicit predicate (tests).
    pub fn from_fn(f: impl Fn(MaterialId) -> bool) -> Self {
        let mut opaque = Box::new([false; MAX_MATERIALS]);
        for (i, o) in opaque.iter_mut().enumerate() {
            *o = f(MaterialId(i as u16));
        }
        Self { opaque }
    }

    /// Whether rays hit voxels of this material.
    #[inline]
    pub fn is_opaque(&self, m: MaterialId) -> bool {
        self.opaque[m.index() & (MAX_MATERIALS - 1)]
    }
}

/// How a brick is represented on the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BrickClass {
    /// No solid voxel: grid entry 0.
    Empty,
    /// Uniform solid: encoded in the grid entry.
    Solid(MaterialId),
    /// Needs a pool slot.
    Data,
}

/// Classifies a brick for upload.
pub fn classify_brick(brick: &Brick, table: &OpaqueTable) -> BrickClass {
    match brick {
        Brick::Uniform(v) => {
            if table.is_opaque(v.material()) {
                BrickClass::Solid(v.material())
            } else {
                BrickClass::Empty
            }
        }
        Brick::Palette(p) => {
            if p.entries().iter().any(|v| table.is_opaque(v.material())) {
                BrickClass::Data
            } else {
                BrickClass::Empty
            }
        }
        Brick::Dense(d) => {
            if d.iter().any(|v| table.is_opaque(v.material())) {
                BrickClass::Data
            } else {
                BrickClass::Empty
            }
        }
    }
}

/// Result of [`pack_brick`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedBrick {
    /// Number of solid voxels.
    pub solid: u32,
    /// Dominant solid material (ties go to the lowest id).
    pub dominant: MaterialId,
    /// Whether the brick needs a dense record (more than 16 distinct solid materials). The
    /// caller must fill the dense record via the `dense_out` argument of [`pack_brick`] and
    /// put its index into word [`SLOT_PALETTE_OFFSET`] of the slot.
    pub dense: bool,
}

/// Packs a brick's voxels into a pool slot image (`SLOT_WORDS` words):
///
/// - words 0..16: 512-bit occupancy mask (bit `i` = voxel with linear index `i`, x-fastest);
/// - words 16..24: palette of up to 16 solid material ids (`u16`, even entry in the low half),
///   sorted by descending voxel count so entry 0 is the dominant material;
/// - words 24..88: one 4-bit palette index per voxel (voxel `i` in word `24 + i / 8`, nibble
///   `i % 8`; non-solid voxels use index 0);
/// - word 88: descriptor, `solid_count | dominant << 12 | DESC_DENSE_FLAG`.
///
/// If more than 16 distinct solid materials occur, the palette and index words stay zero, the
/// dense flag is set and `dense_out` receives one `u16` material id per voxel (two per word).
pub fn pack_brick(
    voxels: &BrickArray,
    table: &OpaqueTable,
    out: &mut [u32],
    dense_out: &mut [u32],
) -> PackedBrick {
    assert_eq!(out.len(), SLOT_WORDS);
    assert_eq!(dense_out.len(), DENSE_WORDS);
    out.fill(0);
    let mut counts: Vec<(u16, u32)> = Vec::with_capacity(SLOT_PALETTE_ENTRIES + 1);
    let mut solid = 0u32;
    for (i, v) in voxels.iter().enumerate() {
        let m = v.material();
        if table.is_opaque(m) {
            out[i >> 5] |= 1 << (i & 31);
            solid += 1;
            match counts.iter_mut().find(|(id, _)| *id == m.0) {
                Some((_, c)) => *c += 1,
                None => counts.push((m.0, 1)),
            }
        }
    }
    counts.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let dominant = MaterialId(counts.first().map_or(0, |c| c.0));
    let mut desc = solid | (u32::from(dominant.0) << DESC_DOMINANT_SHIFT);
    let dense = counts.len() > SLOT_PALETTE_ENTRIES;
    if dense {
        desc |= DESC_DENSE_FLAG;
        dense_out.fill(0);
        for (i, v) in voxels.iter().enumerate() {
            if table.is_opaque(v.material()) {
                dense_out[i >> 1] |= u32::from(v.material().0) << ((i & 1) * 16);
            }
        }
    } else {
        for (k, (id, _)) in counts.iter().enumerate() {
            out[SLOT_PALETTE_OFFSET + (k >> 1)] |= u32::from(*id) << ((k & 1) * 16);
        }
        for (i, v) in voxels.iter().enumerate() {
            let m = v.material();
            if table.is_opaque(m)
                && let Some(k) = counts.iter().position(|(id, _)| *id == m.0)
            {
                out[SLOT_INDEX_OFFSET + (i >> 3)] |= (k as u32) << ((i & 7) * 4);
            }
        }
    }
    out[SLOT_DESC_OFFSET] = desc;
    PackedBrick {
        solid,
        dominant,
        dense,
    }
}

/// Reads the material of voxel `index` from a packed palette slot (CPU mirror of the shader).
pub fn slot_material(slot: &[u32], index: usize) -> MaterialId {
    let k = ((slot[SLOT_INDEX_OFFSET + (index >> 3)] >> ((index & 7) * 4)) & 15) as usize;
    MaterialId(((slot[SLOT_PALETTE_OFFSET + (k >> 1)] >> ((k & 1) * 16)) & 0xFFFF) as u16)
}

/// Free-list allocator over a fixed number of pool slots.
#[derive(Clone, Debug)]
pub struct SlotAllocator {
    capacity: u32,
    next_unused: u32,
    free: Vec<u32>,
}

impl SlotAllocator {
    /// An allocator for `capacity` slots, all free.
    pub fn new(capacity: u32) -> Self {
        Self {
            capacity,
            next_unused: 0,
            free: Vec::new(),
        }
    }

    /// Allocates a slot: the most recently freed one, else the next never-used one.
    pub fn alloc(&mut self) -> Option<u32> {
        if let Some(slot) = self.free.pop() {
            return Some(slot);
        }
        if self.next_unused < self.capacity {
            self.next_unused += 1;
            Some(self.next_unused - 1)
        } else {
            None
        }
    }

    /// Returns a slot to the free list.
    pub fn release(&mut self, slot: u32) {
        debug_assert!(slot < self.next_unused);
        debug_assert!(!self.free.contains(&slot), "double free of slot {slot}");
        self.free.push(slot);
    }

    /// Slots currently in use.
    pub fn used(&self) -> u32 {
        self.next_unused - self.free.len() as u32
    }

    /// Total slots.
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Highest slot index ever handed out plus one.
    pub fn high_water(&self) -> u32 {
        self.next_unused
    }
}

/// The region of the world mirrored on the GPU, in brick units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VolumeLayout {
    /// Brick coordinates of the volume's minimum corner (becomes the shader's `origin_brick`).
    pub origin_brick: IVec3,
    /// Grid size in bricks.
    pub brick_dims: UVec3,
    /// Coarse occupancy grid size in chunks of `CHUNK_BRICKS`^3 bricks (rounded up).
    pub chunk_dims: UVec3,
    /// Coarsest occupancy grid size in regions of `REGION_CHUNKS_GPU`^3 chunks (rounded up).
    pub region_dims: UVec3,
}

/// Bit index of a brick (relative coordinate) inside its chunk's 64-bit occupancy mask:
/// `x + 4 y + 16 z` of the brick's position within the chunk.
pub fn brick_bit_in_chunk(rel: UVec3) -> u32 {
    let l = rel % UVec3::splat(CHUNK_BRICKS as u32);
    l.x + 4 * l.y + 16 * l.z
}

/// Bricks per chunk (4 x 4 x 4).
pub const BRICKS_PER_CHUNK: usize = (CHUNK_BRICKS * CHUNK_BRICKS * CHUNK_BRICKS) as usize;

/// Chunks per region edge in the GPU's coarsest skip level (not the persistence region).
pub const REGION_CHUNKS_GPU: u32 = 4;

impl VolumeLayout {
    /// Layout covering `bounds`. The bounds are expanded to whole bricks.
    pub fn from_bounds(bounds: VoxelBounds) -> Self {
        let lo = bounds.min.brick().0;
        let hi_vox = bounds.max.0 - IVec3::ONE;
        let hi = hi_vox.div_euclid(IVec3::splat(BRICK_SIZE)) + IVec3::ONE;
        let brick_dims = (hi - lo).max(IVec3::ONE).as_uvec3();
        let chunk_dims = (brick_dims + UVec3::splat(CHUNK_BRICKS as u32 - 1))
            / UVec3::splat(CHUNK_BRICKS as u32);
        let region_dims =
            (chunk_dims + UVec3::splat(REGION_CHUNKS_GPU - 1)) / UVec3::splat(REGION_CHUNKS_GPU);
        Self {
            origin_brick: lo,
            brick_dims,
            chunk_dims,
            region_dims,
        }
    }

    /// Number of bricks in the grid.
    pub fn brick_count(&self) -> usize {
        self.brick_dims.x as usize * self.brick_dims.y as usize * self.brick_dims.z as usize
    }

    /// Number of coarse chunks.
    pub fn chunk_count(&self) -> usize {
        self.chunk_dims.x as usize * self.chunk_dims.y as usize * self.chunk_dims.z as usize
    }

    /// Brick coordinates relative to the volume origin, or `None` outside the volume.
    pub fn relative(&self, pos: BrickPos) -> Option<UVec3> {
        let rel = pos.0 - self.origin_brick;
        (rel.cmpge(IVec3::ZERO).all() && rel.cmplt(self.brick_dims.as_ivec3()).all())
            .then(|| rel.as_uvec3())
    }

    /// Index of a relative brick coordinate in the brick grid. The grid is stored chunk by
    /// chunk: the 64 bricks of a chunk (x-fastest within the chunk) are contiguous, so a ray
    /// walking through a chunk touches one or two cache lines instead of up to four.
    pub fn grid_index(&self, rel: UVec3) -> usize {
        self.chunk_index(rel) * BRICKS_PER_CHUNK + brick_bit_in_chunk(rel) as usize
    }

    /// Number of `u32` entries of the brick grid (whole chunks, so partially covered chunks at
    /// the volume edge are padded).
    pub fn grid_len(&self) -> usize {
        self.chunk_count() * BRICKS_PER_CHUNK
    }

    /// Linear x-fastest index of the chunk containing a relative brick coordinate.
    pub fn chunk_index(&self, rel: UVec3) -> usize {
        let c = rel / UVec3::splat(CHUNK_BRICKS as u32);
        c.x as usize
            + self.chunk_dims.x as usize
                * (c.y as usize + self.chunk_dims.y as usize * c.z as usize)
    }

    /// Number of GPU regions.
    pub fn region_count(&self) -> usize {
        self.region_dims.x as usize * self.region_dims.y as usize * self.region_dims.z as usize
    }

    /// Linear x-fastest index of the region containing a relative brick coordinate.
    pub fn region_index(&self, rel: UVec3) -> usize {
        let c = rel / UVec3::splat(CHUNK_BRICKS as u32 * REGION_CHUNKS_GPU);
        c.x as usize
            + self.region_dims.x as usize
                * (c.y as usize + self.region_dims.y as usize * c.z as usize)
    }

    /// Size of the volume in metres' worth of voxels (per axis).
    pub fn size_voxels(&self) -> UVec3 {
        self.brick_dims * UVec3::splat(BRICK_SIZE as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::coords::VoxelPos;
    use cw_voxel::Voxel;

    fn mat(i: u16) -> MaterialId {
        MaterialId(i)
    }

    #[test]
    fn grid_entry_round_trip() {
        for e in [
            GridEntry::Empty,
            GridEntry::Solid(mat(1)),
            GridEntry::Solid(mat(4095)),
            GridEntry::Pool(0),
            GridEntry::Pool(1_130_000),
        ] {
            assert_eq!(GridEntry::decode(e.encode()), e);
        }
        assert_eq!(GridEntry::Empty.encode(), 0);
        assert_eq!(GridEntry::Pool(0).encode(), 1);
        assert_eq!(GridEntry::Solid(mat(5)).encode(), 0x8000_0005);
        // A pool pointer never collides with the solid flag or with empty.
        assert_eq!(GridEntry::Pool(7).encode() & GRID_SOLID_FLAG, 0);
        assert_ne!(GridEntry::Pool(0).encode(), 0);
    }

    #[test]
    fn slot_size_matches_spec() {
        assert_eq!(SLOT_BITMASK_WORDS, 16);
        assert_eq!(SLOT_PALETTE_WORDS, 8);
        assert_eq!(SLOT_INDEX_WORDS, 64);
        // 88 words of voxel data plus the one-word LOD descriptor.
        assert_eq!(SLOT_DESC_OFFSET, 88);
        assert_eq!(SLOT_WORDS, 89);
        assert_eq!(SLOT_BYTES, 356);
        assert_eq!(DENSE_WORDS, 256);
    }

    fn pack(voxels: &BrickArray, table: &OpaqueTable) -> (Vec<u32>, Vec<u32>, PackedBrick) {
        let mut out = vec![0u32; SLOT_WORDS];
        let mut dense = vec![0u32; DENSE_WORDS];
        let p = pack_brick(voxels, table, &mut out, &mut dense);
        (out, dense, p)
    }

    #[test]
    fn pack_brick_layout() {
        let table = OpaqueTable::from_fn(|m| m.0 != 0 && m.0 != 9);
        let mut voxels = [Voxel::AIR; BRICK_VOLUME];
        voxels[0] = Voxel::from_material(mat(3));
        voxels[1] = Voxel::from_material(mat(4000));
        voxels[2] = Voxel::from_material(mat(4000));
        voxels[31] = Voxel::from_material(mat(2));
        voxels[32] = Voxel::from_material(mat(9)); // gas-like: no mask bit, no palette entry
        voxels[511] = Voxel::from_material(mat(7));
        let (out, _, p) = pack(&voxels, &table);
        assert_eq!(p.solid, 5);
        assert!(!p.dense);
        assert_eq!(p.dominant, mat(4000));
        assert_eq!(out[0], 0b111 | (1 << 31));
        assert_eq!(out[1], 0);
        assert_eq!(out[15], 1 << 31);
        // Palette sorted by count (4000 first), then by id: 4000, 2, 3, 7.
        assert_eq!(out[SLOT_PALETTE_OFFSET], 4000 | (2 << 16));
        assert_eq!(out[SLOT_PALETTE_OFFSET + 1], 3 | (7 << 16));
        // Every solid voxel reads back its material through the palette.
        for (i, v) in voxels.iter().enumerate() {
            if table.is_opaque(v.material()) {
                assert_eq!(slot_material(&out, i), v.material(), "voxel {i}");
            }
        }
        let desc = out[SLOT_DESC_OFFSET];
        assert_eq!(desc & DESC_SOLID_MASK, 5);
        assert_eq!((desc >> DESC_DOMINANT_SHIFT) & 0xFFF, 4000);
        assert_eq!(desc & DESC_DENSE_FLAG, 0);
    }

    #[test]
    fn pack_brick_x_fastest_order() {
        let table = OpaqueTable::from_fn(|m| m.0 != 0);
        let mut voxels = [Voxel::AIR; BRICK_VOLUME];
        let local = UVec3::new(3, 5, 6);
        voxels[cw_core::coords::brick_voxel_index(local)] = Voxel::from_material(mat(1));
        let (out, _, p) = pack(&voxels, &table);
        assert_eq!(p.solid, 1);
        let i = 3 + 8 * 5 + 64 * 6;
        assert_eq!((out[i >> 5] >> (i & 31)) & 1, 1);
        assert_eq!(
            out[..SLOT_BITMASK_WORDS]
                .iter()
                .map(|w| w.count_ones())
                .sum::<u32>(),
            1
        );
        assert_eq!(slot_material(&out, i), mat(1));
    }

    #[test]
    fn pack_brick_dense_fallback_over_16_materials() {
        let table = OpaqueTable::from_fn(|m| m.0 != 0);
        let mut voxels = [Voxel::AIR; BRICK_VOLUME];
        for (i, v) in voxels.iter_mut().enumerate().take(40) {
            *v = Voxel::from_material(mat(1 + (i % 20) as u16));
        }
        let (out, dense, p) = pack(&voxels, &table);
        assert!(p.dense);
        assert_eq!(p.solid, 40);
        assert_ne!(out[SLOT_DESC_OFFSET] & DESC_DENSE_FLAG, 0);
        assert!(
            out[SLOT_PALETTE_OFFSET..SLOT_DESC_OFFSET]
                .iter()
                .all(|w| *w == 0)
        );
        for (i, v) in voxels.iter().enumerate().take(40) {
            let m = (dense[i >> 1] >> ((i & 1) * 16)) & 0xFFFF;
            assert_eq!(m, u32::from(v.material().0));
        }
        // Exactly 16 materials still fit the palette.
        for (i, v) in voxels.iter_mut().enumerate().take(40) {
            *v = Voxel::from_material(mat(1 + (i % 16) as u16));
        }
        let (out, _, p) = pack(&voxels, &table);
        assert!(!p.dense);
        for (i, v) in voxels.iter().enumerate().take(40) {
            assert_eq!(slot_material(&out, i), v.material());
        }
    }

    #[test]
    fn classification() {
        let table = OpaqueTable::from_fn(|m| m.0 != 0 && m.0 != 9);
        assert_eq!(
            classify_brick(&Brick::Uniform(Voxel::AIR), &table),
            BrickClass::Empty
        );
        assert_eq!(
            classify_brick(&Brick::Uniform(Voxel::from_material(mat(9))), &table),
            BrickClass::Empty
        );
        assert_eq!(
            classify_brick(&Brick::Uniform(Voxel::from_material(mat(2))), &table),
            BrickClass::Solid(mat(2))
        );
        let mut b = Brick::Uniform(Voxel::AIR);
        b.set_index(10, Voxel::from_material(mat(2)));
        assert_eq!(classify_brick(&b, &table), BrickClass::Data);
        let mut gas_only = Brick::Uniform(Voxel::AIR);
        gas_only.set_index(10, Voxel::from_material(mat(9)));
        assert_eq!(classify_brick(&gas_only, &table), BrickClass::Empty);
    }

    #[test]
    fn allocator_reuses_freed_slots() {
        let mut a = SlotAllocator::new(3);
        assert_eq!(a.alloc(), Some(0));
        assert_eq!(a.alloc(), Some(1));
        assert_eq!(a.alloc(), Some(2));
        assert_eq!(a.alloc(), None);
        assert_eq!(a.used(), 3);
        a.release(1);
        assert_eq!(a.used(), 2);
        assert_eq!(a.alloc(), Some(1));
        assert_eq!(a.alloc(), None);
        assert_eq!(a.high_water(), 3);
    }

    #[test]
    fn volume_layout_for_test_scene_bounds() {
        let b = VoxelBounds::new(VoxelPos::new(0, 0, 0), VoxelPos::new(2560, 1024, 2560));
        let l = VolumeLayout::from_bounds(b);
        assert_eq!(l.brick_dims, UVec3::new(320, 128, 320));
        assert_eq!(l.chunk_dims, UVec3::new(80, 32, 80));
        assert_eq!(l.region_dims, UVec3::new(20, 8, 20));
        assert_eq!(l.region_index(UVec3::new(16, 0, 0)), 1);
        assert_eq!(l.region_index(UVec3::new(15, 15, 15)), 0);
        assert_eq!(l.brick_count(), 13_107_200);
        assert_eq!(
            l.relative(BrickPos::new(319, 127, 319)),
            Some(UVec3::new(319, 127, 319))
        );
        assert_eq!(l.relative(BrickPos::new(320, 0, 0)), None);
        assert_eq!(l.relative(BrickPos::new(-1, 0, 0)), None);
        // Chunk-blocked layout: bricks of one chunk are contiguous.
        assert_eq!(l.grid_index(UVec3::new(1, 0, 0)), 1);
        assert_eq!(l.grid_index(UVec3::new(0, 1, 0)), 4);
        assert_eq!(l.grid_index(UVec3::new(0, 0, 1)), 16);
        assert_eq!(l.grid_index(UVec3::new(3, 3, 3)), 63);
        assert_eq!(l.grid_index(UVec3::new(4, 0, 0)), 64);
        assert_eq!(l.grid_index(UVec3::new(0, 4, 0)), 80 * 64);
        assert_eq!(l.grid_index(UVec3::new(0, 0, 4)), 80 * 32 * 64);
        assert_eq!(l.grid_len(), 80 * 32 * 80 * 64);
        assert_eq!(l.chunk_index(UVec3::new(4, 0, 0)), 1);
        assert_eq!(l.chunk_index(UVec3::new(3, 3, 3)), 0);
    }

    #[test]
    fn brick_bits_within_chunk() {
        assert_eq!(brick_bit_in_chunk(UVec3::new(0, 0, 0)), 0);
        assert_eq!(brick_bit_in_chunk(UVec3::new(3, 0, 0)), 3);
        assert_eq!(brick_bit_in_chunk(UVec3::new(0, 1, 0)), 4);
        assert_eq!(brick_bit_in_chunk(UVec3::new(0, 0, 1)), 16);
        assert_eq!(brick_bit_in_chunk(UVec3::new(7, 5, 6)), 3 + 4 + 32);
        assert_eq!(brick_bit_in_chunk(UVec3::new(3, 3, 3)), 63);
    }

    #[test]
    fn volume_layout_rounds_up_unaligned_bounds() {
        let b = VoxelBounds::new(VoxelPos::new(-3, 0, 0), VoxelPos::new(13, 8, 8));
        let l = VolumeLayout::from_bounds(b);
        assert_eq!(l.origin_brick, IVec3::new(-1, 0, 0));
        assert_eq!(l.brick_dims, UVec3::new(3, 1, 1));
        assert_eq!(l.chunk_dims, UVec3::new(1, 1, 1));
    }
}
