//! CPU-side description of the GPU data layout: brick grid pointers, brick pool slots, the
//! render volume and the slot allocator. Pure functions, no GPU access, fully unit-tested.
//!
//! The shader constants in `assets/shaders/common.wgsl` are generated from the constants here
//! (see [`crate::shaders`]), so the two cannot drift apart.

use cw_core::consts::{BRICK_VOLUME, CHUNK_BRICKS, MAX_MATERIALS};
use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::{IVec3, UVec3};
use cw_core::ids::MaterialId;
use cw_data::{MaterialRegistry, Phase};
use cw_voxel::{BURNING_STATE_BIT, Brick, BrickArray, Voxel, VoxelBounds};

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
/// Word offset of the mid-LOD occupancy mask (4x4x4 cells of 2x2x2 voxels, 64 bits).
pub const SLOT_MID_MASK_OFFSET: usize = SLOT_DESC_OFFSET + 1;
/// Word offset of the mid-LOD palette indices (one 4-bit index per cell, 8 words).
pub const SLOT_MID_INDEX_OFFSET: usize = SLOT_MID_MASK_OFFSET + 2;
/// Size of one pool slot in `u32` words: 16 mask + 8 palette + 64 indices + 1 descriptor + 2 mid
/// mask + 8 mid indices = 99.
pub const SLOT_WORDS: usize = SLOT_MID_INDEX_OFFSET + 8;
/// Size of one pool slot in bytes.
pub const SLOT_BYTES: u64 = (SLOT_WORDS * 4) as u64;
/// `u32` words of one dense-fallback material record (512 x `u16`).
pub const DENSE_WORDS: usize = BRICK_VOLUME / 2;
/// Size of one dense-fallback record in bytes.
pub const DENSE_BYTES: u64 = (DENSE_WORDS * 4) as u64;
/// Slot descriptor bit: this brick has more than 16 materials; the index of its dense record
/// is stored in the slot's first palette word and the materials live in the dense pool.
pub const DESC_DENSE_FLAG: u32 = 0x8000_0000;
/// Slot descriptor bit: the brick holds at least one liquid voxel. Such bricks never degrade
/// below the mid LOD, so the water level stays within 0.1 m of the true one.
pub const DESC_LIQUID_FLAG: u32 = 0x4000_0000;
/// Bits of the descriptor holding the number of solid voxels (0..=512).
pub const DESC_SOLID_MASK: u32 = 0x3FF;
/// Bit offset of the surface material (12 bits) in the descriptor: the material most columns of
/// the brick show from above, which is what a coarse LOD cube should be coloured with.
pub const DESC_SURFACE_SHIFT: u32 = 12;
/// Bit offset of the fill code of a liquid voxel inside its 16-bit palette entry (the material
/// id uses the low 12 bits). Code 0 is a full voxel; 1 to 14 are partial fills of
/// `(code * 16 + 8) / 256` of the voxel's height.
pub const FILL_SHIFT: u32 = 12;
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
    liquid: Box<[bool; MAX_MATERIALS]>,
}

impl OpaqueTable {
    /// Builds the table from the registry: every non-gas material is hit by rays.
    pub fn from_registry(registry: &MaterialRegistry) -> Self {
        let mut opaque = Box::new([false; MAX_MATERIALS]);
        let mut liquid = Box::new([false; MAX_MATERIALS]);
        for (id, material) in registry.iter() {
            opaque[id.index() & (MAX_MATERIALS - 1)] = material.phase != Phase::Gas;
            liquid[id.index() & (MAX_MATERIALS - 1)] = material.phase == Phase::Liquid;
        }
        Self { opaque, liquid }
    }

    /// Builds a table from an explicit predicate (tests); no material is a liquid.
    pub fn from_fn(f: impl Fn(MaterialId) -> bool) -> Self {
        let mut opaque = Box::new([false; MAX_MATERIALS]);
        for (i, o) in opaque.iter_mut().enumerate() {
            *o = f(MaterialId(i as u16));
        }
        Self {
            opaque,
            liquid: Box::new([false; MAX_MATERIALS]),
        }
    }

    /// Marks the materials for which `f` is true as liquids (tests).
    pub fn with_liquids(mut self, f: impl Fn(MaterialId) -> bool) -> Self {
        for (i, l) in self.liquid.iter_mut().enumerate() {
            *l = f(MaterialId(i as u16));
        }
        self
    }

    /// Whether this material is a liquid.
    #[inline]
    pub fn is_liquid(&self, m: MaterialId) -> bool {
        self.liquid[m.index() & (MAX_MATERIALS - 1)]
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

/// Fill code of a liquid voxel's `aux` byte (see [`FILL_SHIFT`]): 0 for a full voxel (`aux` 0
/// means full, as does 240 or more), else `aux / 16` clamped to 1..=14.
pub fn fill_code(aux: u8) -> u16 {
    if aux == 0 || aux >= 240 {
        0
    } else {
        u16::from((aux >> 4).max(1))
    }
}

/// The fill code (bits 12 to 15 of a palette key) that marks a burning voxel of a solid
/// material. Fill codes of liquids run from 0 to 14, so 15 is free.
pub const BURNING_FILL_CODE: u16 = 15;

/// The 16-bit palette key of a voxel: its material, plus the fill code for liquids, or
/// [`BURNING_FILL_CODE`] for a burning solid (`state` bit [`BURNING_STATE_BIT`]).
#[inline]
pub fn palette_key(v: Voxel, table: &OpaqueTable) -> u16 {
    let m = v.material();
    if table.is_liquid(m) {
        m.0 | (fill_code(v.aux()) << FILL_SHIFT)
    } else if v.state() & BURNING_STATE_BIT != 0 {
        m.0 | (BURNING_FILL_CODE << FILL_SHIFT)
    } else {
        m.0
    }
}

/// Classifies a brick for upload.
pub fn classify_brick(brick: &Brick, table: &OpaqueTable) -> BrickClass {
    match brick {
        Brick::Uniform(v) => {
            if table.is_opaque(v.material()) {
                if palette_key(*v, table) != v.material().0 {
                    // A partially filled liquid needs a palette to carry its fill level.
                    BrickClass::Data
                } else {
                    BrickClass::Solid(v.material())
                }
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
    /// Dominant solid material by voxel count (ties go to the lowest id).
    pub dominant: MaterialId,
    /// Material most often found at the top of a column of the brick (ties go to the lowest id).
    pub surface: MaterialId,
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
/// - word 88: descriptor, `solid_count | surface << 12 | DESC_LIQUID_FLAG | DESC_DENSE_FLAG`;
/// - words 89..91: mid-LOD occupancy, 4x4x4 cells of 2x2x2 voxels (bit `x + 4y + 16z`), a cell is
///   solid when at least 4 of its 8 voxels are;
/// - words 91..99: one 4-bit palette index per mid cell (the most common solid material of the
///   cell, ties to the lower index; all zero for dense bricks, whose cells use the surface material).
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
        if table.is_opaque(v.material()) {
            let key = palette_key(*v, table);
            out[i >> 5] |= 1 << (i & 31);
            solid += 1;
            match counts.iter_mut().find(|(id, _)| *id == key) {
                Some((_, c)) => *c += 1,
                None => counts.push((key, 1)),
            }
        }
    }
    counts.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let dominant = MaterialId(
        counts
            .first()
            .map_or(0, |c| c.0 & GRID_MATERIAL_MASK as u16),
    );
    let surface = surface_material(voxels, table).unwrap_or(dominant);
    let mut desc = solid | (u32::from(surface.0) << DESC_SURFACE_SHIFT);
    let dense = counts.len() > SLOT_PALETTE_ENTRIES;
    if dense {
        desc |= DESC_DENSE_FLAG;
        dense_out.fill(0);
        for (i, v) in voxels.iter().enumerate() {
            if table.is_opaque(v.material()) {
                dense_out[i >> 1] |= u32::from(palette_key(*v, table)) << ((i & 1) * 16);
            }
        }
    } else {
        for (k, (id, _)) in counts.iter().enumerate() {
            out[SLOT_PALETTE_OFFSET + (k >> 1)] |= u32::from(*id) << ((k & 1) * 16);
        }
        for (i, v) in voxels.iter().enumerate() {
            if table.is_opaque(v.material())
                && let Some(k) = counts
                    .iter()
                    .position(|(id, _)| *id == palette_key(*v, table))
            {
                out[SLOT_INDEX_OFFSET + (i >> 3)] |= (k as u32) << ((i & 7) * 4);
            }
        }
    }
    if voxels.iter().any(|v| table.is_liquid(v.material())) {
        desc |= DESC_LIQUID_FLAG;
    }
    out[SLOT_DESC_OFFSET] = desc;
    pack_mid_lod(voxels, table, &counts, dense, out);
    PackedBrick {
        solid,
        dominant,
        surface,
        dense,
    }
}

/// The solid material found most often as the topmost solid voxel of the 64 columns of a brick.
fn surface_material(voxels: &BrickArray, table: &OpaqueTable) -> Option<MaterialId> {
    let mut counts: Vec<(u16, u32)> = Vec::with_capacity(4);
    for z in 0..8usize {
        for x in 0..8usize {
            let top = (0..8usize)
                .rev()
                .map(|y| voxels[x + 8 * y + 64 * z].material())
                .find(|m| table.is_opaque(*m));
            if let Some(m) = top {
                match counts.iter_mut().find(|(id, _)| *id == m.0) {
                    Some((_, c)) => *c += 1,
                    None => counts.push((m.0, 1)),
                }
            }
        }
    }
    counts.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    counts.first().map(|c| MaterialId(c.0))
}

/// Fills the mid-LOD words of a slot (see [`pack_brick`]). `palette` is the slot's palette order.
/// Each 2×2×2 sub-cell votes by the topmost opaque voxel in each of its four `(x, z)` columns so
/// thin surface cover (grass, snow, wildflowers) stays visible instead of being outvoted by the
/// soil underneath.
fn pack_mid_lod(
    voxels: &BrickArray,
    table: &OpaqueTable,
    palette: &[(u16, u32)],
    dense: bool,
    out: &mut [u32],
) {
    for cz in 0..4usize {
        for cy in 0..4usize {
            for cx in 0..4usize {
                let mut solid = 0u32;
                let mut votes = [0u8; SLOT_PALETTE_ENTRIES];
                for dz in 0..2usize {
                    for dx in 0..2usize {
                        let (x, z) = (cx * 2 + dx, cz * 2 + dz);
                        let top = voxels[x + 8 * (cy * 2 + 1) + 64 * z];
                        let bot = voxels[x + 8 * (cy * 2) + 64 * z];
                        let top_ok = table.is_opaque(top.material());
                        let bot_ok = table.is_opaque(bot.material());
                        solid += u32::from(top_ok) + u32::from(bot_ok);
                        let chosen = if top_ok {
                            Some(top)
                        } else if bot_ok {
                            Some(bot)
                        } else {
                            None
                        };
                        if let Some(v) = chosen
                            && !dense
                            && let Some(p) = palette
                                .iter()
                                .position(|(id, _)| *id == palette_key(v, table))
                        {
                            votes[p] += 1;
                        }
                    }
                }
                if solid < 4 {
                    continue;
                }
                let c = cx + 4 * cy + 16 * cz;
                out[SLOT_MID_MASK_OFFSET + (c >> 5)] |= 1 << (c & 31);
                let mut best = 0usize;
                for (p, v) in votes.iter().enumerate() {
                    if *v > votes[best] {
                        best = p;
                    }
                }
                out[SLOT_MID_INDEX_OFFSET + (c >> 3)] |= (best as u32) << ((c & 7) * 4);
            }
        }
    }
}

/// Reads the palette entry (material plus fill code) of voxel `index` from a packed palette slot.
fn slot_key(slot: &[u32], index: usize) -> u16 {
    let k = ((slot[SLOT_INDEX_OFFSET + (index >> 3)] >> ((index & 7) * 4)) & 15) as usize;
    ((slot[SLOT_PALETTE_OFFSET + (k >> 1)] >> ((k & 1) * 16)) & 0xFFFF) as u16
}

/// Reads the material of voxel `index` from a packed palette slot (CPU mirror of the shader).
pub fn slot_material(slot: &[u32], index: usize) -> MaterialId {
    MaterialId(slot_key(slot, index) & GRID_MATERIAL_MASK as u16)
}

/// Reads the fill code of voxel `index` (0 for full voxels and non-burning solids,
/// [`BURNING_FILL_CODE`] for a burning solid) from a packed palette slot (CPU mirror of the
/// shader).
pub fn slot_fill_code(slot: &[u32], index: usize) -> u16 {
    slot_key(slot, index) >> FILL_SHIFT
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

/// Chunk grid entry flag: the chunk is not loaded (rendered from the world plan, if any).
pub const CHUNK_UNLOADED_FLAG: u32 = 0x8000_0000;
/// Chunk grid entry flag: the whole chunk is one solid material (low 12 bits).
pub const CHUNK_UNIFORM_FLAG: u32 = 0x4000_0000;
/// Largest number of brick blocks a chunk grid entry can address.
pub const MAX_BLOCKS: u32 = CHUNK_UNIFORM_FLAG - 2;
/// `u32` words of one brick block: a 64-bit occupancy mask of the chunk's bricks (2 words)
/// followed by the 64 brick grid entries (x-fastest inside the chunk).
pub const BLOCK_WORDS: usize = 2 + BRICKS_PER_CHUNK;
/// Size of one brick block in bytes.
pub const BLOCK_BYTES: u64 = (BLOCK_WORDS * 4) as u64;
/// Word offset of the first brick entry inside a block.
pub const BLOCK_ENTRY_OFFSET: usize = 2;

/// Decoded chunk grid entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkEntry {
    /// Loaded and empty (air, or only gas).
    Air,
    /// Not loaded.
    Unloaded,
    /// Loaded, entirely one solid material.
    Uniform(MaterialId),
    /// Loaded and mixed: index of its brick block.
    Block(u32),
}

impl ChunkEntry {
    /// Encodes to the `u32` stored in the chunk grid.
    pub fn encode(self) -> u32 {
        match self {
            ChunkEntry::Air => 0,
            ChunkEntry::Unloaded => CHUNK_UNLOADED_FLAG,
            ChunkEntry::Uniform(m) => CHUNK_UNIFORM_FLAG | (u32::from(m.0) & GRID_MATERIAL_MASK),
            ChunkEntry::Block(b) => {
                debug_assert!(b < MAX_BLOCKS);
                b + 1
            }
        }
    }

    /// Inverse of [`ChunkEntry::encode`].
    pub fn decode(word: u32) -> Self {
        if word == 0 {
            ChunkEntry::Air
        } else if word & CHUNK_UNLOADED_FLAG != 0 {
            ChunkEntry::Unloaded
        } else if word & CHUNK_UNIFORM_FLAG != 0 {
            ChunkEntry::Uniform(MaterialId((word & GRID_MATERIAL_MASK) as u16))
        } else {
            ChunkEntry::Block(word - 1)
        }
    }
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

/// The window of chunks mirrored on the GPU.
///
/// The window is `dims` chunks large (each axis a multiple of [`REGION_CHUNKS_GPU`]) and its
/// minimum corner is `origin`, a multiple of [`REGION_CHUNKS_GPU`] chunks. The grids are
/// *toroidal*: the slot of an absolute chunk position is its coordinate modulo `dims`, so moving
/// the window by whole regions never moves any data; only the slabs that enter the window are
/// rewritten. Slot order is x, then z, then y (y fastest): a vertical column is contiguous and
/// an entering x slab or z slab is a handful of contiguous runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowLayout {
    /// Window size in chunks.
    pub dims: UVec3,
}

impl WindowLayout {
    /// A layout with the given size; each axis is rounded up to a multiple of 4 chunks.
    pub fn new(dims: UVec3) -> Self {
        let r = REGION_CHUNKS_GPU;
        let up = |v: u32| v.max(1).div_ceil(r) * r;
        Self {
            dims: UVec3::new(up(dims.x), up(dims.y), up(dims.z)),
        }
    }

    /// Smallest layout covering `bounds` (fixed, non-scrolling worlds); also returns the origin.
    pub fn covering(bounds: VoxelBounds) -> (Self, IVec3) {
        let r = REGION_CHUNKS_GPU as i32;
        let lo = bounds.min.chunk().0.div_euclid(IVec3::splat(r)) * r;
        let hi_vox = (bounds.max.0 - IVec3::ONE).max(bounds.min.0);
        let hi = VoxelPos(hi_vox).chunk().0 + IVec3::ONE;
        let dims = (hi - lo).max(IVec3::ONE).as_uvec3();
        (Self::new(dims), lo)
    }

    /// Number of chunk grid slots.
    pub fn chunk_count(&self) -> usize {
        self.dims.x as usize * self.dims.y as usize * self.dims.z as usize
    }

    /// Window size in regions.
    pub fn region_dims(&self) -> UVec3 {
        self.dims / REGION_CHUNKS_GPU
    }

    /// Number of region slots.
    pub fn region_count(&self) -> usize {
        let r = self.region_dims();
        r.x as usize * r.y as usize * r.z as usize
    }

    /// Chunk grid slot of an absolute chunk position (toroidal).
    #[inline]
    pub fn chunk_slot(&self, pos: ChunkPos) -> usize {
        let p = pos.0.rem_euclid(self.dims.as_ivec3()).as_uvec3();
        (p.x as usize * self.dims.z as usize + p.z as usize) * self.dims.y as usize + p.y as usize
    }

    /// Region slot of the region containing an absolute chunk position (toroidal).
    #[inline]
    pub fn region_slot(&self, pos: ChunkPos) -> usize {
        let r = self.region_dims();
        let p = pos
            .0
            .div_euclid(IVec3::splat(REGION_CHUNKS_GPU as i32))
            .rem_euclid(r.as_ivec3())
            .as_uvec3();
        (p.x as usize * r.z as usize + p.z as usize) * r.y as usize + p.y as usize
    }

    /// Whether `pos` lies in the window whose minimum corner is `origin`.
    pub fn contains(&self, origin: IVec3, pos: ChunkPos) -> bool {
        let rel = pos.0 - origin;
        rel.cmpge(IVec3::ZERO).all() && rel.cmplt(self.dims.as_ivec3()).all()
    }

    /// `origin mod dims`: the physical offset the shader adds to window-relative chunk
    /// coordinates (before wrapping) to find a slot.
    pub fn wrap_offset(&self, origin: IVec3) -> UVec3 {
        origin.rem_euclid(self.dims.as_ivec3()).as_uvec3()
    }

    /// The origin for a window centred on `centre` (x and z only; `origin_y` is kept), aligned to
    /// whole regions.
    pub fn origin_for_centre(&self, centre: ChunkPos, origin_y: i32) -> IVec3 {
        let r = REGION_CHUNKS_GPU as i32;
        let half = self.dims.as_ivec3() / 2;
        let lo = (centre.0 - half).div_euclid(IVec3::splat(r)) * r;
        IVec3::new(lo.x, origin_y, lo.z)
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
        // 88 words of voxel data, the one-word LOD descriptor, 2 + 8 mid-LOD words.
        assert_eq!(SLOT_DESC_OFFSET, 88);
        assert_eq!(SLOT_MID_MASK_OFFSET, 89);
        assert_eq!(SLOT_MID_INDEX_OFFSET, 91);
        assert_eq!(SLOT_WORDS, 99);
        assert_eq!(SLOT_BYTES, 396);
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
        assert_eq!((desc >> DESC_SURFACE_SHIFT) & 0xFFF, 4000);
        assert_eq!(desc & DESC_DENSE_FLAG, 0);
    }

    #[test]
    fn pack_brick_mid_lod_majority_and_liquid_flag() {
        let table = OpaqueTable::from_fn(|m| m.0 != 0).with_liquids(|m| m.0 == 9);
        let mut voxels = [Voxel::AIR; BRICK_VOLUME];
        // Cell (1, 2, 3): voxels (2..4, 4..6, 6..8). Fill 4 of 8 with material 5 and 1 with 6.
        let cell = [(2, 4, 6), (3, 4, 6), (2, 5, 6), (3, 5, 6), (2, 4, 7)];
        for (n, (x, y, z)) in cell.iter().enumerate() {
            let m = if n < 4 { 5 } else { 6 };
            voxels[x + 8 * y + 64 * z] = Voxel::from_material(mat(m));
        }
        // Cell (0, 0, 0): only 3 solid voxels, below the majority threshold.
        for v in voxels.iter_mut().take(3) {
            *v = Voxel::from_material(mat(7));
        }
        let (out, _, p) = pack(&voxels, &table);
        assert_eq!(p.solid, 8);
        let c = 1 + 4 * 2 + 16 * 3;
        let mask =
            u64::from(out[SLOT_MID_MASK_OFFSET]) | (u64::from(out[SLOT_MID_MASK_OFFSET + 1]) << 32);
        assert_eq!(mask, 1u64 << c);
        // Palette order: 5 (4 voxels), then 6 / 7 by count and id.
        let k = (out[SLOT_MID_INDEX_OFFSET + (c >> 3)] >> ((c & 7) * 4)) & 15;
        assert_eq!(k, 0);
        assert_eq!(out[SLOT_DESC_OFFSET] & DESC_LIQUID_FLAG, 0);
        voxels[0] = Voxel::from_material(mat(9));
        let (out, _, _) = pack(&voxels, &table);
        assert_ne!(out[SLOT_DESC_OFFSET] & DESC_LIQUID_FLAG, 0);
    }

    #[test]
    fn liquid_fill_codes_travel_in_the_palette() {
        assert_eq!(fill_code(0), 0);
        assert_eq!(fill_code(255), 0);
        assert_eq!(fill_code(240), 0);
        assert_eq!(fill_code(239), 14);
        assert_eq!(fill_code(1), 1);
        assert_eq!(fill_code(128), 8);
        let table = OpaqueTable::from_fn(|m| m.0 != 0).with_liquids(|m| m.0 == 9);
        let mut voxels = [Voxel::AIR; BRICK_VOLUME];
        voxels[0] = Voxel::from_material(mat(9));
        voxels[1] = Voxel::from_material(mat(9)).with_aux(128);
        voxels[2] = Voxel::from_material(mat(5)).with_aux(128);
        let (out, _, p) = pack(&voxels, &table);
        assert_eq!(p.dominant, mat(5));
        assert_eq!(slot_material(&out, 0), mat(9));
        assert_eq!(slot_fill_code(&out, 0), 0);
        assert_eq!(slot_material(&out, 1), mat(9));
        assert_eq!(slot_fill_code(&out, 1), 8);
        // Only liquids carry a fill code.
        assert_eq!(slot_material(&out, 2), mat(5));
        assert_eq!(slot_fill_code(&out, 2), 0);
        // A uniform brick of a partial liquid needs a pool slot, a full one stays in the grid.
        let part = Brick::Uniform(Voxel::from_material(mat(9)).with_aux(100));
        assert_eq!(classify_brick(&part, &table), BrickClass::Data);
        let full = Brick::Uniform(Voxel::from_material(mat(9)));
        assert_eq!(classify_brick(&full, &table), BrickClass::Solid(mat(9)));
    }

    #[test]
    fn burning_solids_carry_a_flag_in_the_palette() {
        let table = OpaqueTable::from_fn(|m| m.0 != 0).with_liquids(|m| m.0 == 9);
        let burning = Voxel::from_material(mat(5)).with_state(BURNING_STATE_BIT);
        let mut voxels = [Voxel::AIR; BRICK_VOLUME];
        voxels[0] = Voxel::from_material(mat(5));
        voxels[1] = burning;
        // Other state bits do not count, and a liquid keeps its fill code.
        voxels[2] = Voxel::from_material(mat(5)).with_state(1);
        voxels[3] = Voxel::from_material(mat(9))
            .with_aux(128)
            .with_state(BURNING_STATE_BIT);
        let (out, _, _) = pack(&voxels, &table);
        assert_eq!(slot_material(&out, 1), mat(5));
        assert_eq!(slot_fill_code(&out, 0), 0);
        assert_eq!(slot_fill_code(&out, 1), BURNING_FILL_CODE);
        assert_eq!(slot_fill_code(&out, 2), 0);
        assert_eq!(slot_fill_code(&out, 3), 8);
        // A uniform brick of burning voxels needs its palette; an unlit one stays in the grid.
        let lit = Brick::Uniform(burning);
        assert_eq!(classify_brick(&lit, &table), BrickClass::Data);
        let cold = Brick::Uniform(Voxel::from_material(mat(5)));
        assert_eq!(classify_brick(&cold, &table), BrickClass::Solid(mat(5)));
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
    fn window_covering_test_scene_bounds() {
        let b = VoxelBounds::new(VoxelPos::new(0, 0, 0), VoxelPos::new(2560, 1024, 2560));
        let (l, origin) = WindowLayout::covering(b);
        assert_eq!(origin, IVec3::ZERO);
        assert_eq!(l.dims, UVec3::new(80, 32, 80));
        assert_eq!(l.region_dims(), UVec3::new(20, 8, 20));
        assert_eq!(l.chunk_count(), 80 * 32 * 80);
        assert_eq!(l.region_count(), 20 * 8 * 20);
        // y is the fastest axis, then z, then x.
        assert_eq!(l.chunk_slot(ChunkPos::new(0, 1, 0)), 1);
        assert_eq!(l.chunk_slot(ChunkPos::new(0, 0, 1)), 32);
        assert_eq!(l.chunk_slot(ChunkPos::new(1, 0, 0)), 32 * 80);
        assert!(l.contains(origin, ChunkPos::new(79, 31, 79)));
        assert!(!l.contains(origin, ChunkPos::new(80, 0, 0)));
        assert!(!l.contains(origin, ChunkPos::new(-1, 0, 0)));
    }

    #[test]
    fn window_slots_are_toroidal_and_match_the_shader_rule() {
        let l = WindowLayout::new(UVec3::new(8, 4, 12));
        // A position and its images one window away share a slot.
        let a = ChunkPos::new(3, 2, 5);
        for (dx, dz) in [(8, 0), (-8, 0), (0, 12), (16, -24)] {
            let b = ChunkPos::new(3 + dx, 2, 5 + dz);
            assert_eq!(l.chunk_slot(a), l.chunk_slot(b));
            assert_eq!(l.region_slot(a), l.region_slot(b));
        }
        // Inside a window all slots are distinct and in range.
        let origin = IVec3::new(-20, 0, 36);
        let mut seen = std::collections::HashSet::new();
        for x in 0..8 {
            for y in 0..4 {
                for z in 0..12 {
                    let p = ChunkPos(origin + IVec3::new(x, y, z));
                    assert!(l.contains(origin, p));
                    assert!(seen.insert(l.chunk_slot(p)));
                    assert!(l.chunk_slot(p) < l.chunk_count());
                    assert!(l.region_slot(p) < l.region_count());
                }
            }
        }
        assert_eq!(seen.len(), l.chunk_count());
        // The shader's rule: slot of a relative position = wrap(rel + origin mod dims).
        let wrap = |p: UVec3, d: UVec3| {
            UVec3::new(
                if p.x >= d.x { p.x - d.x } else { p.x },
                if p.y >= d.y { p.y - d.y } else { p.y },
                if p.z >= d.z { p.z - d.z } else { p.z },
            )
        };
        let off = l.wrap_offset(origin);
        let rd = l.region_dims();
        for rel in [
            UVec3::new(0, 0, 0),
            UVec3::new(7, 3, 11),
            UVec3::new(5, 1, 9),
        ] {
            let w = wrap(rel + off, l.dims);
            let slot = (w.x as usize * 12 + w.z as usize) * 4 + w.y as usize;
            let pos = ChunkPos(origin + rel.as_ivec3());
            assert_eq!(slot, l.chunk_slot(pos));
            let rw = wrap(rel / 4 + off / 4, rd);
            let rslot =
                (rw.x as usize * rd.z as usize + rw.z as usize) * rd.y as usize + rw.y as usize;
            assert_eq!(rslot, l.region_slot(pos));
        }
    }

    #[test]
    fn window_origin_is_region_aligned() {
        let l = WindowLayout::new(UVec3::new(152, 160, 152));
        assert_eq!(l.dims, UVec3::new(152, 160, 152));
        let o = l.origin_for_centre(ChunkPos::new(641, 70, 639), 0);
        assert_eq!(o.y, 0);
        assert_eq!(o.x % 4, 0);
        assert_eq!(o.z % 4, 0);
        assert!((641 - (o.x + 76)).abs() <= 4);
        assert!((639 - (o.z + 76)).abs() <= 4);
        assert_eq!(
            WindowLayout::new(UVec3::new(5, 1, 9)).dims,
            UVec3::new(8, 4, 12)
        );
    }

    #[test]
    fn chunk_entry_round_trip() {
        for e in [
            ChunkEntry::Air,
            ChunkEntry::Unloaded,
            ChunkEntry::Uniform(mat(1)),
            ChunkEntry::Uniform(mat(4095)),
            ChunkEntry::Block(0),
            ChunkEntry::Block(500_000),
        ] {
            assert_eq!(ChunkEntry::decode(e.encode()), e);
        }
        assert_eq!(ChunkEntry::Air.encode(), 0);
        assert_eq!(BLOCK_WORDS, 66);
        let flags = CHUNK_UNLOADED_FLAG | CHUNK_UNIFORM_FLAG;
        assert_eq!(ChunkEntry::Block(7).encode() & flags, 0);
        assert_ne!(ChunkEntry::Block(0).encode(), 0);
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
    fn window_covering_rounds_up_unaligned_bounds() {
        let b = VoxelBounds::new(VoxelPos::new(-3, 0, 0), VoxelPos::new(13, 8, 8));
        let (l, origin) = WindowLayout::covering(b);
        assert_eq!(origin, IVec3::new(-4, 0, 0));
        assert_eq!(l.dims, UVec3::new(8, 4, 4));
    }
}
