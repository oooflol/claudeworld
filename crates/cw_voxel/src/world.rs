//! The sparse voxel world: a hash map of chunks with bounds, edits and dirty tracking.

use crate::brick::{Brick, BrickArray};
use crate::chunk::Chunk;
use crate::voxel::Voxel;
use cw_core::consts::{BRICK_SIZE, BRICK_VOLUME, CHUNK_BRICKS, CHUNK_SIZE};
use cw_core::coords::{
    BrickPos, ChunkPos, VoxelPos, brick_voxel_index, chunk_brick_coords, chunk_brick_index,
};
use cw_core::glam::{IVec3, UVec3, Vec3};
use rustc_hash::FxHashMap;

// Chunk and brick sizes are powers of two, so floor division is an arithmetic shift and the
// local offset is a mask. This is the hot path of every voxel access.
const BRICK_SHIFT: i32 = BRICK_SIZE.trailing_zeros() as i32;
const CHUNK_SHIFT: i32 = CHUNK_SIZE.trailing_zeros() as i32;
const _: () = assert!(BRICK_SIZE == 1 << BRICK_SHIFT && CHUNK_SIZE == 1 << CHUNK_SHIFT);

/// The shared "missing chunk" brick returned by [`VoxelWorld::brick`].
static AIR_BRICK: Brick = Brick::Uniform(Voxel::AIR);

/// Inclusive-exclusive axis-aligned voxel box: `min <= p < max` on every axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoxelBounds {
    /// Inclusive minimum corner.
    pub min: VoxelPos,
    /// Exclusive maximum corner.
    pub max: VoxelPos,
}

impl VoxelBounds {
    /// Creates bounds from corners; `max` is exclusive.
    pub fn new(min: VoxelPos, max: VoxelPos) -> Self {
        debug_assert!(min.0.cmple(max.0).all(), "bounds min must not exceed max");
        Self { min, max }
    }

    /// Whether the voxel lies inside.
    #[inline]
    pub fn contains(&self, p: VoxelPos) -> bool {
        p.0.cmpge(self.min.0).all() && p.0.cmplt(self.max.0).all()
    }

    /// Whether the whole brick lies inside.
    pub fn contains_brick(&self, b: BrickPos) -> bool {
        let o = b.origin().0;
        o.cmpge(self.min.0).all() && (o + IVec3::splat(BRICK_SIZE)).cmple(self.max.0).all()
    }

    /// Extent in voxels per axis.
    pub fn size(&self) -> IVec3 {
        self.max.0 - self.min.0
    }
}

/// Storage statistics, see [`VoxelWorld::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorldStats {
    /// Number of stored (non-empty) chunks.
    pub chunks: usize,
    /// Bricks inside stored chunks by representation: `[uniform, palette, dense]`.
    /// Includes uniform-air bricks of partially filled chunks.
    pub bricks_by_kind: [usize; 3],
    /// Approximate heap + inline memory in bytes (chunks, bricks, hash table).
    pub memory_bytes: usize,
}

/// A borrowed brick. For positions in missing chunks this is a shared uniform-air brick.
pub type BrickRef<'a> = &'a Brick;

/// Sparse voxel storage. A missing chunk means all air.
///
/// Voxel writes outside [`VoxelWorld::bounds`] are ignored; reads outside return
/// [`Voxel::AIR`]. Changes are tracked per brick (see [`VoxelWorld::take_dirty_bricks`]).
#[derive(Debug)]
pub struct VoxelWorld {
    bounds: VoxelBounds,
    chunks: FxHashMap<ChunkPos, Box<Chunk>>,
    /// Chunks that went from clean to dirty since the last `take_dirty_bricks`.
    dirty_chunks: Vec<ChunkPos>,
    /// Dirty bricks of chunks that were removed before their flags were consumed.
    orphan_dirty: Vec<BrickPos>,
}

#[inline]
fn split(p: VoxelPos) -> (ChunkPos, UVec3) {
    (
        ChunkPos(p.0 >> CHUNK_SHIFT),
        (p.0 & IVec3::splat(CHUNK_SIZE - 1)).as_uvec3(),
    )
}

impl VoxelWorld {
    /// An empty (all-air) world with the given bounds.
    pub fn new(bounds: VoxelBounds) -> Self {
        Self {
            bounds,
            chunks: FxHashMap::default(),
            dirty_chunks: Vec::new(),
            orphan_dirty: Vec::new(),
        }
    }

    /// The world bounds.
    pub fn bounds(&self) -> VoxelBounds {
        self.bounds
    }

    /// The chunk at `pos`, if stored.
    pub fn chunk(&self, pos: ChunkPos) -> Option<&Chunk> {
        self.chunks.get(&pos).map(|c| &**c)
    }

    /// Number of stored chunks.
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// All stored chunk positions in ascending (x, y, z lexicographic) order.
    pub fn chunk_positions_sorted(&self) -> Vec<ChunkPos> {
        let mut v: Vec<ChunkPos> = self.chunks.keys().copied().collect();
        v.sort_unstable();
        v
    }

    /// The voxel at `pos`; [`Voxel::AIR`] outside the bounds or in missing chunks.
    #[inline]
    pub fn get(&self, pos: VoxelPos) -> Voxel {
        if !self.bounds.contains(pos) {
            return Voxel::AIR;
        }
        let (cp, local) = split(pos);
        match self.chunks.get(&cp) {
            Some(c) => c.get(local),
            None => Voxel::AIR,
        }
    }

    /// Records that `cp` may have turned dirty. Call with the dirty mask from before the edit.
    #[inline]
    fn note_dirty(dirty_chunks: &mut Vec<ChunkPos>, cp: ChunkPos, was_clean: bool, now: u64) {
        if was_clean && now != 0 {
            dirty_chunks.push(cp);
        }
    }

    /// Sets the voxel at `pos`. Returns `false` (and does nothing) if `pos` is outside the
    /// bounds, `true` otherwise (including when the value was already equal).
    ///
    /// Does not compact: a chunk that becomes all air through single-voxel writes is only
    /// removed by [`VoxelWorld::compact`] or by bulk edits that touch it.
    #[inline]
    pub fn set(&mut self, pos: VoxelPos, v: Voxel) -> bool {
        if !self.bounds.contains(pos) {
            return false;
        }
        let (cp, local) = split(pos);
        let chunk = match self.chunks.get_mut(&cp) {
            Some(c) => c,
            None if v == Voxel::AIR => return true,
            None => self.chunks.entry(cp).or_default(),
        };
        let was_clean = chunk.dirty() == 0;
        chunk.set(local, v);
        Self::note_dirty(&mut self.dirty_chunks, cp, was_clean, chunk.dirty());
        true
    }

    /// The brick at `pos`. Bricks in missing chunks are a shared uniform-air brick.
    #[inline]
    pub fn brick(&self, pos: BrickPos) -> BrickRef<'_> {
        match self
            .chunks
            .get(&ChunkPos(pos.0 >> (CHUNK_SHIFT - BRICK_SHIFT)))
        {
            Some(c) => c.brick_at(chunk_brick_index(
                (pos.0 & IVec3::splat(CHUNK_BRICKS - 1)).as_uvec3(),
            )),
            None => &AIR_BRICK,
        }
    }

    /// Installs a whole brick (generator fast path). Marks it dirty. Returns `false` and does
    /// nothing if the brick is not entirely inside the bounds.
    ///
    /// The brick is stored as given; call [`Brick::compact`] first for the smallest form.
    pub fn set_brick(&mut self, pos: BrickPos, brick: Brick) -> bool {
        if !self.bounds.contains_brick(pos) {
            return false;
        }
        let cp = pos.chunk();
        let index = chunk_brick_index(pos.local_in_chunk());
        let all_air = brick.is_all_air();
        let chunk = match self.chunks.get_mut(&cp) {
            Some(c) => c,
            None if all_air => return true,
            None => self.chunks.entry(cp).or_default(),
        };
        let was_clean = chunk.dirty() == 0;
        chunk.set_brick(index, brick);
        Self::note_dirty(&mut self.dirty_chunks, cp, was_clean, chunk.dirty());
        if all_air && chunk.is_all_air() {
            self.remove_chunk(cp);
        }
        true
    }

    /// Removes a chunk, preserving its unconsumed dirty flags.
    fn remove_chunk(&mut self, cp: ChunkPos) {
        if let Some(mut chunk) = self.chunks.remove(&cp) {
            push_dirty_bricks(&mut self.orphan_dirty, cp, chunk.take_dirty());
        }
    }

    /// Sets the box `min..max` (exclusive max, clipped to the bounds) to `v`.
    ///
    /// Fully covered bricks become `Uniform` without touching individual voxels. Chunks that
    /// end up all air are removed.
    pub fn fill_box(&mut self, min: VoxelPos, max: VoxelPos, v: Voxel) {
        let lo = min.0.max(self.bounds.min.0);
        let hi = max.0.min(self.bounds.max.0);
        if !lo.cmplt(hi).all() {
            return;
        }
        let c_lo = lo >> CHUNK_SHIFT;
        let c_hi = (hi - 1) >> CHUNK_SHIFT;
        for cz in c_lo.z..=c_hi.z {
            for cy in c_lo.y..=c_hi.y {
                for cx in c_lo.x..=c_hi.x {
                    let cp = ChunkPos::new(cx, cy, cz);
                    let origin = cp.origin().0;
                    let chunk = match self.chunks.get_mut(&cp) {
                        Some(c) => c,
                        None if v == Voxel::AIR => continue,
                        None => self.chunks.entry(cp).or_default(),
                    };
                    let was_clean = chunk.dirty() == 0;
                    // Overlap in chunk-local voxel coordinates.
                    let l_lo = lo.max(origin) - origin;
                    let l_hi = hi.min(origin + IVec3::splat(CHUNK_SIZE)) - origin;
                    let b_lo = l_lo >> BRICK_SHIFT;
                    let b_hi = (l_hi - 1) >> BRICK_SHIFT;
                    for bz in b_lo.z..=b_hi.z {
                        for by in b_lo.y..=b_hi.y {
                            for bx in b_lo.x..=b_hi.x {
                                let b = IVec3::new(bx, by, bz);
                                let bo = b << BRICK_SHIFT;
                                let r_lo = (l_lo.max(bo) - bo).as_uvec3();
                                let r_hi =
                                    (l_hi.min(bo + IVec3::splat(BRICK_SIZE)) - bo).as_uvec3();
                                let full =
                                    r_lo == UVec3::ZERO && r_hi == UVec3::splat(BRICK_SIZE as u32);
                                let index = chunk_brick_index(b.as_uvec3());
                                chunk.edit_brick(index, |brick| {
                                    let changed = brick.fill_region(r_lo, r_hi, v);
                                    if changed && !full {
                                        brick.compact();
                                    }
                                    changed
                                });
                            }
                        }
                    }
                    Self::note_dirty(&mut self.dirty_chunks, cp, was_clean, chunk.dirty());
                    if v == Voxel::AIR && chunk.is_all_air() {
                        self.remove_chunk(cp);
                    }
                }
            }
        }
    }

    /// General brush primitive: applies `f(pos, old) -> new` to every in-bounds voxel whose
    /// centre lies within `radius_m` of `center` (metres). Visits voxels in a deterministic
    /// order (bricks by z, y, x, then voxels x-fastest). Returns the number of voxels changed.
    ///
    /// Touched bricks are compacted and chunks that become all air are removed.
    pub fn edit_sphere(
        &mut self,
        center: Vec3,
        radius_m: f32,
        mut f: impl FnMut(VoxelPos, Voxel) -> Voxel,
    ) -> usize {
        if radius_m.is_nan() || radius_m < 0.0 {
            return 0;
        }
        let lo = VoxelPos::from_world_m(center - Vec3::splat(radius_m))
            .0
            .max(self.bounds.min.0);
        let hi =
            (VoxelPos::from_world_m(center + Vec3::splat(radius_m)).0 + 1).min(self.bounds.max.0);
        if !lo.cmplt(hi).all() {
            return 0;
        }
        let r2 = radius_m * radius_m;
        let b_lo = lo >> BRICK_SHIFT;
        let b_hi = (hi - 1) >> BRICK_SHIFT;
        let mut changed_total = 0;
        let mut touched: Vec<ChunkPos> = Vec::new();
        let mut edits: Vec<(u16, Voxel)> = Vec::with_capacity(BRICK_VOLUME);
        for bz in b_lo.z..=b_hi.z {
            for by in b_lo.y..=b_hi.y {
                for bx in b_lo.x..=b_hi.x {
                    let bp = BrickPos::new(bx, by, bz);
                    let origin = bp.origin().0;
                    let v_lo = lo.max(origin) - origin;
                    let v_hi = hi.min(origin + IVec3::splat(BRICK_SIZE)) - origin;
                    edits.clear();
                    let brick = self.brick(bp);
                    for z in v_lo.z..v_hi.z {
                        for y in v_lo.y..v_hi.y {
                            for x in v_lo.x..v_hi.x {
                                let local = IVec3::new(x, y, z);
                                let pos = VoxelPos(origin + local);
                                let d = pos.center_world_m() - center;
                                if d.length_squared() > r2 {
                                    continue;
                                }
                                let index = brick_voxel_index(local.as_uvec3());
                                let old = brick.get_index(index);
                                let new = f(pos, old);
                                if new != old {
                                    edits.push((index as u16, new));
                                }
                            }
                        }
                    }
                    if edits.is_empty() {
                        continue;
                    }
                    changed_total += edits.len();
                    let cp = bp.chunk();
                    let chunk = self.chunks.entry(cp).or_default();
                    let was_clean = chunk.dirty() == 0;
                    let bi = chunk_brick_index(bp.local_in_chunk());
                    chunk.edit_brick(bi, |brick| {
                        for &(i, v) in &edits {
                            brick.set_index(usize::from(i), v);
                        }
                        brick.compact();
                        true
                    });
                    Self::note_dirty(&mut self.dirty_chunks, cp, was_clean, chunk.dirty());
                    touched.push(cp);
                }
            }
        }
        touched.dedup();
        touched.sort_unstable();
        touched.dedup();
        for cp in touched {
            if self.chunks.get(&cp).is_some_and(|c| c.is_all_air()) {
                self.remove_chunk(cp);
            }
        }
        changed_total
    }

    /// Compacts every brick and removes chunks that are entirely air.
    pub fn compact(&mut self) {
        let mut empty = Vec::new();
        for (&cp, chunk) in &mut self.chunks {
            chunk.compact();
            if chunk.is_all_air() {
                empty.push(cp);
            }
        }
        empty.sort_unstable();
        for cp in empty {
            self.remove_chunk(cp);
        }
    }

    /// Returns all bricks changed since the last call, sorted ascending and deduplicated,
    /// and clears their dirty flags.
    pub fn take_dirty_bricks(&mut self) -> Vec<BrickPos> {
        let mut out = std::mem::take(&mut self.orphan_dirty);
        for cp in std::mem::take(&mut self.dirty_chunks) {
            if let Some(chunk) = self.chunks.get_mut(&cp) {
                push_dirty_bricks(&mut out, cp, chunk.take_dirty());
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Storage statistics.
    pub fn stats(&self) -> WorldStats {
        let mut s = WorldStats {
            chunks: self.chunks.len(),
            ..WorldStats::default()
        };
        for chunk in self.chunks.values() {
            s.memory_bytes += chunk.memory_bytes();
            for (_, b) in chunk.bricks() {
                s.bricks_by_kind[b.kind_index()] += 1;
            }
        }
        s.memory_bytes +=
            self.chunks.capacity() * (std::mem::size_of::<(ChunkPos, Box<Chunk>)>() + 1);
        s
    }

    /// A 64-bit hash of the world's *content*: independent of representation (compacted or
    /// not), insertion order and hash-map layout. Equal contents give equal hashes; used by
    /// determinism tests. Not cryptographic; the algorithm is fixed.
    pub fn content_hash(&self) -> u64 {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        let mix = |h: u64, x: u64| (h.rotate_left(5) ^ x).wrapping_mul(K);
        let mut h = mix(0, self.bounds.min.0.x as u64);
        for c in [
            self.bounds.min.0.y,
            self.bounds.min.0.z,
            self.bounds.max.0.x,
            self.bounds.max.0.y,
            self.bounds.max.0.z,
        ] {
            h = mix(h, c as u64);
        }
        let mut buf: BrickArray = [Voxel::AIR; BRICK_VOLUME];
        for cp in self.chunk_positions_sorted() {
            let Some(chunk) = self.chunk(cp) else {
                continue;
            };
            for (i, brick) in chunk.bricks() {
                let uniform = brick.is_uniform();
                if uniform == Some(Voxel::AIR) {
                    continue;
                }
                let bp = cp.brick_origin().0 + chunk_brick_coords(i).as_ivec3();
                h = mix(h, bp.x as u64);
                h = mix(h, bp.y as u64);
                h = mix(h, bp.z as u64);
                if let Some(v) = uniform {
                    h = mix(h, 1);
                    h = mix(h, u64::from(v.raw()));
                } else {
                    h = mix(h, 2);
                    brick.write_to(&mut buf);
                    for v in &buf {
                        h = mix(h, u64::from(v.raw()));
                    }
                }
            }
        }
        h
    }
}

fn push_dirty_bricks(out: &mut Vec<BrickPos>, cp: ChunkPos, mut mask: u64) {
    let origin = cp.brick_origin().0;
    while mask != 0 {
        let i = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        out.push(BrickPos(origin + chunk_brick_coords(i).as_ivec3()));
    }
}
