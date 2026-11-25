//! The sparse voxel world: a hash map of chunks with bounds, edits and dirty tracking.

use crate::brick::{Brick, BrickArray};
use crate::chunk::Chunk;
use crate::voxel::Voxel;
use cw_core::consts::{BRICK_SIZE, BRICK_VOLUME, CHUNK_BRICK_VOLUME, CHUNK_BRICKS, CHUNK_SIZE};
use cw_core::coords::{
    BrickPos, ChunkPos, VoxelPos, brick_voxel_coords, brick_voxel_index, chunk_brick_coords,
    chunk_brick_index,
};
use cw_core::glam::{IVec3, UVec3, Vec3};
use rustc_hash::FxHashMap;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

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
    /// Number of stored non-empty chunks: mixed chunks plus uniform chunks that are not air.
    pub chunks: usize,
    /// Of those, chunks stored as a single uniform value (about 16 bytes each).
    pub uniform_chunks: usize,
    /// Loaded chunks that are entirely air (also single-value slots).
    pub air_chunks: usize,
    /// Bricks inside mixed chunks by representation: `[uniform, palette, dense]`.
    /// Includes uniform-air bricks of partially filled chunks.
    pub bricks_by_kind: [usize; 3],
    /// Approximate heap + inline memory in bytes (chunks, bricks, hash table).
    pub memory_bytes: usize,
}

/// A brick. Borrowed for mixed chunks and for missing chunks (a shared uniform-air brick),
/// owned (a 16-byte uniform brick) for chunks stored as a single value.
pub type BrickRef<'a> = Cow<'a, Brick>;

/// The storage of one loaded chunk.
#[derive(Clone, Debug)]
pub enum ChunkSlot {
    /// Every voxel of the chunk has this value (deep rock, open sky): about 16 bytes.
    Uniform(Voxel),
    /// A chunk with at least one edited or varying brick.
    Mixed(Box<Chunk>),
}

impl ChunkSlot {
    /// A full [`Chunk`] with the same contents (clean: version 0, nothing dirty).
    pub fn to_chunk(&self) -> Chunk {
        match self {
            ChunkSlot::Uniform(v) => {
                Chunk::from_bricks(std::array::from_fn(|_| Brick::Uniform(*v)))
            }
            ChunkSlot::Mixed(c) => {
                let mut copy = (**c).clone();
                copy.take_dirty();
                copy
            }
        }
    }

    /// The single value if the whole chunk is uniform by content.
    pub fn uniform_value(&self) -> Option<Voxel> {
        match self {
            ChunkSlot::Uniform(v) => Some(*v),
            ChunkSlot::Mixed(c) => c.uniform_value(),
        }
    }
}

/// Everything that changed in one chunk since the last [`VoxelWorld::take_dirty_chunks`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkDelta {
    /// The chunk.
    pub pos: ChunkPos,
    /// Bricks whose content changed (bit `i` = linear brick index `i`).
    pub bricks: u64,
    /// The chunk was inserted, removed, or switched between uniform and mixed storage: its
    /// whole state must be re-read (use [`VoxelWorld::slot`]).
    pub structural: bool,
}

/// How [`crate::raycast_with`] treats chunks that are not loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnloadedPolicy {
    /// Unloaded chunks read as air (the behaviour of a fully resident world).
    Air,
    /// Entering an unloaded chunk is a hit: you cannot dig into or place through the unknown.
    Hit,
}

/// Bounding box, in chunk-local voxel coordinates (inclusive), of the voxels one edit log entry
/// covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EditBox {
    /// Smallest changed local coordinate on each axis.
    pub min: [u8; 3],
    /// Largest changed local coordinate on each axis.
    pub max: [u8; 3],
}

impl EditBox {
    /// The whole chunk.
    pub const FULL: EditBox = EditBox {
        min: [0; 3],
        max: [CHUNK_SIZE as u8 - 1; 3],
    };

    /// The box of a single voxel.
    #[inline]
    pub fn voxel(local: UVec3) -> Self {
        let l = [local.x as u8, local.y as u8, local.z as u8];
        Self { min: l, max: l }
    }

    /// The box `lo..=hi` (chunk-local, inclusive).
    #[inline]
    pub fn span(lo: UVec3, hi: UVec3) -> Self {
        Self {
            min: [lo.x as u8, lo.y as u8, lo.z as u8],
            max: [hi.x as u8, hi.y as u8, hi.z as u8],
        }
    }

    /// The smallest box containing both.
    #[inline]
    pub fn union(self, o: Self) -> Self {
        Self {
            min: [
                self.min[0].min(o.min[0]),
                self.min[1].min(o.min[1]),
                self.min[2].min(o.min[2]),
            ],
            max: [
                self.max[0].max(o.max[0]),
                self.max[1].max(o.max[1]),
                self.max[2].max(o.max[2]),
            ],
        }
    }

    /// The chunk offsets (each axis -1, 0 or 1; `(0, 0, 0)` first) whose voxels lie within
    /// `reach_voxels` of a voxel of this box: the chunks a subsystem that reads up to
    /// `reach_voxels` across chunk borders must look at again after this edit. A reach of 0
    /// gives only the chunk itself; a reach of [`CHUNK_SIZE`] or more gives all 27.
    pub fn neighbour_offsets(&self, reach_voxels: i32) -> Vec<IVec3> {
        let axis = |a: usize| {
            let lo = i32::from(self.min[a]) < reach_voxels;
            let hi = i32::from(self.max[a]) >= CHUNK_SIZE - reach_voxels;
            [Some(0), lo.then_some(-1), hi.then_some(1)]
        };
        let (ax, ay, az) = (axis(0), axis(1), axis(2));
        let mut v = Vec::with_capacity(27);
        for dz in az.into_iter().flatten() {
            for dy in ay.into_iter().flatten() {
                for dx in ax.into_iter().flatten() {
                    v.push(IVec3::new(dx, dy, dz));
                }
            }
        }
        v
    }
}

/// What the edit APIs did to one chunk since the last [`VoxelWorld::take_edit_log`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkEdit {
    /// Bounding box of every voxel whose value changed (any field).
    pub changed: EditBox,
    /// Bounding box of the voxels whose *material* changed, `None` when only state, aux or
    /// temperature bits changed (for example fill levels of water).
    pub material_changed: Option<EditBox>,
}

impl ChunkEdit {
    fn record(&mut self, changed: EditBox, material: Option<EditBox>) {
        self.changed = self.changed.union(changed);
        self.material_changed = match (self.material_changed, material) {
            (Some(a), Some(b)) => Some(a.union(b)),
            (a, b) => a.or(b),
        };
    }

    /// Merges another entry of the same chunk into this one.
    pub fn merge(&mut self, other: &ChunkEdit) {
        self.record(other.changed, other.material_changed);
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Pending {
    mask: u64,
    structural: bool,
}

/// Sparse voxel storage. A missing chunk reads as air but is *not loaded*: see
/// [`VoxelWorld::is_loaded`].
///
/// Voxel writes outside [`VoxelWorld::bounds`] are ignored; reads outside return
/// [`Voxel::AIR`]. Two independent change trackers exist:
///
/// - **dirty** (for the renderer): per brick and per chunk, see [`VoxelWorld::take_dirty_chunks`];
///   set by edits *and* by [`VoxelWorld::insert_chunk`] / [`VoxelWorld::remove_chunk`].
/// - **modified** (for saving): the chunks changed by the edit APIs (`set`, `fill_box`,
///   `edit_sphere`, `set_brick`); chunks inserted from a generator or a save are not modified.
#[derive(Debug)]
pub struct VoxelWorld {
    bounds: VoxelBounds,
    chunks: FxHashMap<ChunkPos, ChunkSlot>,
    /// Mixed chunks that went from clean to dirty since the last `take_dirty_chunks`.
    dirty_chunks: Vec<ChunkPos>,
    /// Dirty state detached from chunks (removed, demoted or inserted chunks).
    pending: BTreeMap<ChunkPos, Pending>,
    modified: BTreeSet<ChunkPos>,
    /// Chunks changed by the edit APIs since the last `take_edited_chunks` (simulation wake log).
    edited: FxHashMap<ChunkPos, ChunkEdit>,
    edits_need_loaded: bool,
    /// Counts the replacements of whole chunk slots (see [`VoxelWorld::slot_epoch`]).
    slot_epoch: u64,
}

#[inline]
fn split(p: VoxelPos) -> (ChunkPos, UVec3) {
    (
        ChunkPos(p.0 >> CHUNK_SHIFT),
        (p.0 & IVec3::splat(CHUNK_SIZE - 1)).as_uvec3(),
    )
}

impl VoxelWorld {
    /// An empty world with the given bounds: no chunk is loaded, everything reads as air.
    pub fn new(bounds: VoxelBounds) -> Self {
        Self {
            bounds,
            chunks: FxHashMap::default(),
            dirty_chunks: Vec::new(),
            pending: BTreeMap::new(),
            modified: BTreeSet::new(),
            edited: FxHashMap::default(),
            edits_need_loaded: false,
            slot_epoch: 0,
        }
    }

    /// The world bounds.
    pub fn bounds(&self) -> VoxelBounds {
        self.bounds
    }

    /// When set, edits that touch a chunk that is not loaded are ignored instead of creating
    /// the chunk (a streamed world must never invent a chunk holding only an edit, because it
    /// would then shadow the generated terrain). Off by default.
    pub fn set_edits_need_loaded(&mut self, on: bool) {
        self.edits_need_loaded = on;
    }

    /// Whether edits need a loaded chunk, i.e. this is a streamed world where an unloaded chunk
    /// means "not generated here" rather than air.
    pub fn edits_need_loaded(&self) -> bool {
        self.edits_need_loaded
    }

    /// Counts the events that replace a whole chunk (insert, remove, demotion to a single value,
    /// compaction). A mixed chunk's [`Chunk::version`] only grows while the chunk object lives;
    /// together with this epoch, "same slot kind, same version, same epoch" means "same
    /// contents", which lets readers fingerprint a neighbourhood of chunks cheaply.
    pub fn slot_epoch(&self) -> u64 {
        self.slot_epoch
    }

    /// The storage of the chunk at `pos`, `None` if it is not loaded.
    pub fn slot(&self, pos: ChunkPos) -> Option<&ChunkSlot> {
        self.chunks.get(&pos)
    }

    /// The chunk at `pos` if it is loaded and stored as a mixed chunk (`None` for unloaded and
    /// for single-value chunks; use [`VoxelWorld::slot`] to tell them apart).
    pub fn chunk(&self, pos: ChunkPos) -> Option<&Chunk> {
        match self.chunks.get(&pos) {
            Some(ChunkSlot::Mixed(c)) => Some(c),
            _ => None,
        }
    }

    /// Number of non-empty stored chunks (mixed, or uniform with a non-air value).
    pub fn chunk_count(&self) -> usize {
        self.chunks
            .values()
            .filter(|s| !matches!(s, ChunkSlot::Uniform(v) if *v == Voxel::AIR))
            .count()
    }

    /// Number of loaded chunks, including entirely-air ones.
    pub fn loaded_chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Whether the chunk is loaded (stored, possibly as air). Unloaded is not the same as air.
    #[inline]
    pub fn is_loaded(&self, pos: ChunkPos) -> bool {
        self.chunks.contains_key(&pos)
    }

    /// Declares that a chunk the source reported as all air is loaded. Does nothing if the
    /// chunk is already loaded. Returns whether anything changed. Not an edit (not modified).
    pub fn mark_loaded_air(&mut self, pos: ChunkPos) -> bool {
        if self.chunks.contains_key(&pos) {
            return false;
        }
        self.chunks.insert(pos, ChunkSlot::Uniform(Voxel::AIR));
        self.pending.entry(pos).or_default().structural = true;
        true
    }

    /// Inserts a chunk from a generator or a save, replacing any loaded chunk at `pos`. All its
    /// bricks become dirty for the renderer; the chunk is **not** marked modified. A chunk whose
    /// voxels are all equal is stored as a single value. Returns `false` (and drops the chunk)
    /// if the chunk is not entirely inside the bounds.
    pub fn insert_chunk(&mut self, pos: ChunkPos, mut chunk: Chunk) -> bool {
        let lo = pos.origin();
        let hi = VoxelPos(lo.0 + IVec3::splat(CHUNK_SIZE));
        if lo.0.cmplt(self.bounds.min.0).any() || hi.0.cmpgt(self.bounds.max.0).any() {
            return false;
        }
        self.detach_dirty(pos);
        chunk.take_dirty();
        let slot = match chunk.uniform_value() {
            Some(v) => ChunkSlot::Uniform(v),
            None => ChunkSlot::Mixed(Box::new(chunk)),
        };
        self.chunks.insert(pos, slot);
        self.slot_epoch += 1;
        let p = self.pending.entry(pos).or_default();
        p.mask = !0;
        p.structural = true;
        true
    }

    /// Removes a loaded chunk (for example when it streams out) and returns its contents.
    /// The renderer is told through a structural [`ChunkDelta`]. The modified flag is left
    /// alone: save a modified chunk *before* removing it, then
    /// [`VoxelWorld::clear_modified`].
    pub fn remove_chunk(&mut self, pos: ChunkPos) -> Option<Chunk> {
        self.detach_dirty(pos);
        let slot = self.chunks.remove(&pos)?;
        self.slot_epoch += 1;
        self.pending.entry(pos).or_default().structural = true;
        Some(match slot {
            ChunkSlot::Uniform(v) => ChunkSlot::Uniform(v).to_chunk(),
            ChunkSlot::Mixed(c) => *c,
        })
    }

    /// Chunks changed by the edit APIs since they were last saved, sorted ascending.
    /// Clears the set.
    pub fn take_modified(&mut self) -> Vec<ChunkPos> {
        std::mem::take(&mut self.modified).into_iter().collect()
    }

    /// Chunks whose voxels were changed by an edit API (`set`, `fill_box`, `edit_sphere`,
    /// `set_brick`) since the last call, sorted ascending. Clears the log. This is the wake
    /// signal of the simulation (independent of the save and renderer trackers). Edits that
    /// do not change a value are not logged.
    pub fn take_edited_chunks(&mut self) -> Vec<ChunkPos> {
        self.take_edit_log().into_iter().map(|(c, _)| c).collect()
    }

    /// Like [`VoxelWorld::take_edited_chunks`], with what changed in each chunk (bounding boxes
    /// of the changed voxels, see [`ChunkEdit`]). Sorted by chunk; clears the log.
    pub fn take_edit_log(&mut self) -> Vec<(ChunkPos, ChunkEdit)> {
        let mut v: Vec<(ChunkPos, ChunkEdit)> = self.edited.drain().collect();
        v.sort_unstable_by_key(|(c, _)| *c);
        v
    }

    /// Adds an entry to the wake log.
    #[inline]
    fn log_edit(&mut self, cp: ChunkPos, changed: EditBox, material: Option<EditBox>) {
        self.edited
            .entry(cp)
            .and_modify(|e| e.record(changed, material))
            .or_insert(ChunkEdit {
                changed,
                material_changed: material,
            });
    }

    /// Whether the chunk was changed by an edit and not yet saved.
    pub fn is_modified(&self, pos: ChunkPos) -> bool {
        self.modified.contains(&pos)
    }

    /// Number of chunks currently marked modified.
    pub fn modified_count(&self) -> usize {
        self.modified.len()
    }

    /// Marks a chunk modified again (for example after a failed save).
    pub fn mark_modified(&mut self, pos: ChunkPos) {
        self.modified.insert(pos);
    }

    /// Clears the modified flag of one chunk (after it was saved).
    pub fn clear_modified(&mut self, pos: ChunkPos) {
        self.modified.remove(&pos);
    }

    /// Moves the live dirty mask of a mixed chunk into `pending` (before the slot changes).
    fn detach_dirty(&mut self, pos: ChunkPos) {
        if let Some(ChunkSlot::Mixed(c)) = self.chunks.get_mut(&pos) {
            let m = c.take_dirty();
            if m != 0 {
                self.pending.entry(pos).or_default().mask |= m;
            }
        }
    }

    /// All loaded chunk positions in ascending (x, y, z lexicographic) order.
    pub fn chunk_positions_sorted(&self) -> Vec<ChunkPos> {
        let mut v: Vec<ChunkPos> = self.chunks.keys().copied().collect();
        v.sort_unstable();
        v
    }

    /// The voxel at `pos`; [`Voxel::AIR`] outside the bounds or in unloaded chunks.
    #[inline]
    pub fn get(&self, pos: VoxelPos) -> Voxel {
        if !self.bounds.contains(pos) {
            return Voxel::AIR;
        }
        let (cp, local) = split(pos);
        match self.chunks.get(&cp) {
            Some(ChunkSlot::Mixed(c)) => c.get(local),
            Some(ChunkSlot::Uniform(v)) => *v,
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

    /// The mixed chunk at `cp` ready for an edit: promotes a single-value chunk, creates a
    /// chunk when none is loaded (unless edits need a loaded chunk, then `None`).
    fn edit_chunk(&mut self, cp: ChunkPos) -> Option<&mut Chunk> {
        match self.chunks.get(&cp) {
            None => {
                if self.edits_need_loaded {
                    return None;
                }
                self.chunks.insert(cp, ChunkSlot::Mixed(Box::default()));
                self.pending.entry(cp).or_default().structural = true;
            }
            Some(ChunkSlot::Uniform(v)) => {
                let v = *v;
                let chunk = Chunk::from_bricks(std::array::from_fn(|_| Brick::Uniform(v)));
                self.chunks.insert(cp, ChunkSlot::Mixed(Box::new(chunk)));
                self.pending.entry(cp).or_default().structural = true;
            }
            Some(ChunkSlot::Mixed(_)) => {}
        }
        match self.chunks.get_mut(&cp) {
            Some(ChunkSlot::Mixed(c)) => Some(c),
            _ => None,
        }
    }

    /// Sets the voxel at `pos`. Returns `false` (and does nothing) if `pos` is outside the
    /// bounds or (with [`VoxelWorld::set_edits_need_loaded`]) in an unloaded chunk, `true`
    /// otherwise (including when the value was already equal).
    ///
    /// Does not compact: a chunk that becomes all air through single-voxel writes is only
    /// demoted by [`VoxelWorld::compact`] or by bulk edits that touch it.
    #[inline]
    pub fn set(&mut self, pos: VoxelPos, v: Voxel) -> bool {
        if !self.bounds.contains(pos) {
            return false;
        }
        let (cp, local) = split(pos);
        match self.chunks.get(&cp) {
            Some(ChunkSlot::Uniform(u)) if *u == v => return true,
            None if self.edits_need_loaded => return false,
            None if v == Voxel::AIR => return true,
            _ => {}
        }
        let Some(chunk) = self.edit_chunk(cp) else {
            return false;
        };
        let was_clean = chunk.dirty() == 0;
        let old = chunk.get(local);
        let changed = chunk.set(local, v);
        let now = chunk.dirty();
        Self::note_dirty(&mut self.dirty_chunks, cp, was_clean, now);
        if changed {
            self.modified.insert(cp);
            let b = EditBox::voxel(local);
            self.log_edit(cp, b, (old.material() != v.material()).then_some(b));
        }
        true
    }

    /// The brick at `pos`. Bricks in unloaded chunks read as a uniform air brick.
    #[inline]
    pub fn brick(&self, pos: BrickPos) -> BrickRef<'_> {
        self.brick_loaded(pos).unwrap_or(Cow::Borrowed(&AIR_BRICK))
    }

    /// The brick at `pos`, `None` if its chunk is not loaded.
    #[inline]
    pub fn brick_loaded(&self, pos: BrickPos) -> Option<BrickRef<'_>> {
        match self
            .chunks
            .get(&ChunkPos(pos.0 >> (CHUNK_SHIFT - BRICK_SHIFT)))?
        {
            ChunkSlot::Mixed(c) => Some(Cow::Borrowed(c.brick_at(chunk_brick_index(
                (pos.0 & IVec3::splat(CHUNK_BRICKS - 1)).as_uvec3(),
            )))),
            ChunkSlot::Uniform(v) => Some(Cow::Owned(Brick::Uniform(*v))),
        }
    }

    /// Installs a whole brick (generator fast path). Marks it dirty and modified. Returns
    /// `false` and does nothing if the brick is not entirely inside the bounds (or, with
    /// [`VoxelWorld::set_edits_need_loaded`], in an unloaded chunk).
    ///
    /// The brick is stored as given; call [`Brick::compact`] first for the smallest form.
    pub fn set_brick(&mut self, pos: BrickPos, brick: Brick) -> bool {
        if !self.bounds.contains_brick(pos) {
            return false;
        }
        let cp = pos.chunk();
        let index = chunk_brick_index(pos.local_in_chunk());
        let all_air = brick.is_all_air();
        match self.chunks.get(&cp) {
            None if self.edits_need_loaded => return false,
            None if all_air => return true,
            _ => {}
        }
        let Some(chunk) = self.edit_chunk(cp) else {
            return false;
        };
        let was_clean = chunk.dirty() == 0;
        let mut old_vox: BrickArray = [Voxel::AIR; BRICK_VOLUME];
        let mut new_vox: BrickArray = [Voxel::AIR; BRICK_VOLUME];
        chunk.brick_at(index).write_to(&mut old_vox);
        brick.write_to(&mut new_vox);
        chunk.set_brick(index, brick);
        let (now, chunk_air) = (chunk.dirty(), all_air && chunk.is_all_air());
        Self::note_dirty(&mut self.dirty_chunks, cp, was_clean, now);
        self.modified.insert(cp);
        let origin = pos.local_in_chunk() * BRICK_SIZE as u32;
        let (mut any, mut mat): (Option<EditBox>, Option<EditBox>) = (None, None);
        for (i, (o, n)) in old_vox.iter().zip(&new_vox).enumerate() {
            if o == n {
                continue;
            }
            let b = EditBox::voxel(origin + brick_voxel_coords(i));
            any = Some(any.map_or(b, |a| a.union(b)));
            if o.material() != n.material() {
                mat = Some(mat.map_or(b, |a| a.union(b)));
            }
        }
        if let Some(any) = any {
            self.log_edit(cp, any, mat);
        }
        if chunk_air {
            self.demote_to_air(cp);
        }
        true
    }

    /// Turns a mixed chunk that became entirely air into a single-value air chunk (it stays
    /// loaded), keeping its pending dirty bricks.
    fn demote_to_air(&mut self, cp: ChunkPos) {
        self.detach_dirty(cp);
        self.chunks.insert(cp, ChunkSlot::Uniform(Voxel::AIR));
        self.slot_epoch += 1;
        self.pending.entry(cp).or_default().structural = true;
    }

    /// Sets the box `min..max` (exclusive max, clipped to the bounds) to `v`.
    ///
    /// Fully covered bricks become `Uniform` without touching individual voxels. Chunks that
    /// end up all air become single-value air chunks.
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
                    match self.chunks.get(&cp) {
                        Some(ChunkSlot::Uniform(u)) if *u == v => continue,
                        None if self.edits_need_loaded => continue,
                        None if v == Voxel::AIR => continue,
                        _ => {}
                    }
                    let Some(chunk) = self.edit_chunk(cp) else {
                        continue;
                    };
                    let was_clean = chunk.dirty() == 0;
                    let mut changed_any = false;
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
                                changed_any |= chunk.edit_brick(index, |brick| {
                                    let changed = brick.fill_region(r_lo, r_hi, v);
                                    if changed && !full {
                                        brick.compact();
                                    }
                                    changed
                                });
                            }
                        }
                    }
                    let (now, chunk_air) = (chunk.dirty(), v == Voxel::AIR && chunk.is_all_air());
                    Self::note_dirty(&mut self.dirty_chunks, cp, was_clean, now);
                    if changed_any {
                        self.modified.insert(cp);
                        // Cheap and conservative: the box counts as a material change.
                        let b = EditBox::span(l_lo.as_uvec3(), (l_hi - 1).as_uvec3());
                        self.log_edit(cp, b, Some(b));
                    }
                    if chunk_air {
                        self.demote_to_air(cp);
                    }
                }
            }
        }
    }

    /// General brush primitive: applies `f(pos, old) -> new` to every in-bounds voxel whose
    /// centre lies within `radius_m` of `center` (metres). Visits voxels in a deterministic
    /// order (bricks by z, y, x, then voxels x-fastest). Returns the number of voxels changed.
    ///
    /// Touched bricks are compacted and chunks that become all air become single-value air
    /// chunks. With [`VoxelWorld::set_edits_need_loaded`], voxels in unloaded chunks are not
    /// visited.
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
        let mut materials: Vec<bool> = Vec::with_capacity(BRICK_VOLUME);
        for bz in b_lo.z..=b_hi.z {
            for by in b_lo.y..=b_hi.y {
                for bx in b_lo.x..=b_hi.x {
                    let bp = BrickPos::new(bx, by, bz);
                    if self.edits_need_loaded && !self.is_loaded(bp.chunk()) {
                        continue;
                    }
                    let origin = bp.origin().0;
                    let v_lo = lo.max(origin) - origin;
                    let v_hi = hi.min(origin + IVec3::splat(BRICK_SIZE)) - origin;
                    edits.clear();
                    materials.clear();
                    {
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
                                        materials.push(new.material() != old.material());
                                    }
                                }
                            }
                        }
                    }
                    if edits.is_empty() {
                        continue;
                    }
                    changed_total += edits.len();
                    let cp = bp.chunk();
                    let Some(chunk) = self.edit_chunk(cp) else {
                        continue;
                    };
                    let was_clean = chunk.dirty() == 0;
                    let bi = chunk_brick_index(bp.local_in_chunk());
                    chunk.edit_brick(bi, |brick| {
                        for &(i, v) in &edits {
                            brick.set_index(usize::from(i), v);
                        }
                        brick.compact();
                        true
                    });
                    let now = chunk.dirty();
                    Self::note_dirty(&mut self.dirty_chunks, cp, was_clean, now);
                    self.modified.insert(cp);
                    let b_origin = bp.local_in_chunk() * BRICK_SIZE as u32;
                    let (mut any, mut mat): (Option<EditBox>, Option<EditBox>) = (None, None);
                    for (&(i, _), &m) in edits.iter().zip(&materials) {
                        let b = EditBox::voxel(b_origin + brick_voxel_coords(usize::from(i)));
                        any = Some(any.map_or(b, |a| a.union(b)));
                        if m {
                            mat = Some(mat.map_or(b, |a| a.union(b)));
                        }
                    }
                    if let Some(any) = any {
                        self.log_edit(cp, any, mat);
                    }
                    touched.push(cp);
                }
            }
        }
        touched.sort_unstable();
        touched.dedup();
        for cp in touched {
            if self.chunk(cp).is_some_and(Chunk::is_all_air) {
                self.demote_to_air(cp);
            }
        }
        changed_total
    }

    /// Compacts every brick, demotes mixed chunks whose voxels are all equal to single-value
    /// chunks and keeps everything else. Loaded chunks stay loaded.
    pub fn compact(&mut self) {
        let mut uniform = Vec::new();
        for (&cp, slot) in &mut self.chunks {
            if let ChunkSlot::Mixed(chunk) = slot {
                chunk.compact();
                if let Some(v) = chunk.uniform_value() {
                    uniform.push((cp, v));
                }
            }
        }
        uniform.sort_unstable_by_key(|(cp, _)| *cp);
        for (cp, v) in uniform {
            self.detach_dirty(cp);
            self.chunks.insert(cp, ChunkSlot::Uniform(v));
            self.slot_epoch += 1;
            self.pending.entry(cp).or_default().structural = true;
        }
    }

    /// Number of chunks whose changes have not been taken yet (zero when the renderer is up to
    /// date).
    pub fn pending_dirty_chunks(&self) -> usize {
        self.dirty_chunks.len() + self.pending.len()
    }

    /// Returns up to `limit` changed chunks sorted ascending by position and clears their
    /// dirty state; the rest stays pending for the next call. Every chunk that was edited,
    /// inserted, removed, demoted or promoted since the last call is reported once.
    pub fn take_dirty_chunks(&mut self, limit: usize) -> Vec<ChunkDelta> {
        for cp in std::mem::take(&mut self.dirty_chunks) {
            self.detach_dirty(cp);
        }
        let mut out = Vec::new();
        while out.len() < limit {
            let Some((pos, p)) = self.pending.pop_first() else {
                break;
            };
            out.push(ChunkDelta {
                pos,
                bricks: p.mask,
                structural: p.structural,
            });
        }
        out
    }

    /// Returns all bricks changed since the last call, sorted ascending and deduplicated,
    /// and clears their dirty flags. (Structural changes without changed bricks are not
    /// reported; use [`VoxelWorld::take_dirty_chunks`] for those.)
    pub fn take_dirty_bricks(&mut self) -> Vec<BrickPos> {
        let mut out = Vec::new();
        for d in self.take_dirty_chunks(usize::MAX) {
            push_dirty_bricks(&mut out, d.pos, d.bricks);
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Storage statistics.
    pub fn stats(&self) -> WorldStats {
        let mut s = WorldStats::default();
        for slot in self.chunks.values() {
            match slot {
                ChunkSlot::Uniform(v) => {
                    s.memory_bytes += std::mem::size_of::<ChunkSlot>();
                    if *v == Voxel::AIR {
                        s.air_chunks += 1;
                    } else {
                        s.chunks += 1;
                        s.uniform_chunks += 1;
                    }
                }
                ChunkSlot::Mixed(chunk) => {
                    s.chunks += 1;
                    s.memory_bytes += chunk.memory_bytes();
                    for (_, b) in chunk.bricks() {
                        s.bricks_by_kind[b.kind_index()] += 1;
                    }
                }
            }
        }
        s.memory_bytes +=
            self.chunks.capacity() * (std::mem::size_of::<(ChunkPos, ChunkSlot)>() + 1);
        s
    }

    /// A 64-bit hash of the world's *content*: independent of representation (compacted,
    /// single-value or mixed), insertion order and hash-map layout. Equal contents give equal
    /// hashes; used by determinism tests. Not cryptographic; the algorithm is fixed.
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
            let Some(slot) = self.chunks.get(&cp) else {
                continue;
            };
            let uniform_brick = match slot {
                ChunkSlot::Uniform(v) => Brick::Uniform(*v),
                ChunkSlot::Mixed(_) => Brick::default(),
            };
            for i in 0..CHUNK_BRICK_VOLUME {
                let brick: &Brick = match slot {
                    ChunkSlot::Mixed(chunk) => chunk.brick_at(i),
                    ChunkSlot::Uniform(_) => &uniform_brick,
                };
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
