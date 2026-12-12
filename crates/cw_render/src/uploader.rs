//! Mirrors a window of a [`VoxelWorld`] into GPU buffers: the chunk grid (one `u32` per chunk),
//! brick blocks (the 64 brick pointers of each mixed chunk), region occupancy, the brick pool
//! and the material table.
//!
//! ## Window and toroidal addressing
//!
//! Only the chunks inside a [`WindowLayout`] window are mirrored. Slots are the absolute chunk
//! coordinate modulo the window size, so moving the window by whole regions rewrites only the
//! slabs that enter it ([`WorldUploader::set_window_origin`]); nothing is ever copied.
//!
//! ## Chunk grid entries
//!
//! `0` air, `UNLOADED` (not loaded: drawn from the far terrain heights when there are any),
//! `UNIFORM | material`, or `block index + 1` for a mixed chunk. A block holds the chunk's 64-bit
//! brick occupancy mask and 64 brick pointers (`0` empty, `SOLID | material`, or `pool slot + 1`).
//!
//! ## Updates
//!
//! [`WorldUploader::sync`] drains the world's dirty chunks. Classifying and packing bricks runs
//! in parallel (rayon); allocation and the CPU mirrors are updated serially; the GPU writes are
//! coalesced into runs of adjacent slots before they are issued.

use crate::error::RenderError;
use crate::far::{FarGpu, FarTerrainData};
use crate::layout::{
    BLOCK_BYTES, BLOCK_ENTRY_OFFSET, BLOCK_WORDS, BRICKS_PER_CHUNK, BrickClass,
    CHUNK_UNLOADED_FLAG, ChunkEntry, DENSE_BYTES, DENSE_WORDS, DESC_DENSE_FLAG, GridEntry,
    MAX_BLOCKS, MAX_POOL_SLOTS, OpaqueTable, SLOT_BYTES, SLOT_DESC_OFFSET, SLOT_PALETTE_OFFSET,
    SLOT_WORDS, SlotAllocator, WindowLayout, classify_brick, pack_brick,
};
use crate::uniforms::MaterialGpu;
use cw_core::coords::ChunkPos;
use cw_core::glam::{IVec3, UVec3};
use cw_data::{MaterialRegistry, Phase};
use cw_voxel::{BrickArray, ChunkDelta, ChunkSlot, Voxel, VoxelWorld};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::time::{Duration, Instant};

/// Marks "no dense record" in the per-slot dense index table.
const NO_DENSE: u32 = u32::MAX;
/// Chunks prepared (classified and packed) per parallel batch.
const PREPARE_BATCH: usize = 1024;
/// Chunks per batch in a steady-state sync (small, so the time budget is honoured).
const SYNC_BATCH: usize = 128;
/// Batches smaller than this are prepared serially.
const PARALLEL_MIN_CHUNKS: usize = 512;
/// Extra pool slots reserved for edits in fixed windows: at least this many ...
const MIN_HEADROOM_SLOTS: usize = 65_536;
/// ... or this fraction of the initial slot count, whichever is larger.
const HEADROOM_FRACTION: usize = 8;
/// Minimum capacity of the dense-fallback pool (bricks with more than 16 materials).
const MIN_DENSE_SLOTS: usize = 4_096;

/// Size and capacities of the GPU window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowConfig {
    /// Window size in chunks (rounded up to whole regions of 4 chunks per axis).
    pub dims_chunks: UVec3,
    /// Chunk y of the window's bottom (the window never scrolls vertically).
    pub origin_y_chunk: i32,
    /// Brick blocks (mixed chunks) the GPU can hold.
    pub max_blocks: u32,
    /// Brick pool slots (mixed bricks) the GPU can hold.
    pub max_slots: u32,
    /// Dense-fallback records (bricks with more than 16 materials).
    pub max_dense: u32,
    /// Streaming world: chunks that are not loaded render as terrain from the far data (if
    /// any). Off for fixed worlds, where a missing chunk is air.
    pub streaming: bool,
}

impl WindowConfig {
    /// A streaming window of `dims_chunks` with capacities for the M2 world (a 450 m radius
    /// shell around the terrain).
    pub fn streaming(dims_chunks: UVec3) -> Self {
        Self {
            dims_chunks,
            origin_y_chunk: 0,
            max_blocks: 500_000,
            max_slots: 3_000_000,
            max_dense: 16_384,
            streaming: true,
        }
    }
}

/// What a [`WorldUploader::sync`] call did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SyncStats {
    /// Dirty chunks inside the window that were examined.
    pub chunks_examined: usize,
    /// Dirty bricks of those chunks that were examined.
    pub bricks_examined: usize,
    /// Bricks whose pool slot contents were rewritten.
    pub slots_written: usize,
    /// Chunk grid entries that changed.
    pub grid_entries_written: usize,
    /// Bricks that could not be uploaded because the pool is full (they render as empty).
    pub dropped_bricks: usize,
    /// Chunks that could not be uploaded because no brick block was free.
    pub dropped_chunks: usize,
    /// Chunk columns that entered the window by scrolling.
    pub columns_scrolled: usize,
}

/// Sizes and timing of the initial upload.
#[derive(Clone, Copy, Debug, Default)]
pub struct UploadReport {
    /// Bricks stored in pool slots.
    pub pool_bricks: usize,
    /// Uniform solid bricks (grid entry only).
    pub solid_bricks: usize,
    /// Pool slot capacity.
    pub pool_slots: usize,
    /// Bricks using the dense (more than 16 materials) fallback record.
    pub dense_bricks: usize,
    /// Total GPU bytes of the buffers.
    pub gpu_bytes: u64,
    /// Wall time of classification plus packing plus buffer writes.
    pub seconds: f64,
}

/// Where the far terrain stands in the uploader.
struct FarState {
    gpu: FarGpu,
    cells_buf: wgpu::Buffer,
    max_buf: wgpu::Buffer,
}

/// GPU parameters of the far terrain for the frame uniform.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FarParams {
    pub nodes: (u32, u32),
    pub level_count: u32,
    pub level_offsets: [u32; 8],
    pub cell_m: f32,
    pub size_m: (f32, f32),
    pub max_top_m: f32,
    pub water_material: u32,
}

/// Brick of a chunk, classified and packed on a worker thread.
struct PreparedBrick {
    index: u8,
    class: BrickClass,
    /// Offset of the packed slot image in `Prepared::staging`.
    words_at: usize,
    dense: Option<Box<[u32; DENSE_WORDS]>>,
}

enum PreparedKind {
    /// Not loaded.
    Default,
    Air,
    Uniform(cw_core::ids::MaterialId),
    Mixed,
}

struct Prepared {
    pos: ChunkPos,
    kind: PreparedKind,
    bricks: Vec<PreparedBrick>,
    staging: Vec<u32>,
}

/// GPU writes collected while applying prepared chunks.
#[derive(Default)]
struct Writes {
    pool_slots: Vec<u32>,
    pool_words: Vec<u32>,
    dense: Vec<(u32, Box<[u32; DENSE_WORDS]>)>,
    blocks: Vec<usize>,
    chunks: Vec<usize>,
    regions: Vec<usize>,
}

/// Owns the GPU buffers that mirror the voxel world window.
pub struct WorldUploader {
    layout: WindowLayout,
    origin: IVec3,
    target_origin: IVec3,
    streaming: bool,
    table: OpaqueTable,
    chunk_cpu: Vec<u32>,
    region_cpu: Vec<u32>,
    blocks_cpu: Vec<u32>,
    block_alloc: SlotAllocator,
    slot_alloc: SlotAllocator,
    dense_alloc: SlotAllocator,
    /// Dense record index per pool slot, `NO_DENSE` if the slot uses its palette.
    dense_of_slot: Vec<u32>,
    chunk_buf: wgpu::Buffer,
    block_buf: wgpu::Buffer,
    region_buf: wgpu::Buffer,
    pool: wgpu::Buffer,
    dense_pool: wgpu::Buffer,
    materials: wgpu::Buffer,
    /// Materials the table buffer was sized for.
    material_capacity: usize,
    far: Option<FarState>,
    needs_rebuild: bool,
    report: UploadReport,
    warned_full: bool,
    warned_blocks: bool,
    last_sync: Duration,
    /// Changed chunks taken from the world and not uploaded yet (merged per position).
    backlog: FxHashMap<ChunkPos, ChunkDelta>,
    /// The backlog ordered nearest the window centre first: `(distance, arrival, position)`.
    backlog_order: BinaryHeap<Reverse<(u32, u64, ChunkPos)>>,
    /// Arrival counter of backlog entries (older first among equal distances).
    backlog_seq: u64,
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Builds the GPU material table (linear albedo and flags) from the registry.
pub fn build_material_table(registry: &MaterialRegistry) -> Vec<MaterialGpu> {
    let mut out = vec![MaterialGpu::default(); registry.len().max(1)];
    for (id, m) in registry.iter() {
        let (r, g, b) = m.color_srgb;
        let lin = |c: u8| srgb_to_linear(f32::from(c) / 255.0);
        out[id.index()] = MaterialGpu {
            albedo_flags: [
                lin(r),
                lin(g),
                lin(b),
                if m.phase == Phase::Liquid { 1.0 } else { 0.0 },
            ],
            detail: [
                m.detail.pattern.gpu_index() as f32,
                m.detail.contrast,
                m.detail.roughness,
                m.detail.micro_shape.gpu_index() as f32,
            ],
        };
    }
    out
}

fn make_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Issues `write_buffer` calls for the runs of consecutive indices in `dirty`. The mirror holds
/// `stride` words per index.
fn write_runs(
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    mirror: &[u32],
    stride: usize,
    dirty: &mut Vec<usize>,
) {
    dirty.sort_unstable();
    dirty.dedup();
    let mut i = 0;
    while i < dirty.len() {
        let start = dirty[i];
        let mut end = start;
        i += 1;
        while i < dirty.len() && dirty[i] == end + 1 {
            end += 1;
            i += 1;
        }
        let lo = start * stride;
        let hi = (end + 1) * stride;
        queue.write_buffer(
            buffer,
            (lo * 4) as u64,
            bytemuck::cast_slice(&mirror[lo..hi]),
        );
    }
    dirty.clear();
}

/// Classifies and packs the dirty bricks of one chunk.
fn prepare(world: &VoxelWorld, table: &OpaqueTable, delta: ChunkDelta) -> Prepared {
    let mut out = Prepared {
        pos: delta.pos,
        kind: PreparedKind::Default,
        bricks: Vec::new(),
        staging: Vec::new(),
    };
    match world.slot(delta.pos) {
        None => {}
        Some(ChunkSlot::Uniform(v)) => {
            out.kind = if table.is_opaque(v.material()) {
                PreparedKind::Uniform(v.material())
            } else {
                PreparedKind::Air
            };
        }
        Some(ChunkSlot::Mixed(chunk)) => {
            out.kind = PreparedKind::Mixed;
            let mut mask = if delta.structural {
                !0u64
            } else {
                delta.bricks
            };
            let mut scratch: BrickArray = [Voxel::AIR; 512];
            let mut dense = [0u32; DENSE_WORDS];
            while mask != 0 {
                let i = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let brick = chunk.brick_at(i);
                let class = classify_brick(brick, table);
                let mut pb = PreparedBrick {
                    index: i as u8,
                    class,
                    words_at: 0,
                    dense: None,
                };
                if class == BrickClass::Data {
                    let at = out.staging.len();
                    out.staging.resize(at + SLOT_WORDS, 0);
                    brick.write_to(&mut scratch);
                    let packed = pack_brick(
                        &scratch,
                        table,
                        &mut out.staging[at..at + SLOT_WORDS],
                        &mut dense,
                    );
                    pb.words_at = at;
                    if packed.dense {
                        pb.dense = Some(Box::new(dense));
                    }
                }
                out.bricks.push(pb);
            }
        }
    }
    out
}

/// Rectangle of chunk columns, half-open.
#[derive(Clone, Copy, Debug)]
struct Rect {
    x0: i32,
    x1: i32,
    z0: i32,
    z1: i32,
}

impl Rect {
    fn of(origin: IVec3, dims: UVec3) -> Self {
        Self {
            x0: origin.x,
            x1: origin.x + dims.x as i32,
            z0: origin.z,
            z1: origin.z + dims.z as i32,
        }
    }

    /// The part of `self` that is not in `other`, as up to four disjoint rectangles.
    fn minus(self, other: Rect) -> Vec<Rect> {
        let mut out = Vec::new();
        if self.x0 < other.x0 {
            out.push(Rect {
                x1: self.x1.min(other.x0),
                ..self
            });
        }
        if self.x1 > other.x1 {
            out.push(Rect {
                x0: self.x0.max(other.x1),
                ..self
            });
        }
        let (mx0, mx1) = (self.x0.max(other.x0), self.x1.min(other.x1));
        if mx0 < mx1 {
            if self.z0 < other.z0 {
                out.push(Rect {
                    x0: mx0,
                    x1: mx1,
                    z1: self.z1.min(other.z0),
                    ..self
                });
            }
            if self.z1 > other.z1 {
                out.push(Rect {
                    x0: mx0,
                    x1: mx1,
                    z0: self.z0.max(other.z1),
                    ..self
                });
            }
        }
        out.retain(|r| r.x0 < r.x1 && r.z0 < r.z1);
        out
    }

    fn columns(self) -> impl Iterator<Item = (i32, i32)> {
        (self.x0..self.x1).flat_map(move |x| (self.z0..self.z1).map(move |z| (x, z)))
    }
}

impl WorldUploader {
    /// Allocates the GPU buffers and uploads the window of `world`. Without a `config` the
    /// window is the smallest one covering the world's bounds, never scrolls, and the pools are
    /// sized for what the world holds now plus headroom for edits. Clears the world's dirty
    /// state. Fails with a descriptive error if the device limits are too small.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        world: &mut VoxelWorld,
        registry: &MaterialRegistry,
        config: Option<WindowConfig>,
    ) -> Result<Self, RenderError> {
        let started = Instant::now();
        let table = OpaqueTable::from_registry(registry);
        let limits = device.limits();
        let (layout, origin, cfg) = match config {
            Some(cfg) => {
                let layout = WindowLayout::new(cfg.dims_chunks);
                let origin = IVec3::new(0, cfg.origin_y_chunk, 0);
                (layout, origin, cfg)
            }
            None => {
                let (layout, origin) = WindowLayout::covering(world.bounds());
                let (mixed, data) = count_mixed(world, &table);
                let slots = data + (data / HEADROOM_FRACTION).max(MIN_HEADROOM_SLOTS);
                let cfg = WindowConfig {
                    dims_chunks: layout.dims,
                    origin_y_chunk: origin.y,
                    max_blocks: (mixed + (mixed / HEADROOM_FRACTION).max(4096)) as u32,
                    max_slots: slots.min(MAX_POOL_SLOTS as usize) as u32,
                    max_dense: MIN_DENSE_SLOTS as u32,
                    streaming: false,
                };
                (layout, origin, cfg)
            }
        };
        if cfg.max_blocks >= MAX_BLOCKS || cfg.max_slots > MAX_POOL_SLOTS {
            return Err(RenderError::BufferTooLarge {
                what: "brick pool (index range)",
                needed_bytes: u64::from(cfg.max_slots) * SLOT_BYTES,
                binding_limit_bytes: limits.max_storage_buffer_binding_size,
                buffer_limit_bytes: u64::from(MAX_POOL_SLOTS) * SLOT_BYTES,
            });
        }
        let pool_bytes = u64::from(cfg.max_slots) * SLOT_BYTES;
        let block_bytes = u64::from(cfg.max_blocks) * BLOCK_BYTES;
        let chunk_bytes = layout.chunk_count() as u64 * 4;
        let dense_bytes = u64::from(cfg.max_dense) * DENSE_BYTES;
        for (what, bytes) in [
            ("brick pool", pool_bytes),
            ("brick blocks", block_bytes),
            ("chunk grid", chunk_bytes),
            ("dense brick pool", dense_bytes),
        ] {
            if bytes > limits.max_storage_buffer_binding_size || bytes > limits.max_buffer_size {
                return Err(RenderError::BufferTooLarge {
                    what,
                    needed_bytes: bytes,
                    binding_limit_bytes: limits.max_storage_buffer_binding_size,
                    buffer_limit_bytes: limits.max_buffer_size,
                });
            }
        }

        let materials_cpu = build_material_table(registry);
        let materials = make_buffer(
            device,
            "material table",
            (materials_cpu.len() * std::mem::size_of::<MaterialGpu>()) as u64,
        );
        queue.write_buffer(&materials, 0, bytemuck::cast_slice(&materials_cpu));
        let region_bytes = layout.region_count() as u64 * 4;
        let mut up = Self {
            layout,
            origin,
            target_origin: origin,
            streaming: cfg.streaming,
            table,
            chunk_cpu: vec![0; layout.chunk_count()],
            region_cpu: vec![0; layout.region_count()],
            blocks_cpu: Vec::new(),
            block_alloc: SlotAllocator::new(cfg.max_blocks),
            slot_alloc: SlotAllocator::new(cfg.max_slots),
            dense_alloc: SlotAllocator::new(cfg.max_dense),
            dense_of_slot: vec![NO_DENSE; cfg.max_slots as usize],
            chunk_buf: make_buffer(device, "chunk grid", chunk_bytes),
            block_buf: make_buffer(device, "brick blocks", block_bytes),
            region_buf: make_buffer(device, "region occupancy", region_bytes),
            pool: make_buffer(device, "brick pool", pool_bytes),
            dense_pool: make_buffer(device, "dense brick pool", dense_bytes),
            materials,
            material_capacity: materials_cpu.len(),
            far: None,
            needs_rebuild: false,
            report: UploadReport {
                pool_slots: cfg.max_slots as usize,
                gpu_bytes: pool_bytes
                    + block_bytes
                    + chunk_bytes
                    + region_bytes
                    + dense_bytes
                    + (materials_cpu.len() * std::mem::size_of::<MaterialGpu>()) as u64,
                ..UploadReport::default()
            },
            warned_full: false,
            warned_blocks: false,
            last_sync: Duration::ZERO,
            backlog: FxHashMap::default(),
            backlog_order: BinaryHeap::new(),
            backlog_seq: 0,
        };
        up.rebuild(queue, world);
        up.report.seconds = started.elapsed().as_secs_f64();
        up.report.pool_bricks = up.slot_alloc.used() as usize;
        up.report.dense_bricks = up.dense_alloc.used() as usize;
        tracing::info!(
            window = ?layout.dims,
            blocks = up.block_alloc.used(),
            pool_bricks = up.report.pool_bricks,
            dense_bricks = up.report.dense_bricks,
            pool_slots = up.report.pool_slots,
            gpu_mib = up.report.gpu_bytes / (1024 * 1024),
            seconds = format!("{:.3}", up.report.seconds),
            "initial world upload finished"
        );
        Ok(up)
    }

    /// Replaces the far terrain (height maps for chunks that are not loaded and for everything
    /// beyond the window). The window is rebuilt on the next [`WorldUploader::sync`].
    pub fn set_far_terrain(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &FarTerrainData,
    ) -> Result<(), RenderError> {
        let gpu = crate::far::build(data)?;
        let limits = device.limits();
        let cells_bytes = (gpu.cells.len() * 16) as u64;
        let max_bytes = (gpu.maxes.len() * 4) as u64;
        for (what, bytes) in [
            ("far terrain cells", cells_bytes),
            ("far terrain maxima", max_bytes),
        ] {
            if bytes > limits.max_storage_buffer_binding_size {
                return Err(RenderError::BufferTooLarge {
                    what,
                    needed_bytes: bytes,
                    binding_limit_bytes: limits.max_storage_buffer_binding_size,
                    buffer_limit_bytes: limits.max_buffer_size,
                });
            }
        }
        let cells_buf = make_buffer(device, "far terrain cells", cells_bytes);
        let max_buf = make_buffer(device, "far terrain maxima", max_bytes);
        queue.write_buffer(&cells_buf, 0, bytemuck::cast_slice(&gpu.cells));
        queue.write_buffer(&max_buf, 0, bytemuck::cast_slice(&gpu.maxes));
        self.report.gpu_bytes -= self
            .far
            .as_ref()
            .map_or(0, |f| f.cells_buf.size() + f.max_buf.size());
        self.report.gpu_bytes += cells_buf.size() + max_buf.size();
        self.far = Some(FarState {
            gpu,
            cells_buf,
            max_buf,
        });
        self.needs_rebuild = true;
        Ok(())
    }

    pub(crate) fn far_params(&self) -> Option<FarParams> {
        let f = &self.far.as_ref()?.gpu;
        let mut level_offsets = [0u32; 8];
        for (o, l) in level_offsets.iter_mut().zip(&f.levels) {
            *o = l.offset;
        }
        Some(FarParams {
            nodes: f.nodes,
            level_count: f.levels.len() as u32,
            level_offsets,
            cell_m: f.cell_m,
            size_m: f.size_m,
            max_top_m: f.max_top_m,
            water_material: u32::from(f.water_material),
        })
    }

    /// The default entry of a chunk that is not loaded.
    fn default_entry(&self, pos: ChunkPos) -> u32 {
        if !self.streaming {
            return 0;
        }
        match &self.far {
            Some(f) if pos.0.y <= f.gpu.column_top_chunk(pos.0.x, pos.0.z) => CHUNK_UNLOADED_FLAG,
            _ => 0,
        }
    }

    /// Asks for the window centred on `centre` (x and z). Takes effect in the next sync.
    pub fn set_window_centre(&mut self, centre: ChunkPos) {
        self.target_origin = self.layout.origin_for_centre(centre, self.origin.y);
    }

    /// Asks for the window with its minimum corner at `origin` (whole regions). Takes effect in
    /// the next sync.
    pub fn set_window_origin(&mut self, origin: IVec3) {
        let r = crate::layout::REGION_CHUNKS_GPU as i32;
        let o = origin.div_euclid(IVec3::splat(r)) * r;
        self.target_origin = IVec3::new(o.x, self.origin.y, o.z);
    }

    /// Releases a chunk's brick block and the pool slots of its bricks.
    fn release_block(&mut self, block: u32) {
        let base = block as usize * BLOCK_WORDS;
        for i in 0..BRICKS_PER_CHUNK {
            if let GridEntry::Pool(slot) =
                GridEntry::decode(self.blocks_cpu[base + BLOCK_ENTRY_OFFSET + i])
            {
                self.release_slot(slot);
            }
        }
        self.blocks_cpu[base..base + BLOCK_WORDS].fill(0);
        self.block_alloc.release(block);
    }

    fn release_slot(&mut self, slot: u32) {
        let dense = std::mem::replace(&mut self.dense_of_slot[slot as usize], NO_DENSE);
        if dense != NO_DENSE {
            self.dense_alloc.release(dense);
        }
        self.slot_alloc.release(slot);
    }

    /// Applies one prepared chunk to the CPU mirrors and records the GPU writes.
    fn apply(&mut self, p: Prepared, w: &mut Writes, stats: &mut SyncStats) {
        if !self.layout.contains(self.origin, p.pos) {
            return;
        }
        stats.chunks_examined += 1;
        let slot_index = self.layout.chunk_slot(p.pos);
        let old = self.chunk_cpu[slot_index];
        let new = match p.kind {
            PreparedKind::Mixed => self.apply_mixed(&p, old, w, stats),
            kind => {
                if let ChunkEntry::Block(b) = ChunkEntry::decode(old) {
                    self.release_block(b);
                }
                match kind {
                    PreparedKind::Air => ChunkEntry::Air.encode(),
                    PreparedKind::Uniform(m) => ChunkEntry::Uniform(m).encode(),
                    _ => self.default_entry(p.pos),
                }
            }
        };
        self.set_chunk_entry(p.pos, slot_index, old, new, w, stats);
    }

    fn set_chunk_entry(
        &mut self,
        pos: ChunkPos,
        slot_index: usize,
        old: u32,
        new: u32,
        w: &mut Writes,
        stats: &mut SyncStats,
    ) {
        if new == old {
            return;
        }
        self.chunk_cpu[slot_index] = new;
        w.chunks.push(slot_index);
        stats.grid_entries_written += 1;
        if (old != 0) != (new != 0) {
            let ri = self.layout.region_slot(pos);
            if new != 0 {
                self.region_cpu[ri] += 1;
            } else {
                self.region_cpu[ri] -= 1;
            }
            w.regions.push(ri);
        }
    }

    /// Returns the new chunk entry of a mixed chunk.
    fn apply_mixed(
        &mut self,
        p: &Prepared,
        old: u32,
        w: &mut Writes,
        stats: &mut SyncStats,
    ) -> u32 {
        let block = match ChunkEntry::decode(old) {
            ChunkEntry::Block(b) => b,
            _ => match self.block_alloc.alloc() {
                Some(b) => {
                    let need = (b as usize + 1) * BLOCK_WORDS;
                    if self.blocks_cpu.len() < need {
                        self.blocks_cpu
                            .resize(need.next_power_of_two().max(need), 0);
                    }
                    self.blocks_cpu[b as usize * BLOCK_WORDS..need].fill(0);
                    b
                }
                None => {
                    stats.dropped_chunks += 1;
                    if !self.warned_blocks {
                        self.warned_blocks = true;
                        tracing::error!(
                            capacity = self.block_alloc.capacity(),
                            "GPU brick block pool is full; further chunks are dropped"
                        );
                    }
                    return self.default_entry(p.pos);
                }
            },
        };
        let base = block as usize * BLOCK_WORDS;
        for pb in &p.bricks {
            stats.bricks_examined += 1;
            let ei = base + BLOCK_ENTRY_OFFSET + usize::from(pb.index);
            let old_entry = GridEntry::decode(self.blocks_cpu[ei]);
            let new_entry = match pb.class {
                BrickClass::Empty => GridEntry::Empty,
                BrickClass::Solid(m) => GridEntry::Solid(m),
                BrickClass::Data => {
                    let slot = match old_entry {
                        GridEntry::Pool(slot) => Some(slot),
                        _ => self.slot_alloc.alloc(),
                    };
                    match slot {
                        Some(slot) => {
                            self.write_slot(slot, p, pb, w);
                            stats.slots_written += 1;
                            GridEntry::Pool(slot)
                        }
                        None => {
                            stats.dropped_bricks += 1;
                            if !self.warned_full {
                                self.warned_full = true;
                                tracing::error!(
                                    capacity = self.slot_alloc.capacity(),
                                    "GPU brick pool is full; further bricks are dropped"
                                );
                            }
                            GridEntry::Empty
                        }
                    }
                }
            };
            if let (GridEntry::Pool(slot), false) =
                (old_entry, matches!(new_entry, GridEntry::Pool(_)))
            {
                self.release_slot(slot);
            }
            self.blocks_cpu[ei] = new_entry.encode();
            let bit = 1u32 << (pb.index & 31);
            let word = base + usize::from(pb.index >> 5);
            if new_entry == GridEntry::Empty {
                self.blocks_cpu[word] &= !bit;
            } else {
                self.blocks_cpu[word] |= bit;
            }
        }
        w.blocks.push(block as usize);
        ChunkEntry::Block(block).encode()
    }

    /// Queues the pool write of a packed brick, handling its dense record.
    fn write_slot(&mut self, slot: u32, p: &Prepared, pb: &PreparedBrick, w: &mut Writes) {
        let at = w.pool_words.len();
        w.pool_words
            .extend_from_slice(&p.staging[pb.words_at..pb.words_at + SLOT_WORDS]);
        let mut dense_index = self.dense_of_slot[slot as usize];
        match &pb.dense {
            Some(dense) => {
                if dense_index == NO_DENSE {
                    dense_index = self.dense_alloc.alloc().unwrap_or(NO_DENSE);
                }
                if dense_index == NO_DENSE {
                    // Out of dense records: render the brick with palette entry 0.
                    w.pool_words[at + SLOT_PALETTE_OFFSET] = 0;
                    w.pool_words[at + SLOT_DESC_OFFSET] &= !DESC_DENSE_FLAG;
                    tracing::error!("dense brick pool is full");
                } else {
                    w.pool_words[at + SLOT_PALETTE_OFFSET] = dense_index;
                    w.dense.push((dense_index, dense.clone()));
                }
            }
            None => {
                if dense_index != NO_DENSE {
                    self.dense_alloc.release(dense_index);
                    dense_index = NO_DENSE;
                }
            }
        }
        self.dense_of_slot[slot as usize] = dense_index;
        w.pool_slots.push(slot);
    }

    /// Issues the collected GPU writes.
    fn flush_writes(&mut self, queue: &wgpu::Queue, w: &mut Writes) {
        // Pool slots: sort by slot and merge adjacent ones into one write.
        let mut order: Vec<usize> = (0..w.pool_slots.len()).collect();
        order.sort_unstable_by_key(|&k| w.pool_slots[k]);
        let mut staging: Vec<u32> = Vec::new();
        let mut run_start = 0u32;
        let mut next = 0u32;
        for &k in &order {
            let slot = w.pool_slots[k];
            if !staging.is_empty() && slot != next {
                queue.write_buffer(
                    &self.pool,
                    u64::from(run_start) * SLOT_BYTES,
                    bytemuck::cast_slice(&staging),
                );
                staging.clear();
            }
            if staging.is_empty() {
                run_start = slot;
            }
            staging.extend_from_slice(&w.pool_words[k * SLOT_WORDS..(k + 1) * SLOT_WORDS]);
            next = slot + 1;
        }
        if !staging.is_empty() {
            queue.write_buffer(
                &self.pool,
                u64::from(run_start) * SLOT_BYTES,
                bytemuck::cast_slice(&staging),
            );
        }
        w.pool_slots.clear();
        w.pool_words.clear();
        for (index, record) in w.dense.drain(..) {
            queue.write_buffer(
                &self.dense_pool,
                u64::from(index) * DENSE_BYTES,
                bytemuck::cast_slice(&record[..]),
            );
        }
        write_runs(
            queue,
            &self.block_buf,
            &self.blocks_cpu,
            BLOCK_WORDS,
            &mut w.blocks,
        );
        write_runs(queue, &self.chunk_buf, &self.chunk_cpu, 1, &mut w.chunks);
        write_runs(queue, &self.region_buf, &self.region_cpu, 1, &mut w.regions);
    }

    /// Prepares `deltas` in parallel and applies them.
    fn process(
        &mut self,
        queue: &wgpu::Queue,
        world: &VoxelWorld,
        deltas: Vec<ChunkDelta>,
        w: &mut Writes,
        stats: &mut SyncStats,
    ) {
        let table = &self.table;
        let layout = self.layout;
        let origin = self.origin;
        // Small batches are prepared on this thread: with the generator threads busy, waking
        // the rayon pool costs more than the work.
        let prepared: Vec<Prepared> = if deltas.len() < PARALLEL_MIN_CHUNKS {
            deltas
                .into_iter()
                .filter(|d| layout.contains(origin, d.pos))
                .map(|d| prepare(world, table, d))
                .collect()
        } else {
            deltas
                .into_par_iter()
                .filter(|d| layout.contains(origin, d.pos))
                .map(|d| prepare(world, table, d))
                .collect()
        };
        for p in prepared {
            self.apply(p, w, stats);
        }
        self.flush_writes(queue, w);
    }

    /// Releases everything and re-reads the whole window from `world`.
    fn rebuild(&mut self, queue: &wgpu::Queue, world: &mut VoxelWorld) {
        self.origin = self.target_origin;
        let _ = world.take_dirty_chunks(usize::MAX);
        self.backlog.clear();
        self.backlog_order.clear();
        self.block_alloc = SlotAllocator::new(self.block_alloc.capacity());
        self.slot_alloc = SlotAllocator::new(self.slot_alloc.capacity());
        self.dense_alloc = SlotAllocator::new(self.dense_alloc.capacity());
        self.dense_of_slot.fill(NO_DENSE);
        self.blocks_cpu.clear();
        self.region_cpu.fill(0);
        let dims = self.layout.dims;
        for rx in 0..dims.x as i32 {
            for rz in 0..dims.z as i32 {
                let (ax, az) = (self.origin.x + rx, self.origin.z + rz);
                self.fill_column_defaults(ax, az);
            }
        }
        // Region counts of the default entries.
        for rx in 0..dims.x as i32 {
            for rz in 0..dims.z as i32 {
                for ry in 0..dims.y as i32 {
                    let pos = ChunkPos(self.origin + IVec3::new(rx, ry, rz));
                    if self.chunk_cpu[self.layout.chunk_slot(pos)] != 0 {
                        self.region_cpu[self.layout.region_slot(pos)] += 1;
                    }
                }
            }
        }
        queue.write_buffer(&self.chunk_buf, 0, bytemuck::cast_slice(&self.chunk_cpu));
        queue.write_buffer(&self.region_buf, 0, bytemuck::cast_slice(&self.region_cpu));

        let (layout, origin) = (self.layout, self.origin);
        let loaded: Vec<ChunkDelta> = world
            .chunk_positions_sorted()
            .into_iter()
            .filter(|&p| layout.contains(origin, p))
            .map(|pos| ChunkDelta {
                pos,
                bricks: !0,
                structural: true,
            })
            .collect();
        let mut stats = SyncStats::default();
        let mut w = Writes::default();
        for batch in loaded.chunks(PREPARE_BATCH) {
            self.process(queue, world, batch.to_vec(), &mut w, &mut stats);
            // Release the staging memory as we go instead of piling it up.
            queue.submit(std::iter::empty());
        }
    }

    /// Writes the default entries of one absolute chunk column into the CPU mirror.
    fn fill_column_defaults(&mut self, ax: i32, az: i32) {
        let dims = self.layout.dims;
        let top = match (&self.far, self.streaming) {
            (Some(f), true) => f.gpu.column_top_chunk(ax, az),
            _ => i32::MIN,
        };
        for ry in 0..dims.y as i32 {
            let pos = ChunkPos::new(ax, self.origin.y + ry, az);
            let v = if self.streaming && pos.0.y <= top {
                CHUNK_UNLOADED_FLAG
            } else {
                0
            };
            let slot = self.layout.chunk_slot(pos);
            self.chunk_cpu[slot] = v;
        }
    }

    /// Moves the window to the requested origin: the slabs that left are released, the slabs
    /// that entered are filled from `world` (defaults for unloaded chunks).
    fn scroll(&mut self, queue: &wgpu::Queue, world: &mut VoxelWorld, stats: &mut SyncStats) {
        let new_origin = self.target_origin;
        let old = Rect::of(self.origin, self.layout.dims);
        let new = Rect::of(new_origin, self.layout.dims);
        let jump = (new_origin - self.origin).abs();
        if new_origin.y != self.origin.y
            || jump.x >= self.layout.dims.x as i32
            || jump.z >= self.layout.dims.z as i32
        {
            self.rebuild(queue, world);
            return;
        }
        let dims = self.layout.dims;
        // Leaving columns: free their blocks.
        for rect in old.minus(new) {
            for (ax, az) in rect.columns() {
                for ry in 0..dims.y as i32 {
                    let pos = ChunkPos::new(ax, self.origin.y + ry, az);
                    let slot = self.layout.chunk_slot(pos);
                    if let ChunkEntry::Block(b) = ChunkEntry::decode(self.chunk_cpu[slot]) {
                        self.release_block(b);
                    }
                }
            }
        }
        self.origin = new_origin;
        let entering: Vec<Rect> = new.minus(old);
        let mut w = Writes::default();
        // Defaults for the entering columns, and their dirty runs.
        let mut region_cells: Vec<(i32, i32)> = Vec::new();
        let mut columns: Vec<(i32, i32)> = Vec::new();
        let mut column_runs: Vec<usize> = Vec::new();
        for rect in &entering {
            for (ax, az) in rect.columns() {
                self.fill_column_defaults(ax, az);
                let base = self.layout.chunk_slot(ChunkPos::new(ax, 0, az));
                column_runs.push(base);
                region_cells.push((ax.div_euclid(4), az.div_euclid(4)));
                columns.push((ax, az));
            }
        }
        stats.columns_scrolled += columns.len();
        // Every entering column is rewritten completely (y fastest: one contiguous run each).
        // The window spans the full height and never wraps vertically.
        for &base in &column_runs {
            queue.write_buffer(
                &self.chunk_buf,
                (base * 4) as u64,
                bytemuck::cast_slice(&self.chunk_cpu[base..base + dims.y as usize]),
            );
        }
        region_cells.sort_unstable();
        region_cells.dedup();
        for (rx, rz) in region_cells {
            for ry in 0..(dims.y / 4) as i32 {
                let first = ChunkPos::new(rx * 4, self.origin.y + ry * 4, rz * 4);
                let ri = self.layout.region_slot(first);
                let mut count = 0;
                for dz in 0..4 {
                    for dx in 0..4 {
                        for dy in 0..4 {
                            let pos = ChunkPos(first.0 + IVec3::new(dx, dy, dz));
                            count += u32::from(self.chunk_cpu[self.layout.chunk_slot(pos)] != 0);
                        }
                    }
                }
                self.region_cpu[ri] = count;
                w.regions.push(ri);
            }
        }
        // Loaded chunks in the entering columns.
        let y0 = self.origin.y;
        let ydims = dims.y as i32;
        let world_ref: &VoxelWorld = world;
        // Only chunks up to the terrain can differ from the defaults (everything above is air
        // either way), so the lookups stop at the column top.
        let mut found: Vec<ChunkDelta> = Vec::new();
        for &(ax, az) in &columns {
            let top = match (&self.far, self.streaming) {
                (Some(f), true) => (f.gpu.column_top_chunk(ax, az) - y0).clamp(-1, ydims - 1),
                _ => ydims - 1,
            };
            for ry in 0..=top {
                let pos = ChunkPos::new(ax, y0 + ry, az);
                if world_ref.is_loaded(pos) {
                    found.push(ChunkDelta {
                        pos,
                        bricks: !0,
                        structural: true,
                    });
                }
            }
        }
        // The loaded chunks of the entering columns join the backlog, which the budgeted sync
        // works off nearest first (preparing them all here made a scroll a 40 ms frame).
        for d in found {
            self.enqueue_delta(d);
        }
        self.flush_writes(queue, &mut w);
    }

    /// Uploads what changed since the last call: scrolls the window if a new position was
    /// requested, then applies the world's dirty chunks. Stops after `budget` (the rest stays
    /// pending in the world for the next call); `None` processes everything.
    pub fn sync(
        &mut self,
        queue: &wgpu::Queue,
        world: &mut VoxelWorld,
        budget: Option<Duration>,
    ) -> SyncStats {
        let started = Instant::now();
        let mut stats = SyncStats::default();
        if self.needs_rebuild {
            self.needs_rebuild = false;
            self.rebuild(queue, world);
        } else if self.target_origin != self.origin {
            self.scroll(queue, world, &mut stats);
        }
        let mut w = Writes::default();
        // Everything the world changed since the last call joins the backlog, which is worked
        // off nearest the window centre first (the world hands changes out in position order,
        // which would upload the far side of the window before the terrain around the camera).
        for d in world.take_dirty_chunks(usize::MAX) {
            self.enqueue_delta(d);
        }
        loop {
            let deltas = self.next_batch(SYNC_BATCH);
            if deltas.is_empty() {
                break;
            }
            self.process(queue, world, deltas, &mut w, &mut stats);
            if budget.is_some_and(|b| started.elapsed() >= b) {
                break;
            }
        }
        self.last_sync = started.elapsed();
        stats
    }

    /// Adds a changed chunk to the backlog (merging with a pending change of the same chunk).
    fn enqueue_delta(&mut self, d: ChunkDelta) {
        match self.backlog.entry(d.pos) {
            std::collections::hash_map::Entry::Occupied(mut e) => {
                let old = e.get_mut();
                old.bricks |= d.bricks;
                old.structural |= d.structural;
            }
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(d);
                let centre = self.origin + (self.layout.dims.as_ivec3() / 2);
                let (dx, dz) = (d.pos.0.x - centre.x, d.pos.0.z - centre.z);
                let dist = (dx * dx + dz * dz) as u32;
                self.backlog_seq += 1;
                self.backlog_order
                    .push(Reverse((dist, self.backlog_seq, d.pos)));
            }
        }
    }

    /// Takes up to `limit` backlog entries, nearest first.
    fn next_batch(&mut self, limit: usize) -> Vec<ChunkDelta> {
        let mut out = Vec::with_capacity(limit.min(self.backlog.len()));
        while out.len() < limit {
            let Some(Reverse((_, _, pos))) = self.backlog_order.pop() else {
                break;
            };
            if let Some(d) = self.backlog.remove(&pos) {
                out.push(d);
            }
        }
        out
    }

    /// Changed chunks waiting for upload (taken from the world, not yet written to the GPU).
    pub fn backlog_len(&self) -> usize {
        self.backlog.len()
    }

    /// The window layout (size in chunks).
    pub fn layout(&self) -> WindowLayout {
        self.layout
    }

    /// The window's minimum corner in chunks.
    pub fn origin_chunk(&self) -> IVec3 {
        self.origin
    }

    /// The requested (pending) window origin.
    pub fn target_origin_chunk(&self) -> IVec3 {
        self.target_origin
    }

    /// Chunk grid buffer (`u32` per chunk, toroidal).
    pub fn chunk_buffer(&self) -> &wgpu::Buffer {
        &self.chunk_buf
    }

    /// Brick block buffer (mask + 64 brick pointers per mixed chunk).
    pub fn block_buffer(&self) -> &wgpu::Buffer {
        &self.block_buf
    }

    /// Region occupancy buffer (count of non-empty chunks per 4x4x4 chunks, toroidal).
    pub fn region_buffer(&self) -> &wgpu::Buffer {
        &self.region_buf
    }

    /// Brick pool buffer.
    pub fn pool_buffer(&self) -> &wgpu::Buffer {
        &self.pool
    }

    /// Dense-fallback material records (bricks with more than 16 materials).
    pub fn dense_pool_buffer(&self) -> &wgpu::Buffer {
        &self.dense_pool
    }

    /// Material table buffer.
    pub fn material_buffer(&self) -> &wgpu::Buffer {
        &self.materials
    }

    /// Rewrites the material table from `registry` in place (colours, detail, flags), so the
    /// bind groups stay valid. Fails when the registry holds more materials than the buffer.
    pub fn reload_materials(
        &mut self,
        queue: &wgpu::Queue,
        registry: &MaterialRegistry,
    ) -> Result<(), RenderError> {
        let mut table = build_material_table(registry);
        if table.len() > self.material_capacity {
            return Err(RenderError::MaterialTableTooSmall {
                capacity: self.material_capacity,
                needed: table.len(),
            });
        }
        table.resize(self.material_capacity, MaterialGpu::default());
        queue.write_buffer(&self.materials, 0, bytemuck::cast_slice(&table));
        Ok(())
    }

    /// Far terrain cell buffer, `None` until [`WorldUploader::set_far_terrain`].
    pub fn far_cells_buffer(&self) -> Option<&wgpu::Buffer> {
        self.far.as_ref().map(|f| &f.cells_buf)
    }

    /// Far terrain max-height mip buffer, `None` until [`WorldUploader::set_far_terrain`].
    pub fn far_max_buffer(&self) -> Option<&wgpu::Buffer> {
        self.far.as_ref().map(|f| &f.max_buf)
    }

    /// Whether unloaded chunks are drawn from the far terrain.
    pub fn streaming(&self) -> bool {
        self.streaming
    }

    /// Pool slots currently in use.
    pub fn used_slots(&self) -> u32 {
        self.slot_alloc.used()
    }

    /// Total pool slots.
    pub fn pool_capacity(&self) -> u32 {
        self.slot_alloc.capacity()
    }

    /// Brick blocks (mixed chunks) in use.
    pub fn used_blocks(&self) -> u32 {
        self.block_alloc.used()
    }

    /// Total brick blocks.
    pub fn block_capacity(&self) -> u32 {
        self.block_alloc.capacity()
    }

    /// Total bytes of the uploader's GPU buffers.
    pub fn gpu_bytes(&self) -> u64 {
        self.report.gpu_bytes
    }

    /// Sizes and timing of the initial upload.
    pub fn report(&self) -> UploadReport {
        self.report
    }

    /// Wall time of the last [`WorldUploader::sync`].
    pub fn last_sync_time(&self) -> Duration {
        self.last_sync
    }

    /// The chunk grid entry of an absolute chunk position as the GPU sees it, `None` outside the
    /// window (tests and tooling).
    pub fn chunk_entry(&self, pos: ChunkPos) -> Option<ChunkEntry> {
        self.layout
            .contains(self.origin, pos)
            .then(|| ChunkEntry::decode(self.chunk_cpu[self.layout.chunk_slot(pos)]))
    }
}

/// `(mixed chunks, bricks that need a pool slot)` of a world.
fn count_mixed(world: &VoxelWorld, table: &OpaqueTable) -> (usize, usize) {
    world
        .chunk_positions_sorted()
        .par_iter()
        .map(|&cp| match world.slot(cp) {
            Some(ChunkSlot::Mixed(c)) => (
                1,
                c.bricks()
                    .filter(|(_, b)| classify_brick(b, table) == BrickClass::Data)
                    .count(),
            ),
            _ => (0, 0),
        })
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
}
