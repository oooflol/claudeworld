//! Mirrors a [`VoxelWorld`] into GPU buffers: brick grid, chunk occupancy, brick pool and the
//! material table. The initial upload is batched and parallel (rayon packs bricks into a staging
//! `Vec` per batch of slots, then one `write_buffer` per batch); afterwards [`WorldUploader::sync`]
//! writes only the bricks the world marked dirty.
//!
//! ## Pool paging
//!
//! The brick pool is one storage buffer. If the adapter cannot bind a buffer that large the
//! constructor fails with [`RenderError::PoolTooLarge`] and the exact numbers (it never shrinks
//! the scene). The M1 Pro exposes a binding limit far above the 1.5 GB the default scene needs,
//! so splitting the pool into pages is not implemented yet.

use crate::error::RenderError;
use crate::layout::{
    BrickClass, GridEntry, MAX_POOL_SLOTS, OpaqueTable, SLOT_BYTES, SLOT_WORDS, SlotAllocator,
    VolumeLayout, classify_brick, pack_slot,
};
use crate::uniforms::MaterialGpu;
use cw_core::coords::{BrickPos, chunk_brick_coords};
use cw_data::{MaterialRegistry, Phase};
use cw_voxel::{Brick, BrickArray, Voxel, VoxelWorld};
use rayon::prelude::*;
use std::time::Instant;

/// Slots written per staging batch during the initial upload (~35 MB).
const UPLOAD_BATCH_SLOTS: usize = 32_768;
/// Extra pool slots reserved for edits: at least this many ...
const MIN_HEADROOM_SLOTS: usize = 65_536;
/// ... or this fraction of the initial slot count, whichever is larger.
const HEADROOM_FRACTION: usize = 8;

/// What a [`WorldUploader::sync`] call did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SyncStats {
    /// Dirty bricks inside the volume that were examined.
    pub bricks_examined: usize,
    /// Bricks whose pool slot contents were rewritten.
    pub slots_written: usize,
    /// Grid entries that changed.
    pub grid_entries_written: usize,
    /// Bricks that could not be uploaded because the pool is full (they render as empty).
    pub dropped_bricks: usize,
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
    /// Total GPU bytes of the four buffers.
    pub gpu_bytes: u64,
    /// Wall time of classification plus packing plus buffer writes.
    pub seconds: f64,
}

/// Owns the GPU buffers that mirror the voxel world.
pub struct WorldUploader {
    layout: VolumeLayout,
    table: OpaqueTable,
    grid_cpu: Vec<u32>,
    chunk_counts: Vec<u32>,
    region_counts: Vec<u32>,
    allocator: SlotAllocator,
    grid: wgpu::Buffer,
    chunks: wgpu::Buffer,
    regions: wgpu::Buffer,
    pool: wgpu::Buffer,
    materials: wgpu::Buffer,
    report: UploadReport,
    warned_full: bool,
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

impl WorldUploader {
    /// Allocates the GPU buffers for `world` and uploads all of it. Clears the world's dirty
    /// flags. Fails with a descriptive error if the device limits are too small.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        world: &mut VoxelWorld,
        registry: &MaterialRegistry,
    ) -> Result<Self, RenderError> {
        let started = Instant::now();
        let layout = VolumeLayout::from_bounds(world.bounds());
        let table = OpaqueTable::from_registry(registry);
        let limits = device.limits();
        let _ = world.take_dirty_bricks();

        // Pass 1 (sequential, cheap): classify every brick, build the grid and chunk counts,
        // and list the bricks that need a pool slot. Slots are assigned in list order, so the
        // result is deterministic.
        let mut grid_cpu = vec![0u32; layout.brick_count()];
        let mut chunk_counts = vec![0u32; layout.chunk_count()];
        let mut region_counts = vec![0u32; layout.region_count()];
        let mut pooled: Vec<(usize, &Brick)> = Vec::new();
        let mut solid_bricks = 0usize;
        for cp in world.chunk_positions_sorted() {
            let Some(chunk) = world.chunk(cp) else {
                continue;
            };
            let base = cp.brick_origin();
            for (i, brick) in chunk.bricks() {
                let pos = BrickPos(base.0 + chunk_brick_coords(i).as_ivec3());
                let Some(rel) = layout.relative(pos) else {
                    continue;
                };
                let gi = layout.grid_index(rel);
                match classify_brick(brick, &table) {
                    BrickClass::Empty => continue,
                    BrickClass::Solid(m) => {
                        grid_cpu[gi] = GridEntry::Solid(m).encode();
                        solid_bricks += 1;
                    }
                    BrickClass::Data => pooled.push((gi, brick)),
                }
                chunk_counts[layout.chunk_index(rel)] += 1;
                region_counts[layout.region_index(rel)] += 1;
            }
        }

        let headroom = (pooled.len() / HEADROOM_FRACTION).max(MIN_HEADROOM_SLOTS);
        let capacity = pooled.len() + headroom;
        let pool_bytes = capacity as u64 * SLOT_BYTES;
        let grid_bytes = layout.brick_count() as u64 * 4;
        let binding_limit = limits.max_storage_buffer_binding_size;
        for (what, bytes) in [("brick pool", pool_bytes), ("brick grid", grid_bytes)] {
            if bytes > binding_limit || bytes > limits.max_buffer_size {
                return Err(RenderError::BufferTooLarge {
                    what,
                    needed_bytes: bytes,
                    binding_limit_bytes: binding_limit,
                    buffer_limit_bytes: limits.max_buffer_size,
                });
            }
        }
        let capacity_u32 = u32::try_from(capacity)
            .ok()
            .filter(|&c| c <= MAX_POOL_SLOTS)
            .ok_or(RenderError::BufferTooLarge {
                what: "brick pool (slot index)",
                needed_bytes: pool_bytes,
                binding_limit_bytes: binding_limit,
                buffer_limit_bytes: u64::from(MAX_POOL_SLOTS) * SLOT_BYTES,
            })?;

        let materials_cpu = build_material_table(registry);
        let grid = make_buffer(device, "brick grid", grid_bytes);
        let chunks = make_buffer(device, "chunk occupancy", chunk_counts.len() as u64 * 4);
        let regions = make_buffer(device, "region occupancy", region_counts.len() as u64 * 4);
        let pool = make_buffer(device, "brick pool", pool_bytes);
        let materials = make_buffer(
            device,
            "material table",
            (materials_cpu.len() * std::mem::size_of::<MaterialGpu>()) as u64,
        );
        let mut allocator = SlotAllocator::new(capacity_u32);

        // Pass 2: pack the pooled bricks in parallel, batch by batch, and assign slots in list
        // order (the allocator hands out 0, 1, 2, ... on a fresh pool).
        for (batch_index, batch) in pooled.chunks(UPLOAD_BATCH_SLOTS).enumerate() {
            let first_slot = batch_index * UPLOAD_BATCH_SLOTS;
            let offset = first_slot as u64 * SLOT_BYTES;
            let mut staging = vec![0u32; batch.len() * SLOT_WORDS];
            let _solid: Vec<u32> = staging
                .par_chunks_mut(SLOT_WORDS)
                .zip(batch.par_iter())
                .map_init(
                    || [Voxel::AIR; 512],
                    |scratch: &mut BrickArray, (out, (_, brick))| {
                        brick.write_to(scratch);
                        pack_slot(scratch, &table, out)
                    },
                )
                .collect();
            queue.write_buffer(&pool, offset, bytemuck::cast_slice(&staging));
            // Flush so staging memory is released as we go instead of piling up.
            queue.submit(std::iter::empty());
            for &(gi, _) in batch {
                let slot = allocator.alloc().ok_or(RenderError::PoolExhausted)?;
                grid_cpu[gi] = GridEntry::Pool(slot).encode();
            }
        }

        queue.write_buffer(&grid, 0, bytemuck::cast_slice(&grid_cpu));
        queue.write_buffer(&chunks, 0, bytemuck::cast_slice(&chunk_counts));
        queue.write_buffer(&regions, 0, bytemuck::cast_slice(&region_counts));
        queue.write_buffer(&materials, 0, bytemuck::cast_slice(&materials_cpu));
        queue.submit(std::iter::empty());

        let report = UploadReport {
            pool_bricks: pooled.len(),
            solid_bricks,
            pool_slots: capacity,
            gpu_bytes: pool_bytes
                + grid_bytes
                + (chunk_counts.len() + region_counts.len()) as u64 * 4,
            seconds: started.elapsed().as_secs_f64(),
        };
        tracing::info!(
            pool_bricks = report.pool_bricks,
            solid_bricks = report.solid_bricks,
            pool_slots = report.pool_slots,
            gpu_mib = report.gpu_bytes / (1024 * 1024),
            seconds = format!("{:.3}", report.seconds),
            "initial world upload finished"
        );
        Ok(Self {
            layout,
            table,
            grid_cpu,
            chunk_counts,
            region_counts,
            allocator,
            grid,
            chunks,
            regions,
            pool,
            materials,
            report,
            warned_full: false,
        })
    }

    /// Uploads everything the world changed since the last call. Bricks outside the volume are
    /// ignored. If the pool is full the affected bricks are dropped (rendered as empty), counted
    /// in [`SyncStats::dropped_bricks`] and reported once via `tracing`.
    pub fn sync(&mut self, queue: &wgpu::Queue, world: &mut VoxelWorld) -> SyncStats {
        let dirty = world.take_dirty_bricks();
        let mut stats = SyncStats::default();
        let mut scratch = [Voxel::AIR; 512];
        let mut words = vec![0u32; SLOT_WORDS];
        for pos in dirty {
            let Some(rel) = self.layout.relative(pos) else {
                continue;
            };
            stats.bricks_examined += 1;
            let gi = self.layout.grid_index(rel);
            let ci = self.layout.chunk_index(rel);
            let ri = self.layout.region_index(rel);
            let old = GridEntry::decode(self.grid_cpu[gi]);
            let brick = world.brick(pos);
            let new = match classify_brick(brick, &self.table) {
                BrickClass::Empty => GridEntry::Empty,
                BrickClass::Solid(m) => GridEntry::Solid(m),
                BrickClass::Data => {
                    let slot = match old {
                        GridEntry::Pool(slot) => Some(slot),
                        _ => self.allocator.alloc(),
                    };
                    match slot {
                        Some(slot) => {
                            brick.write_to(&mut scratch);
                            pack_slot(&scratch, &self.table, &mut words);
                            queue.write_buffer(
                                &self.pool,
                                u64::from(slot) * SLOT_BYTES,
                                bytemuck::cast_slice(&words),
                            );
                            stats.slots_written += 1;
                            GridEntry::Pool(slot)
                        }
                        None => {
                            stats.dropped_bricks += 1;
                            if !self.warned_full {
                                self.warned_full = true;
                                tracing::error!(
                                    capacity = self.allocator.capacity(),
                                    "GPU brick pool is full; further bricks are dropped"
                                );
                            }
                            GridEntry::Empty
                        }
                    }
                }
            };
            if let (GridEntry::Pool(slot), false) = (old, matches!(new, GridEntry::Pool(_))) {
                self.allocator.release(slot);
            }
            if new != old {
                let word = new.encode();
                self.grid_cpu[gi] = word;
                queue.write_buffer(&self.grid, gi as u64 * 4, bytemuck::bytes_of(&word));
                stats.grid_entries_written += 1;
                let was = old != GridEntry::Empty;
                let is = new != GridEntry::Empty;
                if was != is {
                    if is {
                        self.chunk_counts[ci] += 1;
                        self.region_counts[ri] += 1;
                    } else {
                        self.chunk_counts[ci] -= 1;
                        self.region_counts[ri] -= 1;
                    }
                    queue.write_buffer(
                        &self.regions,
                        ri as u64 * 4,
                        bytemuck::bytes_of(&self.region_counts[ri]),
                    );
                    queue.write_buffer(
                        &self.chunks,
                        ci as u64 * 4,
                        bytemuck::bytes_of(&self.chunk_counts[ci]),
                    );
                }
            }
        }
        stats
    }

    /// The render volume.
    pub fn layout(&self) -> VolumeLayout {
        self.layout
    }

    /// Brick grid buffer (`u32` per brick).
    pub fn grid_buffer(&self) -> &wgpu::Buffer {
        &self.grid
    }

    /// Chunk occupancy buffer (`u32` per chunk).
    pub fn chunk_buffer(&self) -> &wgpu::Buffer {
        &self.chunks
    }

    /// Region occupancy buffer (`u32` per 4x4x4 chunks).
    pub fn region_buffer(&self) -> &wgpu::Buffer {
        &self.regions
    }

    /// Brick pool buffer.
    pub fn pool_buffer(&self) -> &wgpu::Buffer {
        &self.pool
    }

    /// Material table buffer.
    pub fn material_buffer(&self) -> &wgpu::Buffer {
        &self.materials
    }

    /// Pool slots currently in use.
    pub fn used_slots(&self) -> u32 {
        self.allocator.used()
    }

    /// Total pool slots.
    pub fn pool_capacity(&self) -> u32 {
        self.allocator.capacity()
    }

    /// Total bytes of the uploader's GPU buffers.
    pub fn gpu_bytes(&self) -> u64 {
        self.report.gpu_bytes + self.materials.size()
    }

    /// Sizes and timing of the initial upload.
    pub fn report(&self) -> UploadReport {
        self.report
    }
}
