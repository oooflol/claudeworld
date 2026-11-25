//! The GPU side of the atmosphere window: buffers, pipelines and the per-tick command stream
//! (see `assets/shaders/atmos.wgsl` and ADR 0005).
//!
//! The CPU talks to it in submission order, so results never depend on timing:
//! - [`AtmosGpu::apply_updates`]: cell records (statics, initial states, source terms) scattered
//!   into the grid, optionally with the state they overwrite gathered first,
//! - [`AtmosGpu::step`] + [`AtmosGpu::finish`]: one tick; the results are read back by `finish`,
//!   which the caller calls one tick later,
//! - [`AtmosGpu::snapshot`] and [`AtmosGpu::scan_non_ambient`]: blocking reads (tests, hashing,
//!   checkpoints).

use crate::config::{AtmosConfig, ConfigError};
use crate::gas::{AmbientLevel, GasTables, SLOTS};
use bytemuck::{Pod, Zeroable};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

const SHADER: &str = include_str!("../../../assets/shaders/atmos.wgsl");

/// Words of one update record.
pub const RECORD_WORDS: usize = 16;
/// Words of one gathered cell: 8 amounts, the energy and the first static word.
pub const GATHER_WORDS: usize = 10;
/// Quantities counted by the ledger: the 8 species slots and the energy.
pub const QUANTITIES: usize = SLOTS + 1;
/// Words per tile of the border counters: `[export, import][quantity][low, high]`.
const BORDER_WORDS: usize = 2 * QUANTITIES * 2;
/// Words per tile of the tile sums: `[quantity][low, high]`.
const TSUM_WORDS: usize = QUANTITIES * 2;
/// Scalars at the end of the tile buffer.
const SCALARS: usize = 16;
/// Bytes of the timestamp resolve buffer (the queries are 8 bytes each).
const TIMESTAMP_BYTES: u64 = 256;
/// Threads per workgroup of the 1D kernels.
const GROUP_1D: u32 = 64;

const MM_IDLE: u8 = 0;
const MM_MAPPING: u8 = 1;
const MM_READY: u8 = 2;

/// Errors of the atmosphere GPU layer.
#[derive(Debug, thiserror::Error)]
pub enum AtmosError {
    /// Invalid configuration.
    #[error(transparent)]
    Config(#[from] ConfigError),
    /// The window does not fit the device's buffer limits.
    #[error("window of {cells} cells needs a {bytes} byte buffer, the device allows {limit}")]
    TooLarge {
        /// Cells of the window.
        cells: u64,
        /// Size of the biggest buffer.
        bytes: u64,
        /// The device limit.
        limit: u64,
    },
    /// A buffer readback failed.
    #[error("GPU readback failed: {0}")]
    Readback(String),
}

/// One record of the CPU -> GPU update list (16 words, layout shared with the shader).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CellRecord {
    /// Slot of the cell in the toroidal grid (`(z * ny + y) * nx + x`).
    pub slot: u32,
    /// `INIT`, `STATIC` and / or `ADD`.
    pub mode: u32,
    /// First static word (with `STATIC`): gas voxels, open areas of the -x, -y, -z faces.
    pub s0: u32,
    /// Second static word (with `STATIC`): open areas of the +x, +y, +z faces.
    pub s1: u32,
    /// With `INIT` the new amounts in umol; with `ADD` the signed changes (`i32` bits).
    pub n: [u32; SLOTS],
    /// With `INIT` the new energy in mJ; with `ADD` the signed change (`i32` bits).
    pub energy: u32,
    /// Padding.
    pub pad: [u32; 3],
}

impl CellRecord {
    /// Set the state (amounts and energy).
    pub const INIT: u32 = 1;
    /// Set the statics `s0`, `s1`. A cell that becomes solid (no gas voxels) without `INIT`
    /// hands its gas to the reservoir (counted as export).
    pub const STATIC: u32 = 2;
    /// Add the signed amounts and energy (a source term). A removal takes at most what the
    /// cell holds. What moved counts as import / export in the border counters.
    pub const ADD: u32 = 4;

    /// A source term of `deltas` umol per species and `energy_mj` mJ for `slot`.
    pub fn add(slot: u32, deltas: [i32; SLOTS], energy_mj: i32) -> Self {
        Self {
            slot,
            mode: Self::ADD,
            n: deltas.map(|d| d as u32),
            energy: energy_mj as u32,
            ..Self::default()
        }
    }
}

const _: () = assert!(std::mem::size_of::<CellRecord>() == RECORD_WORDS * 4);

/// A cell as it was before an update overwrote it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GatheredCell {
    /// Amounts in umol.
    pub moles: [u32; SLOTS],
    /// Energy in mJ.
    pub energy: u32,
    /// First static word (gas voxels in bits 0..10).
    pub s0: u32,
}

/// Uniform block shared by all kernels (128 bytes, layout shared with the shader).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuParams {
    dims: [u32; 4],
    oslot: [u32; 4],
    tiles: [u32; 4],
    a: [f32; 4],
    b: [f32; 4],
    c: [u32; 4],
    d: [f32; 4],
    e: [u32; 4],
}

/// A request for the debug slice of this tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MinimapRequest {
    /// 0 = mole fraction of `species`, 1 = temperature in K, 2 = pressure minus the ambient
    /// pressure of the level in Pa.
    pub mode: u32,
    /// Local y level of the slice.
    pub level: u32,
    /// Species slot for mode 0.
    pub species: u32,
    /// Value at the bottom of the colour ramp.
    pub lo: f32,
    /// Value at the top of the colour ramp.
    pub hi: f32,
}

/// Inputs of one tick.
#[derive(Clone, Debug)]
pub struct StepInput {
    /// Tick number.
    pub tick: u32,
    /// Substeps (>= 1).
    pub substeps: u32,
    /// Slot of local cell (0, 0, 0).
    pub origin_slot: [u32; 3],
    /// Read back the sums of the tiles and the border counters (a ledger check).
    pub with_ledger: bool,
    /// Draw a debug slice.
    pub minimap: Option<MinimapRequest>,
}

/// What the ledger readback of a tick holds: exact 64-bit sums.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LedgerSample {
    /// What the window holds now: amounts per species slot, then the energy.
    pub totals: [u64; QUANTITIES],
    /// What went to the reservoir (border faces, cells filled with solid, source term removals)
    /// since the last ledger readback.
    pub exported: [u64; QUANTITIES],
    /// What came from the reservoir (border faces, source term additions) since the last readback.
    pub imported: [u64; QUANTITIES],
}

/// Results of one tick.
#[derive(Clone, Debug, Default)]
pub struct TickOutput {
    /// Largest fraction of a sender's gas that any face wanted in one substep (before the cap).
    pub max_fraction: f32,
    /// Cut fluxes (a receiver would have passed the `u32` range) in the tick.
    pub saturations: u32,
    /// Most tiles awake in one substep.
    pub awake_tiles: u32,
    /// GPU time of the substeps in ms, when the device has timestamp queries.
    pub gpu_ms: Option<f32>,
    /// The ledger sample, when it was asked for.
    pub ledger: Option<LedgerSample>,
}

/// A tick that was submitted and whose results are read by [`AtmosGpu::finish`].
#[derive(Debug)]
pub struct PendingTick {
    small: Arc<AtomicU8>,
    ledger: Option<Arc<AtomicU8>>,
    has_timer: bool,
}

/// A blocking copy of the whole state, for tests and hashing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GridSnapshot {
    /// Amounts, 8 per cell, in slot order.
    pub moles: Vec<u32>,
    /// Energy per cell.
    pub energy: Vec<u32>,
    /// Statics, 2 words per cell.
    pub stat: Vec<u32>,
}

impl GridSnapshot {
    /// The amounts and energy of `slot`.
    pub fn cell(&self, slot: usize) -> GatheredCell {
        let mut c = GatheredCell {
            energy: self.energy[slot],
            s0: self.stat[2 * slot],
            ..GatheredCell::default()
        };
        c.moles
            .copy_from_slice(&self.moles[slot * SLOTS..(slot + 1) * SLOTS]);
        c
    }

    /// FNV-1a hash of the state of every cell with gas.
    pub fn hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut feed = |w: u32| {
            for b in w.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        for (slot, &e) in self.energy.iter().enumerate() {
            feed(self.stat[2 * slot]);
            feed(self.stat[2 * slot + 1]);
            feed(e);
            for &m in &self.moles[slot * SLOTS..(slot + 1) * SLOTS] {
                feed(m);
            }
        }
        h
    }
}

/// A cell of the checkpoint scan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NonAmbientCell {
    /// Slot of the cell.
    pub slot: u32,
    /// Amounts in umol.
    pub moles: [u32; SLOTS],
    /// Energy in mJ.
    pub energy: u32,
}

struct Buffers {
    moles: wgpu::Buffer,
    energy: wgpu::Buffer,
    stat: wgpu::Buffer,
    tile: wgpu::Buffer,
    border: wgpu::Buffer,
    amb: wgpu::Buffer,
    updates: wgpu::Buffer,
    gathered: wgpu::Buffer,
    tsum: wgpu::Buffer,
    indirect: wgpu::Buffer,
    nonamb: wgpu::Buffer,
    minimap: wgpu::Buffer,
}

struct Pipelines {
    age: wgpu::ComputePipeline,
    list_run: wgpu::ComputePipeline,
    args: wgpu::ComputePipeline,
    /// `[axis][parity]`.
    pair: [[wgpu::ComputePipeline; 2]; 3],
    gather: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
    tile_stats: wgpu::ComputePipeline,
    scan: wgpu::ComputePipeline,
    minimap: wgpu::ComputePipeline,
}

struct Binds {
    age: wgpu::BindGroup,
    list_run: wgpu::BindGroup,
    args: wgpu::BindGroup,
    pair: [[wgpu::BindGroup; 2]; 3],
    gather: wgpu::BindGroup,
    scatter: wgpu::BindGroup,
    tile_stats: wgpu::BindGroup,
    scan: wgpu::BindGroup,
    minimap: wgpu::BindGroup,
}

struct Timer {
    query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    period_ns: f32,
}

/// The atmosphere window on the GPU.
pub struct AtmosGpu {
    last_submission: Option<wgpu::SubmissionIndex>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    dims: [u32; 3],
    tiles: [u32; 3],
    n_tiles: u32,
    cells: u64,
    cfg: AtmosConfig,
    buf: Buffers,
    pipes: Pipelines,
    binds: Binds,
    params_tick: wgpu::Buffer,
    params_upd: wgpu::Buffer,
    timer: Option<Timer>,
    small_staging: wgpu::Buffer,
    ledger_staging: wgpu::Buffer,
    gather_staging: wgpu::Buffer,
    minimap_staging: wgpu::Buffer,
    minimap_state: Arc<AtomicU8>,
    nonamb_staging: wgpu::Buffer,
    update_capacity: usize,
}

fn storage(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn staging(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn uniform(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    entry: &str,
    constants: &[(&str, f64)],
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: None,
        module,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants,
            ..wgpu::PipelineCompilationOptions::default()
        },
        cache: None,
    })
}

fn bind(
    device: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    entries: &[(u32, &wgpu::Buffer)],
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = entries
        .iter()
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("atmos bind group"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

fn map_read(buffer: &wgpu::Buffer, bytes: u64) -> Arc<AtomicU8> {
    let state = Arc::new(AtomicU8::new(MM_MAPPING));
    let s2 = state.clone();
    buffer
        .slice(0..bytes)
        .map_async(wgpu::MapMode::Read, move |r| {
            s2.store(
                if r.is_ok() { MM_READY } else { MM_IDLE },
                Ordering::Release,
            );
        });
    state
}

// Bindings of the shader.
const B_PARAMS: u32 = 0;
const B_SPECIES: u32 = 1;
const B_MOLES: u32 = 2;
const B_ENERGY: u32 = 3;
const B_STAT: u32 = 4;
const B_TILE: u32 = 5;
const B_BORDER: u32 = 6;
const B_AMB: u32 = 7;
const B_UPDATES: u32 = 8;
const B_GATHERED: u32 = 9;
const B_TSUM: u32 = 10;
const B_INDIRECT: u32 = 11;
const B_NONAMB: u32 = 12;
const B_MINIMAP: u32 = 13;

impl AtmosGpu {
    /// Creates the grid on a shared device. The window size, the physical constants and the
    /// species tables come from `cfg` and `gases`.
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        cfg: &AtmosConfig,
        gases: &GasTables,
    ) -> Result<Self, AtmosError> {
        cfg.validate()?;
        let dims = cfg.window_cells;
        let tiles = dims.map(|n| n / 8);
        let n_tiles = tiles[0] * tiles[1] * tiles[2];
        let cells = cfg.cells();
        let limits = device.limits();
        let biggest = cells * 32;
        let limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if biggest > limit {
            return Err(AtmosError::TooLarge {
                cells,
                bytes: biggest,
                limit,
            });
        }
        let update_capacity = (cells as usize).min(32_768);
        let nt = u64::from(n_tiles);
        let ck_words = 1 + u64::from(cfg.max_checkpoint_cells) * GATHER_WORDS as u64;
        let buf = Buffers {
            moles: storage(&device, "atmos moles", cells * 32),
            energy: storage(&device, "atmos energy", cells * 4),
            stat: storage(&device, "atmos statics", cells * 8),
            tile: storage(&device, "atmos tiles", (5 * nt + SCALARS as u64) * 4),
            border: storage(
                &device,
                "atmos border counters",
                nt * BORDER_WORDS as u64 * 4,
            ),
            amb: storage(
                &device,
                "atmos ambient levels",
                (u64::from(dims[1]) + 2) * 64,
            ),
            updates: storage(
                &device,
                "atmos updates",
                (update_capacity * RECORD_WORDS * 4) as u64,
            ),
            gathered: storage(
                &device,
                "atmos gathered",
                (update_capacity * GATHER_WORDS * 4) as u64,
            ),
            tsum: storage(&device, "atmos tile sums", nt * TSUM_WORDS as u64 * 4),
            indirect: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("atmos indirect"),
                size: 16,
                usage: wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            nonamb: storage(&device, "atmos checkpoint scan", ck_words * 4),
            minimap: storage(
                &device,
                "atmos minimap",
                u64::from(dims[0]) * u64::from(dims[2]) * 4,
            ),
        };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("atmos"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pair_pipe = |axis: usize, parity: usize| {
            pipeline(
                &device,
                &module,
                "pair",
                &[("AXIS", axis as f64), ("PARITY", parity as f64)],
            )
        };
        let pipes = Pipelines {
            age: pipeline(&device, &module, "age", &[]),
            list_run: pipeline(&device, &module, "list_run", &[]),
            args: pipeline(&device, &module, "args", &[]),
            pair: std::array::from_fn(|axis| std::array::from_fn(|p| pair_pipe(axis, p))),
            gather: pipeline(&device, &module, "gather", &[]),
            scatter: pipeline(&device, &module, "scatter", &[]),
            tile_stats: pipeline(&device, &module, "tile_stats", &[]),
            scan: pipeline(&device, &module, "scan_nonambient", &[]),
            minimap: pipeline(&device, &module, "minimap_pass", &[]),
        };
        let params_tick = uniform(&device, "atmos params (tick)", 128);
        let params_upd = uniform(&device, "atmos params (updates)", 128);
        let species = uniform(&device, "atmos species", 16 * 16);
        queue.write_buffer(&species, 0, bytemuck::cast_slice(&gases.uniform_block()));
        let pair_binds = |pipe: &wgpu::ComputePipeline| {
            bind(
                &device,
                pipe,
                &[
                    (B_PARAMS, &params_tick),
                    (B_SPECIES, &species),
                    (B_MOLES, &buf.moles),
                    (B_ENERGY, &buf.energy),
                    (B_STAT, &buf.stat),
                    (B_TILE, &buf.tile),
                    (B_BORDER, &buf.border),
                    (B_AMB, &buf.amb),
                ],
            )
        };
        let binds = Binds {
            age: bind(
                &device,
                &pipes.age,
                &[(B_PARAMS, &params_tick), (B_TILE, &buf.tile)],
            ),
            list_run: bind(
                &device,
                &pipes.list_run,
                &[(B_PARAMS, &params_tick), (B_TILE, &buf.tile)],
            ),
            args: bind(
                &device,
                &pipes.args,
                &[
                    (B_PARAMS, &params_tick),
                    (B_TILE, &buf.tile),
                    (B_INDIRECT, &buf.indirect),
                ],
            ),
            pair: std::array::from_fn(|a| std::array::from_fn(|p| pair_binds(&pipes.pair[a][p]))),
            gather: bind(
                &device,
                &pipes.gather,
                &[
                    (B_PARAMS, &params_upd),
                    (B_MOLES, &buf.moles),
                    (B_ENERGY, &buf.energy),
                    (B_STAT, &buf.stat),
                    (B_UPDATES, &buf.updates),
                    (B_GATHERED, &buf.gathered),
                ],
            ),
            scatter: bind(
                &device,
                &pipes.scatter,
                &[
                    (B_PARAMS, &params_upd),
                    (B_MOLES, &buf.moles),
                    (B_ENERGY, &buf.energy),
                    (B_STAT, &buf.stat),
                    (B_TILE, &buf.tile),
                    (B_BORDER, &buf.border),
                    (B_UPDATES, &buf.updates),
                ],
            ),
            tile_stats: bind(
                &device,
                &pipes.tile_stats,
                &[
                    (B_PARAMS, &params_tick),
                    (B_MOLES, &buf.moles),
                    (B_ENERGY, &buf.energy),
                    (B_TILE, &buf.tile),
                    (B_TSUM, &buf.tsum),
                ],
            ),
            scan: bind(
                &device,
                &pipes.scan,
                &[
                    (B_PARAMS, &params_upd),
                    (B_SPECIES, &species),
                    (B_MOLES, &buf.moles),
                    (B_ENERGY, &buf.energy),
                    (B_STAT, &buf.stat),
                    (B_AMB, &buf.amb),
                    (B_NONAMB, &buf.nonamb),
                ],
            ),
            minimap: bind(
                &device,
                &pipes.minimap,
                &[
                    (B_PARAMS, &params_tick),
                    (B_SPECIES, &species),
                    (B_MOLES, &buf.moles),
                    (B_ENERGY, &buf.energy),
                    (B_STAT, &buf.stat),
                    (B_AMB, &buf.amb),
                    (B_MINIMAP, &buf.minimap),
                ],
            ),
        };
        let timer = device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
            .then(|| Timer {
                query_set: device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("atmos timestamps"),
                    ty: wgpu::QueryType::Timestamp,
                    count: 2,
                }),
                resolve: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("atmos timestamp resolve"),
                    size: TIMESTAMP_BYTES,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                period_ns: queue.get_timestamp_period(),
            });
        let small_staging = staging(&device, "atmos readback", (SCALARS * 4 + 16) as u64);
        let ledger_staging = staging(
            &device,
            "atmos ledger readback",
            nt * (TSUM_WORDS + BORDER_WORDS) as u64 * 4,
        );
        let gather_staging = staging(
            &device,
            "atmos gather staging",
            (update_capacity * GATHER_WORDS * 4) as u64,
        );
        let minimap_staging = staging(
            &device,
            "atmos minimap staging",
            u64::from(dims[0]) * u64::from(dims[2]) * 4,
        );
        let nonamb_staging = staging(&device, "atmos checkpoint staging", ck_words * 4);
        tracing::info!(
            cells,
            tiles = n_tiles,
            timestamps = timer.is_some(),
            "atmosphere grid created ({} MB)",
            (cells * 44) >> 20
        );
        Ok(Self {
            last_submission: None,
            device,
            queue,
            dims,
            tiles,
            n_tiles,
            cells,
            cfg: cfg.clone(),
            buf,
            pipes,
            binds,
            params_tick,
            params_upd,
            timer,
            small_staging,
            ledger_staging,
            gather_staging,
            minimap_staging,
            minimap_state: Arc::new(AtomicU8::new(MM_IDLE)),
            nonamb_staging,
            update_capacity,
        })
    }

    /// Cells per axis.
    pub fn dims(&self) -> [u32; 3] {
        self.dims
    }

    /// Cells in the window.
    pub fn cells(&self) -> u64 {
        self.cells
    }

    /// Number of 8 x 8 x 8 tiles.
    pub fn tile_count(&self) -> u32 {
        self.n_tiles
    }

    /// Whether the device gives GPU timings.
    pub fn has_timestamps(&self) -> bool {
        self.timer.is_some()
    }

    /// The shared device.
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// The state buffers for renderers: amounts (8 `u32` per cell), energy and statics (2 `u32`
    /// per cell), in slot order.
    pub fn buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer) {
        (&self.buf.moles, &self.buf.energy, &self.buf.stat)
    }

    /// Slot of the cell at local coordinates `local` for the given slot origin.
    pub fn slot_of_local(&self, local: [u32; 3], origin_slot: [u32; 3]) -> u32 {
        let g = [0, 1, 2].map(|a| (local[a] + origin_slot[a]) % self.dims[a]);
        (g[2] * self.dims[1] + g[1]) * self.dims[0] + g[0]
    }

    /// Uploads the ambient table: one level per local y from -1 to `ny`.
    pub fn set_ambient(&mut self, levels: &[AmbientLevel]) {
        debug_assert_eq!(levels.len(), self.dims[1] as usize + 2);
        self.queue
            .write_buffer(&self.buf.amb, 0, bytemuck::cast_slice(levels));
    }

    fn params(&self, origin_slot: [u32; 3], tick: u32) -> GpuParams {
        let c = &self.cfg;
        GpuParams {
            dims: [self.dims[0], self.dims[1], self.dims[2], tick],
            oslot: [origin_slot[0], origin_slot[1], origin_slot[2], 0],
            tiles: [self.tiles[0], self.tiles[1], self.tiles[2], self.n_tiles],
            a: [
                0.0,
                c.discharge_coefficient,
                c.pressure_dead_band_pa,
                c.max_phase_fraction,
            ],
            b: [
                c.eddy_diffusivity_m2_s,
                c.thermal_diffusivity_m2_s,
                crate::config::GAMMA_LIMITER,
                crate::config::VIRTUAL_VOLUME_M3,
            ],
            c: [c.quiet_substeps, 0, 0, 0],
            d: [0.0, 0.0, c.store_tolerance, c.equalisation_fraction],
            e: [c.max_checkpoint_cells, 0, 0, 0],
        }
    }

    fn wait_for(&self, state: &AtomicU8) -> Result<(), AtmosError> {
        while state.load(Ordering::Acquire) == MM_MAPPING {
            // Wait for the atmosphere work only: a plain wait would also wait for the render
            // frames the application submitted after it.
            self.device
                .poll(wgpu::PollType::Wait {
                    submission_index: self.last_submission.clone(),
                    timeout: None,
                })
                .map_err(|e| AtmosError::Readback(format!("{e:?}")))?;
        }
        if state.load(Ordering::Acquire) == MM_READY {
            Ok(())
        } else {
            Err(AtmosError::Readback("buffer mapping failed".into()))
        }
    }

    /// Scatters the records into the grid, in batches. With `want_gathered` the state each record
    /// overwrote is returned (in record order); then this call waits for the GPU. Slots must be
    /// distinct. Call it while no tick is in flight.
    pub fn apply_updates(
        &mut self,
        records: &[CellRecord],
        origin_slot: [u32; 3],
        want_gathered: bool,
    ) -> Result<Vec<GatheredCell>, AtmosError> {
        let mut out = Vec::new();
        for batch in records.chunks(self.update_capacity) {
            let mut p = self.params(origin_slot, 0);
            p.c[1] = batch.len() as u32;
            self.queue
                .write_buffer(&self.params_upd, 0, bytemuck::bytes_of(&p));
            self.queue
                .write_buffer(&self.buf.updates, 0, bytemuck::cast_slice(batch));
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("atmos updates"),
                });
            let groups = (batch.len() as u32).div_ceil(GROUP_1D);
            if want_gathered {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("atmos gather"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipes.gather);
                pass.set_bind_group(0, &self.binds.gather, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
                drop(pass);
                enc.copy_buffer_to_buffer(
                    &self.buf.gathered,
                    0,
                    &self.gather_staging,
                    0,
                    (batch.len() * GATHER_WORDS * 4) as u64,
                );
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("atmos scatter"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipes.scatter);
                pass.set_bind_group(0, &self.binds.scatter, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            self.last_submission = Some(self.queue.submit([enc.finish()]));
            if want_gathered {
                let bytes = (batch.len() * GATHER_WORDS * 4) as u64;
                let state = map_read(&self.gather_staging, bytes);
                self.wait_for(&state)?;
                {
                    let data = self.gather_staging.slice(0..bytes).get_mapped_range();
                    let words: &[u32] = bytemuck::cast_slice(&data);
                    for k in 0..batch.len() {
                        let w = &words[k * GATHER_WORDS..(k + 1) * GATHER_WORDS];
                        let mut cell = GatheredCell {
                            energy: w[8],
                            s0: w[9],
                            ..GatheredCell::default()
                        };
                        cell.moles.copy_from_slice(&w[..8]);
                        out.push(cell);
                    }
                }
                self.gather_staging.unmap();
            }
        }
        Ok(out)
    }

    /// Records and submits one tick. Read the results with [`AtmosGpu::finish`].
    pub fn step(&mut self, t: &StepInput) -> PendingTick {
        let substeps = t.substeps.max(1);
        let mut params = self.params(t.origin_slot, t.tick);
        params.a[0] = (crate::units::TICK_DT_S / f64::from(substeps)) as f32;
        // The share of a pressure difference that a face may relieve per phase is a rate: the
        // configured value is per tick and is divided among the substeps, so that the relaxation
        // (and with it the convection speed) does not depend on how many substeps the tick is cut
        // into (ADR 0005).
        params.d[3] =
            (params.d[3] / substeps as f32).min(crate::config::EQUALISATION_MAX_PER_PHASE);
        if let Some(m) = &t.minimap {
            params.c[2] = m.mode;
            params.c[3] = m.level;
            params.d[0] = m.lo;
            params.d[1] = m.hi;
            params.e[1] = m.species;
        }
        self.queue
            .write_buffer(&self.params_tick, 0, bytemuck::bytes_of(&params));
        let nt = u64::from(self.n_tiles);
        self.queue.write_buffer(
            &self.buf.tile,
            5 * nt * 4,
            bytemuck::cast_slice(&[0u32; SCALARS]),
        );

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("atmos tick"),
            });
        let tile_groups = self.n_tiles.div_ceil(GROUP_1D);
        {
            let timestamp_writes = self
                .timer
                .as_ref()
                .map(|tm| wgpu::ComputePassTimestampWrites {
                    query_set: &tm.query_set,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                });
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("atmos substeps"),
                timestamp_writes,
            });
            for s in 0..substeps {
                pass.set_pipeline(&self.pipes.age);
                pass.set_bind_group(0, &self.binds.age, &[]);
                pass.dispatch_workgroups(tile_groups, 1, 1);
                pass.set_pipeline(&self.pipes.list_run);
                pass.set_bind_group(0, &self.binds.list_run, &[]);
                pass.dispatch_workgroups(tile_groups, 1, 1);
                pass.set_pipeline(&self.pipes.args);
                pass.set_bind_group(0, &self.binds.args, &[]);
                pass.dispatch_workgroups(1, 1, 1);
                let axes: [usize; 3] = if s % 2 == 0 { [0, 1, 2] } else { [2, 1, 0] };
                for axis in axes {
                    for parity in 0..2 {
                        pass.set_pipeline(&self.pipes.pair[axis][parity]);
                        pass.set_bind_group(0, &self.binds.pair[axis][parity], &[]);
                        pass.dispatch_workgroups_indirect(&self.buf.indirect, 0);
                    }
                }
            }
        }
        if t.with_ledger {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("atmos tile sums"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipes.tile_stats);
            pass.set_bind_group(0, &self.binds.tile_stats, &[]);
            pass.dispatch_workgroups(self.tiles[0], self.tiles[1], self.tiles[2]);
            drop(pass);
            let tsum_bytes = nt * TSUM_WORDS as u64 * 4;
            let border_bytes = nt * BORDER_WORDS as u64 * 4;
            enc.copy_buffer_to_buffer(&self.buf.tsum, 0, &self.ledger_staging, 0, tsum_bytes);
            enc.copy_buffer_to_buffer(
                &self.buf.border,
                0,
                &self.ledger_staging,
                tsum_bytes,
                border_bytes,
            );
            enc.clear_buffer(&self.buf.border, 0, None);
        }
        let want_minimap = t.minimap.is_some()
            && self
                .minimap_state
                .compare_exchange(MM_IDLE, MM_MAPPING, Ordering::AcqRel, Ordering::Acquire)
                .is_ok();
        let mm_bytes = u64::from(self.dims[0]) * u64::from(self.dims[2]) * 4;
        if want_minimap {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("atmos minimap"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipes.minimap);
            pass.set_bind_group(0, &self.binds.minimap, &[]);
            pass.dispatch_workgroups(self.dims[0].div_ceil(8), self.dims[2].div_ceil(8), 1);
            drop(pass);
            enc.copy_buffer_to_buffer(&self.buf.minimap, 0, &self.minimap_staging, 0, mm_bytes);
        }
        enc.copy_buffer_to_buffer(
            &self.buf.tile,
            5 * nt * 4,
            &self.small_staging,
            0,
            (SCALARS * 4) as u64,
        );
        if let Some(tm) = &self.timer {
            enc.resolve_query_set(&tm.query_set, 0..2, &tm.resolve, 0);
            enc.copy_buffer_to_buffer(
                &tm.resolve,
                0,
                &self.small_staging,
                (SCALARS * 4) as u64,
                16,
            );
        }
        self.last_submission = Some(self.queue.submit([enc.finish()]));

        let ledger = t.with_ledger.then(|| {
            let bytes = nt * (TSUM_WORDS + BORDER_WORDS) as u64 * 4;
            map_read(&self.ledger_staging, bytes)
        });
        let small = map_read(&self.small_staging, (SCALARS * 4 + 16) as u64);
        if want_minimap {
            let state = self.minimap_state.clone();
            self.minimap_staging
                .slice(0..mm_bytes)
                .map_async(wgpu::MapMode::Read, move |r| {
                    state.store(
                        if r.is_ok() { MM_READY } else { MM_IDLE },
                        Ordering::Release,
                    );
                });
        }
        PendingTick {
            small,
            ledger,
            has_timer: self.timer.is_some(),
        }
    }

    /// Waits for a tick's results and decodes them. Call this one tick after [`AtmosGpu::step`].
    pub fn finish(&mut self, pending: PendingTick) -> Result<TickOutput, AtmosError> {
        self.wait_for(&pending.small)?;
        let mut out = TickOutput::default();
        {
            let data = self.small_staging.slice(..).get_mapped_range();
            let words: &[u32] = bytemuck::cast_slice(&data);
            out.max_fraction = f32::from_bits(words[0]);
            out.saturations = words[1];
            out.awake_tiles = words[3];
            if let (Some(tm), true) = (&self.timer, pending.has_timer) {
                let t0 = u64::from(words[SCALARS]) | (u64::from(words[SCALARS + 1]) << 32);
                let t1 = u64::from(words[SCALARS + 2]) | (u64::from(words[SCALARS + 3]) << 32);
                out.gpu_ms = Some(t1.saturating_sub(t0) as f32 * tm.period_ns * 1.0e-6);
            }
        }
        self.small_staging.unmap();
        if let Some(state) = &pending.ledger {
            self.wait_for(state)?;
            let nt = self.n_tiles as usize;
            let mut sample = LedgerSample::default();
            {
                let data = self.ledger_staging.slice(..).get_mapped_range();
                let words: &[u32] = bytemuck::cast_slice(&data);
                for t in 0..nt {
                    for q in 0..QUANTITIES {
                        let lo = u64::from(words[t * TSUM_WORDS + 2 * q]);
                        let hi = u64::from(words[t * TSUM_WORDS + 2 * q + 1]);
                        sample.totals[q] += lo + (hi << 16);
                    }
                }
                let base = nt * TSUM_WORDS;
                for t in 0..nt {
                    for dir in 0..2 {
                        for q in 0..QUANTITIES {
                            let at = base + t * BORDER_WORDS + (dir * QUANTITIES + q) * 2;
                            let v = u64::from(words[at]) + (u64::from(words[at + 1]) << 16);
                            if dir == 0 {
                                sample.exported[q] += v;
                            } else {
                                sample.imported[q] += v;
                            }
                        }
                    }
                }
            }
            self.ledger_staging.unmap();
            out.ledger = Some(sample);
        }
        Ok(out)
    }

    /// The debug slice of an earlier tick as RGBA8 pixels (`nx * nz`, x fastest), if ready.
    pub fn take_minimap(&mut self) -> Option<Vec<u32>> {
        let _ = self.device.poll(wgpu::PollType::Poll);
        if self.minimap_state.load(Ordering::Acquire) != MM_READY {
            return None;
        }
        let pixels = {
            let data = self.minimap_staging.slice(..).get_mapped_range();
            let words: &[u32] = bytemuck::cast_slice(&data);
            words[..(self.dims[0] * self.dims[2]) as usize].to_vec()
        };
        self.minimap_staging.unmap();
        self.minimap_state.store(MM_IDLE, Ordering::Release);
        Some(pixels)
    }

    /// Lists the cells that differ from the ambient air by more than the store tolerance
    /// (blocking; call with no tick in flight). The flag tells that more cells qualified than
    /// `max_checkpoint_cells`.
    pub fn scan_non_ambient(
        &mut self,
        origin_slot: [u32; 3],
    ) -> Result<(Vec<NonAmbientCell>, bool), AtmosError> {
        let p = self.params(origin_slot, 0);
        self.queue
            .write_buffer(&self.params_upd, 0, bytemuck::bytes_of(&p));
        self.queue
            .write_buffer(&self.buf.nonamb, 0, bytemuck::bytes_of(&0u32));
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("atmos checkpoint scan"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("atmos checkpoint scan"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipes.scan);
            pass.set_bind_group(0, &self.binds.scan, &[]);
            pass.dispatch_workgroups((self.cells as u32).div_ceil(256), 1, 1);
        }
        let bytes = self.nonamb_staging.size();
        enc.copy_buffer_to_buffer(&self.buf.nonamb, 0, &self.nonamb_staging, 0, bytes);
        self.last_submission = Some(self.queue.submit([enc.finish()]));
        let state = map_read(&self.nonamb_staging, bytes);
        self.wait_for(&state)?;
        let mut cells = Vec::new();
        let overflow;
        {
            let data = self.nonamb_staging.slice(0..bytes).get_mapped_range();
            let words: &[u32] = bytemuck::cast_slice(&data);
            let count = words[0] as usize;
            let cap = self.cfg.max_checkpoint_cells as usize;
            overflow = count > cap;
            for k in 0..count.min(cap) {
                let w = &words[1 + k * GATHER_WORDS..1 + (k + 1) * GATHER_WORDS];
                let mut cell = NonAmbientCell {
                    slot: w[0],
                    moles: [0; SLOTS],
                    energy: w[9],
                };
                cell.moles.copy_from_slice(&w[1..9]);
                cells.push(cell);
            }
        }
        self.nonamb_staging.unmap();
        cells.sort_unstable_by_key(|c| c.slot);
        Ok((cells, overflow))
    }

    /// A blocking copy of the whole grid state, ordered after everything submitted so far.
    pub fn snapshot(&self) -> Result<GridSnapshot, AtmosError> {
        snapshot_grid(
            &self.device,
            &self.queue,
            (&self.buf.moles, &self.buf.energy, &self.buf.stat),
            self.cells,
        )
    }

    /// Clones of the device, queue and state buffers (amounts, energy, statics): what a
    /// [`snapshot_grid`] call from another thread needs.
    pub fn snapshot_parts(&self) -> SnapshotParts {
        SnapshotParts {
            device: self.device.clone(),
            queue: self.queue.clone(),
            buffers: (
                self.buf.moles.clone(),
                self.buf.energy.clone(),
                self.buf.stat.clone(),
            ),
            cells: self.cells,
        }
    }
}

/// What a blocking snapshot of the grid needs; cheap to clone and to hand to other threads.
#[derive(Clone)]
pub struct SnapshotParts {
    device: wgpu::Device,
    queue: wgpu::Queue,
    buffers: (wgpu::Buffer, wgpu::Buffer, wgpu::Buffer),
    cells: u64,
}

impl SnapshotParts {
    /// A blocking copy of the grid state.
    pub fn snapshot(&self) -> Result<GridSnapshot, AtmosError> {
        snapshot_grid(
            &self.device,
            &self.queue,
            (&self.buffers.0, &self.buffers.1, &self.buffers.2),
            self.cells,
        )
    }
}

/// A blocking copy of the whole state of a grid, for tests, hashing and debugging. Ordered after
/// everything submitted to the queue so far.
pub fn snapshot_grid(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffers: (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
    cells: u64,
) -> Result<GridSnapshot, AtmosError> {
    let n = cells as usize;
    let sources = [(buffers.0, n * 32), (buffers.1, n * 4), (buffers.2, n * 8)];
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("atmos snapshot"),
    });
    let stagings: Vec<wgpu::Buffer> = sources
        .iter()
        .map(|(buffer, size)| {
            let s = staging(device, "atmos snapshot staging", *size as u64);
            enc.copy_buffer_to_buffer(buffer, 0, &s, 0, *size as u64);
            s
        })
        .collect();
    queue.submit([enc.finish()]);
    let mut raw: Vec<Vec<u32>> = Vec::new();
    for (s, (_, size)) in stagings.iter().zip(&sources) {
        let state = map_read(s, *size as u64);
        while state.load(Ordering::Acquire) == MM_MAPPING {
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| AtmosError::Readback(format!("{e:?}")))?;
        }
        if state.load(Ordering::Acquire) != MM_READY {
            return Err(AtmosError::Readback("buffer mapping failed".into()));
        }
        raw.push(bytemuck::cast_slice(&s.slice(0..*size as u64).get_mapped_range()).to_vec());
        s.unmap();
    }
    let mut it = raw.into_iter();
    Ok(GridSnapshot {
        moles: it.next().unwrap_or_default(),
        energy: it.next().unwrap_or_default(),
        stat: it.next().unwrap_or_default(),
    })
}
