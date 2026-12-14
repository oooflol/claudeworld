//! The chunk streamer: keeps the chunks around the camera loaded in a [`VoxelWorld`].

use crate::config::StreamConfig;
use crate::surface::SurfaceQuery;
use crossbeam_channel::{Receiver, Sender, unbounded};
use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::ChunkPos;
use cw_core::glam::{DVec3, IVec3, Vec3};
use cw_persist::{PersistError, WorldSave};
use cw_voxel::{Chunk, ChunkSource, VoxelWorld};
use rayon::{ThreadPool, ThreadPoolBuilder};
use rustc_hash::FxHashSet;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Chunk edge in metres.
const CHUNK_M: f32 = CHUNK_SIZE as f32 * VOXEL_SIZE_M;
/// Distance factor of chunks directly behind the camera when ordering loads.
const BEHIND_PENALTY: f32 = 1.7;
/// Distance factor of chunks dead ahead (the view cone loads first); sideways chunks weigh 1,
/// the factor varies linearly with the cosine of the angle to the view direction.
const AHEAD_BONUS: f32 = 0.6;
/// Extra squared distance (in chunks) per chunk a chunk lies above the lowest surface chunk of
/// its column, so terrain loads before the tree crowns standing on it.
const ABOVE_GROUND_D2: f32 = 1.0;
/// Most chunks above the surface tier that add [`ABOVE_GROUND_D2`] (the ranking is then
/// decided by the load order inside the column).
const ABOVE_GROUND_MAX: i32 = 6;
/// Most heap entries examined by one dispatch call.
const MAX_POPS_PER_DISPATCH: usize = 2048;
/// The queue is re-prioritised once the camera has moved this many chunks (or turned by
/// [`REKEY_TURN_COS`]) since the last time and enough work is queued to make order matter.
const REKEY_DISTANCE_CHUNKS: f32 = 4.0;
/// Cosine of the camera turn that triggers a re-prioritisation of the queue.
const REKEY_TURN_COS: f32 = 0.7;
/// Entries re-prioritised per update (spreads the work of a re-key over several frames).
const REKEY_SLICE: usize = 4096;
/// Seconds over which per-second rates are averaged.
const RATE_WINDOW_S: f64 = 1.0;

/// Errors that stop the streamer from being created or shut down cleanly.
#[derive(Debug, thiserror::Error)]
pub enum StreamError {
    /// The worker thread pool could not be created.
    #[error("cannot create the streaming thread pool: {0}")]
    Pool(String),
    /// Saving modified chunks failed; the chunks stay marked modified.
    #[error("saving failed for {failed} of {total} modified chunks: {first}")]
    Save {
        /// Chunks that could not be stored.
        failed: usize,
        /// Chunks that were to be stored.
        total: usize,
        /// The first error.
        first: PersistError,
    },
    /// Writing the region files failed.
    #[error("flushing the save failed: {0}")]
    Flush(PersistError),
}

/// Outcome of the last save.
#[derive(Clone, Debug)]
pub struct SaveStatus {
    /// When the save finished.
    pub finished: Instant,
    /// Modified chunks stored by it.
    pub chunks: usize,
    /// Time from start to the end of the flush.
    pub duration: Duration,
    /// The error, if any part of the save failed. Never swallowed: also logged at error level.
    pub error: Option<String>,
}

/// Counters and gauges for the debug UI.
#[derive(Clone, Debug, Default)]
pub struct StreamStats {
    /// Loaded chunks stored as mixed chunks.
    pub loaded_mixed: usize,
    /// Loaded chunks stored as a single non-air value.
    pub loaded_uniform: usize,
    /// Loaded chunks that are entirely air.
    pub loaded_air: usize,
    /// Chunks currently loading or generating on worker threads.
    pub in_flight: usize,
    /// Chunks waiting for a worker.
    pub queued: usize,
    /// Chunks inserted per second (last second).
    pub inserts_per_s: f32,
    /// Chunks unloaded per second (last second).
    pub unloads_per_s: f32,
    /// Chunks inserted since the start.
    pub total_inserted: u64,
    /// Chunks unloaded since the start.
    pub total_unloaded: u64,
    /// Chunks loaded from the save (rather than generated) since the start.
    pub total_from_save: u64,
    /// Chunks whose loading failed (they stay unloaded; see the log).
    pub load_errors: u64,
    /// Longest main-thread time spent in one `update`, in milliseconds.
    pub max_update_ms: f32,
    /// Longest main-thread time of one update spent in each phase, in milliseconds:
    /// `[rescan, re-key, unload, dispatch, insert]`.
    pub max_phase_ms: [f32; 5],
    /// Total main-thread time spent in each phase (same order), in milliseconds.
    pub total_phase_ms: [f64; 5],
    /// Approximate memory of the loaded chunks in bytes.
    pub memory_bytes: usize,
    /// Modified chunks waiting for the next save.
    pub modified: usize,
    /// The last save, if one happened.
    pub last_save: Option<SaveStatus>,
}

/// What one [`Streamer::update`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UpdateReport {
    /// Chunks inserted (including loaded-air markers).
    pub inserted: usize,
    /// Chunks unloaded.
    pub unloaded: usize,
}

/// Result sent back by a worker.
struct Loaded {
    pos: ChunkPos,
    result: Result<(Option<Chunk>, bool), String>,
}

/// Worker job: loads the chunks `(cx, y, cz)` for `ys` from the save, generates the rest as one
/// batch and sends every result as soon as it is ready.
fn load_column(
    source: &dyn ChunkSource,
    save: &WorldSave,
    tx: &Sender<Loaded>,
    cx: i32,
    cz: i32,
    ys: &[i32],
) {
    let sent = std::cell::RefCell::new(FxHashSet::default());
    let send = |pos: ChunkPos, result: Result<(Option<Chunk>, bool), String>| {
        sent.borrow_mut().insert(pos);
        let _ = tx.send(Loaded { pos, result });
    };
    let work = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let mut generate = Vec::with_capacity(ys.len());
        for &y in ys {
            let pos = ChunkPos::new(cx, y, cz);
            match save.load_chunk(pos) {
                Ok(Some(chunk)) => send(pos, Ok((Some(chunk), true))),
                Ok(None) => generate.push(y),
                Err(e) => send(pos, Err(e.to_string())),
            }
        }
        if !generate.is_empty() {
            source.generate_column_chunks(cx, cz, &generate, &mut |pos, chunk| {
                send(pos, Ok((chunk, false)));
            });
        }
    }));
    if work.is_err() {
        for &y in ys {
            let pos = ChunkPos::new(cx, y, cz);
            if !sent.borrow().contains(&pos) {
                send(pos, Err("worker panicked".to_owned()));
            }
        }
    }
}

/// A chunk waiting for a worker; ordered so the heap pops the nearest first.
#[derive(PartialEq, Eq)]
struct Queued {
    key: u32,
    pos: ChunkPos,
}

impl Ord for Queued {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .key
            .cmp(&self.key)
            .then_with(|| other.pos.cmp(&self.pos))
    }
}

impl PartialOrd for Queued {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Vertical chunk ranges of one column for the two tiers (the top is shared).
#[derive(Clone, Copy)]
struct ColumnRange {
    /// Lowest chunk y of the near tier.
    near_lo: u16,
    /// Lowest chunk y of the surface tier.
    surface_lo: u16,
    /// Highest chunk y of both tiers; `surface_lo > hi` for columns outside the world.
    hi: u16,
    /// Lowest chunk y that is certainly air.
    air_lo: u16,
}

/// Per-column vertical chunk ranges of the shells around the surface.
struct ColumnTable {
    size: (i32, i32, i32),
    range: Vec<ColumnRange>,
}

impl ColumnTable {
    fn build(surface: &dyn SurfaceQuery, cfg: &StreamConfig) -> Self {
        use rayon::prelude::*;
        let size = surface.size_chunks();
        let (sx, sy, sz) = size;
        let range: Vec<ColumnRange> = (0..sx * sz)
            .into_par_iter()
            .map(|i| {
                let (cx, cz) = (i % sx, i / sx);
                let Some(col) = surface.column(cx, cz) else {
                    return ColumnRange {
                        near_lo: 1,
                        surface_lo: 1,
                        hi: 0,
                        air_lo: 0,
                    };
                };
                let t = cfg.tier_chunk_ranges(&col, sy);
                ColumnRange {
                    near_lo: t.near_lo,
                    surface_lo: t.surface_lo,
                    hi: t.hi,
                    air_lo: t.air_lo,
                }
            })
            .collect();
        Self { size, range }
    }

    fn entry(&self, cx: i32, cz: i32) -> Option<ColumnRange> {
        if cx < 0 || cz < 0 || cx >= self.size.0 || cz >= self.size.2 {
            return None;
        }
        let r = self.range[(cz * self.size.0 + cx) as usize];
        (r.surface_lo <= r.hi).then_some(r)
    }

    /// Inclusive chunk y range of the surface tier.
    fn surface(&self, cx: i32, cz: i32) -> Option<(i32, i32)> {
        self.entry(cx, cz)
            .map(|r| (i32::from(r.surface_lo), i32::from(r.hi)))
    }

    /// Inclusive chunk y range of the near tier.
    fn near(&self, cx: i32, cz: i32) -> Option<(i32, i32)> {
        self.entry(cx, cz)
            .map(|r| (i32::from(r.near_lo), i32::from(r.hi)))
    }

    fn in_world(&self, p: ChunkPos) -> bool {
        p.0.x >= 0
            && p.0.y >= 0
            && p.0.z >= 0
            && p.0.x < self.size.0
            && p.0.y < self.size.1
            && p.0.z < self.size.2
    }
}

/// Distances in chunk units derived from a [`StreamConfig`].
#[derive(Clone, Copy)]
struct Radii {
    load: f32,
    keep: f32,
    near_load: f32,
    near_keep: f32,
    box_load: i32,
    box_keep: i32,
}

impl Radii {
    fn new(cfg: &StreamConfig) -> Self {
        let load = cfg.horizontal_radius_m / CHUNK_M;
        let keep = (cfg.horizontal_radius_m + cfg.unload_hysteresis_m) / CHUNK_M;
        Self {
            load,
            keep,
            near_load: cfg.near_radius_m / CHUNK_M,
            near_keep: (cfg.near_radius_m + cfg.unload_hysteresis_m) / CHUNK_M,
            box_load: (cfg.camera_box_half_m / CHUNK_M).ceil() as i32,
            box_keep: ((cfg.camera_box_half_m + cfg.unload_hysteresis_m) / CHUNK_M).ceil() as i32,
        }
    }
}

#[inline]
fn in_disc(dx: i32, dz: i32, r: f32) -> bool {
    (dx * dx + dz * dz) as f32 <= r * r
}

#[inline]
fn in_box(d: IVec3, half: i32) -> bool {
    d.abs().max_element() <= half
}

/// Calls `f` for every chunk of the box `centre +- half` that is not in the box around `prev`
/// (only the entering slabs are visited).
fn box_difference(centre: IVec3, prev: Option<IVec3>, half: i32, mut f: impl FnMut(IVec3)) {
    let lo = centre - IVec3::splat(half);
    let hi = centre + IVec3::splat(half);
    let Some(prev) = prev else {
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    f(IVec3::new(x, y, z));
                }
            }
        }
        return;
    };
    let (plo, phi) = (prev - IVec3::splat(half), prev + IVec3::splat(half));
    // Inclusive ranges of `lo..=hi` that lie outside `plo..=phi` (at most two).
    let outside = |a: i32, b: i32, pa: i32, pb: i32| -> [(i32, i32); 2] {
        let none = (1, 0);
        if pb < a || pa > b {
            return [(a, b), none];
        }
        [
            if a < pa { (a, pa - 1) } else { none },
            if b > pb { (pb + 1, b) } else { none },
        ]
    };
    let inside = |a: i32, b: i32, pa: i32, pb: i32| (a.max(pa), b.min(pb));
    // x outside the previous box: all y and z of the new box.
    for (x0, x1) in outside(lo.x, hi.x, plo.x, phi.x) {
        for x in x0..=x1 {
            for y in lo.y..=hi.y {
                for z in lo.z..=hi.z {
                    f(IVec3::new(x, y, z));
                }
            }
        }
    }
    // x inside, y outside: all z.
    let (ix0, ix1) = inside(lo.x, hi.x, plo.x, phi.x);
    for (y0, y1) in outside(lo.y, hi.y, plo.y, phi.y) {
        for x in ix0..=ix1 {
            for y in y0..=y1 {
                for z in lo.z..=hi.z {
                    f(IVec3::new(x, y, z));
                }
            }
        }
    }
    // x and y inside, z outside.
    let (iy0, iy1) = inside(lo.y, hi.y, plo.y, phi.y);
    for (z0, z1) in outside(lo.z, hi.z, plo.z, phi.z) {
        for x in ix0..=ix1 {
            for y in iy0..=iy1 {
                for z in z0..=z1 {
                    f(IVec3::new(x, y, z));
                }
            }
        }
    }
}

/// Streams chunks into a [`VoxelWorld`] around a moving camera.
pub struct Streamer {
    cfg: StreamConfig,
    radii: Radii,
    columns: ColumnTable,
    source: Arc<dyn ChunkSource>,
    save: Arc<WorldSave>,
    pool: Arc<ThreadPool>,
    tx: Sender<Loaded>,
    rx: Receiver<Loaded>,
    flush_tx: Sender<(Instant, usize, Result<(), String>)>,
    flush_rx: Receiver<(Instant, usize, Result<(), String>)>,
    flush_running: bool,
    queued: FxHashSet<ChunkPos>,
    heap: BinaryHeap<Queued>,
    /// Entries still to be re-prioritised by an incremental re-key (stale keys).
    old_heap: BinaryHeap<Queued>,
    /// Camera chunk and direction of the last re-key.
    rekey_at: Option<(IVec3, Vec3)>,
    in_flight: FxHashSet<ChunkPos>,
    failed: FxHashSet<ChunkPos>,
    unload_queue: Vec<ChunkPos>,
    unload_set: FxHashSet<ChunkPos>,
    centre: Option<IVec3>,
    camera_m: DVec3,
    forward: Vec3,
    last_autosave: Instant,
    started: Instant,
    rate_since: Instant,
    rate_inserts: u64,
    rate_unloads: u64,
    stats: StreamStats,
    /// Loaded chunks by kind `[mixed, uniform, air]` and the memory of the mixed ones.
    kinds: [usize; 3],
    mixed_bytes: usize,
}

impl Streamer {
    /// Creates a streamer for a world of the size `surface` reports. `source` generates chunks
    /// that are not in `save`.
    pub fn new(
        cfg: StreamConfig,
        source: Arc<dyn ChunkSource>,
        surface: &dyn SurfaceQuery,
        save: Arc<WorldSave>,
    ) -> Result<Self, StreamError> {
        let threads = if cfg.worker_threads > 0 {
            cfg.worker_threads
        } else {
            std::thread::available_parallelism()
                .map_or(4, |n| n.get())
                .saturating_sub(2)
                .max(2)
        };
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("cw-stream-{i}"))
            .build()
            .map_err(|e| StreamError::Pool(e.to_string()))?;
        let table_started = Instant::now();
        let columns = ColumnTable::build(surface, &cfg);
        tracing::info!(
            threads,
            columns = columns.range.len(),
            ms = table_started.elapsed().as_secs_f64() * 1000.0,
            "streamer ready"
        );
        let (tx, rx) = unbounded();
        let (flush_tx, flush_rx) = unbounded();
        let now = Instant::now();
        Ok(Self {
            radii: Radii::new(&cfg),
            cfg,
            columns,
            source,
            save,
            pool: Arc::new(pool),
            tx,
            rx,
            flush_tx,
            flush_rx,
            flush_running: false,
            queued: FxHashSet::default(),
            heap: BinaryHeap::new(),
            old_heap: BinaryHeap::new(),
            rekey_at: None,
            in_flight: FxHashSet::default(),
            failed: FxHashSet::default(),
            unload_queue: Vec::new(),
            unload_set: FxHashSet::default(),
            centre: None,
            camera_m: DVec3::ZERO,
            forward: Vec3::Z,
            last_autosave: now,
            started: now,
            rate_since: now,
            rate_inserts: 0,
            rate_unloads: 0,
            stats: StreamStats::default(),
            kinds: [0; 3],
            mixed_bytes: 0,
        })
    }

    /// The configuration in use.
    pub fn config(&self) -> &StreamConfig {
        &self.cfg
    }

    /// The save this streamer reads from and writes to.
    pub fn save(&self) -> &Arc<WorldSave> {
        &self.save
    }

    /// Current statistics.
    pub fn stats(&self) -> &StreamStats {
        &self.stats
    }

    /// Whether no chunk is queued or in flight (everything desired is loaded).
    pub fn is_idle(&self) -> bool {
        self.heap.is_empty()
            && self.old_heap.is_empty()
            && self.in_flight.is_empty()
            && self.rx.is_empty()
            && self.unload_queue.is_empty()
    }

    /// The chunk the camera is in.
    fn camera_chunk(camera_m: DVec3) -> IVec3 {
        (camera_m / f64::from(CHUNK_M)).floor().as_ivec3()
    }

    /// Whether `pos` is in one of the tiers (or the camera box) for the given radii.
    fn in_tiers(
        &self,
        pos: ChunkPos,
        c: IVec3,
        surface_r: f32,
        near_r: f32,
        box_half: i32,
    ) -> bool {
        if !self.columns.in_world(pos) {
            return false;
        }
        let d = pos.0 - c;
        if in_box(d, box_half) {
            return true;
        }
        let y = pos.0.y;
        if in_disc(d.x, d.z, near_r)
            && self
                .columns
                .near(pos.0.x, pos.0.z)
                .is_some_and(|(lo, hi)| y >= lo && y <= hi)
        {
            return true;
        }
        in_disc(d.x, d.z, surface_r)
            && self
                .columns
                .surface(pos.0.x, pos.0.z)
                .is_some_and(|(lo, hi)| y >= lo && y <= hi)
    }

    /// Whether `pos` should be loaded for a camera in chunk `c`.
    fn desired_at(&self, pos: ChunkPos, c: IVec3) -> bool {
        let r = &self.radii;
        self.in_tiers(pos, c, r.load, r.near_load, r.box_load)
    }

    /// Whether a loaded chunk may stay for a camera in chunk `c` (the load region grown by the
    /// hysteresis).
    fn keep_at(&self, pos: ChunkPos, c: IVec3) -> bool {
        let r = &self.radii;
        self.in_tiers(pos, c, r.keep, r.near_keep, r.box_keep)
    }

    /// Every chunk that should be loaded for a camera in chunk `camera_chunk`, sorted.
    /// (For tests and tools; the streamer itself works incrementally.)
    pub fn desired_chunks(&self, camera_chunk: IVec3) -> Vec<ChunkPos> {
        let mut out = Vec::new();
        let r = self.radii.load.ceil() as i32;
        for dz in -r..=r {
            for dx in -r..=r {
                if !in_disc(dx, dz, self.radii.load) {
                    continue;
                }
                let (cx, cz) = (camera_chunk.x + dx, camera_chunk.z + dz);
                let range = if in_disc(dx, dz, self.radii.near_load) {
                    self.columns.near(cx, cz)
                } else {
                    self.columns.surface(cx, cz)
                };
                if let Some((lo, hi)) = range {
                    out.extend((lo..=hi).map(|y| ChunkPos::new(cx, y, cz)));
                }
            }
        }
        box_difference(camera_chunk, None, self.radii.box_load, |p| {
            let pos = ChunkPos(p);
            if self.columns.in_world(pos) {
                out.push(pos);
            }
        });
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Load order key of `pos` (smaller loads first): squared distance in chunks, scaled by how
    /// far the chunk is from the view direction. Chunks above the terrain of their column are
    /// ranked as if they stood at ground level plus a bias, so the terrain always loads before
    /// the crowns that stand on it, whatever the camera height.
    fn priority(&self, pos: ChunkPos) -> u32 {
        let above = self
            .columns
            .entry(pos.0.x, pos.0.z)
            .map_or(0, |r| (pos.0.y - i32::from(r.surface_lo)).max(0));
        let y = pos.0.y - above;
        let centre =
            (Vec3::new(pos.0.x as f32, y as f32, pos.0.z as f32) + Vec3::splat(0.5)) * CHUNK_M;
        let to = centre - self.camera_m.as_vec3();
        let d2 = (to / CHUNK_M).length_squared();
        let cos = to.normalize_or_zero().dot(self.forward);
        let view = if cos >= 0.0 {
            1.0 - (1.0 - AHEAD_BONUS) * cos
        } else {
            1.0 - (BEHIND_PENALTY - 1.0) * cos
        };
        let bias = above.min(ABOVE_GROUND_MAX) as f32 * ABOVE_GROUND_D2;
        ((d2 * view + bias) * 16.0) as u32
    }

    /// Whether the source certainly generates nothing for `pos` (above the highest surface and
    /// water point of its column).
    fn certainly_air(&self, pos: ChunkPos) -> bool {
        self.columns
            .entry(pos.0.x, pos.0.z)
            .is_some_and(|r| pos.0.y >= i32::from(r.air_lo))
    }

    fn enqueue(&mut self, world: &mut VoxelWorld, pos: ChunkPos) {
        if world.is_loaded(pos)
            || self.queued.contains(&pos)
            || self.in_flight.contains(&pos)
            || self.failed.contains(&pos)
        {
            return;
        }
        // Sky chunks need no worker: unless the save holds an edit there (a structure built in
        // the air), they are marked loaded right away.
        if self.certainly_air(pos) && matches!(self.save.has_chunk(pos), Ok(false)) {
            world.mark_loaded_air(pos);
            self.kinds[2] += 1;
            self.rate_inserts += 1;
            self.stats.total_inserted += 1;
            return;
        }
        self.queued.insert(pos);
        let key = self.priority(pos);
        self.heap.push(Queued { key, pos });
    }

    /// Reacts to the camera entering a new chunk: queues chunks that entered the load region
    /// and collects loaded chunks that left the keep region.
    fn rescan(&mut self, world: &mut VoxelWorld, prev: Option<IVec3>, cur: IVec3) {
        let radii = self.radii;
        let r = radii.load.ceil() as i32;
        for dz in -r..=r {
            for dx in -r..=r {
                if !in_disc(dx, dz, radii.load) {
                    continue;
                }
                let (cx, cz) = (cur.x + dx, cur.z + dz);
                // Columns that just entered the near disc load their deep part; columns that
                // just entered only the surface disc load the surface shell.
                let was_near = prev.is_some_and(|p| in_disc(cx - p.x, cz - p.z, radii.near_load));
                let was_surface = prev.is_some_and(|p| in_disc(cx - p.x, cz - p.z, radii.load));
                let near = in_disc(dx, dz, radii.near_load);
                let range = if near && !was_near {
                    self.columns.near(cx, cz)
                } else if !was_surface {
                    self.columns.surface(cx, cz)
                } else {
                    None
                };
                if let Some((lo, hi)) = range {
                    for y in lo..=hi {
                        self.enqueue(world, ChunkPos::new(cx, y, cz));
                    }
                }
            }
        }
        let mut boxed = Vec::new();
        box_difference(cur, prev, radii.box_load, |p| boxed.push(ChunkPos(p)));
        for pos in boxed {
            if self.columns.in_world(pos) {
                self.enqueue(world, pos);
            }
        }

        let Some(prev) = prev else { return };
        // Loaded chunks that fell out of the keep region.
        let kr = radii.keep.ceil() as i32;
        let size_y = self.columns.size.1;
        for dz in -kr..=kr {
            for dx in -kr..=kr {
                if !in_disc(dx, dz, radii.keep) {
                    continue;
                }
                let (cx, cz) = (prev.x + dx, prev.z + dz);
                if in_disc(cx - cur.x, cz - cur.z, radii.keep) {
                    continue;
                }
                for y in 0..size_y {
                    let pos = ChunkPos::new(cx, y, cz);
                    if world.is_loaded(pos)
                        && !self.keep_at(pos, cur)
                        && self.unload_set.insert(pos)
                    {
                        self.unload_queue.push(pos);
                    }
                }
            }
        }
        // Columns that left the near keep disc but stay in the surface keep disc lose their deep
        // chunks.
        let nr = radii.near_keep.ceil() as i32;
        for dz in -nr..=nr {
            for dx in -nr..=nr {
                if !in_disc(dx, dz, radii.near_keep) {
                    continue;
                }
                let (cx, cz) = (prev.x + dx, prev.z + dz);
                if in_disc(cx - cur.x, cz - cur.z, radii.near_keep)
                    || !in_disc(cx - cur.x, cz - cur.z, radii.keep)
                {
                    continue;
                }
                for y in 0..size_y {
                    let pos = ChunkPos::new(cx, y, cz);
                    if world.is_loaded(pos)
                        && !self.keep_at(pos, cur)
                        && self.unload_set.insert(pos)
                    {
                        self.unload_queue.push(pos);
                    }
                }
            }
        }
        let mut left = Vec::new();
        box_difference(prev, Some(cur), radii.box_keep, |p| left.push(ChunkPos(p)));
        for pos in left {
            if world.is_loaded(pos) && !self.keep_at(pos, cur) && self.unload_set.insert(pos) {
                self.unload_queue.push(pos);
            }
        }
    }

    /// Starts an incremental re-prioritisation of the queue when the camera moved or turned
    /// enough for the keys (computed when a chunk was queued) to be stale. The old heap is
    /// drained [`REKEY_SLICE`] entries per frame into the live one, so no frame pays for a full
    /// rebuild.
    fn rekey_step(&mut self, world: &VoxelWorld, cur: IVec3) {
        if self.old_heap.is_empty() {
            let stale = match self.rekey_at {
                None => true,
                Some((c, f)) => {
                    (cur - c).as_vec3().length() >= REKEY_DISTANCE_CHUNKS
                        || f.dot(self.forward) < REKEY_TURN_COS
                }
            };
            if stale {
                self.rekey_at = Some((cur, self.forward));
                if self.heap.len() > self.cfg.max_in_flight * 2 {
                    self.old_heap = std::mem::take(&mut self.heap);
                }
            }
        }
        for _ in 0..REKEY_SLICE {
            let Some(Queued { pos, .. }) = self.old_heap.pop() else {
                break;
            };
            if world.is_loaded(pos) || !self.desired_at(pos, cur) {
                self.queued.remove(&pos);
                continue;
            }
            let key = self.priority(pos);
            self.heap.push(Queued { key, pos });
        }
    }

    fn dispatch(&mut self, world: &VoxelWorld, cur: IVec3) {
        // Stale entries (chunks the camera has left behind) are dropped here; cap the work per
        // call so a huge backlog cannot stall a frame.
        let mut pops = 0;
        while self.in_flight.len() < self.cfg.max_in_flight && pops < MAX_POPS_PER_DISPATCH {
            pops += 1;
            let Some(Queued { pos, .. }) = self.heap.pop() else {
                break;
            };
            self.queued.remove(&pos);
            if world.is_loaded(pos) || self.in_flight.contains(&pos) || !self.desired_at(pos, cur) {
                continue;
            }
            self.in_flight.insert(pos);
            // The other queued chunks of the column go with it: the generator shares the
            // per-column work between them (their heap entries are dropped when popped).
            let mut ys = vec![pos.0.y];
            if let Some(range) = self.columns.entry(pos.0.x, pos.0.z) {
                let lo = i32::from(range.near_lo)
                    .min(cur.y - self.radii.box_load)
                    .max(0);
                let hi = i32::from(range.hi)
                    .max(cur.y + self.radii.box_load)
                    .min(self.columns.size.1 - 1);
                for y in (lo..=hi).rev() {
                    let other = ChunkPos::new(pos.0.x, y, pos.0.z);
                    if y != pos.0.y && self.queued.remove(&other) {
                        if world.is_loaded(other) || !self.desired_at(other, cur) {
                            continue;
                        }
                        self.in_flight.insert(other);
                        ys.push(y);
                    }
                }
            }
            // Surface tier bottom-up (terrain before the crowns that stand on it), then the deep
            // chunks downwards: the visible chunks reach the main thread before the deep ones.
            let surface_lo = self
                .columns
                .entry(pos.0.x, pos.0.z)
                .map_or(0, |r| i32::from(r.surface_lo));
            ys.sort_unstable_by_key(|&y| (y < surface_lo, if y < surface_lo { -y } else { y }));
            let (source, save, tx) = (self.source.clone(), self.save.clone(), self.tx.clone());
            self.pool
                .spawn(move || load_column(&*source, &save, &tx, pos.0.x, pos.0.z, &ys));
        }
    }

    /// Unloads queued chunks, saving modified ones first. Stops at `deadline`.
    fn unload(&mut self, world: &mut VoxelWorld, cur: IVec3, deadline: Instant) -> usize {
        let mut done = 0;
        while let Some(pos) = self.unload_queue.pop() {
            self.unload_set.remove(&pos);
            if !world.is_loaded(pos) || self.keep_at(pos, cur) {
                continue;
            }
            let modified = world.is_modified(pos);
            let kind = Self::kind_of(world, pos);
            let bytes = world.chunk(pos).map_or(0, |c| c.memory_bytes());
            let Some(chunk) = world.remove_chunk(pos) else {
                continue;
            };
            if modified {
                match self.save.store_chunk(pos, &chunk) {
                    Ok(()) => world.clear_modified(pos),
                    Err(e) => {
                        // Never drop a modified chunk unsaved: put it back.
                        tracing::error!(?pos, error = %e, "cannot save a modified chunk before unloading it; keeping it loaded");
                        self.record_save_error(format!("unload of chunk {pos:?}: {e}"));
                        world.insert_chunk(pos, chunk);
                        world.mark_modified(pos);
                        continue;
                    }
                }
            }
            self.kinds[kind] = self.kinds[kind].saturating_sub(1);
            self.mixed_bytes = self.mixed_bytes.saturating_sub(bytes);
            done += 1;
            self.rate_unloads += 1;
            self.stats.total_unloaded += 1;
            if Instant::now() >= deadline {
                break;
            }
        }
        done
    }

    /// `0` mixed, `1` uniform non-air, `2` air.
    fn kind_of(world: &VoxelWorld, pos: ChunkPos) -> usize {
        match world.slot(pos) {
            Some(cw_voxel::ChunkSlot::Mixed(_)) | None => 0,
            Some(cw_voxel::ChunkSlot::Uniform(v)) if *v == cw_voxel::Voxel::AIR => 2,
            Some(cw_voxel::ChunkSlot::Uniform(_)) => 1,
        }
    }

    fn record_save_error(&mut self, message: String) {
        let mut status = self.stats.last_save.take().unwrap_or(SaveStatus {
            finished: Instant::now(),
            chunks: 0,
            duration: Duration::ZERO,
            error: None,
        });
        status.finished = Instant::now();
        status.error = Some(message);
        self.stats.last_save = Some(status);
    }

    /// Inserts finished chunks until `deadline`.
    fn insert_results(&mut self, world: &mut VoxelWorld, cur: IVec3, deadline: Instant) -> usize {
        let mut inserted = 0;
        while let Ok(Loaded { pos, result }) = self.rx.try_recv() {
            self.in_flight.remove(&pos);
            match result {
                Err(message) => {
                    tracing::error!(?pos, error = %message, "cannot load or generate a chunk");
                    self.failed.insert(pos);
                    self.stats.load_errors += 1;
                }
                Ok((chunk, from_save)) => {
                    if world.is_loaded(pos) || !self.desired_at(pos, cur) {
                        continue;
                    }
                    match chunk {
                        Some(chunk) => {
                            world.insert_chunk(pos, chunk);
                        }
                        None => {
                            world.mark_loaded_air(pos);
                        }
                    }
                    self.kinds[Self::kind_of(world, pos)] += 1;
                    self.mixed_bytes += world.chunk(pos).map_or(0, |c| c.memory_bytes());
                    inserted += 1;
                    self.rate_inserts += 1;
                    self.stats.total_inserted += 1;
                    self.stats.total_from_save += u64::from(from_save);
                }
            }
            if Instant::now() >= deadline {
                break;
            }
        }
        inserted
    }

    /// Runs one streaming step for a camera at `camera_m` (world metres) looking along
    /// `forward`: queues and dispatches loads, inserts finished chunks and unloads distant ones
    /// within [`StreamConfig::insert_budget_ms`], and autosaves when due.
    pub fn update(
        &mut self,
        world: &mut VoxelWorld,
        camera_m: DVec3,
        forward: Vec3,
    ) -> UpdateReport {
        let started = Instant::now();
        let deadline = started + Duration::from_secs_f32(self.cfg.insert_budget_ms / 1000.0);
        self.camera_m = camera_m;
        self.forward = forward;
        let cur = Self::camera_chunk(camera_m);
        let mut phase = [0.0f64; 5];
        let mut lap = Instant::now();
        let mut mark = |slot: usize, phase: &mut [f64; 5]| {
            let now = Instant::now();
            phase[slot] += now.duration_since(lap).as_secs_f64() * 1000.0;
            lap = now;
        };
        if self.centre != Some(cur) {
            let prev = self.centre.replace(cur);
            self.rescan(world, prev, cur);
        }
        mark(0, &mut phase);
        self.rekey_step(world, cur);
        mark(1, &mut phase);
        self.poll_flush();
        let unloaded = self.unload(world, cur, deadline);
        mark(2, &mut phase);
        self.dispatch(world, cur);
        mark(3, &mut phase);
        let inserted = self.insert_results(world, cur, deadline);
        mark(4, &mut phase);
        // Refill the workers right away instead of waiting a frame.
        self.dispatch(world, cur);
        mark(3, &mut phase);
        for (i, ms) in phase.iter().enumerate() {
            self.stats.max_phase_ms[i] = self.stats.max_phase_ms[i].max(*ms as f32);
            self.stats.total_phase_ms[i] += ms;
        }

        if self.last_autosave.elapsed().as_secs_f32() >= self.cfg.autosave_interval_s {
            self.last_autosave = Instant::now();
            self.autosave(world);
        }
        self.refresh_stats(world);
        let ms = started.elapsed().as_secs_f32() * 1000.0;
        self.stats.max_update_ms = self.stats.max_update_ms.max(ms);
        UpdateReport { inserted, unloaded }
    }

    fn refresh_stats(&mut self, world: &VoxelWorld) {
        self.stats.in_flight = self.in_flight.len();
        self.stats.queued = self.heap.len() + self.old_heap.len();
        self.stats.modified = world.modified_count();
        let since = self.rate_since.elapsed().as_secs_f64();
        if since >= RATE_WINDOW_S {
            self.stats.inserts_per_s = (self.rate_inserts as f64 / since) as f32;
            self.stats.unloads_per_s = (self.rate_unloads as f64 / since) as f32;
            self.rate_inserts = 0;
            self.rate_unloads = 0;
            self.rate_since = Instant::now();
        }
        self.stats.loaded_mixed = self.kinds[0];
        self.stats.loaded_uniform = self.kinds[1];
        self.stats.loaded_air = self.kinds[2];
        self.stats.memory_bytes = self.mixed_bytes
            + (self.kinds[1] + self.kinds[2]) * std::mem::size_of::<cw_voxel::ChunkSlot>();
    }

    /// Collects the result of a finished background flush.
    fn poll_flush(&mut self) {
        while let Ok((started, chunks, result)) = self.flush_rx.try_recv() {
            self.flush_running = false;
            let mut status = SaveStatus {
                finished: Instant::now(),
                chunks,
                duration: started.elapsed(),
                error: None,
            };
            if let Err(e) = result {
                tracing::error!(error = %e, "autosave flush failed");
                status.error = Some(e);
            }
            self.stats.last_save = Some(status);
        }
    }

    /// Stores every modified loaded chunk. Returns `(stored, failed, first error)`; failed
    /// chunks are marked modified again.
    fn store_modified(&mut self, world: &mut VoxelWorld) -> (usize, usize, Option<PersistError>) {
        let modified = world.take_modified();
        let (mut stored, mut failed, mut first) = (0, 0, None);
        for pos in modified {
            let Some(slot) = world.slot(pos) else {
                // Not loaded: it was stored when it was unloaded.
                continue;
            };
            match self.save.store_chunk(pos, &slot.to_chunk()) {
                Ok(()) => stored += 1,
                Err(e) => {
                    tracing::error!(?pos, error = %e, "cannot store a modified chunk");
                    world.mark_modified(pos);
                    failed += 1;
                    first.get_or_insert(e);
                }
            }
        }
        (stored, failed, first)
    }

    /// Stores modified chunks now and flushes the region files on a worker thread.
    fn autosave(&mut self, world: &mut VoxelWorld) {
        let started = Instant::now();
        let (stored, failed, first) = self.store_modified(world);
        if let Some(e) = first {
            self.record_save_error(format!("{failed} chunks could not be stored: {e}"));
        }
        if stored == 0 && failed == 0 && !self.flush_running {
            return;
        }
        if self.flush_running {
            // The previous flush is still running; the next autosave flushes these too.
            return;
        }
        self.flush_running = true;
        let (save, tx) = (self.save.clone(), self.flush_tx.clone());
        self.pool.spawn(move || {
            let result = save.flush().map(|_| ()).map_err(|e| e.to_string());
            let _ = tx.send((started, stored, result));
        });
    }

    /// Saves every modified chunk and flushes the save to disk. Call on exit. Waits for a
    /// running background flush first. Fails (loudly) if anything could not be written; the
    /// chunks that failed stay marked modified.
    pub fn shutdown(&mut self, world: &mut VoxelWorld) -> Result<(), StreamError> {
        let started = Instant::now();
        while self.flush_running {
            if let Ok((s, chunks, result)) = self.flush_rx.recv_timeout(Duration::from_secs(60)) {
                self.flush_running = false;
                if let Err(e) = result {
                    tracing::error!(error = %e, "background flush failed");
                }
                let _ = (s, chunks);
            } else {
                break;
            }
        }
        let total = world.modified_count();
        let (stored, failed, first) = self.store_modified(world);
        let flushed = self.save.flush();
        let mut status = SaveStatus {
            finished: Instant::now(),
            chunks: stored,
            duration: started.elapsed(),
            error: None,
        };
        let outcome = match (first, flushed) {
            (Some(first), _) => Err(StreamError::Save {
                failed,
                total,
                first,
            }),
            (None, Err(e)) => Err(StreamError::Flush(e)),
            (None, Ok(_)) => Ok(()),
        };
        if let Err(e) = &outcome {
            tracing::error!(error = %e, "shutdown save failed");
            status.error = Some(e.to_string());
        } else {
            tracing::info!(
                chunks = stored,
                ms = status.duration.as_secs_f64() * 1000.0,
                "world saved"
            );
        }
        self.stats.last_save = Some(status);
        outcome
    }

    /// Seconds since the streamer was created.
    pub fn uptime_s(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }
}

#[cfg(test)]
mod priority_tests;
