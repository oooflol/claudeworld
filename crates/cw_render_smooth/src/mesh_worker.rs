//! Background chunk meshing: a pool of threads ([`MeshWorker`]) that mesh [`MeshJob`]s (terrain,
//! water, ground cover and scatter of one chunk, read from a [`MirrorView`]) and send back
//! [`MeshResult`]s.
//!
//! The renderer submits jobs nearest-first from its dirty queue and drains the results once a
//! frame, so meshing never blocks a frame. Workers take jobs in submission order. A job is a pure
//! function of its inputs: run on a worker it gives exactly what [`MeshJob::run`] gives in place.
//! The renderer tags each job with a generation and drops results that are no longer wanted.

use crate::MesherKind;
use crate::chunk_mirror::MirrorView;
use crate::ground_cover::{CoverPoint, collect_cover};
use crate::mesher::{
    CellMask, ChunkMesh, MaterialTable, WaterMesh, mesh_chunk_lod, mesh_chunk_lod_masked,
    mesh_chunk_water_lod,
};
use crate::scatter::{ScatterCanopy, ScatterPoint, collect_scatter};
use cw_core::coords::ChunkPos;
use cw_data::ResolvedScatterRule;
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;

/// Cores left to the main thread and the simulation thread when sizing the pool.
pub const RESERVED_CORES: usize = 2;

/// Threads of a pool on this machine: every core but [`RESERVED_CORES`], at least one.
pub fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .saturating_sub(RESERVED_CORES)
        .max(1)
}

/// What every job meshes with (shared; replaced when the renderer's settings change).
pub struct MeshContext {
    /// Material table of the terrain meshes.
    pub table: Arc<MaterialTable>,
    /// Vertex placement.
    pub kind: MesherKind,
    /// Scatter rules with their materials resolved.
    pub rules: Arc<Vec<ResolvedScatterRule>>,
    /// Tree grid the scatter predicates read.
    pub canopy: Arc<ScatterCanopy>,
}

/// One chunk to mesh.
pub struct MeshJob {
    /// The chunk.
    pub pos: ChunkPos,
    /// Generation the renderer tagged the job with (returned with the result).
    pub generation: u64,
    /// Level of detail (cells of `2^lod` voxels).
    pub lod: u8,
    /// Collect the ground cover.
    pub cover: bool,
    /// Collect the landscape scatter.
    pub scatter: bool,
    /// A quick coarse mesh standing in until the full one is made (returned with the result).
    pub coarse: bool,
    /// Prop cells read as air (ADR 0009).
    pub mask: Option<CellMask>,
    /// The chunks the job reads.
    pub view: Arc<MirrorView>,
    /// Table, mesher and scatter inputs.
    pub ctx: Arc<MeshContext>,
}

/// What one job produced.
#[derive(Debug, Default)]
pub struct MeshOutput {
    /// Terrain mesh.
    pub terrain: ChunkMesh,
    /// Water surface mesh.
    pub water: WaterMesh,
    /// Ground cover points (empty unless asked for).
    pub cover: Vec<CoverPoint>,
    /// Scatter points (empty unless asked for).
    pub scatter: Vec<ScatterPoint>,
    /// Single-thread time of the terrain and water meshes, ms.
    pub mesh_ms: f32,
    /// Single-thread time of the whole job, ms.
    pub wall_ms: f32,
}

/// A finished job: its identity and what it produced.
#[derive(Debug)]
pub struct MeshResult {
    /// The chunk.
    pub pos: ChunkPos,
    /// The job's generation.
    pub generation: u64,
    /// The job's level of detail.
    pub lod: u8,
    /// Whether the job was a coarse stand-in.
    pub coarse: bool,
    /// Whether the job collected cover and scatter.
    pub cover: bool,
    /// Whether the job collected scatter.
    pub scatter: bool,
    /// The meshes and points (empty if the job panicked).
    pub output: MeshOutput,
}

impl MeshJob {
    /// Meshes the chunk.
    pub fn run(&self) -> MeshOutput {
        let t = Instant::now();
        let (world, ctx, pos, lod) = (&*self.view, &*self.ctx, self.pos, self.lod);
        let table: &MaterialTable = &ctx.table;
        let terrain = match &self.mask {
            Some(m) => mesh_chunk_lod_masked(world, table, pos, ctx.kind, lod, m),
            None => mesh_chunk_lod(world, table, pos, ctx.kind, lod),
        };
        let water = mesh_chunk_water_lod(world, table, pos, lod);
        let mesh_ms = t.elapsed().as_secs_f32() * 1000.0;
        let cover = if self.cover {
            collect_cover(world, table, pos)
        } else {
            Vec::new()
        };
        let scatter = if self.scatter {
            collect_scatter(world, table, &ctx.rules, &ctx.canopy, pos)
        } else {
            Vec::new()
        };
        MeshOutput {
            terrain,
            water,
            cover,
            scatter,
            mesh_ms,
            wall_ms: t.elapsed().as_secs_f32() * 1000.0,
        }
    }

    /// Runs the job and wraps the output (an empty one if meshing panicked: a bug, logged).
    pub fn into_result(self) -> MeshResult {
        let output = catch_unwind(AssertUnwindSafe(|| self.run())).unwrap_or_else(|_| {
            tracing::error!(pos = ?self.pos, lod = self.lod, "chunk meshing panicked");
            MeshOutput::default()
        });
        MeshResult {
            pos: self.pos,
            generation: self.generation,
            lod: self.lod,
            coarse: self.coarse,
            cover: self.cover,
            scatter: self.scatter,
            output,
        }
    }
}

/// What the renderer and the threads share: the queued jobs and the stop flag.
#[derive(Default)]
struct Queue {
    jobs: VecDeque<MeshJob>,
    stop: bool,
}

/// The meshing thread pool (stopped and joined on drop; queued jobs are dropped).
pub struct MeshWorker {
    shared: Arc<(Mutex<Queue>, Condvar)>,
    results: Receiver<MeshResult>,
    threads: Vec<JoinHandle<()>>,
}

impl MeshWorker {
    /// Starts `threads` threads (at least one).
    pub fn spawn(threads: usize) -> std::io::Result<Self> {
        let shared = Arc::new((Mutex::new(Queue::default()), Condvar::new()));
        let (send, results) = channel();
        let mut worker = Self {
            shared,
            results,
            threads: Vec::new(),
        };
        for i in 0..threads.max(1) {
            let (shared, send) = (Arc::clone(&worker.shared), send.clone());
            let thread = std::thread::Builder::new()
                .name(format!("cw mesh {i}"))
                .spawn(move || run(&shared, &send))?;
            worker.threads.push(thread);
        }
        Ok(worker)
    }

    /// Number of threads.
    pub fn threads(&self) -> usize {
        self.threads.len()
    }

    /// Queues `job` behind the jobs queued before it.
    pub fn submit(&self, job: MeshJob) {
        let (lock, wake) = &*self.shared;
        lock.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .jobs
            .push_back(job);
        wake.notify_one();
    }

    /// A finished job, if one is waiting.
    pub fn try_recv(&self) -> Option<MeshResult> {
        self.results.try_recv().ok()
    }

    /// Waits for the next finished job (`None` once every thread is gone).
    pub fn recv(&self) -> Option<MeshResult> {
        self.results.recv().ok()
    }
}

impl Drop for MeshWorker {
    fn drop(&mut self) {
        let (lock, wake) = &*self.shared;
        {
            let mut q = lock.lock().unwrap_or_else(PoisonError::into_inner);
            q.stop = true;
            q.jobs.clear();
        }
        wake.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// A thread: takes the oldest job, meshes it, sends the result; until stopped.
fn run(shared: &(Mutex<Queue>, Condvar), send: &Sender<MeshResult>) {
    let (lock, wake) = shared;
    loop {
        let job = {
            let mut q = lock.lock().unwrap_or_else(PoisonError::into_inner);
            loop {
                if q.stop {
                    return;
                }
                if let Some(job) = q.jobs.pop_front() {
                    break job;
                }
                q = wake.wait(q).unwrap_or_else(PoisonError::into_inner);
            }
        };
        if send.send(job.into_result()).is_err() {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk_mirror::ChunkMirror;
    use cw_core::coords::VoxelPos;
    use cw_data::{MaterialRegistry, ScatterRegistry};
    use cw_voxel::{Voxel, VoxelBounds, VoxelRead, VoxelWorld};
    use std::collections::BTreeMap;

    /// Rolling hills of the first solid, non-cover material over 4 x 2 x 4 chunks.
    fn setup() -> (VoxelWorld, Arc<MeshContext>) {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let table = MaterialTable::from_registry(&reg);
        let rules = ScatterRegistry::load_bundled()
            .expect("scatter")
            .resolve(&reg)
            .expect("resolve");
        let rock = (1..reg.len())
            .find(|&i| table.entry(i).solid && table.cover_kind(i).is_none())
            .expect("a solid");
        let rock = Voxel::from_material(cw_core::ids::MaterialId(rock as u16));
        let mut w = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(128, 64, 128),
        ));
        for x in 0..128 {
            for z in 0..128 {
                let h = 28 + ((x as f32 * 0.11).sin() * 6.0 + (z as f32 * 0.07).cos() * 5.0) as i32;
                w.fill_box(VoxelPos::new(x, 0, z), VoxelPos::new(x + 1, h, z + 1), rock);
            }
        }
        let ctx = Arc::new(MeshContext {
            table: Arc::new(table),
            kind: MesherKind::SurfaceNets,
            rules: Arc::new(rules),
            canopy: Arc::new(ScatterCanopy::default()),
        });
        (w, ctx)
    }

    fn job(pos: ChunkPos, view: &Arc<MirrorView>, ctx: &Arc<MeshContext>, lod: u8) -> MeshJob {
        MeshJob {
            pos,
            generation: u64::from(lod) * 1000 + pos.0.x as u64,
            lod,
            cover: true,
            scatter: true,
            coarse: false,
            mask: None,
            view: Arc::clone(view),
            ctx: Arc::clone(ctx),
        }
    }

    #[test]
    fn threaded_jobs_match_meshing_the_world_in_place() {
        let (w, ctx) = setup();
        let mut mirror = ChunkMirror::new(w.bounds());
        for p in w.chunk_positions_sorted() {
            mirror.set(p, w.slot(p));
        }
        let view = mirror.view();
        let worker = MeshWorker::spawn(3).expect("threads");
        assert_eq!(worker.threads(), 3);
        let positions = w.chunk_positions_sorted();
        for lod in [0, 2] {
            for &p in &positions {
                worker.submit(job(p, &view, &ctx, lod));
            }
        }
        let mut got = BTreeMap::new();
        for _ in 0..positions.len() * 2 {
            let r = worker.recv().expect("result");
            got.insert((r.lod, r.pos), r);
        }
        assert!(worker.try_recv().is_none());
        let mut meshed = 0;
        for ((lod, p), r) in got {
            let table: &MaterialTable = &ctx.table;
            assert_eq!(r.generation, u64::from(lod) * 1000 + p.0.x as u64);
            let want = mesh_chunk_lod(&w, table, p, ctx.kind, lod);
            assert!(r.output.terrain == want, "{p:?} lod {lod}");
            assert!(r.output.water == mesh_chunk_water_lod(&w, table, p, lod));
            assert_eq!(r.output.cover, collect_cover(&w, table, p));
            let scatter = collect_scatter(&w, table, &ctx.rules, &ctx.canopy, p);
            assert_eq!(r.output.scatter.len(), scatter.len());
            meshed += usize::from(!r.output.terrain.is_empty());
        }
        assert!(meshed >= 16, "the hills were meshed ({meshed})");
    }

    #[test]
    fn the_pool_stops_with_jobs_queued() {
        let (w, ctx) = setup();
        let mut mirror = ChunkMirror::new(w.bounds());
        for p in w.chunk_positions_sorted() {
            mirror.set(p, w.slot(p));
        }
        let view = mirror.view();
        let worker = MeshWorker::spawn(2).expect("threads");
        for _ in 0..50 {
            for p in w.chunk_positions_sorted() {
                worker.submit(job(p, &view, &ctx, 0));
            }
        }
        // Dropping joins the threads without running the queue dry.
        drop(worker);
        assert!(view.slot(ChunkPos::new(0, 0, 0)).is_some());
    }
}
