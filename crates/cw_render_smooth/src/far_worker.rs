//! The far clipmap ([`build_clipmap`]: tile meshes plus the baked ring surface) built on a
//! dedicated thread, so a rebuild never stalls a frame.
//!
//! The renderer posts a [`FarJob`] whenever the camera moved far enough; the job slot holds one
//! job and a newer one replaces a queued one (latest wins). The thread builds it (the build itself
//! is rayon-parallel) and sends the [`FarClipmap`] back; the renderer polls with
//! [`FarWorker::try_recv`] once a frame. The build is a pure function of the job, so the result
//! is bit-identical to building it in place.

use crate::far_mesh::{FarClipmap, build_clipmap};
use crate::far_relief::SurfaceSampler;
use cw_render::FarTerrainData;
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;

/// One clipmap build: the plan data and the (snapped) clipmap centre.
#[derive(Clone, Debug)]
pub struct FarJob {
    /// Centre of the rings in world metres `(x, z)` (see [`crate::far_mesh::clipmap_centre`]).
    pub centre_m: (f32, f32),
    /// The plan height field.
    pub data: Arc<FarTerrainData>,
    /// The generator surface ring 0 follows (see [`crate::far_relief`]), if any.
    pub surface: Option<Arc<dyn SurfaceSampler>>,
}

impl FarJob {
    /// Builds the clipmap of this job.
    pub fn build(&self) -> FarClipmap {
        build_clipmap(&self.data, self.centre_m, self.surface.as_deref())
    }
}

/// What the renderer and the thread share: the queued job and the stop flag.
#[derive(Default)]
struct Slot {
    job: Option<FarJob>,
    stop: bool,
}

/// The clipmap build thread (stopped and joined on drop).
pub struct FarWorker {
    slot: Arc<(Mutex<Slot>, Condvar)>,
    results: Receiver<FarClipmap>,
    thread: Option<JoinHandle<()>>,
}

impl FarWorker {
    /// Starts the thread.
    pub fn spawn() -> std::io::Result<Self> {
        let slot = Arc::new((Mutex::new(Slot::default()), Condvar::new()));
        let (send, results) = channel();
        let shared = Arc::clone(&slot);
        let thread = std::thread::Builder::new()
            .name("cw far clipmap".to_owned())
            .spawn(move || run(&shared, &send))?;
        Ok(Self {
            slot,
            results,
            thread: Some(thread),
        })
    }

    /// Queues `job`, replacing a queued one that has not started yet.
    pub fn request(&self, job: FarJob) {
        let (lock, wake) = &*self.slot;
        lock.lock().unwrap_or_else(PoisonError::into_inner).job = Some(job);
        wake.notify_one();
    }

    /// The newest finished clipmap, if one arrived since the last call (older ones are dropped).
    pub fn try_recv(&self) -> FarPoll {
        let mut latest = None;
        loop {
            match self.results.try_recv() {
                Ok(map) => latest = Some(map),
                Err(TryRecvError::Empty) => return latest.map_or(FarPoll::Pending, FarPoll::Ready),
                Err(TryRecvError::Disconnected) => {
                    return latest.map_or(FarPoll::Gone, FarPoll::Ready);
                }
            }
        }
    }
}

/// What [`FarWorker::try_recv`] found.
#[derive(Debug)]
pub enum FarPoll {
    /// Nothing new (a build may be running).
    Pending,
    /// A finished clipmap.
    Ready(FarClipmap),
    /// The thread is gone (it panicked).
    Gone,
}

impl Drop for FarWorker {
    fn drop(&mut self) {
        let (lock, wake) = &*self.slot;
        lock.lock().unwrap_or_else(PoisonError::into_inner).stop = true;
        wake.notify_one();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The thread: waits for a job, builds it, sends the result; until stopped.
fn run(slot: &(Mutex<Slot>, Condvar), send: &Sender<FarClipmap>) {
    let (lock, wake) = slot;
    loop {
        let job = {
            let mut s = lock.lock().unwrap_or_else(PoisonError::into_inner);
            loop {
                if s.stop {
                    return;
                }
                if let Some(job) = s.job.take() {
                    break job;
                }
                s = wake.wait(s).unwrap_or_else(PoisonError::into_inner);
            }
        };
        let started = std::time::Instant::now();
        let map = job.build();
        tracing::debug!(
            ms = started.elapsed().as_secs_f64() * 1000.0,
            "far clipmap built"
        );
        if send.send(map).is_err() {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// A 2048 m world of 4 m cells with hills, a lake and two materials.
    fn data() -> Arc<FarTerrainData> {
        let (w, h) = (512usize, 512usize);
        let height = |k: usize| {
            let (x, z) = ((k % w) as f32, (k / w) as f32);
            30.0 + 8.0 * (x * 0.03).sin() + 6.0 * (z * 0.05).cos()
        };
        Arc::new(FarTerrainData {
            cells: (w, h),
            cell_m: 4.0,
            height_m: (0..w * h).map(height).collect(),
            water_level_m: (0..w * h)
                .map(|k| if height(k) < 26.0 { 26.0 } else { f32::NAN })
                .collect(),
            surface_material: (0..w * h)
                .map(|k| if k % w < 256 { 3 } else { 7 })
                .collect(),
            ground_material: Vec::new(),
            water_material: 1,
            canopy_height_m: Vec::new(),
        })
    }

    fn wait(worker: &FarWorker) -> FarClipmap {
        let until = Instant::now() + Duration::from_secs(60);
        loop {
            if let FarPoll::Ready(map) = worker.try_recv() {
                return map;
            }
            assert!(Instant::now() < until, "the far clipmap never arrived");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    fn same(a: &FarClipmap, b: &FarClipmap) -> bool {
        a.centre_m == b.centre_m
            && a.tiles.len() == b.tiles.len()
            && a.tiles.iter().zip(&b.tiles).all(|(s, t)| {
                s.ring == t.ring
                    && s.terrain == t.terrain
                    && bytemuck::cast_slice::<_, u8>(&s.water.vertices)
                        == bytemuck::cast_slice::<_, u8>(&t.water.vertices)
                    && s.water.indices == t.water.indices
                    && s.horizon == t.horizon
                    && s.min == t.min
                    && s.max == t.max
            })
            && a.surface.rings.len() == b.surface.rings.len()
            && a.surface.rings.iter().zip(&b.surface.rings).all(|(s, t)| {
                s.origin_m == t.origin_m
                    && s.size_m == t.size_m
                    && s.normal == t.normal
                    && s.material == t.material
            })
    }

    #[test]
    fn the_threaded_build_is_bit_identical_to_the_sync_one() {
        let data = data();
        let worker = FarWorker::spawn().expect("thread");
        for centre_m in [(1024.0, 1024.0), (480.0, 1600.0)] {
            let job = FarJob {
                centre_m,
                data: Arc::clone(&data),
                surface: None,
            };
            worker.request(job.clone());
            let threaded = wait(&worker);
            assert!(!threaded.tiles.is_empty() && !threaded.surface.rings.is_empty());
            assert!(same(&threaded, &job.build()), "centre {centre_m:?}");
        }
    }

    #[test]
    fn a_newer_request_replaces_a_queued_one() {
        let data = data();
        let worker = FarWorker::spawn().expect("thread");
        for i in 0..6 {
            worker.request(FarJob {
                centre_m: (512.0 + 32.0 * i as f32, 1024.0),
                data: Arc::clone(&data),
                surface: None,
            });
        }
        // Whatever ran first, the last request is built last and its result is the newest.
        let until = Instant::now() + Duration::from_secs(60);
        let mut last = None;
        while last
            .as_ref()
            .is_none_or(|m: &FarClipmap| m.centre_m.0 != 672.0)
        {
            assert!(Instant::now() < until, "the newest clipmap never arrived");
            if let FarPoll::Ready(map) = worker.try_recv() {
                last = Some(map);
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        drop(worker);
    }
}
