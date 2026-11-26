//! `--bench-render`: a scripted camera flight and timing statistics.

use cw_core::glam::DVec3;
use std::time::Instant;

/// Frames excluded from the statistics while pipelines and caches warm up.
pub const WARMUP_FRAMES: u32 = 60;
/// Frames measured.
pub const BENCH_FRAMES: u32 = 600;

/// Scripted camera pose for measured frame `frame` (0-based): one lap around the scene centre
/// with the radius, height above ground and look-at point varying so cliffs, the lake, the
/// open sky and the structure all pass through the view.
///
/// `ground_m` returns the terrain height at a world (x, z) position in metres.
pub fn camera_pose(
    frame: u32,
    centre_xz_m: (f64, f64),
    half_extent_m: f64,
    ground_m: impl Fn(f64, f64) -> f64,
) -> (DVec3, f32, f32) {
    let u = f64::from(frame) / f64::from(BENCH_FRAMES);
    let tau = std::f64::consts::TAU;
    let angle = tau * u;
    let radius = half_extent_m * (0.55 + 0.2 * (tau * 2.0 * u).sin());
    let x = centre_xz_m.0 + radius * angle.cos();
    let z = centre_xz_m.1 + radius * angle.sin();
    let height = ground_m(x, z) + 8.0 + 14.0 * (0.5 + 0.5 * (tau * 3.0 * u).sin());
    // Look at a point that drifts around the centre.
    let tx = centre_xz_m.0 + 0.25 * half_extent_m * (tau * 2.0 * u).cos();
    let tz = centre_xz_m.1 + 0.25 * half_extent_m * (tau * 3.0 * u).sin();
    let ty = ground_m(tx, tz);
    let to = DVec3::new(tx - x, ty - height, tz - z);
    let yaw = to.x.atan2(to.z) as f32;
    let horizontal = (to.x * to.x + to.z * to.z).sqrt();
    let pitch = (to.y.atan2(horizontal) as f32).clamp(-0.6, 0.2);
    (
        DVec3::new(x, height, z),
        yaw.to_degrees(),
        pitch.to_degrees(),
    )
}

/// Peak resident set size of this process in bytes.
pub fn peak_rss_bytes() -> u64 {
    // SAFETY: `getrusage` only writes into the zero-initialised struct we pass it.
    #[allow(unsafe_code)]
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut usage) != 0 {
            return 0;
        }
        // macOS reports bytes, Linux kilobytes.
        let max = usage.ru_maxrss as u64;
        if cfg!(target_os = "macos") {
            max
        } else {
            max * 1024
        }
    }
}

/// Number of entries of [`FramePhases::named`].
pub const PHASE_COUNT: usize = 8;

/// CPU time of the phases of one frame, in milliseconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct FramePhases {
    /// Chunk streaming update (queue, insertion, unloading) and window scroll bookkeeping.
    pub stream_ms: f64,
    /// Upload of dirty chunks to the GPU, including scrolling the window.
    pub sync_ms: f64,
    /// Building and tessellating the egui overlay.
    pub egui_ms: f64,
    /// Waiting for the next drawable (the present wait).
    pub acquire_ms: f64,
    /// Recording the frame (renderer and egui passes) into the command encoder.
    pub encode_ms: f64,
    /// Queue submission and present.
    pub submit_ms: f64,
    /// Hydro per-frame work on the main thread (focus, scripted storm, checkpoint write).
    pub hydro_ms: f64,
    /// Binding the hydro grid to the renderer (`set_water_grid` and the water state).
    pub water_grid_ms: f64,
}

impl FramePhases {
    /// The phases as `(label, value)` pairs.
    pub fn named(&self) -> [(&'static str, f64); PHASE_COUNT] {
        [
            ("stream update", self.stream_ms),
            ("upload/sync", self.sync_ms),
            ("egui", self.egui_ms),
            ("present wait (acquire)", self.acquire_ms),
            ("encode", self.encode_ms),
            ("submit+present", self.submit_ms),
            ("hydro frame", self.hydro_ms),
            ("water grid bind", self.water_grid_ms),
        ]
    }
}

/// Collected per-frame timings.
#[derive(Default)]
pub struct BenchStats {
    /// Wall time between frame starts, in ms.
    pub frame_ms: Vec<f64>,
    /// CPU time spent inside the frame function, in ms.
    pub cpu_ms: Vec<f64>,
    /// CPU phase timings per frame.
    pub phases: Vec<FramePhases>,
    /// GPU time per frame in ms (all passes), when timestamp queries exist.
    pub gpu_ms: Vec<f64>,
    /// GPU time of the primary-ray pass in ms.
    pub primary_ms: Vec<f64>,
    /// GPU time of the sun shadow pass in ms.
    pub shadow_ms: Vec<f64>,
    /// GPU time of the lighting pass in ms.
    pub lighting_ms: Vec<f64>,
    /// GPU time of the temporal resolve pass in ms.
    pub taa_ms: Vec<f64>,
    /// GPU time of the smoke passes in ms (0 when no smoke is drawn).
    pub smoke_ms: Vec<f64>,
}

/// Average and 95th percentile.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Summary {
    /// Mean.
    pub avg: f64,
    /// 95th percentile (nearest rank).
    pub p95: f64,
    /// Sample count.
    pub n: usize,
}

/// Summarises samples; `None` if empty.
pub fn summarize(samples: &[f64]) -> Option<Summary> {
    if samples.is_empty() {
        return None;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let rank = ((sorted.len() as f64) * 0.95).ceil() as usize;
    Some(Summary {
        avg: samples.iter().sum::<f64>() / samples.len() as f64,
        p95: sorted[rank.clamp(1, sorted.len()) - 1],
        n: samples.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_of_known_samples() {
        let s: Vec<f64> = (1..=100).map(f64::from).collect();
        let r = summarize(&s).expect("non-empty");
        assert_eq!(r.n, 100);
        assert!((r.avg - 50.5).abs() < 1e-9);
        assert_eq!(r.p95, 95.0);
        assert!(summarize(&[]).is_none());
    }

    #[test]
    fn path_stays_near_the_scene() {
        for frame in (0..BENCH_FRAMES).step_by(7) {
            let (p, _, pitch) = camera_pose(frame, (128.0, 128.0), 128.0, |_, _| 40.0);
            assert!((0.0..=256.0).contains(&p.x) && (0.0..=256.0).contains(&p.z));
            assert!(p.y > 40.0);
            assert!((-35.0..=12.0).contains(&pitch));
        }
    }
}

/// Wall-clock length of one [`PerfWindow`] report (seconds).
pub const PERF_WINDOW_S: f64 = 10.0;

/// Cumulative simulation counters, read from the simulation host once per frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct SimCounters {
    /// Ticks executed through the host.
    pub ticks: u64,
    /// The simulation's next tick index.
    pub tick_index: u64,
    /// Sum of the simulation's own `last_tick_ms` over those ticks.
    pub tick_ms_sum: f64,
    /// Sum of the wall time the main thread spent around each `Sim::tick` call.
    pub tick_wall_ms_sum: f64,
    /// Sum of the simulation's own framework overhead per tick (outside the subsystems).
    pub overhead_ms_sum: f64,
}

impl SimCounters {
    /// The counters accumulated since `earlier`.
    pub fn since(&self, earlier: &Self) -> Self {
        Self {
            ticks: self.ticks - earlier.ticks,
            tick_index: self.tick_index,
            tick_ms_sum: self.tick_ms_sum - earlier.tick_ms_sum,
            tick_wall_ms_sum: self.tick_wall_ms_sum - earlier.tick_wall_ms_sum,
            overhead_ms_sum: self.overhead_ms_sum - earlier.overhead_ms_sum,
        }
    }
}

/// What one presented frame cost, for [`PerfWindow`] and [`PerfSpan`].
#[derive(Clone, Copy, Debug)]
pub struct FrameSample<'a> {
    /// Wall time since the previous frame started (seconds).
    pub dt_s: f64,
    /// CPU time of the whole frame function including the simulation (milliseconds).
    pub cpu_ms: f64,
    /// CPU phases of the frame.
    pub phases: &'a FramePhases,
    /// Main-thread time spent in the simulation this frame (milliseconds).
    pub sim_ms: f64,
    /// Simulation counters after this frame.
    pub counters: SimCounters,
    /// Mean milliseconds per run of every subsystem (`name=ms ...`), for the span log.
    pub subsystems: &'a str,
}

/// Frame and simulation throughput over a wall-clock window, logged at info level every
/// [`PERF_WINDOW_S`] seconds (`perf window`): the numbers the sim-thread benchmarks compare.
#[derive(Debug)]
pub struct PerfWindow {
    started: Instant,
    frame_ms: Vec<f64>,
    phases_sum: [f64; PHASE_COUNT],
    /// Main-thread time spent inside the simulation (ticking or waiting for it), ms.
    sim_ms_sum: f64,
    cpu_ms_sum: f64,
    base: Option<SimCounters>,
}

impl Default for PerfWindow {
    fn default() -> Self {
        Self {
            started: Instant::now(),
            frame_ms: Vec::new(),
            phases_sum: [0.0; PHASE_COUNT],
            sim_ms_sum: 0.0,
            cpu_ms_sum: 0.0,
            base: None,
        }
    }
}

impl PerfWindow {
    /// Records one presented frame; logs and restarts the window once it is long enough.
    pub fn record(&mut self, sample: &FrameSample<'_>) {
        let base = *self.base.get_or_insert(sample.counters);
        self.frame_ms.push(sample.dt_s * 1000.0);
        for (sum, (_, v)) in self.phases_sum.iter_mut().zip(sample.phases.named()) {
            *sum += v;
        }
        self.sim_ms_sum += sample.sim_ms;
        self.cpu_ms_sum += sample.cpu_ms;
        let wall_s = self.started.elapsed().as_secs_f64();
        if wall_s < PERF_WINDOW_S {
            return;
        }
        let n = self.frame_ms.len().max(1) as f64;
        let frame = summarize(&self.frame_ms);
        let mean = |i: usize| self.phases_sum[i] / n;
        let sim = sample.counters.since(&base);
        let per_tick = |sum: f64| sum / sim.ticks.max(1) as f64;
        let phase_total: f64 = self.phases_sum.iter().sum::<f64>() / n;
        let frame_mean = self.frame_ms.iter().sum::<f64>() / n;
        tracing::info!(
            wall_s = format!("{wall_s:.1}"),
            frames = self.frame_ms.len(),
            fps = format!("{:.1}", self.frame_ms.len() as f64 / wall_s),
            frame_p95_ms = format!("{:.1}", frame.map_or(0.0, |s| s.p95)),
            ticks = sim.ticks,
            tick = sample.counters.tick_index,
            achieved_speed = format!(
                "{:.2}",
                sim.ticks as f64 * cw_core::time::TICK_DT_S / wall_s
            ),
            tick_ms = format!("{:.1}", per_tick(sim.tick_ms_sum)),
            tick_wall_ms = format!("{:.1}", per_tick(sim.tick_wall_ms_sum)),
            sim_ms_per_frame = format!("{:.1}", self.sim_ms_sum / n),
            stream_ms = format!("{:.2}", mean(0)),
            sync_ms = format!("{:.2}", mean(1)),
            egui_ms = format!("{:.2}", mean(2)),
            acquire_ms = format!("{:.2}", mean(3)),
            encode_ms = format!("{:.2}", mean(4)),
            submit_ms = format!("{:.2}", mean(5)),
            hydro_ms = format!("{:.2}", mean(6)),
            water_grid_ms = format!("{:.2}", mean(7)),
            // Frame CPU time not in the simulation or the named phases (world edits, demos,
            // picking, world stats, encode setup).
            other_ms = format!(
                "{:.2}",
                self.cpu_ms_sum / n - self.sim_ms_sum / n - phase_total
            ),
            // Wall time between frames not spent in the frame function (event loop, vsync).
            gap_ms = format!("{:.2}", frame_mean - self.cpu_ms_sum / n),
            "perf window"
        );
        *self = Self::default();
    }
}

/// A measured span of the run, from simulation tick `from` to tick `to` (`--set perf_from_tick`,
/// `perf_to_tick`): logs `perf span` once at the end and asks the app to exit.
#[derive(Debug)]
pub struct PerfSpan {
    from_tick: u64,
    to_tick: u64,
    started: Option<(Instant, SimCounters)>,
    frame_ms: Vec<f64>,
    phases_sum: [f64; PHASE_COUNT],
    cpu_ms_sum: f64,
    sim_ms_sum: f64,
}

impl PerfSpan {
    /// A span over simulation ticks `from_tick..to_tick`.
    pub fn new(from_tick: u64, to_tick: u64) -> Self {
        Self {
            from_tick,
            to_tick,
            started: None,
            frame_ms: Vec::new(),
            phases_sum: [0.0; PHASE_COUNT],
            cpu_ms_sum: 0.0,
            sim_ms_sum: 0.0,
        }
    }

    /// Records a presented frame. Returns `true` once the span is over (it has been logged).
    pub fn record(&mut self, sample: &FrameSample<'_>) -> bool {
        let tick = sample.counters.tick_index;
        if self.started.is_none() {
            if tick < self.from_tick {
                return false;
            }
            self.started = Some((Instant::now(), sample.counters));
            return false;
        }
        self.frame_ms.push(sample.dt_s * 1000.0);
        for (sum, (_, v)) in self.phases_sum.iter_mut().zip(sample.phases.named()) {
            *sum += v;
        }
        self.cpu_ms_sum += sample.cpu_ms;
        self.sim_ms_sum += sample.sim_ms;
        if tick < self.to_tick {
            return false;
        }
        self.log(sample);
        true
    }

    fn log(&self, sample: &FrameSample<'_>) {
        let Some((started, base)) = self.started.as_ref() else {
            return;
        };
        let wall_s = started.elapsed().as_secs_f64();
        let sim = sample.counters.since(base);
        let n = self.frame_ms.len().max(1) as f64;
        let frame = summarize(&self.frame_ms);
        let mean = |i: usize| self.phases_sum[i] / n;
        let per_tick = |sum: f64| sum / sim.ticks.max(1) as f64;
        let phase_total: f64 = self.phases_sum.iter().sum::<f64>() / n;
        let frame_mean = self.frame_ms.iter().sum::<f64>() / n;
        tracing::info!(
            wall_s = format!("{wall_s:.2}"),
            ticks = sim.ticks,
            ticks_per_s = format!("{:.2}", sim.ticks as f64 / wall_s),
            achieved_speed = format!(
                "{:.3}",
                sim.ticks as f64 * cw_core::time::TICK_DT_S / wall_s
            ),
            frames = self.frame_ms.len(),
            fps = format!("{:.2}", self.frame_ms.len() as f64 / wall_s),
            frame_mean_ms = format!("{frame_mean:.2}"),
            frame_p95_ms = format!("{:.1}", frame.map_or(0.0, |s| s.p95)),
            tick_ms = format!("{:.2}", per_tick(sim.tick_ms_sum)),
            tick_wall_ms = format!("{:.2}", per_tick(sim.tick_wall_ms_sum)),
            framework_ms = format!("{:.2}", per_tick(sim.overhead_ms_sum)),
            subsystems = %sample.subsystems,
            sim_ms_per_frame = format!("{:.2}", self.sim_ms_sum / n),
            stream_ms = format!("{:.2}", mean(0)),
            sync_ms = format!("{:.2}", mean(1)),
            egui_ms = format!("{:.2}", mean(2)),
            acquire_ms = format!("{:.2}", mean(3)),
            encode_ms = format!("{:.2}", mean(4)),
            submit_ms = format!("{:.2}", mean(5)),
            hydro_ms = format!("{:.2}", mean(6)),
            water_grid_ms = format!("{:.2}", mean(7)),
            other_ms = format!(
                "{:.2}",
                self.cpu_ms_sum / n - self.sim_ms_sum / n - phase_total
            ),
            gap_ms = format!("{:.2}", frame_mean - self.cpu_ms_sum / n),
            "perf span"
        );
    }
}
