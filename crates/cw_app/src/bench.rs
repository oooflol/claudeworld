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

/// Frame times above this count as a visible hitch (30 fps), in milliseconds.
pub const HITCH_MS: f64 = 33.0;
/// Ticks slower than this are logged one by one with their subsystem breakdown (milliseconds).
pub const SLOW_TICK_MS: f64 = 25.0;

/// Nearest-rank percentile `q` (0 to 1) of an ascending-sorted slice; 0 when empty.
pub fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = ((sorted.len() as f64) * q).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

/// Distribution of the frame times of a window (all in milliseconds except the count).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameSummary {
    /// Number of frames.
    pub n: usize,
    /// Mean frame time.
    pub mean: f64,
    /// Median.
    pub p50: f64,
    /// 95th percentile.
    pub p95: f64,
    /// 99th percentile.
    pub p99: f64,
    /// Slowest frame.
    pub max: f64,
    /// Frame-to-frame jitter: the median of `|t[i] - t[i-1]|` over consecutive frames.
    pub jitter: f64,
    /// Frames slower than [`HITCH_MS`].
    pub over_hitch: usize,
}

/// Summarises frame times in presentation order (the order matters for the jitter).
pub fn summarize_frames(frame_ms: &[f64]) -> Option<FrameSummary> {
    if frame_ms.is_empty() {
        return None;
    }
    let mut sorted = frame_ms.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mut diffs: Vec<f64> = frame_ms.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
    diffs.sort_by(f64::total_cmp);
    Some(FrameSummary {
        n: frame_ms.len(),
        mean: frame_ms.iter().sum::<f64>() / frame_ms.len() as f64,
        p50: percentile(&sorted, 0.5),
        p95: percentile(&sorted, 0.95),
        p99: percentile(&sorted, 0.99),
        max: sorted[sorted.len() - 1],
        jitter: if diffs.is_empty() {
            0.0
        } else {
            // Median of an even count: the mean of the two middle values.
            let m = diffs.len() / 2;
            if diffs.len().is_multiple_of(2) {
                0.5 * (diffs[m - 1] + diffs[m])
            } else {
                diffs[m]
            }
        },
        over_hitch: frame_ms.iter().filter(|&&t| t > HITCH_MS).count(),
    })
}

/// Cost of one simulation tick, in milliseconds.
#[derive(Clone, Debug, Default)]
pub struct TickSample {
    /// Index of the tick.
    pub tick: u64,
    /// Whole tick, including the player and the framework.
    pub total_ms: f64,
    /// Framework overhead outside the subsystems.
    pub overhead_ms: f64,
    /// Time of every subsystem in registration order (see `SimHost::subsystem_names`).
    pub subsystem_ms: Vec<f64>,
}

/// Logs every tick over [`SLOW_TICK_MS`] with its subsystem breakdown (the timeline of spikes).
pub fn log_slow_ticks(names: &[String], samples: &[TickSample]) {
    for s in samples.iter().filter(|s| s.total_ms > SLOW_TICK_MS) {
        let parts: Vec<String> = names
            .iter()
            .zip(&s.subsystem_ms)
            .map(|(n, ms)| format!("{n}={ms:.1}"))
            .collect();
        tracing::info!(
            tick = s.tick,
            total_ms = format!("{:.1}", s.total_ms),
            overhead_ms = format!("{:.1}", s.overhead_ms),
            subsystems = parts.join(" "),
            "slow tick"
        );
    }
}

/// Per-tick costs collected over a window: percentiles per subsystem, and the slow ticks.
#[derive(Debug, Default)]
pub struct TickStats {
    names: Vec<String>,
    total_ms: Vec<f64>,
    overhead_ms: Vec<f64>,
    per_subsystem: Vec<Vec<f64>>,
}

impl TickStats {
    /// Adds the ticks of a frame.
    pub fn record(&mut self, names: &[String], samples: &[TickSample]) {
        if self.names.len() != names.len() {
            self.names = names.to_vec();
            self.per_subsystem.resize(names.len(), Vec::new());
        }
        for s in samples {
            self.total_ms.push(s.total_ms);
            self.overhead_ms.push(s.overhead_ms);
            for (v, &ms) in self.per_subsystem.iter_mut().zip(&s.subsystem_ms) {
                v.push(ms);
            }
        }
    }

    /// `(p50, p95, max)` of the whole tick; zeros when empty.
    pub fn total(&self) -> (f64, f64, f64) {
        Self::quantiles(&self.total_ms)
    }

    /// `name=p50/p95/max ...` for the framework overhead and every subsystem, in milliseconds.
    pub fn breakdown(&self) -> String {
        let fmt = |name: &str, v: &[f64]| {
            let (p50, p95, max) = Self::quantiles(v);
            format!("{name}={p50:.1}/{p95:.1}/{max:.1}")
        };
        let mut parts = vec![fmt("framework", &self.overhead_ms)];
        parts.extend(
            self.names
                .iter()
                .zip(&self.per_subsystem)
                .map(|(n, v)| fmt(n, v)),
        );
        parts.join(" ")
    }

    fn quantiles(v: &[f64]) -> (f64, f64, f64) {
        let mut sorted = v.to_vec();
        sorted.sort_by(f64::total_cmp);
        (
            percentile(&sorted, 0.5),
            percentile(&sorted, 0.95),
            sorted.last().copied().unwrap_or(0.0),
        )
    }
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
    fn frame_summary_of_known_samples() {
        // 31..=130 ms in order: every step is 1 ms, so the jitter is 1; 97 frames are over 33.
        let s: Vec<f64> = (31..=130).map(f64::from).collect();
        let r = summarize_frames(&s).expect("non-empty");
        assert_eq!(
            (r.n, r.p50, r.p95, r.p99, r.max),
            (100, 80.0, 125.0, 129.0, 130.0)
        );
        assert_eq!(r.jitter, 1.0);
        assert_eq!(r.over_hitch, 97);
        // Alternating 10 and 40 ms: jitter 30, p50 is the lower middle (nearest rank).
        let alt: Vec<f64> = (0..10)
            .map(|i| if i % 2 == 0 { 10.0 } else { 40.0 })
            .collect();
        let r = summarize_frames(&alt).expect("non-empty");
        assert_eq!((r.p50, r.jitter, r.over_hitch), (10.0, 30.0, 5));
        // A single frame has no jitter.
        assert_eq!(summarize_frames(&[16.0]).map(|r| r.jitter), Some(0.0));
        assert!(summarize_frames(&[]).is_none());
    }

    #[test]
    fn tick_stats_percentiles_per_subsystem() {
        let names = vec!["a".to_owned(), "b".to_owned()];
        let samples: Vec<TickSample> = (1..=100)
            .map(|i| TickSample {
                tick: i,
                total_ms: f64::from(i as u32),
                overhead_ms: 0.5,
                subsystem_ms: vec![f64::from(i as u32), 2.0],
            })
            .collect();
        let mut t = TickStats::default();
        t.record(&names, &samples);
        assert_eq!(t.total(), (50.0, 95.0, 100.0));
        assert_eq!(
            t.breakdown(),
            "framework=0.5/0.5/0.5 a=50.0/95.0/100.0 b=2.0/2.0/2.0"
        );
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
    /// The frame was rendered without a drawable (window hidden or occluded; headless runs only):
    /// nothing paced it except `fps_cap`, so without a cap its time says nothing about
    /// presentation. Counted in the logs as `offscreen_frames`.
    pub offscreen: bool,
    /// The frame went without the world (a tick was in flight; threaded simulation only).
    pub world_skipped: bool,
    /// Subsystem names in registration order.
    pub names: &'a [String],
    /// The ticks that finished since the previous frame.
    pub ticks: &'a [TickSample],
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
    tick_stats: TickStats,
    /// Frames drawn without a drawable (also in `frame_ms`).
    offscreen_frames: u32,
    /// Frames that went without the world.
    skipped_frames: u32,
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
            tick_stats: TickStats::default(),
            offscreen_frames: 0,
            skipped_frames: 0,
        }
    }
}

impl PerfWindow {
    /// Records one presented frame; logs and restarts the window once it is long enough.
    pub fn record(&mut self, sample: &FrameSample<'_>) {
        let base = *self.base.get_or_insert(sample.counters);
        self.offscreen_frames += u32::from(sample.offscreen);
        self.skipped_frames += u32::from(sample.world_skipped);
        self.frame_ms.push(sample.dt_s * 1000.0);
        for (sum, (_, v)) in self.phases_sum.iter_mut().zip(sample.phases.named()) {
            *sum += v;
        }
        self.sim_ms_sum += sample.sim_ms;
        self.cpu_ms_sum += sample.cpu_ms;
        self.tick_stats.record(sample.names, sample.ticks);
        let wall_s = self.started.elapsed().as_secs_f64();
        if wall_s < PERF_WINDOW_S {
            return;
        }
        let n = self.frame_ms.len().max(1) as f64;
        let frame = summarize_frames(&self.frame_ms);
        let mean = |i: usize| self.phases_sum[i] / n;
        let sim = sample.counters.since(&base);
        let per_tick = |sum: f64| sum / sim.ticks.max(1) as f64;
        let phase_total: f64 = self.phases_sum.iter().sum::<f64>() / n;
        let frame_mean = self.frame_ms.iter().sum::<f64>() / n;
        tracing::info!(
            wall_s = format!("{wall_s:.1}"),
            frames = self.frame_ms.len(),
            offscreen_frames = self.offscreen_frames,
            world_skipped_frames = self.skipped_frames,
            fps = format!("{:.1}", self.frame_ms.len() as f64 / wall_s),
            frame_p50_ms = format!("{:.1}", frame.map_or(0.0, |s| s.p50)),
            frame_p95_ms = format!("{:.1}", frame.map_or(0.0, |s| s.p95)),
            frame_p99_ms = format!("{:.1}", frame.map_or(0.0, |s| s.p99)),
            frame_max_ms = format!("{:.1}", frame.map_or(0.0, |s| s.max)),
            jitter_ms = format!("{:.2}", frame.map_or(0.0, |s| s.jitter)),
            over_33ms = frame.map_or(0, |s| s.over_hitch),
            ticks = sim.ticks,
            tick = sample.counters.tick_index,
            achieved_speed = format!(
                "{:.2}",
                sim.ticks as f64 * cw_core::time::TICK_DT_S / wall_s
            ),
            tick_ms = format!("{:.1}", per_tick(sim.tick_ms_sum)),
            tick_wall_ms = format!("{:.1}", per_tick(sim.tick_wall_ms_sum)),
            tick_p50_p95_max_ms = format!(
                "{:.1}/{:.1}/{:.1}",
                self.tick_stats.total().0,
                self.tick_stats.total().1,
                self.tick_stats.total().2
            ),
            tick_p50_p95_max_by_subsystem = %self.tick_stats.breakdown(),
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
    tick_stats: TickStats,
    offscreen_frames: u32,
    skipped_frames: u32,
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
            tick_stats: TickStats::default(),
            offscreen_frames: 0,
            skipped_frames: 0,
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
        self.offscreen_frames += u32::from(sample.offscreen);
        self.skipped_frames += u32::from(sample.world_skipped);
        self.frame_ms.push(sample.dt_s * 1000.0);
        for (sum, (_, v)) in self.phases_sum.iter_mut().zip(sample.phases.named()) {
            *sum += v;
        }
        self.cpu_ms_sum += sample.cpu_ms;
        self.sim_ms_sum += sample.sim_ms;
        self.tick_stats.record(sample.names, sample.ticks);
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
        let frame = summarize_frames(&self.frame_ms);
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
            offscreen_frames = self.offscreen_frames,
            world_skipped_frames = self.skipped_frames,
            fps = format!("{:.2}", self.frame_ms.len() as f64 / wall_s),
            frame_mean_ms = format!("{frame_mean:.2}"),
            frame_p50_ms = format!("{:.1}", frame.map_or(0.0, |s| s.p50)),
            frame_p95_ms = format!("{:.1}", frame.map_or(0.0, |s| s.p95)),
            frame_p99_ms = format!("{:.1}", frame.map_or(0.0, |s| s.p99)),
            frame_max_ms = format!("{:.1}", frame.map_or(0.0, |s| s.max)),
            jitter_ms = format!("{:.2}", frame.map_or(0.0, |s| s.jitter)),
            over_33ms = frame.map_or(0, |s| s.over_hitch),
            tick_p50_p95_max_ms = format!(
                "{:.1}/{:.1}/{:.1}",
                self.tick_stats.total().0,
                self.tick_stats.total().1,
                self.tick_stats.total().2
            ),
            tick_p50_p95_max_by_subsystem = %self.tick_stats.breakdown(),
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
