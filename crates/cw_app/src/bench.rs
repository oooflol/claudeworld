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
}

impl FramePhases {
    /// The phases as `(label, value)` pairs.
    pub fn named(&self) -> [(&'static str, f64); 6] {
        [
            ("stream update", self.stream_ms),
            ("upload/sync", self.sync_ms),
            ("egui", self.egui_ms),
            ("present wait (acquire)", self.acquire_ms),
            ("encode", self.encode_ms),
            ("submit+present", self.submit_ms),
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

/// Frame and simulation throughput over a wall-clock window, logged at info level every
/// [`PERF_WINDOW_S`] seconds (`perf window`): the numbers the sim-thread benchmarks compare.
#[derive(Debug)]
pub struct PerfWindow {
    started: Instant,
    frame_ms: Vec<f64>,
    phases_sum: [f64; 6],
    /// Main-thread time spent inside the simulation (ticking or waiting for it), ms.
    sim_ms_sum: f64,
    ticks: u64,
}

impl Default for PerfWindow {
    fn default() -> Self {
        Self {
            started: Instant::now(),
            frame_ms: Vec::new(),
            phases_sum: [0.0; 6],
            sim_ms_sum: 0.0,
            ticks: 0,
        }
    }
}

impl PerfWindow {
    /// Records one presented frame; logs and restarts the window once it is long enough.
    /// `tick_index` is the simulation's next tick (for the log only).
    pub fn record(
        &mut self,
        dt_s: f64,
        phases: &FramePhases,
        sim_ms: f64,
        ticks: u32,
        tick_index: u64,
    ) {
        self.frame_ms.push(dt_s * 1000.0);
        for (sum, (_, v)) in self.phases_sum.iter_mut().zip(phases.named()) {
            *sum += v;
        }
        self.sim_ms_sum += sim_ms;
        self.ticks += u64::from(ticks);
        let wall_s = self.started.elapsed().as_secs_f64();
        if wall_s < PERF_WINDOW_S {
            return;
        }
        let n = self.frame_ms.len().max(1) as f64;
        let frame = summarize(&self.frame_ms);
        let mean = |i: usize| self.phases_sum[i] / n;
        tracing::info!(
            wall_s = format!("{wall_s:.1}"),
            frames = self.frame_ms.len(),
            fps = format!("{:.1}", self.frame_ms.len() as f64 / wall_s),
            frame_p95_ms = format!("{:.1}", frame.map_or(0.0, |s| s.p95)),
            ticks = self.ticks,
            tick = tick_index,
            achieved_speed = format!(
                "{:.2}",
                self.ticks as f64 * cw_core::time::TICK_DT_S / wall_s
            ),
            sim_ms_per_frame = format!("{:.1}", self.sim_ms_sum / n),
            stream_ms = format!("{:.2}", mean(0)),
            sync_ms = format!("{:.2}", mean(1)),
            egui_ms = format!("{:.2}", mean(2)),
            acquire_ms = format!("{:.2}", mean(3)),
            encode_ms = format!("{:.2}", mean(4)),
            submit_ms = format!("{:.2}", mean(5)),
            "perf window"
        );
        *self = Self::default();
    }
}
