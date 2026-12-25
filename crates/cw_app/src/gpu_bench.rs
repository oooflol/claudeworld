//! `--bench-gpu-headless`: GPU pass timings of the settled view, rendered offscreen.

use cw_render::GpuTimings;

/// Frames rendered (and discarded) after the view has settled, before measuring.
pub const GPU_WARMUP_FRAMES: u32 = 20;
/// Frames measured.
pub const MEASURED_FRAMES: u32 = 120;

/// Progress of a headless GPU benchmark.
#[derive(Debug, Default)]
pub struct GpuBench {
    /// The view has settled (streaming and uploads are done).
    pub settled: bool,
    /// Frames rendered since the view settled.
    pub frames: u32,
}

impl GpuBench {
    /// Whether this frame completed the measurement. True on exactly one frame: the app may render
    /// another frame before it exits, which must not report a second (one-sample) result.
    pub fn done(&self) -> bool {
        self.frames == GPU_WARMUP_FRAMES + MEASURED_FRAMES
    }
}

/// The `q` quantile (0..=1) of `values` (nearest rank, `values` sorted ascending).
fn quantile(values: &[f32], q: f32) -> f32 {
    let Some(last) = values.len().checked_sub(1) else {
        return 0.0;
    };
    values[((last as f32 * q).round() as usize).min(last)]
}

/// Picks one timing column.
type Column = fn(&GpuTimings) -> f32;

/// Median and 95th percentile of one timing column.
fn p50_p95(samples: &[GpuTimings], f: Column) -> (f32, f32) {
    let mut v: Vec<f32> = samples.iter().map(f).collect();
    v.sort_by(f32::total_cmp);
    (quantile(&v, 0.5), quantile(&v, 0.95))
}

/// `--set` key: 1 also prints one `gpu_bench_sample` line per measured frame.
pub const DUMP_KEY: &str = "gpu_bench_dump";

/// One parseable line: `gpu_bench frames=N total_p50=.. total_p95=.. primary_p50=.. ...` (ms).
pub fn report_line(samples: &[GpuTimings]) -> String {
    let columns: [(&str, Column); 12] = [
        ("total", |t| t.total_ms),
        ("primary", |t| t.primary_ms),
        ("shadow", |t| t.shadow_ms),
        ("lighting", |t| t.lighting_ms),
        ("taa", |t| t.taa_ms),
        ("atmos", |t| t.atmos_ms),
        ("ao", |t| t.ao_ms),
        ("cloud", |t| t.cloud_ms),
        ("water", |t| t.water_ms),
        ("ambient", |t| t.ambient_ms),
        ("precip", |t| t.precip_ms),
        ("gap", |t| t.gap_ms),
    ];
    let mut line = format!("gpu_bench frames={}", samples.len());
    for (name, f) in columns {
        let (p50, p95) = p50_p95(samples, f);
        line.push_str(&format!(" {name}_p50_ms={p50:.3} {name}_p95_ms={p95:.3}"));
    }
    line
}

/// Per-frame lines `gpu_bench_sample i=.. total=.. primary=.. ...` (ms), one per sample.
pub fn sample_lines(samples: &[GpuTimings]) -> impl Iterator<Item = String> + '_ {
    samples.iter().enumerate().map(|(i, t)| {
        format!(
            "gpu_bench_sample i={i} total={:.2} primary={:.2} shadow={:.2} lighting={:.2} \
             taa={:.2} atmos={:.2} ao={:.2} cloud={:.2} water={:.2} ambient={:.2} precip={:.2} gap={:.2}",
            t.total_ms,
            t.primary_ms,
            t.shadow_ms,
            t.lighting_ms,
            t.taa_ms,
            t.atmos_ms,
            t.ao_ms,
            t.cloud_ms,
            t.water_ms,
            t.ambient_ms,
            t.precip_ms,
            t.gap_ms
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_once() {
        let mut b = GpuBench::default();
        let done = (0..GPU_WARMUP_FRAMES + MEASURED_FRAMES + 5)
            .filter(|_| {
                b.frames += 1;
                b.done()
            })
            .count();
        assert_eq!(done, 1);
    }

    #[test]
    fn quantiles() {
        let v = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(quantile(&v, 0.5), 3.0);
        assert_eq!(quantile(&v, 0.95), 5.0);
        assert_eq!(quantile(&[], 0.5), 0.0);
    }
}
