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
    /// Whether all frames have been rendered.
    pub fn done(&self) -> bool {
        self.frames >= GPU_WARMUP_FRAMES + MEASURED_FRAMES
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

/// One parseable line: `gpu_bench frames=N total_p50=.. total_p95=.. primary_p50=.. ...` (ms).
pub fn report_line(samples: &[GpuTimings]) -> String {
    let columns: [(&str, Column); 7] = [
        ("total", |t| t.total_ms),
        ("primary", |t| t.primary_ms),
        ("shadow", |t| t.shadow_ms),
        ("lighting", |t| t.lighting_ms),
        ("taa", |t| t.taa_ms),
        ("atmos", |t| t.atmos_ms),
        ("ao", |t| t.ao_ms),
    ];
    let mut line = format!("gpu_bench frames={}", samples.len());
    for (name, f) in columns {
        let (p50, p95) = p50_p95(samples, f);
        line.push_str(&format!(" {name}_p50_ms={p50:.3} {name}_p95_ms={p95:.3}"));
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles() {
        let v = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(quantile(&v, 0.5), 3.0);
        assert_eq!(quantile(&v, 0.95), 5.0);
        assert_eq!(quantile(&[], 0.5), 0.0);
    }
}
