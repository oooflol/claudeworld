//! Frame timing statistics.

/// Smoothing factor for the exponential moving average of the frame time.
const SMOOTHING: f64 = 0.05;

/// Exponentially smoothed frame time.
#[derive(Debug, Default)]
pub struct FrameStats {
    smoothed_dt_s: f64,
}

impl FrameStats {
    /// Records the duration of the last frame in seconds.
    pub fn record(&mut self, dt_s: f64) {
        self.smoothed_dt_s = if self.smoothed_dt_s == 0.0 {
            dt_s
        } else {
            self.smoothed_dt_s + SMOOTHING * (dt_s - self.smoothed_dt_s)
        };
    }

    /// Smoothed frame time in milliseconds.
    pub fn frame_ms(&self) -> f64 {
        self.smoothed_dt_s * 1000.0
    }

    /// Smoothed frames per second.
    pub fn fps(&self) -> f64 {
        if self.smoothed_dt_s > 0.0 {
            1.0 / self.smoothed_dt_s
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converges_to_steady_rate() {
        let mut s = FrameStats::default();
        for _ in 0..500 {
            s.record(1.0 / 60.0);
        }
        assert!((s.fps() - 60.0).abs() < 0.01);
        assert!((s.frame_ms() - 16.6667).abs() < 0.01);
    }
}
