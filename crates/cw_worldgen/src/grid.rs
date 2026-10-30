//! A dense 2D grid with bilinear and bicubic sampling.
//!
//! Cell `(i, j)` is stored at `j * w + i` (x-fastest, `j` runs along world z). Sampling
//! coordinates are continuous *cell coordinates* where integer values are cell centres.

/// A row-major 2D array.
#[derive(Clone, Debug, PartialEq)]
pub struct Grid<T> {
    /// Width in cells (x).
    pub w: usize,
    /// Height in cells (z).
    pub h: usize,
    /// Cell values, x-fastest.
    pub data: Vec<T>,
}

impl<T: Copy> Grid<T> {
    /// A grid filled with `fill`.
    pub fn new(w: usize, h: usize, fill: T) -> Self {
        Self {
            w,
            h,
            data: vec![fill; w * h],
        }
    }

    /// Wraps existing data; `data.len()` must equal `w * h`.
    pub fn from_vec(w: usize, h: usize, data: Vec<T>) -> Self {
        debug_assert_eq!(data.len(), w * h);
        Self { w, h, data }
    }

    /// Linear index of `(i, j)`.
    #[inline]
    pub fn idx(&self, i: usize, j: usize) -> usize {
        j * self.w + i
    }

    /// Value at `(i, j)`; coordinates must be in range.
    #[inline]
    pub fn at(&self, i: usize, j: usize) -> T {
        self.data[j * self.w + i]
    }

    /// Value at signed coordinates, clamped to the grid edge.
    #[inline]
    pub fn at_clamped(&self, i: i64, j: i64) -> T {
        let i = i.clamp(0, self.w as i64 - 1) as usize;
        let j = j.clamp(0, self.h as i64 - 1) as usize;
        self.data[j * self.w + i]
    }
}

impl Grid<f32> {
    /// Bilinear sample at cell coordinates (clamped at the edges).
    pub fn bilinear(&self, fx: f32, fz: f32) -> f32 {
        let x0 = fx.floor();
        let z0 = fz.floor();
        let (tx, tz) = (fx - x0, fz - z0);
        let (i, j) = (x0 as i64, z0 as i64);
        let a = self.at_clamped(i, j);
        let b = self.at_clamped(i + 1, j);
        let c = self.at_clamped(i, j + 1);
        let d = self.at_clamped(i + 1, j + 1);
        let top = a + (b - a) * tx;
        let bottom = c + (d - c) * tx;
        top + (bottom - top) * tz
    }

    /// Catmull-Rom bicubic sample at cell coordinates (clamped at the edges). Interpolates the
    /// cell values exactly and is C1 continuous.
    pub fn bicubic(&self, fx: f32, fz: f32) -> f32 {
        let x0 = fx.floor();
        let z0 = fz.floor();
        let (tx, tz) = (fx - x0, fz - z0);
        let (i, j) = (x0 as i64, z0 as i64);
        let wx = catmull_weights(tx);
        let wz = catmull_weights(tz);
        let mut sum = 0.0;
        for (dz, wzv) in wz.iter().enumerate() {
            let jj = j + dz as i64 - 1;
            let mut row = 0.0;
            for (dx, wxv) in wx.iter().enumerate() {
                row += wxv * self.at_clamped(i + dx as i64 - 1, jj);
            }
            sum += wzv * row;
        }
        sum
    }
}

/// Catmull-Rom weights for the four taps around a fractional position `t` in `[0, 1)`.
#[inline]
fn catmull_weights(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        0.5 * (-t3 + 2.0 * t2 - t),
        0.5 * (3.0 * t3 - 5.0 * t2 + 2.0),
        0.5 * (-3.0 * t3 + 4.0 * t2 + t),
        0.5 * (t3 - t2),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp() -> Grid<f32> {
        let mut g = Grid::new(8, 8, 0.0);
        for j in 0..8 {
            for i in 0..8 {
                g.data[j * 8 + i] = 2.0 * i as f32 + 3.0 * j as f32;
            }
        }
        g
    }

    #[test]
    fn samplers_interpolate_nodes_and_reproduce_linear_functions() {
        let g = ramp();
        for (fx, fz) in [(2.0, 3.0), (2.5, 3.25), (4.9, 1.1)] {
            let want = 2.0 * fx + 3.0 * fz;
            assert!((g.bilinear(fx, fz) - want).abs() < 1e-4);
            assert!((g.bicubic(fx, fz) - want).abs() < 1e-4);
        }
        assert_eq!(g.bicubic(3.0, 2.0), g.at(3, 2));
    }

    #[test]
    fn clamps_at_edges() {
        let g = ramp();
        assert_eq!(g.bilinear(-5.0, -5.0), 0.0);
        assert_eq!(g.at_clamped(100, 100), g.at(7, 7));
    }
}
