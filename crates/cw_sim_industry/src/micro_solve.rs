//! Linear solvers of the compiler: Jacobi-preconditioned conjugate gradient for the nodal
//! (Laplacian) system on the 7-point stencil of the micro grid, and Gaussian elimination for
//! the small dense thermal network. Both run in a fixed order on one thread, so their results
//! are bit-reproducible.

use crate::error::CompileError;
use crate::micro_grid::{MICRO_CELLS, MICRO_DIM};

/// Relative residual `|r| / |b|` at which the conjugate gradient stops.
const CG_RELATIVE_TOLERANCE: f64 = 1.0e-9;
/// Index strides of the +x, +y and +z neighbours.
const STRIDES: [usize; 3] = [1, MICRO_DIM, MICRO_DIM * MICRO_DIM];
/// Zero padding on both ends of the stencil arrays, so every neighbour index is in bounds.
const PAD: usize = MICRO_DIM * MICRO_DIM;

/// The nodal matrix on the grid: unknown cells carry their summed link conductance on the
/// diagonal and `-G` towards unknown neighbours; every other cell is an identity row (its
/// value stays 0). Arrays are padded by [`PAD`] cells on both sides.
pub(crate) struct GridSystem {
    diag: Vec<f64>,
    /// Conductance from cell `i` to `i + stride` when both are unknowns, per axis.
    couple: [Vec<f64>; 3],
    /// Range of unknown cell indices, `lo..hi`.
    lo: usize,
    hi: usize,
}

impl GridSystem {
    /// A system with no unknowns.
    pub(crate) fn new() -> Self {
        let len = MICRO_CELLS + 2 * PAD;
        Self {
            diag: vec![1.0; len],
            couple: std::array::from_fn(|_| vec![0.0; len]),
            lo: usize::MAX,
            hi: 0,
        }
    }

    /// Makes cell `i` an unknown.
    pub(crate) fn set_unknown(&mut self, i: usize) {
        self.diag[PAD + i] = 0.0;
        self.lo = self.lo.min(i);
        self.hi = self.hi.max(i + 1);
    }

    /// Adds the link of conductance `g` between cell `a` and cell `a + STRIDES[axis]`.
    pub(crate) fn add_link(&mut self, a: usize, axis: usize, g: f64, a_free: bool, b_free: bool) {
        let b = a + STRIDES[axis];
        if a_free {
            self.diag[PAD + a] += g;
        }
        if b_free {
            self.diag[PAD + b] += g;
        }
        if a_free && b_free {
            self.couple[axis][PAD + a] = g;
        }
    }

    /// `out = A x` over the unknown range (padded arrays), one pass over all six neighbours.
    fn mul(&self, x: &[f64], out: &mut [f64]) {
        let (a, b) = (PAD + self.lo, PAD + self.hi);
        let n = b - a;
        let [sx, sy, sz] = STRIDES;
        let [cx, cy, cz] = &self.couple;
        let d = &self.diag[a..b];
        let (gx, gxm) = (&cx[a..b], &cx[a - sx..b - sx]);
        let (gy, gym) = (&cy[a..b], &cy[a - sy..b - sy]);
        let (gz, gzm) = (&cz[a..b], &cz[a - sz..b - sz]);
        let xc = &x[a..b];
        let (xxp, xxm) = (&x[a + sx..b + sx], &x[a - sx..b - sx]);
        let (xyp, xym) = (&x[a + sy..b + sy], &x[a - sy..b - sy]);
        let (xzp, xzm) = (&x[a + sz..b + sz], &x[a - sz..b - sz]);
        let o = &mut out[a..b];
        // Equal lengths, stated so the bounds checks fold and the loop vectorises.
        let (d, xc, o) = (&d[..n], &xc[..n], &mut o[..n]);
        let (gx, gxm, gy, gym, gz, gzm) = (
            &gx[..n],
            &gxm[..n],
            &gy[..n],
            &gym[..n],
            &gz[..n],
            &gzm[..n],
        );
        let (xxp, xxm, xyp, xym, xzp, xzm) = (
            &xxp[..n],
            &xxm[..n],
            &xyp[..n],
            &xym[..n],
            &xzp[..n],
            &xzm[..n],
        );
        for k in 0..n {
            o[k] = d[k] * xc[k]
                - (gx[k] * xxp[k] + gxm[k] * xxm[k])
                - (gy[k] * xyp[k] + gym[k] * xym[k])
                - (gz[k] * xzp[k] + gzm[k] * xzm[k]);
        }
    }

    /// Solves `A x = b` from `x = 0` (`b` indexed by cell, zero off the unknowns); returns `x`
    /// by cell and the iterations used.
    pub(crate) fn solve(&self, rhs: &[f64]) -> Result<(Vec<f64>, usize), CompileError> {
        if self.lo >= self.hi {
            return Ok((vec![0.0; MICRO_CELLS], 0));
        }
        let len = MICRO_CELLS + 2 * PAD;
        let (a, e) = (PAD + self.lo, PAD + self.hi);
        let mut r = vec![0.0; len];
        r[PAD..PAD + MICRO_CELLS].copy_from_slice(&rhs[..MICRO_CELLS]);
        let b_norm = dot(&r[a..e], &r[a..e]).sqrt();
        let mut x = vec![0.0; len];
        if b_norm == 0.0 {
            return Ok((vec![0.0; MICRO_CELLS], 0));
        }
        let inv_diag: Vec<f64> = self.diag[a..e].iter().map(|d| 1.0 / d).collect();
        let mut z: Vec<f64> = r[a..e].iter().zip(&inv_diag).map(|(r, m)| r * m).collect();
        let mut p = vec![0.0; len];
        p[a..e].copy_from_slice(&z);
        let mut ap = vec![0.0; len];
        let mut rz = dot(&r[a..e], &z);
        // Exact arithmetic converges in n steps; rounding and contrast need a margin.
        let max_iterations = 4 * (self.hi - self.lo) + 100;
        let mut residual = 1.0;
        for it in 1..=max_iterations {
            self.mul(&p, &mut ap);
            let alpha = rz / dot(&p[a..e], &ap[a..e]);
            let (rr, rz_next) = update(
                alpha,
                &p[a..e],
                &ap[a..e],
                &inv_diag,
                &mut x[a..e],
                &mut r[a..e],
                &mut z,
            );
            residual = rr.sqrt() / b_norm;
            if residual <= CG_RELATIVE_TOLERANCE {
                return Ok((x[PAD..PAD + MICRO_CELLS].to_vec(), it));
            }
            let beta = rz_next / rz;
            rz = rz_next;
            for (pk, zk) in p[a..e].iter_mut().zip(&z) {
                *pk = zk + beta * *pk;
            }
        }
        Err(CompileError::NotConverged {
            iterations: max_iterations,
            residual,
        })
    }
}

/// One fused pass of the CG update: `x += alpha p`, `r -= alpha A p`, `z = r / diag`; returns
/// `(r . r, r . z)`, each summed in four interleaved partial sums (a fixed order).
fn update(
    alpha: f64,
    p: &[f64],
    ap: &[f64],
    inv_diag: &[f64],
    x: &mut [f64],
    r: &mut [f64],
    z: &mut [f64],
) -> (f64, f64) {
    let n = p.len();
    let (ap, inv_diag, x, r, z) = (
        &ap[..n],
        &inv_diag[..n],
        &mut x[..n],
        &mut r[..n],
        &mut z[..n],
    );
    let mut rr = [0.0; 4];
    let mut rz = [0.0; 4];
    let body = n - n % 4;
    for base in (0..body).step_by(4) {
        for j in 0..4 {
            let k = base + j;
            x[k] += alpha * p[k];
            let rk = r[k] - alpha * ap[k];
            r[k] = rk;
            let zk = rk * inv_diag[k];
            z[k] = zk;
            rr[j] += rk * rk;
            rz[j] += rk * zk;
        }
    }
    let (mut rr_tail, mut rz_tail) = (0.0, 0.0);
    for k in body..n {
        x[k] += alpha * p[k];
        let rk = r[k] - alpha * ap[k];
        r[k] = rk;
        let zk = rk * inv_diag[k];
        z[k] = zk;
        rr_tail += rk * rk;
        rz_tail += rk * zk;
    }
    (
        (rr[0] + rr[1]) + (rr[2] + rr[3]) + rr_tail,
        (rz[0] + rz[1]) + (rz[2] + rz[3]) + rz_tail,
    )
}

/// Dot product with four interleaved partial sums (a fixed order, so it is reproducible, but
/// not one long dependency chain).
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = [0.0; 4];
    let (ca, cb) = (a.chunks_exact(4), b.chunks_exact(4));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for k in 0..4 {
            acc[k] += x[k] * y[k];
        }
    }
    let tail: f64 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    (acc[0] + acc[1]) + (acc[2] + acc[3]) + tail
}

/// Solves the dense `n x n` system `a x = b` (row-major `a`) in place by Gaussian elimination
/// with partial pivoting; `b` becomes `x`. A singular pivot leaves that unknown at 0.
pub(crate) fn solve_dense(a: &mut [f64], b: &mut [f64]) {
    let n = b.len();
    for k in 0..n {
        let pivot = (k..n)
            .max_by(|&i, &j| a[i * n + k].abs().total_cmp(&a[j * n + k].abs()))
            .unwrap_or(k);
        if pivot != k {
            for c in 0..n {
                a.swap(k * n + c, pivot * n + c);
            }
            b.swap(k, pivot);
        }
        let d = a[k * n + k];
        if d == 0.0 {
            continue;
        }
        for i in k + 1..n {
            let f = a[i * n + k] / d;
            if f == 0.0 {
                continue;
            }
            for c in k..n {
                a[i * n + c] -= f * a[k * n + c];
            }
            b[i] -= f * b[k];
        }
    }
    for k in (0..n).rev() {
        let mut s = b[k];
        for c in k + 1..n {
            s -= a[k * n + c] * b[c];
        }
        let d = a[k * n + k];
        b[k] = if d == 0.0 { 0.0 } else { s / d };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cg_solves_a_chain_and_dense_solves_a_small_system() {
        // A chain of unit conductances along x between grounded ends (cells 0 and n + 1),
        // unit voltage on the left end: x_i = (n + 1 - i) / (n + 1).
        let n: usize = 5;
        let mut sys = GridSystem::new();
        for i in 1..=n {
            sys.set_unknown(i);
        }
        for i in 0..=n {
            sys.add_link(i, 0, 1.0, (1..=n).contains(&i), (1..=n).contains(&(i + 1)));
        }
        let mut b = vec![0.0; MICRO_CELLS];
        b[1] = 1.0;
        let (x, _) = sys.solve(&b).expect("converges");
        for (i, v) in x.iter().enumerate().take(n + 1).skip(1) {
            let exact = (n + 1 - i) as f64 / (n + 1) as f64;
            assert!((v - exact).abs() < 1e-9, "{i}: {v} vs {exact}");
        }
        let mut m = vec![0.0, 2.0, 1.0, 1.0];
        let mut r = vec![4.0, 3.0];
        solve_dense(&mut m, &mut r);
        assert!((r[0] - 1.0).abs() < 1e-12 && (r[1] - 2.0).abs() < 1e-12);
    }
}
