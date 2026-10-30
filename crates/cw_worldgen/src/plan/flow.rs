//! Depression handling and flow routing on the plan grid.
//!
//! [`route`] runs a priority flood (Barnes et al. 2014) from the sink cells (ocean and world
//! border). The flood visits every cell after the neighbour that drains it, so the pop order is a
//! topological order of the drainage forest: receivers always come before donors. Flow
//! directions are then refined to D8 steepest descent on the filled surface, restricted to
//! neighbours earlier in the order, which keeps the forest acyclic.

use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

/// x offsets of the eight neighbours (cardinals at even indices, diagonals at odd).
pub const DI: [i32; 8] = [1, 1, 0, -1, -1, -1, 0, 1];
/// z offsets of the eight neighbours.
pub const DJ: [i32; 8] = [0, 1, 1, 1, 0, -1, -1, -1];

/// Distance to neighbour `k` in units of the cell size.
#[inline]
pub fn step_len(k: usize) -> f32 {
    if k.is_multiple_of(2) {
        1.0
    } else {
        std::f32::consts::SQRT_2
    }
}

/// The drainage forest of a grid.
pub struct Routing {
    /// Cells in flood order: sinks first, every receiver before its donors. Contains every cell
    /// reachable from a sink-adjacent seed.
    pub order: Vec<u32>,
    /// Receiver of each cell; sinks and unreached cells are their own receiver.
    pub receiver: Vec<u32>,
    /// Elevation with depressions filled to their spill level.
    pub filled: Vec<f32>,
}

/// Calls `f` with the index of each in-bounds 8-neighbour of cell `c`, in `DI`/`DJ` order.
#[inline]
pub fn for_each_neighbour(c: usize, w: usize, hgt: usize, mut f: impl FnMut(usize)) {
    let (i, j) = ((c % w) as i32, (c / w) as i32);
    for k in 0..8 {
        let (ni, nj) = (i + DI[k], j + DJ[k]);
        if ni >= 0 && nj >= 0 && (ni as usize) < w && (nj as usize) < hgt {
            f(nj as usize * w + ni as usize);
        }
    }
}

/// Maps an `f32` to a `u32` that sorts like the float (total order, NaN last).
#[inline]
fn sortable(f: f32) -> u32 {
    let b = f.to_bits();
    if b >> 31 == 1 { !b } else { b | 0x8000_0000 }
}

/// Routes flow over `h` (`w x hgt`, x-fastest) towards the `sink` cells.
pub fn route(h: &[f32], w: usize, hgt: usize, sink: &[bool]) -> Routing {
    let n = w * hgt;
    debug_assert_eq!(h.len(), n);
    let mut closed: Vec<bool> = sink.to_vec();
    let mut filled = h.to_vec();
    let mut parent: Vec<u32> = (0..n as u32).collect();
    let mut rank = vec![0u32; n];
    let mut order: Vec<u32> = Vec::with_capacity(n);
    let mut heap: BinaryHeap<Reverse<(u32, u32, u32)>> = BinaryHeap::new();
    let mut queue: VecDeque<u32> = VecDeque::new();
    let mut seq = 0u32;

    // Seeds: sinks bordering at least one non-sink cell.
    for c in 0..n {
        if !sink[c] {
            continue;
        }
        let mut border = false;
        for_each_neighbour(c, w, hgt, |m| border |= !sink[m]);
        if border {
            heap.push(Reverse((sortable(h[c]), seq, c as u32)));
            seq += 1;
        }
    }

    loop {
        let c = if let Some(c) = queue.pop_front() {
            c as usize
        } else if let Some(Reverse((_, _, c))) = heap.pop() {
            c as usize
        } else {
            break;
        };
        order.push(c as u32);
        rank[c] = order.len() as u32;
        let level = filled[c];
        for_each_neighbour(c, w, hgt, |m| {
            if closed[m] {
                return;
            }
            closed[m] = true;
            parent[m] = c as u32;
            if h[m] <= level {
                filled[m] = level;
                queue.push_back(m as u32);
            } else {
                filled[m] = h[m];
                heap.push(Reverse((sortable(h[m]), seq, m as u32)));
                seq += 1;
            }
        });
    }

    // D8 refinement: steepest descent on the filled surface among earlier cells.
    let receiver: Vec<u32> = (0..n)
        .into_par_iter()
        .map(|c| {
            if sink[c] || rank[c] == 0 {
                return c as u32;
            }
            let (i, j) = ((c % w) as i32, (c / w) as i32);
            let p = parent[c] as usize;
            let dp = {
                let (pi, pj) = ((p % w) as i32 - i, (p / w) as i32 - j);
                if pi != 0 && pj != 0 {
                    std::f32::consts::SQRT_2
                } else {
                    1.0
                }
            };
            let mut best = p;
            let mut best_slope = (filled[c] - filled[p]) / dp;
            for k in 0..8 {
                let (ni, nj) = (i + DI[k], j + DJ[k]);
                if ni < 0 || nj < 0 || ni as usize >= w || nj as usize >= hgt {
                    continue;
                }
                let m = nj as usize * w + ni as usize;
                if m != p && (sink[m] || rank[m] != 0) && rank[m] < rank[c] {
                    let s = (filled[c] - filled[m]) / step_len(k);
                    if s > best_slope {
                        best_slope = s;
                        best = m;
                    }
                }
            }
            best as u32
        })
        .collect();

    Routing {
        order,
        receiver,
        filled,
    }
}

/// Sums `weight` over each cell's upstream area (the cell itself included).
pub fn accumulate(routing: &Routing, weight: &[f32]) -> Vec<f32> {
    let mut acc = weight.to_vec();
    for &c in routing.order.iter().rev() {
        let r = routing.receiver[c as usize] as usize;
        if r != c as usize {
            acc[r] += acc[c as usize];
        }
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bowl whose rim leaks on one side: the flood must fill the bowl to the spill level and
    /// route everything to the sink.
    #[test]
    fn fills_depressions_and_orders_receivers_first() {
        let (w, hgt) = (9usize, 9usize);
        let mut h = vec![0.0f32; w * hgt];
        let mut sink = vec![false; w * hgt];
        for j in 0..hgt {
            for i in 0..w {
                let d = ((i as f32 - 4.0).powi(2) + (j as f32 - 4.0).powi(2)).sqrt();
                h[j * w + i] = 10.0 - d.min(3.0) * 2.0 + 1.0 + d * 0.3;
            }
        }
        // Bowl: lower the centre well below the rim.
        h[4 * w + 4] = 0.5;
        for i in 0..w {
            sink[i] = true;
            h[i] = -1.0;
        }
        let r = route(&h, w, hgt, &sink);
        let mut pos = vec![usize::MAX; w * hgt];
        for (k, &c) in r.order.iter().enumerate() {
            pos[c as usize] = k;
        }
        for c in 0..w * hgt {
            let rc = r.receiver[c] as usize;
            if rc != c {
                assert!(pos[rc] < pos[c], "receiver must precede donor");
                assert!(r.filled[rc] <= r.filled[c]);
            }
        }
        assert!(r.filled[4 * w + 4] > h[4 * w + 4], "bowl is filled");
        let acc = accumulate(&r, &vec![1.0; w * hgt]);
        let drained: f32 = (0..w).map(|i| acc[i]).sum();
        assert_eq!(drained, (w * hgt) as f32, "everything reaches the sinks");
    }
}
