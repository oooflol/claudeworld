//! The working edge of a tool head: the head is sliced into layers from each of its six sides,
//! and the side whose first layers are keenest (thin, narrow, thickening smoothly) works.

use super::Part;
use crate::micro_grid::MICRO_DIM;

/// Layers that are the edge itself.
pub(super) const EDGE_LAYERS: usize = 3;
/// Layers over which the taper behind the edge is read.
const PROFILE_LAYERS: usize = 6;
/// Sharpness of something without any edge.
const BLUNT: f32 = 0.15;

/// The leading side of a head.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Edge {
    /// Axis the edge moves along.
    pub axis: usize,
    /// It faces the high end of the axis.
    positive: bool,
    /// Keenness, 0 to 1.
    pub sharpness: f32,
    /// Narrowness, 0 to 1.
    pub pointiness: f32,
    /// How much the head thickens behind the edge: 0 for a plate, 1 for a wedge.
    pub taper: f32,
    /// Largest width of the edge layers, cells.
    pub width: u32,
}

/// The head as bit rows, sliced across each axis: bit `v` of `planes[axis][at][u]` is the cell at
/// `at` along `axis`, `u` along the next axis and `v` along the one after.
pub(super) struct Planes(Vec<[[u32; MICRO_DIM]; MICRO_DIM]>);

impl Planes {
    pub fn new(cells: &[[u8; 3]]) -> Self {
        let mut planes = vec![[[0; MICRO_DIM]; MICRO_DIM]; 3];
        for c in cells {
            let [x, y, z] = c.map(usize::from);
            planes[0][x][y] |= 1 << z;
            planes[1][y][z] |= 1 << x;
            planes[2][z][x] |= 1 << y;
        }
        Self(planes)
    }

    /// Projected areas along x, y and z, cells.
    pub fn projections(&self) -> [u32; 3] {
        [0, 1, 2].map(|axis| {
            (0..MICRO_DIM)
                .map(|u| {
                    let row = self.0[axis].iter().fold(0, |all, plane| all | plane[u]);
                    row.count_ones()
                })
                .sum()
        })
    }

    fn layer(&self, axis: usize, at: usize) -> Layer {
        let mut l = Layer::default();
        for (u, row) in self.0[axis][at].iter().enumerate() {
            l.area += row.count_ones();
            l.masks[0] |= u32::from(*row != 0) << u;
            l.masks[1] |= row;
        }
        l
    }
}

/// One slice of the head.
#[derive(Clone, Copy, Default)]
struct Layer {
    area: u32,
    /// Occupied columns along the two axes across.
    masks: [u32; 2],
}

impl Layer {
    fn extent(&self, side: usize) -> u32 {
        self.masks[side].count_ones()
    }

    /// Mean thickness along `side`, cells.
    fn thickness(&self, side: usize) -> f32 {
        self.area as f32 / self.extent(1 - side).max(1) as f32
    }
}

impl Edge {
    /// The better of cutting and piercing.
    pub fn focus(&self) -> f32 {
        self.sharpness.max(self.pointiness)
    }

    /// Layer of a cell of `head`, counted from the edge.
    pub fn depth_of(&self, head: &Part, c: &[u8; 3]) -> usize {
        depth(head, self.axis, self.positive, c)
    }
}

fn depth(head: &Part, axis: usize, positive: bool, c: &[u8; 3]) -> usize {
    usize::from(if positive {
        head.hi[axis] - c[axis]
    } else {
        c[axis] - head.lo[axis]
    })
}

/// The keenest side of `head` that the handle does not lead out of (the first among equals, in
/// the order -x, +x, -y, ...).
pub(super) fn best_edge(head: &Part, planes: &Planes, handle: Option<&Part>) -> Edge {
    let blocked = |axis: usize, positive: bool| {
        handle.is_some_and(|h| {
            let beyond = h.cells.iter().filter(|c| {
                if positive {
                    c[axis] > head.hi[axis]
                } else {
                    c[axis] < head.lo[axis]
                }
            });
            2 * beyond.count() > h.cells.len()
        })
    };
    let mut best = measure(head, planes, 0, false);
    let mut best_score = f32::NEG_INFINITY;
    for axis in 0..3 {
        for positive in [false, true] {
            if blocked(axis, positive) {
                continue;
            }
            let e = measure(head, planes, axis, positive);
            let score = e.sharpness + e.pointiness;
            if score > best_score {
                (best, best_score) = (e, score);
            }
        }
    }
    best
}

fn measure(head: &Part, planes: &Planes, axis: usize, positive: bool) -> Edge {
    let (lo, hi) = (usize::from(head.lo[axis]), usize::from(head.hi[axis]));
    let mut layers = [Layer::default(); PROFILE_LAYERS];
    let mut filled = 0;
    for (k, l) in layers.iter_mut().enumerate().take(hi - lo + 1) {
        *l = planes.layer(axis, if positive { hi - k } else { lo + k });
        // Up to the first gap; the leading layer is never empty.
        if l.area == 0 {
            break;
        }
        filled = k + 1;
    }
    let profile = &layers[..filled];
    let front = &profile[..profile.len().min(EDGE_LAYERS)];
    let mean = |f: &dyn Fn(&Layer) -> f32| front.iter().map(f).sum::<f32>() / front.len() as f32;
    // The edge is thin across one axis and runs along the other.
    let thin = usize::from(mean(&|l| l.thickness(1)) < mean(&|l| l.thickness(0)));
    let thickness = |l: &Layer| l.thickness(thin);
    let first = thickness(&profile[0]);
    let keen = first.powf(-1.5);
    // A bevel may gain a cell per layer; anything steeper is a step behind a burr.
    let behind = profile.iter().enumerate().skip(1).take(EDGE_LAYERS);
    let wedge = behind
        .clone()
        .map(|(k, l)| ((k + 1) as f32 / thickness(l)).min(1.0))
        .sum::<f32>()
        / behind.count().max(1) as f32;
    let gain = |f: &dyn Fn(&Layer) -> f32| {
        (profile.iter().map(f).fold(0.0, f32::max) - f(&profile[0])).clamp(0.0, 1.0)
    };
    let taper = gain(&thickness);
    let span = |l: &Layer| l.extent(0).max(l.extent(1)) as f32;
    let narrow = (1.0 - (mean(&span) - 1.0) / 5.0).clamp(0.0, 1.0);
    Edge {
        axis,
        positive,
        sharpness: BLUNT + (1.0 - BLUNT) * keen * wedge * (0.6 + 0.4 * taper),
        pointiness: narrow * (0.6 + 0.4 * gain(&span)),
        taper,
        width: front.iter().map(|l| l.extent(1 - thin)).max().unwrap_or(0),
    }
}
