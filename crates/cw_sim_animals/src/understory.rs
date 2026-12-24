//! Understory cover and browse spots: shrubs, bracken beds and saplings that prey hides in and
//! browsers feed at. The app fills them from whatever places the understory (the renderer's
//! scatter); this crate only sees plain discs, so it never depends on a renderer.
//!
//! The spots are stored in a canonical order (sorted by their values), so the decisions that read
//! them never depend on the order in which they were handed over.

use glam::{DVec2, DVec3};

/// One shrub, fern bed or sapling an animal can hide in or browse at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnderstorySpot {
    /// Centre of its foot (x, z), m.
    pub pos_xz: [f32; 2],
    /// Height of the ground at its foot, m.
    pub y_m: f32,
    /// Radius of its crown or bed, m.
    pub radius_m: f32,
    /// Whether prey hides in it (dense shrubs and fern beds; not a slender sapling).
    pub cover: bool,
    /// Whether browsers feed at it (leafy shrubs and saplings; not ferns or prickly evergreens).
    pub browseable: bool,
}

impl UnderstorySpot {
    /// Centre of the foot (x, z), m.
    pub fn centre(&self) -> DVec2 {
        DVec2::new(f64::from(self.pos_xz[0]), f64::from(self.pos_xz[1]))
    }

    fn key(&self) -> [u32; 5] {
        [
            self.pos_xz[1].to_bits(),
            self.pos_xz[0].to_bits(),
            self.y_m.to_bits(),
            self.radius_m.to_bits(),
            u32::from(self.cover) | u32::from(self.browseable) << 1,
        ]
    }
}

/// Side of a cell of the spot grid, m.
const CELL_M: f64 = 8.0;
/// A spot acts on animals at most this far above or below its foot, m.
pub const VERTICAL_REACH_M: f64 = 3.0;
/// Largest radius a spot may have, m (larger ones are clamped).
pub const MAX_RADIUS_M: f32 = 4.0;

/// The spots, bucketed into a grid: entries sorted by `(row, column, index)`.
#[derive(Clone, Debug, Default)]
pub struct UnderstoryIndex {
    spots: Vec<UnderstorySpot>,
    items: Vec<(i32, i32, u32)>,
    max_radius_m: f64,
}

fn cell(v: f64) -> i32 {
    (v / CELL_M).floor() as i32
}

impl UnderstoryIndex {
    /// Indexes `spots`, dropping those with non-finite values or no radius, in a canonical order.
    pub fn new(mut spots: Vec<UnderstorySpot>) -> Self {
        spots.retain(|s| {
            s.pos_xz.iter().all(|v| v.is_finite()) && s.y_m.is_finite() && s.radius_m > 0.0
        });
        for s in &mut spots {
            s.radius_m = s.radius_m.min(MAX_RADIUS_M);
        }
        spots.sort_by_key(UnderstorySpot::key);
        spots.dedup_by_key(|s| s.key());
        let mut items: Vec<_> = spots
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let c = s.centre();
                (cell(c.y), cell(c.x), i as u32)
            })
            .collect();
        items.sort_unstable();
        let max_radius_m = spots
            .iter()
            .map(|s| f64::from(s.radius_m))
            .fold(0.0, f64::max);
        Self {
            spots,
            items,
            max_radius_m,
        }
    }

    /// The spots in canonical order.
    pub fn spots(&self) -> &[UnderstorySpot] {
        &self.spots
    }

    /// Number of spots.
    pub fn len(&self) -> usize {
        self.spots.len()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.spots.is_empty()
    }

    /// Calls `f` with the index and the spot of every spot whose centre lies within `radius_m`
    /// of `at` (x, z) and whose foot is within [`VERTICAL_REACH_M`] of `y_m`, in a fixed order.
    pub fn query(
        &self,
        at: DVec2,
        y_m: f64,
        radius_m: f64,
        mut f: impl FnMut(usize, &UnderstorySpot),
    ) {
        if self.items.is_empty() {
            return;
        }
        let (z0, z1) = (cell(at.y - radius_m), cell(at.y + radius_m));
        let (x0, x1) = (cell(at.x - radius_m), cell(at.x + radius_m));
        for row in z0..=z1 {
            let lo = self.items.partition_point(|&(r, c, _)| (r, c) < (row, x0));
            for &(r, c, i) in &self.items[lo..] {
                if r != row || c > x1 {
                    break;
                }
                let s = &self.spots[i as usize];
                if (s.centre() - at).length_squared() <= radius_m * radius_m
                    && (f64::from(s.y_m) - y_m).abs() <= VERTICAL_REACH_M
                {
                    f(i as usize, s);
                }
            }
        }
    }

    /// The cover spot that `pos_m` stands in (within its radius plus `margin_m`): the one whose
    /// centre is nearest, ties to the lower index.
    pub fn containing(&self, pos_m: DVec3, margin_m: f64) -> Option<&UnderstorySpot> {
        let at = DVec2::new(pos_m.x, pos_m.z);
        let mut best: Option<(f64, usize)> = None;
        self.query(at, pos_m.y, self.max_radius_m + margin_m, |i, s| {
            let d = (s.centre() - at).length();
            if s.cover && d <= f64::from(s.radius_m) + margin_m && best.is_none_or(|(bd, _)| d < bd)
            {
                best = Some((d, i));
            }
        });
        best.map(|(_, i)| &self.spots[i])
    }

    /// A hash of the spots (FNV-1a over their values), for the state hash.
    pub fn hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for s in &self.spots {
            for v in s.key() {
                for b in v.to_le_bytes() {
                    h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
        }
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spot(x: f32, z: f32, r: f32, browseable: bool) -> UnderstorySpot {
        UnderstorySpot {
            pos_xz: [x, z],
            y_m: 0.0,
            radius_m: r,
            cover: true,
            browseable,
        }
    }

    #[test]
    fn the_order_of_the_spots_does_not_matter() {
        let a = vec![
            spot(1.0, 2.0, 1.0, true),
            spot(-9.0, 4.0, 0.5, false),
            spot(30.0, -3.0, 2.0, true),
        ];
        let mut b = a.clone();
        b.reverse();
        let (ia, ib) = (UnderstoryIndex::new(a), UnderstoryIndex::new(b));
        assert_eq!(ia.spots(), ib.spots());
        assert_eq!(ia.hash(), ib.hash());
    }

    #[test]
    fn invalid_spots_are_dropped_and_huge_ones_clamped() {
        let i = UnderstoryIndex::new(vec![
            spot(f32::NAN, 0.0, 1.0, true),
            spot(0.0, 0.0, 0.0, true),
            spot(0.0, 0.0, 50.0, true),
        ]);
        assert_eq!(i.len(), 1);
        assert_eq!(i.spots()[0].radius_m, MAX_RADIUS_M);
    }

    #[test]
    fn queries_find_spots_in_range_and_level_only() {
        let mut high = spot(2.0, 0.0, 1.0, true);
        high.y_m = 10.0;
        let i = UnderstoryIndex::new(vec![
            spot(5.0, 0.0, 1.0, true),
            spot(40.0, 0.0, 1.0, true),
            high,
        ]);
        let mut found = Vec::new();
        i.query(DVec2::ZERO, 0.0, 10.0, |_, s| found.push(s.pos_xz));
        assert_eq!(found, vec![[5.0, 0.0]]);
        assert!(i.containing(DVec3::new(5.8, 0.0, 0.0), 0.5).is_some());
        assert!(i.containing(DVec3::new(6.8, 0.0, 0.0), 0.5).is_none());
        assert!(i.containing(DVec3::new(2.0, 0.0, 0.0), 0.5).is_none());
        // A sapling is browse, not cover.
        let sapling = UnderstorySpot {
            cover: false,
            ..spot(0.0, 0.0, 1.0, true)
        };
        let i = UnderstoryIndex::new(vec![sapling]);
        assert!(i.containing(DVec3::ZERO, 0.5).is_none());
    }
}
