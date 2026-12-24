//! Where the trees stand, for the understory predicates: which columns lie under a crown, which
//! are near a trunk and which are inside one.
//!
//! Built from the instanced tree list ([`SmoothTreeInstance`]), the same in the Lab and in world
//! mode and independent of which voxel chunks are loaded, so placement has no seams at chunk
//! borders. Trees are bucketed into a coarse grid (`BTreeMap`, deterministic). When the tree list
//! changes, [`ScatterCanopy::changed_areas`] names the ground whose scatter must be re-collected.

use crate::trees::SmoothTreeInstance;
use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::ChunkPos;
use cw_core::glam::Vec2;
use std::collections::{BTreeMap, BTreeSet};

/// Edge of a grid cell, m.
const CELL_M: f32 = 8.0;
/// Share of the crown radius that counts as shade: a crown shades a little beyond its drip line
/// as the sun moves through the day.
const SHADE_SHARE: f32 = 1.1;
/// A column counts as under a crown only if the crown top is at least this far above it, m.
const MIN_CLEARANCE_M: f32 = 1.5;
/// A tree acts on ground at most this far below or above its anchor, m.
const VERTICAL_REACH_M: f32 = 6.0;

/// One tree as the predicates see it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct TreeDisk {
    x: f32,
    z: f32,
    ground_y: f32,
    top_y: f32,
    trunk_r: f32,
    crown_r: f32,
}

impl TreeDisk {
    fn key(&self) -> [i32; 6] {
        let mm = |v: f32| (v * 1000.0).round() as i32;
        [
            mm(self.x),
            mm(self.z),
            mm(self.ground_y),
            mm(self.top_y),
            mm(self.trunk_r),
            mm(self.crown_r),
        ]
    }

    fn dist(&self, x: f32, z: f32) -> f32 {
        Vec2::new(x - self.x, z - self.z).length()
    }

    fn level(&self, y: f32) -> bool {
        (y - self.ground_y).abs() <= VERTICAL_REACH_M
    }
}

/// Grid of the standing trees.
#[derive(Clone, Debug, Default)]
pub struct ScatterCanopy {
    cells: BTreeMap<(i32, i32), Vec<TreeDisk>>,
    /// Largest crown radius, m (how far a query has to look).
    max_crown_m: f32,
    /// Largest trunk radius, m.
    max_trunk_m: f32,
    /// All trees, sorted by key (for [`Self::changed_areas`]).
    sorted: Vec<([i32; 6], TreeDisk)>,
}

fn cell_of(v: f32) -> i32 {
    (v / CELL_M).floor() as i32
}

impl ScatterCanopy {
    /// Indexes `trees`.
    pub fn from_trees(trees: &[SmoothTreeInstance]) -> Self {
        let mut c = Self::default();
        for t in trees {
            let d = TreeDisk {
                x: t.anchor_m[0],
                z: t.anchor_m[2],
                ground_y: t.anchor_m[1],
                top_y: t.anchor_m[1] + t.height_m,
                trunk_r: t.trunk_radius_m.max(0.0),
                crown_r: t.crown_radius_m.max(0.0),
            };
            if ![d.x, d.z, d.ground_y, d.top_y, d.trunk_r, d.crown_r]
                .iter()
                .all(|v| v.is_finite())
            {
                continue;
            }
            c.max_crown_m = c.max_crown_m.max(d.crown_r);
            c.max_trunk_m = c.max_trunk_m.max(d.trunk_r);
            c.cells
                .entry((cell_of(d.x), cell_of(d.z)))
                .or_default()
                .push(d);
            c.sorted.push((d.key(), d));
        }
        c.sorted.sort_by_key(|(k, _)| *k);
        c
    }

    /// Whether no tree is indexed.
    pub fn is_empty(&self) -> bool {
        self.sorted.is_empty()
    }

    /// Trees whose anchor lies within `reach` m (square) of (`x`, `z`).
    fn around(&self, x: f32, z: f32, reach: f32) -> impl Iterator<Item = &TreeDisk> {
        let (x0, x1) = (cell_of(x - reach), cell_of(x + reach));
        let (z0, z1) = (cell_of(z - reach), cell_of(z + reach));
        (z0..=z1)
            .flat_map(move |cz| (x0..=x1).map(move |cx| (cx, cz)))
            .filter_map(|k| self.cells.get(&k))
            .flatten()
    }

    /// Whether ground at (`x`, `y`, `z`) lies under a tree crown (shade), m.
    pub fn covers(&self, x: f32, y: f32, z: f32) -> bool {
        self.around(x, z, self.max_crown_m).any(|t| {
            t.level(y) && t.top_y - y >= MIN_CLEARANCE_M && t.dist(x, z) < t.crown_r * SHADE_SHARE
        })
    }

    /// Whether a trunk surface lies within `r` m of (`x`, `y`, `z`).
    pub fn near_trunk(&self, x: f32, y: f32, z: f32, r: f32) -> bool {
        self.around(x, z, r + self.max_trunk_m)
            .any(|t| t.level(y) && t.dist(x, z) - t.trunk_r < r)
    }

    /// Whether (`x`, `y`, `z`) lies inside a trunk grown by `margin` m.
    pub fn in_trunk(&self, x: f32, y: f32, z: f32, margin: f32) -> bool {
        self.around(x, z, self.max_trunk_m + margin)
            .any(|t| t.level(y) && t.dist(x, z) < t.trunk_r + margin)
    }

    /// Ground rectangles `(min, max)` in xz metres touched by the trees that are in only one of
    /// `self` and `other` (added, removed or changed), each grown by its crown radius and
    /// `reach` m. Scatter in these rectangles may have changed.
    pub fn changed_areas(&self, other: &Self, reach: f32) -> Vec<(Vec2, Vec2)> {
        let (a, b) = (&self.sorted, &other.sorted);
        let (mut i, mut j) = (0, 0);
        let mut out = Vec::new();
        let mut push = |t: &TreeDisk| {
            let r = Vec2::splat(t.crown_r.max(t.trunk_r) + reach);
            let c = Vec2::new(t.x, t.z);
            out.push((c - r, c + r));
        };
        while i < a.len() || j < b.len() {
            match (a.get(i), b.get(j)) {
                (Some(x), Some(y)) if x.0 == y.0 => {
                    i += 1;
                    j += 1;
                }
                (Some(x), Some(y)) if x.0 < y.0 => {
                    push(&x.1);
                    i += 1;
                }
                (Some(x), None) => {
                    push(&x.1);
                    i += 1;
                }
                (_, Some(y)) => {
                    push(&y.1);
                    j += 1;
                }
                (None, None) => break,
            }
        }
        out
    }
}

/// Above this many changed areas, every candidate chunk counts as touched (cheaper than the test).
const MAX_AREAS: usize = 2048;

/// The chunks among `chunks` whose columns meet one of `areas` (xz rectangles in metres).
pub fn chunks_in_areas(
    areas: &[(Vec2, Vec2)],
    chunks: impl Iterator<Item = ChunkPos>,
) -> Vec<ChunkPos> {
    if areas.is_empty() {
        return Vec::new();
    }
    if areas.len() > MAX_AREAS {
        return chunks.collect();
    }
    let chunk_m = CHUNK_SIZE as f32 * VOXEL_SIZE_M;
    let col = |v: f32| (v / chunk_m).floor() as i32;
    let mut columns = BTreeSet::new();
    for (lo, hi) in areas {
        for cz in col(lo.y)..=col(hi.y) {
            for cx in col(lo.x)..=col(hi.x) {
                columns.insert((cx, cz));
            }
        }
    }
    chunks
        .filter(|p| columns.contains(&(p.0.x, p.0.z)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_in_areas_picks_the_touched_columns() {
        let chunk_m = CHUNK_SIZE as f32 * VOXEL_SIZE_M;
        let chunks = [
            ChunkPos::new(0, 0, 0),
            ChunkPos::new(0, 1, 0),
            ChunkPos::new(5, 0, 0),
        ];
        let area = [(Vec2::splat(0.1), Vec2::splat(chunk_m * 0.5))];
        let hit = chunks_in_areas(&area, chunks.iter().copied());
        assert_eq!(hit, vec![chunks[0], chunks[1]]);
        assert!(chunks_in_areas(&[], chunks.iter().copied()).is_empty());
    }

    fn tree(x: f32, z: f32) -> SmoothTreeInstance {
        SmoothTreeInstance {
            anchor_m: [x, 1.0, z],
            yaw: 0.0,
            height_m: 12.0,
            crown_start_frac: 0.35,
            crown_radius_m: 3.0,
            trunk_radius_m: 0.25,
            trunk_color: [0.3; 3],
            foliage_color: [0.2; 3],
            conical: false,
            seed: 7,
            species_index: 0,
        }
    }

    #[test]
    fn shade_trunks_and_reach_follow_the_trees() {
        let c = ScatterCanopy::from_trees(&[tree(10.0, 10.0), tree(30.0, 10.0)]);
        assert!(c.covers(11.5, 1.0, 10.0));
        assert!(c.covers(13.2, 1.0, 10.0), "just past the drip line");
        assert!(!c.covers(13.5, 1.0, 10.0), "beyond the shaded crown share");
        assert!(!c.covers(20.0, 1.0, 10.0));
        // A column far above or below the tree is not under its crown.
        assert!(!c.covers(10.5, 20.0, 10.0));
        assert!(c.near_trunk(10.0, 1.0, 11.0, 1.0));
        assert!(!c.near_trunk(10.0, 1.0, 12.0, 1.0));
        assert!(c.in_trunk(10.1, 1.0, 10.0, 0.0));
        assert!(!c.in_trunk(10.5, 1.0, 10.0, 0.1));
        // Cells are 8 m: a crown that reaches across a cell border is still found.
        let edge = ScatterCanopy::from_trees(&[tree(7.9, 7.9)]);
        assert!(edge.covers(8.5, 1.0, 8.5));
    }

    #[test]
    fn changed_areas_name_only_the_added_and_removed_trees() {
        let a = ScatterCanopy::from_trees(&[tree(10.0, 10.0), tree(30.0, 10.0)]);
        let b = ScatterCanopy::from_trees(&[tree(30.0, 10.0), tree(50.0, 10.0)]);
        assert!(a.changed_areas(&a, 1.0).is_empty());
        let mut areas = a.changed_areas(&b, 1.0);
        areas.sort_by(|p, q| p.0.x.total_cmp(&q.0.x));
        assert_eq!(areas.len(), 2);
        assert_eq!(areas[0], (Vec2::new(6.0, 6.0), Vec2::new(14.0, 14.0)));
        assert_eq!(areas[1].0, Vec2::new(46.0, 6.0));
        // Order of the input does not matter.
        let c = ScatterCanopy::from_trees(&[tree(30.0, 10.0), tree(10.0, 10.0)]);
        assert!(a.changed_areas(&c, 1.0).is_empty());
    }
}
