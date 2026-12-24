//! What the player did to the render-only understory: berries picked off a bush (the cane bush
//! stays) and shrubs cleared away. Items are keyed by their chunk and a hash of their placed
//! position and mesh, which `collect_scatter` reproduces exactly every time the chunk meshes, so
//! the edits survive re-collection and apply to a chunk the moment its items arrive. An item whose
//! support is dug away re-rolls elsewhere and is a new item.

use super::{MESH_BERRY, ScatterPoint, clearable};
use cw_core::coords::ChunkPos;
use std::collections::BTreeSet;

/// Positions are quantised to this many steps per metre for the key (1 mm).
const KEY_STEPS_PER_M: f32 = 1000.0;

/// Stable identity of one scatter item.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ScatterKey {
    /// The chunk whose surface the item was collected from.
    pub chunk: ChunkPos,
    /// FNV-1a hash of the quantised base position and the mesh slot.
    pub item: u64,
}

impl ScatterKey {
    /// The key of `point`, collected from `chunk`.
    pub fn of(chunk: ChunkPos, point: &ScatterPoint) -> Self {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut eat = |bytes: &[u8]| {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        for c in point.pos_m {
            eat(&((c * KEY_STEPS_PER_M).round() as i64).to_le_bytes());
        }
        eat(&[point.mesh]);
        Self { chunk, item: h }
    }
}

/// The berries picked and the shrubs cleared.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScatterEdits {
    harvested: BTreeSet<ScatterKey>,
    cleared: BTreeSet<ScatterKey>,
}

impl ScatterEdits {
    /// Whether nothing was edited.
    pub fn is_empty(&self) -> bool {
        self.harvested.is_empty() && self.cleared.is_empty()
    }

    /// Records that the fruit of a berry bush was picked. Returns whether that changed anything.
    pub fn harvest(&mut self, key: ScatterKey) -> bool {
        self.harvested.insert(key)
    }

    /// Records that a shrub was cleared away. Returns whether that changed anything.
    pub fn clear(&mut self, key: ScatterKey) -> bool {
        self.cleared.insert(key)
    }

    /// Applies the edits to the items collected from `chunk`: cleared shrubs are removed and
    /// picked bushes lose their fruit. Returns whether any item changed.
    pub fn apply(&self, chunk: ChunkPos, points: &mut Vec<ScatterPoint>) -> bool {
        if self.is_empty() {
            return false;
        }
        let before = points.len();
        let mut changed = false;
        points.retain_mut(|p| {
            let key = ScatterKey::of(chunk, p);
            if clearable(p.mesh) && self.cleared.contains(&key) {
                return false;
            }
            if p.fruit && self.harvested.contains(&key) {
                p.fruit = false;
                changed = true;
            }
            true
        });
        changed || points.len() != before
    }
}

/// Whether `point` is a berry bush that still carries fruit.
pub(crate) fn fruiting(point: &ScatterPoint) -> bool {
    usize::from(point.mesh) == MESH_BERRY && point.fruit
}

#[cfg(test)]
mod tests {
    use super::super::{MESH_BRACKEN, MESH_LOG};
    use super::*;
    use cw_core::glam::IVec3;

    fn item(x: f32, mesh: usize, fruit: bool) -> ScatterPoint {
        ScatterPoint {
            pos_m: [x, 11.03, 4.5],
            scale: 1.0,
            rot: [0.0, 0.0, 0.0, 1.0],
            color: [0.1, 0.3, 0.1],
            accent: [0.1, 0.1, 0.4],
            roughness: 0.8,
            mesh: mesh as u8,
            style: None,
            fade_m: 100.0,
            fruit,
            animal_cover: false,
            browse: false,
        }
    }

    fn fruit_count(points: &[ScatterPoint]) -> usize {
        points.iter().filter(|p| fruiting(p)).count()
    }

    #[test]
    fn keys_are_deterministic_and_tell_items_apart() {
        let c = ChunkPos(IVec3::new(2, 3, -1));
        let a = item(1.0, MESH_BERRY, true);
        assert_eq!(ScatterKey::of(c, &a), ScatterKey::of(c, &a));
        // Re-collected (the same position to float noise) gives the same key.
        let mut again = a;
        again.pos_m[0] += 1.0e-5;
        again.fruit = false;
        again.color = [0.5; 3];
        assert_eq!(ScatterKey::of(c, &a), ScatterKey::of(c, &again));
        // Another position, mesh or chunk is another item.
        assert_ne!(
            ScatterKey::of(c, &a),
            ScatterKey::of(c, &item(1.01, MESH_BERRY, true))
        );
        assert_ne!(
            ScatterKey::of(c, &a),
            ScatterKey::of(c, &item(1.0, MESH_BRACKEN, true))
        );
        assert_ne!(
            ScatterKey::of(c, &a),
            ScatterKey::of(ChunkPos(IVec3::new(2, 3, 0)), &a)
        );
    }

    #[test]
    fn picking_berries_keeps_the_bush_and_drops_one_fruit() {
        let c = ChunkPos(IVec3::ZERO);
        let mut points = vec![
            item(1.0, MESH_BERRY, true),
            item(2.0, MESH_BERRY, true),
            item(3.0, MESH_LOG, false),
        ];
        let mut edits = ScatterEdits::default();
        assert!(!edits.apply(c, &mut points));
        assert!(edits.harvest(ScatterKey::of(c, &points[1])));
        assert!(!edits.harvest(ScatterKey::of(c, &points[1])), "picked once");
        assert!(edits.apply(c, &mut points));
        assert_eq!(points.len(), 3);
        assert_eq!(fruit_count(&points), 1);
        assert!(points[0].fruit && !points[1].fruit);
        // Re-collected items get the same treatment; applying twice changes nothing more.
        let mut fresh = vec![item(2.0, MESH_BERRY, true), item(1.0, MESH_BERRY, true)];
        assert!(edits.apply(c, &mut fresh));
        assert_eq!(fruit_count(&fresh), 1);
        assert!(!edits.apply(c, &mut fresh));
        // The same bush in another chunk is untouched.
        let mut other = vec![item(2.0, MESH_BERRY, true)];
        assert!(!edits.apply(ChunkPos(IVec3::X), &mut other));
    }

    #[test]
    fn clearing_removes_the_shrub_with_its_fruit_but_never_deadwood() {
        let c = ChunkPos(IVec3::new(0, 1, 0));
        let mut points = vec![
            item(1.0, MESH_BERRY, true),
            item(2.0, MESH_BRACKEN, false),
            item(3.0, MESH_LOG, false),
        ];
        let mut edits = ScatterEdits::default();
        for p in &points {
            edits.clear(ScatterKey::of(c, p));
        }
        assert!(edits.apply(c, &mut points));
        assert_eq!(points.len(), 1, "only the log stays");
        assert_eq!(usize::from(points[0].mesh), MESH_LOG);
        assert_eq!(fruit_count(&points), 0);
    }
}
