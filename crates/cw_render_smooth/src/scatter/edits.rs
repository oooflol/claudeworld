//! What the player did to the render-only understory: berries picked off a bush (the cane bush
//! stays), shrubs cleared away and loose stones and sticks picked up. Items are keyed by their chunk and a hash of their placed
//! position and mesh, which `collect_scatter` reproduces exactly every time the chunk meshes, so
//! the edits survive re-collection and apply to a chunk the moment its items arrive. An item whose
//! support is dug away re-rolls elsewhere and is a new item.
//!
//! The edits persist (`understory_edits.ron` in the world directory, see [`UnderstoryEditsSave`]):
//! picked bushes carry the game day of the picking and fruit again after a cooldown
//! ([`ScatterEdits::regrow_fruit`]); cleared shrubs and picked up items stay gone.

use super::{MESH_BERRY, ScatterPoint};
use cw_core::coords::ChunkPos;
use cw_core::glam::IVec3;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Version of the save format written by [`ScatterEdits::to_ron`].
pub const EDITS_VERSION: u32 = 1;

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

/// Errors reading or writing the understory edits.
#[derive(Debug, thiserror::Error)]
pub enum EditsError {
    /// The text is not a valid save.
    #[error("cannot parse the understory edits: {0}")]
    Parse(String),
    /// The edits cannot be written.
    #[error("cannot write the understory edits: {0}")]
    Write(String),
    /// The save was written by a newer format.
    #[error("unsupported understory edits version {0}")]
    Version(u32),
    /// A picking day is not a finite number.
    #[error("a picked berry bush has a game day that is not finite")]
    BadDay,
}

/// A cleared shrub in the save: its chunk and item hash.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SavedKey {
    /// Chunk coordinates (x, y, z).
    pub chunk: (i32, i32, i32),
    /// Item hash ([`ScatterKey::item`]).
    pub item: u64,
}

/// A picked berry bush in the save.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SavedPick {
    /// Chunk coordinates (x, y, z).
    pub chunk: (i32, i32, i32),
    /// Item hash ([`ScatterKey::item`]).
    pub item: u64,
    /// Game day of the picking.
    pub game_day: f64,
}

/// The understory edits as saved: sorted by chunk, then item, so the file is deterministic.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UnderstoryEditsSave {
    /// Format version ([`EDITS_VERSION`]).
    pub version: u32,
    /// Berry bushes whose fruit was picked, with the day.
    pub picked: Vec<SavedPick>,
    /// Shrubs cleared away and loose items picked up.
    pub cleared: Vec<SavedKey>,
}

impl SavedKey {
    fn of(key: ScatterKey) -> Self {
        let c = key.chunk.0;
        Self {
            chunk: (c.x, c.y, c.z),
            item: key.item,
        }
    }

    fn key(self) -> ScatterKey {
        let (x, y, z) = self.chunk;
        ScatterKey {
            chunk: ChunkPos(IVec3::new(x, y, z)),
            item: self.item,
        }
    }
}

/// The berries picked (with the game day of the picking) and the shrubs cleared.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScatterEdits {
    harvested: BTreeMap<ScatterKey, f64>,
    cleared: BTreeSet<ScatterKey>,
}

impl ScatterEdits {
    /// Whether nothing was edited.
    pub fn is_empty(&self) -> bool {
        self.harvested.is_empty() && self.cleared.is_empty()
    }

    /// Berry bushes whose fruit is picked now.
    pub fn picked_count(&self) -> usize {
        self.harvested.len()
    }

    /// Shrubs cleared away and loose items picked up.
    pub fn cleared_count(&self) -> usize {
        self.cleared.len()
    }

    /// Records that the fruit of a berry bush was picked on `game_day`. Returns whether that
    /// changed anything (a bush that is picked already keeps its first day).
    pub fn harvest(&mut self, key: ScatterKey, game_day: f64) -> bool {
        if self.harvested.contains_key(&key) {
            return false;
        }
        self.harvested
            .insert(key, if game_day.is_finite() { game_day } else { 0.0 });
        true
    }

    /// Lets the bushes picked at least `cooldown_days` before `current_game_day` fruit again
    /// and returns them, sorted. A picking day in the future (the clock of the world started
    /// over) restarts the cooldown at `current_game_day`. Cleared shrubs stay cleared.
    pub fn regrow_fruit(&mut self, current_game_day: f64, cooldown_days: f64) -> Vec<ScatterKey> {
        if !current_game_day.is_finite() {
            return Vec::new();
        }
        let mut regrown = Vec::new();
        self.harvested.retain(|key, day| {
            if *day > current_game_day {
                *day = current_game_day;
            }
            let ripe = current_game_day - *day >= cooldown_days.max(0.0);
            if ripe {
                regrown.push(*key);
            }
            !ripe
        });
        regrown
    }

    /// Whether the fruit of `key` is picked.
    pub fn is_picked(&self, key: &ScatterKey) -> bool {
        self.harvested.contains_key(key)
    }

    /// The edits as saved, sorted.
    pub fn to_save(&self) -> UnderstoryEditsSave {
        UnderstoryEditsSave {
            version: EDITS_VERSION,
            picked: self
                .harvested
                .iter()
                .map(|(k, day)| {
                    let s = SavedKey::of(*k);
                    SavedPick {
                        chunk: s.chunk,
                        item: s.item,
                        game_day: *day,
                    }
                })
                .collect(),
            cleared: self.cleared.iter().map(|k| SavedKey::of(*k)).collect(),
        }
    }

    /// The edits of a save (duplicates keep the earliest day).
    pub fn from_save(save: &UnderstoryEditsSave) -> Result<Self, EditsError> {
        if save.version > EDITS_VERSION {
            return Err(EditsError::Version(save.version));
        }
        let mut edits = Self::default();
        for p in &save.picked {
            if !p.game_day.is_finite() {
                return Err(EditsError::BadDay);
            }
            let key = SavedKey {
                chunk: p.chunk,
                item: p.item,
            }
            .key();
            let day = edits.harvested.entry(key).or_insert(p.game_day);
            *day = day.min(p.game_day);
        }
        edits.cleared = save.cleared.iter().map(|k| k.key()).collect();
        Ok(edits)
    }

    /// The edits as RON text (see [`UnderstoryEditsSave`]).
    pub fn to_ron(&self) -> Result<String, EditsError> {
        ron::ser::to_string_pretty(&self.to_save(), ron::ser::PrettyConfig::default())
            .map_err(|e| EditsError::Write(e.to_string()))
    }

    /// Reads edits written by [`ScatterEdits::to_ron`].
    pub fn from_ron(text: &str) -> Result<Self, EditsError> {
        let save: UnderstoryEditsSave =
            ron::from_str(text).map_err(|e| EditsError::Parse(e.to_string()))?;
        Self::from_save(&save)
    }

    /// Records that a shrub was cleared away or a loose item picked up. Returns whether that changed anything.
    pub fn clear(&mut self, key: ScatterKey) -> bool {
        self.cleared.insert(key)
    }

    /// Applies the edits to the items collected from `chunk`: what was taken away is removed and
    /// picked bushes lose their fruit. Returns whether any item changed.
    pub fn apply(&self, chunk: ChunkPos, points: &mut Vec<ScatterPoint>) -> bool {
        if self.is_empty() {
            return false;
        }
        let before = points.len();
        let mut changed = false;
        points.retain_mut(|p| {
            let key = ScatterKey::of(chunk, p);
            if p.removable() && self.cleared.contains(&key) {
                return false;
            }
            if p.fruit && self.harvested.contains_key(&key) {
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
    use crate::foliage_season::SeasonLook;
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
            season: SeasonLook::default(),
            fade_m: 100.0,
            fruit,
            animal_cover: false,
            browse: false,
            pickup: None,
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
        assert!(edits.harvest(ScatterKey::of(c, &points[1]), 3.0));
        assert!(
            !edits.harvest(ScatterKey::of(c, &points[1]), 4.0),
            "picked once"
        );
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

    #[test]
    fn a_loose_item_stays_gone_after_a_reload() {
        let c = ChunkPos(IVec3::new(4, 1, -2));
        let stick = ScatterPoint {
            pickup: Some(3),
            ..item(1.0, MESH_LOG, false)
        };
        let all = [stick, item(2.0, MESH_LOG, false)];
        let mut edits = ScatterEdits::default();
        assert!(edits.clear(ScatterKey::of(c, &all[0])));
        assert!(!edits.clear(ScatterKey::of(c, &all[0])), "taken once");
        let text = edits.to_ron().expect("writes");
        let mut again = all.to_vec();
        let loaded = ScatterEdits::from_ron(&text).expect("reads");
        assert!(loaded.apply(c, &mut again));
        assert_eq!(again, all[1..], "only the picked one is gone");
    }

    #[test]
    fn the_edits_round_trip_through_ron_sorted() {
        let mut edits = ScatterEdits::default();
        let key = |x: i32, item: u64| ScatterKey {
            chunk: ChunkPos(IVec3::new(x, -2, 7)),
            item,
        };
        // Inserted out of order.
        edits.harvest(key(5, 9), 12.5);
        edits.harvest(key(-3, 1), 2.0);
        edits.clear(key(5, 2));
        edits.clear(key(-1, 77));
        let text = edits.to_ron().expect("writes");
        let back = ScatterEdits::from_ron(&text).expect("reads");
        assert_eq!(back, edits);
        let save = edits.to_save();
        assert_eq!(save.version, EDITS_VERSION);
        assert_eq!(save.picked[0].chunk, (-3, -2, 7), "sorted by chunk");
        assert_eq!(save.picked[1].game_day, 12.5);
        assert!(save.cleared.windows(2).all(|w| w[0] < w[1]));
        // The same edits made in another order write the same text.
        let mut other = ScatterEdits::default();
        other.clear(key(-1, 77));
        other.harvest(key(-3, 1), 2.0);
        other.clear(key(5, 2));
        other.harvest(key(5, 9), 12.5);
        assert_eq!(other.to_ron().expect("writes"), text);
        // Bad files are errors, not panics.
        assert!(ScatterEdits::from_ron("(version: 99)").is_err());
        assert!(ScatterEdits::from_ron("not ron").is_err());
        assert_eq!(
            ScatterEdits::from_ron("()").expect("empty save"),
            ScatterEdits::default()
        );
    }

    #[test]
    fn picked_bushes_fruit_again_after_the_cooldown_but_cleared_shrubs_do_not() {
        let c = ChunkPos(IVec3::ZERO);
        let mut points = vec![
            item(1.0, MESH_BERRY, true),
            item(2.0, MESH_BERRY, true),
            item(3.0, MESH_BERRY, true),
        ];
        let keys: Vec<_> = points.iter().map(|p| ScatterKey::of(c, p)).collect();
        let mut edits = ScatterEdits::default();
        edits.harvest(keys[0], 10.0);
        edits.harvest(keys[1], 25.0);
        edits.clear(keys[2]);
        edits.apply(c, &mut points);
        assert_eq!((fruit_count(&points), points.len()), (0, 2));
        assert!(edits.regrow_fruit(39.0, 30.0).is_empty(), "not yet");
        assert_eq!(edits.regrow_fruit(40.0, 30.0), vec![keys[0]]);
        assert!(!edits.is_picked(&keys[0]) && edits.is_picked(&keys[1]));
        // Re-collected, the first bush fruits again; the cleared one stays gone.
        let mut fresh = vec![
            item(1.0, MESH_BERRY, true),
            item(2.0, MESH_BERRY, true),
            item(3.0, MESH_BERRY, true),
        ];
        edits.apply(c, &mut fresh);
        assert_eq!((fruit_count(&fresh), fresh.len()), (1, 2));
        assert!(fresh[0].fruit);
        // A clock that started over restarts the cooldown instead of regrowing at once.
        assert!(edits.regrow_fruit(1.0, 30.0).is_empty());
        assert!(edits.regrow_fruit(30.0, 30.0).is_empty());
        assert_eq!(edits.regrow_fruit(31.0, 30.0), vec![keys[1]]);
        assert_eq!((edits.picked_count(), edits.cleared_count()), (0, 1));
    }
}
