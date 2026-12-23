//! Connectivity of rigid voxels: which clusters near an edit have lost their way to ground.
//!
//! Rigid voxels are connected through faces (6-neighbourhood). Load-bearing solids (wood, rock,
//! metal) can only find support through other load-bearing solids — canopy-permeable foliage
//! cannot hold up a severed wooden branch. When a load-bearing cluster detaches, any canopy
//! attached exclusively to it detaches with it as one body.

use crate::terrain::{NEIGHBOURS, Terrain};
use cw_core::coords::VoxelPos;
use cw_core::glam::IVec3;
use rustc_hash::{FxHashMap, FxHashSet};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// What a connectivity pass found.
#[derive(Debug, Default)]
pub(crate) struct Detached {
    /// Detached clusters (each sorted ascending).
    pub clusters: Vec<Vec<VoxelPos>>,
    /// How many of the given seeds were consumed (the rest were not examined: budget).
    pub seeds_consumed: usize,
    /// Voxels visited in total.
    pub visited: usize,
    /// Searches that gave up because the cluster exceeded the cap (treated as anchored).
    pub capped: u32,
}

/// Examines the clusters containing `seeds` (rigid voxels next to an edit, in a deterministic
/// order) and returns those that are detached.
///
/// `max_cluster` is the size above which a cluster counts as anchored (a "large anchored
/// region"); `visit_budget` bounds the work: no new search starts once that many voxels have
/// been visited (an ongoing search always finishes, it is bounded by `max_cluster`).
/// `max_body` bounds a detached load-bearing cluster together with the canopy that goes with
/// it (what one body can hold): a big tree's crown may well outweigh `max_cluster` minus its
/// wood and must still fall with it.
pub(crate) fn find_detached(
    t: &Terrain<'_>,
    seeds: &[VoxelPos],
    max_cluster: usize,
    max_body: usize,
    visit_budget: usize,
) -> Detached {
    let mut out = Detached::default();
    // Search id of every voxel that has been reached, and whether that search was anchored.
    let mut visited: FxHashMap<IVec3, u32> = FxHashMap::default();
    let mut anchored_flag: Vec<bool> = Vec::new();
    let mut detached_load: FxHashSet<IVec3> = FxHashSet::default();

    for (i, seed) in seeds.iter().enumerate() {
        if out.visited >= visit_budget {
            out.seeds_consumed = i;
            return out;
        }
        out.seeds_consumed = i + 1;
        let s = seed.0;
        if !t.is_rigid(s) || visited.contains_key(&s) {
            continue;
        }
        let load_only = t.is_load_bearing(s);
        let sid = anchored_flag.len() as u32;
        anchored_flag.push(false);
        // Fast path: the voxel's own column reaches the ground.
        if (load_only && t.column_load_anchored(s)) || (!load_only && t.column_anchored(s)) {
            visited.insert(s, sid);
            anchored_flag[sid as usize] = true;
            continue;
        }

        let mut heap: BinaryHeap<Reverse<(i32, u32, i32, i32)>> = BinaryHeap::new();
        let mut seq = 0u32;
        let mut count = 0usize;
        let mut mine: Vec<IVec3> = Vec::new();
        let mut anchored = false;
        visited.insert(s, sid);
        heap.push(Reverse((s.y, seq, s.x, s.z)));
        'search: while let Some(Reverse((y, _, x, z))) = heap.pop() {
            let p = IVec3::new(x, y, z);
            mine.push(p);
            count += 1;
            if count > max_cluster {
                out.capped += 1;
                anchored = true;
                break;
            }
            if t.anchored_at(p) {
                anchored = true;
                break;
            }
            for d in NEIGHBOURS {
                let n = p + d;
                if load_only {
                    if !t.is_load_bearing(n) {
                        continue;
                    }
                } else if !t.is_rigid(n) || detached_load.contains(&n) {
                    continue;
                }
                match visited.get(&n) {
                    Some(&o) if o == sid => {}
                    Some(&o) => {
                        if anchored_flag[o as usize] {
                            anchored = true;
                            break 'search;
                        }
                    }
                    None => {
                        if !load_only && t.is_load_bearing(n) && t.column_load_anchored(n) {
                            anchored = true;
                            break 'search;
                        }
                        visited.insert(n, sid);
                        seq += 1;
                        heap.push(Reverse((n.y, seq, n.x, n.z)));
                    }
                }
            }
        }
        out.visited += count;
        anchored_flag[sid as usize] = anchored;
        if !anchored {
            if load_only {
                let wood_set: FxHashSet<IVec3> = mine.iter().copied().collect();
                for &p in &mine {
                    detached_load.insert(p);
                }
                let attached = collect_exclusive_canopy(
                    t,
                    &wood_set,
                    &mut visited,
                    sid,
                    max_body.saturating_sub(mine.len()),
                );
                out.visited += attached.len();
                mine.extend(attached);
            }
            mine.sort_unstable_by_key(|p| (p.x, p.y, p.z));
            out.clusters.push(mine.into_iter().map(VoxelPos).collect());
        }
    }
    out
}

/// Collects canopy-permeable voxels adjacent to `wood` that are not anchored to ground or to any
/// load-bearing voxel outside `wood`, so a severed branch and its own leaves fall as one body.
fn collect_exclusive_canopy(
    t: &Terrain<'_>,
    wood: &FxHashSet<IVec3>,
    visited: &mut FxHashMap<IVec3, u32>,
    sid: u32,
    budget: usize,
) -> Vec<IVec3> {
    let mut out = Vec::new();
    let mut seen_canopy: FxHashSet<IVec3> = FxHashSet::default();
    for &w in wood {
        for d in NEIGHBOURS {
            let start = w + d;
            if !t.is_rigid(start)
                || t.is_load_bearing(start)
                || visited.contains_key(&start)
                || !seen_canopy.insert(start)
            {
                continue;
            }
            let mut stack = vec![start];
            let mut patch = Vec::new();
            let mut shared = false;
            while let Some(p) = stack.pop() {
                patch.push(p);
                if out.len() + patch.len() > budget || t.anchored_at(p) {
                    shared = true;
                    break;
                }
                for nd in NEIGHBOURS {
                    let q = p + nd;
                    if !t.is_rigid(q) {
                        continue;
                    }
                    if t.is_load_bearing(q) {
                        if !wood.contains(&q) {
                            shared = true;
                            break;
                        }
                        continue;
                    }
                    if seen_canopy.insert(q) {
                        stack.push(q);
                    }
                }
                if shared {
                    break;
                }
            }
            if !shared {
                for &p in &patch {
                    visited.insert(p, sid);
                }
                out.extend(patch);
            }
        }
    }
    out
}
