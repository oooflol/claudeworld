//! Connectivity of rigid voxels: which clusters near an edit have lost their way to ground.
//!
//! Rigid voxels are connected through faces (6-neighbourhood). A cluster is *anchored* when it
//! contains a voxel that is ground by position (see `Terrain::anchored_at`) or when it is larger
//! than the cluster cap; otherwise it is *detached*. The search starts from the rigid voxels
//! next to an edit, is best-first (lowest voxel first, so it dives towards the ground) and stops
//! as soon as it proves the cluster anchored, so the cost of an edit in solid terrain is a
//! short descent, and the cost of a detaching cluster is its own size.

use crate::terrain::{NEIGHBOURS, Terrain};
use cw_core::coords::VoxelPos;
use cw_core::glam::IVec3;
use rustc_hash::FxHashMap;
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
pub(crate) fn find_detached(
    t: &Terrain<'_>,
    seeds: &[VoxelPos],
    max_cluster: usize,
    visit_budget: usize,
) -> Detached {
    let mut out = Detached::default();
    // Search id of every voxel that has been reached, and whether that search was anchored.
    let mut visited: FxHashMap<IVec3, u32> = FxHashMap::default();
    let mut anchored_flag: Vec<bool> = Vec::new();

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
        let sid = anchored_flag.len() as u32;
        anchored_flag.push(false);
        // Fast path: the voxel's own column reaches the ground.
        if t.column_anchored(s) {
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
                if !t.is_rigid(n) {
                    continue;
                }
                match visited.get(&n) {
                    Some(&o) if o == sid => {}
                    Some(&o) => {
                        // Touches a cluster examined earlier: same cluster, same verdict
                        // (an earlier detached cluster is complete and cannot touch this one).
                        if anchored_flag[o as usize] {
                            anchored = true;
                            break 'search;
                        }
                    }
                    None => {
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
            mine.sort_unstable_by_key(|p| (p.x, p.y, p.z));
            out.clusters.push(mine.into_iter().map(VoxelPos).collect());
        }
    }
    out
}
