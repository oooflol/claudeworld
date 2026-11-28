//! The load model: rigid overhangs that fail under their own weight.
//!
//! # Cantilever limit
//!
//! A horizontal slab of thickness `h` and length `L`, fixed at one end and loaded only by its own
//! weight, carries a distributed load `w = rho * g * h` per unit area (per unit width of slab).
//! The bending moment at the root is `M = w L^2 / 2` and the section modulus of the unit-width
//! cross-section is `S = h^2 / 6`, so the extreme-fibre stress is
//!
//! ```text
//! sigma = M / S = 3 rho g L^2 / h
//! ```
//!
//! The slab breaks at the root when `sigma` reaches the tensile strength `sigma_t`, i.e. beyond
//!
//! ```text
//! L_max = sqrt(sigma_t * h / (3 * rho * g))
//! ```
//!
//! (1 m of granite, 10 MPa, 2700 kg/m^3: 11.2 m; 20 cm of sandstone: 3.8 m.) A slab supported
//! at both ends is covered by the same formula applied to the distance to the *nearest*
//! support: a simply supported span `S` has the same peak stress as two cantilevers of `S / 2`.
//!
//! # How it is applied to the voxel world
//!
//! * A *run* is a maximal vertical stack of rigid voxels in one column. A run is *supported*
//!   when ground is directly below it; otherwise it hangs from its lateral neighbours.
//! * An *overhang* is a laterally connected (4-neighbourhood, overlapping heights) set of
//!   unsupported runs. Its *roots* are the contacts with supported runs.
//! * `h` is the mean vertical overlap of the root contacts (the thickness of the section that
//!   carries the bending), `sigma_t` the lowest tensile strength of the voxel pairs across the
//!   roots and `rho` the mean density of the voxels on the overhang side of the roots.
//! * `L` is the largest distance from a root face to a column of the overhang, measured over the
//!   overhang's columns (chamfer metric: 1 per orthogonal and sqrt 2 per diagonal step).
//! * If `L > L_max` the whole overhang is cut at its roots and detached.
//!
//! This is a heuristic, not a finite-element analysis: it ignores overburden on the slab,
//! shear, joints (intact-rock strength is used), and tapering. The analysis only starts from
//! the runs around an edit, so its cost follows the overhang that the edit created.

use crate::terrain::{Class, Terrain};
use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::VoxelPos;
use cw_physics::GRAVITY_M_S2;
use cw_sim::VoxelBox;
use rustc_hash::FxHashMap;
use std::cmp::Reverse;
use std::collections::hash_map::Entry;
use std::collections::{BinaryHeap, VecDeque};

/// The longest slab of thickness `thickness_m` that carries its own weight, in metres:
/// `sqrt(sigma_t h / (3 rho g))` (see the module docs for the derivation). Zero when any input
/// is not positive.
pub fn cantilever_l_max_m(tensile_pa: f32, thickness_m: f32, density_kg_m3: f32) -> f32 {
    if tensile_pa <= 0.0 || thickness_m <= 0.0 || density_kg_m3 <= 0.0 {
        return 0.0;
    }
    (tensile_pa * thickness_m / (3.0 * density_kg_m3 * GRAVITY_M_S2)).sqrt()
}

/// An overhang that exceeds its limit.
#[derive(Debug)]
pub(crate) struct Overhang {
    /// All voxels of the overhang, sorted ascending.
    pub voxels: Vec<VoxelPos>,
    /// Longest distance from a root in metres.
    pub span_m: f32,
    /// Root thickness in metres.
    pub thickness_m: f32,
    /// The limit that was exceeded in metres.
    pub l_max_m: f32,
}

/// Caps of the analysis.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LoadLimits {
    /// Overhangs with more runs than this are treated as stable (too large to analyse).
    pub max_runs: usize,
    /// Overhangs with more voxels than this are not detached (no body can hold them), so their
    /// search stops as soon as the voxels found exceed it.
    pub max_voxels: usize,
}

/// Result of an analysis pass.
#[derive(Debug, Default)]
pub(crate) struct LoadResult {
    pub failing: Vec<Overhang>,
    /// Overhangs skipped because of the caps.
    pub skipped: u32,
    /// Runs visited by the overhang searches (the cost of the pass).
    pub runs_visited: usize,
}

#[derive(Clone, Copy)]
struct Run {
    x: i32,
    z: i32,
    y0: i32,
    y1: i32,
    supported: bool,
}

struct Runs<'a, 't> {
    t: &'a Terrain<'t>,
    runs: Vec<Run>,
    index: FxHashMap<(i32, i32, i32), u32>,
}

impl<'a, 't> Runs<'a, 't> {
    fn new(t: &'a Terrain<'t>) -> Self {
        Self {
            t,
            runs: Vec::new(),
            index: FxHashMap::default(),
        }
    }

    /// The run containing the rigid voxel `(x, y, z)`.
    fn containing(&mut self, x: i32, y: i32, z: i32) -> u32 {
        let y0 = self.t.scan_down(x, y, z);
        if let Some(&i) = self.index.get(&(x, z, y0)) {
            return i;
        }
        let y1 = self.t.scan_up(x, y, z);
        let supported = self.t.bottom_supported(x, y0, z);
        let i = self.runs.len() as u32;
        self.runs.push(Run {
            x,
            z,
            y0,
            y1,
            supported,
        });
        self.index.insert((x, z, y0), i);
        i
    }

    /// Appends the runs of column `(x, z)` that overlap `ya..yb`, bottom to top.
    fn overlapping(&mut self, x: i32, z: i32, ya: i32, yb: i32, out: &mut Vec<u32>) {
        let mut y = ya.max(self.t.bounds.min.0.y);
        let yb = yb.min(self.t.bounds.max.0.y);
        while y < yb {
            let p = VoxelPos::new(x, y, z);
            if let Some(cw_voxel::ChunkSlot::Uniform(v)) = self.t.world.slot(p.chunk())
                && self.t.props.class(*v) != Class::Rigid
            {
                y = p.chunk().origin().0.y + CHUNK_SIZE;
                continue;
            }
            if self.t.is_rigid(p.0) {
                let i = self.containing(x, y, z);
                out.push(i);
                y = self.runs[i as usize].y1;
            } else {
                y += 1;
            }
        }
    }
}

/// Root-contact statistics of one overhang.
#[derive(Default)]
struct Roots {
    contacts: u32,
    overlap_sum: f32,
    min_tensile_pa: f32,
    density_sum: f32,
    /// Runs of the overhang that touch a root.
    touching: Vec<u32>,
}

const ORTHOGONAL: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
const DIAGONAL: [(i32, i32); 4] = [(-1, -1), (1, -1), (-1, 1), (1, 1)];
const SQRT_2: f32 = std::f32::consts::SQRT_2;

/// Finds the overhangs around the edited `regions` that exceed their cantilever limit.
pub(crate) fn find_failing_overhangs(
    t: &Terrain<'_>,
    regions: &[VoxelBox],
    limits: LoadLimits,
) -> LoadResult {
    let mut runs = Runs::new(t);
    let mut comp_of: FxHashMap<u32, u32> = FxHashMap::default();
    let mut result = LoadResult::default();
    let mut next_comp = 0u32;
    let mut scratch: Vec<u32> = Vec::new();

    for region in regions {
        for z in region.min.0.z..region.max.0.z {
            for x in region.min.0.x..region.max.0.x {
                scratch.clear();
                runs.overlapping(x, z, region.min.0.y, region.max.0.y, &mut scratch);
                for &seed in &scratch {
                    if runs.runs[seed as usize].supported || comp_of.contains_key(&seed) {
                        continue;
                    }
                    let cid = next_comp;
                    next_comp += 1;
                    analyse_component(t, &mut runs, &mut comp_of, seed, cid, limits, &mut result);
                }
            }
        }
    }
    result
}

fn analyse_component(
    t: &Terrain<'_>,
    runs: &mut Runs<'_, '_>,
    comp_of: &mut FxHashMap<u32, u32>,
    seed: u32,
    cid: u32,
    limits: LoadLimits,
    result: &mut LoadResult,
) {
    // Grow the overhang through unsupported runs, collecting the root contacts.
    let mut comp: Vec<u32> = Vec::new();
    let mut queue: VecDeque<u32> = VecDeque::new();
    let mut roots = Roots {
        min_tensile_pa: f32::INFINITY,
        ..Roots::default()
    };
    let mut found: Vec<u32> = Vec::new();
    comp_of.insert(seed, cid);
    queue.push_back(seed);
    let mut too_big = false;
    let mut voxels = 0usize;
    while let Some(r) = queue.pop_front() {
        comp.push(r);
        let run = runs.runs[r as usize];
        voxels += (run.y1 - run.y0) as usize;
        // An overhang over the body cap is never detached (see the end of this function), so
        // the search can stop here with the same verdict. Above a cave the roof's runs are as
        // tall as the rock is thick, and this bounds an edit's cost by the body cap instead of
        // the run cap.
        if comp.len() > limits.max_runs || voxels > limits.max_voxels {
            too_big = true;
            break;
        }
        let mut touches_root = false;
        for (dx, dz) in ORTHOGONAL {
            found.clear();
            runs.overlapping(run.x + dx, run.z + dz, run.y0, run.y1, &mut found);
            for &n in &found {
                let nr = runs.runs[n as usize];
                if nr.supported {
                    touches_root = true;
                    let lo = run.y0.max(nr.y0);
                    let hi = run.y1.min(nr.y1);
                    let mid = lo + (hi - lo) / 2;
                    let vr = t.world.get(VoxelPos::new(run.x, mid, run.z));
                    let vn = t.world.get(VoxelPos::new(nr.x, mid, nr.z));
                    roots.contacts += 1;
                    roots.overlap_sum += (hi - lo) as f32;
                    roots.min_tensile_pa = roots
                        .min_tensile_pa
                        .min(t.props.tensile_pa(vr))
                        .min(t.props.tensile_pa(vn));
                    roots.density_sum += t.props.density_kg_m3(vr);
                } else if let Entry::Vacant(e) = comp_of.entry(n) {
                    e.insert(cid);
                    queue.push_back(n);
                }
            }
        }
        if touches_root {
            roots.touching.push(r);
        }
    }
    result.runs_visited += comp.len();
    if too_big {
        // Too large to analyse: assumed to be a massive structure that holds.
        result.skipped += 1;
        return;
    }
    if roots.contacts == 0 {
        // Nothing holds it: a floating cluster, which the connectivity pass deals with.
        return;
    }

    let thickness_m = roots.overlap_sum / roots.contacts as f32 * VOXEL_SIZE_M;
    let density = roots.density_sum / roots.contacts as f32;
    let l_max_m = cantilever_l_max_m(roots.min_tensile_pa, thickness_m, density);
    // Quick exit: even a chain of diagonal steps through every run could not exceed the limit.
    if (1.0 + comp.len() as f32 * SQRT_2) * VOXEL_SIZE_M <= l_max_m {
        return;
    }

    // Chamfer distance from the root faces through the overhang's columns.
    let mut dist: FxHashMap<u32, f32> = FxHashMap::default();
    let mut heap: BinaryHeap<Reverse<(u32, u32)>> = BinaryHeap::new();
    for &r in &roots.touching {
        dist.insert(r, 1.0);
        heap.push(Reverse((1.0f32.to_bits(), r)));
    }
    let mut span_voxels = 0.0f32;
    let mut found: Vec<u32> = Vec::new();
    while let Some(Reverse((bits, r))) = heap.pop() {
        let d = f32::from_bits(bits);
        if dist.get(&r).is_some_and(|&best| d > best) {
            continue;
        }
        span_voxels = span_voxels.max(d);
        let run = runs.runs[r as usize];
        for (steps, weight) in [(ORTHOGONAL, 1.0f32), (DIAGONAL, SQRT_2)] {
            for (dx, dz) in steps {
                found.clear();
                runs.overlapping(run.x + dx, run.z + dz, run.y0, run.y1, &mut found);
                for &n in &found {
                    if comp_of.get(&n) != Some(&cid) {
                        continue;
                    }
                    let nd = d + weight;
                    if dist.get(&n).is_none_or(|&best| nd < best) {
                        dist.insert(n, nd);
                        heap.push(Reverse((nd.to_bits(), n)));
                    }
                }
            }
        }
    }
    let span_m = span_voxels * VOXEL_SIZE_M;
    if span_m <= l_max_m {
        return;
    }

    let total: usize = comp
        .iter()
        .map(|&r| (runs.runs[r as usize].y1 - runs.runs[r as usize].y0) as usize)
        .sum();
    if total > limits.max_voxels {
        result.skipped += 1;
        return;
    }
    let mut voxels = Vec::with_capacity(total);
    for &r in &comp {
        let run = runs.runs[r as usize];
        for y in run.y0..run.y1 {
            voxels.push(VoxelPos::new(run.x, y, run.z));
        }
    }
    voxels.sort_unstable();
    result.failing.push(Overhang {
        voxels,
        span_m,
        thickness_m,
        l_max_m,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn granite_metre_slab_holds_about_eleven_metres() {
        let l = cantilever_l_max_m(10.0e6, 1.0, 2700.0);
        assert!((l - 11.2).abs() < 0.1, "L_max = {l}");
    }

    #[test]
    fn thin_sandstone_ledge_holds_far_less() {
        let l = cantilever_l_max_m(5.0e6, 0.2, 2300.0);
        assert!((l - 3.8).abs() < 0.1, "L_max = {l}");
    }

    #[test]
    fn degenerate_inputs_give_zero() {
        assert_eq!(cantilever_l_max_m(0.0, 1.0, 2700.0), 0.0);
        assert_eq!(cantilever_l_max_m(1.0e6, 0.0, 2700.0), 0.0);
        assert_eq!(cantilever_l_max_m(1.0e6, 1.0, 0.0), 0.0);
    }
}
