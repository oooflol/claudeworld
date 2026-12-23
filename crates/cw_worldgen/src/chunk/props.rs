//! Physical scatter props (ADR 0009): boulders that are voxels.
//!
//! The rules with `physical` in `scatter.ron` are placed here, from the world *plan* (surface
//! height, slope, water level, cliff mask and the surface material of the column) with a hash of
//! `(seed, rule, cell)` and no voxel reads. A prop is therefore a pure function of the seed: every
//! chunk it overlaps stamps the identical prop, and [`PlanChunkSource::props_in_chunk`] gives the
//! same list for drawing at any time (after a load too) without generating voxels.
//!
//! Stamping ([`stamp_props`]) runs after everything else in a chunk: the cells inside the prop's
//! polytope above its ground row get the prop material, those at or below it only where they are
//! air (the downhill side). The renderer's proxy test checks exactly that state.

use super::{CS, PlanChunkSource};
use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::ChunkPos;
use cw_core::glam::{IVec3, Quat, Vec3};
use cw_core::ids::MaterialId;
use cw_data::{FACETED_ROCK_VARIANTS, PropStamp, ResolvedScatterRule};
use cw_voxel::Voxel;
use std::f32::consts::TAU;

/// Stream tags of the hashes that place the props.
const PROP_CELL_TAG: u64 = 0x7072_6f70_0001;
const PROP_SHAPE_TAG: u64 = 0x7072_6f70_0002;
/// Edge of a placement cell in voxels (0.4 m, as the renderer's clutter).
const CELL_VOXELS: i32 = 4;
/// Cells per chunk edge.
const CELLS: i32 = CHUNK_SIZE / CELL_VOXELS;
/// Area of one placement cell, m^2.
const CELL_AREA_M2: f32 = (CELL_VOXELS as f32 * VOXEL_SIZE_M) * (CELL_VOXELS as f32 * VOXEL_SIZE_M);
/// Horizontal distance over which the local slope is measured, m (as the renderer: +-0.4 m).
const SLOPE_SPAN_M: f32 = 0.4;
/// Slopes steeper than this count as a steep face for `near_steep_m` (degrees).
const STEEP_DEG: f32 = 50.0;
/// Free space kept between a prop and the trunk axis of a tree, beyond the prop's radius, m.
const TREE_CLEARANCE_M: f32 = 0.8;
/// Cliff mask above which the ground counts as a cliff face (no boulder rests on it).
const CLIFF_MASK_MAX: f32 = 0.02;

/// One physical prop: where it is, its stamp and what it is made of.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PropSpawn {
    /// Index of the rule in the scatter registry (file order).
    pub rule: usize,
    /// Shape and transform of the stamp.
    pub stamp: PropStamp,
    /// Material of the stamped voxels.
    pub material: MaterialId,
    /// Voxel row of the ground surface under the prop's anchor (the topmost solid voxel before
    /// stamping): cells above it are the prop material, cells at or below it are solid.
    pub ground_j: i32,
    /// Deterministic per-prop seed (colour variation).
    pub seed: u32,
}

impl PropSpawn {
    /// The cells that can be inside, `(min inclusive, max exclusive)`.
    pub fn cell_bounds(&self) -> (IVec3, IVec3) {
        self.stamp.cell_bounds()
    }
}

/// Maps a hash to `[0, 1)`.
fn unit(h: u64) -> f32 {
    ((h >> 11) as f64 / (1u64 << 53) as f64) as f32
}

/// The physical rules with their index in the scatter file.
pub(super) struct PropsRt {
    rules: Vec<(usize, ResolvedScatterRule)>,
    /// Largest horizontal reach of any prop from its anchor, voxels.
    reach_voxels: i32,
}

impl PropsRt {
    /// Keeps the physical rules of `resolved` (file order).
    pub(super) fn new(resolved: Vec<ResolvedScatterRule>) -> Self {
        let rules: Vec<(usize, ResolvedScatterRule)> = resolved
            .into_iter()
            .enumerate()
            .filter(|(_, r)| r.is_physical())
            .collect();
        // A rock is at most 1.1 x squash / 2 of its scale from its axis, plus the tilt.
        let max_scale = rules
            .iter()
            .map(|(_, r)| r.rule.scale_range.1)
            .fold(0.0f32, f32::max);
        Self {
            rules,
            reach_voxels: (max_scale * 0.75 / VOXEL_SIZE_M).ceil() as i32 + 2,
        }
    }
}

impl PlanChunkSource {
    /// The physical props anchored in chunk column `(cx, cz)`, ordered by rule, then cell row,
    /// then cell column. A pure function of the seed and the plan.
    pub fn props_in_chunk(&self, cx: i32, cz: i32) -> Vec<PropSpawn> {
        let mut out = Vec::new();
        let seed = self.plan.config().seed;
        let size = self.plan.config().size_m;
        for (ri, resolved) in &self.props.rules {
            let rule = &resolved.rule;
            let chance = (rule.density_per_100m2 * CELL_AREA_M2 / 100.0).min(1.0);
            for j in 0..CELLS {
                for i in 0..CELLS {
                    let (gx, gz) = (cx * CELLS + i, cz * CELLS + j);
                    let roll = cw_core::rng::derive_seed(
                        seed,
                        &[PROP_CELL_TAG, *ri as u64, gx as u64, gz as u64],
                    );
                    if unit(roll) >= chance {
                        continue;
                    }
                    let shape = cw_core::rng::derive_seed(
                        seed,
                        &[PROP_SHAPE_TAG, *ri as u64, gx as u64, gz as u64],
                    );
                    let vx = gx * CELL_VOXELS + (shape & 3) as i32;
                    let vz = gz * CELL_VOXELS + ((shape >> 2) & 3) as i32;
                    let (xm, zm) = (
                        (vx as f32 + 0.5) * VOXEL_SIZE_M,
                        (vz as f32 + 0.5) * VOXEL_SIZE_M,
                    );
                    if xm < 0.0 || zm < 0.0 || xm >= size.0 || zm >= size.1 {
                        continue;
                    }
                    if let Some(p) = self.place_prop(*ri, resolved, (vx, vz), shape) {
                        out.push(p);
                    }
                }
            }
        }
        out
    }

    /// The props of the 3 x 3 chunk columns around `(cx, cz)` whose cells reach into it, in the
    /// order of their columns (z, then x) and then of [`Self::props_in_chunk`].
    pub(super) fn props_near(&self, cx: i32, cz: i32) -> Vec<PropSpawn> {
        if self.props.rules.is_empty() {
            return Vec::new();
        }
        let cs = CS as i32;
        let (x0, z0) = (cx * cs, cz * cs);
        let mut out = Vec::new();
        let r = self.props.reach_voxels.div_euclid(cs) + 1;
        for dz in -r..=r {
            for dx in -r..=r {
                for p in self.props_in_chunk(cx + dx, cz + dz) {
                    let (lo, hi) = p.cell_bounds();
                    if lo.x < x0 + cs && hi.x > x0 && lo.z < z0 + cs && hi.z > z0 {
                        out.push(p);
                    }
                }
            }
        }
        out
    }

    /// Checks the terrain rules of one candidate at voxel column `(vx, vz)` and builds it.
    fn place_prop(
        &self,
        ri: usize,
        resolved: &ResolvedScatterRule,
        (vx, vz): (i32, i32),
        shape: u64,
    ) -> Option<PropSpawn> {
        let rule = &resolved.rule;
        let material = resolved.physical_material?;
        let u = |k: u64| unit(cw_core::rng::derive_seed(shape, &[k]));
        let (jx, jz) = ((u(2) - 0.5) * 0.3, (u(3) - 0.5) * 0.3);
        let (xm, zm) = (
            (vx as f32 + 0.5) * VOXEL_SIZE_M + jx,
            (vz as f32 + 0.5) * VOXEL_SIZE_M + jz,
        );
        let sf = self.surface(xm, zm);
        // Dry ground, no cliff face.
        if !sf.wl.is_nan() && sf.wl >= sf.h_m - 0.05 {
            return None;
        }
        if sf.ter.mask > CLIFF_MASK_MAX {
            return None;
        }
        let pos = ChunkPos::new(vx.div_euclid(CHUNK_SIZE), 0, vz.div_euclid(CHUNK_SIZE));
        let col = self.column(
            pos,
            vx.rem_euclid(CHUNK_SIZE) as usize,
            vz.rem_euclid(CHUNK_SIZE) as usize,
        );
        if col.water_j > col.top_j {
            return None;
        }
        // The material of the topmost solid voxel.
        let n = usize::from(col.layer_count);
        let ground = if n > 0 {
            col.layers[0].1
        } else {
            let mut bounds = Vec::new();
            let province = usize::from(col.province);
            self.strata
                .bounds_into(province, col.variation, &mut bounds);
            self.strata
                .rock_in(province, &bounds, col.h_m - 0.05 - col.fold_m)
        };
        if resolved
            .surfaces
            .binary_search_by_key(&ground.material().index(), |id| id.index())
            .is_err()
        {
            return None;
        }
        // Local slope of the plan surface.
        let h = |dx: f32, dz: f32| self.surface(xm + dx, zm + dz).h_m;
        let span = 2.0 * SLOPE_SPAN_M;
        let (dhdx, dhdz) = (
            (h(SLOPE_SPAN_M, 0.0) - h(-SLOPE_SPAN_M, 0.0)) / span,
            (h(0.0, SLOPE_SPAN_M) - h(0.0, -SLOPE_SPAN_M)) / span,
        );
        let normal = Vec3::new(-dhdx, 1.0, -dhdz).normalize();
        let slope_deg = normal.y.clamp(-1.0, 1.0).acos().to_degrees();
        if slope_deg < rule.slope_range_deg.0 || slope_deg > rule.slope_range_deg.1 {
            return None;
        }
        if let Some(r) = rule.near_water_m
            && !ring_any(xm, zm, r, 8, |x, z| {
                let wl = self.plan.water_level_m(x, z);
                !wl.is_nan() && wl >= sf.h_m - 1.0
            })
        {
            return None;
        }
        if let Some(r) = rule.near_steep_m {
            let tan_steep = STEEP_DEG.to_radians().tan();
            let steep = ring_any(xm, zm, r, 12, |x, z| {
                let d = (x - xm).hypot(z - zm);
                self.surface(x, z).h_m - sf.h_m > (d * tan_steep).max(1.5)
            });
            if !steep {
                return None;
            }
        }
        let scale = rule.scale_range.0 + (rule.scale_range.1 - rule.scale_range.0) * u(4);
        if self.tree_trunk_near(xm, zm, scale * 0.6 + TREE_CLEARANCE_M) {
            return None;
        }
        let up = Vec3::Y.lerp(normal, rule.align_to_normal).normalize();
        let rot = Quat::from_rotation_arc(Vec3::Y, up) * Quat::from_rotation_y(u(5) * TAU);
        let top_y = (col.top_j + 1) as f32 * VOXEL_SIZE_M;
        let base = Vec3::new(xm, top_y, zm) - up * (rule.sink_m * scale);
        Some(PropSpawn {
            rule: ri,
            stamp: PropStamp {
                shape: rule.physical.as_ref()?.stamp,
                variant: ((shape >> 40) % FACETED_ROCK_VARIANTS as u64) as u8,
                pos_m: base.to_array(),
                rot: rot.to_array(),
                scale,
            },
            material,
            ground_j: col.top_j,
            seed: (shape >> 32) as u32 ^ shape as u32,
        })
    }
}

/// Whether `f(x, z)` holds on a ring of `dirs` points at one third, two thirds and the full
/// radius `radius_m` around (`cx`, `cz`), metres.
fn ring_any(cx: f32, cz: f32, radius_m: f32, dirs: usize, f: impl Fn(f32, f32) -> bool) -> bool {
    (1..=3).any(|ring| {
        let r = radius_m * ring as f32 / 3.0;
        (0..dirs).any(|k| {
            let a = k as f32 / dirs as f32 * TAU;
            f(cx + a.cos() * r, cz + a.sin() * r)
        })
    })
}

/// Stamps `props` (in order) into the chunk buffer `buf` of chunk `pos`, laid out `[z][x][y]`:
/// inside cells above a prop's ground row become its material, inside cells at or below it only
/// where they are air.
pub(super) fn stamp_props(props: &[PropSpawn], pos: ChunkPos, buf: &mut [Voxel]) {
    let cs = CS as i32;
    let origin = pos.0 * cs;
    for p in props {
        let (lo, hi) = p.cell_bounds();
        let lo = lo.max(origin);
        let hi = hi.min(origin + IVec3::splat(cs));
        if lo.cmpge(hi).any() {
            continue;
        }
        let v = Voxel::from_material(p.material);
        for z in lo.z..hi.z {
            for x in lo.x..hi.x {
                for y in lo.y..hi.y {
                    let c = IVec3::new(x, y, z);
                    if !p.stamp.contains_cell(c) {
                        continue;
                    }
                    let l = c - origin;
                    let at = (l.z * cs + l.x) as usize * CS + l.y as usize;
                    if y > p.ground_j || buf[at].is_air() {
                        buf[at] = v;
                    }
                }
            }
        }
    }
}

/// How far a prop reaches above its ground row, voxels (for the "all air" test of a chunk).
pub(super) fn top_cell(p: &PropSpawn) -> i32 {
    p.cell_bounds().1.y - 1
}
