//! Growing the branching skeleton of a plant.
//!
//! Axes are polylines of short segments. At nodes along an axis, whorls of child axes leave at
//! the species' branch angle; each segment is bent by gravitropism, wind and random curviness.
//! Radii come from a bottom-up pass of the pipe model.

use crate::env::{EnvFactors, Params};
use cw_core::glam::Vec3;
use cw_core::rng::Pcg32;
use cw_data::{GrowthForm, PlantMorphology};
use std::f32::consts::TAU;

/// Hard cap on segments, so a pathological species cannot run away.
const MAX_SEGMENTS: usize = 60_000;
/// Shortest child axis worth growing, m.
const MIN_CHILD_M: f32 = 0.12;
/// Radius gain per segment along an unbranched run (a gentle taper).
const TAPER: f32 = 1.03;
/// Share of the trunk height over which the root flare fades out.
const FLARE_SPAN: f32 = 0.15;
/// Golden angle, radians: the phyllotaxis step of alternate branches.
const GOLDEN_RAD: f32 = 2.399_963;

/// One straight piece of a branch, a tapered capsule from `start_m` to `end_m`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BranchSegment {
    /// Lower end, m, relative to the base of the plant (y up).
    pub start_m: Vec3,
    /// Upper end, m.
    pub end_m: Vec3,
    /// Radius at the start, m.
    pub r0_m: f32,
    /// Radius at the end, m (never above `r0_m`).
    pub r1_m: f32,
    /// Branching order: 0 trunk or main stem, 1 primary branch, and so on.
    pub order: u8,
    /// Whether this is the last segment of its axis (it bears a tuft of leaves).
    pub is_terminal: bool,
}

/// The branch structure of one plant.
#[derive(Clone, Debug, PartialEq)]
pub struct PlantSkeleton {
    /// Segments; every segment comes after the one it grows from.
    pub segments: Vec<BranchSegment>,
    /// Height of the lowest live branch, m.
    pub crown_base_m: f32,
    /// Height of the highest point, m.
    pub height_m: f32,
    /// Health used to grow it (0..=1); scales the fill of the foliage.
    pub vigor: f32,
}

struct Builder<'a> {
    m: &'a PlantMorphology,
    p: &'a Params,
    rng: Pcg32,
    segs: Vec<BranchSegment>,
    /// For each segment, the segment it grows from.
    parents: Vec<Option<usize>>,
}

impl Builder<'_> {
    fn jitter(&mut self) -> f32 {
        self.rng.next_f32() * 2.0 - 1.0
    }

    /// Bends `dir` for one segment of an axis of `order`.
    fn bend(&mut self, dir: Vec3, order: u8, above_crown_base: bool) -> Vec3 {
        let m = self.m;
        let w = f32::from(order) / f32::from(m.branch_order_max.max(1));
        let mut d = dir;
        if order == 0 {
            d.y += 0.12; // stems stand up
        } else {
            d.y += m.gravitropism * 0.22 * w.max(0.3);
        }
        let mut amp = m.curviness * 0.35;
        if order == 0 && above_crown_base {
            amp *= 1.0 + 2.0 * (1.0 - self.p.apical); // a forking leader wanders
        }
        d += Vec3::new(self.jitter(), self.jitter(), self.jitter()) * amp;
        let lean = 0.15 * (0.3 + 0.7 * w);
        d += Vec3::new(self.p.wind.x, 0.0, self.p.wind.y) * lean;
        d.try_normalize().unwrap_or(Vec3::Y)
    }

    /// Direction at `angle` rad from `axis`, turned `azimuth` rad around it.
    fn deflect(axis: Vec3, angle: f32, azimuth: f32) -> Vec3 {
        let u = axis.any_orthonormal_vector();
        let v = axis.cross(u);
        let side = u * azimuth.cos() + v * azimuth.sin();
        (axis * angle.cos() + side * angle.sin()).normalize_or(Vec3::Y)
    }

    /// Grows one axis of `length` m from `start` and its side axes. `spawn_from` is the distance
    /// along the axis at which side branches begin.
    fn axis(
        &mut self,
        parent: Option<usize>,
        start: Vec3,
        mut dir: Vec3,
        length: f32,
        order: u8,
        spawn_from: f32,
    ) {
        let m = self.m;
        let n = ((length / if order == 0 { 0.4 } else { 0.3 }).ceil() as usize).max(1);
        let seg_len = length / n as f32;
        let spacing = 1.0 / m.branch_density_per_m;
        let whorl = if order == 0 {
            m.whorl_count
        } else {
            m.whorl_count.min(2)
        };
        let step = match whorl {
            1 => GOLDEN_RAD,
            w => TAU / f32::from(w) * 0.5,
        };
        let (mut pos, mut prev, mut dist, mut next_node) = (start, parent, 0.0, spawn_from);
        let mut phi = self.rng.next_f32() * TAU;
        for i in 0..n {
            if self.segs.len() >= MAX_SEGMENTS {
                return;
            }
            dir = self.bend(dir, order, dist >= self.p.crown_base_m);
            let end = pos + dir * seg_len;
            let idx = self.segs.len();
            self.segs.push(BranchSegment {
                start_m: pos,
                end_m: end,
                r0_m: 0.0,
                r1_m: 0.0,
                order,
                is_terminal: i + 1 == n,
            });
            self.parents.push(prev);
            (prev, pos, dist) = (Some(idx), end, dist + seg_len);
            if i + 1 < n && order < self.p.orders && dist >= next_node {
                next_node = dist + spacing;
                phi += step;
                for k in 0..whorl {
                    let az = phi + TAU * f32::from(k) / f32::from(whorl);
                    self.child(idx, end, dir, length, dist, order, az);
                }
            }
        }
    }

    /// Grows a side axis from the end of segment `parent`.
    #[allow(clippy::too_many_arguments)]
    fn child(
        &mut self,
        parent: usize,
        at: Vec3,
        dir: Vec3,
        length: f32,
        dist: f32,
        order: u8,
        az: f32,
    ) {
        let m = self.m;
        let top = order == 0;
        let mut angle = m.branch_angle_deg.to_radians() * (1.0 + 0.3 * self.jitter());
        let mut len = m.branch_length_ratio * (length - dist) * (1.0 + 0.15 * self.jitter());
        if top {
            angle *= (1.0 - 0.3 * dist / length) * self.p.spread;
            len *= self.p.spread * (1.0 + 0.5 * (1.0 - self.p.apical));
        }
        if len < MIN_CHILD_M {
            return;
        }
        let d = Self::deflect(dir, angle, az);
        self.axis(Some(parent), at, d, len, order + 1, 0.15 * len);
    }

    /// Grows the stems of the plant according to its form.
    fn grow(&mut self) {
        let (m, p) = (self.m, self.p);
        match m.form {
            GrowthForm::Tree => {
                let sweep = Vec3::new(-p.slope.x, 0.0, -p.slope.y) * 0.4;
                self.axis(
                    None,
                    Vec3::ZERO,
                    (Vec3::Y + sweep).normalize(),
                    p.height_m,
                    0,
                    p.crown_base_m,
                );
            }
            GrowthForm::Shrub => {
                let stems = 3 + ((1.0 - p.apical) * 3.0).round() as u32;
                for k in 0..stems {
                    let az = TAU * k as f32 / stems as f32 + self.jitter() * 0.3;
                    let tilt = m.branch_angle_deg.to_radians() * 0.35;
                    let dir = Self::deflect(Vec3::Y, tilt, az);
                    let len = p.height_m * (0.75 + 0.25 * self.rng.next_f32());
                    self.axis(None, Vec3::ZERO, dir, len, 0, p.crown_base_m * 0.3);
                }
            }
            GrowthForm::Herb => {
                let stub = (0.06 * p.height_m).max(0.05);
                self.axis(None, Vec3::ZERO, Vec3::Y, stub, 0, f32::MAX);
                let top = self.segs[0].end_m;
                let n = (m.branch_density_per_m * p.height_m)
                    .round()
                    .clamp(5.0, 24.0) as u32;
                for k in 0..n {
                    let az = k as f32 * GOLDEN_RAD;
                    let angle = m.branch_angle_deg.to_radians() * (1.0 + 0.3 * self.jitter());
                    let len = p.height_m * (0.8 + 0.2 * self.rng.next_f32());
                    let d = Self::deflect(Vec3::Y, angle, az);
                    self.axis(Some(0), top, d, len, 1, 0.15 * len);
                }
            }
        }
    }

    /// Pipe-model radii (bottom-up) and the root flare.
    fn radii(&mut self) {
        let p_exp = self.m.pipe_exponent;
        let twig = self.m.twig_radius_m;
        let mut child_sum = vec![0.0_f32; self.segs.len()];
        for i in (0..self.segs.len()).rev() {
            let (r0, r1) = if child_sum[i] > 0.0 {
                let r1 = child_sum[i].powf(1.0 / p_exp);
                (r1 * TAPER, r1)
            } else {
                (twig, twig * 0.7)
            };
            let seg = &mut self.segs[i];
            (seg.r0_m, seg.r1_m) = (r0.max(r1), r1);
            if let Some(par) = self.parents[i] {
                child_sum[par] += r0.max(r1).powf(p_exp);
            }
        }
        let span = FLARE_SPAN * self.p.height_m;
        let flare =
            |y: f32| 1.0 + (self.m.root_flare - 1.0) * (1.0 - y / span).clamp(0.0, 1.0).powi(2);
        let flares: Vec<(f32, f32)> = self
            .segs
            .iter()
            .map(|s| (flare(s.start_m.y), flare(s.end_m.y)))
            .collect();
        for (s, (f0, f1)) in self.segs.iter_mut().zip(flares) {
            if s.order == 0 && self.m.form == GrowthForm::Tree {
                s.r0_m *= f0;
                s.r1_m = (s.r1_m * f1).min(s.r0_m);
            }
        }
    }
}

/// Grows the skeleton of a plant of `morph` at growth stage `growth_t` (0..=1) in `env`.
///
/// Monotonic in `growth_t`: height follows `growth_t^0.85`, higher branching orders unlock with
/// age and the radii (from the pipe model over the active branches) only grow.
pub fn generate_skeleton(
    morph: &PlantMorphology,
    seed: u64,
    growth_t: f32,
    env: EnvFactors,
) -> PlantSkeleton {
    let p = Params::new(morph, growth_t, &env);
    let mut b = Builder {
        m: morph,
        p: &p,
        rng: Pcg32::from_seed(seed),
        segs: Vec::new(),
        parents: Vec::new(),
    };
    b.grow();
    b.radii();
    let height_m = b.segs.iter().map(|s| s.end_m.y).fold(0.0, f32::max);
    PlantSkeleton {
        segments: b.segs,
        crown_base_m: p.crown_base_m,
        height_m,
        vigor: p.vigor,
    }
}
