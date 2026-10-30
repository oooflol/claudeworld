//! Ore bodies: enumerated once per plan cell from the world seed, indexed in a coarse bucket
//! grid, and stamped into chunks by the chunk generator.
//!
//! Every body is a pure function of `(seed, plan cell, ore kind)`, so any chunk sees exactly the
//! bodies that its neighbours see.

use super::strata::Strata;
use crate::data::{OreData, OrePlacement, OreShape, OresData};
use crate::error::WorldgenError;
use crate::noise::stream;
use crate::plan::{FLAG_LAKE, FLAG_OCEAN, FLAG_RIVER, WorldPlan};
use cw_core::rng::{Pcg32, derive_seed};
use cw_data::MaterialRegistry;
use cw_voxel::Voxel;
use rayon::prelude::*;

/// Edge length of a bucket of the spatial index in metres.
const BUCKET_M: f32 = 64.0;

/// One ore body: an ellipsoid in a local frame `(u, g, n)` with semi-axes `(a, b, c)`.
#[derive(Clone, Debug)]
pub struct OreBody {
    /// Index of the ore kind in `ores.ron`.
    pub kind: usize,
    /// Ore material.
    pub voxel: Voxel,
    /// Centre in metres (world coordinates).
    pub centre: [f32; 3],
    /// Unit axis along the strike.
    u: [f32; 3],
    /// Unit axis along the second long axis (dip direction).
    g: [f32; 3],
    /// Unit axis along the thin direction.
    n: [f32; 3],
    /// Semi-axes along `u`, `g`, `n` in metres.
    axes: [f32; 3],
    /// For bodies lying along the beds: scale of the fold displacement they follow.
    conformable_fold_scale: Option<f32>,
    /// Elevation (fold-free) of the centre for conformable bodies.
    base_y: f32,
    /// Conservative horizontal reach from the centre.
    reach_xz: f32,
    /// Vertical extent `[min, max]` in metres.
    pub y_range: [f32; 2],
    /// Mass in kilograms (ellipsoid volume times density).
    pub mass_kg: f64,
}

impl OreBody {
    /// Whether the point (metres) lies inside the body. `fold` is the fold displacement of the
    /// beds at the point's `(x, z)`, used only by conformable bodies.
    #[inline]
    pub fn contains(&self, x: f32, y: f32, z: f32, fold_raw: f32) -> bool {
        let dx = x - self.centre[0];
        let dz = z - self.centre[2];
        let dy = match self.conformable_fold_scale {
            Some(fs) => y - fold_raw * fs - self.base_y,
            None => y - self.centre[1],
        };
        let p = [dx, dy, dz];
        let dot = |a: &[f32; 3]| a[0] * p[0] + a[1] * p[1] + a[2] * p[2];
        let (qu, qg, qn) = (
            dot(&self.u) / self.axes[0],
            dot(&self.g) / self.axes[1],
            dot(&self.n) / self.axes[2],
        );
        qu * qu + qg * qg + qn * qn <= 1.0
    }

    /// Whether the body can touch the horizontal rectangle (metres).
    pub fn overlaps_xz(&self, x0: f32, z0: f32, x1: f32, z1: f32) -> bool {
        self.centre[0] + self.reach_xz >= x0
            && self.centre[0] - self.reach_xz <= x1
            && self.centre[2] + self.reach_xz >= z0
            && self.centre[2] - self.reach_xz <= z1
    }
}

/// The bodies of the world plus a bucket index.
pub struct OreIndex {
    bodies: Vec<OreBody>,
    buckets: Vec<Vec<u32>>,
    buckets_x: usize,
    buckets_z: usize,
    /// Names of the ore kinds, for reporting.
    kind_names: Vec<String>,
}

/// Mass of one ore kind found in the world.
#[derive(Clone, Debug, PartialEq)]
pub struct OreTonnage {
    /// Ore kind name.
    pub name: String,
    /// Material name.
    pub material: String,
    /// Number of bodies.
    pub bodies: usize,
    /// Total mass in tonnes (geometric volume times bulk density).
    pub tonnes: f64,
}

/// Everything needed to decide which materials are hosts.
pub struct OreContext<'a> {
    /// The world plan.
    pub plan: &'a WorldPlan,
    /// Strata for host-rock lookup.
    pub strata: &'a Strata,
    /// Ore definitions.
    pub data: &'a OresData,
    /// Material registry (tags and densities).
    pub registry: &'a MaterialRegistry,
}

impl OreIndex {
    /// Enumerates all bodies.
    pub fn build(ctx: &OreContext<'_>) -> Result<Self, WorldgenError> {
        let plan = ctx.plan;
        let cfg = plan.config();
        let (w, h) = plan.cells();
        let cell = cfg.plan_cell_m;
        let cell_km2 = cell * cell * 1e-6;
        let mut bodies: Vec<OreBody> = Vec::new();
        for (kind, ore) in ctx.data.ores.iter().enumerate() {
            let voxel = ctx
                .registry
                .id_of(&ore.material)
                .map(Voxel::from_material)
                .ok_or_else(|| WorldgenError::UnknownMaterial {
                    file: "ores.ron",
                    name: ore.material.clone(),
                })?;
            let density = ctx
                .registry
                .id_of(&ore.material)
                .and_then(|id| ctx.registry.get(id))
                .map_or(1000.0, |m| m.density_kg_m3);
            let p = (ore.frequency_per_km2 * cell_km2).min(1.0);
            // Rows in parallel, flattened in row order: deterministic for any thread count.
            let rows: Vec<Vec<OreBody>> = (0..h)
                .into_par_iter()
                .map(|j| {
                    let mut out = Vec::new();
                    for i in 0..w {
                        let seed =
                            derive_seed(cfg.seed, &[stream::ORES, (j * w + i) as u64, kind as u64]);
                        let mut rng = Pcg32::from_seed(seed);
                        if rng.next_f32() >= p {
                            continue;
                        }
                        if let Some(b) =
                            make_body(ctx, ore, kind, voxel, density, &mut rng, i, j, cell)
                        {
                            out.push(b);
                        }
                    }
                    out
                })
                .collect();
            bodies.extend(rows.into_iter().flatten());
        }

        let buckets_x = (cfg.size_m.0 / BUCKET_M).ceil() as usize + 1;
        let buckets_z = (cfg.size_m.1 / BUCKET_M).ceil() as usize + 1;
        let mut buckets = vec![Vec::new(); buckets_x * buckets_z];
        for (id, b) in bodies.iter().enumerate() {
            let lo = |c: f32, r: f32| ((c - r) / BUCKET_M).floor().max(0.0) as usize;
            let hi = |c: f32, r: f32, n: usize| {
                (((c + r) / BUCKET_M).floor().max(0.0) as usize).min(n - 1)
            };
            for bz in lo(b.centre[2], b.reach_xz)..=hi(b.centre[2], b.reach_xz, buckets_z) {
                for bx in lo(b.centre[0], b.reach_xz)..=hi(b.centre[0], b.reach_xz, buckets_x) {
                    buckets[bz * buckets_x + bx].push(id as u32);
                }
            }
        }
        Ok(Self {
            bodies,
            buckets,
            buckets_x,
            buckets_z,
            kind_names: ctx.data.ores.iter().map(|o| o.name.clone()).collect(),
        })
    }

    /// All bodies.
    pub fn bodies(&self) -> &[OreBody] {
        &self.bodies
    }

    /// Bodies whose horizontal reach overlaps the rectangle (metres), without duplicates, in
    /// ascending id order.
    pub fn query(&self, x0: f32, z0: f32, x1: f32, z1: f32) -> Vec<&OreBody> {
        let bx0 = ((x0 / BUCKET_M).floor().max(0.0) as usize).min(self.buckets_x - 1);
        let bx1 = ((x1 / BUCKET_M).floor().max(0.0) as usize).min(self.buckets_x - 1);
        let bz0 = ((z0 / BUCKET_M).floor().max(0.0) as usize).min(self.buckets_z - 1);
        let bz1 = ((z1 / BUCKET_M).floor().max(0.0) as usize).min(self.buckets_z - 1);
        let mut ids: Vec<u32> = Vec::new();
        for bz in bz0..=bz1 {
            for bx in bx0..=bx1 {
                ids.extend_from_slice(&self.buckets[bz * self.buckets_x + bx]);
            }
        }
        ids.sort_unstable();
        ids.dedup();
        ids.into_iter()
            .map(|i| &self.bodies[i as usize])
            .filter(|b| b.overlaps_xz(x0, z0, x1, z1))
            .collect()
    }

    /// Totals per ore kind.
    pub fn tonnage(&self, data: &OresData) -> Vec<OreTonnage> {
        let mut out: Vec<OreTonnage> = data
            .ores
            .iter()
            .zip(&self.kind_names)
            .map(|(o, n)| OreTonnage {
                name: n.clone(),
                material: o.material.clone(),
                bodies: 0,
                tonnes: 0.0,
            })
            .collect();
        for b in &self.bodies {
            out[b.kind].bodies += 1;
            out[b.kind].tonnes += b.mass_kg / 1000.0;
        }
        out
    }
}

fn lerp(r: (f32, f32), t: f32) -> f32 {
    r.0 + (r.1 - r.0) * t
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
    [v[0] / l, v[1] / l, v[2] / l]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[allow(clippy::too_many_arguments)]
fn make_body(
    ctx: &OreContext<'_>,
    ore: &OreData,
    kind: usize,
    voxel: Voxel,
    density_kg_m3: f32,
    rng: &mut Pcg32,
    i: usize,
    j: usize,
    cell: f32,
) -> Option<OreBody> {
    let plan = ctx.plan;
    let x = (i as f32 + rng.next_f32()) * cell;
    let z = (j as f32 + rng.next_f32()) * cell;
    let surface = plan.height_m(x, z);
    let flags = plan.flags_at(x, z);
    if flags & (FLAG_OCEAN | FLAG_RIVER | FLAG_LAKE) != 0 {
        return None;
    }
    let prov = usize::from(plan.rock_id(x, z));
    let fs = ctx.strata.fold_scale(prov);
    let fold_c = ctx.strata.fold_raw_m(x, z) * fs;
    let y0 = match ore.placement {
        OrePlacement::Contact => ctx.strata.contact_m(prov)? + fold_c,
        OrePlacement::DepthBelowSurface(lo, hi) => surface - lerp((lo, hi), rng.next_f32()),
    };
    if y0 < 4.0 || y0 > plan.config().height_m - 4.0 {
        return None;
    }
    // Host rock at the centre must carry one of the host tags.
    let rock = ctx.strata.rock(prov, y0 - fold_c);
    let host = ctx
        .registry
        .get(rock.material())
        .is_some_and(|m| m.tags.iter().any(|t| ore.host_tags.contains(t)));
    if !host {
        return None;
    }

    let a = lerp(ore.size_m, rng.next_f32());
    let aspect = 0.55 + 0.45 * rng.next_f32();
    let thickness = lerp(ore.thickness_m, rng.next_f32());
    let azimuth = rng.next_f32() * std::f32::consts::PI;
    let u = [azimuth.cos(), 0.0, azimuth.sin()];
    let v = [-azimuth.sin(), 0.0, azimuth.cos()];
    let dip = (55.0 + 30.0 * rng.next_f32()).to_radians();
    let (g, n, axes, conformable) = match ore.shape {
        OreShape::Lens | OreShape::Seam => {
            (v, [0.0, 1.0, 0.0], [a, a * aspect, thickness * 0.5], true)
        }
        OreShape::Vein => {
            let g = normalize([v[0] * dip.cos(), -dip.sin(), v[2] * dip.cos()]);
            (
                g,
                normalize(cross(u, g)),
                [a, a * 0.7 * aspect, thickness * 0.5],
                false,
            )
        }
    };
    let reach = axes[0].max(axes[1]) + axes[2] + 1.0;
    // A conformable body follows the folded beds, which stray at most the fold amplitude.
    let fold_pad = if conformable {
        ctx.strata.max_fold_m() * fs * 1.05
    } else {
        0.0
    };
    let (y_lo, y_hi) = (y0 - reach - fold_pad, y0 + reach + fold_pad);
    let volume_m3 = 4.0 / 3.0
        * std::f64::consts::PI
        * f64::from(axes[0])
        * f64::from(axes[1])
        * f64::from(axes[2]);
    Some(OreBody {
        kind,
        voxel,
        centre: [x, y0, z],
        u,
        g,
        n,
        axes,
        conformable_fold_scale: conformable.then_some(fs),
        base_y: y0 - fold_c,
        reach_xz: reach,
        y_range: [y_lo, y_hi],
        mass_kg: volume_m3 * f64::from(density_kg_m3),
    })
}
