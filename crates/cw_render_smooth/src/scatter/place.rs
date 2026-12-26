//! Placement of the render-only scatter of one chunk.
//!
//! Each chunk is split into 0.4 m cells; per rule a cell rolls a hash of its jittered column *and
//! the height of the surface voxel in it*, so digging the supporting voxel changes the roll and
//! the item is gone after the re-mesh (it never floats). A cell that passes the roll and every
//! predicate of its rule places one item and, for a clumping rule, the rest of its clump around
//! it: each member finds its own ground, slope and water, so none floats or drowns.
//!
//! Hanging vines are the exception: they look for an edge over open air instead of ground (see
//! `hanging`).
//!
//! Predicates read the voxels (surface material, slope, water, steep faces, wood and rock) and
//! the tree grid ([`ScatterCanopy`]: shade under a crown, trunks nearby). Wood and rock also
//! count the logs, snags and boulders placed by earlier rules in the same chunk. Everything is a
//! pure function of the voxels, the rules and the trees, so the result does not depend on thread
//! count or meshing order.

mod hanging;

use super::{
    BOULDER_VARIANTS, MESH_BERRY, MESH_LOG, MESH_SNAG, ScatterCanopy, ScatterPoint, hash, look,
    unit,
};
use crate::foliage_season::SeasonLook;
use crate::foliage_tex::STYLE_COUNT;
use crate::mesher::MaterialTable;
use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::{IVec3, Quat, Vec2, Vec3};
use cw_data::{ResolvedScatterRule, ScatterKind, ScatterRule};
use cw_voxel::{Chunk, ChunkSlot, VoxelRead};
use std::collections::BTreeMap;
use std::f32::consts::TAU;

/// Edge of a placement cell in voxels (0.4 m).
const CELL_VOXELS: i32 = 4;
/// Cells per chunk edge.
const CELLS: i32 = CHUNK_SIZE / CELL_VOXELS;
/// Area of one placement cell, m^2.
const CELL_AREA_M2: f32 = (CELL_VOXELS as f32 * VOXEL_SIZE_M) * (CELL_VOXELS as f32 * VOXEL_SIZE_M);
/// Slopes steeper than this count as a steep face for `near_steep_m` (degrees).
const STEEP_DEG: f32 = 50.0;
/// Items keep at least this far out of a trunk, m.
const TRUNK_CLEARANCE_M: f32 = 0.15;
/// Length of a fallen log at scale 1, m (its mesh lies along +x from the base).
const LOG_LENGTH_M: f32 = 4.0;
/// Logs below this size multiplier are sticks: they fade out as close as the floor clutter.
const STICK_MAX_SCALE: f32 = 0.4;
/// Farthest fade distance of a stick, m.
const STICK_CULL_M: f32 = 45.0;
/// How far up a column is searched for wood or a rising rock face, voxels.
const FACE_SCAN_VOXELS: i32 = 8;

fn srgb_to_linear(c: u8) -> f32 {
    let c = f32::from(c) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Reads the voxel columns around a point.
struct Ground<'a, W: ?Sized> {
    world: &'a W,
    table: &'a MaterialTable,
}

impl<W: VoxelRead + ?Sized> Ground<'_, W> {
    fn index(&self, x: i32, y: i32, z: i32) -> usize {
        self.world.get(VoxelPos::new(x, y, z)).material().index()
    }

    fn solid(&self, p: VoxelPos) -> bool {
        self.table.entry(self.index(p.0.x, p.0.y, p.0.z)).solid
    }

    /// Whether a voxel of `chunk`, given in world coordinates, is solid (without looking up the
    /// chunk again: for scans along its columns).
    fn solid_in(&self, chunk: &Chunk, x: i32, y: i32, z: i32) -> bool {
        let local = (IVec3::new(x, y, z) & IVec3::splat(CHUNK_SIZE - 1)).as_uvec3();
        self.table.entry(chunk.get(local).material().index()).solid
    }

    fn liquid(&self, x: i32, y: i32, z: i32) -> bool {
        self.table.entry(self.index(x, y, z)).liquid
    }

    /// Top of the ground in column (`x`, `z`): the first solid voxel with a non-solid voxel
    /// above it, searched outwards from `y_hint` within `range` voxels (nearest first).
    fn top(&self, x: i32, z: i32, y_hint: i32, range: i32) -> Option<i32> {
        for d in 0..=range {
            for y in [y_hint + d, y_hint - d] {
                if self.solid(VoxelPos::new(x, y, z)) && !self.solid(VoxelPos::new(x, y + 1, z)) {
                    return Some(y);
                }
                if d == 0 {
                    break;
                }
            }
        }
        None
    }

    /// Whether a liquid voxel stands near the ground level in column (`x`, `z`).
    fn water_near_level(&self, x: i32, z: i32, y: i32) -> bool {
        (-10..=3).any(|d| self.liquid(x, y + d, z))
    }

    /// Whether wood stands in column (`x`, `z`) just above ground level `y` (a trunk or stump).
    fn wood_above(&self, x: i32, z: i32, y: i32) -> bool {
        (1..=FACE_SCAN_VOXELS / 2).any(|d| self.table.is_wood(self.index(x, y + d, z)))
    }

    /// Whether column (`x`, `z`) shows rock near ground level `y`: rock at its top, or a rock
    /// face or boulder rising above the level.
    fn rock_at(&self, x: i32, z: i32, y: i32) -> bool {
        let top_rock = self
            .top(x, z, y, 12)
            .is_some_and(|t| self.table.is_rock(self.index(x, t, z)));
        top_rock
            || (1..=FACE_SCAN_VOXELS)
                .step_by(2)
                .any(|d| self.table.is_rock(self.index(x, y + d, z)))
    }
}

/// Chunk-local scan from the top: the surface voxel row of column (`x`, `z`) inside chunk `pos`.
fn surface_in_chunk<W: VoxelRead + ?Sized>(
    g: &Ground<W>,
    (pos, chunk): (ChunkPos, &Chunk),
    x: i32,
    z: i32,
) -> Option<i32> {
    let y0 = pos.0.y * CHUNK_SIZE;
    for y in (y0..y0 + CHUNK_SIZE).rev() {
        if g.solid_in(chunk, x, y, z) {
            return (!g.solid(VoxelPos::new(x, y + 1, z))).then_some(y);
        }
    }
    None
}

/// The ground around a surface voxel: slope from the surface at +-4 voxels (0.4 m).
struct Site {
    dhdx: f32,
    dhdz: f32,
    normal: Vec3,
    slope_deg: f32,
}

fn site<W: VoxelRead + ?Sized>(g: &Ground<W>, wx: i32, wy: i32, wz: i32) -> Option<Site> {
    const S: i32 = 4;
    let h = |x: i32, z: i32| g.top(x, z, wy, 12).map(|y| (y + 1) as f32 * VOXEL_SIZE_M);
    let (hxp, hxm, hzp, hzm) = (
        h(wx + S, wz)?,
        h(wx - S, wz)?,
        h(wx, wz + S)?,
        h(wx, wz - S)?,
    );
    let span = 2.0 * S as f32 * VOXEL_SIZE_M;
    let (dhdx, dhdz) = ((hxp - hxm) / span, (hzp - hzm) / span);
    let normal = Vec3::new(-dhdx, 1.0, -dhdz).normalize();
    let slope_deg = normal.y.clamp(-1.0, 1.0).acos().to_degrees();
    Some(Site {
        dhdx,
        dhdz,
        normal,
        slope_deg,
    })
}

/// What one rule's placement reads.
struct Ctx<'a, W: ?Sized> {
    g: Ground<'a, W>,
    canopy: &'a ScatterCanopy,
    resolved: &'a ResolvedScatterRule,
    ri: usize,
    salt: u32,
}

impl<W: VoxelRead + ?Sized> Ctx<'_, W> {
    fn rule(&self) -> &ScatterRule {
        &self.resolved.rule
    }

    fn allowed_surface(&self, x: i32, y: i32, z: i32) -> bool {
        let m = self.g.index(x, y, z);
        self.resolved
            .surfaces
            .binary_search_by_key(&m, |id| id.index())
            .is_ok()
    }

    /// Whether the voxel column (`x`, `z`) with surface `y` is clear of trunks.
    fn clear_of_trunks(&self, x: i32, y: i32, z: i32) -> bool {
        let (xm, ym, zm) = column_m(x, y, z);
        !self.canopy.in_trunk(xm, ym, zm, TRUNK_CLEARANCE_M) && !self.g.wood_above(x, z, y)
    }
}

/// Centre of the top face of surface voxel (`x`, `y`, `z`), m.
fn column_m(x: i32, y: i32, z: i32) -> (f32, f32, f32) {
    (
        (x as f32 + 0.5) * VOXEL_SIZE_M,
        (y + 1) as f32 * VOXEL_SIZE_M,
        (z as f32 + 0.5) * VOXEL_SIZE_M,
    )
}

/// Scatter items of chunk `pos`: deterministic, one roll per rule and 0.4 m cell (a clump per
/// passing cell for clumping rules). A cell's roll depends on its column and the height of the
/// surface voxel, so removing the supporting voxel re-rolls (and almost always removes) the item.
pub fn collect_scatter<W: VoxelRead + ?Sized>(
    world: &W,
    table: &MaterialTable,
    rules: &[ResolvedScatterRule],
    canopy: &ScatterCanopy,
    pos: ChunkPos,
) -> Vec<ScatterPoint> {
    let chunk = match world.slot(pos) {
        Some(ChunkSlot::Mixed(c)) if !rules.is_empty() => (pos, &**c),
        _ => return Vec::new(),
    };
    let mut out = Vec::new();
    let mut surface_cache: BTreeMap<(i32, i32), Option<i32>> = BTreeMap::new();
    for (ri, resolved) in rules.iter().enumerate() {
        // Physical props are voxels placed by worldgen; their proxies come from the plan. They
        // are skipped in place, so the indices (and the rolls) of the others stay put.
        if resolved.is_physical() {
            continue;
        }
        let ctx = Ctx {
            g: Ground { world, table },
            canopy,
            resolved,
            ri,
            salt: 0x5CA7 + ri as u32 * 131,
        };
        let hangs = ctx.rule().kind == ScatterKind::HangingVine;
        let chance = (ctx.rule().density_per_100m2 * CELL_AREA_M2 / 100.0).min(1.0);
        for cz in 0..CELLS {
            for cx in 0..CELLS {
                let cell = (pos.0.x * CELLS + cx, pos.0.z * CELLS + cz);
                let column = |salt2: u32| {
                    let s = ctx.salt ^ salt2;
                    (
                        cell.0 * CELL_VOXELS
                            + (hash(cell.0, cell.1, ri as i32, s) % CELL_VOXELS as u32) as i32,
                        cell.1 * CELL_VOXELS
                            + (hash(cell.1, cell.0, ri as i32, s ^ 0x77) % CELL_VOXELS as u32)
                                as i32,
                    )
                };
                let (wx, wz) = column(1);
                // Vines roll before the surface is known: they may hang from a ceiling instead.
                if hangs && unit(hash(wx, wz, pos.0.y, ctx.salt)) >= chance {
                    continue;
                }
                let surface = *surface_cache
                    .entry((wx, wz))
                    .or_insert_with(|| surface_in_chunk(&ctx.g, chunk, wx, wz));
                if hangs {
                    out.extend(hanging::place(&ctx, chunk, (wx, wz), surface));
                    continue;
                }
                let Some(wy) = surface else {
                    continue;
                };
                // The roll includes the surface height: dig the support away and it re-rolls.
                if unit(hash(wx, wz, wy, ctx.salt)) >= chance || !ctx.allowed_surface(wx, wy, wz) {
                    continue;
                }
                if let Some(p) = place(&ctx, &out, wx, wy, wz) {
                    out.push(p);
                    clump(&ctx, &p, wx, wy, wz, &mut out);
                }
            }
        }
    }
    out
}

/// Checks every predicate of the rule at one candidate on the ground and builds the item.
fn place<W: VoxelRead + ?Sized>(
    ctx: &Ctx<W>,
    placed: &[ScatterPoint],
    wx: i32,
    wy: i32,
    wz: i32,
) -> Option<ScatterPoint> {
    let (g, rule) = (&ctx.g, ctx.rule());
    let s = site(g, wx, wy, wz)?;
    if s.slope_deg < rule.slope_range_deg.0 || s.slope_deg > rule.slope_range_deg.1 {
        return None;
    }
    if rule.kind != ScatterKind::Boulder && g.liquid(wx, wy + 1, wz) {
        return None;
    }
    if !surroundings_ok(ctx, placed, wx, wy, wz) {
        return None;
    }
    // Position within the 0.4 m cell.
    let u = |k: u32| unit(hash(wx, wy, wz, ctx.salt ^ k));
    let jitter = Vec2::new(u(2) - 0.5, u(3) - 0.5) * 0.3;
    Some(item(ctx, &s, (wx, wy, wz), jitter, u))
}

/// Whether what lies around surface voxel (`wx`, `wy`, `wz`) suits the rule: elevation, trunks,
/// canopy, water, steep faces, wood and rock.
fn surroundings_ok<W: VoxelRead + ?Sized>(
    ctx: &Ctx<W>,
    placed: &[ScatterPoint],
    wx: i32,
    wy: i32,
    wz: i32,
) -> bool {
    let (g, rule) = (&ctx.g, ctx.rule());
    let (xm, ym, zm) = column_m(wx, wy, wz);
    if let Some((lo, hi)) = rule.elevation_range_m
        && !(lo..=hi).contains(&ym)
    {
        return false;
    }
    if !ctx.clear_of_trunks(wx, wy, wz) {
        return false;
    }
    if let Some(want) = rule.under_canopy
        && ctx.canopy.covers(xm, ym, zm) != want
    {
        return false;
    }
    if let Some(r) = rule.near_water_m
        && !ring_any(wx, wz, r, 8, |x, z| g.water_near_level(x, z, wy))
    {
        return false;
    }
    if let Some(r) = rule.near_steep_m {
        let h0 = (wy + 1) as f32 * VOXEL_SIZE_M;
        let tan_steep = STEEP_DEG.to_radians().tan();
        let steep_near = ring_any(wx, wz, r, 12, |x, z| {
            // Beyond the search range there is no ground at this level at all: a wall.
            let d = (((x - wx).pow(2) + (z - wz).pow(2)) as f32).sqrt() * VOXEL_SIZE_M;
            match g.top(x, z, wy, 40) {
                None => true,
                Some(y) => (y + 1) as f32 * VOXEL_SIZE_M - h0 > (d * tan_steep).max(1.5),
            }
        });
        if !steep_near {
            return false;
        }
    }
    if let Some(r) = rule.near_wood_m {
        let near = ctx.canopy.near_trunk(xm, ym, zm, r)
            || placed.iter().any(|p| wood_item_within(p, xm, zm, r))
            || ring_any(wx, wz, r, 8, |x, z| g.wood_above(x, z, wy));
        if !near {
            return false;
        }
    }
    if let Some(r) = rule.near_rock_m {
        let near = placed.iter().any(|p| rock_item_within(p, xm, zm, r))
            || g.rock_at(wx, wz, wy)
            || ring_any(wx, wz, r, 8, |x, z| g.rock_at(x, z, wy));
        if !near {
            return false;
        }
    }
    true
}

/// The rest of the clump around a placed item: `count - 1` members within the clump radius,
/// each on its own ground (allowed surface, slope, no water over it, clear of trunks).
fn clump<W: VoxelRead + ?Sized>(
    ctx: &Ctx<W>,
    seed: &ScatterPoint,
    wx: i32,
    wy: i32,
    wz: i32,
    out: &mut Vec<ScatterPoint>,
) {
    let rule = ctx.rule();
    let (Some((lo, hi)), Some(radius)) = (rule.cluster_count, rule.cluster_radius_m) else {
        return;
    };
    let n = lo + hash(wx, wz, wy, ctx.salt ^ 0xC1) % (hi - lo + 1);
    let g = &ctx.g;
    for k in 1..n {
        let u = |s: u32| unit(hash(wx, wy, wz, ctx.salt ^ (k * 0x9E37) ^ (s << 20)));
        let (a, r) = (u(1) * TAU, radius * (0.25 + 0.75 * u(2).sqrt()));
        let (mx, mz) = (seed.pos_m[0] + a.cos() * r, seed.pos_m[2] + a.sin() * r);
        let (vx, vz) = (
            (mx / VOXEL_SIZE_M).floor() as i32,
            (mz / VOXEL_SIZE_M).floor() as i32,
        );
        let Some(vy) = g.top(vx, vz, wy, 16) else {
            continue;
        };
        if !ctx.allowed_surface(vx, vy, vz)
            || g.liquid(vx, vy + 1, vz)
            || !ctx.clear_of_trunks(vx, vy, vz)
        {
            continue;
        }
        let Some(s) = site(g, vx, vy, vz) else {
            continue;
        };
        if s.slope_deg < rule.slope_range_deg.0 || s.slope_deg > rule.slope_range_deg.1 {
            continue;
        }
        let (cx, _, cz) = column_m(vx, vy, vz);
        let offset = Vec2::new(mx - cx, mz - cz);
        let uk = |s: u32| unit(hash(vx, vy, vz, ctx.salt ^ (k << 24) ^ s));
        out.push(item(ctx, &s, (vx, vy, vz), offset, uk));
    }
}

/// Builds the item standing on surface voxel `v`, `offset` m from its centre: size, orientation,
/// colours and fade distance rolled with `u`.
fn item<W: VoxelRead + ?Sized>(
    ctx: &Ctx<W>,
    s: &Site,
    (wx, wy, wz): (i32, i32, i32),
    offset: Vec2,
    u: impl Fn(u32) -> f32,
) -> ScatterPoint {
    let rule = ctx.rule();
    let mut l = look(rule.kind);
    let scale = rule.scale_range.0 + (rule.scale_range.1 - rule.scale_range.0) * u(4);
    if rule.kind == ScatterKind::FallenLog && scale < STICK_MAX_SCALE {
        (l.cull_m, l.thin) = (STICK_CULL_M, true);
    }
    let up = Vec3::Y.lerp(s.normal, rule.align_to_normal).normalize();
    let rot = Quat::from_rotation_arc(Vec3::Y, up) * Quat::from_rotation_y(u(5) * TAU);
    let (cx, top, cz) = column_m(wx, wy, wz);
    let top_y = top + s.dhdx * offset.x + s.dhdz * offset.y;
    let base = Vec3::new(cx + offset.x, top_y, cz + offset.y) - up * (rule.sink_m * scale);
    let var = 0.85 + 0.3 * u(6);
    let color = rule.tint_srgb.map(|c| srgb_to_linear(c) * var);
    let accent = rule.accent_srgb().map(|c| srgb_to_linear(c) * var);
    let mesh = match rule.kind {
        ScatterKind::Boulder => (hash(wx, wz, ctx.ri as i32, 0xB0) % BOULDER_VARIANTS as u32) as u8,
        _ => l.mesh as u8,
    };
    let fade_m = if l.thin {
        l.cull_m * (0.6 + 0.4 * u(7))
    } else {
        l.cull_m
    };
    ScatterPoint {
        pos_m: base.to_array(),
        scale,
        rot: rot.to_array(),
        color,
        accent,
        roughness: rule.roughness,
        mesh,
        style: rule
            .style_layer
            .map(|s| s.min(STYLE_COUNT as u32 - 1) as u8),
        season: SeasonLook::of_rule(rule),
        fade_m,
        fruit: usize::from(mesh) == MESH_BERRY,
        animal_cover: rule.animal_cover,
        browse: rule.browse,
        pickup: ctx.resolved.pickup.as_ref().map(|_| ctx.ri as u16),
    }
}

/// Whether a log or snag placed earlier lies within `r` m of (`x`, `z`) (horizontally).
fn wood_item_within(p: &ScatterPoint, x: f32, z: f32, r: f32) -> bool {
    let base = Vec2::new(p.pos_m[0], p.pos_m[2]);
    let at = Vec2::new(x, z);
    let girth = 0.25 * p.scale;
    match usize::from(p.mesh) {
        MESH_LOG => {
            let axis = Quat::from_array(p.rot) * Vec3::X;
            let end = base + Vec2::new(axis.x, axis.z) * (LOG_LENGTH_M * p.scale);
            let d = end - base;
            let t = ((at - base).dot(d) / d.length_squared().max(1.0e-6)).clamp(0.0, 1.0);
            (base + d * t).distance(at) < r + girth
        }
        MESH_SNAG => base.distance(at) < r + girth,
        _ => false,
    }
}

/// Whether a boulder placed earlier lies within `r` m of (`x`, `z`) (horizontally).
fn rock_item_within(p: &ScatterPoint, x: f32, z: f32, r: f32) -> bool {
    usize::from(p.mesh) < BOULDER_VARIANTS
        && Vec2::new(p.pos_m[0] - x, p.pos_m[2] - z).length() < r + 0.5 * p.scale
}

/// Whether `f(x, z)` holds on a ring of `dirs` columns at one third, two thirds and the full
/// radius `radius_m` around (`cx`, `cz`).
fn ring_any(cx: i32, cz: i32, radius_m: f32, dirs: usize, f: impl Fn(i32, i32) -> bool) -> bool {
    let r_vox = radius_m / VOXEL_SIZE_M;
    (1..=3).any(|ring| {
        let r = r_vox * ring as f32 / 3.0;
        (0..dirs).any(|k| {
            let a = k as f32 / dirs as f32 * TAU;
            f(
                cx + (a.cos() * r).round() as i32,
                cz + (a.sin() * r).round() as i32,
            )
        })
    })
}

#[cfg(test)]
mod tests;
