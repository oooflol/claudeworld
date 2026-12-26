//! Where vines hang: over the lip of a cliff, and from the edge of a cave's ceiling.
//!
//! Both need open air (neither solid nor liquid) all the way down where the tendrils will hang,
//! measured in the columns in front of the anchor and to both sides. A vine shrinks to the
//! drop it has, and with less than its rule's smallest size there is none. The anchor is read from
//! the live voxels, so a vine goes when its ledge is dug away, and shortens when the drop fills up.

use super::super::understory::VINE_LENGTH_M;
use super::{Ctx, ScatterPoint, Site, column_m, item, surroundings_ok};
use crate::scatter::{hash, unit};
use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::{Quat, Vec2, Vec3};
use cw_voxel::{Chunk, VoxelRead};
use std::f32::consts::FRAC_PI_2;

/// The eight compass directions as voxel steps.
const DIRS: [(i32, i32); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];
/// A lip is looked for this far from the rolled column, voxels: one
/// column [`FRONT`] steps out is then in front of every lip in reach.
const LIP_REACH: i32 = 3;
/// Columns in front of the lip that must be open, voxels (the tendrils hang 0.1 to 0.3 m out).
const FRONT: i32 = 3;
/// Half width of a vine at scale 1, voxels.
const HALF_WIDTH: i32 = 4;
/// Free air under the longest tendril, m.
const CLEARANCE_M: f32 = 0.15;
/// Deepest drop measured, voxels.
const MAX_DROP: i32 = ((VINE_LENGTH_M + CLEARANCE_M) / VOXEL_SIZE_M) as i32 + 1;
/// A ceiling counts as a cave mouth if the open sky is this close, voxels.
const MOUTH_REACH: i32 = 24;
/// Open voxels above a point that make it "under the sky" (a cave mouth is lower than this).
const SKY_VOXELS: i32 = 28;

/// Where a vine is fixed.
struct Anchor {
    /// The solid voxel that holds it.
    voxel: (i32, i32, i32),
    /// Step away from the wall.
    dir: (i32, i32),
    /// Open voxels below, at most [`MAX_DROP`].
    drop: i32,
}

/// The vine of column (`x`, `z`) in `chunk`, whose topmost surface voxel is `surface`: over
/// the lip of a drop next to it, else from the ceiling of a cave mouth below it.
pub(super) fn place<W: VoxelRead + ?Sized>(
    ctx: &Ctx<W>,
    chunk: (ChunkPos, &Chunk),
    (x, z): (i32, i32),
    surface: Option<i32>,
) -> Option<ScatterPoint> {
    let turn = hash(x, z, chunk.0.0.y, ctx.salt ^ 0xD1) as usize % DIRS.len();
    let lip = surface
        .and_then(|y| lip(ctx, (x, y, z), turn))
        .and_then(|a| build(ctx, &a, true));
    lip.or_else(|| ceiling(ctx, chunk, (x, z), turn).and_then(|a| build(ctx, &a, false)))
}

fn open<W: VoxelRead + ?Sized>(ctx: &Ctx<W>, x: i32, y: i32, z: i32) -> bool {
    !ctx.g.solid(VoxelPos::new(x, y, z)) && !ctx.g.liquid(x, y, z)
}

/// Open voxels in column (`x`, `z`) from `y` down, at most `most`; 0 if they reach into a chunk that
/// is not loaded (its ground is unknown).
fn depth<W: VoxelRead + ?Sized>(ctx: &Ctx<W>, x: i32, y: i32, z: i32, most: i32) -> i32 {
    let n = (0..most).take_while(|&d| open(ctx, x, y - d, z)).count() as i32;
    let lowest = VoxelPos::new(x, y - n, z);
    if ctx.g.world.slot(lowest.chunk()).is_some() {
        n
    } else {
        0
    }
}

/// The least depth of the columns the vine hangs in: `from..=to` steps along `dir` from
/// (`x`, `z`), in the middle and to both sides.
fn curtain_depth<W: VoxelRead + ?Sized>(
    ctx: &Ctx<W>,
    (x, y, z): (i32, i32, i32),
    dir: (i32, i32),
    steps: std::ops::RangeInclusive<i32>,
) -> i32 {
    // On a diagonal a step is longer.
    let half = if dir.0 != 0 && dir.1 != 0 {
        HALF_WIDTH - 1
    } else {
        HALF_WIDTH
    };
    let mut least = MAX_DROP;
    for k in steps {
        for side in [0, -half, half, -half / 2, half / 2] {
            let (cx, cz) = (x + dir.0 * k - dir.1 * side, z + dir.1 * k + dir.0 * side);
            least = depth(ctx, cx, y, cz, least);
            if least == 0 {
                return 0;
            }
        }
    }
    least
}

/// The deepest drop beside surface voxel (`x`, `y`, `z`), within the cell. `turn` breaks ties.
fn lip<W: VoxelRead + ?Sized>(
    ctx: &Ctx<W>,
    (x, y, z): (i32, i32, i32),
    turn: usize,
) -> Option<Anchor> {
    // Most ground is level: the smallest drop must show this far down in front of the lip.
    let least = (ctx.rule().scale_range.0 * VINE_LENGTH_M / VOXEL_SIZE_M) as i32;
    let mut best: Option<Anchor> = None;
    for i in 0..DIRS.len() {
        let dir = DIRS[(i + turn) % DIRS.len()];
        let at = |k: i32| (x + dir.0 * k, z + dir.1 * k);
        let (fx, fz) = at(FRONT);
        if ctx.g.solid(VoxelPos::new(fx, y - least + 1, fz)) {
            continue;
        }
        // Walk over the level ledge to its last solid voxel.
        let Some(k) = (1..=LIP_REACH).find(|&k| {
            let (cx, cz) = at(k);
            !ctx.g.solid(VoxelPos::new(cx, y, cz)) || ctx.g.solid(VoxelPos::new(cx, y + 1, cz))
        }) else {
            continue;
        };
        let (lx, lz) = at(k - 1);
        let drop = curtain_depth(ctx, (lx, y, lz), dir, 1..=FRONT);
        if drop > best.as_ref().map_or(0, |b| b.drop) {
            best = Some(Anchor {
                voxel: (lx, y, lz),
                dir,
                drop,
            });
        }
    }
    best
}

/// The highest ceiling in column (`x`, `z`) of chunk `pos` with room below it and daylight nearby.
fn ceiling<W: VoxelRead + ?Sized>(
    ctx: &Ctx<W>,
    (pos, chunk): (ChunkPos, &Chunk),
    (x, z): (i32, i32),
    turn: usize,
) -> Option<Anchor> {
    const STRIDE: i32 = 4;
    let y0 = pos.0.y * CHUNK_SIZE;
    let solid = |y: i32| {
        if y >= y0 {
            ctx.g.solid_in(chunk, x, y, z)
        } else {
            ctx.g.solid(VoxelPos::new(x, y, z))
        }
    };
    // Any useful room is many strides high: probe coarsely for solid over open, then refine.
    let mut above = y0 + CHUNK_SIZE - 1;
    let mut above_solid = solid(above);
    while above >= y0 {
        let below = above - STRIDE;
        let below_solid = solid(below);
        if above_solid && !below_solid {
            let y = (below + 1..=above).find(|&y| solid(y))?;
            let drop = if y >= y0 {
                curtain_depth(ctx, (x, y - 1, z), (0, 1), 0..=0)
            } else {
                0
            };
            if f32::from(drop as i16) * VOXEL_SIZE_M > ctx.rule().scale_range.0 * VINE_LENGTH_M {
                let dir = daylight(ctx, (x, y - 2, z), turn)?;
                let drop = drop.min(curtain_depth(ctx, (x, y - 1, z), dir, 0..=FRONT));
                return Some(Anchor {
                    voxel: (x, y, z),
                    dir,
                    drop,
                });
            }
        }
        (above, above_solid) = (below, below_solid);
    }
    None
}

/// The direction in which the open sky is nearest from (`x`, `y`, `z`), through open air.
fn daylight<W: VoxelRead + ?Sized>(
    ctx: &Ctx<W>,
    (x, y, z): (i32, i32, i32),
    turn: usize,
) -> Option<(i32, i32)> {
    let mut paths = [true; DIRS.len()];
    for k in (2..=MOUTH_REACH).step_by(2) {
        for i in 0..DIRS.len() {
            let i = (i + turn) % DIRS.len();
            let (cx, cz) = (x + DIRS[i].0 * k, z + DIRS[i].1 * k);
            paths[i] &= open(ctx, cx, y, cz);
            if paths[i] && (1..=SKY_VOXELS / 4).all(|s| open(ctx, cx, y + 4 * s, cz)) {
                return Some(DIRS[i]);
            }
        }
    }
    None
}

/// Checks the predicates at an anchor and builds its vine; `on_top`: it lies over the top of the
/// anchor voxel (a lip), else it grows from its underside.
fn build<W: VoxelRead + ?Sized>(ctx: &Ctx<W>, a: &Anchor, on_top: bool) -> Option<ScatterPoint> {
    let rule = ctx.rule();
    let (x, y, z) = a.voxel;
    let drop_m = a.drop as f32 * VOXEL_SIZE_M;
    let fits = (drop_m - CLEARANCE_M) / VINE_LENGTH_M;
    if fits < rule.scale_range.0 || !ctx.allowed_surface(x, y, z) {
        return None;
    }
    // Steepness of the face from the lip to the bottom of the open columns in front of it.
    let face_deg = drop_m.atan2(VOXEL_SIZE_M).to_degrees();
    if !(rule.slope_range_deg.0..=rule.slope_range_deg.1).contains(&face_deg)
        || !surroundings_ok(ctx, &[], x, y, z)
    {
        return None;
    }
    let level = Site {
        dhdx: 0.0,
        dhdz: 0.0,
        normal: Vec3::Y,
        slope_deg: 0.0,
    };
    let u = |k: u32| unit(hash(x, y, z, ctx.salt ^ k));
    let mut p = item(ctx, &level, a.voxel, Vec2::ZERO, u);
    p.scale = p.scale.min(fits);
    let out = Vec2::new(a.dir.0 as f32, a.dir.1 as f32);
    let (cx, top, cz) = column_m(x, y, z);
    // From the centre of the voxel to its edge (or corner) at the drop.
    let edge = if on_top {
        out * (0.5 * VOXEL_SIZE_M)
    } else {
        Vec2::ZERO
    };
    let top = if on_top { top } else { top - VOXEL_SIZE_M };
    p.pos_m = [cx + edge.x, top, cz + edge.y];
    // The mesh hangs on its local +z side.
    let yaw = FRAC_PI_2 - out.y.atan2(out.x) + (u(5) - 0.5) * 0.3;
    p.rot = Quat::from_rotation_y(yaw).to_array();
    Some(p)
}
