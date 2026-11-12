//! The per-chunk scan: finds unsupported voxels, sinking voxels, unstable slopes and failing
//! cohesive faces in one chunk, from a read-only world. Results are proposals; they are applied
//! serially in chunk order (see `lib.rs`).

use crate::props::{Class, FIELD_CAPACITY_SATURATION, Props, REMOLDED_STATE_BIT, Reader};
use crate::rules::{
    DIRS, MIN_WATER_FRACTION, VoxelStrength, Wedge, find_slip, find_wedge, slide_target,
    unstable_dirs,
};
use cw_core::consts::{BRICK_SIZE, CHUNK_SIZE, CHUNK_VOLUME};
use cw_core::coords::{ChunkPos, VoxelPos, chunk_brick_coords};
use cw_core::glam::{IVec3, UVec3};
use cw_core::rng::Pcg32;
use cw_sim::SoilMoisture;
use cw_voxel::{Brick, BrickArray, ChunkSlot, Voxel, VoxelWorld};

/// What a scan wants done in one chunk.
#[derive(Default)]
pub struct ChunkProposals {
    /// Granular voxels with nothing (or only falling grains) below.
    pub falls: Vec<(IVec3, Voxel)>,
    /// Granular voxels directly above a lighter liquid: swap places.
    pub sinks: Vec<(IVec3, Voxel)>,
    /// Slides: `(source, source voxel, destination)`.
    pub slides: Vec<(IVec3, Voxel, IVec3)>,
    /// Failing cohesive faces.
    pub wedges: Vec<Wedge>,
    /// Whether anything is unstable here (even if a coin flip postponed it): the chunk must
    /// stay awake.
    pub busy: bool,
}

/// Reusable per-thread scratch memory.
pub struct Scratch {
    vox: Vec<Voxel>,
    cls: Vec<Class>,
    /// Per brick: its voxel when the brick holds a single value.
    uniform: [Option<Voxel>; BRICKS_PER_CHUNK],
}

impl Default for Scratch {
    fn default() -> Self {
        Self {
            vox: vec![Voxel::AIR; CHUNK_VOLUME],
            cls: vec![Class::Gas; CHUNK_VOLUME],
            uniform: [None; BRICKS_PER_CHUNK],
        }
    }
}

/// Bricks along one axis of a chunk.
const BRICKS_PER_AXIS: i32 = CHUNK_SIZE / BRICK_SIZE;
/// Bricks per chunk.
const BRICKS_PER_CHUNK: usize = (BRICKS_PER_AXIS * BRICKS_PER_AXIS * BRICKS_PER_AXIS) as usize;

/// Index of the brick containing the chunk-local cell (same order as the chunk's bricks).
#[inline]
fn brick_index(x: i32, y: i32, z: i32) -> usize {
    ((x / BRICK_SIZE) + BRICKS_PER_AXIS * ((y / BRICK_SIZE) + BRICKS_PER_AXIS * (z / BRICK_SIZE)))
        as usize
}

#[inline]
fn idx(x: i32, y: i32, z: i32) -> usize {
    (x + CHUNK_SIZE * (y + CHUNK_SIZE * z)) as usize
}

/// What lies directly below the cell being scanned.
#[derive(Clone, Copy, PartialEq)]
enum Below {
    /// Supports grains.
    Support,
    /// Gas, or granular matter that is itself falling.
    Falling,
    /// A liquid of this density in kg/m3.
    Liquid(f32),
}

/// Copies the chunk into the scratch arrays. Returns `false` when the chunk holds nothing
/// granular (nothing to do).
fn load(world: &VoxelWorld, props: &Props, pos: ChunkPos, s: &mut Scratch) -> bool {
    let granular = |v: Voxel| props.class_of(v) == Class::Granular;
    match world.slot(pos) {
        None => false,
        Some(ChunkSlot::Uniform(v)) => {
            if !granular(*v) {
                return false;
            }
            s.vox.fill(*v);
            s.cls.fill(Class::Granular);
            s.uniform.fill(Some(*v));
            true
        }
        Some(ChunkSlot::Mixed(c)) => {
            let any = c.bricks().any(|(_, brick)| match brick {
                Brick::Uniform(v) => granular(*v),
                Brick::Palette(p) => p.entries().iter().any(|&v| granular(v)),
                Brick::Dense(d) => d.iter().any(|&v| granular(v)),
            });
            if !any {
                return false;
            }
            let mut tmp: BrickArray = [Voxel::AIR; 512];
            for (bi, brick) in c.bricks() {
                let b = chunk_brick_coords(bi).as_ivec3() * BRICK_SIZE;
                if let Brick::Uniform(v) = brick {
                    // A single value: fill rows, no per-voxel lookups.
                    s.uniform[bi] = Some(*v);
                    let class = props.class_of(*v);
                    for z in 0..BRICK_SIZE {
                        for y in 0..BRICK_SIZE {
                            let dst = idx(b.x, b.y + y, b.z + z);
                            s.vox[dst..dst + BRICK_SIZE as usize].fill(*v);
                            s.cls[dst..dst + BRICK_SIZE as usize].fill(class);
                        }
                    }
                    continue;
                }
                s.uniform[bi] = None;
                brick.write_to(&mut tmp);
                for z in 0..BRICK_SIZE {
                    for y in 0..BRICK_SIZE {
                        let src = (BRICK_SIZE * (y + BRICK_SIZE * z)) as usize;
                        let dst = idx(b.x, b.y + y, b.z + z);
                        for x in 0..BRICK_SIZE as usize {
                            let v = tmp[src + x];
                            s.vox[dst + x] = v;
                            s.cls[dst + x] = props.class_of(v);
                        }
                    }
                }
            }
            true
        }
    }
}

/// Scans one chunk. `rng` is the chunk's stream for this tick; every random draw is made in
/// scan order, so results are a pure function of the world, the tick, the chunk and the
/// moisture field. `moisture` makes cohesion depend on the saturation of the soil and enables
/// the shallow slip test of wet slopes (without it all soil is dry).
pub fn scan_chunk(
    world: &VoxelWorld,
    props: &Props,
    pos: ChunkPos,
    scratch: &mut Scratch,
    rng: &mut Pcg32,
    slide_probability: f32,
    moisture: Option<&dyn SoilMoisture>,
) -> ChunkProposals {
    let mut out = ChunkProposals::default();
    if !load(world, props, pos, scratch) {
        return out;
    }
    let origin = pos.origin().0;
    let cls = &scratch.cls;
    let vox = &scratch.vox;
    let reader = Reader::new(world, props);
    let class_at = |p: IVec3| -> Class {
        let l = p - origin;
        if l.min_element() >= 0 && l.max_element() < CHUNK_SIZE {
            cls[idx(l.x, l.y, l.z)]
        } else {
            reader.class(p)
        }
    };
    let strength_at = |p: IVec3| -> Option<VoxelStrength> {
        let l = p - origin;
        let v = if l.min_element() >= 0 && l.max_element() < CHUNK_SIZE {
            vox[idx(l.x, l.y, l.z)]
        } else {
            world.get(VoxelPos(p))
        };
        props.granular(v.material()).map(|g| {
            let saturation = moisture_at(moisture, p);
            VoxelStrength {
                cohesion_pa: if v.state() & REMOLDED_STATE_BIT == 0 {
                    g.cohesion_at(saturation)
                } else {
                    0.0
                },
                unit_weight_n_m3: g.wet_unit_weight_n_m3(saturation) as f32,
                repose_rad: g.repose_rad,
                submerged_cohesion_pa: if v.state() & REMOLDED_STATE_BIT == 0 {
                    g.cohesion_at(1.0)
                } else {
                    0.0
                },
                buoyant_unit_weight_n_m3: g.buoyant_unit_weight_n_m3() as f32,
            }
        })
    };
    let water_surface_at =
        |p: IVec3| -> Option<f32> { moisture.and_then(|m| m.water_surface_at_voxel(p.x, p.z)) };

    let mut coin = SlideCoin {
        rng,
        probability: slide_probability,
    };
    for z in 0..CHUNK_SIZE {
        for x in 0..CHUNK_SIZE {
            let mut below = support_below(world, props, pos, x, z);
            let mut y = 0;
            while y < CHUNK_SIZE {
                if y % BRICK_SIZE == 0
                    && let Some(v) = scratch.uniform[brick_index(x, y, z)]
                {
                    // A uniform brick that is not granular holds nothing to scan: only what
                    // lies below the next brick layer matters.
                    let class = props.class_of(v);
                    if class != Class::Granular {
                        below = match class {
                            Class::Gas => Below::Falling,
                            Class::Liquid => Below::Liquid(props.density_of(v.material())),
                            _ => Below::Support,
                        };
                        y += BRICK_SIZE;
                        continue;
                    }
                    if below == Below::Support {
                        // Supported granular brick: every cell but the top layer has granular
                        // matter above it, so nothing there is exposed.
                        y += BRICK_SIZE - 1;
                    }
                }
                let i = idx(x, y, z);
                match cls[i] {
                    Class::Gas => below = Below::Falling,
                    Class::Solid => below = Below::Support,
                    Class::Liquid => below = Below::Liquid(props.density_of(vox[i].material())),
                    Class::Granular => {
                        let v = vox[i];
                        let p = origin + IVec3::new(x, y, z);
                        match below {
                            Below::Falling => {
                                out.falls.push((p, v));
                                out.busy = true;
                            }
                            Below::Liquid(d) if d < props.density_of(v.material()) => {
                                out.sinks.push((p, v));
                                out.busy = true;
                                below = Below::Support;
                            }
                            _ => {
                                below = Below::Support;
                                // Covered by granular or other matter: not exposed.
                                if y + 1 < CHUNK_SIZE && cls[i + CHUNK_SIZE as usize] != Class::Gas
                                {
                                    y += 1;
                                    continue;
                                }
                                scan_exposed(
                                    &class_at,
                                    &strength_at,
                                    &water_surface_at,
                                    props,
                                    p,
                                    v,
                                    moisture,
                                    &mut coin,
                                    &mut out,
                                );
                            }
                        }
                    }
                }
                y += 1;
            }
        }
    }
    out
}

/// What supports the grains of the column `(x, z)` (chunk-local) of chunk `pos`, looking at the
/// cells below the chunk: walks down through granular matter for at most two chunks. Same
/// result as classifying every cell with [`Reader::class`] (outside the bounds is solid,
/// unloaded chunks are solid when edits need loaded chunks and gas otherwise), but with one
/// chunk lookup per level and whole uniform bricks at a time.
fn support_below(world: &VoxelWorld, props: &Props, pos: ChunkPos, x: i32, z: i32) -> Below {
    let bounds = world.bounds();
    let origin = pos.origin().0;
    let classify = |v: Voxel| match props.class_of(v) {
        Class::Gas => Some(Below::Falling),
        Class::Solid => Some(Below::Support),
        Class::Liquid => Some(Below::Liquid(props.density_of(v.material()))),
        Class::Granular => None,
    };
    for level in 1..=2 {
        let cp = ChunkPos::new(pos.0.x, pos.0.y - level, pos.0.z);
        // World y of the top cell of this chunk, and of its bottom cell.
        let top_y = origin.y - CHUNK_SIZE * (level - 1) - 1;
        let bottom_y = top_y - (CHUNK_SIZE - 1);
        if !bounds.contains(VoxelPos(IVec3::new(origin.x + x, top_y, origin.z + z))) {
            return Below::Support;
        }
        let chunk = match world.slot(cp) {
            None if world.edits_need_loaded() => return Below::Support,
            None => return Below::Falling,
            Some(ChunkSlot::Uniform(v)) => {
                match classify(*v) {
                    Some(b) => return b,
                    // Granular all the way down: solid ground below the bounds ends it.
                    None if bottom_y < bounds.min.0.y => return Below::Support,
                    None => continue,
                }
            }
            Some(ChunkSlot::Mixed(c)) => c,
        };
        let mut ly = CHUNK_SIZE - 1;
        while ly >= 0 {
            let y = bottom_y + ly;
            if y < bounds.min.0.y {
                return Below::Support;
            }
            let brick = chunk.brick_at(brick_index(x, ly, z));
            if ly % BRICK_SIZE == BRICK_SIZE - 1
                && let Brick::Uniform(v) = brick
            {
                match classify(*v) {
                    Some(b) => return b,
                    None if y - (BRICK_SIZE - 1) >= bounds.min.0.y => {
                        ly -= BRICK_SIZE;
                        continue;
                    }
                    None => {}
                }
            }
            let v = brick.get(UVec3::new(
                (x % BRICK_SIZE) as u32,
                (ly % BRICK_SIZE) as u32,
                (z % BRICK_SIZE) as u32,
            ));
            match classify(v) {
                Some(b) => return b,
                None => ly -= 1,
            }
        }
    }
    Below::Support
}

/// The random stream and the per-tick probability that an unstable voxel moves.
struct SlideCoin<'a> {
    rng: &'a mut Pcg32,
    probability: f32,
}

/// Saturation of the soil under the voxel `p` (dry where the field has no data or there is none).
fn moisture_at(moisture: Option<&dyn SoilMoisture>, p: IVec3) -> f32 {
    let s = moisture
        .and_then(|m| m.saturation_at_voxel(p.x, p.z))
        .unwrap_or(0.0);
    // Soil at field capacity or drier counts as dry: generated terrain is verified stable with
    // the dry strength (task E), and the world starts at field capacity.
    if s <= FIELD_CAPACITY_SATURATION + 0.02 {
        0.0
    } else {
        s
    }
}

/// Slope and face tests for a supported granular voxel; does nothing unless the cell above is gas.
#[allow(clippy::too_many_arguments)]
fn scan_exposed(
    class_at: &impl Fn(IVec3) -> Class,
    strength_at: &impl Fn(IVec3) -> Option<VoxelStrength>,
    water_surface_at: &impl Fn(IVec3) -> Option<f32>,
    props: &Props,
    p: IVec3,
    v: Voxel,
    moisture: Option<&dyn SoilMoisture>,
    coin: &mut SlideCoin<'_>,
    out: &mut ChunkProposals,
) {
    if class_at(p + IVec3::Y) != Class::Gas {
        return;
    }
    let Some(g) = props.granular(v.material()) else {
        return;
    };
    // Wet slopes: a shallow slip with pore pressure, before the dry-soil rules. A slope under
    // the surface water is hydrostatic (the buoyancy acts on the driving and the resisting
    // weight alike, there is no seepage force): it has no pore pressure slip, only the
    // friction rules and the face test with the saturated strength and the buoyant weight.
    let submerged = water_surface_at(p).is_some_and(|w| w >= p.y as f32 + 1.0);
    let saturation = moisture_at(moisture, p);
    // Only intact cohesive soil slips this way: debris that already moved (remolded) is governed
    // by the angle of repose, and re-testing it every tick while it stays wet would never end.
    if g.is_cohesive(v.state())
        && !submerged
        && saturation > FIELD_CAPACITY_SATURATION + 0.5 * MIN_WATER_FRACTION as f32
        && let Some(w) = find_slip(class_at, strength_at, p, saturation)
    {
        out.wedges.push(w);
        out.busy = true;
        return;
    }
    let mask = unstable_dirs(class_at, p, g);
    if mask == 0 {
        return;
    }
    if g.is_cohesive(v.state()) {
        // Intact cohesive soil holds slopes steeper than its repose angle up to the critical
        // height; only axis-aligned faces are evaluated, a failure removes a whole wedge.
        for (i, &dir) in DIRS.iter().enumerate().take(4) {
            if mask & (1 << i) != 0
                && let Some(w) = find_wedge(class_at, strength_at, water_surface_at, p, dir)
            {
                out.wedges.push(w);
                out.busy = true;
            }
        }
        return;
    }
    out.busy = true;
    let n = mask.count_ones();
    let pick = coin.rng.next_u32() % n;
    let flip = coin.rng.next_f32();
    if flip >= coin.probability {
        return;
    }
    let mut seen = 0;
    for (i, &(dx, dz)) in DIRS.iter().enumerate() {
        if mask & (1 << i) != 0 {
            if seen == pick {
                out.slides.push((p, v, slide_target(class_at, p, (dx, dz))));
                return;
            }
            seen += 1;
        }
    }
}
