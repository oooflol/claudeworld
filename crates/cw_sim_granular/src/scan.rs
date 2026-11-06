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
use cw_core::glam::IVec3;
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
}

impl Default for Scratch {
    fn default() -> Self {
        Self {
            vox: vec![Voxel::AIR; CHUNK_VOLUME],
            cls: vec![Class::Gas; CHUNK_VOLUME],
        }
    }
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
            }
        })
    };
    let state_below_chunk = |p: IVec3| -> Below {
        // Walk down through granular matter to see whether the column is supported.
        let mut q = p;
        for _ in 0..CHUNK_SIZE * 2 {
            match class_at(q) {
                Class::Gas => return Below::Falling,
                Class::Solid => return Below::Support,
                Class::Liquid => {
                    return Below::Liquid(props.density_of(world.get(VoxelPos(q)).material()));
                }
                Class::Granular => q.y -= 1,
            }
        }
        Below::Support
    };

    let mut coin = SlideCoin {
        rng,
        probability: slide_probability,
    };
    for z in 0..CHUNK_SIZE {
        for x in 0..CHUNK_SIZE {
            let mut below = state_below_chunk(origin + IVec3::new(x, -1, z));
            for y in 0..CHUNK_SIZE {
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
                                scan_exposed(
                                    &class_at,
                                    &strength_at,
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
            }
        }
    }
    out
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
    // Wet slopes: a shallow slip with pore pressure, before the dry-soil rules.
    let saturation = moisture_at(moisture, p);
    // Only intact cohesive soil slips this way: debris that already moved (remolded) is governed
    // by the angle of repose, and re-testing it every tick while it stays wet would never end.
    if g.is_cohesive(v.state())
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
                && let Some(w) = find_wedge(class_at, strength_at, p, dir)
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
