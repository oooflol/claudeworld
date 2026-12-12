//! The per-chunk scan: finds unsupported voxels, sinking voxels, unstable slopes and failing
//! cohesive faces in one chunk, from a read-only world. Results are proposals; they are applied
//! serially in chunk order (see `lib.rs`).

use crate::props::{Class, FIELD_CAPACITY_SATURATION, Props, REMOLDED_STATE_BIT, Reader};
use crate::rules::{
    CrestColumn, DIRS, MAX_FACE_DROP_CELLS, MIN_WATER_FRACTION, VoxelStrength, WEDGE_REACH_CELLS,
    Wedge, find_slip, find_wedge_in, slide_target, unstable_dirs,
};
use cw_core::consts::{BRICK_SIZE, CHUNK_SIZE, CHUNK_VOLUME, VOXEL_SIZE_M};
use cw_core::coords::{ChunkPos, VoxelPos, chunk_brick_coords};
use cw_core::glam::{IVec3, UVec3};
use cw_core::rng::Pcg32;
use cw_sim::{RootCohesion, SoilMoisture};
use cw_voxel::{Brick, BrickArray, ChunkSlot, Voxel, VoxelWorld};
use std::cell::Cell;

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
    /// The scan was skipped because nothing it reads has changed since the last stable scan.
    pub skipped: bool,
}

impl ChunkProposals {
    /// Whether the scan found nothing to do and nothing that keeps the chunk awake (the
    /// result then only depends on what the scan read, not on random numbers).
    pub fn is_stable(&self) -> bool {
        !self.busy
            && self.falls.is_empty()
            && self.sinks.is_empty()
            && self.slides.is_empty()
            && self.wedges.is_empty()
    }
}

/// Reusable per-thread scratch memory.
pub struct Scratch {
    vox: Vec<Voxel>,
    cls: Vec<Class>,
    /// Per brick: its voxel when the brick holds a single value.
    uniform: [Option<Voxel>; BRICKS_PER_CHUNK],
    /// Strength sums of the crest column being tested (reused to avoid allocating).
    crest: CrestColumn,
}

impl Default for Scratch {
    fn default() -> Self {
        Self {
            vox: vec![Voxel::AIR; CHUNK_VOLUME],
            cls: vec![Class::Gas; CHUNK_VOLUME],
            uniform: [None; BRICKS_PER_CHUNK],
            crest: CrestColumn::default(),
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

/// Whether the chunk-local cell is inside the chunk (every coordinate in `0..CHUNK_SIZE`).
#[inline]
fn in_chunk(l: IVec3) -> bool {
    const { assert!(CHUNK_SIZE.count_ones() == 1) };
    (l.x | l.y | l.z) & !(CHUNK_SIZE - 1) == 0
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

/// Whether the chunk holds any granular matter (otherwise a scan has nothing to do).
pub(crate) fn has_granular(world: &VoxelWorld, props: &Props, pos: ChunkPos) -> bool {
    let granular = |v: Voxel| props.class_of(v) == Class::Granular;
    match world.slot(pos) {
        None => false,
        Some(ChunkSlot::Uniform(v)) => granular(*v),
        Some(ChunkSlot::Mixed(c)) => c.bricks().any(|(_, brick)| match brick {
            Brick::Uniform(v) => granular(*v),
            Brick::Palette(p) => p.entries().iter().any(|&v| granular(v)),
            Brick::Dense(d) => d.iter().any(|&v| granular(v)),
        }),
    }
}

/// Copies a chunk that [`has_granular`] into the scratch arrays.
fn load(world: &VoxelWorld, props: &Props, pos: ChunkPos, s: &mut Scratch) {
    match world.slot(pos) {
        None => {}
        Some(ChunkSlot::Uniform(v)) => {
            s.vox.fill(*v);
            s.cls.fill(Class::Granular);
            s.uniform.fill(Some(*v));
        }
        Some(ChunkSlot::Mixed(c)) => {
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
        }
    }
}

/// Fingerprint of everything a scan of the chunk at `pos` can read, see [`scan_chunk_memo`].
type InputKey = u128;

/// Chunks below the scanned one that a scan can read: a face is measured down to
/// `MAX_FACE_DROP_CELLS` voxels below its crest.
const READ_CHUNKS_BELOW: i32 = (MAX_FACE_DROP_CELLS + CHUNK_SIZE - 1) / CHUNK_SIZE + 1;
/// Chunks above the scanned one that a scan can read: the cell above an exposed voxel, the
/// surface search of the slip test (9 voxels up) and the first cells of a failure plane.
const READ_CHUNKS_ABOVE: i32 = 1;
/// Voxels around the chunk (horizontally) that a scan can read: the face reach, which also
/// covers the slope reach and the slip stencil.
const READ_REACH_VOXELS: i32 = WEDGE_REACH_CELLS;

/// A fingerprint of the world, the moisture and the roots as a scan of `pos` can see them: for the
/// neighbourhood of chunks that it reads, the kind, the version and the replacement epoch of
/// every slot, and the moisture and root fields over the columns it reads. Equal keys mean equal
/// inputs (up to 64-bit hash collisions in the field signatures and 128-bit ones in the rest),
/// so equal results. `None` if a field cannot fingerprint itself.
fn input_key(
    world: &VoxelWorld,
    pos: ChunkPos,
    moisture: Option<&dyn SoilMoisture>,
    roots: Option<&dyn RootCohesion>,
) -> Option<InputKey> {
    let (mut a, mut b) = (0x9e37_79b9_7f4a_7c15u64, 0xc2b2_ae3d_27d4_eb4fu64);
    let mut put = |x: u64| {
        a = (a ^ x).wrapping_mul(0xff51_afd7_ed55_8ccd).rotate_left(23);
        b = (b.rotate_left(17) ^ x.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    };
    put(world.slot_epoch());
    put(u64::from(world.edits_need_loaded()));
    for dy in -READ_CHUNKS_BELOW..=READ_CHUNKS_ABOVE {
        for dz in -1..=1 {
            for dx in -1..=1 {
                let cp = ChunkPos::new(pos.0.x + dx, pos.0.y + dy, pos.0.z + dz);
                put(match world.slot(cp) {
                    None => 1,
                    Some(ChunkSlot::Uniform(v)) => 2 | u64::from(v.raw()) << 8,
                    Some(ChunkSlot::Mixed(c)) => 3 | c.version() << 8,
                });
            }
        }
    }
    let o = pos.origin().0;
    let m = match moisture {
        None => 0,
        Some(m) => m.columns_signature(
            o.x - READ_REACH_VOXELS,
            o.z - READ_REACH_VOXELS,
            o.x + CHUNK_SIZE + READ_REACH_VOXELS,
            o.z + CHUNK_SIZE + READ_REACH_VOXELS,
        )?,
    };
    put(m);
    let r = match roots {
        None => 0,
        Some(r) => r.columns_signature(
            o.x - READ_REACH_VOXELS,
            o.z - READ_REACH_VOXELS,
            o.x + CHUNK_SIZE + READ_REACH_VOXELS,
            o.z + CHUNK_SIZE + READ_REACH_VOXELS,
        )?,
    };
    put(r);
    Some(u128::from(a) << 64 | u128::from(b))
}

/// Scans one chunk. `rng` is the chunk's stream for this tick; every random draw is made in
/// scan order, so results are a pure function of the world, the tick, the chunk and the
/// moisture field. `moisture` makes cohesion depend on the saturation of the soil and enables
/// the shallow slip test of wet slopes (without it all soil is dry). `roots` adds the cohesion
/// of plant roots to intact cohesive soil down to the root depth (without it there are none).
#[allow(clippy::too_many_arguments)]
pub fn scan_chunk(
    world: &VoxelWorld,
    props: &Props,
    pos: ChunkPos,
    scratch: &mut Scratch,
    rng: &mut Pcg32,
    slide_probability: f32,
    moisture: Option<&dyn SoilMoisture>,
    roots: Option<&dyn RootCohesion>,
) -> ChunkProposals {
    scan_impl(
        world,
        props,
        pos,
        scratch,
        rng,
        slide_probability,
        moisture,
        roots,
        None,
    )
    .0
}

/// [`scan_chunk`] with a memo of the last stable scan. `stable_at` is the key returned by the
/// previous scan of this chunk if that scan found nothing to do. When the inputs have not
/// changed since (same key), the scan would again find nothing and draw no random numbers, so
/// it is skipped and the empty result returned. The second value is the key of the inputs of
/// this scan: store it (as `stable_at` of the next scan) only if the result is
/// [stable](ChunkProposals::is_stable). `None` for chunks with no granular matter (nothing to
/// remember) and when the moisture field cannot be fingerprinted.
#[allow(clippy::too_many_arguments)]
pub fn scan_chunk_memo(
    world: &VoxelWorld,
    props: &Props,
    pos: ChunkPos,
    scratch: &mut Scratch,
    rng: &mut Pcg32,
    slide_probability: f32,
    moisture: Option<&dyn SoilMoisture>,
    roots: Option<&dyn RootCohesion>,
    stable_at: Option<InputKey>,
) -> (ChunkProposals, Option<InputKey>) {
    scan_impl(
        world,
        props,
        pos,
        scratch,
        rng,
        slide_probability,
        moisture,
        roots,
        Some(stable_at),
    )
}

/// The scan; `memo` is `Some(stable_at)` when the inputs are to be fingerprinted.
#[allow(clippy::too_many_arguments)]
fn scan_impl(
    world: &VoxelWorld,
    props: &Props,
    pos: ChunkPos,
    scratch: &mut Scratch,
    rng: &mut Pcg32,
    slide_probability: f32,
    moisture: Option<&dyn SoilMoisture>,
    roots: Option<&dyn RootCohesion>,
    memo: Option<Option<InputKey>>,
) -> (ChunkProposals, Option<InputKey>) {
    let mut out = ChunkProposals::default();
    if !has_granular(world, props, pos) {
        return (out, None);
    }
    let key = memo.and_then(|_| input_key(world, pos, moisture, roots));
    if key.is_some() && key == memo.flatten() {
        out.skipped = true;
        return (out, key);
    }
    load(world, props, pos, scratch);
    let origin = pos.origin().0;
    let cls = &scratch.cls;
    let vox = &scratch.vox;
    let crest = &mut scratch.crest;
    let reader = Reader::new(world, props);
    let class_at = |p: IVec3| -> Class {
        let l = p - origin;
        if in_chunk(l) {
            cls[idx(l.x, l.y, l.z)]
        } else {
            reader.class(p)
        }
    };
    // The saturation is a property of the column: consecutive lookups of the same column (the
    // layers of a crest or slip column) share one field lookup.
    let column_saturation = Cell::new((i32::MIN, i32::MIN, 0.0f32));
    let saturation_at = |p: IVec3| -> f32 {
        let (cx, cz, s) = column_saturation.get();
        if cx == p.x && cz == p.z {
            return s;
        }
        let s = moisture_at(moisture, p);
        column_saturation.set((p.x, p.z, s));
        s
    };
    // The roots of a column (cohesion in Pa, depth in voxels) likewise.
    let column_roots = Cell::new((i32::MIN, i32::MIN, 0.0f32, 0i32));
    let roots_at = |p: IVec3| -> f32 {
        let Some(r) = roots else { return 0.0 };
        let (cx, cz, c, depth_voxels) = column_roots.get();
        let (c, depth_voxels) = if cx == p.x && cz == p.z {
            (c, depth_voxels)
        } else {
            let c = r.cohesion_pa_at_voxel(p.x, p.z).max(0.0);
            let depth_m = r.root_depth_m_at_voxel(p.x, p.z);
            // Depth zero: not specified, the roots act at every depth.
            let depth_voxels = if c <= 0.0 {
                0
            } else if depth_m > 0.0 {
                (depth_m / VOXEL_SIZE_M).ceil() as i32
            } else {
                i32::MAX
            };
            column_roots.set((p.x, p.z, c, depth_voxels));
            (c, depth_voxels)
        };
        if c <= 0.0 {
            return 0.0;
        }
        // The voxel is rooted when fewer soil voxels than the root depth lie above it.
        let mut above = 0;
        while above < depth_voxels && class_at(p + IVec3::Y * (above + 1)) == Class::Granular {
            above += 1;
        }
        if above < depth_voxels { c } else { 0.0 }
    };
    let strength_at = |p: IVec3| -> Option<VoxelStrength> {
        let l = p - origin;
        let v = if in_chunk(l) {
            vox[idx(l.x, l.y, l.z)]
        } else {
            world.get(VoxelPos(p))
        };
        props.granular(v.material()).map(|g| {
            let saturation = saturation_at(p);
            // Roots reinforce the intact soil fabric only; remolded debris has none.
            let intact = v.state() & REMOLDED_STATE_BIT == 0;
            let root_pa = if intact && g.is_cohesive(v.state()) {
                roots_at(p)
            } else {
                0.0
            };
            VoxelStrength {
                cohesion_pa: if intact {
                    g.cohesion_at(saturation) + root_pa
                } else {
                    0.0
                },
                unit_weight_n_m3: g.wet_unit_weight_n_m3(saturation) as f32,
                repose_rad: g.repose_rad,
                submerged_cohesion_pa: if intact {
                    g.cohesion_at(1.0) + root_pa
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
                                    &saturation_at,
                                    crest,
                                    props,
                                    p,
                                    v,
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
    (out, key)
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
    saturation_at: &impl Fn(IVec3) -> f32,
    crest: &mut CrestColumn,
    props: &Props,
    p: IVec3,
    v: Voxel,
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
    let saturation = saturation_at(p);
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
        crest.reset();
        for (i, &dir) in DIRS.iter().enumerate().take(4) {
            if mask & (1 << i) != 0
                && let Some(w) =
                    find_wedge_in(crest, class_at, strength_at, water_surface_at, p, dir)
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
