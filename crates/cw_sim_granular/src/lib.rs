//! Granular matter (PLAN section 5, subsystem 1): sand, gravel, soils and snow settle at their
//! angle of repose, unsupported matter falls as grains, and cohesive soil faces that exceed
//! their critical height fail as a wedge.
//!
//! The crate reads only material properties from the registry (phase, density, the `granular`
//! block); it never matches on a material.
//!
//! # Tick structure
//!
//! Each tick (see `Granular::tick`):
//!
//! 1. `PourStream` events become sources; each source releases grains at its mass flow.
//! 2. Every grain in flight advances ([`grain::step_grain`]), in parallel, reading the world.
//! 3. Grains that came to rest are deposited serially in creation order (rolling down the
//!    surface by the repose rule), one voxel per grain.
//! 4. Every awake chunk is scanned in parallel from the read-only world ([`scan::scan_chunk`]),
//!    producing proposals: falls, sinks, slides and failing wedges.
//! 5. The proposals are validated and applied serially in sorted chunk order.
//! 6. Chunks without anything unstable for a few ticks report themselves settled.
//!
//! Parallel code never writes; all writes are serial and ordered, so results do not depend on
//! the number of threads.
//!
//! # Physics
//!
//! * **Settling (B1).** A voxel slides one voxel diagonally downwards when the surface falls
//!   away faster than the angle of repose over some run of up to 10 voxels ([`rules`]). Testing
//!   runs rather than single steps is what makes angles below 45 degrees representable; the
//!   residual discretisation error is below one voxel over the reach. The slide speed is a
//!   documented constant, the front speed scale of a thin granular flow `sqrt(g h)`
//!   (Savage and Hutter) with a flow depth of two voxels, about 1.4 m/s: an unstable voxel
//!   moves one voxel with probability `v dt / d` per tick (0.70 at 20 Hz), drawn from the
//!   chunk's tick stream.
//! * **Falling grains (B2).** Unsupported voxels (below them gas, or a column of such voxels)
//!   leave the grid and become particles under gravity, speed capped at 40 m/s, swept cell by
//!   cell. A grain meeting a floor with horizontal speed slides, decelerated by Coulomb
//!   friction `tan(phi) g`. It re-deposits as the same voxel, at its landing cell or after
//!   rolling down the surface (at most [`ROLL_STEPS`] voxels per tick), so mass is exact.
//!   A granular voxel above a lighter liquid swaps places with it.
//! * **Cohesion (B3).** Intact cohesive soil (cohesion above zero, not remolded) holds faces
//!   steeper than its angle of repose up to the Culmann critical height
//!   ([`props::culmann_critical_height_m`]); a face above it fails as a whole wedge
//!   ([`rules::find_wedge`]). Voxels moved by the simulation are *remolded* (state bit
//!   [`props::REMOLDED_STATE_BIT`]) and have no cohesion, so debris settles at the angle of
//!   repose.
//!
//! # Limits
//!
//! Gas displaced by deposits is not tracked (air has no mass in the world). Cohesion does not
//! hold overhangs: a voxel with nothing below it falls. Grains over a chunk that gets unloaded
//! stay where they are. Edits into unloaded chunks are blocked by the world, and the grain or
//! voxel is kept and retried (nothing is lost).

pub mod grain;
pub mod props;
pub mod rules;
pub mod scan;

use cw_core::consts::VOXEL_SIZE_M;
use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::{IVec3, Vec3};
use cw_core::ids::MaterialId;
use cw_sim::{
    InvariantReport, RootCohesion, SimContext, SimEvent, SoilMoisture, Subsystem, WakePolicy,
};
use cw_voxel::{Voxel, VoxelWorld};
use grain::{Grain, Outcome, step_grain};
use props::{Class, GRAVITY_M_S2, Props, REMOLDED_STATE_BIT, Reader};
use rayon::prelude::*;
use rules::unstable_dirs;
use scan::{ChunkProposals, Scratch, scan_chunk_memo};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

/// Ticks without anything unstable after which a chunk reports itself settled.
pub const QUIET_TICKS: u8 = 5;
/// How far across a chunk border an edit by another subsystem or the player wakes the
/// neighbouring chunk: the slope rules read up to [`props::REACH_CELLS`] voxels away and a
/// cohesive face up to [`rules::WEDGE_REACH_CELLS`] (32); 16 covers every face whose run is up to
/// half of that, longer ones are re-examined when their chunk wakes for another reason.
pub const WAKE_REACH_VOXELS: i32 = 16;
/// The same for edits made by this subsystem (matter moving downhill, which cannot make a
/// neighbour's face taller): the reach of the slope rules plus the slope stencil.
pub const OWN_WAKE_REACH_VOXELS: i32 = props::REACH_CELLS as i32 + rules::SLOPE_STENCIL_CELLS;
/// Ticks between two looks at the roots around the chunks that went to sleep (see
/// `Granular::root_watch`).
const ROOT_WATCH_TICKS: u64 = 20;
/// A sleeping chunk wakes when the roots over it have lost this share of their cohesion.
const ROOT_WATCH_LOSS: f32 = 0.1;
/// Voxels a landing grain may roll down the surface in one tick.
pub const ROLL_STEPS: usize = 3;
/// Cells searched upwards for a free deposit cell when the landing cell is occupied.
const DEPOSIT_SEARCH_CELLS: i32 = 4;
/// Cells searched upwards for a free cell when stacking onto a taken landing cell.
const STACK_SEARCH_CELLS: i32 = 64;
/// Cells searched upwards for free space at a pour source.
const SOURCE_SEARCH_CELLS: i32 = 64;
/// Voxel volume in m3 ((0.1 m)^3, exact here: `VOXEL_SIZE_M` is an `f32`).
const VOXEL_VOLUME_M3: f64 = 1.0e-3;

/// Thickness of the moving layer of a slumping slope, in voxels (a few grains deep).
pub const SLIDE_LAYER_VOXELS: f64 = 2.0;

/// Speed scale of a surface granular flow, `sqrt(g h)` in m/s with the flow depth
/// `h = SLIDE_LAYER_VOXELS` voxels (Savage and Hutter front speed of a thin layer): about 1.4 m/s.
/// Sets how fast unstable voxels move: one voxel step per tick with probability `v dt / d`.
pub fn slide_speed_m_s() -> f64 {
    (GRAVITY_M_S2 * SLIDE_LAYER_VOXELS * f64::from(VOXEL_SIZE_M)).sqrt()
}

/// What a debug overlay wants to know about the last tick.
#[derive(Clone, Debug, Default)]
pub struct GranularStats {
    /// Grains in flight after the tick.
    pub grains: usize,
    /// Voxels that slid or sank during the tick.
    pub moved_voxels: u32,
    /// Voxels turned into grains by falling or failing wedges during the tick.
    pub released_voxels: u32,
    /// Grains deposited during the tick.
    pub landed_voxels: u32,
    /// Cells the landings of the tick had to climb because an earlier landing took theirs.
    pub rerolled_landings: u32,
    /// Voxels released by cohesive wedge failures during the tick (part of `released_voxels`).
    pub wedge_voxels: u32,
    /// Cohesive wedge failures (crest slices) triggered during the tick.
    pub wedge_failures: u32,
    /// Wedge failures since the start.
    pub wedge_failures_total: u64,
    /// Voxels released into the world by pour sources since the start.
    pub poured_voxels_total: u64,
    /// Chunks scanned during the tick.
    pub scanned_chunks: u32,
    /// Of those, chunks with something unstable.
    pub busy_chunks: u32,
    /// Of those, chunks whose scan was skipped because nothing it reads had changed since the
    /// last scan found them stable.
    pub skipped_chunks: u32,
    /// Time stepping and landing grains (ms).
    pub grain_ms: f64,
    /// Time scanning chunks (ms).
    pub scan_ms: f64,
    /// Time applying proposals (ms).
    pub apply_ms: f64,
}

/// A grain as the renderer sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrainView {
    /// Stable id (creation order), for a stable choice of which grains to draw.
    pub id: u64,
    /// Centre in metres at the end of the last tick.
    pub pos_m: [f32; 3],
    /// Velocity in m/s (to extrapolate between ticks).
    pub vel_m_s: [f32; 3],
    /// Material of the grain.
    pub material: MaterialId,
}

struct Shared {
    stats: Mutex<GranularStats>,
    grains: Mutex<Arc<Vec<GrainView>>>,
    snapshots: AtomicBool,
    moisture: Mutex<Option<Arc<dyn SoilMoisture>>>,
    roots: Mutex<Option<Arc<dyn RootCohesion>>>,
}

/// A cheap, thread-safe view of a [`Granular`] subsystem that has been handed to the `Sim`:
/// statistics and the grains to draw.
#[derive(Clone)]
pub struct GranularHandle {
    shared: Arc<Shared>,
}

impl GranularHandle {
    /// Statistics of the most recent tick.
    pub fn stats(&self) -> GranularStats {
        self.shared
            .stats
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Connects a soil moisture field (the hydro window): cohesion then follows the saturation
    /// of the soil (dry, damp at field capacity, saturated) and wet slopes are tested for
    /// shallow slips with pore pressure ([`rules::find_slip`]). Without a field all soil is dry.
    /// May be called at any time; the field is read from the next tick on.
    pub fn set_soil_moisture(&self, field: Arc<dyn SoilMoisture>) {
        *self
            .shared
            .moisture
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(field);
    }

    /// Connects a root cohesion field (the plants, M7a task D): the cohesion of the roots is
    /// added to the intact cohesive soil down to the root depth, so vegetated slopes hold
    /// where bare ones fail. Chunk scans that were found stable are repeated when the roots
    /// around them change. May be called at any time; the field is read from the next tick on.
    pub fn set_root_cohesion(&self, field: Arc<dyn RootCohesion>) {
        *self
            .shared
            .roots
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(field);
    }

    /// The grains in flight at the end of the last tick. The first call enables publishing
    /// (copying the grains every tick costs a little, so it is off until someone looks).
    pub fn grains(&self) -> Arc<Vec<GrainView>> {
        self.shared.snapshots.store(true, Ordering::Relaxed);
        self.shared
            .grains
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

/// A running pour.
struct PourSource {
    id: u64,
    pos_m: Vec3,
    material: MaterialId,
    rate_g_s: u32,
    remaining_ticks: u32,
    carry_voxels: f64,
}

/// Per-material voxel bookkeeping: `[removed from the grid, deposited into the grid, spawned by
/// pour sources]`. `removed - added + spawned` must equal the grains in flight.
type Ledger = Vec<[i64; 3]>;

fn ledger_entry(ledger: &mut Ledger, m: MaterialId) -> &mut [i64; 3] {
    if ledger.len() <= m.index() {
        ledger.resize(m.index() + 1, [0; 3]);
    }
    &mut ledger[m.index()]
}

/// The granular matter subsystem. Register it on a `cw_sim::Sim` with rate divisor 1.
pub struct Granular {
    props: Option<Arc<Props>>,
    grains: Vec<Grain>,
    next_grain_id: u64,
    sources: Vec<PourSource>,
    next_source_id: u64,
    quiet: BTreeMap<ChunkPos, u8>,
    /// Per chunk whose last scan found nothing to do: the fingerprint of what that scan read.
    /// A pure memo (never part of the state hash): a scan whose inputs are unchanged would
    /// find nothing again.
    stable_at: BTreeMap<ChunkPos, u128>,
    /// Per chunk that went to sleep with granular matter under roots: the summed root cohesion
    /// over its columns at that time. A sleeping chunk is not scanned, so the memo cannot see
    /// the roots rot; every [`ROOT_WATCH_TICKS`] the sum is taken again and a chunk whose roots
    /// lost [`ROOT_WATCH_LOSS`] of it is woken. A watch list only (never part of the state hash).
    root_watch: BTreeMap<ChunkPos, f32>,
    ledger: Ledger,
    stats: GranularStats,
    shared: Arc<Shared>,
}

/// Cohesion of the roots summed over the columns of a chunk at their centres (one sample per
/// 0.4 m cell of the roots field), in Pa.
fn chunk_root_sum_pa(roots: &dyn RootCohesion, chunk: ChunkPos) -> f32 {
    let o = chunk.origin().0;
    let step = 4;
    let mut sum = 0.0;
    for dz in 0..cw_core::consts::CHUNK_SIZE / step {
        for dx in 0..cw_core::consts::CHUNK_SIZE / step {
            sum += roots
                .cohesion_pa_at_voxel(o.x + dx * step + step / 2, o.z + dz * step + step / 2)
                .max(0.0);
        }
    }
    sum
}

impl Default for Granular {
    fn default() -> Self {
        Self::new()
    }
}

impl Granular {
    /// A subsystem with no grains.
    pub fn new() -> Self {
        Self {
            props: None,
            grains: Vec::new(),
            next_grain_id: 0,
            sources: Vec::new(),
            next_source_id: 0,
            quiet: BTreeMap::new(),
            stable_at: BTreeMap::new(),
            root_watch: BTreeMap::new(),
            ledger: Vec::new(),
            stats: GranularStats::default(),
            shared: Arc::new(Shared {
                stats: Mutex::new(GranularStats::default()),
                grains: Mutex::new(Arc::new(Vec::new())),
                snapshots: AtomicBool::new(false),
                moisture: Mutex::new(None),
                roots: Mutex::new(None),
            }),
        }
    }

    /// Connects a root cohesion field before the subsystem is boxed (the same as
    /// [`GranularHandle::set_root_cohesion`], which also works afterwards).
    pub fn set_root_cohesion(&mut self, field: Arc<dyn RootCohesion>) {
        self.handle().set_root_cohesion(field);
    }

    /// A handle for statistics and rendering; take it before boxing the subsystem.
    pub fn handle(&self) -> GranularHandle {
        GranularHandle {
            shared: Arc::clone(&self.shared),
        }
    }

    /// Statistics of the last tick.
    pub fn stats(&self) -> &GranularStats {
        &self.stats
    }

    /// Number of grains in flight.
    pub fn grain_count(&self) -> usize {
        self.grains.len()
    }

    /// Grains in flight per material (sorted by material id): for conservation checks.
    pub fn grain_counts(&self) -> BTreeMap<MaterialId, u64> {
        let mut m = BTreeMap::new();
        for g in &self.grains {
            *m.entry(g.voxel.material()).or_insert(0) += 1;
        }
        m
    }

    /// Voxels released by pour sources so far, per material (they are new mass entering the
    /// world, everything else is conserved).
    pub fn poured_counts(&self) -> BTreeMap<MaterialId, u64> {
        let mut m = BTreeMap::new();
        for (i, e) in self.ledger.iter().enumerate() {
            if e[2] > 0
                && let Some(id) = MaterialId::from_index(i)
            {
                m.insert(id, e[2] as u64);
            }
        }
        m
    }

    fn start_pour(&mut self, ev: &SimEvent) {
        if let SimEvent::PourStream {
            x_mm,
            y_mm,
            z_mm,
            material,
            rate_g_s,
            duration_ticks,
        } = *ev
        {
            let granular = self
                .props
                .as_ref()
                .is_some_and(|p| p.granular(material).is_some());
            if granular && rate_g_s > 0 && duration_ticks > 0 {
                self.sources.push(PourSource {
                    id: self.next_source_id,
                    pos_m: Vec3::new(x_mm as f32, y_mm as f32, z_mm as f32) * 1e-3,
                    material,
                    rate_g_s,
                    remaining_ticks: u32::from(duration_ticks),
                    carry_voxels: 0.0,
                });
                self.next_source_id += 1;
            }
        }
    }

    /// Releases the grains of every running source for this tick.
    fn spawn(&mut self, ctx: &SimContext<'_>, props: &Props) {
        let dt = ctx.dt_s;
        for s in &mut self.sources {
            let Some(g) = props.granular(s.material) else {
                s.remaining_ticks = 0;
                continue;
            };
            let voxel_mass_kg = f64::from(g.density_kg_m3) * VOXEL_VOLUME_M3;
            s.carry_voxels += f64::from(s.rate_g_s) * 1e-3 * dt / voxel_mass_kg;
            let n = (s.carry_voxels + 1e-9).floor();
            s.carry_voxels -= n;
            for i in 0..n as u64 {
                let mut rng = ctx.rng(&[s.id, i]);
                let jitter =
                    Vec3::new(rng.next_f32() - 0.5, 0.0, rng.next_f32() - 0.5) * VOXEL_SIZE_M;
                // Released at a random moment within the tick: it has already fallen a bit.
                let t = rng.next_f32() * dt as f32;
                let fall = 0.5 * GRAVITY_M_S2 as f32 * t * t;
                let mut pos = s.pos_m + jitter - Vec3::new(0.0, fall, 0.0);
                let mut cell = VoxelPos::from_world_m(pos).0;
                let mut free = false;
                for _ in 0..SOURCE_SEARCH_CELLS {
                    if props.cell_class(ctx.world, cell) == Class::Gas {
                        free = true;
                        break;
                    }
                    cell.y += 1;
                }
                if !free {
                    continue;
                }
                pos.y = pos.y.max((cell.y as f32 + 0.5) * VOXEL_SIZE_M);
                let voxel = Voxel::from_material(s.material).with_state(REMOLDED_STATE_BIT);
                self.grains.push(Grain {
                    id: self.next_grain_id,
                    voxel,
                    pos_m: pos,
                    vel_m_s: Vec3::new(0.0, -GRAVITY_M_S2 as f32 * t, 0.0),
                });
                self.next_grain_id += 1;
                ledger_entry(&mut self.ledger, s.material)[2] += 1;
                self.stats.poured_voxels_total += 1;
            }
            s.remaining_ticks -= 1;
        }
        self.sources.retain(|s| s.remaining_ticks > 0);
    }

    /// Deposits a grain that came to rest in `cell`, preferably at `hint` (the cell the parallel
    /// pre-pass found against the world before this tick's deposits). Returns `false` if there
    /// was no free cell or the world refused the edit; the grain then stays in flight and tries
    /// again.
    fn deposit(
        ctx: &mut SimContext<'_>,
        props: &Props,
        grain: &Grain,
        cell: IVec3,
        hint: Option<IVec3>,
        stats: &mut GranularStats,
    ) -> bool {
        // The hinted cell, or the first free cell above it when an earlier grain of this tick
        // took it (grains of a falling column land in the same cell one after the other and
        // simply stack; the repose rule spreads the stack from the next tick on).
        let mut target = None;
        if let Some(h) = hint {
            let mut c = h;
            for _ in 0..STACK_SEARCH_CELLS {
                if props.cell_class(ctx.world, c) == Class::Gas {
                    target = Some(c);
                    break;
                }
                c.y += 1;
                stats.rerolled_landings += 1;
            }
        } else {
            let mut rng = ctx.rng(&[grain.id]);
            let reader = Reader::new(ctx.world, props);
            target = rest_cell(&reader, props, grain, cell, &mut rng);
        }
        let Some(c) = target else {
            return false;
        };
        ctx.world.set(VoxelPos(c), remold(grain.voxel))
    }
}

/// Where a grain that came to rest in `cell` ends up: the first free cell at or above it, then
/// rolled down the surface by the repose rule for at most [`ROLL_STEPS`] voxels. `None` if there
/// is no free cell nearby.
fn rest_cell(
    reader: &Reader<'_>,
    props: &Props,
    grain: &Grain,
    cell: IVec3,
    rng: &mut cw_core::rng::Pcg32,
) -> Option<IVec3> {
    let mut c = cell;
    let mut free = false;
    for _ in 0..=DEPOSIT_SEARCH_CELLS {
        if reader.class(c) == Class::Gas {
            free = true;
            break;
        }
        c.y += 1;
    }
    if !free {
        return None;
    }
    if let Some(g) = props.granular(grain.voxel.material()) {
        let class_at = |p: IVec3| reader.class(p);
        for _ in 0..ROLL_STEPS {
            let mask = unstable_dirs(&class_at, c, g);
            if mask == 0 {
                break;
            }
            let pick = rng.next_u32() % mask.count_ones();
            let Some(&(dx, dz)) = rules::DIRS
                .iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, d)| d)
                .nth(pick as usize)
            else {
                break;
            };
            c = rules::slide_target(&class_at, c, (dx, dz));
        }
    }
    Some(c)
}

/// The voxel with the remolded state bit set.
fn remold(v: Voxel) -> Voxel {
    v.with_state(v.state() | REMOLDED_STATE_BIT)
}

/// The mutable state `apply` writes to besides the world.
struct Sink<'a> {
    grains: &'a mut Vec<Grain>,
    next_grain_id: &'a mut u64,
    ledger: &'a mut Ledger,
    stats: &'a mut GranularStats,
}

impl Sink<'_> {
    /// Removes the voxel at `p` from the world and turns it into a grain.
    fn release(&mut self, world: &mut VoxelWorld, p: IVec3, v: Voxel, vel: Vec3) -> bool {
        if !world.set(VoxelPos(p), Voxel::AIR) {
            return false;
        }
        self.grains.push(Grain {
            id: *self.next_grain_id,
            voxel: v,
            pos_m: VoxelPos(p).center_world_m(),
            vel_m_s: vel,
        });
        *self.next_grain_id += 1;
        ledger_entry(self.ledger, v.material())[0] += 1;
        self.stats.released_voxels += 1;
        true
    }
}

/// Applies one chunk's proposals. Every proposal is validated against the current world first
/// (earlier proposals of the same tick may have changed it); a stale one is dropped and the
/// chunk will propose again if it is still needed.
fn apply(world: &mut VoxelWorld, props: &Props, prop: &ChunkProposals, sink: &mut Sink<'_>) {
    for &(p, v) in &prop.falls {
        if world.get(VoxelPos(p)) == v {
            sink.release(world, p, v, Vec3::ZERO);
        }
    }
    for &(p, v) in &prop.sinks {
        let below = p - IVec3::Y;
        let liquid = world.get(VoxelPos(below));
        if world.get(VoxelPos(p)) == v
            && props.class_of(liquid) == Class::Liquid
            && props.density_of(liquid.material()) < props.density_of(v.material())
            && world.set(VoxelPos(below), remold(v))
        {
            world.set(VoxelPos(p), liquid);
            sink.stats.moved_voxels += 1;
        }
    }
    for &(src, v, dst) in &prop.slides {
        let class_dst = props.class_of(world.get(VoxelPos(dst)));
        let class_over = props.class_of(world.get(VoxelPos(dst + IVec3::Y)));
        if world.get(VoxelPos(src)) == v
            && class_dst == Class::Gas
            && class_over == Class::Gas
            && world.is_loaded(VoxelPos(dst).chunk())
            && world.set(VoxelPos(dst), remold(v))
        {
            world.set(VoxelPos(src), Voxel::AIR);
            sink.stats.moved_voxels += 1;
        }
    }
    for w in &prop.wedges {
        let mut any = false;
        for c in &w.cells {
            let v = world.get(VoxelPos(c.pos));
            if props.class_of(v) != Class::Granular {
                continue;
            }
            let vel = Vec3::new(w.dir.0 as f32, 0.0, w.dir.1 as f32) * c.speed_m_s;
            if sink.release(world, c.pos, v, vel) {
                any = true;
                sink.stats.wedge_voxels += 1;
            }
        }
        if any {
            sink.stats.wedge_failures += 1;
            sink.stats.wedge_failures_total += 1;
        }
    }
}

#[inline]
fn mix(h: u64, x: u64) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    (h.rotate_left(5) ^ x).wrapping_mul(K)
}

impl Subsystem for Granular {
    fn name(&self) -> &str {
        "granular"
    }

    fn wake_policy(&self) -> WakePolicy {
        WakePolicy {
            reach_voxels: WAKE_REACH_VOXELS,
            own_reach_voxels: OWN_WAKE_REACH_VOXELS,
            // The rules read materials only (state bits are written by this subsystem, fill
            // levels of liquids do not matter to grains).
            on_value_changes: false,
        }
    }

    fn tick(&mut self, ctx: &mut SimContext<'_>) {
        let props = Arc::clone(
            self.props
                .get_or_insert_with(|| Arc::new(Props::new(ctx.registry))),
        );
        let dt = ctx.dt_s as f32;
        let carried_failures = self.stats.wedge_failures_total;
        let carried_poured = self.stats.poured_voxels_total;
        self.stats = GranularStats {
            wedge_failures_total: carried_failures,
            poured_voxels_total: carried_poured,
            ..GranularStats::default()
        };

        let events: Vec<SimEvent> = ctx.events().to_vec();
        for e in &events {
            self.start_pour(e);
        }
        self.spawn(ctx, &props);

        // Grains: advance in parallel, deposit serially in creation order.
        let t0 = Instant::now();
        let outcomes: Vec<Outcome> = {
            let world: &VoxelWorld = ctx.world;
            self.grains
                .par_iter_mut()
                .map(|g| step_grain(world, &props, g, dt))
                .collect()
        };
        // Where the landed grains come to rest, computed in parallel against the world as it is
        // before any of this tick's deposits (a landing whose cell is taken by an earlier
        // deposit rolls again serially).
        let hints: Vec<Option<IVec3>> = {
            let shared_ctx: &SimContext<'_> = ctx;
            let grains = &self.grains;
            outcomes
                .par_iter()
                .enumerate()
                .map(|(i, o)| match *o {
                    Outcome::Landed(cell) => {
                        let reader = Reader::new(shared_ctx.world, &props);
                        let mut rng = shared_ctx.rng(&[grains[i].id]);
                        rest_cell(&reader, &props, &grains[i], cell, &mut rng)
                    }
                    Outcome::Moving => None,
                })
                .collect()
        };
        let old = std::mem::take(&mut self.grains);
        let mut kept = Vec::with_capacity(old.len());
        for ((g, o), hint) in old.into_iter().zip(outcomes).zip(hints) {
            match o {
                Outcome::Landed(cell) => {
                    if Self::deposit(ctx, &props, &g, cell, hint, &mut self.stats) {
                        ledger_entry(&mut self.ledger, g.voxel.material())[1] += 1;
                        self.stats.landed_voxels += 1;
                    } else {
                        let mut g = g;
                        g.vel_m_s = Vec3::ZERO;
                        kept.push(g);
                    }
                }
                Outcome::Moving => kept.push(g),
            }
        }
        // New grains appended by `spawn` were stepped above; keep creation order.
        self.grains = kept;
        self.stats.grain_ms = t0.elapsed().as_secs_f64() * 1e3;

        // Chunks: scan in parallel from the read-only world.
        let t1 = Instant::now();
        let chunks: Vec<ChunkPos> = ctx.active_chunks().to_vec();
        let p_move = (slide_speed_m_s() * ctx.dt_s / f64::from(VOXEL_SIZE_M)).min(1.0) as f32;
        // The field of this tick: a lock-free copy if the source offers one (the scan reads it
        // for every exposed voxel from all threads).
        let moisture: Option<Arc<dyn SoilMoisture>> = self
            .shared
            .moisture
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
            .map(|m| m.frozen().unwrap_or(m));
        let roots: Option<Arc<dyn RootCohesion>> = self
            .shared
            .roots
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
            .map(|r| r.frozen().unwrap_or(r));
        // Chunks that sleep under roots that rot are woken (see `root_watch`).
        self.root_watch
            .retain(|c, _| chunks.binary_search(c).is_err());
        match roots.as_deref() {
            Some(r) if ctx.tick.0.is_multiple_of(ROOT_WATCH_TICKS) => {
                let mut wake = Vec::new();
                for (c, then) in &mut self.root_watch {
                    let now = chunk_root_sum_pa(r, *c);
                    if now < *then * (1.0 - ROOT_WATCH_LOSS) {
                        wake.push(*c);
                    } else if now > *then {
                        *then = now;
                    }
                }
                for c in wake {
                    self.root_watch.remove(&c);
                    ctx.wake(c);
                }
            }
            Some(_) => {}
            None => self.root_watch.clear(),
        }
        let results: Vec<(ChunkProposals, Option<u128>)> = {
            let shared_ctx: &SimContext<'_> = ctx;
            let field = moisture.as_deref();
            let root_field = roots.as_deref();
            let stable_at = &self.stable_at;
            chunks
                .par_iter()
                .map_init(Scratch::default, |scratch, &c| {
                    let mut rng = shared_ctx.chunk_rng(c);
                    scan_chunk_memo(
                        shared_ctx.world,
                        &props,
                        c,
                        scratch,
                        &mut rng,
                        p_move,
                        field,
                        root_field,
                        stable_at.get(&c).copied(),
                    )
                })
                .collect()
        };
        self.stats.scan_ms = t1.elapsed().as_secs_f64() * 1e3;

        // Apply serially in chunk order, then update the sleep counters.
        let t2 = Instant::now();
        self.stats.scanned_chunks = chunks.len() as u32;
        self.quiet.retain(|c, _| chunks.binary_search(c).is_ok());
        self.stable_at
            .retain(|c, _| chunks.binary_search(c).is_ok());
        for (c, (r, key)) in chunks.iter().zip(&results) {
            match key {
                Some(k) if r.is_stable() => {
                    self.stable_at.insert(*c, *k);
                }
                _ => {
                    self.stable_at.remove(c);
                }
            }
            self.stats.skipped_chunks += u32::from(r.skipped);
            let mut sink = Sink {
                grains: &mut self.grains,
                next_grain_id: &mut self.next_grain_id,
                ledger: &mut self.ledger,
                stats: &mut self.stats,
            };
            apply(ctx.world, &props, r, &mut sink);
            if r.busy {
                self.stats.busy_chunks += 1;
                self.quiet.remove(c);
            } else {
                let n = self.quiet.entry(*c).or_insert(0);
                *n += 1;
                if *n >= QUIET_TICKS {
                    self.quiet.remove(c);
                    ctx.settle(*c);
                    if let Some(r) = roots.as_deref() {
                        let sum = chunk_root_sum_pa(r, *c);
                        if sum > 0.0 && scan::has_granular(ctx.world, &props, *c) {
                            self.root_watch.insert(*c, sum);
                        }
                    }
                }
            }
        }
        self.stats.apply_ms = t2.elapsed().as_secs_f64() * 1e3;
        self.stats.grains = self.grains.len();

        *self
            .shared
            .stats
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = self.stats.clone();
        if self.shared.snapshots.load(Ordering::Relaxed) {
            let view: Vec<GrainView> = self
                .grains
                .iter()
                .map(|g| GrainView {
                    id: g.id,
                    pos_m: g.pos_m.to_array(),
                    vel_m_s: g.vel_m_s.to_array(),
                    material: g.voxel.material(),
                })
                .collect();
            *self
                .shared
                .grains
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Arc::new(view);
        }
    }

    fn invariants(&self, _world: &VoxelWorld) -> InvariantReport {
        let mut report = InvariantReport::ok();
        let mut in_flight: BTreeMap<usize, i64> = BTreeMap::new();
        for g in &self.grains {
            *in_flight.entry(g.voxel.material().index()).or_insert(0) += 1;
            if !g.pos_m.is_finite() || !g.vel_m_s.is_finite() {
                report
                    .violations
                    .push(format!("grain {} has a non-finite state", g.id));
            }
        }
        for (i, e) in self.ledger.iter().enumerate() {
            let expected = e[0] - e[1] + e[2];
            let actual = in_flight.remove(&i).unwrap_or(0);
            if expected != actual {
                report.violations.push(format!(
                    "material {i}: removed {} - deposited {} + poured {} = {expected}, but {actual} grains are in flight",
                    e[0], e[1], e[2]
                ));
            }
        }
        for (i, n) in in_flight {
            report
                .violations
                .push(format!("material {i}: {n} grains without ledger entry"));
        }
        report
    }

    fn state_hash(&self) -> u64 {
        let mut h = mix(0, self.grains.len() as u64);
        for g in &self.grains {
            h = mix(h, g.id);
            h = mix(h, u64::from(g.voxel.raw()));
            for a in 0..3 {
                h = mix(h, u64::from(g.pos_m[a].to_bits()));
                h = mix(h, u64::from(g.vel_m_s[a].to_bits()));
            }
        }
        h = mix(h, self.next_grain_id);
        for s in &self.sources {
            h = mix(h, s.id);
            h = mix(h, u64::from(s.remaining_ticks));
            h = mix(h, s.carry_voxels.to_bits());
            h = mix(h, u64::from(s.rate_g_s));
        }
        for e in &self.ledger {
            for v in e {
                h = mix(h, *v as u64);
            }
        }
        for (c, n) in &self.quiet {
            h = mix(h, c.0.x as u64);
            h = mix(h, c.0.y as u64);
            h = mix(h, c.0.z as u64);
            h = mix(h, u64::from(*n));
        }
        h
    }
}
