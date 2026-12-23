//! Structural integrity and rigid-body debris (PLAN section 5, subsystems 2 and 10).
//!
//! [`Structural`] is a [`cw_sim::Subsystem`]. It reacts to `VoxelsRemoved` / `VoxelsAdded`
//! events (player edits, other subsystems), and for the rigid voxels around the edit:
//!
//! 1. **Connectivity**: rigid voxels (material phase `Solid`) are connected through faces. A
//!    cluster that cannot reach ground is detached. Ground is the world's bottom and side
//!    faces, granular matter directly below, chunks that are not loaded (streamed worlds), or
//!    any cluster larger than [`StructuralConfig::max_cluster_voxels`] (a "large anchored
//!    region": big masses are assumed to be bedrock, which also bounds the cost of an edit).
//! 2. **Load model**: rigid overhangs whose span exceeds the cantilever limit
//!    `L_max = sqrt(sigma_t h / (3 rho g))` are cut at their roots and detached (see
//!    [`cantilever_l_max_m`] and the `load` module for the derivation and the heuristic).
//!
//! A detached cluster is removed from the world and becomes a rigid body in
//! [`cw_physics::PhysicsWorld`], which falls and tumbles against greedy-merged terrain
//! colliders. When the body sleeps its voxels are written back into the world at their rotated,
//! rounded positions (nearest free cell on conflict): the voxel count per material is exactly
//! conserved (tracked in a ledger and checked by [`cw_sim::Subsystem::invariants`]).
//!
//! Hard impacts (energy above the crushing energy of one voxel of the terrain at the contact)
//! wake the surrounding chunks so that the granular subsystem can react.
//!
//! No material is ever matched by name: classes, strengths and densities come from the
//! registry.

mod connectivity;
mod displace;
mod load;
mod terrain;
mod view;

pub use load::cantilever_l_max_m;

/// Where the liquid in `cells` goes when something is placed into all of them (a voxel edit,
/// re-voxelised debris): the voxels to write before the cells are overwritten. Water rises up
/// its column, else goes to the nearest free cell; fill is conserved exactly. `None` when some
/// of it finds no room (then nothing may be written).
pub fn displace_liquid(
    world: &cw_voxel::VoxelWorld,
    registry: &cw_data::MaterialRegistry,
    cells: &[cw_core::coords::VoxelPos],
) -> Option<Vec<(cw_core::coords::VoxelPos, cw_voxel::Voxel)>> {
    displace::plan_displacement(world, &Props::new(registry), cells)
}
pub use view::{
    BodyBox, BodyInfo, BodyPick, BodyView, ReportQueue, StructuralReport, StructuralStats,
    StructuralView,
};

use crate::connectivity::find_detached;
use crate::load::{LoadLimits, find_failing_overhangs};
use crate::terrain::{Class, NEIGHBOURS, Props, Terrain};
use crate::view::{BodySnapshot, Snapshot, material_counts};
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::{IVec3, Vec3};
use cw_physics::{BodyId, GRAVITY_M_S2, Impact, MAX_BODY_VOXELS, PhysicsWorld};
use cw_sim::{InvariantReport, SimContext, SimEvent, Subsystem, VoxelBox, WakePolicy};
use cw_voxel::{Voxel, VoxelWorld};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Instant;

/// Depth in metres whose overburden stress is taken as the yield pressure of a loose granular
/// surface when judging how hard an impact is (a 1 m column of soil weighs `rho g * 1 m`,
/// 10 to 20 kPa: the order of the bearing pressure of loose sand and fill).
pub const GRANULAR_REFERENCE_DEPTH_M: f32 = 1.0;

/// Volume of one voxel in m^3.
const VOXEL_VOLUME_M3: f32 = VOXEL_SIZE_M * VOXEL_SIZE_M * VOXEL_SIZE_M;

/// Limits and budgets of [`Structural`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StructuralConfig {
    /// Connectivity: clusters with more voxels than this count as anchored, so it is the
    /// largest load-bearing cluster that can detach; the canopy that falls with it may take the
    /// body up to `MAX_BODY_VOXELS`.
    pub max_cluster_voxels: usize,
    /// Load model: overhangs with more columns than this are assumed stable.
    pub max_overhang_runs: usize,
    /// Voxel reads allowed per tick for collecting seeds around edits (a single large edit is
    /// always processed in one tick).
    pub scan_budget_per_tick: usize,
    /// Voxels the connectivity search may visit per tick before it defers the remaining seeds
    /// to the next tick.
    pub visit_budget_per_tick: usize,
    /// Terrain colliders (chunks with solids) that may be built per tick. Bodies whose
    /// surroundings are still waiting for a collider are held until it exists.
    pub terrain_builds_per_tick: usize,
    /// A body older than this and nearly at rest is re-voxelised even if rapier keeps it awake.
    pub max_body_age_s: f32,
    /// Margin in metres around a body for which terrain colliders are kept.
    pub terrain_margin_m: f32,
    /// Most bodies kept as objects (`SimEvent::KeepBody`); the oldest beyond return to the grid
    /// when they rest (ADR 0009 budget: 64 tree bodies).
    pub max_kept_bodies: usize,
}

impl Default for StructuralConfig {
    fn default() -> Self {
        Self {
            max_cluster_voxels: 150_000,
            max_overhang_runs: 30_000,
            scan_budget_per_tick: 2_000_000,
            visit_budget_per_tick: 25_000,
            terrain_builds_per_tick: 6,
            max_body_age_s: 30.0,
            terrain_margin_m: 0.6,
            max_kept_bodies: 64,
        }
    }
}

/// A queued dig into a body.
struct PendingDig {
    body: BodyId,
    centre_m: Vec3,
    radius_m: f32,
    request: u32,
}

/// A queued `TakeBody`.
struct PendingTake {
    body: BodyId,
    request: u32,
    max_mass_g: u32,
}

/// The structural subsystem. Register it with [`cw_sim::Sim::add_subsystem`] and keep the
/// [`StructuralView`] returned by [`Structural::new`] to draw the bodies.
pub struct Structural {
    cfg: StructuralConfig,
    props: Option<Arc<Props>>,
    physics: PhysicsWorld,
    /// Edited regions (already grown by one voxel) waiting to be analysed.
    pending_regions: Vec<VoxelBox>,
    /// Digs into bodies queued by `DigBody` events, applied at the start of the next tick.
    pending_digs: Vec<PendingDig>,
    /// Seeds left over by the per-tick budget.
    pending_seeds: Vec<VoxelPos>,
    /// Events emitted by this subsystem last tick, to ignore when they come back.
    own_events: Vec<SimEvent>,
    /// `KeepBody` requests waiting for the next tick.
    pending_keeps: Vec<BodyId>,
    /// `TakeBody` requests waiting for the next tick.
    pending_takes: Vec<PendingTake>,
    /// Bodies kept as objects, with the order in which they were kept.
    kept: BTreeMap<BodyId, u64>,
    kept_seq: u64,
    /// Reports of this tick, published with the snapshot.
    reports: Vec<StructuralReport>,
    /// Voxels detached minus voxels re-voxelised, per material id.
    ledger: BTreeMap<u16, i64>,
    stats: StructuralStats,
    view: StructuralView,
    ticks: u64,
    cumulative_tick_ms: f64,
    cumulative_physics_ms: f64,
    cumulative_detect_ms: f64,
}

fn grow(r: VoxelBox, by: i32) -> VoxelBox {
    VoxelBox::new(
        VoxelPos(r.min.0 - IVec3::splat(by)),
        VoxelPos(r.max.0 + IVec3::splat(by)),
    )
}

fn clip(r: VoxelBox, world: &VoxelWorld) -> Option<VoxelBox> {
    let b = world.bounds();
    let min = r.min.0.max(b.min.0);
    let max = r.max.0.min(b.max.0);
    min.cmplt(max)
        .all()
        .then(|| VoxelBox::new(VoxelPos(min), VoxelPos(max)))
}

fn volume(r: &VoxelBox) -> usize {
    let d = r.max.0 - r.min.0;
    (d.x.max(0) as usize) * (d.y.max(0) as usize) * (d.z.max(0) as usize)
}

fn bounds_of(cells: &[VoxelPos]) -> VoxelBox {
    let (mut lo, mut hi) = (IVec3::MAX, IVec3::MIN);
    for c in cells {
        lo = lo.min(c.0);
        hi = hi.max(c.0 + IVec3::ONE);
    }
    VoxelBox::new(VoxelPos(lo), VoxelPos(hi))
}

impl Structural {
    /// Creates the subsystem with default limits and the view onto its state.
    pub fn new() -> (Self, StructuralView) {
        Self::with_config(StructuralConfig::default())
    }

    /// Creates the subsystem with explicit limits.
    pub fn with_config(cfg: StructuralConfig) -> (Self, StructuralView) {
        let view = StructuralView::default();
        (
            Self {
                cfg,
                props: None,
                physics: PhysicsWorld::new(),
                pending_regions: Vec::new(),
                pending_digs: Vec::new(),
                pending_seeds: Vec::new(),
                own_events: Vec::new(),
                pending_keeps: Vec::new(),
                pending_takes: Vec::new(),
                kept: BTreeMap::new(),
                kept_seq: 0,
                reports: Vec::new(),
                ledger: BTreeMap::new(),
                stats: StructuralStats::default(),
                view: view.clone(),
                ticks: 0,
                cumulative_tick_ms: 0.0,
                cumulative_physics_ms: 0.0,
                cumulative_detect_ms: 0.0,
            },
            view,
        )
    }

    /// Queues the edit events (ignoring the ones this subsystem emitted itself).
    fn ingest(&mut self, events: &[SimEvent]) {
        let mut own = std::mem::take(&mut self.own_events);
        for ev in events {
            if let Some(i) = own.iter().position(|e| e == ev) {
                own.remove(i);
                continue;
            }
            match ev {
                SimEvent::VoxelsRemoved { region } | SimEvent::VoxelsAdded { region } => {
                    self.pending_regions.push(grow(*region, 1));
                }
                SimEvent::DigBody {
                    body,
                    x_mm,
                    y_mm,
                    z_mm,
                    radius_mm,
                    request,
                } => self.pending_digs.push(PendingDig {
                    body: BodyId(*body),
                    centre_m: Vec3::new(*x_mm as f32, *y_mm as f32, *z_mm as f32) * 0.001,
                    radius_m: *radius_mm as f32 * 0.001,
                    request: *request,
                }),
                SimEvent::KeepBody { body } => self.pending_keeps.push(BodyId(*body)),
                SimEvent::TakeBody {
                    body,
                    request,
                    max_mass_g,
                } => self.pending_takes.push(PendingTake {
                    body: BodyId(*body),
                    request: *request,
                    max_mass_g: *max_mass_g,
                }),
                SimEvent::ClusterDetached { .. }
                | SimEvent::BodyDetached { .. }
                | SimEvent::PourStream { .. } => {}
            }
        }
    }

    /// Applies the queued body digs in event order. A dig aimed at a body that an earlier dig of
    /// this batch split is applied to each of its pieces (at the piece's own local position);
    /// a dig aimed at a body that no longer exists (re-voxelised meanwhile) is dropped.
    fn apply_digs(&mut self, ctx: &SimContext<'_>) {
        let digs = std::mem::take(&mut self.pending_digs);
        let mut replaced: BTreeMap<BodyId, Vec<(BodyId, Vec3)>> = BTreeMap::new();
        for d in digs {
            let mut removed_all: Vec<Voxel> = Vec::new();
            let mut todo = vec![(d.body, d.centre_m)];
            while let Some((id, centre)) = todo.pop() {
                if let Some(pieces) = replaced.get(&id) {
                    // Reverse so that pieces are processed in ascending order (stack).
                    for &(pid, shift) in pieces.iter().rev() {
                        todo.push((pid, centre - shift));
                    }
                    continue;
                }
                let Some(dig) = self
                    .physics
                    .dig_sphere(id, centre, d.radius_m, ctx.registry)
                else {
                    self.stats.dropped_digs += 1;
                    continue;
                };
                if dig.removed.is_empty() {
                    continue;
                }
                removed_all.extend_from_slice(&dig.removed);
                for v in &dig.removed {
                    *self.ledger.entry(v.material().0).or_insert(0) -= 1;
                }
                self.stats.dug_voxels_total += dig.removed.len() as u64;
                if dig.pieces.len() > 1 {
                    self.stats.body_splits += 1;
                    tracing::info!(
                        body = id.0,
                        removed = dig.removed.len(),
                        pieces = ?dig.pieces.iter().map(|p| (p.id.0, p.voxel_count)).collect::<Vec<_>>(),
                        "structure: body split by a dig"
                    );
                }
                if dig.pieces.len() != 1 || dig.pieces[0].id != id {
                    let pieces: Vec<(BodyId, Vec3)> =
                        dig.pieces.iter().map(|p| (p.id, p.shift_m)).collect();
                    // Pieces of a kept body stay kept (they are the same object, cut).
                    if let Some(seq) = self.kept.remove(&id) {
                        for (pid, _) in &pieces {
                            self.kept.insert(*pid, seq);
                        }
                    }
                    self.reports.push(StructuralReport::Split {
                        parent: id.0,
                        pieces: pieces.iter().map(|(p, s)| (p.0, *s)).collect(),
                    });
                    replaced.insert(id, pieces);
                }
            }
            if d.request != 0 {
                self.reports.push(StructuralReport::Dug {
                    request: d.request,
                    body: d.body.0,
                    removed: material_counts(&removed_all),
                });
            }
        }
    }

    /// Marks the requested bodies as kept objects (never re-voxelised), evicting the oldest
    /// beyond [`StructuralConfig::max_kept_bodies`].
    fn apply_keeps(&mut self) {
        for id in std::mem::take(&mut self.pending_keeps) {
            if self.physics.state(id).is_none() || self.kept.contains_key(&id) {
                continue;
            }
            self.kept_seq += 1;
            self.kept.insert(id, self.kept_seq);
        }
        while self.kept.len() > self.cfg.max_kept_bodies {
            let Some((&oldest, _)) = self.kept.iter().min_by_key(|(id, seq)| (**seq, id.0)) else {
                break;
            };
            self.kept.remove(&oldest);
        }
    }

    /// Removes the requested bodies from the simulation if they are light enough (whole, with
    /// every voxel accounted for in the report), in event order.
    fn apply_takes(&mut self) {
        for t in std::mem::take(&mut self.pending_takes) {
            let light = self.physics.state(t.body).is_some_and(|s| {
                (f64::from(s.mass_kg) * 1000.0).round() <= f64::from(t.max_mass_g)
            });
            let voxels = if light {
                self.physics.remove_body(t.body)
            } else {
                None
            };
            let counts = voxels.map(|vs| {
                for (_, v) in &vs {
                    *self.ledger.entry(v.material().0).or_insert(0) -= 1;
                }
                self.stats.taken_voxels_total += vs.len() as u64;
                self.kept.remove(&t.body);
                material_counts(vs.iter().map(|(_, v)| v))
            });
            self.reports.push(StructuralReport::Taken {
                request: t.request,
                body: t.body.0,
                voxels: counts,
            });
        }
    }

    /// Connectivity and load analysis around the queued edits; spawns bodies.
    fn detect(&mut self, ctx: &mut SimContext<'_>, props: &Arc<Props>) {
        let mut budget = self.cfg.scan_budget_per_tick;
        let mut taken: Vec<VoxelBox> = Vec::new();
        while let Some(&r) = self.pending_regions.first() {
            let Some(r) = clip(r, ctx.world) else {
                self.pending_regions.remove(0);
                continue;
            };
            let v = volume(&r);
            if !taken.is_empty() && v > budget {
                break;
            }
            budget = budget.saturating_sub(v);
            taken.push(r);
            self.pending_regions.remove(0);
        }
        if taken.is_empty() && self.pending_seeds.is_empty() {
            return;
        }

        let (clusters, overhangs, capped) = {
            let t = Terrain::new(ctx.world, props);
            // Seeds: rigid voxels with at least one non-rigid face neighbour in the edited
            // regions (the surface of every cut).
            let mut seeds = std::mem::take(&mut self.pending_seeds);
            for r in &taken {
                for z in r.min.0.z..r.max.0.z {
                    for y in r.min.0.y..r.max.0.y {
                        for x in r.min.0.x..r.max.0.x {
                            let p = IVec3::new(x, y, z);
                            if t.is_rigid(p) && NEIGHBOURS.iter().any(|d| !t.is_rigid(p + *d)) {
                                seeds.push(VoxelPos(p));
                            }
                        }
                    }
                }
            }
            seeds.sort_unstable();
            seeds.dedup();
            // Load-bearing seeds first so detached branches are known before checking canopy.
            seeds.sort_by_key(|s| !t.is_load_bearing(s.0));
            let seeds_n = seeds.len();
            let conn_started = Instant::now();
            let det = find_detached(
                &t,
                &seeds,
                self.cfg.max_cluster_voxels,
                MAX_BODY_VOXELS,
                self.cfg.visit_budget_per_tick,
            );
            self.pending_seeds = seeds[det.seeds_consumed..].to_vec();
            let conn_ms = conn_started.elapsed().as_secs_f64() * 1e3;
            let load_started = Instant::now();
            let load = find_failing_overhangs(
                &t,
                &taken,
                LoadLimits {
                    max_runs: self.cfg.max_overhang_runs,
                    max_voxels: MAX_BODY_VOXELS,
                },
            );
            let load_ms = load_started.elapsed().as_secs_f64() * 1e3;
            if det.capped > 0 || load.skipped > 0 {
                tracing::debug!(
                    seeds = seeds_n,
                    visited = det.visited,
                    connectivity_capped = det.capped,
                    overhangs_skipped = load.skipped,
                    connectivity_ms = format!("{conn_ms:.1}"),
                    overhang_runs = load.runs_visited,
                    load_ms = format!("{load_ms:.1}"),
                    "structural analysis skipped (size cap)"
                );
            }
            self.stats.overhang_runs_visited_total += load.runs_visited as u64;
            (
                det.clusters,
                load.failing,
                u64::from(det.capped) + u64::from(load.skipped),
            )
        };
        self.stats.capped += capped;
        for c in clusters {
            if self.spawn(ctx, props, &c) {
                self.stats.disconnected_clusters += 1;
                self.queue_cut_neighbours(ctx.world, props, &c);
            }
        }
        for o in overhangs {
            if self.spawn(ctx, props, &o.voxels) {
                self.stats.overload_clusters += 1;
                self.stats.last_overload_span_m = o.span_m;
                self.stats.last_overload_thickness_m = o.thickness_m;
                self.stats.last_overload_limit_m = o.l_max_m;
                self.queue_cut_neighbours(ctx.world, props, &o.voxels);
            }
        }
    }

    /// Queues any remaining rigid 6-neighbours of a detached cluster so overload cuts or shared
    /// canopy boundaries never leave isolated floating voxels behind.
    fn queue_cut_neighbours(&mut self, world: &VoxelWorld, props: &Props, cells: &[VoxelPos]) {
        for p in cells {
            for d in NEIGHBOURS {
                let n = VoxelPos(p.0 + d);
                if props.class(world.get(n)) == Class::Rigid {
                    self.pending_seeds.push(n);
                }
            }
        }
    }

    /// Cuts `cells` out of the world and turns them into a body. Returns whether it happened.
    fn spawn(&mut self, ctx: &mut SimContext<'_>, props: &Props, cells: &[VoxelPos]) -> bool {
        if cells.is_empty() || cells.len() > MAX_BODY_VOXELS {
            self.stats.capped += 1;
            return false;
        }
        let mut voxels: Vec<(VoxelPos, Voxel)> = Vec::with_capacity(cells.len());
        for p in cells {
            let v = ctx.world.get(*p);
            if props.class(v) != Class::Rigid {
                // Already taken by another cluster of this tick.
                return false;
            }
            voxels.push((*p, v));
        }
        let Ok(id) = self
            .physics
            .add_body(&voxels, Vec3::ZERO, Vec3::ZERO, ctx.registry)
        else {
            self.stats.capped += 1;
            return false;
        };
        for (i, (p, _)) in voxels.iter().enumerate() {
            if !ctx.world.set(*p, Voxel::AIR) {
                // Blocked (cannot happen for loaded rigid voxels): undo and drop the body.
                for (q, v) in &voxels[..i] {
                    ctx.world.set(*q, *v);
                }
                self.physics.remove_body(id);
                return false;
            }
        }
        for (_, v) in &voxels {
            *self.ledger.entry(v.material().0).or_insert(0) += 1;
        }
        self.stats.detached_voxels_total += voxels.len() as u64;
        let region = bounds_of(cells);
        tracing::info!(
            voxels = voxels.len(),
            min = ?region.min.0,
            max = ?region.max.0,
            "structure: cluster detached"
        );
        let removed = SimEvent::VoxelsRemoved { region };
        let detached = SimEvent::ClusterDetached {
            region,
            voxel_count: voxels.len() as u32,
        };
        let body = SimEvent::BodyDetached {
            body: id.0,
            source_cells: region,
        };
        for ev in [removed, detached, body] {
            ctx.emit(ev);
            self.own_events.push(ev);
        }
        self.reports.push(StructuralReport::Detached {
            body: id.0,
            source_cells: region,
            voxel_count: voxels.len() as u32,
        });
        true
    }

    /// Steps the bodies, handles impacts and re-voxelises the ones that came to rest.
    fn simulate_bodies(&mut self, ctx: &mut SimContext<'_>, props: &Arc<Props>) {
        if self.physics.body_count() == 0 {
            // Nothing to collide with: the capsule leaves rapier until bodies exist again.
            self.physics.set_player_capsule(None);
            // Let the unused terrain colliders expire.
            self.physics
                .sync_terrain(ctx.world, &|_| false, &[], ctx.tick.0, 0);
            return;
        }
        let streamed = ctx.world.edits_need_loaded();
        let b = ctx.world.bounds();
        self.physics.set_world_bounds(
            b.min.0.as_dvec3() * f64::from(VOXEL_SIZE_M),
            b.max.0.as_dvec3() * f64::from(VOXEL_SIZE_M),
        );
        let ids = self.physics.body_ids();
        let footprints: Vec<Vec<ChunkPos>> = ids
            .iter()
            .map(|&id| {
                self.physics
                    .footprint_chunks(id, 0.15, self.cfg.terrain_margin_m)
            })
            .collect();
        let wanted: Vec<ChunkPos> = footprints
            .iter()
            .flatten()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        // Canopy (`canopy_permeable` solids: foliage, grass) does not stop a body: a felled
        // crown falls through its neighbours' leaves and comes to rest on wood, rock and soil.
        let is_solid = |v: Voxel| match props.class(v) {
            Class::Rigid => props.is_load_bearing(v),
            Class::Granular => true,
            _ => false,
        };
        let deferred = self.physics.sync_terrain(
            ctx.world,
            &is_solid,
            &wanted,
            ctx.tick.0,
            self.cfg.terrain_builds_per_tick,
        );
        for (&id, fp) in ids.iter().zip(&footprints) {
            let loaded = !streamed || fp.iter().all(|c| ctx.world.is_loaded(*c));
            let ready = deferred.iter().all(|c| fp.binary_search(c).is_err());
            self.physics.set_body_enabled(id, loaded && ready);
        }
        // The player's capsule as published at the end of the player's last tick, so the pose
        // resolved in tick N enters rapier in tick N + 1.
        let capsule = self.view.player.lock().ok().and_then(|link| link.capsule);
        self.physics.set_player_capsule(capsule);
        self.physics.step(ctx.dt_s);
        let hits = self.physics.take_player_hits();
        if !hits.is_empty()
            && let Ok(mut link) = self.view.player.lock()
        {
            link.push_hits(hits);
        }
        self.stats.physics_step_ms = self.physics.stats().last_step_ms;
        self.cumulative_physics_ms += self.stats.physics_step_ms;

        for imp in self.physics.take_impacts() {
            self.handle_impact(ctx, props, imp);
        }
        for st in self.physics.states() {
            let still = st.linvel_m_s.length() < 1.0 && st.angvel_rad_s.length() < 1.0;
            let forced = st.age_s > self.cfg.max_body_age_s && still;
            if st.enabled && (st.sleeping || forced) && !self.kept.contains_key(&st.id) {
                self.revoxelise(ctx, props, st.id);
            }
        }
    }

    /// Wakes the chunks around a hard impact. The impact is hard when the energy lost exceeds
    /// the energy needed to crush one voxel of the terrain it hit: `sigma * V_voxel`, with
    /// `sigma` the compressive strength of a rigid voxel or, for granular matter,
    /// `rho g * GRANULAR_REFERENCE_DEPTH_M`. The disturbed radius is that of the crushed volume
    /// `E / sigma` taken as a sphere.
    fn handle_impact(&mut self, ctx: &mut SimContext<'_>, props: &Props, imp: Impact) {
        let centre = VoxelPos::from_world_m(imp.point_m.as_vec3());
        let mut best: Option<(i32, f32)> = None;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let p = VoxelPos(centre.0 + IVec3::new(dx, dy, dz));
                    let v = ctx.world.get(p);
                    let sigma = match props.class(v) {
                        Class::Rigid => props.compressive_pa(v),
                        Class::Granular => {
                            props.density_kg_m3(v) * GRAVITY_M_S2 * GRANULAR_REFERENCE_DEPTH_M
                        }
                        Class::Empty => continue,
                    };
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if sigma > 0.0 && best.is_none_or(|(b, _)| d2 < b) {
                        best = Some((d2, sigma));
                    }
                }
            }
        }
        let Some((_, sigma)) = best else {
            return;
        };
        if imp.energy_j < sigma * VOXEL_VOLUME_M3 {
            return;
        }
        self.stats.hard_impacts += 1;
        let crushed_m3 = imp.energy_j / sigma;
        let r_m = (3.0 * crushed_m3 / (4.0 * std::f32::consts::PI))
            .cbrt()
            .clamp(0.2, 4.0);
        let r_vox = (r_m / VOXEL_SIZE_M).ceil() as i32;
        let lo = VoxelPos(centre.0 - IVec3::splat(r_vox)).chunk();
        let hi = VoxelPos(centre.0 + IVec3::splat(r_vox)).chunk();
        for z in lo.0.z..=hi.0.z {
            for y in lo.0.y..=hi.0.y {
                for x in lo.0.x..=hi.0.x {
                    ctx.wake(ChunkPos::new(x, y, z));
                }
            }
        }
    }

    /// Writes a body back into the world if every voxel finds a free cell.
    fn revoxelise(&mut self, ctx: &mut SimContext<'_>, props: &Props, id: cw_physics::BodyId) {
        let bounds = ctx.world.bounds();
        let streamed = ctx.world.edits_need_loaded();
        let plan = {
            let world: &VoxelWorld = ctx.world;
            let mut free = |c: VoxelPos| {
                bounds.contains(c)
                    && (!streamed || world.is_loaded(c.chunk()))
                    && props.class(world.get(c)) == Class::Empty
            };
            self.physics.plan_revoxelise(id, &mut free)
        };
        let Some(plan) = plan else {
            self.stats.revoxelise_blocked += 1;
            return;
        };
        // Liquid in the cells the debris takes is pushed aside, not deleted.
        let placed: Vec<VoxelPos> = plan.cells.iter().map(|(c, _)| *c).collect();
        let Some(water) = displace::plan_displacement(ctx.world, props, &placed) else {
            self.stats.revoxelise_blocked += 1;
            return;
        };
        let displaced_fill: u64 = placed
            .iter()
            .map(|c| ctx.world.get(*c))
            .filter(|v| props.is_liquid(*v))
            .map(|v| {
                if v.aux() == 0 {
                    255
                } else {
                    u64::from(v.aux())
                }
            })
            .sum();
        let mut previous: Vec<Voxel> = Vec::with_capacity(water.len() + plan.cells.len());
        let writes: Vec<(VoxelPos, Voxel)> = water
            .iter()
            .copied()
            .chain(plan.cells.iter().copied())
            .collect();
        for (i, (c, v)) in writes.iter().enumerate() {
            previous.push(ctx.world.get(*c));
            if !ctx.world.set(*c, *v) {
                for ((q, _), old) in writes[..i].iter().zip(&previous) {
                    ctx.world.set(*q, *old);
                }
                return;
            }
        }
        self.stats.displaced_fill_total += displaced_fill;
        for (_, v) in &plan.cells {
            *self.ledger.entry(v.material().0).or_insert(0) -= 1;
        }
        self.stats.revoxelised_voxels_total += plan.cells.len() as u64;
        tracing::info!(
            voxels = plan.cells.len(),
            displaced = plan.displaced,
            "structure: body re-voxelised"
        );
        self.physics.remove_body(id);
        self.reports.push(StructuralReport::Returned { body: id.0 });
        let cells: Vec<VoxelPos> = plan.cells.iter().map(|(c, _)| *c).collect();
        let added = SimEvent::VoxelsAdded {
            region: bounds_of(&cells),
        };
        ctx.emit(added);
        self.own_events.push(added);
    }

    fn publish(&mut self) {
        let ps = self.physics.stats();
        self.stats.bodies = ps.bodies;
        self.stats.sleeping = ps.sleeping;
        self.stats.collider_chunks = ps.terrain_chunks;
        self.stats.collider_boxes = ps.terrain_boxes;
        self.stats.in_flight_voxels = self.stats.detached_voxels_total.saturating_sub(
            self.stats.revoxelised_voxels_total
                + self.stats.dug_voxels_total
                + self.stats.taken_voxels_total,
        );
        self.stats.pending_seeds = self.pending_seeds.len();
        self.stats.kept_bodies = self.kept.len();
        let bodies: Vec<BodySnapshot> = self
            .physics
            .states()
            .into_iter()
            .filter_map(|s| {
                Some(BodySnapshot {
                    id: s.id,
                    grid: self.physics.grid(s.id)?,
                    voxel_count: s.voxel_count,
                    pose: s.pose,
                    prev_pose: s.prev_pose,
                    linvel: s.linvel_m_s,
                    angvel: s.angvel_rad_s,
                    boxes: self.physics.local_boxes(s.id)?,
                    mass_kg: s.mass_kg,
                    radius_m: s.radius_m,
                    voxels: self.physics.shared_voxels(s.id)?,
                    voxel_signature: s.voxel_signature,
                    kept: self.kept.contains_key(&s.id),
                })
            })
            .collect();
        if let Ok(mut snap) = self.view.shared.lock() {
            *snap = Snapshot {
                bodies,
                stats: self.stats,
            };
        }
        self.view.push_reports(std::mem::take(&mut self.reports));
    }
}

impl Subsystem for Structural {
    fn name(&self) -> &str {
        "structural"
    }

    fn wake_policy(&self) -> WakePolicy {
        WakePolicy {
            reach_voxels: 0,
            own_reach_voxels: 0,
            on_value_changes: false,
        }
    }

    fn tick(&mut self, ctx: &mut SimContext<'_>) {
        let t0 = Instant::now();
        let props = Arc::clone(
            self.props
                .get_or_insert_with(|| Arc::new(Props::new(ctx.registry))),
        );
        self.ingest(ctx.events());
        let t1 = Instant::now();
        self.apply_digs(ctx);
        self.apply_keeps();
        self.apply_takes();
        self.detect(ctx, &props);
        self.stats.detect_ms = t1.elapsed().as_secs_f64() * 1e3;
        self.cumulative_detect_ms += self.stats.detect_ms;
        self.simulate_bodies(ctx, &props);
        // This subsystem is driven by events and keeps its own state: it never needs a chunk
        // to stay awake.
        let chunks: Vec<ChunkPos> = ctx.active_chunks().to_vec();
        for c in chunks {
            ctx.settle(c);
        }
        self.stats.tick_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.cumulative_tick_ms += self.stats.tick_ms;
        self.ticks += 1;
        self.publish();
    }

    fn invariants(&self, _world: &VoxelWorld) -> InvariantReport {
        let mut report = InvariantReport::ok();
        let mut in_bodies: BTreeMap<u16, i64> = BTreeMap::new();
        for id in self.physics.body_ids() {
            if let Some(vs) = self.physics.body_voxels(id) {
                for v in vs {
                    *in_bodies.entry(v.voxel.material().0).or_insert(0) += 1;
                }
            }
        }
        let keys: BTreeSet<u16> = in_bodies
            .keys()
            .chain(self.ledger.keys())
            .copied()
            .collect();
        for k in keys {
            let a = in_bodies.get(&k).copied().unwrap_or(0);
            let b = self.ledger.get(&k).copied().unwrap_or(0);
            if a != b {
                report.violations.push(format!(
                    "material {k}: {a} voxels in bodies but {b} detached and not yet re-voxelised"
                ));
            }
        }
        report
    }

    fn state_hash(&self) -> u64 {
        let mut h = self.physics.state_hash();
        for x in [
            self.stats.detached_voxels_total,
            self.stats.revoxelised_voxels_total,
            self.stats.disconnected_clusters,
            self.stats.overload_clusters,
            self.stats.hard_impacts,
            self.pending_seeds.len() as u64,
            self.pending_regions.len() as u64,
            self.stats.dug_voxels_total,
            self.stats.body_splits,
            self.stats.taken_voxels_total,
            self.kept.len() as u64,
        ] {
            h = (h.rotate_left(5) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        h
    }

    fn summary(&self) -> Option<String> {
        let s = &self.stats;
        let share = if self.cumulative_tick_ms > 0.0 {
            100.0 * self.cumulative_physics_ms / self.cumulative_tick_ms
        } else {
            0.0
        };
        let states = self.physics.states();
        let fastest = states
            .iter()
            .map(|b| b.linvel_m_s.length())
            .fold(0.0f32, f32::max);
        Some(format!(
            "{} bodies awake (fastest {fastest:.2} m/s), {} re-voxelise attempts blocked; detached {} voxels ({} disconnected clusters, {} overloads), re-voxelised {}, in flight {}, {} bodies, {} hard impacts, {} capped; \
             rapier step {:.1} ms total = {:.0} % of the subsystem's {:.1} ms (detection {:.1} ms); collider chunks {} ({} boxes)",
            states.iter().filter(|b| !b.sleeping).count(),
            s.revoxelise_blocked,
            s.detached_voxels_total,
            s.disconnected_clusters,
            s.overload_clusters,
            s.revoxelised_voxels_total,
            s.in_flight_voxels,
            s.bodies,
            s.hard_impacts,
            s.capped,
            self.cumulative_physics_ms,
            share,
            self.cumulative_tick_ms,
            self.cumulative_detect_ms,
            s.collider_chunks,
            s.collider_boxes,
        ))
    }
}
