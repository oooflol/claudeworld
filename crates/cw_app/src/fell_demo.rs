//! `--set fell_demo=N` (Lab, smooth renderer): the scripted felling of ADR 0009 for screenshots.
//!
//! When the Lab is ready, the demo picks the showcase tree with the clearest fall, sets three
//! physical boulders of the scatter data's physical material beside it (stamped into the voxels
//! like worldgen does, drawn as proxies while intact), and fells the tree with a notch and a
//! back cut like a player's axe. Once the trunk rests on the ground, it cuts the log twice across
//! (`SimEvent::DigBody`) and digs half of one boulder away (its proxy gives way to the voxel
//! mesh). The screenshot is taken `N` frames after the Lab was ready. The camera looks at the
//! scene from beside the felling direction.

use crate::camera::FlyCamera;
use crate::sim_host::Events;
use crate::smooth_trees::FellTarget;
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::coords::VoxelPos;
use cw_core::glam::{IVec3, Quat, Vec3};
use cw_data::{MaterialRegistry, PropStamp, ScatterRegistry, StampShape};
use cw_render_smooth::{PhysicalProxy, TreeBody};
use cw_sim::{SimEvent, VoxelBox};
use cw_sim_structural::StructuralView;
use cw_voxel::{Voxel, VoxelWorld};

/// `--set` key of the demo; the value is the frame (after the Lab is ready) of the screenshot.
pub const FELL_DEMO_KEY: &str = "fell_demo";
/// Frames after ready of the steps.
const SETUP_FRAME: u32 = 5;
const NOTCH_FRAME: u32 = 15;
const BACK_CUT_FRAME: u32 = 20;
/// Simulation ticks after the back cut at which the log is cut (the trunk has landed).
const CUT_AFTER_TICKS: u64 = 140;
/// Height of the felling cut above the base, metres.
const CUT_HEIGHT_M: f32 = 0.5;
/// Rows the felling notch rises per cell towards the front of the trunk (about 50 degrees).
const NOTCH_SLOPE: f32 = 1.2;
/// Lean of the crown above which the tree is felled along it, metres.
const LEAN_MIN_M: f32 = 0.25;
/// Score an axis loses per solid voxel in the way of the falling tree.
const BLOCK_COST: i32 = 3;
/// Distance from other trees beyond which a camera eye counts as clear of their leaves, metres.
const EYE_CLEAR_M: f32 = 6.0;
/// Crown reach that costs a plan one point, metres.
const CROWN_COST_M: f32 = 0.25;
/// Largest trunk radius the demo cuts, voxels.
const MAX_TRUNK_RADIUS_CELLS: i32 = 20;
/// Cap on the voxels visited when measuring the tree.
const MEASURE_MAX_VOXELS: usize = 400_000;
/// Grid step of the strokes of a cross cut.
const STROKE_STEP_M: f32 = 0.2;
/// Radius of one stroke of a cross cut (covers the grid: above step / sqrt 2).
const STROKE_RADIUS_M: f32 = 0.16;
/// Lengths of the two logs cut from the trunk above the felling cut, metres.
const LOG_LENGTHS_M: [f32; 2] = [1.6, 1.6];

/// The scripted felling.
pub struct FellDemo {
    shot_frames: u32,
    frames_ready: u32,
    tree: Option<FellTarget>,
    /// Felling direction (unit, horizontal).
    fall: Vec3,
    /// The trunk's radius at the felling cut, voxels (measured).
    radius_cells: i32,
    back_cut_tick: Option<u64>,
    logs_cut: bool,
    /// Boulders not yet handed to the renderer, and all the boulders set.
    boulders: Vec<PhysicalProxy>,
    planned: Vec<PhysicalProxy>,
}

/// The topmost solid voxel row of a column at or below `from_y`.
fn ground_row(world: &VoxelWorld, x: i32, z: i32, from_y: i32) -> i32 {
    (world.bounds().min.0.y..=from_y)
        .rev()
        .find(|&y| !world.get(VoxelPos::new(x, y, z)).is_air())
        .unwrap_or(0)
}

/// Measures `tree` from its voxels: the radius of the trunk's cross-section at row `cut_y`
/// (the farthest tree voxel connected to the anchor column within the row, in cells, at most
/// `MAX_TRUNK_RADIUS_CELLS`) and the horizontal
/// offset of the centre of the tree's voxels above the row from the anchor and the farthest
/// horizontal reach of those voxels, metres. Walks the tree's materials 6-connected from the
/// anchor column (capped at `MEASURE_MAX_VOXELS`).
fn measure(world: &VoxelWorld, tree: &FellTarget, cut_y: i32) -> Measure {
    let voxel = |m: f32| (m / VOXEL_SIZE_M).floor() as i32;
    let (ax, az) = (voxel(tree.anchor_m.x), voxel(tree.anchor_m.z));
    let is_tree = |p: IVec3| tree.materials.contains(&world.get(VoxelPos(p)).material());
    let start = IVec3::new(ax, cut_y, az);
    if !is_tree(start) {
        return Measure {
            radius_cells: voxel(tree.trunk_radius_m).max(1),
            lean_m: Vec3::ZERO,
            reach_m: tree.trunk_radius_m,
        };
    }
    // The cross-section: the tree voxels of the row connected to the start within the row.
    let mut radius_sq = 0;
    let mut row = std::collections::BTreeSet::from([(start.x, start.z)]);
    let mut todo = vec![start];
    while let Some(p) = todo.pop() {
        let d = p - start;
        radius_sq = radius_sq.max(d.x * d.x + d.z * d.z);
        for step in [IVec3::X, IVec3::NEG_X, IVec3::Z, IVec3::NEG_Z] {
            let q = p + step;
            let e = q - start;
            if e.x.abs().max(e.z.abs()) <= MAX_TRUNK_RADIUS_CELLS
                && is_tree(q)
                && row.insert((q.x, q.z))
            {
                todo.push(q);
            }
        }
    }
    // The tree above the row.
    let mut seen = std::collections::BTreeSet::from([start.to_array()]);
    let mut todo = vec![start];
    let (mut reach_sq, mut sum, mut n) = (0, IVec3::ZERO.as_dvec3(), 0u64);
    while let Some(p) = todo.pop() {
        let d = p - start;
        reach_sq = reach_sq.max(d.x * d.x + d.z * d.z);
        sum += d.as_dvec3();
        n += 1;
        for step in [
            IVec3::X,
            IVec3::NEG_X,
            IVec3::Y,
            IVec3::NEG_Y,
            IVec3::Z,
            IVec3::NEG_Z,
        ] {
            let q = p + step;
            if q.y >= cut_y
                && seen.len() < MEASURE_MAX_VOXELS
                && is_tree(q)
                && seen.insert(q.to_array())
            {
                todo.push(q);
            }
        }
    }
    let centre = sum / n.max(1) as f64;
    let lean_m = Vec3::new(centre.x as f32, 0.0, centre.z as f32) * VOXEL_SIZE_M;
    Measure {
        radius_cells: ((radius_sq as f32).sqrt().ceil() as i32).max(1),
        lean_m,
        reach_m: (reach_sq as f32).sqrt() * VOXEL_SIZE_M,
    }
}

/// What [`measure`] finds out about a tree.
#[derive(Clone, Copy, Debug)]
struct Measure {
    radius_cells: i32,
    lean_m: Vec3,
    reach_m: f32,
}

/// The felling plan of `tree`: the measure, the fall axis and its score (higher is clearer).
/// An axis scores a point per half metre of the trunk's length that lands on ground inside the
/// Lab near the stump's height, and loses `BLOCK_COST` per solid voxel found in the quarter
/// disc the tree sweeps as it falls (sampled on three parallel planes) beyond its own crown.
/// A severed trunk falls the way its crown leans: with a lean above `LEAN_MIN_M`, only the
/// axes it leans towards by more than that are taken. A wide crown snags on its neighbours'
/// wood and hangs the tree up whatever the axis (a reach far beyond the trunk means its leaves
/// touch theirs), so the plan loses a point per `CROWN_COST_M` of crown reach.
fn plan_fall(world: &VoxelWorld, tree: &FellTarget) -> (Measure, Vec3, i32) {
    let ay = (tree.anchor_m.y / VOXEL_SIZE_M) as i32;
    let m = measure(world, tree, ay + (CUT_HEIGHT_M / VOXEL_SIZE_M) as i32);
    let bounds = world.bounds();
    let cell = |p: Vec3| (p / VOXEL_SIZE_M).floor().as_ivec3();
    let inside = |c: IVec3| {
        (bounds.min.0.x..bounds.max.0.x).contains(&c.x)
            && (bounds.min.0.z..bounds.max.0.z).contains(&c.z)
    };
    let h = tree.height_m;
    let score = |dir: Vec3| -> i32 {
        let side = Vec3::new(-dir.z, 0.0, dir.x);
        let mut score = 0;
        let mut d = 1.0f32;
        while d <= h + 2.0 {
            let c = cell(tree.anchor_m + dir * d);
            let ground = ground_row(world, c.x, c.z, ay + 40);
            if inside(c) && (ground - ay).abs() <= 40 {
                score += 1;
            }
            if d > m.reach_m {
                let top = (h * h - d * d).max(0.0).sqrt();
                let mut y = (ground + 5 - ay) as f32 * VOXEL_SIZE_M;
                while y <= top {
                    for w in [-1.5f32, 0.0, 1.5] {
                        let p = cell(tree.anchor_m + dir * d + side * w + Vec3::Y * y);
                        if !world.get(VoxelPos(p)).is_air() {
                            score -= BLOCK_COST;
                        }
                    }
                    y += 0.5;
                }
            }
            d += 0.5;
        }
        score
    };
    let scored: Vec<(i32, Vec3)> = [Vec3::X, Vec3::Z, Vec3::NEG_X, Vec3::NEG_Z]
        .into_iter()
        .map(|d| (score(d), d))
        .collect();
    // A tree cut through sits on its back cut unless its centre of mass is ahead of the
    // hinge: with a clear lean, only the axes the crown leans towards can fall.
    let (score, fall) = scored
        .iter()
        .copied()
        .filter(|(_, d)| m.lean_m.length() <= LEAN_MIN_M || d.dot(m.lean_m) > LEAN_MIN_M)
        .reduce(|a, b| if b.0 > a.0 { b } else { a })
        .unwrap_or((i32::MIN / 2, Vec3::X));
    let score = score - (m.reach_m / CROWN_COST_M) as i32;
    tracing::info!(
        tree = tree.key,
        ?m,
        ?scored,
        ?fall,
        score,
        "fell_demo: planned"
    );
    (m, fall, score)
}

impl FellDemo {
    /// The demo if `--set fell_demo=N` was given.
    pub fn from_overrides(overrides: &[(String, f32)]) -> Option<Self> {
        overrides
            .iter()
            .rev()
            .find(|(k, _)| k == FELL_DEMO_KEY)
            .map(|(_, v)| Self {
                shot_frames: v.max(0.0) as u32,
                frames_ready: 0,
                tree: None,
                fall: Vec3::X,
                radius_cells: 0,
                back_cut_tick: None,
                logs_cut: false,
                boulders: Vec::new(),
                planned: Vec::new(),
            })
    }

    /// Whether the frame of the screenshot has come.
    pub fn shot_ready(&self) -> bool {
        self.frames_ready >= self.shot_frames
    }

    /// The boulders to hand to the renderer once they are stamped (taken once).
    pub fn take_boulders(&mut self) -> Option<Vec<PhysicalProxy>> {
        (!self.boulders.is_empty()).then(|| std::mem::take(&mut self.boulders))
    }

    /// Advances the demo by one frame. `targets` are the Lab's standing trees, `tree_body`
    /// gives the tree drawn on a body, `structural` the bodies, `tick` is the simulation tick.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        world: &mut VoxelWorld,
        registry: &MaterialRegistry,
        sim: &mut Events<'_>,
        targets: &[FellTarget],
        tree_body: &dyn Fn(u32) -> Option<TreeBody>,
        structural: &StructuralView,
        tick: u64,
        camera: &mut FlyCamera,
    ) {
        self.frames_ready += 1;
        if self.frames_ready == SETUP_FRAME {
            self.setup(world, registry, sim, targets, camera);
        }
        let Some(tree) = self.tree else {
            return;
        };
        let voxel = |m: f32| (m / VOXEL_SIZE_M).floor() as i32;
        let (ax, ay, az) = (
            voxel(tree.anchor_m.x),
            voxel(tree.anchor_m.y),
            voxel(tree.anchor_m.z),
        );
        let r = self.radius_cells + 2;
        let cut_y = ay + voxel(CUT_HEIGHT_M);
        // Felling cuts along the fall direction `f` (an axis): an open-face notch (a wedge
        // whose height grows by `NOTCH_SLOPE` rows per cell towards the front) takes the front
        // two thirds of the trunk, so the tree can tip far before the notch closes; the back
        // cut takes the rest in one row above the notch's floor.
        let f = IVec3::new(self.fall.x.round() as i32, 0, self.fall.z.round() as i32);
        let along = |x: i32, z: i32| (x - ax) * f.x + (z - az) * f.z;
        let hinge = -(r / 3).max(1);
        let notch_top = |a: i32| cut_y + 2 + ((a - hinge) as f32 * NOTCH_SLOPE).ceil() as i32;
        let mut cut = |world: &mut VoxelWorld, front: bool| {
            let rows = if front {
                cut_y..notch_top(r) + 1
            } else {
                cut_y + 1..cut_y + 2
            };
            let (lo, hi) = (
                IVec3::new(ax - r, rows.start, az - r),
                IVec3::new(ax + r + 1, rows.end, az + r + 1),
            );
            for y in rows {
                for z in az - r..=az + r {
                    for x in ax - r..=ax + r {
                        let a = along(x, z);
                        if front != (a >= hinge) || (front && y >= notch_top(a)) {
                            continue;
                        }
                        let p = VoxelPos::new(x, y, z);
                        if tree.materials.contains(&world.get(p).material()) {
                            world.set(p, Voxel::AIR);
                        }
                    }
                }
            }
            sim.emit(SimEvent::VoxelsRemoved {
                region: VoxelBox::new(VoxelPos(lo), VoxelPos(hi)),
            });
        };
        if self.frames_ready == NOTCH_FRAME {
            cut(world, true);
            tracing::info!(tree = tree.key, "fell_demo: notch cut");
        }
        if self.frames_ready == BACK_CUT_FRAME {
            cut(world, false);
            self.back_cut_tick = Some(tick);
            tracing::info!(tree = tree.key, "fell_demo: back cut");
        }
        if !self.logs_cut
            && self
                .back_cut_tick
                .is_some_and(|t| tick >= t + CUT_AFTER_TICKS)
        {
            self.logs_cut = true;
            self.cut_logs(sim, tree_body, structural);
            self.dig_boulder(world, sim);
        }
    }

    fn setup(
        &mut self,
        world: &mut VoxelWorld,
        registry: &MaterialRegistry,
        sim: &mut Events<'_>,
        targets: &[FellTarget],
        camera: &mut FlyCamera,
    ) {
        // The showcase tree with the clearest fall.
        let Some((tree, (m, fall, _))) = targets
            .iter()
            .map(|t| (*t, plan_fall(world, t)))
            .reduce(|a, b| if b.1.2 > a.1.2 { b } else { a })
        else {
            tracing::warn!("fell_demo: no tree in the Lab");
            return;
        };
        self.radius_cells = m.radius_cells;
        self.fall = fall;
        let bounds = world.bounds();
        self.tree = Some(tree);
        // Camera: beside the felling line, looking down at the logs near the stump with the
        // crown beyond. Of a few eyes inside the Lab (either side, nearer or higher), the one
        // with the fewest solid voxels on its line of sight and around it (neighbours' crowns)
        // is taken.
        let inside = |p: Vec3| {
            let c = (p / VOXEL_SIZE_M).floor().as_ivec3();
            (bounds.min.0.x..bounds.max.0.x).contains(&c.x)
                && (bounds.min.0.z..bounds.max.0.z).contains(&c.z)
        };
        let focus = tree.anchor_m + self.fall * (tree.height_m * 0.3) + Vec3::Y * 0.6;
        let reach = (tree.height_m * 0.55).max(7.0);
        let eye_at = |side: Vec3, near: f32, up: f32| {
            focus + side * reach * near - self.fall * (tree.height_m * 0.2) + Vec3::Y * up
        };
        let solid = |p: Vec3| {
            !world
                .get(VoxelPos((p / VOXEL_SIZE_M).floor().as_ivec3()))
                .is_air()
        };
        let clutter = |eye: Vec3| {
            let to = focus - eye;
            let n = (to.length() / 0.25) as i32;
            let sight = (0..n.saturating_sub(8))
                .filter(|&i| solid(eye + to * (i as f32 / n as f32)))
                .count();
            // Leaves drawn around the eye (the meshes reach a little beyond the voxels).
            let around = (-2..=2)
                .flat_map(|x| (-2..=2).flat_map(move |y| (-2..=2).map(move |z| (x, y, z))))
                .filter(|&(x, y, z)| solid(eye + Vec3::new(x as f32, y as f32, z as f32) * 0.75))
                .count();
            sight + around
        };
        let base_side = Vec3::new(-self.fall.z, 0.0, self.fall.x);
        let mut views = Vec::new();
        for side in [base_side, -base_side] {
            for near in [1.0f32, 0.8, 0.6] {
                for up in [4.0f32, 6.0] {
                    let eye = eye_at(side, near, up);
                    if inside(eye) {
                        // Ties go to the eye farthest from the other trees (taller than
                        // the eye's clearance; their drawn
                        // leaves reach beyond their voxels) up to `EYE_CLEAR_M`, then to the
                        // first candidate.
                        let clear_m = targets
                            .iter()
                            .filter(|t| t.key != tree.key && t.height_m > EYE_CLEAR_M)
                            .map(|t| (t.anchor_m - eye).with_y(0.0).length())
                            .fold(f32::MAX, f32::min);
                        let cost =
                            clutter(eye) as i64 * 1000 - (clear_m.min(EYE_CLEAR_M) * 10.0) as i64;
                        views.push((cost, side, eye));
                    }
                }
            }
        }
        let (_, side, eye) = views
            .into_iter()
            .reduce(|a, b| if b.0 < a.0 { b } else { a })
            .unwrap_or((0, base_side, eye_at(base_side, 1.0, 4.0)));
        let d = (focus - eye).normalize();
        camera.position_m = eye.as_dvec3();
        camera.yaw = d.x.atan2(d.z);
        camera.pitch = d.y.asin();
        tracing::info!(
            ?eye,
            ?focus,
            anchor = ?tree.anchor_m,
            height_m = tree.height_m,
            "fell_demo: camera"
        );
        // Boulders of the scatter data's physical material beside the landing line.
        let material = ScatterRegistry::load_bundled()
            .ok()
            .and_then(|s| s.resolve(registry).ok())
            .and_then(|rules| rules.iter().find_map(|r| r.physical_material));
        let Some(material) = material else {
            tracing::warn!("fell_demo: no physical scatter rule");
            return;
        };
        let spots = [
            (self.fall * 2.5 + side * 2.6, 1.1, 0u8, 0.4f32),
            (self.fall * 5.5 - side * 2.4, 0.8, 1, 1.9),
            (self.fall * 1.0 + side * 4.2, 0.7, 2, 3.1),
        ];
        for (k, (off, scale, variant, yaw)) in spots.into_iter().enumerate() {
            let at = tree.anchor_m + off;
            let (x, z) = (
                (at.x / VOXEL_SIZE_M).floor() as i32,
                (at.z / VOXEL_SIZE_M).floor() as i32,
            );
            let from = (at.y / VOXEL_SIZE_M) as i32 + 40;
            let ground_j = ground_row(world, x, z, from);
            let rock = cw_data::FacetedRock::variant(usize::from(variant));
            let stamp = PropStamp {
                shape: StampShape::FacetedRock,
                variant,
                pos_m: [
                    (x as f32 + 0.5) * VOXEL_SIZE_M,
                    (ground_j + 1) as f32 * VOXEL_SIZE_M - 0.15 * scale * rock.squash().y,
                    (z as f32 + 0.5) * VOXEL_SIZE_M,
                ],
                rot: Quat::from_rotation_y(yaw).to_array(),
                scale,
            };
            let cells = stamp.cells();
            for &c in &cells {
                let p = VoxelPos(c);
                if c.y > ground_j || world.get(p).is_air() {
                    world.set(p, Voxel::from_material(material));
                }
            }
            if let (Some(lo), Some(hi)) = (
                cells.iter().copied().reduce(IVec3::min),
                cells.iter().copied().reduce(IVec3::max),
            ) {
                sim.emit(SimEvent::VoxelsAdded {
                    region: VoxelBox::new(VoxelPos(lo), VoxelPos(hi + IVec3::ONE)),
                });
            }
            self.boulders.push(PhysicalProxy {
                key: 0xB0_0000 + k as u64,
                stamp,
                material,
                ground_j,
            });
        }
        self.planned = self.boulders.clone();
        tracing::info!(tree = tree.key, fall = ?self.fall, "fell_demo: set up");
    }

    /// Two cross cuts across the felled tree, `LOG_LENGTHS_M` apart along its axis from the
    /// felling cut (body-local: the tree's model frame from its base). Each cut is a slab of
    /// small strokes on a grid of step `STROKE_STEP_M` (spheres of radius above step / sqrt 2
    /// cover the plane) at every grid point next to a voxel of the body in that plane, so every
    /// stem, limb and twig crossing it parts (a low crown would otherwise hold the logs
    /// together) with little wood lost.
    fn cut_logs(
        &self,
        sim: &mut Events<'_>,
        tree_body: &dyn Fn(u32) -> Option<TreeBody>,
        structural: &StructuralView,
    ) {
        let mut views = Vec::new();
        structural.body_views(1.0, &mut views);
        let Some((view, t)) = views.iter().find_map(|v| {
            tree_body(v.id)
                .filter(|t| t.keep_m[0] > 0.0)
                .map(|t| (v, t))
        }) else {
            tracing::warn!("fell_demo: no felled tree body to cut");
            return;
        };
        let pivot = view.grid.pivot_cells();
        let mut strokes = std::collections::BTreeSet::new();
        let mut y = t.keep_m[0];
        for len in LOG_LENGTHS_M {
            y += len;
            let plane = t.base_m.y + y;
            for v in view.voxels.iter() {
                let p = (v.cell.as_vec3() + Vec3::splat(0.5) - pivot) * VOXEL_SIZE_M;
                // Both layers next to the plane (it may lie on their boundary): a stroke
                // covers the cells within half a voxel above and below its centre.
                if (p.y - plane).abs() >= VOXEL_SIZE_M {
                    continue;
                }
                let g = |a: f32, b: f32| ((a - b) / STROKE_STEP_M).round() as i32;
                strokes.insert((g(p.x, t.base_m.x), (y * 1000.0) as i32, g(p.z, t.base_m.z)));
            }
        }
        for &(i, y_mm, k) in &strokes {
            let c = t.base_m
                + Vec3::new(
                    i as f32 * STROKE_STEP_M,
                    y_mm as f32 * 0.001,
                    k as f32 * STROKE_STEP_M,
                );
            sim.emit(SimEvent::DigBody {
                body: view.id,
                x_mm: (c.x * 1000.0).round() as i32,
                y_mm: (c.y * 1000.0).round() as i32,
                z_mm: (c.z * 1000.0).round() as i32,
                radius_mm: (STROKE_RADIUS_M * 1000.0) as u32,
                request: 0,
            });
        }
        tracing::info!(
            body = view.id,
            strokes = strokes.len(),
            "fell_demo: log cut in three"
        );
    }

    /// Digs away the half of the first boulder facing the felling line.
    fn dig_boulder(&self, world: &mut VoxelWorld, sim: &mut Events<'_>) {
        let Some(b) = self.planned.first().copied() else {
            return;
        };
        let centre = Vec3::from(b.stamp.pos_m);
        let side = Vec3::new(-self.fall.z, 0.0, self.fall.x);
        let mut lo = IVec3::MAX;
        let mut hi = IVec3::MIN;
        for c in b.stamp.cells() {
            let p = (c.as_vec3() + Vec3::splat(0.5)) * VOXEL_SIZE_M;
            if c.y > b.ground_j && (p - centre).dot(side) < 0.0 {
                world.set(VoxelPos(c), Voxel::AIR);
                lo = lo.min(c);
                hi = hi.max(c);
            }
        }
        if lo.cmple(hi).all() {
            sim.emit(SimEvent::VoxelsRemoved {
                region: VoxelBox::new(VoxelPos(lo), VoxelPos(hi + IVec3::ONE)),
            });
        }
        tracing::info!("fell_demo: half a boulder dug away");
    }
}
