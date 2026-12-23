//! Which proxy draws each rigid body (Round-5 Stage 3, ADR 0009): the `ProxyResolver`.
//!
//! The structural subsystem knows nothing of trees; it reports that a cluster of voxels became
//! a body (`StructuralReport::Detached`, with the world cells it came from), that a dig split a
//! body, and that a body went back into the grid or was taken. The resolver matches those
//! reports against the standing trees the renderer draws:
//!
//! - A detached body whose source cells contain a standing tree's trunk column above its base,
//!   and whose voxels are at least [`TREE_SHARE`] the tree's materials, is that tree felled. It
//!   is drawn as `BodyAppearance::Tree` (species mesh, clip span `[cut, height]`) and kept as an
//!   object (`SimEvent::KeepBody`). The standing tree is hidden and its stump drawn (span
//!   `[0, cut]`).
//! - A split tree body hands the tree to each piece that still holds the trunk (shift-corrected
//!   base, span narrowed to the piece's voxels). Pieces without trunk (branches) are drawn from
//!   their voxels.
//! - Every other body is drawn from its voxels (`BodyAppearance::Voxels`, keyed by the voxel
//!   signature).

use crate::smooth_trees::FellTarget;
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::glam::{DVec3, Quat, Vec3};
use cw_render_smooth::{BodyAppearance, BodyCell, BodyInstance, MaterialTable, TreeBody};
use cw_sim::SimEvent;
use cw_sim_structural::{BodyView, ReportQueue, StructuralReport, StructuralView};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Share of a body's voxels that must be the tree's materials for it to draw as the tree.
pub const TREE_SHARE: f32 = 0.9;
/// Pieces of a tree body smaller than this draw as voxels (chips, not slices of the tree).
const MIN_TREE_PIECE_VOXELS: usize = 64;
/// Ids of the stump instances (never used by bodies, which count up from 0).
const STUMP_ID_BASE: u32 = 0xF000_0000;
/// Horizontal reach beyond the trunk radius within which a piece still holds the trunk, metres.
const TRUNK_SLACK_M: f32 = 0.15;

/// A body drawn as a tree, and what it needs to split further.
#[derive(Clone, Copy, Debug)]
struct TreeState {
    body: TreeBody,
    tree: FellTarget,
}

/// Resolves the appearance of every body and keeps the felled trees' stumps.
pub struct ProxyResolver {
    reports: ReportQueue,
    standing: Vec<FellTarget>,
    trees: BTreeMap<u32, TreeState>,
    stumps: BTreeMap<u64, TreeBody>,
    stump_anchor: BTreeMap<u64, DVec3>,
    felled: BTreeSet<u64>,
    revision: u64,
    prev: BTreeMap<u32, (DVec3, Quat)>,
    cells: BTreeMap<u64, Arc<[BodyCell]>>,
    views: Vec<BodyView>,
}

/// Whether a body holds the trunk of `tree` given its voxels in body-local metres relative to
/// the tree base `base_m`: some voxel of the tree's materials lies within the trunk radius
/// (plus slack) of the vertical axis. Returns the span of model heights of the tree voxels.
fn trunk_span(view: &BodyView, tree: &FellTarget, base_m: Vec3) -> Option<(f32, f32, f32)> {
    let pivot = view.grid.pivot_cells();
    let mut span = (f32::MAX, f32::MIN);
    let (mut own, mut total, mut on_axis) = (0usize, 0usize, false);
    let reach = tree.trunk_radius_m + TRUNK_SLACK_M;
    for v in view.voxels.iter() {
        total += 1;
        if !tree.materials.contains(&v.voxel.material()) {
            continue;
        }
        own += 1;
        let p = (v.cell.as_vec3() + Vec3::splat(0.5) - pivot) * VOXEL_SIZE_M - base_m;
        span = (span.0.min(p.y), span.1.max(p.y));
        on_axis |= Vec3::new(p.x, 0.0, p.z).length() <= reach;
    }
    let share = own as f32 / total.max(1) as f32;
    (on_axis && own > 0).then_some((span.0, span.1, share))
}

impl ProxyResolver {
    /// A resolver that reads its own queue of the structural reports.
    pub fn new(view: &StructuralView) -> Self {
        Self {
            reports: view.subscribe_reports(),
            standing: Vec::new(),
            trees: BTreeMap::new(),
            stumps: BTreeMap::new(),
            stump_anchor: BTreeMap::new(),
            felled: BTreeSet::new(),
            revision: 0,
            prev: BTreeMap::new(),
            cells: BTreeMap::new(),
            views: Vec::new(),
        }
    }

    /// Replaces the standing trees a detached body may be (the renderer's tree list).
    pub fn set_standing(&mut self, trees: Vec<FellTarget>) {
        self.standing = trees;
    }

    /// Keys of the felled trees (hide them from the standing trees).
    pub fn felled(&self) -> &BTreeSet<u64> {
        &self.felled
    }

    /// Bumped when [`Self::felled`] changes.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// The tree drawn on a body, if it is one.
    pub fn tree_body(&self, body: u32) -> Option<TreeBody> {
        self.trees.get(&body).map(|t| t.body)
    }

    /// The standing tree a detached body came from, if any.
    fn tree_for(&self, source: &cw_sim::VoxelBox) -> Option<FellTarget> {
        let voxel = |m: f32| (m / VOXEL_SIZE_M).floor() as i32;
        self.standing
            .iter()
            .filter(|t| !self.felled.contains(&t.key))
            .filter(|t| {
                let (ax, ay, az) = (
                    voxel(t.anchor_m.x),
                    voxel(t.anchor_m.y),
                    voxel(t.anchor_m.z),
                );
                (source.min.0.x..source.max.0.x).contains(&ax)
                    && (source.min.0.z..source.max.0.z).contains(&az)
                    && source.min.0.y >= ay - 1
                    && source.min.0.y < ay + voxel(t.height_m)
            })
            .min_by(|a, b| {
                let c = (source.min.0 + source.max.0).as_vec3() * 0.5 * VOXEL_SIZE_M;
                let d = |t: &FellTarget| (t.anchor_m - c).with_y(0.0).length_squared();
                d(a).total_cmp(&d(b)).then(a.key.cmp(&b.key))
            })
            .copied()
    }

    /// Takes the reports and the bodies of this frame and returns the instances to draw (the
    /// stumps included) and the events to emit (`KeepBody` for new tree bodies).
    pub fn update(
        &mut self,
        view: &StructuralView,
        table: &MaterialTable,
        alpha: f32,
    ) -> (Vec<BodyInstance>, Vec<SimEvent>) {
        let mut events = Vec::new();
        // Reports first: the views read after them are at least as new, so every body a
        // report names is in them.
        let reports = self.reports.take();
        view.body_views(1.0, &mut self.views);
        for r in reports {
            match r {
                StructuralReport::Detached {
                    body, source_cells, ..
                } => {
                    let Some(tree) = self.tree_for(&source_cells) else {
                        continue;
                    };
                    let Some(v) = self.views.iter().find(|v| v.id == body) else {
                        continue;
                    };
                    // At the detach the body is unrotated: body-local metres are world metres
                    // minus the pivot, which sits at `source min + pivot cells`.
                    let pivot_m =
                        (source_cells.min.0.as_vec3() + v.grid.pivot_cells()) * VOXEL_SIZE_M;
                    let base_m = tree.anchor_m - pivot_m;
                    let Some((_, top, share)) = trunk_span(v, &tree, base_m) else {
                        continue;
                    };
                    if share < TREE_SHARE {
                        tracing::debug!(body, share, "a detached tree body is mostly not tree");
                        continue;
                    }
                    let cut_m =
                        (source_cells.min.0.y as f32 * VOXEL_SIZE_M - tree.anchor_m.y).max(0.0);
                    let body_tree = tree.body(table, base_m, [cut_m, top.max(tree.height_m)]);
                    self.trees.insert(
                        body,
                        TreeState {
                            body: body_tree,
                            tree,
                        },
                    );
                    self.stumps
                        .insert(tree.key, tree.body(table, Vec3::ZERO, [0.0, cut_m]));
                    self.stump_anchor.insert(tree.key, tree.anchor_m.as_dvec3());
                    self.felled.insert(tree.key);
                    self.revision += 1;
                    events.push(SimEvent::KeepBody { body });
                    tracing::info!(body, tree = tree.key, cut_m, "a tree was felled");
                }
                StructuralReport::Split { parent, pieces } => {
                    let Some(state) = self.trees.remove(&parent) else {
                        continue;
                    };
                    for (piece, shift) in pieces {
                        let base_m = state.body.base_m - shift;
                        let Some(v) = self.views.iter().find(|v| v.id == piece) else {
                            // Split again (or gone) before this frame: the later report
                            // narrows it from the same state.
                            self.trees.insert(
                                piece,
                                TreeState {
                                    body: TreeBody {
                                        base_m,
                                        ..state.body
                                    },
                                    tree: state.tree,
                                },
                            );
                            continue;
                        };
                        if v.voxels.len() < MIN_TREE_PIECE_VOXELS {
                            continue;
                        }
                        let Some((lo, hi, share)) = trunk_span(v, &state.tree, base_m) else {
                            continue;
                        };
                        if share < TREE_SHARE {
                            continue;
                        }
                        let half = 0.5 * VOXEL_SIZE_M;
                        let keep = [
                            (lo - half).max(state.body.keep_m[0]),
                            (hi + half).min(state.body.keep_m[1]),
                        ];
                        if keep[1] <= keep[0] {
                            continue;
                        }
                        self.trees.insert(
                            piece,
                            TreeState {
                                body: TreeBody {
                                    base_m,
                                    keep_m: keep,
                                    ..state.body
                                },
                                tree: state.tree,
                            },
                        );
                    }
                }
                StructuralReport::Returned { body } => {
                    self.trees.remove(&body);
                }
                StructuralReport::Taken {
                    body,
                    voxels: Some(_),
                    ..
                } => {
                    self.trees.remove(&body);
                }
                _ => {}
            }
        }
        // Bodies that are gone (re-voxelised before their report came) drop out.
        let alive: BTreeSet<u32> = self.views.iter().map(|v| v.id).collect();
        self.trees.retain(|id, _| alive.contains(id));
        self.prev.retain(|id, _| alive.contains(id));

        view.body_views(alpha, &mut self.views);
        let mut out = Vec::with_capacity(self.views.len() + self.stumps.len());
        let mut used = BTreeSet::new();
        for v in &self.views {
            let pos = v.pose.translation_m;
            let rot = v.pose.rotation;
            let (prev_pos, prev_rot) = self.prev.get(&v.id).copied().unwrap_or((pos, rot));
            self.prev.insert(v.id, (pos, rot));
            let appearance = match self.trees.get(&v.id) {
                Some(t) => BodyAppearance::Tree(t.body),
                None => {
                    used.insert(v.voxel_signature);
                    let cells = self
                        .cells
                        .entry(v.voxel_signature)
                        .or_insert_with(|| {
                            v.voxels
                                .iter()
                                .map(|b| BodyCell {
                                    cell: b.cell.to_array(),
                                    voxel: b.voxel,
                                })
                                .collect()
                        })
                        .clone();
                    BodyAppearance::Voxels {
                        signature: v.voxel_signature,
                        pivot_cells: v.grid.pivot_cells(),
                        cells,
                    }
                }
            };
            out.push(BodyInstance {
                id: v.id,
                pos_m: pos,
                rot,
                prev_pos_m: prev_pos,
                prev_rot,
                appearance,
            });
        }
        self.cells.retain(|sig, _| used.contains(sig));
        for (i, (key, stump)) in self.stumps.iter().enumerate() {
            let Some(&anchor) = self.stump_anchor.get(key) else {
                continue;
            };
            out.push(BodyInstance {
                id: STUMP_ID_BASE + i as u32,
                pos_m: anchor,
                rot: Quat::IDENTITY,
                prev_pos_m: anchor,
                prev_rot: Quat::IDENTITY,
                appearance: BodyAppearance::Tree(*stump),
            });
        }
        (out, events)
    }
}

/// Radius around the camera within which physical props are handed to the renderer, metres
/// (beyond the scatter's cull distance a proxy is not drawn anyway).
pub const PHYSICAL_PROP_RADIUS_M: f64 = 160.0;

/// The physical props of the plan in the chunk columns within [`PHYSICAL_PROP_RADIUS_M`] of
/// `camera_m`, as the renderer's proxies.
pub fn physical_props_near(
    source: &cw_worldgen::PlanChunkSource,
    camera_m: DVec3,
) -> Vec<cw_render_smooth::PhysicalProxy> {
    let chunk_m = f64::from(cw_core::consts::CHUNK_SIZE as f32 * VOXEL_SIZE_M);
    let r = (PHYSICAL_PROP_RADIUS_M / chunk_m).ceil() as i32;
    let (cx, cz) = (
        (camera_m.x / chunk_m).floor() as i32,
        (camera_m.z / chunk_m).floor() as i32,
    );
    let mut out = Vec::new();
    for z in cz - r..=cz + r {
        for x in cx - r..=cx + r {
            let (dx, dz) = (f64::from(x - cx), f64::from(z - cz));
            if (dx * dx + dz * dz).sqrt() > f64::from(r) + 1.0 {
                continue;
            }
            out.extend(source.props_in_chunk(x, z).into_iter().map(|p| {
                cw_render_smooth::PhysicalProxy {
                    key: (u64::from(p.seed) << 32)
                        ^ u64::from(p.stamp.pos_m[0].to_bits())
                        ^ u64::from(p.stamp.pos_m[2].to_bits()).rotate_left(16),
                    stamp: p.stamp,
                    material: p.material,
                    ground_j: p.ground_j,
                }
            }));
        }
    }
    out
}

impl FellTarget {
    /// The tree drawn on a body: base in body-local metres, span of its height kept.
    fn body(&self, table: &MaterialTable, base_m: Vec3, keep_m: [f32; 2]) -> TreeBody {
        TreeBody {
            species_index: self.species_index,
            seed: self.seed,
            height_m: self.height_m,
            yaw: self.yaw,
            base_m,
            keep_m,
            trunk_color: self.trunk_color,
            foliage_color: self.foliage_color,
            wood_color: table.entry(self.materials[0].index()).color,
        }
    }
}

/// The voxel column of a point, for tests.
#[cfg(test)]
fn column(p: Vec3) -> cw_core::glam::IVec3 {
    (p / VOXEL_SIZE_M).floor().as_ivec3()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::coords::VoxelPos;
    use cw_core::glam::IVec3;
    use cw_data::MaterialRegistry;
    use cw_sim::{Sim, VoxelBox};
    use cw_sim_structural::{Structural, StructuralConfig};
    use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};

    /// Loam ground and an oak post with a crown, felled by a notch and a back cut; then the log
    /// is cut in two.
    #[test]
    fn a_felled_tree_draws_as_its_species_and_its_logs_narrow_the_span() {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let table = MaterialTable::from_registry(&reg);
        let wood = reg.id_of("oak_wood").expect("oak");
        let leaves = reg.id_of("foliage").expect("foliage");
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(-64, 0, -64),
            VoxelPos::new(64, 160, 64),
        ));
        world.fill_box(
            VoxelPos::new(-60, 0, -60),
            VoxelPos::new(60, 30, 60),
            Voxel::from_material(reg.id_of("loam").expect("loam")),
        );
        for y in 26..100 {
            for z in -2..=2 {
                for x in -2..=2 {
                    if x * x + z * z <= 4 {
                        world.set(VoxelPos::new(x, y, z), Voxel::from_material(wood));
                    }
                }
            }
        }
        for y in 85..100 {
            for z in -6..=6 {
                for x in -3..=9 {
                    if world.get(VoxelPos::new(x, y, z)).is_air() {
                        world.set(VoxelPos::new(x, y, z), Voxel::from_material(leaves));
                    }
                }
            }
        }
        let (structural, view) = Structural::with_config(StructuralConfig::default());
        let mut sim = Sim::new(3);
        sim.add_subsystem(Box::new(structural), 1);
        let mut resolver = ProxyResolver::new(&view);
        let anchor = Vec3::new(0.05, 3.0, 0.05);
        assert_eq!(column(anchor), IVec3::new(0, 30, 0));
        resolver.set_standing(vec![FellTarget {
            key: 42,
            anchor_m: anchor,
            height_m: 7.0,
            yaw: 0.3,
            trunk_radius_m: 0.25,
            materials: [wood, leaves],
            species_index: 0,
            seed: 9,
            trunk_color: [0.3; 3],
            foliage_color: [0.2; 3],
        }]);
        let cut = |w: &mut VoxelWorld, sim: &mut Sim, lo: IVec3, hi: IVec3| {
            w.fill_box(VoxelPos(lo), VoxelPos(hi), Voxel::AIR);
            sim.emit(SimEvent::VoxelsRemoved {
                region: VoxelBox::new(VoxelPos(lo), VoxelPos(hi)),
            });
        };
        cut(
            &mut world,
            &mut sim,
            IVec3::new(-1, 34, -3),
            IVec3::new(3, 36, 3),
        );
        sim.tick(&mut world, &reg);
        cut(
            &mut world,
            &mut sim,
            IVec3::new(-3, 35, -3),
            IVec3::new(-1, 36, 3),
        );
        sim.tick(&mut world, &reg);
        let (bodies, events) = resolver.update(&view, &table, 1.0);
        assert_eq!(
            resolver.felled().iter().copied().collect::<Vec<_>>(),
            vec![42]
        );
        let tree_body = bodies
            .iter()
            .find_map(|b| match b.appearance {
                BodyAppearance::Tree(t) if b.id < STUMP_ID_BASE => Some((b.id, t)),
                _ => None,
            })
            .expect("the felled tree");
        let (id, t) = tree_body;
        assert_eq!(events, vec![SimEvent::KeepBody { body: id }]);
        // The back cut frees everything from row 36 up: 0.6 m above the base.
        assert!(
            (t.keep_m[0] - 0.6).abs() < 1.0e-4,
            "cut 0.6 m up: {:?}",
            t.keep_m
        );
        assert!(t.keep_m[1] >= 7.0);
        // The base in body-local metres maps back onto the anchor at the detach.
        let pose = view.body_pose(id).expect("pose");
        let world_base = pose.translation_m + (pose.rotation * t.base_m).as_dvec3();
        assert!(
            (world_base - anchor.as_dvec3()).length() < 0.15,
            "{world_base:?}"
        );
        // The stump: [0, cut] at the anchor.
        let stump = bodies
            .iter()
            .find(|b| b.id >= STUMP_ID_BASE)
            .expect("stump");
        assert!(
            matches!(stump.appearance, BodyAppearance::Tree(s) if s.keep_m == [0.0, t.keep_m[0]])
        );

        // Cut the log across 3 m up the tree: two trunk pieces with spans either side.
        sim.emit(SimEvent::DigBody {
            body: id,
            x_mm: (t.base_m.x * 1000.0) as i32,
            y_mm: ((t.base_m.y + 3.0) * 1000.0) as i32,
            z_mm: (t.base_m.z * 1000.0) as i32,
            radius_mm: 300,
            request: 0,
        });
        sim.tick(&mut world, &reg);
        let (bodies, _) = resolver.update(&view, &table, 1.0);
        let mut spans: Vec<[f32; 2]> = bodies
            .iter()
            .filter(|b| b.id < STUMP_ID_BASE)
            .filter_map(|b| match b.appearance {
                BodyAppearance::Tree(t) => Some(t.keep_m),
                _ => None,
            })
            .collect();
        spans.sort_by(|a, b| a[0].total_cmp(&b[0]));
        assert_eq!(spans.len(), 2, "{spans:?}");
        assert!((spans[0][0] - 0.6).abs() < 1.0e-4);
        assert!(spans[0][1] < 3.0 && spans[1][0] > 3.0, "{spans:?}");
        assert!(spans[1][1] >= 6.9);
    }
}
