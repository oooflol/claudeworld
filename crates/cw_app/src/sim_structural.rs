//! App side of the structural subsystem (`cw_sim_structural`): registration, the debris boxes
//! handed to the renderer, the debug overlay and the scripted `collapse_demo`.

use crate::sim_host::Events;
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::coords::VoxelPos;
use cw_core::glam::{DVec3, IVec3, Vec3};
use cw_data::MaterialRegistry;
use cw_render::DynamicBox;
use cw_sim::{Sim, SimEvent, VoxelBox};
use cw_sim_structural::{BodyBox, Structural, StructuralView};
use cw_voxel::{Voxel, VoxelWorld};

/// `--set` key of the scripted cliff collapse. The value is the number of frames after the world
/// is ready at which a `--screenshot` is taken (the digs happen at [`DIG_FRAME`], 60).
pub const COLLAPSE_DEMO_KEY: &str = "collapse_demo";
/// `--set` key of the scripted dig into the falling slab: the frame (after the world is ready)
/// at which a slot is cut across the largest body through the structural view.
pub const COLLAPSE_DIG_KEY: &str = "collapse_dig";
/// Radius of the spheres of the scripted slot in metres, and their spacing.
const SLOT_RADIUS_M: f32 = 0.9;
const SLOT_SPACING_M: f32 = 1.0;
/// Frames after the world is ready at which the demo digs.
const DIG_FRAME: u32 = 60;

/// Registers the structural subsystem on `sim` and returns the view the app keeps.
pub fn register(sim: &mut Sim) -> StructuralView {
    let (structural, view) = Structural::new();
    sim.add_subsystem(Box::new(structural), 1);
    view
}

/// Appends the debris boxes of all bodies, interpolated by `alpha` between the last two ticks.
pub fn append_boxes(
    view: &StructuralView,
    alpha: f32,
    scratch: &mut Vec<BodyBox>,
    out: &mut Vec<DynamicBox>,
) {
    view.boxes(alpha, scratch);
    out.extend(scratch.iter().map(|b| {
        DynamicBox::new(b.center_m, b.half_extents_m, b.rotation, b.material, b.id)
            .with_velocity(b.linear_velocity_m_s, b.angular_velocity_rad_s)
    }));
}

/// The "Structure" section of the debug window.
pub fn ui(view: &StructuralView, ui: &mut egui::Ui) {
    let s = view.stats();
    ui.label(format!(
        "Debris: {} bodies ({} asleep), {} voxels in flight; collider chunks {} ({} boxes)",
        s.bodies, s.sleeping, s.in_flight_voxels, s.collider_chunks, s.collider_boxes
    ));
    ui.label(format!(
        "  detached {} / re-voxelised {} voxels; cut {} disconnected, {} overloaded; {} hard impacts",
        s.detached_voxels_total,
        s.revoxelised_voxels_total,
        s.disconnected_clusters,
        s.overload_clusters,
        s.hard_impacts
    ));
    ui.label(format!(
        "  detection {:.2} ms, rapier {:.2} ms, structure tick {:.2} ms, pending seeds {}",
        s.detect_ms, s.physics_step_ms, s.tick_ms, s.pending_seeds
    ));
    if s.overload_clusters > 0 {
        ui.label(format!(
            "  last overload: span {:.1} m > limit {:.1} m at {:.2} m thickness",
            s.last_overload_span_m, s.last_overload_limit_m, s.last_overload_thickness_m
        ));
    }
}

/// Horizontal distance ahead of the camera of the demo's anchor point, in metres.
const DEMO_AHEAD_M: f64 = 18.0;
/// Depth of the undercut block into the slope, in voxels (3.6 m).
const DEMO_DEPTH: i32 = 36;
/// Half width of the undercut block, in voxels (5 m wide).
const DEMO_HALF_WIDTH: i32 = 25;
/// Thickness of the cutting slots, in voxels (0.8 m).
const DEMO_SLOT: i32 = 8;
/// Height of the gallery under the block, in voxels (3 m), and its top below the surface at the
/// anchor point (1.5 m).
const DEMO_GALLERY: i32 = 30;
const DEMO_GALLERY_TOP_BELOW: i32 = 15;
/// How far the gallery and the side slots reach out of the slope, in voxels (1.2 m past the
/// anchor point; beyond it the slope has fallen away).
const DEMO_OUT: i32 = 12;
/// Height of the slots above the anchor surface, in voxels (they open to the sky).
const DEMO_SKY: i32 = 100;

/// The scripted collapse: once the world has streamed in, undermines the slope ahead of the
/// camera like a player would (a gallery under a slab of the hillside and slots cutting the
/// slab free) and lets the structural subsystem do the rest.
pub struct CollapseDemo {
    shot_frames: u32,
    frames_ready: u32,
    dug: bool,
    /// Frame of the scripted body dig, if requested.
    body_dig_frame: Option<u32>,
}

/// The highest non-air voxel row of the column (voxel coordinates).
fn surface_y(world: &VoxelWorld, x: i32, z: i32) -> i32 {
    let b = world.bounds();
    (b.min.0.y..b.max.0.y)
        .rev()
        .find(|&y| !world.get(VoxelPos::new(x, y, z)).is_air())
        .unwrap_or(b.min.0.y)
}

impl CollapseDemo {
    /// The demo if `--set collapse_demo=N` was given.
    pub fn from_overrides(overrides: &[(String, f32)]) -> Option<Self> {
        overrides
            .iter()
            .rev()
            .find(|(k, _)| k == COLLAPSE_DEMO_KEY)
            .map(|(_, v)| Self {
                shot_frames: v.max(0.0) as u32,
                frames_ready: 0,
                dug: false,
                body_dig_frame: overrides
                    .iter()
                    .rev()
                    .find(|(k, _)| k == COLLAPSE_DIG_KEY)
                    .map(|(_, v)| v.max(0.0) as u32),
            })
    }

    /// The boxes to dig for an anchor column `(gx, gz)`: `(min, max)` in voxel coordinates.
    fn plan(
        world: &VoxelWorld,
        registry: &MaterialRegistry,
        gx: i32,
        gz: i32,
    ) -> Vec<(VoxelPos, VoxelPos)> {
        let gy = surface_y(world, gx, gz);
        // The downhill direction: the axis along which the surface falls most over 1 m.
        let h = |dx: i32, dz: i32| surface_y(world, gx + dx, gz + dz);
        let candidates = [
            (IVec3::X, h(10, 0)),
            (IVec3::NEG_X, h(-10, 0)),
            (IVec3::Z, h(0, 10)),
            (IVec3::NEG_Z, h(0, -10)),
        ];
        let down = candidates
            .iter()
            .min_by_key(|(_, y)| *y)
            .map_or(IVec3::X, |(d, _)| *d);
        let side = IVec3::new(down.z.abs(), 0, down.x.abs());
        let name = |dy: i32| {
            registry
                .get(world.get(VoxelPos::new(gx, gy - dy, gz)).material())
                .map_or("?", |m| m.name.as_str())
        };
        tracing::info!(gx, gy, gz, downhill = ?down, top = name(0), below_1m = name(10), below_3m = name(30), below_6m = name(60), "collapse demo anchor");
        // Local box: u along the downhill axis, w across, y up (all relative to the anchor).
        let local = |u0: i32, u1: i32, w0: i32, w1: i32, y0: i32, y1: i32| {
            let a = down * u0 + side * w0;
            let b = down * u1 + side * w1;
            let origin = IVec3::new(gx, gy, gz);
            let lo = origin + a.min(b);
            let hi = origin + a.max(b);
            (
                VoxelPos(IVec3::new(lo.x, gy + y0, lo.z)),
                VoxelPos(IVec3::new(hi.x, gy + y1, hi.z)),
            )
        };
        let top = -DEMO_GALLERY_TOP_BELOW;
        let w = DEMO_HALF_WIDTH;
        vec![
            // The gallery under the slab.
            local(-DEMO_DEPTH, DEMO_OUT, -w, w, top - DEMO_GALLERY, top),
            // The slot behind the slab, from the gallery up into the sky.
            local(
                -DEMO_DEPTH - DEMO_SLOT,
                -DEMO_DEPTH,
                -w - DEMO_SLOT,
                w + DEMO_SLOT,
                top,
                DEMO_SKY,
            ),
            // The slot in front of the slab (the slope may be gentle there).
            local(
                DEMO_OUT,
                DEMO_OUT + DEMO_SLOT,
                -w - DEMO_SLOT,
                w + DEMO_SLOT,
                top,
                DEMO_SKY,
            ),
            // The slots on both sides.
            local(-DEMO_DEPTH, DEMO_OUT, -w - DEMO_SLOT, -w, top, DEMO_SKY),
            local(-DEMO_DEPTH, DEMO_OUT, w, w + DEMO_SLOT, top, DEMO_SKY),
        ]
    }

    /// Advances the demo by one frame. `view` is the camera position and forward vector;
    /// `world_ready`: everything around the camera is loaded.
    pub fn update(
        &mut self,
        world: &mut VoxelWorld,
        registry: &MaterialRegistry,
        sim: &mut Events<'_>,
        structural: &StructuralView,
        (camera_m, forward): (DVec3, Vec3),
        world_ready: bool,
    ) {
        if !world_ready {
            return;
        }
        self.frames_ready += 1;
        if self.body_dig_frame == Some(self.frames_ready) {
            Self::dig_slot(sim, structural);
        }
        if self.frames_ready == DIG_FRAME && !self.dug {
            self.dug = true;
            let flat =
                DVec3::new(f64::from(forward.x), 0.0, f64::from(forward.z)).normalize_or(DVec3::Z);
            let at = camera_m + flat * DEMO_AHEAD_M;
            let (gx, gz) = (
                (at.x / f64::from(VOXEL_SIZE_M)).floor() as i32,
                (at.z / f64::from(VOXEL_SIZE_M)).floor() as i32,
            );
            for (min, max) in Self::plan(world, registry, gx, gz) {
                world.fill_box(min, max, Voxel::AIR);
                sim.emit(SimEvent::VoxelsRemoved {
                    region: VoxelBox::new(min, max),
                });
            }
        }
    }

    /// Cuts a slot through the middle of the largest body, perpendicular to its longest
    /// horizontal axis, with a grid of spheres over the other two axes. Like a player's clicks,
    /// it goes through the structural view and `SimEvent::DigBody`.
    fn dig_slot(sim: &mut Events<'_>, structural: &StructuralView) {
        let Some(info) = structural
            .bodies()
            .into_iter()
            .max_by_key(|b| (b.voxel_count, std::cmp::Reverse(b.body)))
        else {
            tracing::warn!("collapse_dig: no body to dig");
            return;
        };
        let d = info.dims_m;
        // Axis 0 = x, 2 = z: the slot is perpendicular to the longer one.
        let along = if d.x >= d.z { 0 } else { 2 };
        let (a, b) = if along == 0 { (1, 2) } else { (0, 1) };
        let steps = |len: f32| (len / SLOT_SPACING_M).ceil().max(1.0) as i32;
        let (na, nb) = (steps(d[a]), steps(d[b]));
        let mut count = 0;
        for i in 0..na {
            for j in 0..nb {
                let mut c = Vec3::ZERO;
                c[a] = (i as f32 + 0.5 - na as f32 * 0.5) * SLOT_SPACING_M;
                c[b] = (j as f32 + 0.5 - nb as f32 * 0.5) * SLOT_SPACING_M;
                sim.emit(SimEvent::DigBody {
                    body: info.body,
                    x_mm: (c.x * 1000.0) as i32,
                    y_mm: (c.y * 1000.0) as i32,
                    z_mm: (c.z * 1000.0) as i32,
                    radius_mm: (SLOT_RADIUS_M * 1000.0) as u32,
                    request: 0,
                });
                count += 1;
            }
        }
        tracing::info!(body = info.body, voxels = info.voxel_count, dims = ?d, digs = count, "collapse_dig: slot cut");
    }

    /// Whether the frame at which the screenshot was requested has come.
    pub fn shot_ready(&self) -> bool {
        self.frames_ready >= self.shot_frames
    }
}
