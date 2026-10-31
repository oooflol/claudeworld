//! App side of the structural subsystem (`cw_sim_structural`): registration, the debris boxes
//! handed to the renderer, the debug overlay and the scripted `collapse_demo`.

use crate::sim_host::SimHost;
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

    /// Advances the demo by one frame. `world_ready`: everything around the camera is loaded.
    pub fn update(
        &mut self,
        world: &mut VoxelWorld,
        registry: &MaterialRegistry,
        sim: &mut SimHost,
        camera_m: DVec3,
        forward: Vec3,
        world_ready: bool,
    ) {
        if !world_ready {
            return;
        }
        self.frames_ready += 1;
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

    /// Whether the frame at which the screenshot was requested has come.
    pub fn shot_ready(&self) -> bool {
        self.frames_ready >= self.shot_frames
    }
}
