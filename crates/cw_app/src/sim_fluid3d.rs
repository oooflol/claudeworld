//! App side of the voxel water (`cw_sim_fluid3d`): registration before the hydro, the debug
//! line and the scripted `cave` demo (a tunnel dug into a river bank so that the river can
//! flood it).

use crate::sim_host::Events;
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::coords::VoxelPos;
use cw_core::glam::IVec3;
use cw_sim::CouplingPort;
use cw_sim::{SimEvent, VoxelBox};
use cw_sim_fluid3d::{Fluid3d, Fluid3dConfig, Fluid3dHandle};
use cw_sim_hydro::HydroHandle;
use cw_voxel::{Voxel, VoxelWorld};

/// `--set` key: 1 turns the voxel water off.
pub const OFF_KEY: &str = "fluid_off";
/// `--set` key: frames after the world is ready at which the scripted tunnel is dug (0 = none).
pub const CAVE_KEY: &str = "cave_at";
/// `--set` keys of the tunnel: mouth floor centre in metres.
pub const CAVE_X_KEY: &str = "cave_x";
/// See [`CAVE_X_KEY`].
pub const CAVE_Y_KEY: &str = "cave_y";
/// See [`CAVE_X_KEY`].
pub const CAVE_Z_KEY: &str = "cave_z";
/// `--set` key: direction into the bank, 0 = +x, 1 = -x, 2 = +z, 3 = -z.
pub const CAVE_DIR_KEY: &str = "cave_dir";
/// `--set` key: tunnel length in metres (default 8).
pub const CAVE_LEN_KEY: &str = "cave_len_m";
/// `--set` key: frames a `--screenshot` waits after the dig (default 0).
pub const CAVE_WAIT_KEY: &str = "cave_wait";
/// `--set` key: frames after the dig at which a storm starts (0 = none; intensity and duration
/// from the hydro's `storm_mm_h` and `storm_s`).
pub const CAVE_STORM_KEY: &str = "cave_storm_at";

/// `--set` key: tunnel width in metres (default 2.4).
pub const CAVE_W_KEY: &str = "cave_w_m";
/// `--set` key: tunnel height in metres (default 1.8).
pub const CAVE_H_KEY: &str = "cave_h_m";

/// All `--set` keys of this module (so the render settings parser skips them).
pub const KEYS: [&str; 11] = [
    OFF_KEY,
    CAVE_KEY,
    CAVE_X_KEY,
    CAVE_Y_KEY,
    CAVE_Z_KEY,
    CAVE_DIR_KEY,
    CAVE_LEN_KEY,
    CAVE_WAIT_KEY,
    CAVE_STORM_KEY,
    CAVE_W_KEY,
    CAVE_H_KEY,
];

/// Tunnel width in metres.
const CAVE_WIDTH_M: f32 = 2.4;
/// Tunnel height in metres.
const CAVE_HEIGHT_M: f32 = 1.8;

/// The box of voxels `(lo, hi)` (hi exclusive) of a tunnel whose mouth floor centre is `mouth_m`
/// (metres), running into the bank in direction `dir` (0 = +x, 1 = -x, 2 = +z, 3 = -z). It
/// starts one voxel outside the bank so that its mouth is open.
pub fn tunnel_box(
    mouth_m: (f32, f32, f32),
    dir: u8,
    len_m: f32,
    width_m: f32,
    height_m: f32,
) -> (IVec3, IVec3) {
    let to_v = |m: f32| (m / VOXEL_SIZE_M).floor() as i32;
    let (mx, my, mz) = (to_v(mouth_m.0), to_v(mouth_m.1), to_v(mouth_m.2));
    let half_w = (width_m / VOXEL_SIZE_M / 2.0) as i32;
    let h = (height_m / VOXEL_SIZE_M) as i32;
    let len = (len_m / VOXEL_SIZE_M) as i32;
    match dir % 4 {
        0 => (
            IVec3::new(mx - 1, my, mz - half_w),
            IVec3::new(mx + len, my + h, mz + half_w),
        ),
        1 => (
            IVec3::new(mx - len, my, mz - half_w),
            IVec3::new(mx + 2, my + h, mz + half_w),
        ),
        2 => (
            IVec3::new(mx - half_w, my, mz - 1),
            IVec3::new(mx + half_w, my + h, mz + len),
        ),
        _ => (
            IVec3::new(mx - half_w, my, mz - len),
            IVec3::new(mx + half_w, my + h, mz + 2),
        ),
    }
}

fn value(overrides: &[(String, f32)], key: &str) -> Option<f32> {
    overrides
        .iter()
        .rev()
        .find(|(k, _)| k == key)
        .map(|(_, v)| *v)
}

/// Handle and script of the voxel water in the app.
pub struct FluidTool {
    /// The subsystem's handle.
    pub handle: Fluid3dHandle,
    cave: Option<CaveScript>,
    frames: u64,
}

/// Creates the subsystem, or `None` when switched off. `port` connects it to the hydro.
pub fn create(
    port: Option<CouplingPort>,
    overrides: &[(String, f32)],
) -> Option<(Fluid3d, FluidTool)> {
    if value(overrides, OFF_KEY).is_some_and(|v| v > 0.5) {
        return None;
    }
    let (fluid, handle) = Fluid3d::new(Fluid3dConfig::default());
    let fluid = match port {
        Some(p) => fluid.with_port(p),
        None => fluid,
    };
    Some((
        fluid,
        FluidTool {
            handle,
            cave: CaveScript::from_overrides(overrides),
            frames: 0,
        },
    ))
}

impl FluidTool {
    /// One line for the debug panel.
    pub fn ui(&self, ui: &mut egui::Ui) {
        let s = self.handle.stats();
        ui.separator();
        ui.label(format!(
            "Voxel water: {} chunks, {} liquid voxels, {} faces / {} cells; cpu {:.2} ms (ca {:.2}, interface {:.2}); pool {:.2} cm3",
            s.chunks,
            s.liquid_voxels,
            s.interface.faces,
            s.interface.cells,
            s.tick_ms,
            s.ca_ms + s.apply_ms,
            s.interface_ms,
            s.pool_w as f64 / 255.0 * cw_sim::units::HU_M3 * 1.0e6
        ));
    }

    /// Runs the scripted tunnel (call once per frame; `ready` once the world has streamed in).
    pub fn frame(
        &mut self,
        world: &mut VoxelWorld,
        sim: &mut Events<'_>,
        ready: bool,
        hydro: Option<&HydroHandle>,
    ) {
        self.frames += 1;
        if self.frames.is_multiple_of(100) {
            let s = self.handle.stats();
            tracing::info!(
                frame = self.frames,
                tick = s.tick,
                chunks = s.chunks,
                changed = s.changed_chunks,
                liquid = s.liquid_voxels,
                faces = s.interface.faces,
                fill_in = s.interface.fill_in,
                fill_out = s.interface.fill_out,
                cave_m3 = self.cave.as_ref().and_then(|c| c.fill_m3(world)),
                tick_p50_p95_max_ms = ?self.handle.tick_timing_ms(),
                tick_ms = s.tick_ms,
                interface_ms = s.interface_ms,
                ca_ms = s.ca_ms,
                "voxel water"
            );
        }
        if let Some(cave) = self.cave.as_mut() {
            cave.update(world, sim, ready, hydro);
        }
    }

    /// Whether a screenshot may be taken (the scripted tunnel was dug and the wait is over).
    pub fn shot_ready(&self) -> bool {
        self.cave.as_ref().is_none_or(CaveScript::shot_ready)
    }

    /// Hands the interface water back to the grid (call before the hydro is flushed, run a tick).
    pub fn flush(&self) {
        self.handle.flush();
    }
}

/// The scripted tunnel.
struct CaveScript {
    at_frame: u32,
    frames_ready: u32,
    mouth_m: (f32, f32, f32),
    dir: u8,
    len_m: f32,
    width_m: f32,
    height_m: f32,
    wait: u32,
    dug_frames: Option<u32>,
    /// Frames after the dig at which the storm starts.
    storm_after: Option<u32>,
    storm: (f64, f64),
    /// The dug box.
    region: Option<(IVec3, IVec3)>,
}

impl CaveScript {
    fn from_overrides(o: &[(String, f32)]) -> Option<Self> {
        let at = value(o, CAVE_KEY).filter(|&f| f > 0.5)? as u32;
        Some(Self {
            at_frame: at,
            frames_ready: 0,
            mouth_m: (
                value(o, CAVE_X_KEY).unwrap_or(0.0),
                value(o, CAVE_Y_KEY).unwrap_or(0.0),
                value(o, CAVE_Z_KEY).unwrap_or(0.0),
            ),
            dir: value(o, CAVE_DIR_KEY).unwrap_or(0.0) as u8 % 4,
            len_m: value(o, CAVE_LEN_KEY).unwrap_or(8.0),
            width_m: value(o, CAVE_W_KEY).unwrap_or(CAVE_WIDTH_M),
            height_m: value(o, CAVE_H_KEY).unwrap_or(CAVE_HEIGHT_M),
            wait: value(o, CAVE_WAIT_KEY).unwrap_or(0.0) as u32,
            dug_frames: None,
            storm_after: value(o, CAVE_STORM_KEY)
                .filter(|&f| f > 0.5)
                .map(|f| f as u32),
            storm: (
                f64::from(value(o, crate::sim_hydro::STORM_MM_H_KEY).unwrap_or(80.0)),
                f64::from(value(o, crate::sim_hydro::STORM_S_KEY).unwrap_or(600.0)),
            ),
            region: None,
        })
    }

    fn shot_ready(&self) -> bool {
        self.dug_frames.is_some_and(|n| n >= self.wait)
    }

    /// Water in the dug box in m3.
    fn fill_m3(&self, world: &VoxelWorld) -> Option<f64> {
        let (lo, hi) = self.region?;
        let mut fill = 0u64;
        for z in lo.z..hi.z {
            for y in lo.y..hi.y {
                for x in lo.x..hi.x {
                    let v = world.get(VoxelPos::new(x, y, z));
                    // Water is the only liquid today and the only voxel with a fill level.
                    if v.aux() > 0 && v.material().0 != 0 {
                        fill += u64::from(v.aux());
                    }
                }
            }
        }
        Some(fill as f64 / 255.0 * 1.0e-3)
    }

    fn update(
        &mut self,
        world: &mut VoxelWorld,
        sim: &mut Events<'_>,
        ready: bool,
        hydro: Option<&HydroHandle>,
    ) {
        if let Some(n) = self.dug_frames.as_mut() {
            *n += 1;
            if let (Some(at), Some(h)) = (self.storm_after, hydro)
                && *n >= at
            {
                h.trigger_storm(self.storm.0, self.storm.1);
                tracing::info!(
                    peak_mm_h = self.storm.0,
                    duration_s = self.storm.1,
                    "cave storm"
                );
                self.storm_after = None;
            }
            return;
        }
        if !ready {
            return;
        }
        self.frames_ready += 1;
        if self.frames_ready < self.at_frame {
            return;
        }
        let (lo, hi) = tunnel_box(
            self.mouth_m,
            self.dir,
            self.len_m,
            self.width_m,
            self.height_m,
        );
        world.fill_box(VoxelPos(lo), VoxelPos(hi), Voxel::AIR);
        sim.emit(SimEvent::VoxelsRemoved {
            region: VoxelBox::new(VoxelPos(lo - IVec3::ONE), VoxelPos(hi + IVec3::ONE)),
        });
        self.region = Some((lo, hi));
        tracing::info!(?lo, ?hi, "scripted cave dug");
        self.dug_frames = Some(0);
    }
}
