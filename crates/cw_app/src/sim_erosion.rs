//! Erosion in the app: the sediment lines of the debug window and a scripted trench for the
//! diversion demo. The simulation itself lives in `cw_sim_hydro` (sediment kernels, bed edits)
//! and `cw_sim_granular` (bank failure, wet slopes); the hydro window publishes its soil moisture
//! to granular matter in `app.rs`.

use crate::sim_host::Events;
use cw_core::coords::VoxelPos;
use cw_core::glam::IVec3;
use cw_sim::{SimEvent, VoxelBox};
use cw_sim_hydro::HydroHandle;
use cw_voxel::{Voxel, VoxelWorld};

/// `--set` key: 0 turns erosion off (the hydro window then has no sediment).
pub const EROSION_KEY: &str = "erosion";
/// `--set` key: frames after the terrain has settled at which the trench is dug (0 = no trench).
pub const TRENCH_AT_KEY: &str = "trench_at";
/// `--set` keys: start and end of the trench axis in world metres.
pub const TRENCH_X0_KEY: &str = "trench_x0";
/// See [`TRENCH_X0_KEY`].
pub const TRENCH_Z0_KEY: &str = "trench_z0";
/// See [`TRENCH_X0_KEY`].
pub const TRENCH_X1_KEY: &str = "trench_x1";
/// See [`TRENCH_X0_KEY`].
pub const TRENCH_Z1_KEY: &str = "trench_z1";
/// `--set` key: trench width in metres (default 2).
pub const TRENCH_WIDTH_KEY: &str = "trench_w";
/// `--set` key: depth below the local ground in metres (default 2).
pub const TRENCH_DEPTH_KEY: &str = "trench_depth";

/// All `--set` keys of this module (so the render settings parser skips them).
pub const KEYS: [&str; 8] = [
    EROSION_KEY,
    TRENCH_AT_KEY,
    TRENCH_X0_KEY,
    TRENCH_Z0_KEY,
    TRENCH_X1_KEY,
    TRENCH_Z1_KEY,
    TRENCH_WIDTH_KEY,
    TRENCH_DEPTH_KEY,
];

/// A trench to dig once, `at_frame` frames after the terrain around the camera has settled.
pub struct Trench {
    at_frame: u32,
    from_m: (f64, f64),
    to_m: (f64, f64),
    width_m: f64,
    depth_m: f64,
    frames: u32,
    done: bool,
}

impl Trench {
    /// The trench requested by `--set trench_at=N` and the other trench keys.
    pub fn from_overrides(overrides: &[(String, f32)]) -> Option<Self> {
        let get = |key: &str| {
            overrides
                .iter()
                .rev()
                .find(|(k, _)| k == key)
                .map(|(_, v)| f64::from(*v))
        };
        let at = get(TRENCH_AT_KEY).filter(|&f| f > 0.5)?;
        Some(Self {
            at_frame: at as u32,
            from_m: (get(TRENCH_X0_KEY)?, get(TRENCH_Z0_KEY)?),
            to_m: (get(TRENCH_X1_KEY)?, get(TRENCH_Z1_KEY)?),
            width_m: get(TRENCH_WIDTH_KEY).unwrap_or(2.0),
            depth_m: get(TRENCH_DEPTH_KEY).unwrap_or(2.0),
            frames: 0,
            done: false,
        })
    }

    /// Once per frame; `ready` says that the terrain around the camera is loaded and settled.
    pub fn update(&mut self, world: &mut VoxelWorld, sim: &mut Events<'_>, ready: bool) {
        if self.done || !ready {
            return;
        }
        self.frames += 1;
        if self.frames < self.at_frame {
            return;
        }
        self.done = true;
        let removed = self.dig(world, sim);
        tracing::info!(removed, from = ?self.from_m, to = ?self.to_m, "trench dug");
    }

    /// Digs the trench: along the axis, every column within half the width loses the voxels from
    /// its ground down to `depth_m` below it (the floor follows the ground).
    fn dig(&self, world: &mut VoxelWorld, sim: &mut Events<'_>) -> u64 {
        let voxel_m = f64::from(cw_core::consts::VOXEL_SIZE_M);
        let (dx, dz) = (self.to_m.0 - self.from_m.0, self.to_m.1 - self.from_m.1);
        let len = dx.hypot(dz).max(1.0e-6);
        let (ax, az) = (dx / len, dz / len);
        let (px, pz) = (-az, ax);
        let depth_voxels = (self.depth_m / voxel_m).round() as i32;
        let steps = (len / (0.5 * voxel_m)).ceil() as i32;
        let half = ((0.5 * self.width_m) / (0.5 * voxel_m)).ceil() as i32;
        let bounds = world.bounds();
        let mut done = std::collections::BTreeSet::new();
        let (mut lo, mut hi) = (IVec3::splat(i32::MAX), IVec3::splat(i32::MIN));
        let mut removed = 0u64;
        for i in 0..=steps {
            let t = f64::from(i) * 0.5 * voxel_m;
            for j in -half..=half {
                let off = f64::from(j) * 0.5 * voxel_m;
                let x = self.from_m.0 + ax * t + px * off;
                let z = self.from_m.1 + az * t + pz * off;
                let (vx, vz) = ((x / voxel_m).floor() as i32, (z / voxel_m).floor() as i32);
                if !done.insert((vx, vz)) {
                    continue;
                }
                let Some(top) = (bounds.min.0.y..bounds.max.0.y)
                    .rev()
                    .find(|&y| !world.get(VoxelPos::new(vx, y, vz)).is_air())
                else {
                    continue;
                };
                let bottom = (top + 1 - depth_voxels).max(bounds.min.0.y);
                world.fill_box(
                    VoxelPos::new(vx, bottom, vz),
                    VoxelPos::new(vx + 1, top + 1, vz + 1),
                    Voxel::AIR,
                );
                removed += (top + 1 - bottom) as u64;
                lo = lo.min(IVec3::new(vx, bottom, vz));
                hi = hi.max(IVec3::new(vx + 1, top + 1, vz + 1));
            }
        }
        if removed > 0 {
            sim.emit(SimEvent::VoxelsRemoved {
                region: VoxelBox::new(VoxelPos(lo), VoxelPos(hi)),
            });
        }
        removed
    }
}

/// The erosion lines of the debug window.
pub fn ui(handle: &HydroHandle, ui: &mut egui::Ui) {
    let l = handle.sediment();
    if l.channels == 0 {
        ui.label("Erosion: off");
        return;
    }
    let sum = |a: &[u64]| a.iter().sum::<u64>();
    let debt: i64 = l.debt_voxels.iter().sum();
    let t = handle.sediment_gpu_timing();
    ui.label(format!(
        "Erosion: bed edits -{} / +{} voxels, owed {} in {} cells, left the window {:.1} m3; gpu {:.2} ms (p95 {:.2})",
        sum(&l.removed_voxels),
        sum(&l.added_voxels),
        debt,
        l.debt_cells,
        sum(&l.border_out_bu) as f64 * cw_sim_hydro::units::HU_M3,
        t.mean,
        t.p95
    ));
}
