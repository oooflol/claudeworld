//! Where a sculpting workspace stands and what a click does to its grid.

use crate::micro_world::support_top_m;
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::glam::{DVec3, Quat, Vec3};
use cw_core::ids::MaterialId;
use cw_data::MaterialRegistry;
use cw_sim_industry::{
    DEFAULT_DEVICE_SCALE_M, DevicePose, MICRO_DIM, MicroGrid, MicroRayHit, PlacedMicroDevice,
    raycast_micro_grid,
};
use cw_ui::SculptMode;
use cw_voxel::{UnloadedPolicy, VoxelWorld};

/// How far away a workspace can be opened, m.
pub const REACH_M: f32 = 5.0;
/// Names of the two ports of a new component.
const PORT_NAMES: [&str; 2] = ["A", "B"];
/// Cells of the grid edge.
const DIM: f32 = MICRO_DIM as f32;
/// A placed device is picked by a ray passing this close to its middle, in device edges.
const PICK_RADIUS: f32 = 0.6;

/// A 32^3 grid standing in the world: grid `(16, 0, 16)` is at `pos_m`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Workspace {
    /// Centre of the work surface, world metres.
    pub pos_m: DVec3,
    /// Rotation about +y, radians.
    pub yaw_rad: f32,
    /// World length of the grid edge, m.
    pub scale_m: f32,
}

impl Workspace {
    /// A workspace of the default size.
    pub fn new(pos_m: DVec3, yaw_rad: f32) -> Self {
        Self {
            pos_m,
            yaw_rad,
            scale_m: DEFAULT_DEVICE_SCALE_M,
        }
    }

    /// The workspace in which `grid` stands where the device posed at `pose` does.
    pub fn around(pose: &DevicePose, grid: &MicroGrid) -> Self {
        let mut w = Self {
            pos_m: pose.pos_m,
            yaw_rad: pose.yaw_rad,
            scale_m: pose.scale_m,
        };
        w.pos_m -= w.to_world(foot(grid)) - w.pos_m;
        w
    }

    /// The pose of the device made of `grid` (a device stands on the middle of its own box).
    pub fn device_pose(&self, grid: &MicroGrid) -> DevicePose {
        DevicePose {
            pos_m: self.to_world(foot(grid)),
            yaw_rad: self.yaw_rad,
            scale_m: self.scale_m,
        }
    }

    /// World position of a point in cells.
    pub fn to_world(self, cells: Vec3) -> DVec3 {
        let local = (cells - Vec3::new(0.5 * DIM, 0.0, 0.5 * DIM)) * (self.scale_m / DIM);
        self.pos_m + (Quat::from_rotation_y(self.yaw_rad) * local).as_dvec3()
    }

    /// What a world ray meets in `grid`.
    pub fn raycast(&self, grid: &MicroGrid, eye_m: DVec3, dir: Vec3) -> Option<MicroRayHit> {
        let inv = Quat::from_rotation_y(-self.yaw_rad);
        let per_m = DIM / self.scale_m;
        let origin =
            inv * (eye_m - self.pos_m).as_vec3() * per_m + Vec3::new(0.5 * DIM, 0.0, 0.5 * DIM);
        raycast_micro_grid(grid, origin.to_array(), (inv * dir).to_array())
    }
}

/// Middle of the bottom of the occupied box, cells (of the work surface for an empty grid).
fn foot(grid: &MicroGrid) -> Vec3 {
    let mid = 0.5 * DIM;
    grid.occupied_bounds()
        .map_or(Vec3::new(mid, 0.0, mid), |(lo, hi)| {
            let (lo, hi) = (
                Vec3::from_array(lo.map(f32::from)),
                Vec3::from_array(hi.map(f32::from)),
            );
            (0.5 * (lo + hi)).with_y(lo.y)
        })
}

/// An empty grid with ports A and B.
pub fn empty_grid() -> MicroGrid {
    let mut g = MicroGrid::default();
    ensure_ports(&mut g);
    g
}

/// Adds the ports A and B a grid lacks, so the pins always have a port to go to.
pub fn ensure_ports(grid: &mut MicroGrid) {
    for name in PORT_NAMES.iter().skip(grid.ports().len()) {
        // At most two ports: never past the limit.
        let _ = grid.add_port(name);
    }
}

/// The device a ray from the eye points at: the nearest within reach, not farther than
/// `blocked_at_m`.
pub fn aimed_device(
    devices: &[PlacedMicroDevice],
    eye_m: DVec3,
    dir: Vec3,
    blocked_at_m: f32,
) -> Option<&PlacedMicroDevice> {
    let along = |d: &PlacedMicroDevice| {
        let radius = PICK_RADIUS * d.pose.scale_m;
        let to = (d.pose.pos_m - eye_m).as_vec3() + Vec3::Y * (0.4 * d.pose.scale_m);
        let t = to.dot(dir);
        let near = (to - dir * t).length() <= radius;
        (near && t > 0.0 && t <= REACH_M && t <= blocked_at_m + radius).then_some(t)
    };
    devices
        .iter()
        .filter_map(|d| along(d).map(|t| (d, t)))
        .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.id.cmp(&b.0.id)))
        .map(|(d, _)| d)
}

/// The first terrain along the ray within reach: its distance and outward normal.
pub fn aimed_surface(
    world: &VoxelWorld,
    registry: &MaterialRegistry,
    eye_m: DVec3,
    dir: Vec3,
) -> Option<(f32, Vec3)> {
    crate::editing::pick(world, registry, eye_m, dir, UnloadedPolicy::Air)
        .filter(|h| h.distance_m <= REACH_M && world.is_loaded(h.voxel.chunk()))
        .map(|h| (h.distance_m, h.normal.as_vec3()))
}

/// The spot for a new workspace on the surface at `at_m` (a wall with outward normal `normal`
/// puts it at its foot): level with the highest ground under its footprint, but at most one
/// voxel above the middle.
pub fn stand_on(
    world: &VoxelWorld,
    registry: &MaterialRegistry,
    at_m: DVec3,
    normal: Vec3,
) -> Option<DVec3> {
    let voxel_m = f64::from(VOXEL_SIZE_M);
    let half_m = 0.5 * f64::from(DEFAULT_DEVICE_SCALE_M);
    let at = at_m + normal.with_y(0.0).as_dvec3() * (half_m + 0.5 * voxel_m);
    let row = (at.y / voxel_m).floor() as i32 + 1;
    let middle = support_top_m(world, registry, at.x, at.z, row)?;
    if (middle - at.y).abs() > f64::from(REACH_M) {
        return None;
    }
    let top = [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)]
        .into_iter()
        .filter_map(|(x, z)| {
            support_top_m(world, registry, at.x + x * half_m, at.z + z * half_m, row)
        })
        .filter(|y| *y <= middle + 1.5 * voxel_m)
        .fold(middle, f64::max);
    Some(DVec3::new(at.x, top, at.z))
}

/// A tool applied to a voxel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stroke {
    /// The tool.
    pub mode: SculptMode,
    /// Repaint the voxel instead of adding one (Shift).
    pub paint: bool,
    /// The active material.
    pub material: MaterialId,
}

impl Stroke {
    /// The cell this stroke changes at `hit`, if it can change any.
    pub fn target(&self, grid: &MicroGrid, hit: &MicroRayHit) -> Option<[u8; 3]> {
        if self.mode == SculptMode::Add && !self.paint {
            return hit.adjacent;
        }
        let [x, y, z] = hit.cell;
        grid.get((x, y, z)).map(|_| hit.cell)
    }

    /// The grid after the stroke (`None`: nothing changes), or why it cannot be done.
    pub fn apply(
        &self,
        grid: &MicroGrid,
        hit: &MicroRayHit,
        registry: &MaterialRegistry,
    ) -> Result<Option<MicroGrid>, String> {
        let Some([x, y, z]) = self.target(grid, hit) else {
            return Ok(None);
        };
        let cell = (x, y, z);
        let conducts = |m| registry.get(m).is_some_and(|m| m.electrical.is_some());
        let mut out = grid.clone();
        match self.mode {
            SculptMode::Add => {
                out.set(cell, Some(self.material))
                    .map_err(|e| e.to_string())?;
                if !conducts(self.material) {
                    // An insulator cannot stay a terminal.
                    take_terminal(&mut out, cell);
                }
            }
            SculptMode::Carve => out.set(cell, None).map_err(|e| e.to_string())?,
            SculptMode::Port(k) => {
                if !grid.get(cell).is_some_and(conducts) {
                    return Err("a terminal needs a conductor".into());
                }
                let Some(port) = grid.ports().get(k) else {
                    return Ok(None);
                };
                out.set_port_cell(port.id, cell, !port.cells.contains(&cell))
                    .map_err(|e| e.to_string())?;
            }
        }
        Ok((out != *grid).then_some(out))
    }
}

fn take_terminal(grid: &mut MicroGrid, cell: (u8, u8, u8)) {
    let ids: Vec<u32> = grid.ports().iter().map(|p| p.id).collect();
    for id in ids {
        // The port and the cell exist.
        let _ = grid.set_port_cell(id, cell, false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_sim_industry::{Blueprint, best_conductor, refractory_insulator};

    fn registry() -> MaterialRegistry {
        MaterialRegistry::load_bundled().expect("materials")
    }

    #[test]
    fn a_device_reopens_exactly_where_it_stands() {
        let reg = registry();
        let w = Workspace::new(DVec3::new(812.3, 40.1, -77.7), 1.1);
        for bp in Blueprint::ALL {
            let mut grid = bp.build(&reg).expect("grid").seated();
            // Off centre, so the device's own box is not the workspace.
            grid.set((31, 0, 2), Some(best_conductor(&reg).expect("copper")))
                .expect("cell");
            let back = Workspace::around(&w.device_pose(&grid), &grid);
            assert!((back.pos_m - w.pos_m).length() < 1e-5, "{bp:?}");
        }
    }

    #[test]
    fn a_world_ray_finds_the_cell_under_it() {
        let reg = registry();
        let w = Workspace::new(DVec3::new(812.3, 40.1, -77.7), 1.1);
        let mut grid = empty_grid();
        grid.set((5, 3, 20), Some(best_conductor(&reg).expect("copper")))
            .expect("cell");
        let target = w.to_world(Vec3::new(5.5, 4.0, 20.5));
        let eye = target + DVec3::new(0.02, 0.5, -0.01);
        let hit = w
            .raycast(&grid, eye, (target - eye).as_vec3().normalize())
            .expect("hit");
        assert_eq!((hit.cell, hit.normal), ([5, 3, 20], [0, 1, 0]));
        assert_eq!(hit.adjacent, Some([5, 4, 20]));
    }

    #[test]
    fn strokes_add_paint_carve_and_pin() {
        let reg = registry();
        let (metal, stone) = (
            best_conductor(&reg).expect("conductor"),
            refractory_insulator(&reg).expect("insulator"),
        );
        let stroke = |mode, paint, material| Stroke {
            mode,
            paint,
            material,
        };
        let down =
            |g: &MicroGrid| raycast_micro_grid(g, [9.5, 40.0, 9.5], [0.0, -1.0, 0.0]).expect("hit");
        let run = |g: &MicroGrid, s: Stroke| s.apply(g, &down(g), &reg);
        let empty = empty_grid();
        // On the bare surface only adding does anything.
        for mode in [SculptMode::Carve, SculptMode::Port(0)] {
            assert_eq!(run(&empty, stroke(mode, false, metal)), Ok(None));
        }
        let one = run(&empty, stroke(SculptMode::Add, false, metal))
            .expect("ok")
            .expect("changed");
        assert_eq!(one.get((9, 0, 9)), Some(metal));
        let two = run(&one, stroke(SculptMode::Add, false, metal))
            .expect("ok")
            .expect("changed");
        assert_eq!((two.occupied(), two.get((9, 1, 9))), (2, Some(metal)));
        // A pin toggles; the other port takes it over; painting with an insulator removes it.
        let a = run(&two, stroke(SculptMode::Port(0), false, metal))
            .expect("ok")
            .expect("changed");
        assert_eq!(a.ports()[0].cells, vec![(9, 1, 9)]);
        let off = run(&a, stroke(SculptMode::Port(0), false, metal)).expect("ok");
        assert!(off.expect("changed").ports()[0].cells.is_empty());
        let b = run(&a, stroke(SculptMode::Port(1), false, metal))
            .expect("ok")
            .expect("changed");
        assert!(b.ports()[0].cells.is_empty() && b.ports()[1].cells.len() == 1);
        let painted = run(&b, stroke(SculptMode::Add, true, stone))
            .expect("ok")
            .expect("changed");
        assert_eq!(
            (painted.occupied(), painted.get((9, 1, 9))),
            (2, Some(stone))
        );
        assert!(painted.ports()[1].cells.is_empty());
        assert!(run(&painted, stroke(SculptMode::Port(0), false, metal)).is_err());
        assert_eq!(
            run(&painted, stroke(SculptMode::Add, true, stone)),
            Ok(None)
        );
        let carved = run(&painted, stroke(SculptMode::Carve, false, stone))
            .expect("ok")
            .expect("changed");
        assert_eq!(carved, one);
    }
}
