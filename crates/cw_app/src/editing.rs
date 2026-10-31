//! Voxel picking and brush editing.

use cw_core::consts::VOXEL_SIZE_M;
use cw_core::glam::{DVec3, Vec3};
use cw_core::ids::MaterialId;
use cw_data::{MaterialRegistry, Phase};
use cw_sim::SimEvent;
use cw_sim_structural::BodyPick;
use cw_voxel::{RayHit, UnloadedPolicy, Voxel, VoxelWorld, raycast_with};

/// Maximum picking distance in metres.
pub const PICK_DISTANCE_M: f32 = 100.0;
/// Smallest brush radius in metres.
pub const MIN_RADIUS_M: f32 = 0.1;
/// Largest brush radius in metres.
pub const MAX_RADIUS_M: f32 = 3.0;
/// Number of placeable materials on the number keys.
pub const PALETTE_SIZE: usize = 9;
/// Factor applied to the brush radius per key press.
const RADIUS_STEP: f32 = 1.25;

/// Brush state and the palette of placeable materials.
#[derive(Clone, Debug)]
pub struct Brush {
    /// Brush radius in metres.
    pub radius_m: f32,
    /// Index into `palette`.
    pub selected: usize,
    /// The first nine non-gas materials by id.
    pub palette: Vec<MaterialId>,
}

impl Brush {
    /// Builds the palette from the registry.
    pub fn new(registry: &MaterialRegistry) -> Self {
        let palette = registry
            .iter()
            .filter(|(_, m)| m.phase != Phase::Gas)
            .map(|(id, _)| id)
            .take(PALETTE_SIZE)
            .collect();
        Self {
            radius_m: 0.5,
            selected: 0,
            palette,
        }
    }

    /// Selects palette entry `index` if it exists.
    pub fn select(&mut self, index: usize) {
        if index < self.palette.len() {
            self.selected = index;
        }
    }

    /// The material that right-click places.
    pub fn material(&self) -> MaterialId {
        self.palette
            .get(self.selected)
            .copied()
            .unwrap_or(MaterialId::AIR)
    }

    /// Grows the brush by one step.
    pub fn grow(&mut self) {
        self.radius_m = (self.radius_m * RADIUS_STEP).clamp(MIN_RADIUS_M, MAX_RADIUS_M);
    }

    /// Shrinks the brush by one step.
    pub fn shrink(&mut self) {
        self.radius_m = (self.radius_m / RADIUS_STEP).clamp(MIN_RADIUS_M, MAX_RADIUS_M);
    }
}

fn is_gas(registry: &MaterialRegistry, v: Voxel) -> bool {
    registry
        .get(v.material())
        .is_none_or(|m| m.phase == Phase::Gas)
}

/// Casts a pick ray from the eye along `forward` and returns the first non-gas voxel. With
/// [`UnloadedPolicy::Hit`] the ray also stops at chunks that are not loaded yet (the hit voxel is
/// then in an unloaded chunk: check [`VoxelWorld::is_loaded`] before editing it).
pub fn pick(
    world: &VoxelWorld,
    registry: &MaterialRegistry,
    eye_m: DVec3,
    forward: Vec3,
    unloaded: UnloadedPolicy,
) -> Option<RayHit> {
    raycast_with(
        world,
        eye_m.as_vec3(),
        forward,
        PICK_DISTANCE_M,
        |v| !is_gas(registry, v),
        unloaded,
    )
}

/// Removes a sphere of the brush radius centred on the hit surface. Returns the number of
/// voxels changed.
pub fn dig(
    world: &mut VoxelWorld,
    hit: &RayHit,
    eye_m: DVec3,
    forward: Vec3,
    brush: &Brush,
) -> usize {
    // Centre just inside the surface so even the smallest brush removes the hit voxel.
    let centre = eye_m.as_vec3() + forward.normalize() * (hit.distance_m + 0.25 * VOXEL_SIZE_M);
    world.edit_sphere(centre, brush.radius_m, |_, _| Voxel::AIR)
}

/// The event that digs the brush sphere out of the moving body that `pick` hit: centred just
/// inside the surface like [`dig`], in body-local millimetres.
pub fn dig_body_event(pick: &BodyPick, brush: &Brush) -> SimEvent {
    let c = pick.local_point_m + pick.local_dir * (0.25 * VOXEL_SIZE_M);
    SimEvent::DigBody {
        body: pick.body,
        x_mm: (c.x * 1000.0).round() as i32,
        y_mm: (c.y * 1000.0).round() as i32,
        z_mm: (c.z * 1000.0).round() as i32,
        radius_mm: (brush.radius_m * 1000.0).round() as u32,
    }
}

/// Places a sphere of the selected material centred on the empty voxel in front of the hit
/// face. Only gas (air) voxels are replaced, so the sphere grows out of the surface instead of
/// overwriting it. Returns the number of voxels changed; places nothing when the ray started
/// inside solid (distance 0 and no normal).
pub fn place(
    world: &mut VoxelWorld,
    registry: &MaterialRegistry,
    hit: &RayHit,
    brush: &Brush,
) -> usize {
    if hit.distance_m <= 0.0 || hit.previous == hit.voxel {
        return 0;
    }
    let value = Voxel::from_material(brush.material());
    world.edit_sphere(hit.previous.center_world_m(), brush.radius_m, |_, old| {
        if is_gas(registry, old) { value } else { old }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::coords::VoxelPos;
    use cw_voxel::VoxelBounds;

    fn setup() -> (VoxelWorld, MaterialRegistry) {
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(64, 64, 64),
        ));
        let granite = Voxel::from_material(registry.id_of("granite").expect("granite"));
        world.fill_box(VoxelPos::new(0, 0, 0), VoxelPos::new(64, 32, 64), granite);
        (world, registry)
    }

    #[test]
    fn palette_has_nine_non_gas_materials() {
        let (_, registry) = setup();
        let brush = Brush::new(&registry);
        assert_eq!(brush.palette.len(), PALETTE_SIZE);
        assert!(brush.palette.iter().all(|&id| id != MaterialId::AIR));
    }

    #[test]
    fn dig_then_place_round_trip() {
        let (mut world, registry) = setup();
        let mut brush = Brush::new(&registry);
        brush.radius_m = 0.5;
        let eye = DVec3::new(3.2, 5.0, 3.2);
        let down = Vec3::NEG_Y;
        let hit = pick(&world, &registry, eye, down, UnloadedPolicy::Air).expect("hit ground");
        assert_eq!(hit.normal.y, 1);
        let changed = dig(&mut world, &hit, eye, down, &brush);
        assert!(changed > 0);
        assert!(world.get(hit.voxel).is_air());
        let hit2 = pick(&world, &registry, eye, down, UnloadedPolicy::Air).expect("hit crater");
        assert!(hit2.distance_m > hit.distance_m);
        let placed = place(&mut world, &registry, &hit2, &brush);
        assert!(placed > 0);
        assert!(!world.get(hit2.previous).is_air());
    }

    #[test]
    fn place_does_nothing_when_starting_inside_solid() {
        let (mut world, registry) = setup();
        let brush = Brush::new(&registry);
        let eye = DVec3::new(3.2, 1.0, 3.2);
        let hit = pick(&world, &registry, eye, Vec3::X, UnloadedPolicy::Air).expect("inside solid");
        assert_eq!(hit.distance_m, 0.0);
        assert_eq!(place(&mut world, &registry, &hit, &brush), 0);
    }

    #[test]
    fn brush_radius_is_clamped() {
        let (_, registry) = setup();
        let mut brush = Brush::new(&registry);
        for _ in 0..50 {
            brush.grow();
        }
        assert_eq!(brush.radius_m, MAX_RADIUS_M);
        for _ in 0..50 {
            brush.shrink();
        }
        assert_eq!(brush.radius_m, MIN_RADIUS_M);
    }
}
