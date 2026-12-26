//! What is around the ears: how much of the sky is shut out, how much foliage there is, and where
//! the nearest water is. All of it comes from a few rays through the loaded voxels, several times a second.

use cw_core::consts::VOXEL_SIZE_M;
use cw_core::glam::{DVec3, Vec3};
use cw_data::{MaterialRegistry, Phase};
use cw_sim::SoilMoisture;
use cw_voxel::{UnloadedPolicy, Voxel, VoxelWorld, raycast_with};

/// Frames between two looks around.
const PROBE_EVERY_FRAMES: u32 = 12;
/// Rays to the sky: how many at which angle from the zenith, degrees.
const SKY_RAYS: [(u32, f32); 3] = [(1, 0.0), (4, 35.0), (8, 65.0)];
/// A roof farther away than this shelters nothing, m.
const SKY_REACH_M: f32 = 30.0;
/// Share of blocked rays that is still open country (a trunk, a cliff), and that is a cave.
const OPEN_SHARE: f32 = 0.35;
const CAVE_SHARE: f32 = 0.95;
/// Rays to the foliage: how many at which angle from the zenith, degrees, how far they look, m,
/// and the share of them that ends in leaves in a closed forest (trunks and gaps take the rest).
const LEAF_RAYS: [(u32, f32); 3] = [(1, 0.0), (6, 40.0), (10, 72.0)];
const LEAF_REACH_M: f32 = 25.0;
const FOREST_SHARE: f32 = 0.6;
/// Rings around the ears where water is looked for, m, and the directions on each.
const WATER_RINGS_M: [f64; 10] = [0.0, 1.0, 2.0, 3.0, 4.5, 6.5, 9.0, 12.0, 16.0, 20.0];
const WATER_DIRECTIONS: u32 = 16;
/// How far below the ears water is heard, m.
const WATER_BELOW_M: f32 = 12.0;
/// Shallower water is a wet surface, not a stream, voxels.
const WATER_DEPTH_VOXELS: f32 = 1.0;

/// What a voxel is to a sound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Matter {
    Open,
    /// Foliage: sound and rain go through, wind makes it rustle.
    Leaves,
    Solid,
    Liquid,
}

/// The surroundings of the ears at the last look.
pub struct Surroundings {
    matter: Vec<Matter>,
    /// Shelter, 0 (open sky) to 1 (deep in a cave).
    pub underground: f32,
    /// Foliage around and overhead, 0 (none) to 1 (closed forest).
    pub canopy_cover: f32,
    /// The nearest water, world metres.
    pub water_m: Option<DVec3>,
    frames: u32,
}

impl Surroundings {
    /// Nothing seen yet.
    pub fn new(registry: &MaterialRegistry) -> Self {
        let mut matter = vec![Matter::Open; registry.len()];
        for (id, m) in registry.iter() {
            matter[id.index()] = match m.phase {
                Phase::Gas => Matter::Open,
                Phase::Liquid => Matter::Liquid,
                Phase::Solid | Phase::Granular if m.canopy_permeable => Matter::Leaves,
                Phase::Solid | Phase::Granular => Matter::Solid,
            };
        }
        Self {
            matter,
            underground: 0.0,
            canopy_cover: 0.0,
            water_m: None,
            frames: 0,
        }
    }

    /// Once per frame with the world: looks around now and then. `water` is the surface water
    /// that the hydrology holds outside the voxels.
    pub fn update(&mut self, world: &VoxelWorld, water: Option<&dyn SoilMoisture>, ears_m: DVec3) {
        if self.frames == 0 {
            self.look(world, water, ears_m);
        }
        self.frames = (self.frames + 1) % PROBE_EVERY_FRAMES;
    }

    fn look(&mut self, world: &VoxelWorld, water: Option<&dyn SoilMoisture>, ears_m: DVec3) {
        self.underground = self.shelter(world, ears_m.as_vec3());
        self.canopy_cover = self.foliage(world, ears_m.as_vec3());
        let frozen = water.and_then(SoilMoisture::frozen);
        self.water_m = self.nearest_water(world, frozen.as_deref().or(water), ears_m);
    }

    fn matter(&self, v: Voxel) -> Matter {
        let matter = self.matter.get(v.material().index());
        matter.copied().unwrap_or(Matter::Open)
    }

    fn shelter(&self, world: &VoxelWorld, ears_m: Vec3) -> f32 {
        let (mut blocked, mut rays) = (0.0, 0.0);
        for dir in fan(&SKY_RAYS) {
            let solid = |v| self.matter(v) == Matter::Solid;
            let open = UnloadedPolicy::Air;
            let hit = raycast_with(world, ears_m, dir, SKY_REACH_M, solid, open);
            blocked += f32::from(u8::from(hit.is_some()));
            rays += 1.0;
        }
        let t = ((blocked / rays - OPEN_SHARE) / (CAVE_SHARE - OPEN_SHARE)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    /// The share of the rays that meet leaves before anything else, against a closed forest.
    fn foliage(&self, world: &VoxelWorld, ears_m: Vec3) -> f32 {
        let (mut leaves, mut rays) = (0.0, 0.0);
        for dir in fan(&LEAF_RAYS) {
            let stop = |v| self.matter(v) != Matter::Open;
            let open = UnloadedPolicy::Air;
            let hit = raycast_with(world, ears_m, dir, LEAF_REACH_M, stop, open);
            let green = hit.is_some_and(|h| self.matter(world.get(h.voxel)) == Matter::Leaves);
            leaves += f32::from(u8::from(green));
            rays += 1.0;
        }
        (leaves / rays / FOREST_SHARE).min(1.0)
    }

    fn nearest_water(
        &self,
        world: &VoxelWorld,
        water: Option<&dyn SoilMoisture>,
        ears_m: DVec3,
    ) -> Option<DVec3> {
        WATER_RINGS_M.iter().find_map(|radius_m| {
            let count = if *radius_m > 0.0 { WATER_DIRECTIONS } else { 1 };
            (0..count).find_map(|i| {
                let turn = std::f64::consts::TAU * f64::from(i) / f64::from(count);
                let from = ears_m + DVec3::new(turn.cos(), 0.0, turn.sin()) * *radius_m;
                self.water_below(world, water, from)
            })
        })
    }

    /// The water that the ray straight down from `from_m` meets, in the voxels or over the
    /// ground.
    fn water_below(
        &self,
        world: &VoxelWorld,
        water: Option<&dyn SoilMoisture>,
        from_m: DVec3,
    ) -> Option<DVec3> {
        let stop = |v| matches!(self.matter(v), Matter::Solid | Matter::Liquid);
        let hit = raycast_with(
            world,
            from_m.as_vec3(),
            Vec3::NEG_Y,
            WATER_BELOW_M,
            stop,
            UnloadedPolicy::Air,
        )?;
        let ground = (hit.voxel.0.y + 1) as f32;
        let surface = match self.matter(world.get(hit.voxel)) {
            Matter::Liquid => ground,
            // From inside a slope there is nothing to see.
            _ if hit.distance_m <= 0.0 => return None,
            _ => water?
                .water_surface_at_voxel(hit.voxel.0.x, hit.voxel.0.z)
                .filter(|s| s - ground >= WATER_DEPTH_VOXELS)?,
        };
        Some(from_m.with_y(f64::from(surface * VOXEL_SIZE_M)))
    }
}

/// Directions upwards: `(count, angle from the zenith in degrees)` evenly around each ring.
fn fan(rings: &[(u32, f32)]) -> impl Iterator<Item = Vec3> + '_ {
    rings.iter().flat_map(|&(count, from_zenith_deg)| {
        let (out, up) = from_zenith_deg.to_radians().sin_cos();
        (0..count).map(move |i| {
            let (sin, cos) = (std::f32::consts::TAU * i as f32 / count as f32).sin_cos();
            Vec3::new(out * cos, up, out * sin)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::coords::VoxelPos;
    use cw_data::Material;
    use cw_voxel::VoxelBounds;

    struct Scene {
        world: VoxelWorld,
        registry: MaterialRegistry,
    }

    impl Scene {
        /// Flat ground with its top at y = 0.
        fn new() -> Self {
            let mut s = Self {
                world: VoxelWorld::new(VoxelBounds::new(
                    VoxelPos::new(-128, -32, -128),
                    VoxelPos::new(128, 64, 128),
                )),
                registry: MaterialRegistry::load_bundled().expect("materials"),
            };
            s.fill([-128, -10, -128], [128, 0, 128], |m| {
                m.phase == Phase::Granular
            });
            s
        }

        fn fill(&mut self, lo: [i32; 3], hi: [i32; 3], which: impl Fn(&Material) -> bool) {
            let found = self.registry.iter().find(|(_, m)| which(m));
            let voxel = Voxel::from_material(found.expect("material").0);
            let at = |c: [i32; 3]| VoxelPos::new(c[0], c[1], c[2]);
            self.world.fill_box(at(lo), at(hi), voxel);
        }

        fn look(&self, water: Option<&dyn SoilMoisture>) -> Surroundings {
            let mut s = Surroundings::new(&self.registry);
            s.update(&self.world, water, DVec3::new(0.05, 1.6, 0.05));
            s
        }
    }

    /// Water at one height over the columns from `x` on.
    struct Flood {
        x: i32,
        surface: f32,
    }

    impl SoilMoisture for Flood {
        fn saturation_at_voxel(&self, _: i32, _: i32) -> Option<f32> {
            None
        }
        fn water_surface_at_voxel(&self, x: i32, _: i32) -> Option<f32> {
            (x >= self.x).then_some(self.surface)
        }
    }

    fn solid(m: &Material) -> bool {
        m.phase == Phase::Solid && !m.canopy_permeable
    }

    #[test]
    fn a_cave_shelters_and_a_trunk_or_leaves_do_not() {
        let mut s = Scene::new();
        assert_eq!(s.look(None).underground, 0.0);
        s.fill([4, 0, -2], [8, 60, 2], solid);
        assert_eq!(s.look(None).underground, 0.0, "beside a trunk");
        s.fill([-60, 25, -60], [60, 28, 60], |m| m.canopy_permeable);
        assert_eq!(s.look(None).underground, 0.0, "under leaves");
        // A roof in the open lets the sound in from the sides, a closed one does not.
        s.fill([-10, 25, -10], [10, 28, 10], solid);
        let porch = s.look(None).underground;
        s.fill([-100, 25, -100], [100, 28, 100], solid);
        let cave = s.look(None).underground;
        assert!(porch < 0.5 && cave > 0.99, "{porch} {cave}");
    }

    #[test]
    fn foliage_counts_from_a_single_tree_to_a_forest_and_not_through_rock() {
        let mut s = Scene::new();
        assert_eq!(s.look(None).canopy_cover, 0.0, "a meadow");
        s.fill([20, 30, -20], [60, 60, 20], |m| m.canopy_permeable);
        let tree = s.look(None).canopy_cover;
        assert!((0.15..0.7).contains(&tree), "beside a tree: {tree}");
        s.fill([-120, 30, -120], [120, 60, 120], |m| m.canopy_permeable);
        assert_eq!(s.look(None).canopy_cover, 1.0, "in the forest");
        s.fill([-120, 25, -120], [120, 28, 120], solid);
        assert_eq!(s.look(None).canopy_cover, 0.0, "in a cave below it");
    }

    #[test]
    fn the_nearest_water_is_found_in_the_voxels_and_over_the_ground() {
        let mut s = Scene::new();
        assert_eq!(s.look(None).water_m, None);
        s.fill([80, -5, -128], [100, 0, 128], |m| m.phase == Phase::Liquid);
        let at = s.look(None).water_m.expect("a stream");
        assert!((8.0..=10.0).contains(&at.x) && at.y == 0.0, "{at}");
        // A flood of the hydrology is nearer; a film of rain is none.
        let flood = |surface| Flood { x: 30, surface };
        let at = s.look(Some(&flood(3.0))).water_m.expect("the flood");
        assert!((3.0..5.0).contains(&at.x) && (at.y - 0.3).abs() < 1e-6);
        let film = s.look(Some(&flood(0.4))).water_m.expect("the stream");
        assert!(film.x >= 8.0, "{film}");
    }
}
