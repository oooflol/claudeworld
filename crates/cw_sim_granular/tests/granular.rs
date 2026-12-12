//! Behaviour, conservation and determinism tests of the granular subsystem.
#![allow(clippy::expect_used)] // test helpers, not `#[test]` functions

use cw_core::coords::VoxelPos;
use cw_core::ids::MaterialId;
use cw_data::MaterialRegistry;
use cw_sim::{Sim, SimEvent, VoxelBox};
use cw_sim_granular::{Granular, GranularHandle};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
use std::collections::BTreeMap;

/// Half extent of the census box and the floor, in voxels.
const HALF: i32 = 120;
const TOP: i32 = 160;

struct Scene {
    world: VoxelWorld,
    sim: Sim,
    reg: MaterialRegistry,
    handle: GranularHandle,
}

impl Scene {
    fn new(seed: u64) -> Self {
        let reg = MaterialRegistry::load_bundled().expect("bundled materials");
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(-HALF - 40, -40, -HALF - 40),
            VoxelPos::new(HALF + 40, TOP + 40, HALF + 40),
        ));
        let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
        world.fill_box(
            VoxelPos::new(-HALF, -32, -HALF),
            VoxelPos::new(HALF, 0, HALF),
            granite,
        );
        let mut sim = Sim::new(seed);
        let granular = Granular::new();
        let handle = granular.handle();
        handle.grains(); // enable snapshots
        sim.add_subsystem(Box::new(granular), 1);
        Self {
            world,
            sim,
            reg,
            handle,
        }
    }

    fn id(&self, name: &str) -> MaterialId {
        self.reg.id_of(name).expect("material")
    }

    fn fill(&mut self, min: (i32, i32, i32), max: (i32, i32, i32), name: &str) {
        let v = Voxel::from_material(self.id(name));
        self.world.fill_box(
            VoxelPos::new(min.0, min.1, min.2),
            VoxelPos::new(max.0, max.1, max.2),
            v,
        );
        self.sim.emit(SimEvent::VoxelsAdded {
            region: VoxelBox::new(
                VoxelPos::new(min.0, min.1, min.2),
                VoxelPos::new(max.0, max.1, max.2),
            ),
        });
    }

    fn pour(&mut self, pos_m: (f32, f32, f32), name: &str, voxels_per_tick: f64, ticks: u16) {
        let density = f64::from(self.reg.get(self.id(name)).expect("material").density_kg_m3);
        let rate_g_s = (voxels_per_tick * density * 1e-3 / 0.05 * 1e3).round() as u32;
        self.sim.emit(SimEvent::PourStream {
            x_mm: (pos_m.0 * 1000.0) as i32,
            y_mm: (pos_m.1 * 1000.0) as i32,
            z_mm: (pos_m.2 * 1000.0) as i32,
            material: self.id(name),
            rate_g_s,
            duration_ticks: ticks,
        });
    }

    fn run(&mut self, ticks: u64) {
        for _ in 0..ticks {
            self.sim.tick(&mut self.world, &self.reg);
        }
    }

    /// Voxel count per material above the floor.
    fn census(&self) -> BTreeMap<MaterialId, u64> {
        let mut m = BTreeMap::new();
        for x in -HALF..HALF {
            for z in -HALF..HALF {
                for y in 0..TOP {
                    let v = self.world.get(VoxelPos::new(x, y, z));
                    if !v.is_air() {
                        *m.entry(v.material()).or_insert(0u64) += 1;
                    }
                }
            }
        }
        m
    }

    /// Voxels in the world plus grains in flight, per material.
    fn total_matter(&self) -> BTreeMap<MaterialId, u64> {
        let mut m = self.census();
        for g in self.handle.grains().iter() {
            *m.entry(g.material).or_insert(0) += 1;
        }
        m
    }

    fn active_chunks(&self) -> usize {
        self.sim.active().len()
    }

    /// Column heights (voxels above the floor) of a material, as `((x, z), height)`.
    fn heights(&self) -> Vec<((i32, i32), i32)> {
        let mut out = Vec::new();
        for x in -HALF..HALF {
            for z in -HALF..HALF {
                let mut top = 0;
                for y in 0..TOP {
                    if !self.world.get(VoxelPos::new(x, y, z)).is_air() {
                        top = y + 1;
                    }
                }
                if top > 0 {
                    out.push(((x, z), top));
                }
            }
        }
        out
    }
}

/// Angle (degrees) of the best-fit cone through a pile: weighted centre, then a least-squares
/// fit of column height against radius over the middle of the flank.
fn fitted_repose_deg(heights: &[((i32, i32), i32)]) -> f64 {
    let total: f64 = heights.iter().map(|&(_, h)| f64::from(h)).sum();
    let cx = heights
        .iter()
        .map(|&((x, _), h)| f64::from(x) * f64::from(h))
        .sum::<f64>()
        / total;
    let cz = heights
        .iter()
        .map(|&((_, z), h)| f64::from(z) * f64::from(h))
        .sum::<f64>()
        / total;
    let r_of = |x: i32, z: i32| ((f64::from(x) - cx).powi(2) + (f64::from(z) - cz).powi(2)).sqrt();
    let r_max = heights
        .iter()
        .map(|&((x, z), _)| r_of(x, z))
        .fold(0.0, f64::max);
    let h_max = heights.iter().map(|&(_, h)| h).max().unwrap_or(0);
    // Middle of the flank: between 25 % and 75 % of the radius.
    let pts: Vec<(f64, f64)> = heights
        .iter()
        .map(|&((x, z), h)| (r_of(x, z), f64::from(h)))
        .filter(|&(r, _)| r > 0.25 * r_max && r < 0.75 * r_max)
        .collect();
    assert!(
        pts.len() > 50,
        "too few flank columns ({}), h_max {h_max}",
        pts.len()
    );
    let n = pts.len() as f64;
    let (sr, sh): (f64, f64) = pts.iter().fold((0.0, 0.0), |a, p| (a.0 + p.0, a.1 + p.1));
    let srr: f64 = pts.iter().map(|p| p.0 * p.0).sum();
    let srh: f64 = pts.iter().map(|p| p.0 * p.1).sum();
    let slope = (n * srh - sr * sh) / (n * srr - sr * sr);
    (-slope).atan().to_degrees()
}

fn repose_deg_of(name: &str) -> f64 {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let m = reg
        .get(reg.id_of(name).expect("material"))
        .expect("material");
    f64::from(m.granular.as_ref().expect("granular").angle_of_repose_deg)
}

fn pile_angle(name: &str, voxels: f64) -> (f64, Scene) {
    let mut s = Scene::new(7);
    // 40 voxels per tick for voxels/40 ticks, released 3 m above the floor at the origin.
    s.pour((0.05, 3.0, 0.05), name, 40.0, (voxels / 40.0) as u16);
    s.run(1500);
    assert_eq!(s.active_chunks(), 0, "the pile of {name} did not settle");
    (fitted_repose_deg(&s.heights()), s)
}

#[test]
fn a_poured_pile_settles_at_the_angle_of_repose_of_sand_and_gravel() {
    for (name, voxels) in [("sand", 5000.0), ("gravel", 5000.0)] {
        let (angle, s) = pile_angle(name, voxels);
        let want = repose_deg_of(name);
        let census = s.census();
        assert_eq!(census.get(&s.id(name)).copied(), Some(voxels as u64));
        eprintln!("{name}: measured {angle:.1} deg, data {want:.1} deg");
        assert!(
            (angle - want).abs() <= 3.0,
            "{name}: measured {angle:.1} deg against {want:.1} deg"
        );
    }
}

#[test]
fn conservation_holds_for_pour_fall_and_slide() {
    let mut s = Scene::new(3);
    // A sand block hanging in the air, a loam wall above the critical height, a pour.
    s.fill((-30, 40, -30), (-10, 60, -10), "sand");
    s.fill((20, 0, 20), (60, 20, 50), "loam");
    s.pour((0.0, 5.0, 0.0), "gravel", 8.0, 80);
    let before = s.census();
    let gravel = s.id("gravel");
    for _ in 0..60 {
        s.run(1);
        let poured = s.handle.stats().poured_voxels_total;
        let mut expected = before.clone();
        *expected.entry(gravel).or_insert(0) += poured;
        assert_eq!(
            s.total_matter(),
            expected,
            "voxels + grains at tick {}",
            s.sim.tick_index().0
        );
    }
    let reports = s.sim.check_invariants(&s.world);
    assert!(reports.is_empty(), "{reports:?}");
    s.run(1200);
    assert_eq!(s.active_chunks(), 0, "scene did not settle");
    let after = s.census();
    let loam = s.id("loam");
    let sand = s.id("sand");
    assert_eq!(before.get(&loam), after.get(&loam), "loam");
    assert_eq!(before.get(&sand), after.get(&sand), "sand");
    assert_eq!(
        after.get(&gravel).copied(),
        Some(640),
        "poured 8 voxels x 80 ticks of gravel"
    );
    let reports = s.sim.check_invariants(&s.world);
    assert!(reports.is_empty(), "{reports:?}");
}

#[test]
fn a_sand_column_collapses_over_seconds_not_instantly() {
    let mut s = Scene::new(5);
    s.fill((-10, 0, -10), (10, 40, 10), "sand");
    s.run(2);
    let early = s.heights().iter().map(|&(_, h)| h).max().unwrap_or(0);
    s.run(10);
    let h = s.heights().iter().map(|&(_, h)| h).max().unwrap_or(0);
    assert!(
        h > 20,
        "after 0.6 s the column should still be tall, got {h}"
    );
    assert!(early >= h);
    let mut ticks = 12;
    while s.active_chunks() > 0 && ticks < 3000 {
        s.run(1);
        ticks += 1;
    }
    assert!(s.active_chunks() == 0, "never settled");
    let seconds = f64::from(ticks) * 0.05;
    eprintln!("40 voxel sand column collapsed in {seconds:.1} s");
    assert!((1.0..60.0).contains(&seconds), "{seconds} s");
}

fn cut(height: i32, name: &str) -> Scene {
    let mut s = Scene::new(11);
    s.fill((-40, 0, -20), (0, height, 20), name);
    s
}

/// `H_c = 4c/gamma tan(45 + phi/2)` of a vertical cut, from the material data (metres).
fn rankine_height_m(name: &str) -> f64 {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let m = reg
        .get(reg.id_of(name).expect("material"))
        .expect("material");
    let g = m.granular.as_ref().expect("granular");
    cw_sim_granular::props::rankine_vertical_cut_height_m(
        f64::from(g.cohesion_dry_pa),
        f64::from(m.density_kg_m3) * 9.81,
        f64::from(g.angle_of_repose_deg).to_radians(),
    )
}

#[test]
fn a_cohesive_cut_below_the_critical_height_stands_and_above_it_fails() {
    // Heights in voxels chosen at about 0.8 H_c and 1.2 H_c of the vertical cut (the voxel
    // face is seen as 87 degrees, which raises the threshold by about 10 %).
    for name in ["loam", "silt", "topsoil"] {
        let h_c = rankine_height_m(name);
        let low_cells = (0.8 * h_c * 10.0) as i32;
        let high_cells = (1.2 * h_c * 10.0).ceil() as i32 + 1;
        eprintln!("{name}: H_c {h_c:.2} m, cuts of {low_cells} and {high_cells} voxels");
        let mut low = cut(low_cells, name);
        let hash = low.world.content_hash();
        low.run(200);
        assert_eq!(
            low.world.content_hash(),
            hash,
            "{name}: a {low_cells} voxel cut must stand"
        );
        assert_eq!(low.active_chunks(), 0);
        assert_eq!(low.handle.stats().wedge_failures_total, 0);

        let mut high = cut(high_cells, name);
        let before = high.census();
        let hash_high = high.world.content_hash();
        high.run(40);
        assert_ne!(
            high.world.content_hash(),
            hash_high,
            "{name}: a {high_cells} voxel cut must fail"
        );
        assert!(high.handle.stats().wedge_failures_total > 0, "{name}");
        high.run(2000);
        assert_eq!(high.active_chunks(), 0, "{name}: debris did not settle");
        assert_eq!(
            high.census(),
            before,
            "{name}: mass conserved through the failure"
        );
        assert_eq!(high.handle.stats().grains, 0);
    }
}

#[test]
fn sand_poured_onto_water_sinks_by_swapping_places() {
    let mut s = Scene::new(9);
    s.fill((-15, 0, -15), (15, 20, 15), "water");
    s.pour((0.05, 4.0, 0.05), "sand", 6.0, 40);
    let water = s.id("water");
    let sand = s.id("sand");
    let before = s.census();
    s.run(600);
    assert_eq!(s.active_chunks(), 0, "did not settle");
    let after = s.census();
    assert_eq!(before.get(&water), after.get(&water), "water is conserved");
    assert_eq!(after.get(&sand).copied(), Some(240));
    // Sand is denser than water: it ends up under it.
    let mut top_sand = -1;
    let mut bottom_water = i32::MAX;
    for x in -15..15 {
        for z in -15..15 {
            for y in 0..30 {
                let m = s.world.get(VoxelPos::new(x, y, z)).material();
                if m == sand {
                    top_sand = top_sand.max(y);
                }
                if m == water {
                    bottom_water = bottom_water.min(y);
                }
            }
        }
    }
    assert!(
        top_sand < 8,
        "sand lies on the pool floor, highest at {top_sand}"
    );
    assert!(bottom_water >= 0);
    let reports = s.sim.check_invariants(&s.world);
    assert!(reports.is_empty(), "{reports:?}");
}

fn combined_hash(threads: usize) -> u64 {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("pool");
    pool.install(|| {
        let mut s = Scene::new(21);
        s.fill((-30, 40, -30), (-10, 60, -10), "sand");
        s.fill((20, 0, 20), (60, 22, 50), "loam");
        s.pour((0.0, 5.0, 0.0), "gravel", 6.0, 60);
        let mut h = 0u64;
        for t in 0..160 {
            s.run(1);
            if t % 20 == 0 {
                h = h.rotate_left(7) ^ s.sim.state_hash(&s.world);
            }
            if t == 80 {
                // A player-like edit in the middle of the simulation.
                s.world
                    .edit_sphere(cw_core::glam::Vec3::new(4.0, 1.0, 3.5), 1.2, |_, _| {
                        Voxel::AIR
                    });
            }
        }
        h ^ s.sim.state_hash(&s.world)
    })
}

#[test]
fn the_state_hash_is_independent_of_the_thread_count_and_repeatable() {
    let one = combined_hash(1);
    assert_eq!(one, combined_hash(1), "repeatable");
    assert_eq!(one, combined_hash(3), "3 threads");
    assert_eq!(one, combined_hash(8), "8 threads");
}

/// A planar slope of intact `name` soil rising at `slope` (tangent) along +x over 120 voxels,
/// 60 voxels wide, on the granite floor.
fn slope_scene(name: &str, slope: f64, moisture: f32) -> Scene {
    let mut s = Scene::new(7);
    s.handle
        .set_soil_moisture(std::sync::Arc::new(cw_sim::ConstantMoisture(moisture)));
    for x in -60..60 {
        let h = (f64::from(x + 60) * slope).round().max(1.0) as i32;
        s.fill((x, 0, -30), (x + 1, h, 30), name);
    }
    s
}

/// Voxels in the whole world volume plus grains in flight, per material (a saturated slope
/// sends debris far, possibly off the floor).
fn wide_matter(s: &Scene) -> BTreeMap<MaterialId, u64> {
    let mut m = BTreeMap::new();
    let b = s.world.bounds();
    for x in b.min.0.x..b.max.0.x {
        for z in b.min.0.z..b.max.0.z {
            for y in b.min.0.y..b.max.0.y {
                let v = s.world.get(VoxelPos::new(x, y, z));
                if !v.is_air() {
                    *m.entry(v.material()).or_insert(0u64) += 1;
                }
            }
        }
    }
    for g in s.handle.grains().iter() {
        *m.entry(g.material).or_insert(0) += 1;
    }
    m
}

/// Column heights of the middle of the slope (the cut ends and sides of the test block are
/// free faces that fail on their own).
fn middle(heights: Vec<((i32, i32), i32)>) -> Vec<((i32, i32), i32)> {
    heights
        .into_iter()
        .filter(|&((x, z), _)| (-50..0).contains(&x) && (-4..4).contains(&z))
        .collect()
}

#[test]
fn a_wet_slope_fails_where_the_dry_one_stands() {
    // Loam at 30 degrees: below its angle of repose (36), FS 1.7 dry. Saturated, the pore
    // pressure and the loss of capillary cohesion drive the infinite-slope FS below 1.
    let slope = 30.0_f64.to_radians().tan();
    let mut dry = slope_scene("loam", slope, 0.0);
    let before = middle(dry.heights());
    dry.run(200);
    let after = middle(dry.heights());
    let moved: Vec<_> = before
        .iter()
        .zip(&after)
        .filter(|(a, b)| a != b)
        .take(10)
        .collect();
    assert!(moved.is_empty(), "the dry slope moved: {moved:?}");

    let mut wet = slope_scene("loam", slope, 1.0);
    let before = middle(wet.heights());
    let matter = wide_matter(&wet);
    wet.run(200);

    assert_ne!(
        middle(wet.heights()),
        before,
        "the saturated slope did not move"
    );
    assert_eq!(wide_matter(&wet), matter, "matter is conserved");

    // Between the two: damp soil (field capacity, no pore pressure) stands.
    let mut damp = slope_scene("loam", slope, 0.5);
    let before = middle(damp.heights());
    damp.run(200);
    assert_eq!(
        middle(damp.heights()),
        before,
        "the damp slope must not move"
    );
}

/// A root field whose cohesion the test changes between ticks (a stand of plants dying).
struct DecayingRoots(std::sync::atomic::AtomicU32);

impl DecayingRoots {
    fn set(&self, pa: f32) {
        self.0
            .store(pa.to_bits(), std::sync::atomic::Ordering::Relaxed);
    }
}

impl cw_sim::RootCohesion for DecayingRoots {
    fn cohesion_pa_at_voxel(&self, _x: i32, _z: i32) -> f32 {
        f32::from_bits(self.0.load(std::sync::atomic::Ordering::Relaxed))
    }

    fn root_depth_m_at_voxel(&self, _x: i32, _z: i32) -> f32 {
        1.0
    }

    fn columns_signature(&self, _x0: i32, _z0: i32, _x1: i32, _z1: i32) -> Option<u64> {
        Some(u64::from(self.0.load(std::sync::atomic::Ordering::Relaxed)))
    }
}

#[test]
fn roots_hold_a_saturated_slope_until_they_decay() {
    // The saturated 30 degree loam slope of the test above slips when bare. Ten kilopascals of
    // root cohesion over the top metre carry it, and it fails again once the roots are gone.
    let slope = 30.0_f64.to_radians().tan();
    let mut s = slope_scene("loam", slope, 1.0);
    let roots = std::sync::Arc::new(DecayingRoots(std::sync::atomic::AtomicU32::new(0)));
    s.handle.set_root_cohesion(roots.clone());
    roots.set(10_000.0);
    let before = middle(s.heights());
    let matter = wide_matter(&s);
    s.run(200);
    assert_eq!(middle(s.heights()), before, "the rooted slope must stand");

    // The roots rot: a tenth of the strength is not enough.
    roots.set(0.0);
    s.run(200);
    assert_ne!(
        middle(s.heights()),
        before,
        "the slope fails once the roots are gone"
    );
    assert_eq!(wide_matter(&s), matter, "matter is conserved");

    // Control: the same bare slope from the start.
    let mut bare = slope_scene("loam", slope, 1.0);
    let before = middle(bare.heights());
    bare.run(200);
    assert_ne!(middle(bare.heights()), before);
}
