//! The scan memo: a chunk whose last scan found nothing to do is not scanned again until
//! something the scan reads has changed.
#![allow(clippy::expect_used)] // test helpers, not `#[test]` functions

use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::rng::Pcg32;
use cw_data::MaterialRegistry;
use cw_sim::{ConstantMoisture, ConstantRootCohesion, RootCohesion, SoilMoisture};
use cw_sim_granular::props::Props;
use cw_sim_granular::scan::{Scratch, scan_chunk_memo};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};

/// A field that cannot fingerprint itself.
struct Opaque;

impl SoilMoisture for Opaque {
    fn saturation_at_voxel(&self, _x: i32, _z: i32) -> Option<f32> {
        Some(0.2)
    }
}

struct Scene {
    world: VoxelWorld,
    props: Props,
    scratch: Scratch,
    loam: Voxel,
}

impl Scene {
    /// A flat 6.4 m square slab of loam, two chunk layers thick, on granite.
    fn new() -> Self {
        let reg = MaterialRegistry::load_bundled().expect("bundled materials");
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(-200, -200, -200),
            VoxelPos::new(200, 200, 200),
        ));
        let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
        let loam = Voxel::from_material(reg.id_of("loam").expect("loam"));
        world.fill_box(
            VoxelPos::new(-100, -64, -100),
            VoxelPos::new(100, -32, 100),
            granite,
        );
        world.fill_box(
            VoxelPos::new(-100, -32, -100),
            VoxelPos::new(100, 0, 100),
            loam,
        );
        Self {
            world,
            props: Props::new(&reg),
            scratch: Scratch::default(),
            loam,
        }
    }

    /// Scans the chunk below the surface (layer `y = -1`) with a memo; returns whether the
    /// scan was skipped, whether it was stable, and the key to remember.
    fn scan(
        &mut self,
        field: Option<&dyn SoilMoisture>,
        stable_at: Option<u128>,
    ) -> (bool, bool, Option<u128>) {
        self.scan_with_roots(field, None, stable_at)
    }

    /// [`Scene::scan`] with a root cohesion field.
    fn scan_with_roots(
        &mut self,
        field: Option<&dyn SoilMoisture>,
        roots: Option<&dyn RootCohesion>,
        stable_at: Option<u128>,
    ) -> (bool, bool, Option<u128>) {
        let mut rng = Pcg32::from_seed(1);
        let (r, key) = scan_chunk_memo(
            &self.world,
            &self.props,
            ChunkPos::new(0, -1, 0),
            &mut self.scratch,
            &mut rng,
            0.7,
            field,
            roots,
            stable_at,
        );
        (r.skipped, r.is_stable(), key)
    }
}

#[test]
fn an_unchanged_stable_chunk_is_skipped_and_a_change_nearby_scans_it_again() {
    let mut s = Scene::new();
    let (skipped, stable, key) = s.scan(None, None);
    assert!(!skipped && stable, "a flat slab is stable");
    assert!(key.is_some());
    assert_eq!(s.scan(None, key), (true, true, key), "same inputs: skipped");

    // An edit in a neighbouring chunk within the reach of the face test.
    s.world.set(VoxelPos::new(40, 5, 3), s.loam);
    let (skipped, _, key2) = s.scan(None, key);
    assert!(
        !skipped,
        "a change in a neighbour chunk invalidates the memo"
    );
    assert_ne!(key, key2);
    assert!(s.scan(None, key2).0);

    // An edit far away (more than the reach) does not.
    let (_, _, key3) = s.scan(None, key2);
    s.world.set(VoxelPos::new(150, 5, 150), s.loam);
    assert!(
        s.scan(None, key3).0,
        "a distant change leaves the memo valid"
    );

    // Removing and re-inserting a neighbour chunk (its version restarts) invalidates it.
    let (_, _, key4) = s.scan(None, key3);
    let neighbour = ChunkPos::new(1, -1, 0);
    let chunk = s.world.remove_chunk(neighbour).expect("loaded");
    s.world.insert_chunk(neighbour, chunk);
    assert!(
        !s.scan(None, key4).0,
        "a replaced chunk invalidates the memo"
    );
}

#[test]
fn the_memo_follows_the_moisture_field() {
    let mut s = Scene::new();
    let wet = ConstantMoisture(0.9);
    let (_, stable, key) = s.scan(Some(&wet), None);
    assert!(stable);
    assert!(s.scan(Some(&wet), key).0, "same field: skipped");
    assert!(
        !s.scan(Some(&ConstantMoisture(0.7)), key).0,
        "another saturation scans again"
    );
    assert!(!s.scan(None, key).0, "no field is another input");
    // A field that cannot fingerprint itself is never cached.
    let (_, stable, key) = s.scan(Some(&Opaque), None);
    assert!(stable);
    assert_eq!(key, None);
}

/// A root field that cannot fingerprint itself.
struct OpaqueRoots;

impl RootCohesion for OpaqueRoots {
    fn cohesion_pa_at_voxel(&self, _x: i32, _z: i32) -> f32 {
        1000.0
    }
}

#[test]
fn the_memo_follows_the_root_field() {
    let mut s = Scene::new();
    let roots = ConstantRootCohesion(5000.0, 1.0);
    let (_, stable, key) = s.scan_with_roots(None, Some(&roots), None);
    assert!(stable && key.is_some());
    assert!(
        s.scan_with_roots(None, Some(&roots), key).0,
        "same roots: skipped"
    );
    assert!(
        !s.scan_with_roots(None, Some(&ConstantRootCohesion(2500.0, 1.0)), key)
            .0,
        "weaker roots scan again"
    );
    assert!(
        !s.scan_with_roots(None, None, key).0,
        "no roots is another input"
    );
    let (_, stable, key) = s.scan_with_roots(None, Some(&OpaqueRoots), None);
    assert!(stable);
    assert_eq!(
        key, None,
        "a field that cannot fingerprint itself is never cached"
    );
}
