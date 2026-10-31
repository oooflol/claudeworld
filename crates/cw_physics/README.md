# cw_physics

Rigid-body debris on rapier3d (PLAN section 5, subsystem 10). Wraps rapier so no other crate sees its types. Depends on `cw_core`, `cw_data`, `cw_voxel`, `rapier3d`, `rustc-hash`, `thiserror`.

**Public API**
- `PhysicsWorld`: `add_body(voxels, linvel, angvel, registry) -> BodyId`, `step(dt_s)`, `sync_terrain(world, is_solid, wanted_chunks, tick)`, `footprint_chunks(id, lookahead_s, margin_m)`, `state(id)` / `states()` (`BodyState`: pose, previous pose, velocities, sleeping, mass, radius), `local_boxes(id)` (body-local greedy boxes for drawing), `body_voxels(id)`, `plan_revoxelise(id, is_free) -> Placement`, `remove_body(id)`, `set_body_enabled`, `set_velocity`, `take_impacts()` (`Impact`: body, point, energy lost in one step), `stats()`, `state_hash()` (covers voxel content).
- Editing bodies: `raycast_bodies(origin, dir, max) -> BodyPick`, `grid(id) -> Arc<BodyGrid>` (occupancy grid with `raycast`, shareable for picking), `dig_sphere(id, local_centre_m, radius_m, registry) -> BodyDig` (removes the covered voxels, splits the rest into 6-connected components; a body in one piece keeps its id, several pieces get fresh ascending ids with the parent's velocity at their own centre of mass).
- `greedy_boxes(dims, labels)`: greedy box merging of a labelled cell grid. `chunk_boxes`, `chunk_signature`: terrain collider input and edit detection (chunk version).
- `place_voxels(...)`: the rounding / nearest-free-cell rule used by re-voxelisation (see below).
- Constants with sources: `GRAVITY_M_S2`, `FRICTION_COEFFICIENT`, `RESTITUTION_COEFFICIENT`, `ANGULAR_DAMPING_PER_S`, `SLEEP_AFTER_S`, `SUBSTEPS_PER_TICK`, `MAX_COLLIDER_BOXES`, `MAX_BODY_VOXELS`.

**Model**
- A body keeps its voxels (exact `Voxel` values) in body-local cells. Mass, centre of mass and inertia are summed from greedy boxes merged per material (one density per box), so they are exact for the voxel content. The collider is the compound of those boxes, or the convex hull of their corners when there are more than `MAX_COLLIDER_BOXES` (a superset of the body, so a body resting on its hull never overlaps terrain).
- Terrain colliders: one static compound of greedy-merged boxes per chunk (voxels for which the caller's `is_solid` holds), built on demand for the chunks `sync_terrain` is asked for, cached with the chunk's edit version as signature (an edit rebuilds it) and dropped after `TERRAIN_KEEP_TICKS` unused ticks. Unloaded chunks get none.
- Re-voxelise: every voxel goes to the cell its rotated centre falls into; a taken or blocked cell (terrain, another voxel of the body, caller-defined) sends it to the nearest free cell (fixed search order within 12 voxels). All voxels are placed or none, so voxels are never lost.
- Rapier runs `SUBSTEPS_PER_TICK` steps per tick with CCD, in an anchored frame (positions relative to a 64 m grid point near the first body) to keep f32 precision far from the origin. `enhanced-determinism`, no `parallel`; bodies and chunks are iterated in sorted order.

**Tests:** mass = density x volume, fall / rest / sleep, hull collider for noisy bodies, re-voxelisation places every voxel once in a free cell, determinism (two identical runs hash equally), impact energy and position, greedy merging properties, placement rules.
