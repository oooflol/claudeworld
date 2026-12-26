# ADR 0009: Voxels are the truth, smooth meshes are proxies keyed by a voxel signature

Status: accepted (2026-12-23, Round-5 Stage 3).

## Context

The smooth renderer draws trees as botanical species meshes, boulders as faceted rocks and debris
as boxes. Since Round 2 the botanical trees and the scatter props have been *render only*: a scatter
boulder had no voxels, so it could not be dug, did not collide and had no mass, and a felled tree
fell as a stack of grey `DynamicBox`es while its botanical mesh stood on. Stage 3 makes trees, logs
and boulders Eco-style destructible without giving up any of the machinery that already exists:
the conservation ledgers, collision, digging, the structural connectivity and overload model, fire
and determinism.

## Decision

### 1. One rule

**A tree, log or boulder exists as voxels.** Collision, digging, structural analysis, fire, mass
and the ledgers only ever see voxels. The nice mesh (botanical tree, faceted boulder) is a *render
proxy* that stands for a known set of voxels and is drawn only while those voxels are unchanged.
When they change, the proxy is either re-derived from the new voxels (a cut tree: new clip planes)
or dropped in favour of the Surface Nets mesh of the voxels themselves. No system decides physics
or ownership from a proxy. A proxy is never drawn for voxels that no longer exist.

### 2. Physical scatter boulders (voxel stamps)

- `ScatterRule.physical: Option<PhysicalProp { material, stamp: StampShape }>` (`scatter.ron`,
  `cw_data::scatter`). Validation: the material exists and is a `Solid`, the rule places boulders,
  and its smallest size is at least `MIN_PHYSICAL_SCALE` (0.5 m: a smaller stamp is a handful of
  voxels and reads as noise). Rules without `physical` stay render-only clutter.
- The stamp geometry lives in `cw_data::stamp` (`FacetedRock`: an icosphere direction field cut by
  per-variant planes, the polytope the renderer has always drawn). Worldgen stamps exactly the
  cells whose centre lies inside the transformed polytope, and the renderer draws the same polytope,
  so proxy and voxels agree to the tessellation (a few millimetres) plus half a voxel.
- **Authoritative placement is in worldgen.** `PlanChunkSource::props_in_chunk(cx, cz)` places the
  physical props of a chunk column from the *plan* (surface height, slope, water level, cliff mask,
  surface material), with a hash of `(seed, rule, cell)` and no voxel reads. It is a pure function
  of the seed, so every chunk a boulder overlaps stamps the identical boulder, and the app can
  recompute the list at any time (after a load, for drawing) without generating voxels.
- Stamping runs last in `generate_with_columns` (after trees, ores and caves): inside cells above
  the prop's ground row get the prop material; inside cells at or below it get it only where they
  are air (downhill fill). Boulders keep clear of water, cliff faces and tree trunks.
- Render-only clutter (shrubs, cobbles, talus pebbles, logs, snags) keeps its placement in
  `cw_render_smooth::scatter::collect_scatter`, which re-rolls on the surface height (anchor
  culling: dig the support and the item is gone). Physical rules are skipped there.

### 3. Proxy validity: the prop signature

The audit proposed "the anchor chunk's `chunk_signature` is unchanged since generation". That is
too coarse (any edit anywhere in the 3.2 m chunk would drop the boulder) and too weak (a boulder
spans up to 8 chunks; a saved, already-dug chunk has no "generation" baseline). We use the same
invariant at the granularity of the prop instead: **a physical prop is intact iff every voxel cell
inside its polytope is solid, and every such cell above its ground row holds the prop material.**
This is checkable from the current voxels and the `PropSpawn` alone (no baseline, survives saves),
and it is exactly "the voxels the proxy stands for are unchanged" (mining one voxel, or replacing
it by another material, breaks it).

- The renderer evaluates it in the chunk mesh job of every chunk the prop overlaps. While intact,
  the chunk mesher treats the prop's inside cells as air (the proxy draws them; no blobby double
  surface) and the faceted mesh is drawn.
- When a job finds that a prop's state changed, every chunk the prop overlaps is queued again, so
  all of them switch to the carved voxel mesh in the same sync: the proxy is gone in the same frame
  the voxels show. Test: `digging_half_a_physical_boulder_swaps_the_proxy_for_voxels`.

### 4. Bodies, trees and logs

- `cw_physics::BodyState::voxel_signature`: an FNV hash of the body's sorted voxels (cells and
  raw values), computed once when a body is built and on every edit (`dig_sphere` rebuilds the
  pieces). Renderer caches key on it.
- `cw_sim_structural` emits `SimEvent::BodyDetached { body, source_cells }` when a cluster becomes a
  body, and publishes it in the view's report queue. It never knows about trees.
  A severed wooden cluster takes the canopy that hangs only from it, up to `MAX_BODY_VOXELS` in
  all, so a big tree (a 15 m oak is ~170 k voxels) detaches as one body. Canopy-permeable solids
  are not terrain colliders for bodies (leaves cannot hold up a branch, nor stop a falling crown):
  a felled tree comes to rest on wood, rock and soil, not hung up in its neighbours' leaves.
  Each consumer of the reports (inventory, proxy resolver) subscribes its own queue.
- Two generic ports on the event bus, both handled by the structural subsystem:
  `KeepBody { body }` (the body is an object, not debris: it is not re-voxelised when it sleeps;
  at most `StructuralConfig::max_kept_bodies` = 64, the oldest beyond the cap return to the voxel
  grid as before) and `TakeBody { body, request, max_mass_g }` (removes a body whose mass is at most
  the limit and reports its voxels, so the inventory receives exactly that mass). `DigBody` gains a
  `request` id and its removed voxels are reported the same way, so chopping a log credits the
  chips to the inventory.
- `cw_game::felling`: a tool with `chop_radius_m` (data, `tools.ron`) digs a sphere of that radius
  of the hit voxel's material instead of its footprint (axe strokes on a trunk); on a body it emits
  `DigBody`. `LogItem` is the pickup of a body whose voxel mass (count × `voxel_mass_mg` of each
  material) is at most `carry.max_carry_kg`; it is credited to the inventory material by material.
- `cw_app::ProxyResolver` maps bodies to appearances:
  - a body that came from a `BodyDetached` whose `source_cells` contain the trunk base column of
    a tree proxy, and whose voxels are ≥ 90 % materials of that species (trunk, foliage, fruit), is
    `BodyAppearance::Tree { species, seed, keep: [lo_m, hi_m] }`: the species mesh in the tree's
    own model frame (anchor + yaw at detach time, carried by the body pose), clipped to the slab of
    heights the body's voxels span. The standing tree becomes a stump (the same mesh clipped to
    `[0, cut]`). Splitting a log (`DigBody`) narrows `keep` per piece; a piece that does not contain
    the trunk axis (a branch) falls back to `Voxels`. The resolver asks for `KeepBody` on tree
    bodies so a felled log stays a log.
  - anything else is `BodyAppearance::Voxels`: the Surface Nets mesh (`mesh_chunk_lod`) of the body
    grid, cached by `voxel_signature`. Until its mesh exists the body is drawn as its boxes.
- `cw_render_smooth::set_bodies(&[BodyInstance { pose, prev_pose, appearance }])` replaces the
  `DynamicBox` path for debris. Tree bodies draw the species LOD 0/1 mesh with two model-space clip
  planes into the G-buffer and shadow cascades 0/1, motion vectors from `prev_pose`, and an
  end-grain cap at each cut plane (a disc sized from the species' trunk profile at that height,
  procedural growth rings, the trunk material's colour).

### 5. Budgets and determinism

- Simulation: unchanged caps (`MAX_BODY_VOXELS`, structural budgets); ≤ 64 kept bodies.
- Rendering: body mesh rebuilds are budgeted at ≤ 2 ms per frame (measured with a clock, at least
  one per frame so a backlog drains); the prop intact checks run inside the existing budgeted mesh
  jobs (a boulder of 1.6 m reads ≤ 4 k voxels).
- Determinism: placement is a pure hash of the seed; bodies keep rapier's per-platform determinism;
  the resolver only reads published state and never feeds back into the simulation except through
  the `KeepBody`/`TakeBody`/`DigBody` events, which are ordinary, ordered inputs like any edit.
  Test: the same seed and edit script give identical body ids, poses and `state_hash`.

## Consequences

- Chunk content hashes change wherever a physical boulder is stamped (worldgen goldens re-recorded).
- A boulder is mass: ~2.7 t for a 1.2 m granite rock; digging it yields granite, and undermining it
  can drop it as a body (it then draws as `Voxels`, not faceted).
- The species mesh of a felled tree is the species' representative mesh (the same one the standing
  tree drew), not a mesh of its exact voxels; the cut planes follow the voxels. Branches cut off a
  log are drawn from their voxels.
- Kept bodies beyond the cap, and every body that is re-voxelised, return to the voxel grid; wood in
  the grid is excluded from the smooth chunk mesh (trees draw it), so a re-voxelised log is not
  drawn in smooth mode. Wood laid by hand carries `PLACED_STATE_BIT` and is drawn (R11 stage 5). Persisting world-voxel logs as proxies is future work.
