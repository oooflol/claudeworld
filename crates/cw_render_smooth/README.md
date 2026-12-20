# cw_render_smooth

Stage 1 of the smooth renderer: a sibling of `cw_render` that draws the voxel terrain as a triangle
mesh, selectable with `--renderer smooth` (and `--mesher surface_nets|dual_contouring`).

- **Responsibility:** mesh `VoxelWorld` chunks (Surface Nets or Dual Contouring on one shared dual
  grid), mesh the plan height field out to the horizon, and draw both with 3 shadow cascades, a
  main pass without MSAA, sky, aerial perspective and ACES.
- **Public API:** `SmoothRenderer` (`new`, `set_mesher`, `sync_world[_budgeted]`, `set_far_terrain`,
  `set_dynamic_boxes`, `set_water_grid`, `set_water_state`, `set_point_lights`, `render`,
  `end_frame`, `read_lit_image_srgb8`, `stats`), `MesherKind`, `SmoothStats`,
  `mesh_chunk`, `mesh_chunk_lod`, `MaterialTable`, `frustum::Frustum`.
- **Dependencies:** `cw_core`, `cw_data`, `cw_voxel`, `cw_render` (camera, settings, far terrain
  and timing types only), `wgpu`, `rayon`.
- **Not yet drawn:** smoke.

Both meshers share everything but the vertex placement: a blurred `[1, 2, 1]^3` density, one vertex
per sign-change cell, one quad per sign-change edge, the chunk mesh depends only on a 36^3 voxel
window so neighbouring chunks agree on their seams. The surface is the `-0.17` iso level of the
density, so the blur does not erode convex corners.

**Level of detail (Stage 2A):** `mesh_chunk_lod(.., lod)` meshes the same dual grid with cells of
`2^lod` voxels (10/20/40/80 cm, box-averaged density, blurred only for lod 0 and 1). The renderer
picks the level from the horizontal camera distance (36 / 76 / 132 m, +-8 m hysteresis), re-meshes
at most 64 chunks per sync when the camera moves, and hides cracks between levels with boundary
skirts (`append_boundary_skirts`, `0.65 * stride` voxels deep). The main pass and the three shadow
cascades cull chunk boxes against `Frustum` planes (Gribb-Hartmann).

**Instanced trees (Stage 2B):** `SmoothRenderer::set_trees(&[SmoothTreeInstance])` draws trees from
0 to 900 m. Two archetypes (broadleaf, conifer) times three levels (under 90 m, 90 to 300 m, 300
to 900 m) are built procedurally at startup (`trees::build_tree_mesh`) and drawn instanced: at most
6 draw calls in the main pass, 4 per shadow cascade (levels 0 and 1 cast shadows). The vertex
shader deforms the unit mesh per instance; `smooth_trees.wgsl` is appended to the terrain shader so
trees share its lighting. In world mode `set_exclude_trees(registry, true)` leaves wood, foliage and
berry voxels (by material tag) out of the terrain meshes. The main pass no longer uses MSAA
(measured: about 1.3 ms of the main pass, not the 16 ms assumed).

**Water, boxes, point lights (Stage 3A):** one transparent water pass (`smooth_water.wgsl`) runs
after the opaque passes, depth tested against a copy of the opaque depth buffer (so it knows the
water column and absorbs with Beer-Lambert), with Fresnel sky reflection, a sun glint, flow-advected
ripples, shore and fast-flow foam, cascaded shadows and aerial perspective. Three sources feed it:
chunk water meshes (`mesh_chunk_water_lod`: exposed liquid tops at the chunk's LOD), the far water
mesh (`far_mesh::FarMesh`: terrain stays at bare `height_m`, water at `water_level_m`), and the
hydro grid (`set_water_grid`), drawn vertex-pulled from the simulation's GPU buffers with no
readback, in a window of at most 512 x 512 patches around the camera. `DynamicBox`es are one
instanced unit-cube draw (`dynamic.rs`), cast into cascades 0 and 1, and share the terrain's
lighting (`shade_surface`). Up to 64 point lights add to terrain, trees and boxes.

## Goal Stage 1 (performance)

- Chunk meshes are batched per 4 x 4 x 4 chunk region (CPU meshes stay per chunk; a region is
  re-merged and re-uploaded when any of its chunks changes), so a frame draws ~100-200 regions.
- The far terrain is a 4-ring clipmap (`far_mesh`: 4/8/16/32 m cells out to 256/640/1536 m/world
  edge) in 4 quadrant tiles per ring, rebuilt when the camera moves 32 m; ring borders are stitched.
- Shadow cascades 1 and 2 are cached (`cascade_cache`): re-rendered when the sun, their slice,
  trees/boxes or terrain inside change, at most one per frame; cascade 0 is drawn every frame.
- `CW_SMOOTH_SKIP=far,water,hydro,depthcopy,sky,trees,chunks` leaves passes out for profiling.
