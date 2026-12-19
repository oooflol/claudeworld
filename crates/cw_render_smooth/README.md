# cw_render_smooth

Stage 1 of the smooth renderer: a sibling of `cw_render` that draws the voxel terrain as a triangle
mesh, selectable with `--renderer smooth` (and `--mesher surface_nets|dual_contouring`).

- **Responsibility:** mesh `VoxelWorld` chunks (Surface Nets or Dual Contouring on one shared dual
  grid), mesh the plan height field out to the horizon, and draw both with 3 shadow cascades, an
  MSAA main pass, sky, aerial perspective and ACES.
- **Public API:** `SmoothRenderer` (`new`, `set_mesher`, `sync_world[_budgeted]`, `set_far_terrain`,
  `render`, `end_frame`, `read_lit_image_srgb8`, `stats`), `MesherKind`, `SmoothStats`,
  `mesh_chunk`, `MaterialTable`.
- **Dependencies:** `cw_core`, `cw_data`, `cw_voxel`, `cw_render` (camera, settings, far terrain
  and timing types only), `wgpu`, `rayon`.
- **Not yet drawn:** water, smoke, dynamic boxes, point lights (Stages 2 and 3).

Both meshers share everything but the vertex placement: a blurred `[1, 2, 1]^3` density, one vertex
per sign-change cell, one quad per sign-change edge, the chunk mesh depends only on a 36^3 voxel
window so neighbouring chunks agree on their seams. The surface is the `-0.17` iso level of the
density, so the blur does not erode convex corners.
