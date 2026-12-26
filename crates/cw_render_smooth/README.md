# cw_render_smooth

Stage 1 of the smooth renderer: a sibling of `cw_render` that draws the voxel terrain as a triangle
mesh, selectable with `--renderer smooth` (and `--mesher surface_nets|dual_contouring`).

- **Responsibility:** mesh `VoxelWorld` chunks (Surface Nets or Dual Contouring on one shared dual
  grid), mesh the plan height field out to the horizon, and draw both with 3 shadow cascades, a
  main pass without MSAA, a physical atmosphere, auto exposure and AgX.
- **Public API:** `SmoothRenderer` (`new`, `init_species`, `set_tree_tier`, `set_mesher`, `sync_world[_budgeted]`, `pump_meshing`, `set_far_terrain`,
  `set_dynamic_boxes`, `set_fauna`, `set_water_grid`, `set_water_state`, `set_cloud_weather`, `cloud_data`,
  `set_cloud_data`, `set_point_lights`, `render`,
  `end_frame`, `read_lit_image_srgb8`, `reset_history`, `read_atmosphere`, `stats`), `CloudWeather`, `WEATHER_SIZE`,
  `coverage_byte`, `celestial::{key_light, cloud_light, night_sky, moon_direction, KeyLight, NightSky}`,
  `lights::{PointLight, MAX_POINT_LIGHTS, attenuation, flicker}`, `MesherKind`, `SmoothStats`, `TreeDetailTier`,
  `mesh_chunk`, `mesh_chunk_lod` (generic over `cw_voxel::VoxelRead`), `MaterialTable`, `chunk_mirror::{ChunkMirror, MirrorView}`, `mesh_worker::{MeshWorker, MeshJob, MeshResult, MeshContext}`, `frustum::Frustum`, `far_worker::{FarJob, FarWorker, FarPoll}`, `fauna::{FaunaInstance,
  Rig, pose, solve_2bone_ik, stride_m, mesh::build_mesh}`.
- **Dependencies:** `cw_core`, `cw_data`, `cw_flora`, `cw_voxel`, `cw_render` (camera, settings, far terrain
  and timing types only), `wgpu`, `rayon`, `rustc-hash`, `png` (scan PNGs), `texpresso` (BC encode / decode of
  the scan sets).
- **Atmosphere (S1B):** `atmos.rs` + `smooth_atmos.wgsl` implement Hillaire 2020: transmittance and
  multi-scatter LUTs (built once), a per-frame cloud-free 192 x 108 sky view LUT, a 32^3 aerial perspective froxel LUT (replaces every hand-tuned fog formula) and
  a 1-workgroup L2 spherical harmonics pass (sky ambient + sun colour). `exposure.rs` +
  `smooth_exposure.wgsl`: 64-bin log-luminance histogram, trimmed mean, eased adaptation; the
  resolve pass multiplies the adapted exposure in before AgX. Scene shaders write unexposed HDR.
- **Grounding (S2A):** the opaque passes write four targets (direct light, motion, octahedral
  normal as `Rg16Float`, ambient light). `gtao.rs` + `smooth_gtao.wgsl`: a half-resolution GTAO
  occludes the ambient light only; a composite pass upsamples it (depth and normal aware), adds a
  12-step screen-space contact shadow to the direct light only, and applies the aerial
  perspective once for every opaque pixel. Far clipmap vertices carry 8 baked horizon bytes
  (`far_mesh::horizon_bytes`, second vertex stream, `vs_far`) that shadow terrain beyond the last
  cascade. The sky pass draws the clear sky; the volumetric clouds are composited over the frame.
- **Smoke:** `set_smoke_grid` binds the atmosphere window; `smooth_smoke.wgsl` marches it after the water pass.
- **Machines:** `machines::{machine_mesh, pipe_mesh}` build a shape per machine role and the pipe between two machines as `MicroDeviceMesh`es in metres, drawn by `set_micro_devices`; `set_plumes(&[plumes::Plume])` draws their smoke and steam (at most 16) in the smoke pass.

Both meshers share everything but the vertex placement: a blurred `[1, 2, 1]^3` density, one vertex
per sign-change cell, one quad per sign-change edge, the chunk mesh depends only on a 36^3 voxel
window so neighbouring chunks agree on their seams. The surface is the `-0.17` iso level of the
density, so the blur does not erode convex corners.

**Level of detail (Stage 2A):** `mesh_chunk_lod(.., lod)` meshes the same dual grid with cells of
`2^lod` voxels (10/20/40/80 cm, box-averaged density, blurred only for lod 0 and 1; a coarse cell's
materials are its voxel majority with exposed voxels counted `stride^2` times, so a thin soil is not
outvoted by the rock under it). The renderer picks the level from the horizontal camera distance
(32 / 64 / 112 m, +-6 m hysteresis; level 3 runs to the streaming edge, 144 m in world mode) and hides
cracks between levels with boundary skirts (`append_boundary_skirts`, `0.65 * stride` voxels
deep). The main pass and the three shadow cascades cull chunk boxes against `Frustum` planes
(Gribb-Hartmann).

**Sync (async meshing):** chunks are meshed off the main thread. The renderer keeps its own
copy-on-write copy of the loaded chunks (`chunk_mirror::ChunkMirror`, `Arc` slots in 4^3-chunk
shards, updated from `take_dirty_chunks`); a job reads an immutable `MirrorView` (one `Arc` clone),
so the simulation can edit the world while the workers mesh. `mesh_worker::MeshWorker` runs
`cores - 2` threads that take `MeshJob`s (terrain, water, cover, scatter of one chunk) in
submission order and send `MeshResult`s back; jobs are pure, so a worker gives exactly what
`MeshJob::run` gives in place. Each job carries a generation: a result is stored only if it is the
newest job of its chunk and the chunk was not unloaded since (an edit queues the chunk again and
its next job supersedes the old one). A budgeted sync takes finished results, then pops the
`DirtyQueue` and submits jobs until about 48 ms of work per thread is queued, within half the
budget; a frame without the world (`pump_meshing`) does the same from the mirror. The unbudgeted
`sync_world` meshes everything and waits for every job (tests, `--lab`, screenshots stay
deterministic and identical to meshing in place).

The `DirtyQueue` (`dirty_queue.rs`) is a `BTreeSet` of (8 m priority bucket, chunk): the priority is
the 3D distance, except that beyond 12 m a chunk in the 60 degree view cone counts 0.3 of the
distance past 12 m (the ground under the feet first, then what the camera looks at, then the rest;
ties in chunk order). It is re-bucketed in slices when the camera crosses an 8 m cell or turns by
more than about 23 degrees. When the camera enters another chunk column the meshed chunks are
checked for a level change over 8 syncs. Trivial chunks (no surface) are never queued, and chunks
the streamer unloads free their meshes at once. Before a job is made, `uniform_skip::surely_empty`
checks the chunk's bricks and the neighbour voxels the mesher window reads at that level: a chunk of
one solidity (no liquid, no cover) whose halo has the same solidity is recorded empty in
microseconds. While more than 16 chunks are queued or in flight, a chunk without any mesh that
wants level 0 or 1 is first meshed at level 2 (40 cm, no cover or scatter) and its full level is
queued behind it. Region buffers are rebuilt in priority order in the rest of the budget (at least
one per sync); the others wait for the next sync.

**Instanced trees (Stage 2B):** `SmoothRenderer::set_trees(&[SmoothTreeInstance])` draws trees from
0 to 900 m. Two archetypes (broadleaf, conifer) times three levels (under 90 m, 90 to 300 m, 300
to 900 m) are built procedurally at startup (`trees::build_tree_mesh`) and drawn instanced: at most
6 draw calls in the main pass, 4 per shadow cascade (levels 0 and 1 cast shadows). The vertex
shader deforms the unit mesh per instance; `smooth_trees.wgsl` is appended to the terrain shader so
trees share its lighting. In world mode `set_exclude_trees(registry, true)` leaves wood, foliage and
berry voxels (by material tag) out of the terrain meshes, except voxels that were laid by hand
(`Voxel::is_placed`): a hut of logs is meshed like any other solid. A cell with a placed solid keeps
a density of at least `PLACED_DENSITY`, so walls and posts one voxel thick survive the blur. The main pass no longer uses MSAA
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
lighting (`shade_surface`). Point lights add to terrain, trees and boxes (see Night below).

**Night, moon and local lights (R7):** `celestial.rs` holds a deterministic moon ephemeris
(`moon_direction`), the directional key light (`key_light`: the sun by day, the cool moon by night,
handed over at `HANDOFF_SUN_Y` where both are zero so the cascades never jump; `cloud_light` for the
clouds) and `night_sky` (stars and Milky Way, moon disk, moonlit sky glow). `lights.rs` picks the
nearest `MAX_POINT_LIGHTS` (32) lights that reach the view frustum, bakes their flicker on the CPU
and packs them with `1 / radius^2` for a windowed inverse-square `attenuation`; terrain, wood and
water get a GGX highlight from them, foliage and grass a wrapped and back-lit diffuse. The water
pass compiles its night shading out by day (`NIGHT_FX` pipeline variant). Auto exposure uses a
darker key under a dim scene so the night stays dark, and the resolve applies a Purkinje shift
(dim pixels desaturate towards blue, lamp light keeps its colour) once the eye is dark adapted.

## Procedural fauna (`fauna.rs`, `fauna/mesh.rs`, `fauna/gpu.rs`)

Animals are articulated quadrupeds built entirely from the `anatomy` group of `animals.ron`
(no species is named in code). `Rig::new` derives bind-pose joints (18 bones: pelvis, chest,
neck, head, two tail bones, and upper and lower segment and foot per leg), leg lengths that
always reach the ground, and linear colours. `mesh::build_mesh` lofts closed parts with
Catmull-Rom stations and rounded caps (torso with tucked waist and deep chest, neck, head with
a tapered muzzle, eyes, cupped ears, tail, legs, feet, optional branching antlers). Every part
is watertight, its winding is checked against its signed volume, and its normals are
area-weighted face averages. Vertices carry countershaded colour (coat, belly, accent rump and
tail markings, dark extremities), baked crease occlusion, two bones with a weight and a fur
amount. There are near (about 5k triangles) and far (about 1.3k triangles) meshes. `pose`
places the feet by footfall pattern (walk, trot, bound, hop by `GaitKind` and Froude speed,
blended): each foot is planted during stance and lifted on a sine swing, the trunk drops as
far as reach requires, and `solve_2bone_ik` bends each leg (front joints forward, hocks back).
There is also spine flex, a body arc when bounding, a head nod, breathing, an idle head turn,
a bisection-solved grazing neck and tail motion. Feet stand on the ground plane given by
`FaunaInstance::ground_slope`. `FaunaGpu` keeps gait phase and the previous pose per animal
(for motion vectors). It poses up to 256 animals that are visible in the view or in cascades 0
and 1, writes their bone palettes (current and previous, 3 x 4 floats per bone) to one storage
buffer, and draws one instanced draw per species mesh into the G-buffer (`smooth_fauna.wgsl`:
fur streaks and grain, individual blotches, velvet rim sheen) and into cascades 0 and 1
(`smooth_fauna_shadow.wgsl`). Cascade 1 shares the dynamic-caster overlay with the boxes.
`examples/fauna_preview.rs` renders a CPU contact sheet of every species and pose.

## Goal Stage 1 (performance)

- Chunk meshes are batched per 4 x 4 x 4 chunk region (CPU meshes stay per chunk; a region is
  re-merged and re-uploaded when any of its chunks changes), so a frame draws ~100-200 regions.
- The far terrain is a 4-ring clipmap (`far_mesh`: 4/8/16/32 m cells out to 384/640/1536 m/world
  edge) in 4 quadrant tiles per ring, rebuilt when the camera moves 32 m; ring borders are stitched.
  Each rebuild also bakes per-ring 256 x 256 surface textures (`far_surface`: baked normals with
  erosion detail, a material pair per texel, forest canopy density; 2 MiB) that `fs_far` samples.
  Rebuilds run on a dedicated thread (`far_worker`: a pure `FarJob { centre_m, data }` ->
  `FarClipmap`, one-slot latest-wins), requested at 0.75 x 32 m one rebuild distance ahead in the
  direction of travel; the result is uploaded at most 8 MB a frame (tiles as new buffers, the
  surface into the set not drawn of the double-buffered textures) and swapped in whole: tiles,
  `far_set` (frame uniform `lights_info.y`) and `far_changed` in one frame. `fs_far` dither-fades over a 7 m band inside the loaded columns instead of a hard `discard`
  (`fs_chunk` stays discard-free).
- **Seamless voxel-to-far seam (R7 Stage 1).** Ring 0 reaches 384 m and, given a
  `SurfaceSampler` (`set_far_surface_sampler`; world mode passes the generator's surface height),
  follows the box-filtered generator surface (cliff terraces and benches) instead of the smooth plan
  out to 272 m, blending back to the plan by 368 m so the ring-1 stitch is unchanged (`far_relief`;
  mesh 3 x 3 taps per 4 m vertex, surface texture 2 x 2 taps per texel). The nearest ring's
  material texture reads the ground grid (`FarTerrainData::ground_material`: soil, snow or rock
  without canopies and tall cover), the material the voxel ground shows. `seam_field` keeps a
  192 x 192 column chamfer distance to the unloaded columns around the streaming centre and the
  far height grid of the drawn clipmap in one storage buffer (binding 24). Regions within 23 m of
  the unloaded edge get offset flag `w = -1`: their vertices morph toward the far height over the
  outer 20 m (`seam_morph`: weight `1 - smoothstep(0, 20, d)`, damped where the far surface is
  more than 9 to 16 m away so cliffs and overhangs never fold), zero inside. The far surface dips
  0.45 m under the loaded columns and its dither keep fades over 3 to 12 m. `shade_ground` uses the
  photoscan sets on the far terrain out to 200 m (fading by 340 m) and adds its hill-scale terms
  only past 200 m, so both sides of the seam share the voxel look.
- Shadow cascades 1 and 2 are cached (`cascade_cache`): re-rendered when the sun, their slice,
  trees/boxes or terrain inside change, at most one per frame (a sun that glides with the day
  redraws them only every `SUN_DRIFT`, 1.2e-3 rad; a jump beyond `SUN_JUMP` at once); cascade 0 is drawn every frame.
- `CW_SMOOTH_SKIP=far,water,hydro,depthcopy,sky,trees,chunks` leaves passes out for profiling.

## Goal Stage 3 (botanical trees and ground cover)

- **Botanical trees (`botanical.rs`, `foliage_tex.rs`):** `init_species(&PlantRegistry, &MaterialRegistry)`
  grows two seeded `cw_flora` skeletons per species with a morphology (growth 0.85, normalised by
  the skeleton height) and meshes them at LOD 0 (under 55 m) and LOD 1 (to 200 m); LOD 2 (to 900 m)
  keeps the Stage 2B silhouettes. Wood is tapered tubes (8/6/5 sides by order, root flare 0.4 m
  below ground); foliage is alpha-tested leaf-sprig cards at terminal shoots with canopy normals
  (60 % outward) and inner-crown darkening. Procedural sprig styles (broadleaf, slender,
  needles, drooping, spray; see the R6 Stage 1 section for the understory layers) are painted once on the CPU (256 x 256, 512 x 512 for hero, coverage-preserving
  mips) and picked from `PlantMorphology` numbers only (`foliage_tex::leaf_style`). Wind sways
  branches and flutters leaf tips; cards cast alpha-tested cascade shadows (LOD 0 and 1).
- **Tiers:** `TreeDetailTier::Game` (Tier B, default) and `Hero` (Tier C: 12/8-sided wood with bark
  ridges, 12 to 18 cards per cluster, 512 px sprigs). `--tree-tier game|hero`, live in the Debug
  and Lab panels (`set_tree_tier` rebuilds meshes and texture). `botanical.rs` holds the mesh
  builder and its GPU buckets next to `trees.rs`, which keeps the instance and LOD routing.
- **Ground cover (`ground_cover.rs`, `smooth_cover.wgsl`):** while a chunk at LOD 0 or 1 is meshed,
  `collect_cover` keeps one spawn point per 0.4 m cell on grass, flower and frond voxels standing on
  solid ground. Three procedural meshes (grass 18, flower 20, fern 24 triangles), one instanced draw
  each, at most 40 000 instances, wind sway, scale fade 38 to 55 m. The set is rebuilt when the
  camera moved 6 m. Blade LOD (S2.7): grass blades and flower leaves carry a rank
  (`CoverVertex::lod`); past 8 to 10 m half, past 16 to 18 m a quarter of the grass blades are drawn
  (the tallest; the rest shrink to their base, the survivors widen by up to 2x to keep the coverage),
  and the flowers lose their leaves. Index buffers are sorted by rank, so instances that stay past a
  band until the next rebuild draw a shorter index prefix (`draw_instanced_prefix`). Ferns and reeds
  keep every part (a two-frond fern no longer reads as a rosette).
- Lab mode (`--lab --renderer smooth`) now draws the showcase plants (`cw_worldgen::showcase_sites`)
  as botanical trees and leaves the voxel trees out of the terrain mesh. Plants the Lab's plant
  simulation grows at runtime are not drawn by the smooth renderer.

### Benchmark (M1 Pro, 3200 x 1800 offscreen, release, mean GPU ms of 60 frames)

Trees drawn by LOD 0/1/2; "tree tris" are drawn tree triangles; cover is grass / flower / fern.

| Scene | Tier | trees (LOD 0/1/2) | tree tris | tree VRAM | cover instances | cover tris | GPU ms |
|---|---|---|---|---|---|---|---|
| Lab close-up (preset 1) | B game | 11 / 0 / 0 | 22.8 k | 6.6 MiB | 5145 / 3530 / 7 | 170 k | 6.18 |
| Lab close-up (preset 1) | C hero | 11 / 0 / 0 | 141.5 k | 26.5 MiB | 5145 / 3530 / 7 | 170 k | 6.55 |
| Lab overview (preset 3) | B game | 16 / 1 / 0 | 28.5 k | 6.6 MiB | 4686 / 3184 / 7 | 155 k | 5.75 |
| Lab overview (preset 3) | C hero | 16 / 1 / 0 | 158.4 k | 26.5 MiB | 4686 / 3184 / 7 | 155 k | 6.34 |
| World vista (seed 1) | B game | 8 / 70 / 881 | 103.9 k | 6.8 MiB | 20260 / 10537 / 2048 | 646 k | 9.56 |
| World vista (seed 1) | C hero | 8 / 70 / 881 | 249.1 k | 26.6 MiB | 20214 / 10503 / 2048 | 644 k | 9.48 |
| World river (seed 1) | B game | 1 / 48 / 646 | 55.2 k | 6.8 MiB | 20446 / 7193 / 6628 | 685 k | 8.13 |
| World river (seed 1) | C hero | 1 / 48 / 646 | 68.5 k | 26.6 MiB | 20443 / 7192 / 6628 | 685 k | 8.30 |

Single-run means, not interleaved A/B pairs, so differences under about 0.5 ms are noise. Triangles
per tree at LOD 0 (unit test output): oak game 4.7 k / hero 36 k, conifer 4.5 k / 37 k, willow
4.1 k / 22 k, birch 2.9 k / 9 k; LOD 1 is 0.4 to 0.6 k. Smaller species (shrubs, ferns) stay below the
25 k hero target because their skeletons have few segments.

## Material-id terrain (Sprint 2B)

`Vertex` (36 B) carries up to four material ids with byte weights instead of a colour; every
triangle's vertices share one id set (`unify_triangle_materials`). `terrain_tex` bakes six
tileable 512 px procedural pattern layers (height, albedo, cavity, roughness and normal, with
mips) in a compute pass (`smooth_terrain_bake.wgsl`) and builds the GPU material table
(`MaterialGpu`) from the registry's `DetailPattern` / `MicroShape`. `smooth_terrain.wgsl` blends
the materials by height with triplanar sampling. Ground cover draws petal-card flowers and
rounded, root-darkened blades; leaves get thin-surface transmission and dithered alpha.

### Sprint 3B: water SSR, bloom, sun shafts, cloud shadows

- Water (`smooth_water.wgsl`): reads `hdr_copy` (copy of the opaque HDR frame) for refraction and 20-step screen-space reflections against the depth copy (sky LUT fallback), thin-film suppression below 3 cm, Toksvig-style glitter lobe.
- `post.rs` / `smooth_post.wgsl`: Dual-Kawase bloom (5 down, 4 up mips, soft knee 1.2 on exposed colour) and quarter-resolution radial sun shafts; `smooth_resolve.wgsl` adds `bloom * 0.045` and `shafts * 0.35` before AgX (display path only, never the TAA history). Not timed separately (counted in `total`).
- Cloud shadows: `cloud_sun_shadow` in `smooth_terrain.wgsl` (terrain, trees, water); since R5 Stage 4 it
  reads the cloud shadow map (below).
- Cascade 2 re-renders at most every 4th frame on drift (`cascade_cache::amortize_last`).

**Photoscan sets (Round-3 #4):** `scan_tex.rs` (`ScanTextures`, `ScanLayout`) decodes the packed CC0 PNGs of
`assets/data/texture_sets.ron` in parallel, builds 11-level mip chains on the CPU (albedo in linear space,
normals renormalised) and uploads three 1024^2 arrays (`scan_albedo_h` sRGB + height, `scan_nrm` normal XY,
`scan_rao` roughness + AO) at bindings 17, 18 and 20 of group 0 (19: per-set uniform). With
`Features::TEXTURE_COMPRESSION_BC` (requested by `cw_app`) and the packer's `albedo_height.bc3`,
`normal_xy.bc5` and `rough_ao.bc5` present for every set, the arrays are BC3 sRGB / BC5 / BC5 with the
packer's pre-built mips (`encode_bc_set`, the same chain as the PNG path; mean colour in the file header):
16 MiB instead of 43 MiB and a 7 ms load. S2.7 measured no frame time change from it (the scan cost is
not bandwidth bound), and also measured and rejected two other audit items: biplanar scan lookups
(0.2 to 0.4 ms slower on Apple GPUs) and skipping the scan normal past 60 m (visibly flattens the
sedimentary cliffs at 60 to 100 m, no gain). `MaterialGpu` is 64 bytes: `scan_tint` / `scan_layer` (and the
top-projection pair) point a material at its set, with the set's mean albedo divided out so `color_srgb` stays
the mean colour. `smooth_terrain.wgsl` samples scans with hex tiling (Mikkelsen 2022) on the dominant slot within
80 m. Missing or broken files disable only that set (procedural fallback). Fetch and pack with
`scripts/fetch_cc0_textures.sh` (`examples/pack_texture_set.rs`); see `docs/adr/0008-cc0-texture-sets.md`.

## Round-4 #5: scatter props, reeds, impostor LRU, perf

- `scatter.rs`: procedural meshes (3 faceted boulder variants x 2 LODs cut from an icosphere by random planes; logs, snags and shrubs built with the `botanical.rs` tube and leaf-card `Mesher`) and `collect_scatter`, a deterministic per-chunk placement driven by the data-only `ScatterRule`s (`cw_data::scatter`). Placement reads the live `VoxelWorld` on the mesh job, next to `collect_cover`; each item's roll depends on its support voxel height, so digging the support removes it. `ScatterGpu` culls at 120 m plus frustum; boulders and logs cast shadows in cascades 0 and 1 (distance <= 90 m), shrubs do not. Shaders: `smooth_scatter.wgsl`, `smooth_scatter_shadow.wgsl`.
- Reeds (`ground_cover.rs`, `CoverKind::Reed`): tall wind-swaying blades with cattail heads on granular (sand, gravel, soil) shore voxels within 2 voxels of open water; vanish when the bank is dug away.
- Impostors (`impostors.rs`): 96 px tiles, 768^2 per species, full CPU-built mip chain with coverage-preserving alpha (`coverage_scale`), 8 resident species in an LRU (`ResidentSet`) baked on demand (at most 2 per frame). The atlas dropped from ~144 MiB to ~50 MiB. The shader picks the mip from the screen footprint.
- Conifer cards: `foliage_tex::STYLE_SPRAY` (feathery needle spray) selected by the species' leaf layout data (`columnar`), not by name.
- Perf: `fs_chunk` is a lean copy of `shade_ground` (no horizon or canopy term); shadow cascades classify changes (`cascade_cache::ShadowChange`: edits wait longer than structural changes) and `store_chunk` skips bit-identical or sub-2 cm re-meshes so sim jitter no longer forces cascade redraws.

## Round-5 Stage 3: voxel-backed proxies (ADR 0009)

Voxels stay the truth; meshes here are proxies of them.

- **Bodies** (`bodies.rs`, `SmoothRenderer::set_bodies(&[BodyInstance]) -> BodyFrame`). Each body has a pose, the previous frame's pose (motion vectors) and a `BodyAppearance`:
  - `Tree(TreeBody)`: a felled tree or a log of it. The species' botanical mesh (level 0, or 1 beyond `LOD1_START_M`) is placed in body-local metres: mesh space × height, yaw, `base_m`. Two model-space clip planes keep `keep_m`, a span of the tree's height (`vs_bot_body`/`fs_bot_body` share `bot_frag` with the standing trees). Every cut end gets a procedural end-grain disc (`fs_cap`: rings, heartwood, checks, pith, bark rim), centred and sized from the species' trunk profile (`botanical::trunk_profile`, `trunk_at`, `tree_caps`). Drawn into the G-buffer and shadow cascades 0 and 1. Cascade 1 goes through the dynamic overlay; the signature includes the bodies.
  - `Voxels { signature, pivot_cells, cells }`: the body's voxels are meshed by the terrain mesher in a scratch world (`mesh_body_voxels`: full resolution, no skirts, trees included in the table, vertex colour from the material blend), moved to body-local metres and cached by `signature` (the physics voxel signature). Unused meshes are evicted after 240 frames. Rebuilds take at most `MESH_BUDGET_MS` (2 ms) per call, nearest first and always at least one; `BodyFrame::pending` lists bodies not drawable yet, so the app can draw a box for them meanwhile.
- **Placed micro-components** (`micro_devices.rs`, R8 Stage 1; `SmoothRenderer::set_micro_devices(&[MicroDeviceInstance])`). A `MicroDeviceMesh::build` turns a baked `cw_sim_industry` micro mesh into grid units (x, z centred, y from the bottom) with linear albedo and roughness from the registry, a metallic flag for conductors below `METALLIC_RESISTIVITY_OHM_M` (1.5 uOhm m: metals, not carbon) and up to `GLOW_SLOTS` (4) glow slots per material (conductors first). Each instance carries its pose, its materials' temperatures and emissivities, its luminous flux and its fuse. `smooth_micro.wgsl` (appended to the terrain shader, lit by `shade_surface` with sun and moon shadows, sky and point lights; metals keep half their diffuse and add an albedo-tinted highlight and sky reflection) adds the incandescent radiance of each slot: `blackbody_rgb` (Planck's law against the CIE 1931 fit of Wyman et al. 2013, to linear sRGB: cherry red at 900 K, amber at 1600 K, white-gold above 2300 K) times emissivity times `glow_brightness` (0 below the Draper point, luminance relative to 2300 K compressed by the power 0.35) times `GLOW_RADIANCE`. A device of at least `LIGHT_MIN_LUMENS` becomes a blackbody-coloured point light at its hottest material's centroid (intensity and reach grow with lumens), merged with the app's lights in `lights::pack`; a blown device has no glow and no light at once. Meshes are uploaded once per key and dropped 120 frames after their last device; instances are culled per frame against the main view and shadow cascades 0 and 1 (`smooth_micro_shadow.wgsl`, part of the cascade-1 overlay signature). With no devices nothing is uploaded or drawn. Tests: `micro_shaders_validate`, `no_devices_plan_nothing_and_visible_ones_are_drawn_and_cast_shadows`, `hot_faces_glow_and_light_the_world_until_the_fuse_blows`, `the_mesh_is_centred_scaled_and_slotted_by_property`, and the blackbody colour and brightness tests.
- **Wires** (`micro_devices/wires.rs`, R9 Stage 3; `WireMeshes::append(&[WireSpan], &registry, &mut instances)`). Each wire is a tube of 10 pieces and 6 sides, 6 mm in radius, along the catenary its length gives between its two ends; where it would sag below the ground at the devices' feet it lies 3.5 cm above it (on the grass; the terrain in between is not sampled). It is handed over as one more `MicroDeviceInstance`, so shading, shadows, culling and glow are the devices'. A mesh is built and uploaded again only when its wire changes; without wires nothing is built, uploaded or drawn.
- **Sculpting guides** (`micro_devices/sculpt_overlay.rs`, R9 Stage 1; `SmoothRenderer::set_sculpt_overlay(Option<SculptOverlay>)`). The work surface of the open workspace (plate, border, lines every 4 and 8 cells, corner marks), the highlighted voxel (`SculptHighlight::{Add, Carve, Port}`) and the terminals of every port, built on the CPU as quads and constant-width lines and drawn over the lit frame, depth tested; terminals also shine through what covers them. Colours are divided by the adapted exposure, so they look the same by day and by night. `None` builds, uploads and draws nothing.
- **Physical props** (`physical.rs`, `SmoothRenderer::set_physical_props(world, &[PhysicalProxy])`). The app hands over the plan's physical props near the camera.
  - A prop is *intact* while every cell of its polytope is solid and every cell above its ground row holds its material (`prop_intact`). While intact, its faceted proxy is drawn with the boulder meshes of the scatter, coloured by the material. Its cells are read as air by the chunk meshes (`CellMask`, `mesh_chunk_lod_masked`), so nothing is drawn twice.
  - When a chunk holding a prop cell changes, the prop is checked again. A change of state re-meshes every chunk whose mesh window reaches the prop, so once a boulder is dug, the chunk mesh shows its voxels. `collect_scatter` skips physical rules: their placement is worldgen's.
- **Tests**:
  - `a_voxel_body_mesh_is_closed_around_its_pivot_in_body_metres`: the mesh is watertight, centred, and has the material colour.
  - `caps_sit_on_the_cut_ends_of_the_trunk`
  - `the_cap_disc_is_a_fan_facing_its_normal`
  - `body_shaders_validate`
  - `digging_half_a_physical_boulder_swaps_the_proxy_for_voxels`: the proxy shows while intact and the chunk mesh leaves the boulder out. After half is dug, the proxy goes, nothing is masked, and the rest is drawn from its voxels.

## R5 Stage 4: volumetric cumulus, river optics

- **Clouds** (`clouds.rs`, `smooth_clouds.wgsl`, data in `assets/data/clouds.ron` via `cw_data::CloudsData`):
  a 128^3 RGBA8 Perlin-Worley and a 32^3 Worley texture are baked once on the GPU. The layer (base 1200 m,
  top 2600 m) is shaped by the coverage map of `CloudWeather` (256^2 R8 around the camera, set with
  `set_cloud_weather`; the climatology outside it), a height gradient that rises with the cover, and
  detail erosion. The march runs at quarter resolution (half per axis) with a 2 x 2 checkerboard: one
  pixel of each block per frame, at most 48 primary steps and a 6-step light march, early out at
  T < 0.02 (the cloud then counts as opaque so the sun disk never leaks). Light: dual-lobe
  Henyey-Greenstein with 3 multiple-scattering octaves (Wrenninge 2013), powder on the sunlit side,
  sky and ground ambient, and the aerial perspective froxels at the cloud's mean distance. The
  reconstruction reprojects directions with the previous rotation and keeps an exponential history
  (a fresh march weighs 0.25), and a full-resolution composite blends premultiplied over the opaque
  frame where the scene is farther than the cloud. A 24-step dome pass writes the cloudy sky view
  (reflections and the sky SH; the sky view LUT itself stays cloud-free). The 512^2 shadow map over
  8 km is rebaked at 2 Hz (or on a 1 km recentre / new weather) and drifted with the wind between
  bakes; terrain, trees and water sample it in their sun visibility. Timed as `cloud_ms` (slots 22-25); the hydro surface bake below goes to `water_ms` (slots 26-27).
- **Hydro surface** (`hydro_surface.rs`, `smooth_hydro_surface.wgsl`): four times a second a 1024^2
  `Rgba16Float` texture over the hydro window is baked from the hydro buffers (read only):
  r = soil saturation (1 under water), g = scattering (1/m) of the suspended sediment of the column
  (`sediment * k / depth`, k per channel from `cw_render::sediment_scatter_m_per_bu`). It drives wet
  banks (`albedo * (1 - 0.45 s porosity)`, roughness towards 0.25; `MaterialGpu` carries the porosity,
  80 bytes) and the turbidity of the water. Without a hydro grid it is off.
- **Water optics** (`smooth_water.wgsl`): absorption, scattering and backscatter ratio come from the
  liquid material's `optics` (`env` uniform, binding 22). The refracted bed follows Beer-Lambert over
  the view path plus the downwelling path, the body colour is Gordon's `0.33 b_b / (a + b_b)` of the
  down-welling light, suspended sediment adds scattering and a share of absorption. Foam streaks are
  combed along the flow and stretched with the speed; calm water gets drifting cat's paws (gusts) that
  roughen the ripples and dim the mirror.
- Frame bind group: 21 cloud shadow map, 22 `Env` uniform, 23 hydro surface (the fragment stage now
  uses 17 sampled textures; `cw_gpu` requests 24).

## R6 Stage 1: understory foliage atlas

- The leaf-card array has `STYLE_COUNT` = 11 layers. Layers 0-4 (tree crowns) are unchanged bit for bit; 5-10 are painted in `foliage_tex/understory.rs`: `STYLE_BRACKEN`, `STYLE_HAZEL`, `STYLE_JUNIPER`, `STYLE_BERRY_CANE`, `STYLE_BERRY_FRUIT` and `STYLE_MEADOW_PLUME`. Fruit and flower texels are a cool accent shade (`b - r > ACCENT_BR_MIN`) so a later shader can tint them with a fruit or bloom colour; the current shaders treat them as leaf texels.
- `BotVertex.extra[1]` now holds the layer index itself (was `style * 64`, which saturated at layer 4); the shaders decode `round(extra.y * 255.0)`.
- (Superseded by Stage 2.) `scatter.rs` mapped the woody understory kinds to the generic shrub and skipped the rest.
- `cargo test -p cw_render_smooth --release export_atlas_contact_sheet -- --ignored` writes every layer (albedo, tinted preview, normals) to `/tmp/cw_shots/r6_s1_atlas_sheet.png`.

## R6 Stage 2: mid-story meshes, understory placement and clumping

- `scatter.rs` is split into child modules: `props` (boulders, logs, snags, generic shrub), `understory` (new meshes), `canopy` (tree grid), `place` (`collect_scatter` and its predicates) and `gpu` (`ScatterGpu`). The parent holds the vertex/mesh core, `ScatterPoint` and the per-kind draw table (`look`: mesh slot, fade distance, thinning; `cast`: shadow kind per mesh).
- Meshes (`understory.rs`, all seeded): `hazel_mesh` (five vase-like stems with side twigs, layer 6), `juniper_mesh` (gnarled prostrate branches under a dome of layer 7 cards), `berry_bush_meshes` (arching canes with layer 8 cards, plus a separate fruit mesh of layer 9 cards on the same canes), `bracken_mesh` (eight arching fronds on stalks, layer 5), `sapling_mesh` (thin leaning stem, four laterals, layer 0), `sedge_mesh` (six crossed tussock cards, layer 10), `moss_mesh` (lobed bumpy dome), `fungi_mesh` (four lathed mushrooms) and `litter_mesh` (flat leaf cards and twigs). New vertex part `PART_SOFT` (moss, fungi): `data.w` picks the tint (0) or accent (1). Living stems carry `data.w = 1` on their bark and take the shared twig bark colour instead of the rule's leaf tint; deadwood keeps the tint.
- Placement (`place.rs`): every predicate is evaluated per chunk and deterministically (no thread-order effects; tested with 1 and 4 threads). `under_canopy` and trunk proximity read `ScatterCanopy`, an 8 m grid of the instanced trees (`set_trees`), so the Lab and world mode behave the same and there are no seams at chunk borders. A crown shades out to 110 % of its radius. `near_wood_m` also counts wood voxels just above ground and the logs and snags of earlier rules in the chunk; `near_rock_m` counts rock voxels (tag `rock`) at or rising above ground level and earlier boulders. Every render-only item keeps out of trunks; plants (anything but boulders) do not stand in water. A clumping rule spawns `count - 1` more items within `cluster_radius_m`, each with its own ground, slope, surface, water and trunk check.
- `MaterialTable::is_wood` / `is_rock` read the `wood` and `rock` material tags.
- When the tree list changes, `ScatterCanopy::changed_areas` + `chunks_in_areas` queue the chunks near added or removed trees for a scatter-only re-collect (`refresh_scatter`, 64 chunks per sync), with no re-mesh.
- Scatter is collected up to chunk level of detail 2 (112 m; ground cover stays at level 1, 64 m), so the woody mid-story reaches its fade distance. Per-kind fade: 120 m for hazel and saplings, 100 m for juniper and berry bushes, 75 m for bracken and sedge, 40 to 45 m for moss, fungi and litter. Each understory item fades at 60 to 100 % of that (a per-item roll), so layers thin with distance. Items shrink over the last 20 m (at most 30 %) before their fade distance. `MAX_INSTANCES` is 48 000.
- Instances (88 bytes with the season codes of R11 Stage 2) add the accent colour, a leaf-card layer override (`style_layer`, clamped below `STYLE_COUNT`; `-1` keeps the mesh's own) and the fade distance. A fruiting berry bush (`ScatterPoint::fruit`) also draws the fruit mesh with the same transform; Stage 3 can clear the flag on harvest.
- `smooth_scatter.wgsl` tints accent texels (`b - r > ACCENT_BR_MIN`, checked against the Rust constant by a test) with the instance accent colour, shades `PART_SOFT` with a fine velvety grain, and keeps leaf cards' crown-outward normals from both sides like the botanical trees (it used to flip them on back faces, which blackened half the cards). Hazel, juniper, berry bush, sapling and shrub cast alpha-tested shadows into cascades 0 and 1 within 45 m (`vs_scatter_shadow_leafy` / `fs_scatter_shadow_leafy`); rock and deadwood keep the depth-only pipeline out to 90 m.
- Cost (interleaved A/B with `CW_SMOOTH_SKIP=scatter`, 3 pairs, median of the differences, 3200 x 1800): Lab close-up +0.59 ms GPU (364 instances, 88 k triangles; shadows +0.20 ms); world forest edge +1.03 ms (865 instances, 330 k triangles; shadows +0.19 ms). `collect_scatter` with all 22 bundled rules takes about 0.2 ms per chunk under a full canopy (meshing a chunk takes about 1.3 ms).

## R6 Stage 3: foliage light, wind, rustling and harvest

- **Back-lit foliage was black because of the ambient occlusion.** Leaf cards keep a crown-outward normal from both sides, so a card seen from behind wrote a normal facing away from the camera; GTAO reads that as a fully occluded hemisphere and the ambient went to zero, while the sun lit the other face. `tree_out` now lights foliage from the face the viewer sees and writes that normal to the G-buffer (grass already did this).
- Two-sided foliage in `tree_shade` (`foliage` + `trans`): wrap diffuse on the visible face; sky and ground light through the leaf (`ambient_behind`: the hemisphere behind the card, without directional sky detail); sunlight transmitted wherever the sun is behind the card, `albedo * LEAF_TRANSMIT_TINT * back * (0.45 + 1.1 * pow(dot(view, sun), 3))` times the translucency, shadow and crown shade. Translucency is per leaf-card style layer (`foliage_tex::style_translucency`, injected into the shaders by `trees::main_wgsl` as `LEAF_TRANSLUCENCY`, looked up per vertex): 1.0 broadleaf, bracken, hazel and plumes, 0.75 berry canes, 0.3 conifer needles, 0.2 juniper; 0.8 for grass, the simple trees and impostors.
- Contact darkening (`contact_shade`, 55 % at the foot): botanical trees over their lowest 0.7 m, scatter items over a per-mesh band (`scatter::motion`: 0.25 m boulders, 0.18 m logs, 0.35 m snags, 0.4 m hazel, 0.15 m sedges, a few cm for moss and fungi). Ground cover keeps its dark blade roots.
- `wind.rs`: `SmoothRenderer::set_surface_wind(SurfaceWind { wind_m_s, time_s })`. `WindState` smooths the wind (4 s), keeps at least `MIN_BREEZE_M_S` = 1.8 m/s, and advances the gust pattern by the wind speed, wrapped at 48 m, so speed changes never make the waves jump. The `Env` uniform (binding 22, now also visible to vertex stages) carries the wind, the wind clock and step, and up to `MAX_BEND_ACTORS` = 16 bend actors (camera-relative feet and radius). No extra draw or buffer.
- Shared WGSL (`smooth_trees_deform.wgsl`): `Wind`, `wind_gust` (two waves of 16 and 48 m travelling along the wind, fronts bent across it), `wind_load` (relative to 6 m/s, roughly the square of the speed, capped at 3) and `wind_lean`. Botanical crowns lean as a whole with the gust at their anchor, and leaves flutter. Scatter items lean by `flex * pow(height above the foot, 1.5)` and their leaf cards flutter. Ground cover leans with the square of its height fraction. Motion vectors use the wind one wind step earlier. Shadow passes stay static, as before.
- Per-mesh flexibility (`scatter::motion`, instance `fade.y`): sedge 1.0, bracken 0.9, sapling 0.5, hazel, berry bush and generic shrub 0.35, juniper 0.15; rock, deadwood, moss, fungi and litter 0.
- Bend actors (`set_bend_actors(&[BendActor])`, packed by `wind::pack_bend_actors`: the nearest 16 within 40 m, deterministic ties, radii clamped to 0.15..1.5 m). `bend_push` sums the push of each actor whose feet are within -1..+0.6 m of the plant's root height; `bend_offset` tilts the stem away about its root by up to 1.1 rad times the flexibility, over the lowest metre. Ground cover (flexibility 1) and flexible scatter compute the push once per vertex.
- Edits (`scatter/edits.rs`): `ScatterKey { chunk, item }` hashes the item's quantised base position (1 mm) and mesh slot, which `collect_scatter` reproduces exactly. `SmoothRenderer::scatter_pick(origin, dir, max_m)` returns the nearest berry bush or clearable shrub (hazel, juniper, berry bush, bracken, sapling, generic shrub) along a ray, `mark_fruit_harvested(key, game_day)` takes the fruit off a bush (the bush stays), `mark_shrub_cleared(key)` removes the shrub with its fruit. `ScatterGpu::set_chunk` applies the edits whenever a chunk's items arrive, so the per-frame cost is zero. `understory_edits()` / `set_understory_edits()` hand them to the app, which saves them (`ScatterEdits::to_ron` / `from_ron`, sorted, versioned); `regrow_understory_fruit(game_day, cooldown_days)` gives bushes picked long enough ago their fruit back. The renderer moves no mass: the app asks the simulated plants for it (R8 Stage 3).
- Clouds drift by the integrated wind (`clouds::CloudDrift`), so a change of wind never makes them jump.
- Cost (interleaved A/B against Stage 2, 3 pairs, median of the differences, 3200 x 1800, `--bench-gpu-headless`): Lab close-up +0.22 ms total (primary +0.11, AO/composite +0.065, the extra contact-shadow work on sun-facing foliage); world forest (`2222,181.2,2634,80,-8`) +0.10 ms total, primary +0.26 ms. Vertex wind and bend cost under 0.05 ms. Alpha-tested foliage defeats hidden-surface removal, so every overdrawn foliage layer pays the full lighting (about 12 M fragment invocations in the world view). A second evaluation of the sky harmonics for the back face measured about +0.05 ms more and was replaced by the hemisphere blend.

## R6 Stage 4: ambient woodland particles

- `ambient_particles.rs`: `AmbientParticles::update(&AmbientAnchors, &AmbientConditions)` keeps `PARTICLE_COUNT` = 672 slots (320 pollen, 192 leaves, 160 fireflies) around the camera. Each slot lives through seeded generations that end on a fixed schedule (`born + life`), so the pattern depends only on time, the camera and the anchors, not on the frame rate (tested). A slot that strays beyond the respawn radius (camera teleport) is reborn near the camera. Visibility is a seeded lottery against the role's weight: `pollen_weight` (smoothstep from -1 to 8 degrees of sun elevation), `firefly_weight` (1 at <= 4 degrees, 0 at >= 10) and `leaf_weight` (0.6 to 1 with the wind).
  - Pollen, 1.5 to 3 cm, within 12 m and 0.3 to 4 m above the ground, curl-noise drift with the wind; lit by the sun with a forward-scattering phase, so motes glow against the light.
  - Leaves, 6 to 10 cm (olive, yellow-green, gold and russet), released from the lower half of the crowns of broadleaf trees (`set_trees`), falling at 0.5 to 1.1 m/s with a figure-8 sway, tumbling and wind drift; they fade over their last 0.4 m above the ground. Two-sided light with transmission.
  - Fireflies, 3 to 5 cm, chartreuse, 0.3 to 2.5 m above the ground around shrubs (`ScatterGpu::ground_anchors`), wandering with a seeded blink; emissive (alpha 0, so they add).
- `AmbientAnchors` (ground heights on a 4 m grid from the understory, plus crowns) is rebuilt when the camera moves 4 m or every 30 frames.
- `ambient_particles/gpu.rs` + `smooth_ambient_particles.wgsl`: one instanced draw of 4-vertex strips (64-byte instances, 43 KB), after smoke and before post. It reads the scene depth (reverse-Z, no depth writes) and writes premultiplied HDR plus motion vectors (the velocity target, blended by coverage); without motion vectors the TAA resolve averaged the small moving quads away. Billboards are at least 1 px wide, with brightness scaled down to conserve energy. GPU timestamp slot `smooth_slots::AMBIENT` (`GpuTimings::ambient_ms`), `CW_SMOOTH_SKIP=ambient`, `SmoothStats::ambient_particles`.
- `SmoothRenderer::understory_cover(centre, radius_m) -> Vec<UnderstoryCover>`: the shrubs whose rule has `animal_cover` or `browse`, with their footprint radius (half the mesh's horizontal extent times scale), in a deterministic order. `ScatterGpu::revision()` tells callers when the set changed.
- Cost (`--bench-gpu-headless`, 3200 x 1800, timestamps around the pass, p50 / p95): Lab dusk (`--lab-preset 1 --sun 250,3`) 0.017 / 0.018 ms, Lab day (`--camera 12,11.8,28,215,2 --sun 215,22`) 0.018 / 0.020 ms, world dusk (`2222,181.2,2634,80,-8 --sun 260,3`) 0.024 / 0.029 ms. Napkin bound: 672 quads (2 700 vertices) and a few thousand covered pixels at 32 bytes each (two blended targets) is well under a microsecond of work, so the measured ~0.02 ms is the fixed cost of a render pass and its timestamps. Target 0.15 ms: met.

## R7 Stage 2: weather, rain, wetness, snow and seasons

- `weather.rs`: `WeatherInput` (rain and snowfall in mm/h, snow depth, snow line, day of year, clock, `WeatherOverrides`) goes to `SmoothRenderer::set_weather`, and the renderer advances a `WeatherTracker` once per frame. The resulting `WeatherState` (`SmoothRenderer::weather`) holds `rain_intensity`, `snow_intensity`, `wetness`, `snow_cover`, `snow_line_y_m` and `season_phase`:
  - Wetness and snow cover ramp up with exposure time and fade slowly: drying takes 420 s, melting 900 s.
  - Overrides apply at once.
  - The summer stretch of the season keys gives zero spring, autumn and winter weights, so clear summer renders identically to before (tested, and pixel-diffed against the previous build).
  - The state reaches the shaders through two `Env` vec4s (`weather`, `season`).
- `precip.rs` + `smooth_precip.wgsl`: one instanced, depth-tested draw writing HDR and motion vectors after the ambient particles:
  - Up to 1200 wind-slanted rain streaks and 1000 fluttering snowflakes, placed procedurally in nested camera-centred boxes (rain 12/24/48 m, snow 6/12/24 m) that wrap with a wind drift.
  - Draws nothing when nothing falls.
  - Timestamp slot `smooth_slots::PRECIP` (`GpuTimings::precip_ms`), `CW_SMOOTH_SKIP=precip`, `SmoothStats::precip_particles`.
  - Dry under roofs, in caves and below overhangs (`roof.rs`): `RoofMap` is a wrapping 128 x 128 `R32Float` grid of 0.4 m texels with the height of the highest solid voxel, and the vertex shader drops a particle whose lower end is below it. Only chunk columns that came near or changed are read, and only while something falls. Tree crowns let the rain through. Cost (`--bench-gpu-headless`, wooden hut in rain, 3200 x 1800, 4 interleaved pairs against a build without the lookup): median difference -0.005 ms of a pass of 0.045 ms p50, so within the noise. Napkin bound: 1200 streaks x 4 vertices x one 4-byte read is 19 kB per frame, about 0.1 us at 200 GB/s.
- Wet ground (`weather_ground` / `weather_film` in smooth_terrain.wgsl):
  - Upward faces darken (porous ones most) and get a smoother, glossy water film that mirrors the SH sky with Fresnel.
  - Level ground holds noise-placed puddles in steady rain.
  - Turf stays mostly matte.
  - Wet bark, wood and rock get a sun highlight (`weather_plant`).
  - Water shows three layers of expanding rain rings.
  - A storm raises the cloud coverage floor, greys the sky and clouds, and thickens the aerial haze.
- Snow:
  - Combines the global cover with the alpine band around the snow line, settling only on gentle slopes and broken up by drift noise.
  - Covers the terrain, far ground, boulders, logs and upper crowns, patchily on foliage.
  - Grass and wildflowers shrink under deep snow, and snow in shade gets a cool fill.
- Seasons (`foliage_tex.rs` `style_season`, read from the foliage style, no species names):
  - Evergreen needles never change.
  - Leaves turn gold, amber or russet per plant (some late), bracken turns copper, grass golden olive.
  - Winter is dormant brown; spring is a fresher green.
- Cost: the voxel terrain pipeline exists in 8 variants, built from the `WET_FX` / `SNOW_FX` / `SEASON_FX` override constants (`weather::GroundFx`). Each frame draws the variant with only the shading that can show, because dead weather code in the already register-heavy `fs_chunk` cost ≈0.3 ms through occupancy alone. `fs_chunk` stays discard-free.
- Measured on an M1 Pro, 3200 × 1800 offscreen, lab preset 2, as interleaved pairs:
  - Clear summer: ≈+0.1 ms over the previous build.
  - Rain: ≈+0.32 ms over clear; snow: ≈+0.29 ms over clear.
  - The precipitation pass alone: 0.06 ms in rain, 0.04 ms in snow.

## Underground sky occlusion (Round 8 Stage 2)

- `sky_vis.rs`: `SkyProbe` bakes a per-vertex sky visibility during background meshing. Probes
  on a 4-voxel lattice (built lazily per chunk) each cast 23 weighted rays (zenith, 60, 30 and
  5 degrees elevation, up to 2.7 m); a ray that runs out counts as open only if no solid voxel
  lies in the column above its end. Bricks are classified once (air / solid / mixed). Vertices
  interpolate the non-solid probes trilinearly (or cast their own normal-weighted rays when all
  probes around them are solid). Integer cell coordinates keep chunk seams bit-identical.
- `Vertex` keeps 36 B: `ao: u16, sky_vis: u16` (unorm16, attribute `Unorm16x2`; `mesher::unorm16`,
  `Vertex::ao_f32`, `Vertex::sky_vis_f32`). Far terrain is always open (`u16::MAX`).
- `smooth_terrain.wgsl`: the chunk pass carries sky visibility in the far pass's `keep_sky`
  varying (location 8, no extra interpolant). Sky-SH ambient and rim × `mix(0.03, 1, sky)`,
  wetness and snow × `smoothstep(0.35, 0.75, sky)`; the sun (shadowed as before) and point
  lights are not scaled. `fs_chunk` stays discard-free.
- Cost: bake about 0.2 µs per vertex (0.4 to 0.6 ms of a 3.4 ms chunk mesh). GPU, outdoor
  daytime (`2150,240,2300,30,-12`, 4 interleaved pairs against a build with sky fixed to 1):
  total +0.02 ms, primary +0.05 ms median, within noise.

## R11 Stage 1: loose items, machine fittings, daylight on local lights

- `SmoothRenderer::scatter_pick` also returns loose items (`ScatterHit::pickup`: the rule), hit by their oriented box and preferred to a shrub around them; `scatter_pickup(rule)` tells what one gives and `mark_picked_up(key)` removes it. Picked up items share the cleared list of `ScatterEdits`.
- `machines::fittings(size_m)`: bands, stacks, gauges and grates grow with a machine above a mean edge of 0.4 m.
- `lights::daylight_scale` (and its twin in `smooth_terrain.wgsl`): the point lights keep 8 % on a surface in full daylight (direct sun plus three times the skylight, times the sky visibility) and all of it at night and underground.

## R11 Stage 2: bark arrays, roots, season colours, hanging vines

- Bark (`foliage_tex/bark.rs`): `build_bark(size)` paints one tileable albedo and normal layer per `cw_data::BarkStyle` (256 px game, 512 px hero, full mips) into two texture arrays. Every layer has the same mean green (`BARK_MEAN`), undone in the shader, so the trunk colour of the species stays its mean colour. Wood vertices carry the layer in the byte leaf cards use for their style. Peeling bark breaks up into dark furrowed plates below 1.9 m (`bark_sample`).
- Trunks (`botanical/detail.rs`, growth form `Tree` only): four to six buttress roots that dive into the ground steeply enough to follow a slope, flared collars where the thickest limbs leave the trunk, two to four dead stubs below the live crown (`normal.w` marks weathered wood). They are seeded from the mesh seed and paid for out of the 2400 wood triangles of the game tier; level 1 gets coarse roots only (at most 48 triangles).
- Seasons (`foliage_season.rs`, `smooth_season.wgsl`): `SeasonLook` packs the autumn and blossom colours of a species or scatter rule into two floats per instance (24-bit sRGB, negative codes for "by leaf style" and "evergreen"). Trees, impostors, felled bodies and scatter share `coded_foliage`. Blossom is drawn as small flowers on the leaf cards in spring.
- Hanging vines (`understory::vine_mesh`, `scatter/place/hanging.rs`): the mesh hangs from its origin on its local +z side. The placement looks for a lip next to the rolled column, or for a ceiling with daylight within 2.4 m, and measures the open air in every column the tendrils reach; a vine shrinks to its drop or is left out. They sway with the scatter wind but never towards the wall.
- Cost of `collect_scatter` (test world, 9 interleaved runs, median of the differences): vines add 60 to 74 us per chunk, reading the surface from the chunk itself saves more than that; net -68 us (flat ground) and -24 us (cliffs) of about 0.4 ms.
