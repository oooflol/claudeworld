# cw_render

GPU ray-marched rendering of a `cw_voxel::VoxelWorld` (PLAN.md section 4). Shaders live in `assets/shaders/` and are embedded at build time.

**Public API**
- `Renderer::new(device, queue, surface_format, &mut world, &registry, internal_size)`: uploads the whole world and builds the pipelines. The output (history / swapchain) size defaults to `internal_size`; call `Renderer::set_output_size(device, window_size)` (and `resize` for the ray resolution) every frame, both are no-ops when nothing changed.
- `Renderer::sync_world(queue, &mut world)`: uploads only the bricks the world marked dirty (call every frame, after edits).
- `Renderer::render(queue, encoder, swapchain_view, &CameraView, &RenderSettings)`: records primary rays, shadows, lighting and the TAA resolve + present pass into `encoder`. The caller draws egui afterwards and calls `end_frame(device)` after `queue.submit`. `Renderer::reset_history()` after a teleport (large camera jumps are detected automatically).
- `RenderSettings` (render scale, `ViewMode`, sun, fov, exposure, fog, AO, LOD distances, `taa`, `taa_history_weight`, `shadow_half_res`), `CameraView`, `GpuTimings` (per pass: primary, shadow, lighting, taa), `Renderer::read_gbuffer` / `read_lit_image_srgb8` (blocking read-back, the latter returns the resolved output-resolution image).
- `WorldUploader`, `layout` (grid pointer encoding, slot packing `pack_brick`, `SlotAllocator`, `VolumeLayout`), `uniforms` (`FrameUniform`, `MaterialGpu`).

**GPU data layout** (all constants are generated into the shaders from `layout.rs`)
- *Brick grid*: one `u32` per brick, stored chunk by chunk (the 64 bricks of a chunk contiguous, x-fastest inside the chunk). `0` empty, bit 31 = uniform solid brick (low 12 bits = material, no pool slot), otherwise `pool slot + 1`.
- *Chunk occupancy*: two `u32` per 4x4x4 bricks, a 64-bit mask of the non-empty bricks (0 = skip the whole 32^3 voxels; air bricks are skipped with register arithmetic, the grid is read for occupied bricks only). *Region occupancy*: a count per 4x4x4 chunks (128^3 voxels), the coarsest skip level.
- *Brick pool*: one storage buffer, 89 `u32` (356 B, was 1088 B) per slot: 16 words occupancy bitmask (bit `i` = voxel `x + 8y + 64z`), 8 words palette of up to 16 solid material ids (`u16`, sorted by count so entry 0 is dominant), 64 words of 4-bit palette indices, 1 descriptor word (`solid_count | dominant_material << 12 | DENSE flag`). Bricks with more than 16 distinct solid materials set the dense flag; their `u16` materials live in a second *dense pool* (256 words per record, index in the slot's first palette word). Slots come from a free-list allocator and are released when a brick becomes uniform or empty.
- *Material table*: `vec4` per material: linear albedo rgb, w = 1 for liquids. Gas materials never produce a bitmask bit or a solid grid entry, so rays pass through them.
- The shader works in voxel units relative to the volume origin (`origin_brick` is kept in the uniform so M2 can scroll the window); the camera offset is computed in f64 on the CPU.
- Pool sizing: initial slot count + max(12.5 %, 65,536) headroom for edits. Buffers larger than the device limits are an error (`RenderError::BufferTooLarge`), the scene is never truncated.

**Passes** (all in `assets/shaders/`, `common.wgsl` is the shared traversal)
1. `primary.wgsl`: hierarchical DDA region -> chunk -> brick -> voxel with Halton-jittered rays; writes distance / voxel + normal + material (+ LOD flag) / step count. **Distance LOD**: beyond `lod_distance_m` (default 96 m, dithered over `lod_fade_m`) a mixed brick is one 0.8 m voxel, solid when its descriptor says >= 256 of 512 voxels are solid.
2. `shadow.wgsl`: sun visibility at full or half internal resolution (half: one of four pixels per texel, rotating each frame); shadow rays use their own LOD (`shadow_lod_distance_m`, exact for the first 3.2 m, bricks must be 7/8 solid to block).
3. `lighting.wgsl`: depth/normal-aware shadow upsample (per-pixel ray if no texel matches), smooth per-face AO (skipped beyond 60 m), hemisphere sky + ground-bounce ambient derived from the sun, albedo jitter, fog, ACES. Writes colour and hit distance (alpha).
4. `taa.wgsl`: one fullscreen render pass at output resolution: tent reconstruction of the jittered internal image, world-position reprojection, history rejection on depth mismatch, YCoCg variance clamp, blend (history weight 0.9). Writes the new history and the swapchain at once.

**Tests**: pointer encoding, slot packing and allocation, layout; a naga test that checks every shader parses and WGSL struct sizes/offsets against the Rust mirrors; slot palette/dense packing round-trips; a headless GPU test that compares ~100k primary rays against `cw_voxel::raycast`.

**Depends on:** `cw_core`, `cw_data`, `cw_gpu`, `cw_voxel`, `wgpu`, `bytemuck`, `rayon`, `thiserror`, `tracing`.

**Performance notes** (M1 Pro, render scale 0.5, bench flight): two things mattered most. Ray state lives in module-scope `var<private>` instead of being passed and returned by value through the traversal functions (primary 11.6 -> 6.4 ms), and the shaders are compiled without runtime bounds checks via `cw_gpu::create_unchecked_shader_module` (about 15 %). Tried and rejected: incremental tmax stepping inside bricks, 4^3 octant occupancy skipping inside bricks, other workgroup shapes (all slower).

M2 measurements (render scale 0.5, 3200x1800 window, bench flight; primary ~6.2 ms, shadow ~1.0, lighting ~1.1, TAA + present ~1.3 = ~9.6 ms): the primary pass is neither ALU nor memory bound on the brick grid. Replacing per-brick grid reads by a 64-bit chunk brick mask, incremental tmax stepping at the brick level, a chunk-blocked grid layout, 128-byte aligned slots and an 8x4 workgroup each changed it by < 3 % (only the mask and the blocked layout were kept; they are free and match the sparse window planned for M2 task D). What moves it is distance LOD (lod 96 m: 6.2 ms, 48 m: 5.2, 24 m: 4.6, all-LOD floor 4.1) and ray count (render scale 0.42: 7.9 ms total). Full-resolution shadows cost 3.0 ms (3.3 ms without shadow LOD), half resolution + LOD 1.0 ms. A compute TAA (storage-texture writes) cost 2.3 ms against 1.3 ms for the fused render-pass version; a 3x3 gather in the resolve was fetch-bound, so only the cross neighbourhood is read.

## M2 task D: sparse scrolling window and far terrain

- `Renderer::new_windowed(.., WindowConfig)` mirrors a **window** of the world (default streaming window 152 x 160 x 152 chunks) instead of the whole volume; `Renderer::new` is the same machinery with a fixed window covering the world bounds. `set_window_centre(ChunkPos)` moves the window in whole regions (4 chunks); only the slabs that enter are rewritten. `sync_world_budgeted` uploads dirty chunks within a time budget.
- GPU layout: **chunk grid** (one `u32` per chunk, *toroidal*, slot = absolute chunk coordinate mod window size, y fastest: `0` air, `UNLOADED`, `UNIFORM | material`, else brick block index + 1) -> **brick blocks** (66 words: 64-bit brick mask + 64 brick pointers per mixed chunk) -> the Task C brick pool. Region occupancy (4^3 chunks) sits above the chunk grid. Slots are packed in parallel and written in coalesced runs.
- `set_far_terrain(&FarTerrainData)` (plain height / water / surface-material maps, built by `cw_app` from the plan; `cw_render` does not depend on `cw_worldgen`): chunks that are not loaded are solid below the bilinear height field with smooth normals and the biome surface material (no holes or flicker while streaming), and rays that leave the window continue in `far.wgsl`, a hierarchical DDA over a max-height mip chain with fog (no shadows beyond the window). Both use the same field, so the window edge is seamless.
- Tests: `gpu_march` compares the windowed layout (with wrap-around and a scroll) against the CPU raycast and the height field passes against a brute-force CPU march.

## M2.5 task P

- The uploader keeps its own backlog of changed chunks (merged per chunk, nearest the window centre first); `WorldUploader::backlog_len()`. Chunks of columns entering on a scroll join it instead of being prepared inline.
- Tried and rejected: a per-tile start-distance prepass for primary rays (no gain: the cost is rays that hit nearby voxel terrain), early-out of the placeholder march above the plan maximum, parallel chunk preparation in the uploader (starves behind generator threads).

## M2.5 task V

- Slots are 99 words: the 89 above plus a 64-bit **mid-LOD mask** (4x4x4 cells of 2x2x2 voxels, solid when >= 4 of 8 voxels are) and 8 words of 4-bit cell materials. The descriptor holds the brick's *surface* material (most common column top) and a liquid flag; bricks with liquid never use the coarse brick LOD. `RenderSettings::lod_mid_distance_m` / `lod_mid_fade_m` (defaults 24 / 12 m), brick LOD default 72 m. All LOD switches of primary rays are dithered per pixel (stable interleaved gradient noise); shadow rays have no mid LOD.
- Far terrain: `hf_cell` intersects the bilinear height patch exactly (quadratic), `far_albedo` blends plan cell colours, sun rays continue into the height field past the window (`far_shadow_hit`).
- Coarse hits are shaded with a sky-leaning normal (`lod_shading_normal`).

## M3 task A: dynamic boxes

- `Renderer::set_dynamic_boxes(device, &[DynamicBox], frame_dt_s)` (call every frame after `sync_world`): up to `MAX_DYNAMIC_BOXES` (1 Mi) oriented boxes in world metres (`DynamicBox { center_m: DVec3, half_extents_m, rotation, material, id, linear_velocity_m_s, angular_velocity_rad_s }`, `DynamicBox::new(..).with_velocity(..)`). An empty slice turns the pass off (zero cost).
- Pass (`dynamic.wgsl`), between the primary rays and the shadow pass: a copy of the G-buffer depth is taken, then a render pass draws proxy cubes (36 vertices per instance, no vertex buffer) into the **same G-buffer textures** (`gb_depth`, `gb_voxel` now also have `RENDER_ATTACHMENT`). The fragment shader intersects the exact jittered pixel ray with the oriented box (so TAA jitter, hit distance and normal match the ray marcher), discards boxes behind terrain (depth copy), orders boxes among themselves with a depth attachment, and writes `DYN_FLAG` pixels: octahedral normal, albedo jitter per voxel-sized cell of the box (seeded by `id`), normal code `8 + face`. Boxes are drawn at full internal resolution even with checkerboard rays.
- Lighting and shadow passes handle `DYN_FLAG` (continuous normal, no AO, terrain shadows fall on boxes; **boxes do not cast shadows**). A third attachment stores the per-pixel **motion** of the surface point since the previous frame (from the velocities, translation plus rotation about the box centre); the TAA resolve subtracts it before reprojecting (`frame.lod_mid.z` = 1 when boxes were drawn), so moving boxes do not smear. The camera inside a box sees nothing of it.
- GPU timing: the dynamic pass is part of `GpuTimings::taa_ms` (render pass timestamps are unreliable on Metal, that field is a remainder).
- Tests: `dynamic_pass` (a box covers the expected pixels at the expected depth and normal; rotated box; depth ordering; terrain hides a sunken box) and the shader layout test for `DynBox`.
