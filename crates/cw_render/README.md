# cw_render

GPU ray-marched rendering of a `cw_voxel::VoxelWorld` (PLAN.md section 4). Shaders live in `assets/shaders/` and are embedded at build time.

**Public API**
- `Renderer::new(device, queue, surface_format, &mut world, &registry, internal_size)`: uploads the whole world and builds the pipelines.
- `Renderer::sync_world(queue, &mut world)`: uploads only the bricks the world marked dirty (call every frame, after edits).
- `Renderer::render(queue, encoder, target_view, &CameraView, &RenderSettings)`: records primary rays, lighting and the upscaling present pass into `encoder`. The caller draws egui afterwards and calls `end_frame(device)` after `queue.submit`.
- `RenderSettings` (render scale, `ViewMode`, sun angles, fov, exposure, fog, AO), `CameraView`, `GpuTimings` (timestamp queries when available), `Renderer::read_gbuffer` (blocking read-back for tests/tools).
- `WorldUploader`, `layout` (grid pointer encoding, slot packing, `SlotAllocator`, `VolumeLayout`), `uniforms` (`FrameUniform`, `MaterialGpu`).

**GPU data layout** (all constants are generated into the shaders from `layout.rs`)
- *Brick grid*: one `u32` per brick, x-fastest. `0` empty, bit 31 = uniform solid brick (low 12 bits = material, no pool slot), otherwise `pool slot + 1`.
- *Chunk occupancy*: one `u32` per 4x4x4 bricks, the number of non-empty bricks (0 = skip the whole 32^3 voxels). *Region occupancy*: the same per 4x4x4 chunks (128^3 voxels), the coarsest skip level.
- *Brick pool*: one storage buffer, 272 `u32` per slot: 16 words of occupancy bitmask (bit `i` = voxel `x + 8y + 64z` is solid) followed by 256 words with two `u16` material ids each. Slots come from a free-list allocator and are released when a brick becomes uniform or empty.
- *Material table*: `vec4` per material: linear albedo rgb, w = 1 for liquids. Gas materials never produce a bitmask bit or a solid grid entry, so rays pass through them.
- The shader works in voxel units relative to the volume origin (`origin_brick` is kept in the uniform so M2 can scroll the window); the camera offset is computed in f64 on the CPU.
- Pool sizing: initial slot count + max(12.5 %, 65,536) headroom for edits. Buffers larger than the device limits are an error (`RenderError::BufferTooLarge`), the scene is never truncated. Splitting the pool into pages is not implemented (the M1 Pro allows a single 1.5 GB binding).

**Passes**: `primary.wgsl` (hierarchical DDA region -> chunk -> brick -> voxel, writes distance / voxel + normal + material / step count), `lighting.wgsl` (hard sun shadow ray, smooth per-face AO, sky ambient, per-voxel albedo jitter, fog, ACES tonemap, debug views), `present.wgsl` (bilinear upscale to the sRGB surface).

**Tests**: pointer encoding, slot packing and allocation, layout; a naga test that checks WGSL struct sizes/offsets against the Rust mirrors; a headless GPU test that compares ~100k primary rays against `cw_voxel::raycast`.

**Depends on:** `cw_core`, `cw_data`, `cw_gpu`, `cw_voxel`, `wgpu`, `bytemuck`, `rayon`, `thiserror`, `tracing`.

**Performance notes** (M1 Pro, render scale 0.5, bench flight): two things mattered most. Ray state lives in module-scope `var<private>` instead of being passed and returned by value through the traversal functions (primary 11.6 -> 6.4 ms), and the shaders are compiled without runtime bounds checks via `cw_gpu::create_unchecked_shader_module` (about 15 %). Tried and rejected: incremental tmax stepping inside bricks, 4^3 octant occupancy skipping inside bricks, other workgroup shapes (all slower).
