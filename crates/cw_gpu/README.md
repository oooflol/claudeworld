# cw_gpu

wgpu setup shared by rendering and GPU simulations.

**Public API**
- `GpuContext::new(window, width, height, GpuConfig)`: instance, surface, high-performance adapter, device, queue, sRGB surface config. Logs adapter and limits. `GpuConfig` also takes `optional_features` (enabled only if the adapter supports them, e.g. `TIMESTAMP_QUERY`) and `max_buffer_limits` (request the adapter's maximum `max_storage_buffer_binding_size` / `max_buffer_size`).
- `GpuContext::resize`, `acquire_frame` (reconfigures on `Outdated`/`Lost`), `adapter_info`.
- `HeadlessGpu::new(GpuConfig)` / `new_blocking`: instance, adapter, device and queue without a surface (tools, tests, `cw_headless`).
- `SimSubmitQueue`: command buffers of GPU simulation ticks. `immediate()` submits on `push` (headless, tests); `deferred()` holds them until the render thread calls `drain(queue, budget_ms)` after its frame (in order, at least one per call) or a simulation calls `flush` before work that must follow them. `lane()` gives each simulation its own FIFO: its `flush` submits only its lane, and `drain` takes the oldest buffer across lanes (lanes must not share GPU buffers). Each buffer carries a GPU time estimate and an `AfterSubmit` hook (start `map_async` reads, record the `SubmissionIndex` in a `LastSubmission`).
- `GpuError` (`thiserror`).

**Depends on:** `wgpu`, `pollster`, `thiserror`, `tracing`. No windowing dependency; any window handle that converts to `wgpu::SurfaceTarget` works.

**R5 Stage 4:** `RENDER_SAMPLED_TEXTURES_PER_STAGE` (24, capped by the adapter): every device (also without `max_buffer_limits`) asks for more sampled textures per shader stage than the WebGPU default of 16; the smooth renderer's water pass needs 17.
