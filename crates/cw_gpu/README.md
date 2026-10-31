# cw_gpu

wgpu setup shared by rendering and GPU simulations.

**Public API**
- `GpuContext::new(window, width, height, GpuConfig)`: instance, surface, high-performance adapter, device, queue, sRGB surface config. Logs adapter and limits. `GpuConfig` also takes `optional_features` (enabled only if the adapter supports them, e.g. `TIMESTAMP_QUERY`) and `max_buffer_limits` (request the adapter's maximum `max_storage_buffer_binding_size` / `max_buffer_size`).
- `GpuContext::resize`, `acquire_frame` (reconfigures on `Outdated`/`Lost`), `adapter_info`.
- `HeadlessGpu::new(GpuConfig)` / `new_blocking`: instance, adapter, device and queue without a surface (tools, tests, `cw_headless`).
- `GpuError` (`thiserror`).

**Depends on:** `wgpu`, `pollster`, `thiserror`, `tracing`. No windowing dependency; any window handle that converts to `wgpu::SurfaceTarget` works.
