# cw_gpu

wgpu setup shared by rendering and GPU simulations.

**Public API**
- `GpuContext::new(window, width, height, GpuConfig)`: instance, surface, high-performance adapter, device, queue, sRGB surface config. Logs adapter and limits.
- `GpuContext::resize`, `acquire_frame` (reconfigures on `Outdated`/`Lost`), `adapter_info`.
- `GpuError` (`thiserror`).

**Depends on:** `wgpu`, `thiserror`, `tracing`. No windowing dependency; any window handle that converts to `wgpu::SurfaceTarget` works.
