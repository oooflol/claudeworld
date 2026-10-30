# cw_app

The `claudeworld` binary: winit window, fixed-timestep main loop and the egui debug overlay.

**Behaviour**
- Window "Claudeworld", 1600x900 logical, resizable. Clears to a sky colour, then draws an egui "Debug" window (smoothed FPS, frame ms, sim tick, adapter and backend).
- Simulation runs at `TICK_RATE_HZ` via a fixed-timestep accumulator (max 5 ticks per frame). `sim_tick` is empty for now.
- Vsync on (`AutoVsync`). Escape or closing the window exits.
- `--smoke-test`: renders 120 frames, logs the average frame time, exits 0.
- Logging: `tracing` with `RUST_LOG` (default `info,wgpu_core=warn,wgpu_hal=warn,naga=warn,egui_wgpu=error`).
- Cargo feature `tracy` (off by default) adds the Tracy tracing layer.

**Depends on:** `cw_core`, `cw_gpu`, `winit`, `egui`, `egui-wgpu`, `egui-winit`, `anyhow`, `tracing`.
