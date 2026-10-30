# ADR 0001: Rust and a custom wgpu engine

Status: accepted (2026-10-30)

## Context

Claudeworld is a microvoxel world simulator: huge sparse 3D grids (10 cm voxels over a 4 km world), ray-marched on the GPU and mutated by CPU and GPU simulations at a fixed 20 Hz tick. It must run well on an Apple M1 Pro (Metal), be deterministic, and be largely written and maintained with the help of agents.

## Decision

Use **Rust (stable, edition 2024)** and build a focused engine from libraries: `wgpu` (Metal) for GPU, `winit` for windowing, `egui` for debug UI, `glam` for math, `rayon` for parallelism, `serde` + `ron` for data, `bevy_ecs` (standalone, entities only) and `rapier3d` later. No Unity, Unreal, Godot or Bevy renderer.

## Reasons

- General-purpose engines centre on triangle meshes and scene graphs. Our workload is sparse 3D grids with GPU ray marching and compute passes; we would fight the engine on rendering, memory layout and the sim loop.
- Rust gives native performance, real threads and SIMD with no GC pauses in the sim loop, and the compiler catches whole classes of mistakes, which matters when much of the code is agent-written.
- wgpu offers safe, modern compute and render on Metal, with WGSL shaders, and keeps other platforms possible.
- The ecosystem already covers what we need (windowing, UI, math, ECS, physics, serialization).
- Headless operation is a first-class need (fast-forward erosion, tests); a library-based design makes that natural.

## Consequences

- We own the renderer, brick storage and scheduler; more code, but shaped exactly to the problem.
- Crate layering is strict (lower crates never depend on higher ones), enforced by review and `docs/PLAN.md` section 6.
- Library versions are pinned in the root `[workspace.dependencies]`. At M0 the newest egui with an MSRV compatible with the pinned toolchain (1.92) is 0.35, which fixes wgpu 29 and winit 0.30.
