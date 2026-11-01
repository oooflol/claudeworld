# Claudeworld: agent instructions

Microvoxel world simulator in Rust + wgpu (Metal). Read `docs/PLAN.md` before any work. Milestone specs live in `docs/milestones/`.

## Hard rules

- Run `scripts/check.sh` (fmt, clippy `-D warnings`, tests) before every commit. It must pass.
- Never commit to `main` directly. Work on the branch named in your task spec.
- Commit messages: conventional commits (`feat(cw_voxel): ...`, `fix:`, `test:`, `docs:`, `chore:`).
- Respect crate layering in PLAN.md §6. Lower crates never depend on higher ones.
- No `unwrap()`/`expect()` outside tests and app startup. Use `thiserror` in libraries, `anyhow` in binaries.
- No hardcoded material behaviour. Systems read properties from the `cw_data` registry and never match on specific materials.
- Physical quantities carry units in their names (`density_kg_m3`, `temperature_k`). SI units throughout.
- Determinism: no `HashMap` iteration order, wall-clock time or thread scheduling may affect simulation results. Use `cw_core::rng` for randomness.
- All dependency versions are declared once in the root `[workspace.dependencies]`.
- Every public item gets a doc comment. Each crate has a short `README.md` (responsibility, public API, dependencies).
- Match surrounding code style. Don't add speculative abstractions for future milestones.
- If the spec is ambiguous or wrong, stop and report rather than guessing on architecture.
- Performance work starts with a napkin bound: before optimizing toward a target, estimate the floor for the current design (bytes touched and steps per ray/cell/voxel × count × rate vs M1 Pro limits: ~200 GB/s memory bandwidth, ~5 TFLOPS FP32, 8 P-cores). Report the achieved number against that bound. If the target is below the bound, say the design must change instead of tuning further.
- Benchmark comparisons use interleaved pairs (A, B, A, B; ≥ 3 pairs) and the median of the differences; never compare against a number from an earlier session. Check for other running instances first.
