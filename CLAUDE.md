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
