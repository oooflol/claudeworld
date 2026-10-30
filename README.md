# Claudeworld

A microvoxel world simulator in Rust and wgpu (Metal). The world runs itself: materials, granular matter, water, air, heat, chemistry and ecology are simulated from data-defined properties, and the player is one actor inside it. 1 voxel = 10 cm.

Read [`docs/PLAN.md`](docs/PLAN.md) for the vision, architecture and roadmap. Milestone specs are in `docs/milestones/`, decisions in `docs/adr/`. Agent conventions are in [`CLAUDE.md`](CLAUDE.md).

## Requirements

macOS on Apple Silicon (other platforms are not tested). Rust is pinned by `rust-toolchain.toml` (1.92.0); `rustup` installs it automatically.

## Build and run

```sh
cargo run -p cw_app --release              # opens the window
cargo run -p cw_app --release -- --smoke-test   # 120 frames, logs avg frame time, exits 0
cargo run -p cw_app --release -- --bench-render # scripted flight, prints CPU/GPU frame times
```

Escape or closing the window quits. Set `RUST_LOG` to change log verbosity.

## Check

```sh
scripts/install-hooks.sh   # once: runs scripts/check.sh before every commit
scripts/check.sh           # rustfmt, clippy -D warnings, tests
```

## Layout

- `crates/cw_core`: constants, coordinates, deterministic RNG, time, ids.
- `crates/cw_data`: RON data registries (materials) in `assets/data/`.
- `crates/cw_voxel`: sparse brick/chunk voxel storage, edits, dirty tracking, raycast.
- `crates/cw_worldgen`: world generation: world plan (relief, erosion, rivers, climate, biomes, geology), chunk generator, ore bodies (plus the M1 test scene).
- `crates/cw_persist`: save directories: region files, chunk encoding, world metadata.
- `crates/cw_gpu`: wgpu context.
- `crates/cw_render`: GPU brick pool upload and compute ray marcher (shaders in `assets/shaders/`).
- `crates/cw_app`: the `claudeworld` binary.
