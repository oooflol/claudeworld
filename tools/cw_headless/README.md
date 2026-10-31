# cw_headless

Runs the simulation without a window: generates the M1 test scene, applies a scripted edit list, runs N ticks of the registered subsystems and prints per-tick timing, invariant violations and the state hash (`cw_sim::Sim::state_hash`). Used by milestone tasks for tests and benchmarks.

```
cargo run --release -p cw_headless -- --ticks 200 --script dig.txt --subsystems granular --threads 4
```

- `--ticks N`, `--seed N`, `--size X,Z` (metres), `--threads N` (rayon), `--print-every N`, `--subsystems a,b` (registration order).
- `--script FILE`: one edit per line, `TICK sphere X_M Y_M Z_M R_M MATERIAL`, `TICK box X0 Y0 Z0 X1 Y1 Z1 MATERIAL` (voxels, max exclusive) or `TICK set X Y Z MATERIAL`; `air` digs. Edits are applied before their tick and announced to the subsystems as `VoxelsRemoved` / `VoxelsAdded` events.
- Subsystems are registered in `src/subsystems.rs` (one crate dependency and one line per subsystem).
- Only the generated test scene is supported; persistent save worlds are not loaded.

**Depends on:** `cw_core`, `cw_data`, `cw_sim`, `cw_voxel`, `cw_worldgen`, `rayon`, `anyhow`, `tracing-subscriber`.

`--subsystems structural` registers `cw_sim_structural`; subsystem statistics lines (`Subsystem::summary`) are printed after the run. `scripts/bodies20.txt` is the 20-body benchmark.
