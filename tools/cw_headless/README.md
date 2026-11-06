# cw_headless

Runs the simulation without a window: generates the M1 test scene, applies a scripted edit list, runs N ticks of the registered subsystems and prints per-tick timing, invariant violations and the state hash (`cw_sim::Sim::state_hash`). Used by milestone tasks for tests and benchmarks.

```
cargo run --release -p cw_headless -- --ticks 200 --script dig.txt --subsystems granular --threads 4
```

- `--ticks N`, `--seed N`, `--size X,Z` (metres), `--threads N` (rayon), `--print-every N`, `--subsystems a,b` (registration order).
- `--script FILE`: one edit per line, `TICK sphere X_M Y_M Z_M R_M MATERIAL`, `TICK box X0 Y0 Z0 X1 Y1 Z1 MATERIAL` (voxels, max exclusive) or `TICK set X Y Z MATERIAL` or `TICK pour X_M Y_M Z_M RATE_KG_S TICKS MATERIAL` (a granular stream, `SimEvent::PourStream`); `air` digs. Edits are applied before their tick and announced to the subsystems as `VoxelsRemoved` / `VoxelsAdded` events.
- Subsystems are registered in `src/subsystems.rs` (one crate dependency and one line per subsystem).
- The generated scene counts as the initial state: only scripted edits wake chunks. Ready-made benchmark scripts in `scripts/` (`pour5m3.txt`, `slide20m.txt`, `collapse20m.txt`; they build an airborne granite pad so debris never touches the scene terrain).
- Only the generated test scene is supported; persistent save worlds are not loaded.

**Depends on:** `cw_core`, `cw_data`, `cw_sim`, `cw_voxel`, `cw_worldgen`, `rayon`, `anyhow`, `tracing-subscriber`.

`--subsystems structural` registers `cw_sim_structural`; subsystem statistics lines (`Subsystem::summary`) are printed after the run. `scripts/bodies20.txt` is the 20-body benchmark.

## M4 task A

`--subsystems hydro` creates a headless GPU context (`cw_gpu::HeadlessGpu`) and runs the hydro subsystem on the scene (window `--hydro-cells`, default 160, centred on the scene; `--rain-mm-h R`); the summary prints the ledger result and GPU / CPU times.

## M4 task C

`--erosion-years N` runs the fast-forward of the erosion tests instead of the options above: a synthetic alluvial valley (meandering sand channel in a loam floodplain over gravel and granite, `--valley-size M`, default 128 m, with a river entering at the west border) under hydro with erosion and granular matter. A year is `--storms-per-year K` (4) design storms of `--storm-mm-h` (80) over `--storm-minutes` (20), each followed by `--recession-minutes` (5); the dry weeks between storms are not simulated. The report has the voxels removed and added per sediment material, the exact conservation check against the voxel census of the world, the surface change (lowered, raised, volumes), granular failures, tick times and the hydro / sediment GPU times; `--png PREFIX` writes `PREFIX_before.png`, `_after.png` (relief maps) and `_diff.png` (erosion red, deposition blue). `EROSION_PROGRESS=1` prints a line every 1000 ticks.
