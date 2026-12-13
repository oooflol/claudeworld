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

## M4 task F

`--bank-scenario` runs the bank regression scenario (`src/bank.rs`): a 64 m reach with a straight channel (4 m wide, 1.5 m deep) cut through loam banks into a sand bed (with a trough of 0.3 m), then a bend of 7 m amplitude; a flood of constant rain over a 3.6 km2 catchment (`--bank-scenario` full: 30 mm/h for 2 simulated hours, which brings the river to about bankfull) followed by 30 minutes of recession, under hydro, erosion and granular matter at 20 Hz without any acceleration. `--bank-quick` is the short variant on a 32 m reach (a bankfull discharge from the start, 3 minutes). `--png PREFIX` writes `PREFIX_{before,after,diff,sections}.png` (relief maps, and the cross sections at three stations: before in grey, after in red). The report has the bank top edges and thalweg at three stations before and after, the largest retreat at the bend and anywhere, granular wedge failures during the flood, the voxels removed and added per sediment material with the exact conservation check against the voxel census (grains in flight included), the hydro ledger, tick times and a hash of the final world. `cargo test -p cw_headless` runs the quick variant twice (conservation exact, bit-identical); `cargo test -p cw_headless -- --ignored` runs the full scenario with the assertions of the task (retreat of at least one cell at the bend, a wedge failure, a thalweg shift).


- `--subsystems atmos` registers the atmosphere (`--atmos-cells X,Y,Z` sets the window; the focus is the centre of the scene at 90 m).

## M6 task A: the player script

`--player-script FILE` puts a player with the character controller (`cw_game::Player`) on the generated scene and drives it with an input script, after the subsystems of every tick as in the app. With `--subsystems structural` (listed) the player also collides with the debris of the structural subsystem (heavy bodies block and carry it, the capsule pushes light ones, hits and crushes print as injuries). It prints the pose every `--print-every` ticks and, at the end, the final pose, the landings (and how many were injurious, and how often a body hurt the player) and a hash of every pose of the run (`pose hash`): the same script gives the same hash. Format (one line per change of input, `#` comments; a line replaces the whole input):

```
start X Y Z                       # feet in metres (default: just above the surface in the middle)
TICK forward=1 right=0 yaw=90 sprint=0 jump=0 down=0
```

`yaw` is in degrees (0 looks along +z, 90 along +x), `forward` / `right` from -1 to 1. Example: `scripts/player_walk.txt` (`cw_headless --ticks 600 --player-script tools/cw_headless/scripts/player_walk.txt --print-every 100`). The test scene stores no air chunks, so the player treats missing chunks as air here and never freezes. Why a flag of the headless tool rather than only a test harness: the same script then drives the demos of task E and a reviewer can run it, while the tests of `cw_game` and `cw_physics` build their own synthetic worlds.

**M6 task E: targets and actions.** The player script (`cw_game::PlayerScript`, documented in `crates/cw_game/src/script.rs`) has two more input keys, `look=X,Y,Z` (aim at a world point) and `goto=X,Z` (walk to a point), and one-off action lines (`TICK eat NAME`, `craft NAME`, `cancel`, `tool NAME|hand`, `select NAME`, `build X0 Y0 Z0 X1 Y1 Z1 NAME`, `shot NAME`, `mark NAME`, `end`). `cw_headless` resolves `look` and `goto` (it knows the feet and the eye) and ignores the actions: it has no inventory or life. The actions are carried out by `cw_app` (`--player-script`), which is what the demos of `scripts/demo_m6.sh` use.

**M7a task E: acceptance demos.** `--m7-water-year`, `--m7-greening` and `--m7-erosion` (`src/m7a.rs`, driven by `scripts/demo_m7a.sh water|greening|erosion|forest|all`, output in `target/demo/m7a/<demo>/`) fast-forward climate, hydro, soil and plants over small synthetic scenes and write a CSV, a `summary.txt` and the exactness checks of every ledger (`Sim::check_invariants` at every sample: climate, hydro, plants C N P K and water). `--m7-out DIR` sets the directory, `--m7-quick` runs short smoke variants, `--seed N` the seed. The game day is compressed to 100 to 120 s of simulated time (plants, snow melt and evaporation at game time, rain and hydro physical); the output says which. The water year also aligns the hydro's per-tick water books with the climate's updates and checks that what the climate booked as rain, evaporation and transpiration equals the hydro's own totals, in integer HU. The greening demo writes top-down cover maps (`{wet,dry}_{before,after}.png`); the erosion demo runs the same storm on a forested, a deforested (`PlantsHandle::fell_all`, then four root decay times) and a root-blind forested slope.

**M7b task D: acceptance demos.** `--m7b-ecosystem` and `--m7b-trophic-cascade` (`src/m7b.rs`, driven by `scripts/demo_m7b.sh ecosystem|cascade|all`, output in `target/demo/m7b/<demo>/`) fast-forward plants and animals coupled through the forage port over a flat synthetic meadow (no GPU, hydro or climate; a game day is 50 s of simulated time) and write a CSV (plant biomass, count and biomass per species, grazed, predated, born, died, exact ledger residual), a `summary.txt` and the combined C, N, P, K check at every plant period. The cascade runs a balanced meadow and one whose predators (every `Diet::Predator` species) are culled on game day 5. `--m7b-out DIR` sets the directory, `--m7b-quick` runs short smoke variants (only the ledger checks are enforced), `--seed N` the seed.

**M8 task D: acceptance demos.** `--m8-smelting`, `--m8-steam-power` and `--m8-pollution` (`src/m8.rs`, driven by `scripts/demo_m8.sh smelting|steam|pollution|all`, output in `target/demo/m8/<demo>/`) run `cw_sim_chem` on a bare scene (no GPU, hydro or atmosphere) with hand-fed machines and write `series.csv` and `summary.txt` (the steam demo also `rupture.csv`). The industry's integer books and every subsystem's invariants are checked every 10 ticks; a violation makes the run fail. The pollution demo couples the industry to `cw_sim_plants` through `PollutionPort` and compares a meadow beside five smoking furnaces with a clean control. `--m8-out DIR` sets the directory, `--m8-quick` runs short variants.
