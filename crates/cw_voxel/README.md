# cw_voxel

Sparse voxel storage: the hottest data structure in the project. Depends only on `cw_core` (+ `rustc-hash`). No GPU code and no knowledge of material properties.

**Public API**
- `Voxel`: `#[repr(transparent)]` packed `u32` (material 12 bits, state 4, aux 8, temperature delta 8). `AIR`, `from_material`, accessors, `with_*` builders.
- `Brick` (8^3 voxels): `Uniform(Voxel)` | `Palette(Box<PaletteBrick>)` (<= 16 values, 4-bit indices) | `Dense(Box<[Voxel; 512]>)`. `get/set` (by `UVec3` or linear index; `set` promotes and reports whether the value changed), `fill`, `fill_region`, `compact`, `is_uniform`, `iter`, `write_to`, `from_array`, `memory_bytes`. A `Brick` is 16 bytes.
- `Chunk` (4^3 bricks): `get/set`, `brick`, `version`, per-brick dirty mask (`take_dirty`).
- `VoxelWorld`: chunks in an `FxHashMap` (a missing chunk is all air) inside inclusive-exclusive `VoxelBounds`. `get/set`, `fill_box`, `edit_sphere`, `brick`, `set_brick` (generator fast path), `compact`, `take_dirty_bricks` (sorted), `chunk_positions_sorted`, `slot_epoch` (counts whole-chunk replacements; with `Chunk::version` it identifies a chunk's contents), `stats` (`WorldStats`), `content_hash`.
- `raycast`: Amanatides-Woo DDA in metres with uniform-brick skipping, returns `RayHit { voxel, normal, distance_m, previous }`.

**Behaviour worth knowing**
- Writes outside the bounds are ignored (`set`/`set_brick` return `false`); reads outside return air.
- Single-voxel `set` never compacts or removes chunks. `fill_box`, `edit_sphere` and `set_brick` compact the bricks they touch and remove chunks that became all air; `compact()` does it for the whole world. Dirty flags of removed chunks are preserved.
- `content_hash` depends on voxel contents only (not on brick representation, insertion order or hash-map layout) and is used by determinism tests.
- `unsafe` is not used.

**Benchmarks** (`cargo bench -p cw_voxel`, M1 Pro, release, 102 m x 102 m x 25.6 m rolling terrain world, 5130 chunks, ~23.8 MB)

| bench | time |
|---|---|
| `random_get` x4096 | 17.6 us (4.3 ns/get) |
| `random_set` x4096 | 80.7 us (19.7 ns/set) |
| `fill_box` 64^3, brick aligned | 2.7 us |
| `fill_box` 64^3, unaligned | 329 us |
| `edit_sphere` r = 1 m | 32.7 us |
| `raycast` 100 m x64 rays, mostly hitting terrain | 442 us (6.9 us/ray) |
| `raycast` 100 m x64 rays, leaving the world upwards | 143 us (2.2 us/ray) |

**Depends on:** `cw_core`, `rustc-hash`.

## M2 task D additions

- `VoxelWorld` stores `ChunkSlot::{Uniform(Voxel), Mixed(Box<Chunk>)}` (a uniform chunk costs about 16 bytes; promoted on edit, demoted by `compact` and when a chunk becomes air). **Unloaded is not air**: `is_loaded`, `mark_loaded_air`, `insert_chunk` (marks every brick dirty, not modified), `remove_chunk`, `Chunk::from_bricks` (clean, version 0), `set_edits_need_loaded`, `raycast_with(.., UnloadedPolicy::Hit)`.
- Two trackers: *dirty* for the renderer (`take_dirty_chunks(limit) -> Vec<ChunkDelta>`, ordered, `structural` when the slot kind changed; `take_dirty_bricks` is the old view) and *modified* for saving (`take_modified`, `is_modified`, `mark_modified`, `clear_modified`; only the edit APIs set it).
- `chunk_count`/`stats().chunks` count non-empty chunks; `loaded_chunk_count` counts all loaded slots.

## M2.5

- `ChunkSource::generate_column_chunks(cx, cz, ys, sink)`: default loops over `generate_chunk`; sources override it to share per-column work.

## M3 task A

- `VoxelWorld::take_edited_chunks()`: a third tracker (besides dirty and modified): chunks changed by an edit API since the last call, sorted. It is the wake signal of `cw_sim` and is independent of the renderer and save trackers.

- `VoxelWorld::take_edit_log()`: like `take_edited_chunks()` (which now derives from it), with a `ChunkEdit` per chunk: `changed` (`EditBox`, inclusive chunk-local bounding box of every changed voxel) and `material_changed` (box of the voxels whose material changed, `None` when only state/aux/temperature bits did). `EditBox::neighbour_offsets(reach_voxels)` lists the chunk offsets within `reach_voxels` of the box (0 = only the chunk itself, 32 = all 27).

- `VoxelWorld::edits_need_loaded()`: getter for the streamed-world flag.

`BURNING_STATE_BIT` (bit 3 of the voxel `state`) marks a burning voxel; set by the fire of `cw_sim_atmos`, drawn as a glow by `cw_render`.

`PLACED_STATE_BIT` (bit 2; `Voxel::placed`, `Voxel::is_placed`) marks a voxel of a solid that somebody laid by hand. It travels through saves, bodies and fire. The smooth renderer draws such wood itself, while the wood of a natural tree is left to the tree's instanced mesh.

## Smooth async meshing

- `VoxelRead` (`bounds`, `slot`, `get`): read access to loaded chunk slots. `VoxelWorld` implements it; so do copies of it (the smooth renderer's chunk mirror that worker threads mesh from).
