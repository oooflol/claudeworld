# ADR 0008: CC0 photoscan texture sets, fetched and packed, with a procedural fallback

Status: accepted (2026-12-22, Round-3 #4).

## Context

The procedural pattern layers (grain, speckle, banded, streak) repeat visibly and read as "plywood"
and "asphalt" on rock faces and soil. Round-3 replaces them close to the camera by photoscanned PBR
sets. Real scans are ~6 MB each as packed PNG, about 50 MB for the four sets we use.

## Decision

1. **Provenance.** Four Poly Haven sets, all CC0-1.0: `cliff_side`, `rock_face_03`,
   `dry_river_pebbles`, `forest_ground_05` (1k PNG). Authors, asset pages and the md5 of every source
   file are recorded in `assets/textures/cc0/SOURCES.md`. Tile sizes are the scans' true dimensions.
2. **Reproducible fetch + pack, binaries not in git.** `scripts/fetch_cc0_textures.sh` downloads the
   source maps into `target/cc0_src/<id>/`, verifies all 20 md5s (it fails on any mismatch) and runs
   `cargo run --release -p cw_render_smooth --example pack_texture_set`, which writes
   `assets/textures/cc0/<id>/{albedo_height,normal_rough_ao}.png` plus block-compressed copies with
   the full mip chain (`albedo_height.bc3`, `normal_xy.bc5`, `rough_ao.bc5`, written with the pure-Rust
   `texpresso`; S2.7). Those packed files are gitignored. The loader uses the BC files when the
   device samples BC and every set has them, else the PNGs.
   The packer refuses a set whose normal map disagrees in sign with its height map, on the packed
   PNG data and again on the decoded BC5 normal against the decoded BC3 height (a test covers a
   synthetic set and, when fetched, the real ones). Git LFS for the packed files is an option for
   later; nothing in the runtime depends on that choice.
3. **Graceful fallback.** `ScanTextures::load` decodes every set in parallel; a set whose files are
   missing, are an LFS pointer or fail to decode logs one warning and gets no array layer. Its
   materials get `scan_layer = NO_SCAN` and keep the procedural pattern. With no set at all, 1x1x1
   dummy textures keep the bind group layout unchanged. A unit test covers missing files.
4. **Scan mean = `color_srgb`.** At load the mean linear albedo of each set is computed. The material
   table stores `scan_tint = material linear albedo / set mean` (clamped 0.25..4) and the shader
   multiplies the scan by it, so a material's `color_srgb` stays its mean colour. The far terrain
   (procedural pattern), the scan mips and the far-ring bake therefore agree: no colour pop at the
   chunk/far seam. The top projection uses the `top_set` and its own mean (`scan_top_tint`).
5. **Data-driven, no names in code.** Sets live in `assets/data/texture_sets.ron`
   (`cw_data::TextureSetRegistry`); materials opt in with `detail.texture_set`. Rust never matches on a
   set or material name.
6. **Hex tiling.** Only the dominant material slot, within 80 m, is stochastically hex-tiled
   (Heitz-Neyret, Mikkelsen 2022 formulation); other slots and distant pixels use plain tiling
   (the mips hide repetition). `fs_chunk` stays discard-free.

## Consequences

- A fresh checkout renders with procedural patterns until the fetch script is run.
- 43 MiB of GPU memory for four sets with mips; load about 50 ms.
- Adding a set means an RON entry, a row in `SOURCES.md`, and the checksums in the script.
