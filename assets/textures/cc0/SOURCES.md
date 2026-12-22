# CC0 photoscan texture sets

All four sets are from [Poly Haven](https://polyhaven.com), licensed **CC0-1.0** (public domain
dedication, <https://creativecommons.org/publicdomain/zero/1.0/>). Fetched 2026-12-22 at 1k PNG
resolution from `https://dl.polyhaven.org/file/ph-assets/Textures/png/1k/<id>/<id>_<map>_1k.png`;
the md5 values come from `https://api.polyhaven.com/files/<id>`.

The packed `albedo_height.png` / `normal_rough_ao.png` files in each directory are **not committed**
(see `docs/adr/0008-cc0-texture-sets.md`). Run `scripts/fetch_cc0_textures.sh` to download the sources,
verify every md5 below and pack them with `cargo run --release -p cw_render_smooth --example pack_texture_set`.

| Set (`texture_sets.ron`) | Poly Haven asset | Authors (role) | True tile size |
|---|---|---|---|
| `layered_sedimentary_face` | [`cliff_side`](https://polyhaven.com/a/cliff_side) | James Ray Cock (photography), Dario Barresi (photography), Jenelle van Heerden (processing) | 1.83 m |
| `grey_rock_face` | [`rock_face_03`](https://polyhaven.com/a/rock_face_03) | Dario Barresi (photography), Rico Cilliers (processing) | 2.70 m |
| `river_pebbles` | [`dry_river_pebbles`](https://polyhaven.com/a/dry_river_pebbles) | Amal Kumar | 2.00 m |
| `forest_floor_soil` | [`forest_ground_05`](https://polyhaven.com/a/forest_ground_05) | Charlotte Baglioni | 2.00 m |

## md5 of the 1k source PNGs

| id | diff | nor_gl | rough | ao | disp |
|---|---|---|---|---|---|
| cliff_side | dcadac50d405f4cca8ea020fe9ccc84f | f25f9ba54ba35d00a83367b79e03b7ca | 03253f0b57701f934429cf5b14888bd1 | 20bc93bd9ff61361f4582a0357bb62e5 | ecdbafe9ac0a18d08217385236f70470 |
| rock_face_03 | 9c0e0f8a40d9bde94b4e92fa5574648a | 17a4feb957478ce571e1146c1e278e31 | f0882d41a7a4158c95efb93ce353b0b1 | 991616fef343261657cc8bdc16c08222 | 5eb2e547a36e322462da3fba4c6125bb |
| dry_river_pebbles | 39f4f8a49804b8bfcb82591e18ab1941 | 800352d160e0d9d715d777de08c46554 | f5c8eef715df5b2d444074c89831471b | b911aa89949f9d41c7afb7b03f63f47e | 4ac0e5c29b7687b0ee4fa36954376964 |
| forest_ground_05 | 8dae67409383e5e66745f561cc8d9b0b | 75870079bb79fc3f05d0ded715f962c2 | a3f97abaabb147460ebe2f5e35efa69b | d6ff8cdf962da81ad7d471ef490a3ed3 | 223d71f0363b7667ca3ffa76d481b076 |

## Packing

`albedo_height.png`: RGB = `diff` (sRGB as authored), A = `disp` remapped to 0..255 by its own min/max.
`normal_rough_ao.png`: RG = `nor_gl` XY (OpenGL, +Y up), B = `rough`, A = `ao`. Both RGBA8, 1024 x 1024.
