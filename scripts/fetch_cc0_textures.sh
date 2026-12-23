#!/usr/bin/env bash
# Downloads the four Poly Haven (CC0-1.0) 1k texture sets into target/cc0_src/<id>/, verifies the
# md5 of all 20 files and packs them into assets/textures/cc0/<id>/{albedo_height,normal_rough_ao}.png
# plus {albedo_height.bc3,normal_xy.bc5,rough_ao.bc5} with the `pack_texture_set` example. The packed
# files are gitignored (see docs/adr/0008).
# Usage: scripts/fetch_cc0_textures.sh   (idempotent: verified files are not downloaded again)
set -euo pipefail
cd "$(dirname "$0")/.."

BASE="https://dl.polyhaven.org/file/ph-assets/Textures/png/1k"
SRC="target/cc0_src"
DST="assets/textures/cc0"

md5_of() {
    if command -v md5 >/dev/null 2>&1; then md5 -q "$1"; else md5sum "$1" | cut -d' ' -f1; fi
}

# id map md5 (values from https://api.polyhaven.com/files/<id>, 2026-12-22)
CHECKSUMS="
cliff_side diff dcadac50d405f4cca8ea020fe9ccc84f
cliff_side nor_gl f25f9ba54ba35d00a83367b79e03b7ca
cliff_side rough 03253f0b57701f934429cf5b14888bd1
cliff_side ao 20bc93bd9ff61361f4582a0357bb62e5
cliff_side disp ecdbafe9ac0a18d08217385236f70470
rock_face_03 diff 9c0e0f8a40d9bde94b4e92fa5574648a
rock_face_03 nor_gl 17a4feb957478ce571e1146c1e278e31
rock_face_03 rough f0882d41a7a4158c95efb93ce353b0b1
rock_face_03 ao 991616fef343261657cc8bdc16c08222
rock_face_03 disp 5eb2e547a36e322462da3fba4c6125bb
dry_river_pebbles diff 39f4f8a49804b8bfcb82591e18ab1941
dry_river_pebbles nor_gl 800352d160e0d9d715d777de08c46554
dry_river_pebbles rough f5c8eef715df5b2d444074c89831471b
dry_river_pebbles ao b911aa89949f9d41c7afb7b03f63f47e
dry_river_pebbles disp 4ac0e5c29b7687b0ee4fa36954376964
forest_ground_05 diff 8dae67409383e5e66745f561cc8d9b0b
forest_ground_05 nor_gl 75870079bb79fc3f05d0ded715f962c2
forest_ground_05 rough a3f97abaabb147460ebe2f5e35efa69b
forest_ground_05 ao d6ff8cdf962da81ad7d471ef490a3ed3
forest_ground_05 disp 223d71f0363b7667ca3ffa76d481b076
"

echo "$CHECKSUMS" | while read -r id map want; do
    [ -z "$id" ] && continue
    file="$SRC/$id/${id}_${map}_1k.png"
    mkdir -p "$SRC/$id"
    if [ ! -f "$file" ] || [ "$(md5_of "$file")" != "$want" ]; then
        echo "fetching $id/$map"
        curl --fail --silent --show-error --location --output "$file" "$BASE/$id/${id}_${map}_1k.png"
    fi
    got="$(md5_of "$file")"
    if [ "$got" != "$want" ]; then
        echo "md5 mismatch for $file: got $got, expected $want" >&2
        exit 1
    fi
done
echo "all 20 source files verified"

for id in cliff_side rock_face_03 dry_river_pebbles forest_ground_05; do
    cargo run --release --quiet -p cw_render_smooth --example pack_texture_set -- "$SRC/$id" "$id" "$DST/$id"
done
echo "packed 8 PNGs and 12 BC files into $DST"
