# cw_persist

Save directories: world metadata, region files and the chunk encoding. Only **modified chunks** are stored; everything else regenerates deterministically from the seed. Depends on `cw_core`, `cw_data`, `cw_voxel` (+ `serde`, `ron`, `zstd`, `thiserror`, `tracing`). `cw_voxel` is used through its public API only.

**Public API**
- `WorldSave::create(dir, SaveMeta, &MaterialRegistry)`, `WorldSave::open(dir, &MaterialRegistry)`.
- `load_chunk(ChunkPos) -> Result<Option<Chunk>>`, `store_chunk(ChunkPos, &Chunk)`, `remove_chunk(ChunkPos) -> Result<bool>` (reverts to generated), `has_chunk`, `stored_chunks_in_region`, `flush() -> Result<FlushStats>`, `meta()`, `set_last_saved_tick`.
- All methods take `&self` and are thread-safe: one lock per region, held only while the in-memory index is touched. Encoding, compression and decompression run outside the lock.
- `SaveMeta`, `PersistError`, `CodecError`, and the lower-level `encode_chunk` / `decode_chunk` / `MaterialMap`.

**Behaviour worth knowing**
- Stored chunks stay in memory (compressed) once their region has been touched, and are written by `flush()`. Call `flush()` on autosave and exit; dropping a `WorldSave` does not flush.
- Region reads are lazy and validated completely. A damaged region file is reported (path, chunk position) on every access and is never replaced by an empty one: `store_chunk` into a damaged region fails too.
- A loaded chunk has no dirty bricks. Its `version()` is only a runtime counter and is not persisted.
- Storing an all-air chunk is allowed and meaningful: it overrides generated terrain with air.
- `create` refuses to touch a directory that already contains `meta.ron`.

## On-disk format (permanent)

Everything is little-endian. Hand-written; nothing depends on `serde`/`bincode` layouts of third-party crates.

```
<save>/meta.ron
<save>/regions/r.<x>.<y>.<z>.cwr      region coordinates may be negative, e.g. r.-1.0.3.cwr
```

### `meta.ron`

A RON struct `SaveMeta`: `format_version: u32`, `world_config: ron::Value` (opaque, owned by the caller), `created_tick`, `last_saved_tick` (simulation ticks), `materials: [String]`.

`materials` is the save's **material table**: the index of a name is the *file id* stored in region files. The table is **append-only**: entries are never reordered or removed. On `open`, every saved name must exist in the current registry (otherwise `PersistError::MissingMaterial` names it; there is no substitution), the translation file id <-> current registry id is built, and registry materials the save has not seen are appended (and `meta.ron` is rewritten before anything else happens). Registry ids may therefore change freely between runs.

### Region file (`.cwr`, format version 1)

```
offset  size  field
0       4     magic "CWRG"
4       2     format version (1)
6       2     flags (must be 0)
8       4     chunk count N (0..=4096)
12      12    region position: i32 x, y, z (must equal the position in the file name)
24      16*N  table, sorted by strictly increasing chunk index:
                u16 chunk index   x + 16*(y + 16*z), local chunk coordinates in the region
                u16 chunk encoding version (1)
                u32 offset        absolute, from the start of the file
                u32 length        compressed length
                u32 raw length    length after decompression
...     ...   blobs, back to back in table order; the last one ends exactly at end of file
```

Each blob is one zstd frame (level 3) **with the content checksum enabled**, so bit rot inside a blob is detected on load. The reader checks the magic, version, flags, region position, count, ordering, that blobs are contiguous and inside the file, that there are no trailing bytes, that the raw length is plausible, and that decompression yields exactly the raw length.

### Chunk encoding (version 1)

The 64 bricks of the chunk in linear order (x-fastest), each a tag byte plus payload. A voxel is its packed `u32` (`Voxel::raw`) with the material field replaced by the file id.

| tag | brick | payload |
|---|---|---|
| 0 | uniform | `u32` voxel |
| 1 | palette | `u8 n` (2..=16), `n` x `u32` voxel (order of first occurrence), 256 bytes of 4-bit indices (even voxel index in the low nibble) |
| 2 | dense | 512 x `u32` voxel |

The writer picks uniform if all 512 voxels are equal, palette if there are at most 16 distinct values, dense otherwise. The reader accepts any valid tag for any content and canonicalises through `Brick::from_array`. Truncation, trailing bytes, bad tags, bad palette sizes or indices, and unknown material ids are errors.

## Versioning and migration rules

Three independent version numbers: `meta.ron` `format_version`, the region file version, and the per-chunk encoding version (stored in the region table, so one region may contain chunks of different encoding versions after a partial upgrade).

1. **A build never writes a format older than its own, and never silently reads a newer one.** A file with a higher version than the build knows fails with `PersistError::UnsupportedVersion` (or `CodecError::UnsupportedVersion` for a chunk), naming the file and chunk.
2. **Existing versions are frozen.** A version-1 reader must keep reading version-1 files byte for byte; the layouts above never change. Anything that changes a layout bumps the relevant version.
3. **Migration happens in the reader, lazily.** To add region version 2, `region::parse` gains a branch that reads version 1 and yields the same in-memory index; the next `flush` of that region writes version 2. To add chunk encoding 2, `decode_chunk` dispatches on the version and `store_chunk` writes the new one; old chunks are rewritten only when they are stored again. `meta.ron` is migrated in `WorldSave::open` before the full parse (a version probe reads `format_version` alone first, so a layout change cannot hide behind a parse error).
4. The region `flags` field is reserved: version-1 readers reject non-zero flags, so any feature that needs it also bumps the version.
5. Every format change ships with a golden file or fixture of the previous version in the tests.

## Crash safety

`meta.ron` and every region are written to `<name>.tmp` in the same directory, `fsync`ed, renamed over the target, and the directory is `fsync`ed. `flush` writes `meta.ron` first (it may only list *more* materials than the regions use), then the changed regions one by one. `open` deletes leftover `*.tmp` files and never reads them. A crash therefore leaves each file either entirely old or entirely new; a `flush` interrupted between regions leaves a mix of old and new regions, which is consistent because every region is self-contained.

## Benchmarks

`cargo bench -p cw_persist` (M1 Pro, release). Test chunk: a terrain cut with rock, soil and air plus 40 single-voxel edits.

| bench | result |
|---|---|
| `encode_chunk` | 70 us |
| `decode_chunk` | 42 us |
| `store_chunk` (encode + zstd), per chunk | 93 us |
| `flush` of one region holding 1000 chunks (serialise, write, fsync, rename) | 9.5 ms |
| terrain chunk size | 128 KiB dense voxels, 12.7 KB encoded, about 1.3 KB on disk |
