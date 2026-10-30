//! Hand-written chunk encoding (format version 1).
//!
//! A chunk blob is the 64 bricks in linear order (x-fastest), each as a tag byte plus payload.
//! All integers are little-endian. Material ids in the blob are *file* ids (indices into the
//! save's material table), translated through a [`MaterialMap`].
//!
//! | tag | brick | payload |
//! |-----|-------|---------|
//! | 0 | uniform | `u32` voxel |
//! | 1 | palette | `u8 n` (2..=16), `n` x `u32` voxel, 256 bytes of 4-bit indices (even voxel index in the low nibble) |
//! | 2 | dense | 512 x `u32` voxel |

use crate::error::CodecError;
use cw_core::consts::{BRICK_VOLUME, CHUNK_BRICK_VOLUME};
use cw_core::ids::MaterialId;
use cw_voxel::{Brick, BrickArray, Chunk, PALETTE_CAPACITY, Voxel};

/// The chunk encoding version written by this build.
pub const CHUNK_FORMAT_VERSION: u16 = 1;

const TAG_UNIFORM: u8 = 0;
const TAG_PALETTE: u8 = 1;
const TAG_DENSE: u8 = 2;

/// Largest possible encoded chunk: 64 dense bricks.
pub const MAX_ENCODED_CHUNK_BYTES: usize = CHUNK_BRICK_VOLUME * (1 + 4 * BRICK_VOLUME);

/// Translates the material id of voxels through a lookup table (index = source id).
#[derive(Clone, Debug)]
pub struct MaterialMap {
    table: Vec<u16>,
}

impl MaterialMap {
    /// A map where `table[source_id]` is the destination id.
    pub fn new(table: Vec<u16>) -> Self {
        Self { table }
    }

    /// The identity map over `len` materials (`len` must be at most 4096).
    pub fn identity(len: usize) -> Self {
        Self::new((0..len.min(4096) as u16).collect())
    }

    #[inline]
    fn apply(&self, v: Voxel) -> Result<Voxel, CodecError> {
        let id = v.material();
        match self.table.get(id.index()) {
            Some(&to) => Ok(v.with_material(MaterialId(to))),
            None => Err(CodecError::UnknownMaterial(id.0)),
        }
    }
}

/// Encodes a chunk, translating material ids with `map`.
pub fn encode_chunk(chunk: &Chunk, map: &MaterialMap) -> Result<Vec<u8>, CodecError> {
    let mut out = Vec::with_capacity(2048);
    let mut arr: BrickArray = [Voxel::AIR; BRICK_VOLUME];
    for (_, brick) in chunk.bricks() {
        if let Some(v) = brick.is_uniform() {
            out.push(TAG_UNIFORM);
            out.extend_from_slice(&map.apply(v)?.raw().to_le_bytes());
            continue;
        }
        brick.write_to(&mut arr);
        for v in arr.iter_mut() {
            *v = map.apply(*v)?;
        }
        match build_palette(&arr) {
            Some((entries, indices)) => {
                out.push(TAG_PALETTE);
                out.push(entries.len() as u8);
                for e in &entries {
                    out.extend_from_slice(&e.raw().to_le_bytes());
                }
                out.extend_from_slice(&indices);
            }
            None => {
                out.push(TAG_DENSE);
                for v in &arr {
                    out.extend_from_slice(&v.raw().to_le_bytes());
                }
            }
        }
    }
    Ok(out)
}

/// Palette entries (in order of first occurrence) and packed 4-bit indices, or `None` if the
/// array has more than 16 distinct values.
fn build_palette(arr: &BrickArray) -> Option<(Vec<Voxel>, [u8; BRICK_VOLUME / 2])> {
    let mut entries: Vec<Voxel> = Vec::with_capacity(PALETTE_CAPACITY);
    let mut indices = [0u8; BRICK_VOLUME / 2];
    let mut last = 0usize;
    for (i, &v) in arr.iter().enumerate() {
        let n = if entries.get(last) == Some(&v) {
            last
        } else if let Some(n) = entries.iter().position(|&e| e == v) {
            n
        } else if entries.len() < PALETTE_CAPACITY {
            entries.push(v);
            entries.len() - 1
        } else {
            return None;
        };
        last = n;
        indices[i >> 1] |= (n as u8) << ((i & 1) << 2);
    }
    Some((entries, indices))
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], CodecError> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.bytes.len());
        match end {
            Some(end) => {
                let s = &self.bytes[self.pos..end];
                self.pos = end;
                Ok(s)
            }
            None => Err(CodecError::Malformed(format!(
                "truncated at byte {} (needed {n} more)",
                self.pos
            ))),
        }
    }

    fn u8(&mut self) -> Result<u8, CodecError> {
        Ok(self.take(1)?[0])
    }

    fn voxel(&mut self, map: &MaterialMap) -> Result<Voxel, CodecError> {
        let b = self.take(4)?;
        map.apply(Voxel::from_raw(u32::from_le_bytes([
            b[0], b[1], b[2], b[3],
        ])))
    }
}

/// Decodes a chunk blob written with chunk encoding `version`, translating material ids with
/// `map`. The returned chunk has no dirty bricks.
pub fn decode_chunk(version: u16, bytes: &[u8], map: &MaterialMap) -> Result<Chunk, CodecError> {
    if version != CHUNK_FORMAT_VERSION {
        return Err(CodecError::UnsupportedVersion(version));
    }
    let mut r = Reader { bytes, pos: 0 };
    let mut chunk = Chunk::new();
    let mut arr: BrickArray = [Voxel::AIR; BRICK_VOLUME];
    for bi in 0..CHUNK_BRICK_VOLUME {
        let tag = r.u8()?;
        let brick = match tag {
            TAG_UNIFORM => Brick::Uniform(r.voxel(map)?),
            TAG_PALETTE => {
                let n = usize::from(r.u8()?);
                if !(2..=PALETTE_CAPACITY).contains(&n) {
                    return Err(CodecError::Malformed(format!(
                        "brick {bi}: palette size {n} not in 2..=16"
                    )));
                }
                let mut entries = [Voxel::AIR; PALETTE_CAPACITY];
                for e in entries.iter_mut().take(n) {
                    *e = r.voxel(map)?;
                }
                let indices = r.take(BRICK_VOLUME / 2)?;
                for (pair, &b) in arr.chunks_exact_mut(2).zip(indices) {
                    let (lo, hi) = (usize::from(b & 0xF), usize::from(b >> 4));
                    if lo >= n || hi >= n {
                        return Err(CodecError::Malformed(format!(
                            "brick {bi}: palette index out of range (palette size {n})"
                        )));
                    }
                    pair[0] = entries[lo];
                    pair[1] = entries[hi];
                }
                Brick::from_array(&arr)
            }
            TAG_DENSE => {
                for v in arr.iter_mut() {
                    *v = r.voxel(map)?;
                }
                Brick::from_array(&arr)
            }
            other => {
                return Err(CodecError::Malformed(format!(
                    "brick {bi}: unknown tag {other}"
                )));
            }
        };
        if brick.is_uniform() != Some(Voxel::AIR) {
            chunk.set_brick(bi, brick);
        }
    }
    if r.pos != bytes.len() {
        return Err(CodecError::Malformed(format!(
            "{} trailing bytes",
            bytes.len() - r.pos
        )));
    }
    chunk.take_dirty();
    Ok(chunk)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::glam::UVec3;
    use proptest::prelude::*;

    fn same(a: &Chunk, b: &Chunk) -> bool {
        (0..CHUNK_BRICK_VOLUME).all(|i| {
            let (mut x, mut y) = ([Voxel::AIR; BRICK_VOLUME], [Voxel::AIR; BRICK_VOLUME]);
            a.brick_at(i).write_to(&mut x);
            b.brick_at(i).write_to(&mut y);
            x == y
        })
    }

    fn arr_of(v: &[Voxel]) -> BrickArray {
        let mut a = [Voxel::AIR; BRICK_VOLUME];
        a.copy_from_slice(v);
        a
    }

    /// A random brick of a random kind: uniform, few values (palette) or many values (dense).
    fn arb_brick() -> impl Strategy<Value = Brick> {
        let voxel = (0u16..40, 0u8..16, any::<u8>(), any::<i8>()).prop_map(|(m, s, a, t)| {
            Voxel::from_material(MaterialId(m))
                .with_state(s)
                .with_aux(a)
                .with_temp_delta(t)
        });
        prop_oneof![
            voxel.clone().prop_map(Brick::Uniform),
            (
                proptest::collection::vec(voxel.clone(), 2..=16),
                proptest::collection::vec(any::<u8>(), BRICK_VOLUME)
            )
                .prop_map(|(pal, idx)| {
                    let v: Vec<Voxel> = idx
                        .iter()
                        .map(|&i| pal[usize::from(i) % pal.len()])
                        .collect();
                    Brick::from_array(&arr_of(&v))
                }),
            proptest::collection::vec(voxel, BRICK_VOLUME)
                .prop_map(|v| Brick::from_array(&arr_of(&v))),
        ]
    }

    fn arb_chunk() -> impl Strategy<Value = Chunk> {
        proptest::collection::vec(arb_brick(), CHUNK_BRICK_VOLUME).prop_map(|bricks| {
            let mut c = Chunk::new();
            for (i, b) in bricks.into_iter().enumerate() {
                c.set_brick(i, b);
            }
            c
        })
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn round_trip(chunk in arb_chunk()) {
            let map = MaterialMap::identity(40);
            let bytes = encode_chunk(&chunk, &map).unwrap();
            prop_assert!(bytes.len() <= MAX_ENCODED_CHUNK_BYTES);
            let back = decode_chunk(CHUNK_FORMAT_VERSION, &bytes, &map).unwrap();
            prop_assert!(same(&chunk, &back));
            prop_assert_eq!(back.dirty(), 0);
        }

        #[test]
        fn decode_never_panics_on_garbage(bytes in proptest::collection::vec(any::<u8>(), 0..600)) {
            let _ = decode_chunk(CHUNK_FORMAT_VERSION, &bytes, &MaterialMap::identity(40));
        }
    }

    #[test]
    fn all_air_chunk_is_tiny() {
        let bytes = encode_chunk(&Chunk::new(), &MaterialMap::identity(1)).unwrap();
        assert_eq!(bytes.len(), 64 * 5);
    }

    #[test]
    fn remap_applies_to_all_brick_kinds() {
        let m = |i: u16| Voxel::from_material(MaterialId(i));
        let mut c = Chunk::new();
        c.set_brick(0, Brick::Uniform(m(1)));
        let mut a = [m(1); BRICK_VOLUME];
        a[3] = m(2);
        c.set_brick(1, Brick::from_array(&a));
        for (i, v) in a.iter_mut().enumerate() {
            *v = m(i as u16 % 30 + 1);
        }
        c.set_brick(2, Brick::from_array(&a));
        // Shift every id by 10 on the way out, and back on the way in.
        let out = MaterialMap::new((0..40).map(|i| i + 10).collect());
        let back = MaterialMap::new((0..60u16).map(|i| i.saturating_sub(10)).collect());
        let bytes = encode_chunk(&c, &out).unwrap();
        let raw = decode_chunk(1, &bytes, &MaterialMap::identity(60)).unwrap();
        assert_eq!(raw.get(UVec3::ZERO).material(), MaterialId(11));
        assert_eq!(raw.get(UVec3::new(8, 0, 0)).material(), MaterialId(11));
        assert_eq!(raw.get(UVec3::new(11, 0, 0)).material(), MaterialId(12));
        let restored = decode_chunk(1, &bytes, &back).unwrap();
        assert!(same(&c, &restored));
    }

    #[test]
    fn rejects_unknown_material_and_bad_data() {
        let mut c = Chunk::new();
        c.set(UVec3::ZERO, Voxel::from_material(MaterialId(5)));
        assert_eq!(
            encode_chunk(&c, &MaterialMap::identity(3)),
            Err(CodecError::UnknownMaterial(5))
        );
        let map = MaterialMap::identity(8);
        let good = encode_chunk(&c, &map).unwrap();
        assert!(matches!(
            decode_chunk(9, &good, &map),
            Err(CodecError::UnsupportedVersion(9))
        ));
        assert!(decode_chunk(1, &good[..good.len() - 1], &map).is_err());
        let mut trailing = good.clone();
        trailing.push(0);
        assert!(decode_chunk(1, &trailing, &map).is_err());
        let mut bad_tag = good;
        bad_tag[0] = 7;
        assert!(decode_chunk(1, &bad_tag, &map).is_err());
        assert!(decode_chunk(1, &[], &map).is_err());
    }
}
