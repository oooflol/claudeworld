//! Region file format (version 1) and chunk blob compression.
//!
//! ```text
//! header (24 bytes)   magic "CWRG" | u16 version | u16 flags (0) | u32 chunk count | i32 x, y, z region pos
//! table (16 bytes/e)  u16 chunk index | u16 chunk encoding version | u32 offset | u32 compressed len | u32 raw len
//! blobs               zstd frames (with content checksum), back to back, in table order
//! ```
//!
//! All integers are little-endian. Table entries are sorted by strictly increasing chunk index
//! (`x + 16 * (y + 16 * z)` inside the region); offsets are absolute from the file start and the
//! blobs are contiguous and end exactly at the end of the file.

use crate::codec::MAX_ENCODED_CHUNK_BYTES;
use crate::error::{CodecError, PersistError};
use cw_core::consts::REGION_CHUNKS;
use cw_core::coords::{ChunkPos, RegionPos};
use std::collections::BTreeMap;
use std::path::Path;

/// First four bytes of every region file.
pub const REGION_MAGIC: [u8; 4] = *b"CWRG";
/// The region file format version written by this build (and the highest one it reads).
pub const REGION_FORMAT_VERSION: u16 = 1;

const HEADER_LEN: usize = 24;
const ENTRY_LEN: usize = 16;
/// Number of chunks in a region.
pub(crate) const REGION_CHUNK_COUNT: usize =
    (REGION_CHUNKS * REGION_CHUNKS * REGION_CHUNKS) as usize;
/// zstd compression level for chunk blobs.
const ZSTD_LEVEL: i32 = 3;

/// One stored chunk: its compressed blob plus what is needed to decode it.
#[derive(Clone, Debug)]
pub(crate) struct Entry {
    /// Chunk encoding version of the (decompressed) blob.
    pub chunk_format: u16,
    /// Length of the decompressed blob.
    pub raw_len: u32,
    /// The zstd frame.
    pub blob: Vec<u8>,
}

/// All stored chunks of a region, keyed by chunk index inside the region.
pub(crate) type RegionData = BTreeMap<u16, Entry>;

/// Linear index (x-fastest) of a chunk inside its region.
pub(crate) fn chunk_index(pos: ChunkPos) -> u16 {
    let l = pos.local_in_region();
    (l.x + 16 * (l.y + 16 * l.z)) as u16
}

/// Inverse of [`chunk_index`].
pub(crate) fn chunk_pos(region: RegionPos, index: u16) -> ChunkPos {
    let i = i32::from(index);
    let local = cw_core::glam::IVec3::new(i % 16, (i / 16) % 16, i / 256);
    ChunkPos(region.chunk_origin().0 + local)
}

/// File name of a region, e.g. `r.0.-1.3.cwr`.
pub(crate) fn file_name(region: RegionPos) -> String {
    format!("r.{}.{}.{}.cwr", region.0.x, region.0.y, region.0.z)
}

/// Compresses an encoded chunk into a zstd frame with a content checksum.
pub(crate) fn compress(raw: &[u8]) -> Result<Vec<u8>, CodecError> {
    let malformed = |e: std::io::Error| CodecError::Malformed(format!("zstd compress: {e}"));
    let mut c = zstd::bulk::Compressor::new(ZSTD_LEVEL).map_err(malformed)?;
    c.include_checksum(true).map_err(malformed)?;
    c.compress(raw).map_err(malformed)
}

/// Decompresses a blob that must expand to exactly `raw_len` bytes; the frame checksum is
/// verified by zstd.
pub(crate) fn decompress(blob: &[u8], raw_len: u32) -> Result<Vec<u8>, CodecError> {
    let malformed = |e: std::io::Error| CodecError::Malformed(format!("zstd decompress: {e}"));
    let mut d = zstd::bulk::Decompressor::new().map_err(malformed)?;
    let raw = d.decompress(blob, raw_len as usize).map_err(malformed)?;
    if raw.len() != raw_len as usize {
        return Err(CodecError::Malformed(format!(
            "decompressed to {} bytes, table says {raw_len}",
            raw.len()
        )));
    }
    Ok(raw)
}

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// Parses and fully validates a region file. `region` is the position implied by the file name;
/// a mismatch with the header is an error.
pub(crate) fn parse(
    path: &Path,
    region: RegionPos,
    bytes: &[u8],
) -> Result<RegionData, PersistError> {
    let corrupt = |reason: String| PersistError::CorruptRegion {
        path: path.to_path_buf(),
        reason,
    };
    if bytes.len() < 4 || bytes[..4] != REGION_MAGIC {
        return Err(PersistError::BadMagic {
            path: path.to_path_buf(),
        });
    }
    if bytes.len() < HEADER_LEN {
        return Err(corrupt(format!("header truncated ({} bytes)", bytes.len())));
    }
    let version = u16_at(bytes, 4);
    if version > REGION_FORMAT_VERSION {
        return Err(PersistError::UnsupportedVersion {
            path: path.to_path_buf(),
            found: u32::from(version),
            supported: u32::from(REGION_FORMAT_VERSION),
        });
    }
    if version == 0 {
        return Err(corrupt("format version 0".to_string()));
    }
    // Version 1 is the only version so far; future versions are migrated here (see README).
    let flags = u16_at(bytes, 6);
    if flags != 0 {
        return Err(corrupt(format!("unknown flags {flags:#06x}")));
    }
    let count = u32_at(bytes, 8) as usize;
    let header_pos = RegionPos::new(
        u32_at(bytes, 12) as i32,
        u32_at(bytes, 16) as i32,
        u32_at(bytes, 20) as i32,
    );
    if header_pos != region {
        return Err(corrupt(format!(
            "header says region {:?} but the file name says {:?}",
            header_pos.0.to_array(),
            region.0.to_array()
        )));
    }
    if count > REGION_CHUNK_COUNT {
        return Err(corrupt(format!(
            "chunk count {count} exceeds {REGION_CHUNK_COUNT}"
        )));
    }
    let table_end = HEADER_LEN + count * ENTRY_LEN;
    if bytes.len() < table_end {
        return Err(corrupt(format!(
            "table truncated: {count} entries need {table_end} bytes, file has {}",
            bytes.len()
        )));
    }

    let mut data = RegionData::new();
    let mut cursor = table_end;
    let mut prev: Option<u16> = None;
    for e in 0..count {
        let at = HEADER_LEN + e * ENTRY_LEN;
        let index = u16_at(bytes, at);
        let chunk_format = u16_at(bytes, at + 2);
        let offset = u32_at(bytes, at + 4) as usize;
        let len = u32_at(bytes, at + 8) as usize;
        let raw_len = u32_at(bytes, at + 12);
        let at_chunk = chunk_pos(region, index.min(REGION_CHUNK_COUNT as u16 - 1));
        let ctx = |what: &str| {
            corrupt(format!(
                "table entry {e} (chunk {:?}): {what}",
                at_chunk.0.to_array()
            ))
        };
        if usize::from(index) >= REGION_CHUNK_COUNT {
            return Err(ctx(&format!("chunk index {index} out of range")));
        }
        if prev.is_some_and(|p| p >= index) {
            return Err(ctx("chunk indices are not strictly increasing"));
        }
        prev = Some(index);
        if offset != cursor {
            return Err(ctx(&format!(
                "offset {offset}, expected {cursor} (blobs must be contiguous)"
            )));
        }
        let end = offset
            .checked_add(len)
            .filter(|&end| end <= bytes.len())
            .ok_or_else(|| {
                ctx(&format!(
                    "blob {offset}..+{len} lies beyond the file ({} bytes)",
                    bytes.len()
                ))
            })?;
        if raw_len as usize > MAX_ENCODED_CHUNK_BYTES {
            return Err(ctx(&format!(
                "raw length {raw_len} exceeds the maximum chunk size"
            )));
        }
        cursor = end;
        data.insert(
            index,
            Entry {
                chunk_format,
                raw_len,
                blob: bytes[offset..end].to_vec(),
            },
        );
    }
    if cursor != bytes.len() {
        return Err(corrupt(format!(
            "{} unexpected trailing bytes after the last blob",
            bytes.len() - cursor
        )));
    }
    Ok(data)
}

/// Serializes a region file. Fails only if the file would exceed 4 GiB.
pub(crate) fn serialize(
    path: &Path,
    region: RegionPos,
    data: &RegionData,
) -> Result<Vec<u8>, PersistError> {
    let too_large = || PersistError::RegionTooLarge {
        path: path.to_path_buf(),
    };
    let table_end = HEADER_LEN + data.len() * ENTRY_LEN;
    let total = data
        .values()
        .try_fold(table_end, |acc, e| acc.checked_add(e.blob.len()))
        .filter(|&t| u32::try_from(t).is_ok())
        .ok_or_else(too_large)?;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&REGION_MAGIC);
    out.extend_from_slice(&REGION_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    for c in region.0.to_array() {
        out.extend_from_slice(&c.to_le_bytes());
    }
    let mut offset = table_end as u32;
    for (&index, e) in data {
        out.extend_from_slice(&index.to_le_bytes());
        out.extend_from_slice(&e.chunk_format.to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        out.extend_from_slice(&(e.blob.len() as u32).to_le_bytes());
        out.extend_from_slice(&e.raw_len.to_le_bytes());
        offset += e.blob.len() as u32;
    }
    for e in data.values() {
        out.extend_from_slice(&e.blob);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> (RegionPos, RegionData) {
        let mut d = RegionData::new();
        for (i, idx) in [0u16, 5, 4095].into_iter().enumerate() {
            let raw = vec![i as u8; 300];
            d.insert(
                idx,
                Entry {
                    chunk_format: 1,
                    raw_len: raw.len() as u32,
                    blob: compress(&raw).unwrap(),
                },
            );
        }
        (RegionPos::new(-1, 2, 3), d)
    }

    #[test]
    fn index_round_trip() {
        let r = RegionPos::new(-2, 1, 0);
        for i in [0u16, 1, 16, 256, 4095, 1234] {
            let p = chunk_pos(r, i);
            assert_eq!(p.region(), r);
            assert_eq!(chunk_index(p), i);
        }
    }

    #[test]
    fn serialize_parse_round_trip() {
        let (r, d) = sample();
        let p = Path::new("x.cwr");
        let bytes = serialize(p, r, &d).unwrap();
        let back = parse(p, r, &bytes).unwrap();
        assert_eq!(back.len(), 3);
        for (k, e) in &d {
            let b = &back[k];
            assert_eq!(
                (b.chunk_format, b.raw_len, &b.blob),
                (e.chunk_format, e.raw_len, &e.blob)
            );
        }
        assert_eq!(decompress(&back[&5].blob, 300).unwrap(), vec![1u8; 300]);
    }

    #[test]
    fn parse_rejects_damage() {
        let (r, d) = sample();
        let p = Path::new("x.cwr");
        let good = serialize(p, r, &d).unwrap();
        assert!(parse(p, r, &good).is_ok());
        // Wrong region.
        assert!(parse(p, RegionPos::new(0, 0, 0), &good).is_err());
        // Bad magic.
        let mut bad = good.clone();
        bad[0] = b'X';
        assert!(matches!(
            parse(p, r, &bad),
            Err(PersistError::BadMagic { .. })
        ));
        // Newer version.
        let mut bad = good.clone();
        bad[4] = 2;
        assert!(matches!(
            parse(p, r, &bad),
            Err(PersistError::UnsupportedVersion { found: 2, .. })
        ));
        // Truncation at every length is an error, never a panic.
        for n in 0..good.len() {
            assert!(parse(p, r, &good[..n]).is_err(), "len {n}");
        }
        // Trailing garbage.
        let mut bad = good.clone();
        bad.push(0);
        assert!(parse(p, r, &bad).is_err());
        // A flipped payload bit is caught by the zstd checksum when decoding.
        let mut bad = good.clone();
        let last = bad.len() - 1;
        bad[last] ^= 0x40;
        let parsed = parse(p, r, &bad).unwrap();
        assert!(decompress(&parsed[&4095].blob, 300).is_err());
    }
}
