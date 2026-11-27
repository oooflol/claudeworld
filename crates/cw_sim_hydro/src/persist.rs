//! The hydro state that lives outside the voxels, as a file next to the save.
//!
//! It holds (1) water per cell outside the grid or in the grid at the time of writing (W units),
//! (2) the chunk columns whose sky-exposed voxel water is *superseded* by it (the window took
//! that water over; when such a column enters the window again the voxel water found there is
//! stale and is discarded), and (3) the soil moisture of columns that were in the window. A
//! checkpoint written at an autosave therefore describes the water as of the autosave whatever
//! the voxel chunks on disk look like.

use crate::columns::CELLS_PER_COLUMN;
use std::collections::{BTreeMap, BTreeSet};

const MAGIC: &[u8; 4] = b"HYD1";
/// Marks a cell whose soil moisture is not known.
pub const SOIL_UNKNOWN: u32 = u32::MAX;

/// Soil water (HU) of the 64 cells of a chunk column, row-major, [`SOIL_UNKNOWN`] where unknown.
pub type SoilColumn = [u32; CELLS_PER_COLUMN];

/// Decoded hydro state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HydroState {
    /// Water per cell (absolute cell coordinates) in W.
    pub water: BTreeMap<(i32, i32), u64>,
    /// Chunk columns whose voxel water is superseded.
    pub superseded: BTreeSet<(i32, i32)>,
    /// Soil moisture per chunk column.
    pub soil: BTreeMap<(i32, i32), SoilColumn>,
    /// Cells under blocks that an edit placed on soil: `(base ground um, held soil capacity
    /// HU)` (see `Hydro::rescan`). Optional trailing section of the file; absent in old files.
    pub sealed: BTreeMap<(i32, i32), (i32, u32)>,
}

/// Errors reading a state file.
#[derive(Debug, thiserror::Error)]
#[error("invalid hydro state file: {0}")]
pub struct StateError(pub &'static str);

impl HydroState {
    /// Serialises the state (little endian, run-length coded soil).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(self.water.len() as u32).to_le_bytes());
        for (&(x, z), &w) in &self.water {
            out.extend_from_slice(&x.to_le_bytes());
            out.extend_from_slice(&z.to_le_bytes());
            out.extend_from_slice(&w.to_le_bytes());
        }
        out.extend_from_slice(&(self.superseded.len() as u32).to_le_bytes());
        for &(x, z) in &self.superseded {
            out.extend_from_slice(&x.to_le_bytes());
            out.extend_from_slice(&z.to_le_bytes());
        }
        out.extend_from_slice(&(self.soil.len() as u32).to_le_bytes());
        for (&(x, z), col) in &self.soil {
            out.extend_from_slice(&x.to_le_bytes());
            out.extend_from_slice(&z.to_le_bytes());
            let mut i = 0;
            while i < col.len() {
                let mut run = 1;
                while i + run < col.len() && col[i + run] == col[i] && run < 255 {
                    run += 1;
                }
                out.push(run as u8);
                out.extend_from_slice(&col[i].to_le_bytes());
                i += run;
            }
        }
        out.extend_from_slice(&(self.sealed.len() as u32).to_le_bytes());
        for (&(x, z), &(base_um, cap_hu)) in &self.sealed {
            out.extend_from_slice(&x.to_le_bytes());
            out.extend_from_slice(&z.to_le_bytes());
            out.extend_from_slice(&base_um.to_le_bytes());
            out.extend_from_slice(&cap_hu.to_le_bytes());
        }
        out
    }

    /// Parses a state written by [`HydroState::encode`].
    pub fn decode(bytes: &[u8]) -> Result<Self, StateError> {
        let mut r = Reader { bytes, at: 0 };
        if r.take(4)? != MAGIC {
            return Err(StateError("bad magic"));
        }
        let mut state = HydroState::default();
        for _ in 0..r.u32()? {
            let (x, z, w) = (r.i32()?, r.i32()?, r.u64()?);
            state.water.insert((x, z), w);
        }
        for _ in 0..r.u32()? {
            let (x, z) = (r.i32()?, r.i32()?);
            state.superseded.insert((x, z));
        }
        for _ in 0..r.u32()? {
            let (x, z) = (r.i32()?, r.i32()?);
            let mut col = [SOIL_UNKNOWN; CELLS_PER_COLUMN];
            let mut i = 0;
            while i < col.len() {
                let run = usize::from(r.take(1)?[0]);
                let v = r.u32()?;
                if run == 0 || i + run > col.len() {
                    return Err(StateError("bad soil run"));
                }
                col[i..i + run].fill(v);
                i += run;
            }
            state.soil.insert((x, z), col);
        }
        if r.at < r.bytes.len() {
            for _ in 0..r.u32()? {
                let (x, z, base_um, cap_hu) = (r.i32()?, r.i32()?, r.i32()?, r.u32()?);
                state.sealed.insert((x, z), (base_um, cap_hu));
            }
        }
        Ok(state)
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], StateError> {
        let end = self.at.checked_add(n).ok_or(StateError("overflow"))?;
        let s = self
            .bytes
            .get(self.at..end)
            .ok_or(StateError("truncated"))?;
        self.at = end;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32, StateError> {
        let b: [u8; 4] = self.take(4)?.try_into().map_err(|_| StateError("size"))?;
        Ok(u32::from_le_bytes(b))
    }

    fn i32(&mut self) -> Result<i32, StateError> {
        Ok(self.u32()? as i32)
    }

    fn u64(&mut self) -> Result<u64, StateError> {
        let b: [u8; 8] = self.take(8)?.try_into().map_err(|_| StateError("size"))?;
        Ok(u64::from_le_bytes(b))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let mut s = HydroState::default();
        s.water.insert((-5, 7), 123_456_789_012);
        s.water.insert((9, 9), 1);
        s.superseded.insert((3, -4));
        let mut col = [SOIL_UNKNOWN; CELLS_PER_COLUMN];
        col[0] = 5;
        col[1] = 5;
        col[63] = 77;
        s.soil.insert((1, 2), col);
        s.sealed.insert((-3, 4), (-1200, 4000));
        let back = HydroState::decode(&s.encode()).expect("decode");
        assert_eq!(back, s);
        assert!(HydroState::decode(&s.encode()[..10]).is_err());
    }
}
