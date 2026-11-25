//! The air that lives outside the window, as a file next to the save.
//!
//! Only cells that differ from the ambient air beyond the store tolerance are kept (a sealed cave
//! whose oxygen ran out, a hot room); everything else is regenerated as ambient air when it
//! enters the window. A checkpoint written at an autosave holds the store and the non-ambient
//! cells of the window, so the file describes the air as of the autosave.

use crate::gas::{CellState, SLOTS};
use std::collections::BTreeMap;

const MAGIC: &[u8; 4] = b"ATM1";

/// Absolute cell coordinates `(x, y, z)` (cells of 0.8 m).
pub type CellKey = (i32, i32, i32);

/// Decoded atmosphere state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AtmosState {
    /// Non-ambient cells by absolute cell coordinates.
    pub cells: BTreeMap<CellKey, CellState>,
}

/// Errors reading a state file.
#[derive(Debug, thiserror::Error)]
#[error("invalid atmosphere state file: {0}")]
pub struct StateError(pub &'static str);

impl AtmosState {
    /// Serialises the state (little endian).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + self.cells.len() * (12 + 4 * (SLOTS + 1)));
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(self.cells.len() as u32).to_le_bytes());
        for (&(x, y, z), c) in &self.cells {
            for v in [x, y, z] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for m in c.moles {
                out.extend_from_slice(&m.to_le_bytes());
            }
            out.extend_from_slice(&c.energy.to_le_bytes());
        }
        out
    }

    /// Parses a state written by [`AtmosState::encode`].
    pub fn decode(bytes: &[u8]) -> Result<Self, StateError> {
        let mut r = Reader { bytes, at: 0 };
        if r.take(4)? != MAGIC {
            return Err(StateError("bad magic"));
        }
        let count = r.u32()?;
        let mut state = AtmosState::default();
        for _ in 0..count {
            let key = (r.i32()?, r.i32()?, r.i32()?);
            let mut c = CellState::default();
            for m in &mut c.moles {
                *m = r.u32()?;
            }
            c.energy = r.u32()?;
            state.cells.insert(key, c);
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let mut s = AtmosState::default();
        s.cells.insert(
            (-5, 7, 900),
            CellState {
                moles: [1, 2, 3, 4, 5, 6, 7, 8],
                energy: 123_456_789,
            },
        );
        s.cells.insert((0, 0, 0), CellState::default());
        let back = AtmosState::decode(&s.encode()).expect("decode");
        assert_eq!(back, s);
        assert!(AtmosState::decode(&s.encode()[..10]).is_err());
        assert!(AtmosState::decode(b"XXXX").is_err());
    }
}
