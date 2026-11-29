//! The climate state as a file next to the save (`climate_state.bin`).
//!
//! Format (little endian): magic `CLM1`, a `u32` format version, then the sections in order. A
//! reader accepts every version up to [`VERSION`]; worlds saved before the climate existed have
//! no file and start from the configured day.
//!
//! Version 1: ticks, window, grid description, the state of every block, the ledger, the events
//! started by hand and the footprints of events that were placed.

use crate::climate::Ledger;
use crate::config::ClimateError;
use crate::events::{EventId, EventKind, Footprint, WeatherEvent};
use cw_sim::climate::ClimateWindow;

const MAGIC: &[u8; 4] = b"CLM1";
/// The newest format version this code writes and reads.
pub const VERSION: u32 = 1;

/// The saved state of one block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SavedBlock {
    pub temp_k: f64,
    pub anomaly_k: f64,
    pub vapour_hu: i64,
    pub cloud_hu: i64,
    pub snow_hu: i64,
    pub snow_carry: f64,
    pub cmd: [f64; 3],
}

/// Everything that is saved.
#[derive(Clone, Debug, PartialEq)]
pub struct Saved {
    pub ticks: u64,
    pub window: Option<ClimateWindow>,
    pub block0: (i32, i32),
    pub size: (i32, i32),
    pub blocks: Vec<SavedBlock>,
    pub ledger: Ledger,
    pub manual: Vec<WeatherEvent>,
    pub placed: Vec<(EventId, Footprint)>,
}

struct Writer(Vec<u8>);

impl Writer {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn i32(&mut self, v: i32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn i64(&mut self, v: i64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f64(&mut self, v: f64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn footprint(&mut self, f: &Footprint) {
        match *f {
            Footprint::Everywhere => self.u8(0),
            Footprint::Disc { centre_m, radius_m } => {
                self.u8(1);
                for v in [centre_m.0, centre_m.1, radius_m] {
                    self.f64(v);
                }
            }
            Footprint::Rect { min_m, max_m } => {
                self.u8(2);
                for v in [min_m.0, min_m.1, max_m.0, max_m.1] {
                    self.f64(v);
                }
            }
            Footprint::Unplaced { unit, radius_m } => {
                self.u8(3);
                for v in [unit.0, unit.1, radius_m] {
                    self.f64(v);
                }
            }
        }
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], ClimateError> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.bytes.len());
        let end = end.ok_or(ClimateError::State("truncated"))?;
        let out = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(out)
    }
    fn array<const N: usize>(&mut self) -> Result<[u8; N], ClimateError> {
        let mut a = [0u8; N];
        a.copy_from_slice(self.take(N)?);
        Ok(a)
    }
    fn u8(&mut self) -> Result<u8, ClimateError> {
        Ok(self.array::<1>()?[0])
    }
    fn u32(&mut self) -> Result<u32, ClimateError> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    fn i32(&mut self) -> Result<i32, ClimateError> {
        Ok(i32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> Result<u64, ClimateError> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    fn i64(&mut self) -> Result<i64, ClimateError> {
        Ok(i64::from_le_bytes(self.array()?))
    }
    fn f64(&mut self) -> Result<f64, ClimateError> {
        Ok(f64::from_le_bytes(self.array()?))
    }
    fn footprint(&mut self) -> Result<Footprint, ClimateError> {
        Ok(match self.u8()? {
            0 => Footprint::Everywhere,
            1 => Footprint::Disc {
                centre_m: (self.f64()?, self.f64()?),
                radius_m: self.f64()?,
            },
            2 => Footprint::Rect {
                min_m: (self.f64()?, self.f64()?),
                max_m: (self.f64()?, self.f64()?),
            },
            3 => Footprint::Unplaced {
                unit: (self.f64()?, self.f64()?),
                radius_m: self.f64()?,
            },
            _ => return Err(ClimateError::State("unknown footprint")),
        })
    }
}

fn kind_code(k: EventKind) -> u8 {
    match k {
        EventKind::Storm => 0,
        EventKind::Cloudburst => 1,
        EventKind::Drought => 2,
    }
}

fn kind_of(code: u8) -> Result<EventKind, ClimateError> {
    Ok(match code {
        0 => EventKind::Storm,
        1 => EventKind::Cloudburst,
        2 => EventKind::Drought,
        _ => return Err(ClimateError::State("unknown event kind")),
    })
}

const LEDGER_FIELDS: usize = 11;

fn ledger_array(l: &Ledger) -> [u64; LEDGER_FIELDS] {
    [
        l.evaporated_hu,
        l.transpired_hu,
        l.import_relax_hu,
        l.export_relax_hu,
        l.import_event_hu,
        l.import_overdraft_hu,
        l.import_late_hu,
        l.export_late_hu,
        l.entered_hu,
        l.exited_hu,
        l.to_hydro_hu,
    ]
}

/// Serialises the state.
pub fn encode(s: &Saved) -> Vec<u8> {
    let mut w = Writer(Vec::with_capacity(64 + s.blocks.len() * 88));
    w.0.extend_from_slice(MAGIC);
    w.u32(VERSION);
    w.u64(s.ticks);
    match s.window {
        Some(win) => {
            w.u8(1);
            w.i32(win.origin_cell.0);
            w.i32(win.origin_cell.1);
            w.i32(win.cells);
        }
        None => w.u8(0),
    }
    w.i32(s.block0.0);
    w.i32(s.block0.1);
    w.i32(s.size.0);
    w.i32(s.size.1);
    for b in &s.blocks {
        w.f64(b.temp_k);
        w.f64(b.anomaly_k);
        w.i64(b.vapour_hu);
        w.i64(b.cloud_hu);
        w.i64(b.snow_hu);
        w.f64(b.snow_carry);
        for c in b.cmd {
            w.f64(c);
        }
    }
    for v in ledger_array(&s.ledger) {
        w.u64(v);
    }
    w.u32(s.manual.len() as u32);
    for e in &s.manual {
        w.u8(kind_code(e.kind));
        w.f64(e.start_s);
        w.f64(e.duration_s);
        w.f64(e.peak_m_s);
        w.footprint(&e.footprint);
    }
    w.u32(s.placed.len() as u32);
    for (id, f) in &s.placed {
        w.u8(id.0);
        w.u64(id.1);
        w.footprint(f);
    }
    w.0
}

/// Parses a state written by [`encode`].
pub fn decode(bytes: &[u8]) -> Result<Saved, ClimateError> {
    let mut r = Reader { bytes, pos: 0 };
    if r.take(4)? != MAGIC {
        return Err(ClimateError::State("bad magic"));
    }
    let version = r.u32()?;
    if version == 0 || version > VERSION {
        return Err(ClimateError::State("unknown version"));
    }
    let ticks = r.u64()?;
    let window = if r.u8()? == 1 {
        Some(ClimateWindow {
            origin_cell: (r.i32()?, r.i32()?),
            cells: r.i32()?,
        })
    } else {
        None
    };
    let block0 = (r.i32()?, r.i32()?);
    let size = (r.i32()?, r.i32()?);
    if size.0 < 0 || size.1 < 0 || i64::from(size.0) * i64::from(size.1) > 1 << 20 {
        return Err(ClimateError::State("implausible grid size"));
    }
    let mut blocks = Vec::with_capacity((size.0 * size.1) as usize);
    for _ in 0..size.0 * size.1 {
        blocks.push(SavedBlock {
            temp_k: r.f64()?,
            anomaly_k: r.f64()?,
            vapour_hu: r.i64()?,
            cloud_hu: r.i64()?,
            snow_hu: r.i64()?,
            snow_carry: r.f64()?,
            cmd: [r.f64()?, r.f64()?, r.f64()?],
        });
    }
    let mut l = [0u64; LEDGER_FIELDS];
    for v in &mut l {
        *v = r.u64()?;
    }
    let ledger = Ledger {
        evaporated_hu: l[0],
        transpired_hu: l[1],
        import_relax_hu: l[2],
        export_relax_hu: l[3],
        import_event_hu: l[4],
        import_overdraft_hu: l[5],
        import_late_hu: l[6],
        export_late_hu: l[7],
        entered_hu: l[8],
        exited_hu: l[9],
        to_hydro_hu: l[10],
    };
    let n = r.u32()? as usize;
    let mut manual = Vec::new();
    for _ in 0..n.min(1 << 16) {
        let kind = kind_of(r.u8()?)?;
        manual.push(WeatherEvent {
            kind,
            start_s: r.f64()?,
            duration_s: r.f64()?,
            peak_m_s: r.f64()?,
            footprint: r.footprint()?,
        });
    }
    let n = r.u32()? as usize;
    let mut placed = Vec::new();
    for _ in 0..n.min(1 << 16) {
        let id = EventId(r.u8()?, r.u64()?);
        placed.push((id, r.footprint()?));
    }
    Ok(Saved {
        ticks,
        window,
        block0,
        size,
        blocks,
        ledger,
        manual,
        placed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_errors() {
        let s = Saved {
            ticks: 123_456,
            window: Some(ClimateWindow {
                origin_cell: (-16, 32),
                cells: 64,
            }),
            block0: (-1, 1),
            size: (3, 2),
            blocks: (0..6)
                .map(|i| SavedBlock {
                    temp_k: 280.0 + f64::from(i),
                    anomaly_k: -1.5,
                    vapour_hu: 1_000_000 + i64::from(i),
                    cloud_hu: 5,
                    snow_hu: 7,
                    snow_carry: 0.25,
                    cmd: [1.0, 2.0, 3.0],
                })
                .collect(),
            ledger: Ledger {
                evaporated_hu: 1,
                to_hydro_hu: 11,
                ..Ledger::default()
            },
            manual: vec![WeatherEvent::storm(
                10.0,
                600.0,
                50.0,
                Footprint::Rect {
                    min_m: (0.0, 0.0),
                    max_m: (5.0, 5.0),
                },
            )],
            placed: vec![(
                EventId(0, 3),
                Footprint::Disc {
                    centre_m: (1.0, 2.0),
                    radius_m: 3.0,
                },
            )],
        };
        let bytes = encode(&s);
        assert_eq!(decode(&bytes).expect("decodes"), s);
        assert!(decode(&bytes[..bytes.len() - 3]).is_err());
        let mut bad = bytes.clone();
        bad[0] = b'X';
        assert!(decode(&bad).is_err());
        let mut future = bytes;
        future[4] = 99;
        assert!(decode(&future).is_err());
    }
}
