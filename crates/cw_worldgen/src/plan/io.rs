//! Plan cache files: a versioned binary container with LZ4-compressed little-endian maps.
//!
//! Layout: magic `CWPLAN\0\0`, `u32` format version, the [`WorldConfig`] (`u64` seed and five
//! `f32`), `u32` width and height, two name tables (`u32` count, then `u16` length + UTF-8
//! each), then the maps in a fixed order, each as `u32` compressed length + LZ4 block with
//! prepended size. The file is a regenerable cache keyed by seed and config hash.

use super::{WorldPlan, classify};
use crate::config::WorldConfig;
use crate::error::WorldgenError;
use crate::grid::Grid;
use std::path::Path;

const MAGIC: &[u8; 8] = b"CWPLAN\0\0";
const VERSION: u32 = 1;

pub(super) fn save(plan: &WorldPlan, path: &Path) -> Result<(), WorldgenError> {
    let mut out: Vec<u8> = Vec::with_capacity(plan.memory_bytes() / 2);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    let c = &plan.config;
    out.extend_from_slice(&c.seed.to_le_bytes());
    for v in [
        c.size_m.0,
        c.size_m.1,
        c.height_m,
        c.sea_level_m,
        c.plan_cell_m,
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&(plan.height.w as u32).to_le_bytes());
    out.extend_from_slice(&(plan.height.h as u32).to_le_bytes());
    for names in [&plan.biome_names, &plan.province_names] {
        out.extend_from_slice(&(names.len() as u32).to_le_bytes());
        for n in names {
            out.extend_from_slice(&(n.len() as u16).to_le_bytes());
            out.extend_from_slice(n.as_bytes());
        }
    }
    for g in [
        &plan.height,
        &plan.water_level,
        &plan.discharge,
        &plan.sediment,
        &plan.temperature,
        &plan.precipitation,
    ] {
        let raw: Vec<u8> = g.data.iter().flat_map(|v| v.to_le_bytes()).collect();
        block(&mut out, &raw);
    }
    for g in [&plan.biome, &plan.rock, &plan.flags] {
        block(&mut out, &g.data);
    }
    let raw: Vec<u8> = plan
        .flow_to
        .data
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    block(&mut out, &raw);

    // Write to a temporary file and rename so a crash never leaves a truncated cache.
    let tmp = path.with_extension("tmp");
    let io = |p: &Path, source| WorldgenError::Io {
        path: p.to_path_buf(),
        source,
    };
    std::fs::write(&tmp, &out).map_err(|e| io(&tmp, e))?;
    std::fs::rename(&tmp, path).map_err(|e| io(path, e))
}

fn block(out: &mut Vec<u8>, raw: &[u8]) {
    let packed = lz4_flex::block::compress_prepend_size(raw);
    out.extend_from_slice(&(packed.len() as u32).to_le_bytes());
    out.extend_from_slice(&packed);
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
    path: &'a Path,
}

impl<'a> Reader<'a> {
    fn bad(&self, reason: impl Into<String>) -> WorldgenError {
        WorldgenError::BadPlanFile {
            path: self.path.to_path_buf(),
            reason: reason.into(),
        }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], WorldgenError> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.bytes.len());
        let end = end.ok_or_else(|| self.bad("file is truncated"))?;
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32, WorldgenError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn f32(&mut self) -> Result<f32, WorldgenError> {
        Ok(f32::from_bits(self.u32()?))
    }

    fn u64(&mut self) -> Result<u64, WorldgenError> {
        let b = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        Ok(u64::from_le_bytes(a))
    }

    fn names(&mut self) -> Result<Vec<String>, WorldgenError> {
        let count = self.u32()? as usize;
        if count > 4096 {
            return Err(self.bad("implausible name table"));
        }
        let mut v = Vec::with_capacity(count);
        for _ in 0..count {
            let b = self.take(2)?;
            let len = usize::from(u16::from_le_bytes([b[0], b[1]]));
            let s = self.take(len)?;
            v.push(String::from_utf8(s.to_vec()).map_err(|_| self.bad("name is not UTF-8"))?);
        }
        Ok(v)
    }

    /// Reads one compressed block that must decompress to exactly `expected` bytes.
    fn block(&mut self, expected: usize) -> Result<Vec<u8>, WorldgenError> {
        let len = self.u32()? as usize;
        let packed = self.take(len)?;
        if packed.len() < 4 {
            return Err(self.bad("block too short"));
        }
        let declared = u32::from_le_bytes([packed[0], packed[1], packed[2], packed[3]]) as usize;
        if declared != expected {
            return Err(self.bad(format!("block holds {declared} bytes, expected {expected}")));
        }
        lz4_flex::block::decompress_size_prepended(packed)
            .map_err(|e| self.bad(format!("decompression failed: {e}")))
    }
}

fn f32_grid(r: &mut Reader<'_>, w: usize, h: usize) -> Result<Grid<f32>, WorldgenError> {
    let raw = r.block(w * h * 4)?;
    let data = raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    Ok(Grid::from_vec(w, h, data))
}

pub(super) fn load(path: &Path) -> Result<WorldPlan, WorldgenError> {
    let bytes = std::fs::read(path).map_err(|source| WorldgenError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut r = Reader {
        bytes: &bytes,
        pos: 0,
        path,
    };
    if r.take(8)? != MAGIC {
        return Err(r.bad("not a plan file (bad magic)"));
    }
    let version = r.u32()?;
    if version != VERSION {
        return Err(r.bad(format!(
            "format version {version}, this build reads {VERSION}"
        )));
    }
    let seed = r.u64()?;
    let config = WorldConfig {
        seed,
        size_m: (r.f32()?, r.f32()?),
        height_m: r.f32()?,
        sea_level_m: r.f32()?,
        plan_cell_m: r.f32()?,
    };
    let (w, h) = (r.u32()? as usize, r.u32()? as usize);
    config.validate().map_err(|e| r.bad(e.to_string()))?;
    if config.cells() != (w, h) {
        return Err(r.bad("grid size does not match the stored config"));
    }
    let biome_names = r.names()?;
    let province_names = r.names()?;
    let height = f32_grid(&mut r, w, h)?;
    let water_level = f32_grid(&mut r, w, h)?;
    let discharge = f32_grid(&mut r, w, h)?;
    let sediment = f32_grid(&mut r, w, h)?;
    let temperature = f32_grid(&mut r, w, h)?;
    let precipitation = f32_grid(&mut r, w, h)?;
    let biome = Grid::from_vec(w, h, r.block(w * h)?);
    let rock = Grid::from_vec(w, h, r.block(w * h)?);
    let flags = Grid::from_vec(w, h, r.block(w * h)?);
    let raw = r.block(w * h * 4)?;
    let flow_to = Grid::from_vec(
        w,
        h,
        raw.chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
    );
    if flow_to.data.iter().any(|&t| t as usize >= w * h) {
        return Err(r.bad("flow target out of range"));
    }
    let slope = classify::slope_grid(&height, config.plan_cell_m);
    Ok(WorldPlan {
        config,
        height,
        water_level,
        discharge,
        sediment,
        temperature,
        precipitation,
        biome,
        rock,
        flags,
        flow_to,
        biome_names,
        province_names,
        slope,
        timings: Vec::new(),
    })
}
