//! [`WorldSave`]: a thread-safe handle on a save directory.

use crate::codec::{CHUNK_FORMAT_VERSION, MaterialMap, decode_chunk, encode_chunk};
use crate::error::PersistError;
use crate::meta::{META_FORMAT_VERSION, SaveMeta, VersionProbe};
use crate::region::{self, Entry, RegionData, chunk_index, chunk_pos};
use cw_core::consts::MAX_MATERIALS;
use cw_core::coords::{ChunkPos, RegionPos};
use cw_core::time::SimTick;
use cw_data::MaterialRegistry;
use cw_voxel::Chunk;
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

const META_FILE: &str = "meta.ron";
const REGIONS_DIR: &str = "regions";
const TMP_SUFFIX: &str = ".tmp";

/// Locks a mutex, ignoring poisoning (the protected state is only ever replaced wholesale, so
/// a panic on another thread cannot leave it half-updated).
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn io_err(path: &Path, op: &'static str) -> impl FnOnce(std::io::Error) -> PersistError {
    let path = path.to_path_buf();
    move |source| PersistError::Io { path, op, source }
}

/// Writes `bytes` to `path` crash-safely: temp file in the same directory, fsync, rename.
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), PersistError> {
    let mut tmp_name = path.as_os_str().to_owned();
    tmp_name.push(TMP_SUFFIX);
    let tmp = PathBuf::from(tmp_name);
    let write = || -> Result<(), PersistError> {
        let mut f = std::fs::File::create(&tmp).map_err(io_err(&tmp, "create temp file"))?;
        f.write_all(bytes)
            .map_err(io_err(&tmp, "write temp file"))?;
        f.sync_all().map_err(io_err(&tmp, "sync temp file"))?;
        drop(f);
        std::fs::rename(&tmp, path).map_err(io_err(path, "rename temp file into place"))
    };
    let result = write();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    } else if let Some(parent) = path.parent() {
        // Best effort: persist the rename itself.
        if let Ok(d) = std::fs::File::open(parent) {
            let _ = d.sync_all();
        }
    }
    result
}

/// What a [`WorldSave::flush`] wrote.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlushStats {
    /// Region files (re)written.
    pub regions_written: usize,
    /// Region files deleted because their last chunk was removed.
    pub regions_removed: usize,
    /// Whether `meta.ron` was rewritten.
    pub meta_written: bool,
}

#[derive(Default)]
struct RegionState {
    /// `None` until first accessed.
    data: Option<RegionData>,
    dirty: bool,
}

struct MetaState {
    meta: SaveMeta,
    dirty: bool,
}

/// An open save directory.
///
/// All methods take `&self` and may be called from any thread. Each region has its own lock,
/// held only while its in-memory index is touched; chunk encoding, compression and
/// decompression happen outside the lock. Stored chunks stay in memory (compressed) until
/// [`WorldSave::flush`] writes the changed regions.
///
/// Material ids inside region files are *file ids* (indices into `meta.ron`'s material table).
/// `open` builds the translation to and from the current registry's ids.
pub struct WorldSave {
    dir: PathBuf,
    regions_dir: PathBuf,
    meta: Mutex<MetaState>,
    to_file: MaterialMap,
    to_current: MaterialMap,
    regions: Mutex<BTreeMap<RegionPos, Arc<Mutex<RegionState>>>>,
    flush_lock: Mutex<()>,
}

impl WorldSave {
    /// Creates a new save in `dir` (created if missing). Fails if `dir` already holds a save.
    ///
    /// `meta.materials` and `meta.format_version` are overwritten: the material table is taken
    /// from `registry` in id order.
    pub fn create(
        dir: &Path,
        mut meta: SaveMeta,
        registry: &MaterialRegistry,
    ) -> Result<Self, PersistError> {
        let regions_dir = dir.join(REGIONS_DIR);
        std::fs::create_dir_all(&regions_dir).map_err(io_err(&regions_dir, "create directory"))?;
        let meta_path = dir.join(META_FILE);
        if meta_path.exists() {
            return Err(PersistError::AlreadyExists {
                dir: dir.to_path_buf(),
            });
        }
        meta.format_version = META_FORMAT_VERSION;
        meta.materials = registry.iter().map(|(_, m)| m.name.clone()).collect();
        write_meta(&meta_path, &meta)?;
        tracing::info!(dir = %dir.display(), "created save");
        Self::assemble(dir, meta, registry, false)
    }

    /// Opens an existing save and maps its material table onto `registry`.
    ///
    /// Errors if a saved material is missing from the registry (no silent substitution). Registry
    /// materials the save has not seen are appended to the save's table (and `meta.ron` is
    /// rewritten immediately). Leftover `*.tmp` files from an interrupted write are deleted.
    pub fn open(dir: &Path, registry: &MaterialRegistry) -> Result<Self, PersistError> {
        let meta_path = dir.join(META_FILE);
        let text = match std::fs::read_to_string(&meta_path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(PersistError::NotASave {
                    dir: dir.to_path_buf(),
                });
            }
            Err(e) => return Err(io_err(&meta_path, "read")(e)),
        };
        let parse_err = |source| PersistError::MetaParse {
            path: meta_path.clone(),
            source: Box::new(source),
        };
        let probe: VersionProbe = ron::from_str(&text).map_err(parse_err)?;
        if probe.format_version > META_FORMAT_VERSION {
            return Err(PersistError::UnsupportedVersion {
                path: meta_path,
                found: probe.format_version,
                supported: META_FORMAT_VERSION,
            });
        }
        // Future versions are migrated here, before the full parse (see README).
        let meta: SaveMeta = ron::from_str(&text).map_err(parse_err)?;
        Self::assemble(dir, meta, registry, true)
    }

    fn assemble(
        dir: &Path,
        mut meta: SaveMeta,
        registry: &MaterialRegistry,
        clean_tmp: bool,
    ) -> Result<Self, PersistError> {
        let meta_path = dir.join(META_FILE);
        let regions_dir = dir.join(REGIONS_DIR);
        std::fs::create_dir_all(&regions_dir).map_err(io_err(&regions_dir, "create directory"))?;
        if clean_tmp {
            remove_stale_tmp(dir);
            remove_stale_tmp(&regions_dir);
        }

        // File id (table index) -> current registry id.
        let mut by_name: std::collections::HashMap<&str, u16> = std::collections::HashMap::new();
        let mut to_current = Vec::with_capacity(meta.materials.len());
        for (file_id, name) in meta.materials.iter().enumerate() {
            if by_name.insert(name, file_id as u16).is_some() {
                return Err(PersistError::DuplicateMaterial {
                    path: meta_path,
                    name: name.clone(),
                });
            }
            let id = registry
                .id_of(name)
                .ok_or_else(|| PersistError::MissingMaterial {
                    name: name.clone(),
                    saved_id: file_id as u16,
                })?;
            to_current.push(id.0);
        }
        // Current registry id -> file id, appending materials the save has not seen.
        let mut appended = Vec::new();
        let mut to_file = Vec::with_capacity(registry.len());
        for (_, m) in registry.iter() {
            let file_id = match by_name.get(m.name.as_str()) {
                Some(&f) => f,
                None => {
                    let f = meta.materials.len() + appended.len();
                    appended.push(m.name.clone());
                    f as u16
                }
            };
            to_file.push(file_id);
        }
        let total = meta.materials.len() + appended.len();
        if total > MAX_MATERIALS {
            return Err(PersistError::TooManyMaterials(total));
        }
        if !appended.is_empty() {
            tracing::info!(
                count = appended.len(),
                "appending new materials to save table"
            );
            for name in &appended {
                // Safe: names came from the registry, so the lookup cannot fail.
                if let Some(id) = registry.id_of(name) {
                    to_current.push(id.0);
                }
            }
            meta.materials.extend(appended);
            write_meta(&meta_path, &meta)?;
        }

        Ok(Self {
            dir: dir.to_path_buf(),
            regions_dir,
            meta: Mutex::new(MetaState { meta, dirty: false }),
            to_file: MaterialMap::new(to_file),
            to_current: MaterialMap::new(to_current),
            regions: Mutex::new(BTreeMap::new()),
            flush_lock: Mutex::new(()),
        })
    }

    /// The save directory.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// A copy of the current metadata.
    pub fn meta(&self) -> SaveMeta {
        lock(&self.meta).meta.clone()
    }

    /// Records the tick to be written as `last_saved_tick` by the next [`flush`](Self::flush).
    pub fn set_last_saved_tick(&self, tick: SimTick) {
        let mut m = lock(&self.meta);
        if m.meta.last_saved_tick != tick {
            m.meta.last_saved_tick = tick;
            m.dirty = true;
        }
    }

    fn region_path(&self, region: RegionPos) -> PathBuf {
        self.regions_dir.join(region::file_name(region))
    }

    /// Runs `f` on the (lazily loaded) data of the region containing `pos`.
    fn with_region<R>(
        &self,
        region: RegionPos,
        f: impl FnOnce(&mut RegionState, &mut RegionData) -> R,
    ) -> Result<R, PersistError> {
        let slot = {
            let mut map = lock(&self.regions);
            Arc::clone(map.entry(region).or_default())
        };
        let mut state = lock(&slot);
        let mut data = match state.data.take() {
            Some(d) => d,
            None => self.read_region(region)?,
        };
        let r = f(&mut state, &mut data);
        state.data = Some(data);
        Ok(r)
    }

    fn read_region(&self, region: RegionPos) -> Result<RegionData, PersistError> {
        let path = self.region_path(region);
        match std::fs::read(&path) {
            Ok(bytes) => region::parse(&path, region, &bytes),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(RegionData::new()),
            Err(e) => Err(io_err(&path, "read region file")(e)),
        }
    }

    /// Whether a modified version of the chunk is stored.
    pub fn has_chunk(&self, pos: ChunkPos) -> Result<bool, PersistError> {
        let idx = chunk_index(pos);
        self.with_region(pos.region(), |_, d| d.contains_key(&idx))
    }

    /// Loads a stored chunk, or `None` if it was never modified (generate it instead).
    ///
    /// The returned chunk has no dirty bricks.
    pub fn load_chunk(&self, pos: ChunkPos) -> Result<Option<Chunk>, PersistError> {
        let idx = chunk_index(pos);
        let Some(entry) = self.with_region(pos.region(), |_, d| d.get(&idx).cloned())? else {
            return Ok(None);
        };
        let chunk_err = |source| PersistError::Chunk {
            path: self.region_path(pos.region()),
            chunk: pos,
            source,
        };
        let raw = region::decompress(&entry.blob, entry.raw_len).map_err(chunk_err)?;
        decode_chunk(entry.chunk_format, &raw, &self.to_current)
            .map(Some)
            .map_err(chunk_err)
    }

    /// Stores (replaces) the chunk's contents. Written to disk by the next [`flush`](Self::flush).
    pub fn store_chunk(&self, pos: ChunkPos, chunk: &Chunk) -> Result<(), PersistError> {
        let encode_err = |source| PersistError::Encode { chunk: pos, source };
        let raw = encode_chunk(chunk, &self.to_file).map_err(encode_err)?;
        let blob = region::compress(&raw).map_err(encode_err)?;
        let entry = Entry {
            chunk_format: CHUNK_FORMAT_VERSION,
            raw_len: raw.len() as u32,
            blob,
        };
        let idx = chunk_index(pos);
        self.with_region(pos.region(), |st, d| {
            d.insert(idx, entry);
            st.dirty = true;
        })
    }

    /// Forgets the stored chunk so it regenerates from the seed. Returns whether one was stored.
    pub fn remove_chunk(&self, pos: ChunkPos) -> Result<bool, PersistError> {
        let idx = chunk_index(pos);
        self.with_region(pos.region(), |st, d| {
            let existed = d.remove(&idx).is_some();
            st.dirty |= existed;
            existed
        })
    }

    /// Positions of all stored chunks in the (already loaded or loadable) region, sorted.
    pub fn stored_chunks_in_region(
        &self,
        region: RegionPos,
    ) -> Result<Vec<ChunkPos>, PersistError> {
        self.with_region(region, |_, d| {
            d.keys().map(|&i| chunk_pos(region, i)).collect()
        })
    }

    /// Writes every changed region and the metadata to disk (each atomically).
    ///
    /// Regions whose last chunk was removed are deleted. On error the failed region stays
    /// dirty, so a later flush retries it.
    pub fn flush(&self) -> Result<FlushStats, PersistError> {
        let _serial = lock(&self.flush_lock);
        let mut stats = FlushStats::default();
        // The metadata goes first: it may only ever list *more* than the regions need.
        {
            let mut m = lock(&self.meta);
            if m.dirty {
                write_meta(&self.dir.join(META_FILE), &m.meta)?;
                m.dirty = false;
                stats.meta_written = true;
            }
        }
        let slots: Vec<(RegionPos, Arc<Mutex<RegionState>>)> = lock(&self.regions)
            .iter()
            .map(|(&p, s)| (p, Arc::clone(s)))
            .collect();
        for (rp, slot) in slots {
            let mut st = lock(&slot);
            if !st.dirty {
                continue;
            }
            let Some(data) = st.data.as_ref() else {
                continue;
            };
            let path = self.region_path(rp);
            if data.is_empty() {
                match std::fs::remove_file(&path) {
                    Ok(()) => stats.regions_removed += 1,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(io_err(&path, "remove empty region file")(e)),
                }
            } else {
                let bytes = region::serialize(&path, rp, data)?;
                write_atomic(&path, &bytes)?;
                stats.regions_written += 1;
            }
            st.dirty = false;
        }
        Ok(stats)
    }
}

fn write_meta(path: &Path, meta: &SaveMeta) -> Result<(), PersistError> {
    let text =
        ron::ser::to_string_pretty(meta, ron::ser::PrettyConfig::default()).map_err(|source| {
            PersistError::MetaSerialize {
                path: path.to_path_buf(),
                source: Box::new(source),
            }
        })?;
    write_atomic(path, text.as_bytes())
}

/// Deletes `*.tmp` files left by an interrupted write. Failures are logged, not fatal: a stale
/// temp file is never read.
fn remove_stale_tmp(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().is_some_and(|e| e == "tmp") {
            match std::fs::remove_file(&path) {
                Ok(()) => tracing::warn!(path = %path.display(), "removed stale temp file"),
                Err(e) => {
                    tracing::warn!(path = %path.display(), error = %e, "cannot remove stale temp file")
                }
            }
        }
    }
}
