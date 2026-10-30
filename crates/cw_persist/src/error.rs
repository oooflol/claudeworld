//! Error types for persistence.

use cw_core::coords::ChunkPos;
use std::path::PathBuf;
use thiserror::Error;

/// Why a chunk blob could not be encoded or decoded.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CodecError {
    /// The blob was written by a chunk encoding this build does not know.
    #[error("unsupported chunk encoding version {0}")]
    UnsupportedVersion(u16),
    /// The blob ended early, has trailing bytes, or contains an invalid tag, count or index.
    #[error("malformed chunk data: {0}")]
    Malformed(String),
    /// A voxel (while encoding) or stored value (while decoding) refers to a material id that
    /// the active id mapping does not know.
    #[error("material id {0} is not in the material table")]
    UnknownMaterial(u16),
}

/// Errors from reading or writing a save directory.
#[derive(Debug, Error)]
pub enum PersistError {
    /// A filesystem operation failed.
    #[error("{} ({op}): {source}", path.display())]
    Io {
        /// The file or directory involved.
        path: PathBuf,
        /// What was being attempted.
        op: &'static str,
        /// The underlying error.
        source: std::io::Error,
    },
    /// `create` was called on a directory that already holds a save.
    #[error("{} already contains a save (meta.ron exists)", dir.display())]
    AlreadyExists {
        /// The save directory.
        dir: PathBuf,
    },
    /// `open` was called on a directory without `meta.ron`.
    #[error("{} is not a save directory (meta.ron missing)", dir.display())]
    NotASave {
        /// The directory.
        dir: PathBuf,
    },
    /// `meta.ron` could not be parsed.
    #[error("cannot parse {}: {source}", path.display())]
    MetaParse {
        /// The metadata file.
        path: PathBuf,
        /// The RON error.
        source: Box<ron::error::SpannedError>,
    },
    /// `meta.ron` could not be serialized.
    #[error("cannot serialize {}: {source}", path.display())]
    MetaSerialize {
        /// The metadata file.
        path: PathBuf,
        /// The RON error.
        source: Box<ron::Error>,
    },
    /// The save was written by a newer, incompatible format version.
    #[error("{}: format version {found} is not supported (this build reads up to {supported})", path.display())]
    UnsupportedVersion {
        /// The file.
        path: PathBuf,
        /// Version found in the file.
        found: u32,
        /// Highest version this build understands.
        supported: u32,
    },
    /// A region file does not start with the region magic.
    #[error("{}: not a region file (bad magic)", path.display())]
    BadMagic {
        /// The file.
        path: PathBuf,
    },
    /// A region file is truncated, inconsistent or otherwise damaged.
    #[error("{}: corrupt region file: {reason}", path.display())]
    CorruptRegion {
        /// The file.
        path: PathBuf,
        /// What is wrong.
        reason: String,
    },
    /// A chunk blob inside a region file is damaged or cannot be mapped.
    #[error("{}: chunk ({}, {}, {}): {source}", path.display(), chunk.0.x, chunk.0.y, chunk.0.z)]
    Chunk {
        /// The region file.
        path: PathBuf,
        /// The chunk.
        chunk: ChunkPos,
        /// The reason.
        source: CodecError,
    },
    /// The chunk cannot be stored (encoding failed).
    #[error("cannot encode chunk ({}, {}, {}): {source}", chunk.0.x, chunk.0.y, chunk.0.z)]
    Encode {
        /// The chunk.
        chunk: ChunkPos,
        /// The reason.
        source: CodecError,
    },
    /// The save uses a material that the current registry does not define.
    #[error("saved material `{name}` (id {saved_id}) is missing from the material registry")]
    MissingMaterial {
        /// Material name in the save.
        name: String,
        /// Its id in the save's table.
        saved_id: u16,
    },
    /// `meta.ron` lists the same material name twice.
    #[error("{}: material table lists `{name}` twice", path.display())]
    DuplicateMaterial {
        /// The metadata file.
        path: PathBuf,
        /// The duplicated name.
        name: String,
    },
    /// The material table would not fit in the 12-bit material id space.
    #[error("material table has {0} entries; at most 4096 are supported")]
    TooManyMaterials(usize),
    /// A region file would exceed the 4 GiB addressable by the format.
    #[error("region file {} would exceed 4 GiB", path.display())]
    RegionTooLarge {
        /// The region file.
        path: PathBuf,
    },
}
