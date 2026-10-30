//! Persistence for Claudeworld: a save directory with `meta.ron` and one region file per
//! 16^3 chunks. Only modified chunks are stored; everything else regenerates from the seed.
//!
//! The on-disk format is permanent: see the crate README for the byte layout and versioning
//! rules. Depends on `cw_core`, `cw_data` and `cw_voxel`.

pub mod codec;
pub mod error;
pub mod meta;
mod region;
pub mod save;

pub use codec::{
    CHUNK_FORMAT_VERSION, MAX_ENCODED_CHUNK_BYTES, MaterialMap, decode_chunk, encode_chunk,
};
pub use error::{CodecError, PersistError};
pub use meta::{META_FORMAT_VERSION, SaveMeta};
pub use region::{REGION_FORMAT_VERSION, REGION_MAGIC};
pub use save::{FlushStats, WorldSave};
