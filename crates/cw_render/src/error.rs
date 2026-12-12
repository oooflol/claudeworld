//! Errors from the renderer.

use thiserror::Error;

/// Errors from GPU buffer setup and shader compilation.
#[derive(Debug, Error)]
pub enum RenderError {
    /// A required buffer exceeds the device limits. The scene is never shrunk silently.
    #[error(
        "{what} needs {needed_bytes} bytes but the device allows a storage binding of \
         {binding_limit_bytes} bytes and a buffer of {buffer_limit_bytes} bytes; \
         pool paging is not implemented, reduce the scene size or raise the limits"
    )]
    BufferTooLarge {
        /// Which buffer.
        what: &'static str,
        /// Bytes required.
        needed_bytes: u64,
        /// `max_storage_buffer_binding_size` of the device.
        binding_limit_bytes: u64,
        /// `max_buffer_size` of the device.
        buffer_limit_bytes: u64,
    },
    /// The far terrain maps are unusable.
    #[error("invalid far terrain: {0}")]
    InvalidFarTerrain(String),
    /// The pool allocator ran out of slots during the initial upload (internal sizing bug).
    #[error("brick pool exhausted during the initial upload")]
    PoolExhausted,
    /// A reloaded material registry has more materials than the GPU table was sized for.
    #[error(
        "the material table holds {capacity} materials but the registry now has {needed}; restart to resize it"
    )]
    MaterialTableTooSmall {
        /// Materials the GPU table can hold.
        capacity: usize,
        /// Materials in the new registry.
        needed: usize,
    },
}
