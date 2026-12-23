//! Errors from world generation and plan handling.

use std::path::PathBuf;

/// Everything that can go wrong while loading data, generating or caching a world plan.
#[derive(Debug, thiserror::Error)]
pub enum WorldgenError {
    /// A material the test scene needs is not in the registry.
    #[error("material `{0}` required by the test scene is missing from the registry")]
    MissingMaterial(&'static str),
    /// The requested test-scene size is not a finite value in `(0, 4096]` metres.
    #[error("invalid scene size {0} x {1} m (each edge must be in 0..=4096)")]
    InvalidSize(f32, f32),
    /// The world configuration is unusable.
    #[error("invalid world config: {0}")]
    InvalidConfig(String),
    /// A worldgen data file could not be read.
    #[error("cannot read {}: {source}", path.display())]
    Io {
        /// The path that failed.
        path: PathBuf,
        /// Underlying error.
        source: std::io::Error,
    },
    /// A worldgen data file is not valid RON for its schema.
    #[error("cannot parse {}: {source}", path.display())]
    Parse {
        /// The offending file.
        path: PathBuf,
        /// Underlying RON error with position.
        source: Box<ron::error::SpannedError>,
    },
    /// A worldgen data file parsed but its content is inconsistent.
    #[error("{file}: {message}")]
    InvalidData {
        /// File name inside the worldgen data directory.
        file: &'static str,
        /// What is wrong.
        message: String,
    },
    /// A data file names a material that the registry does not define.
    #[error("{file}: unknown material `{name}`")]
    UnknownMaterial {
        /// File name inside the worldgen data directory.
        file: &'static str,
        /// The missing material name.
        name: String,
    },
    /// The plant data (`plants.ron`) could not be loaded.
    #[error("cannot load plants: {0}")]
    Plants(#[from] cw_data::PlantsError),
    /// The scatter rules (`scatter.ron`) could not be loaded or resolved.
    #[error("cannot load scatter rules: {0}")]
    Scatter(#[from] cw_data::DataError),
    /// A cached plan file is corrupt, truncated or from another format version.
    #[error("bad plan file {}: {reason}", path.display())]
    BadPlanFile {
        /// The plan file.
        path: PathBuf,
        /// What is wrong.
        reason: String,
    },
}
