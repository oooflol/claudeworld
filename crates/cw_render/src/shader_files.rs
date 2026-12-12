//! The WGSL files behind the reloadable voxel passes, either embedded at compile time or read
//! from a directory (lab hot reload), and their validation before a pipeline is built from them.

use crate::shaders::{self, header};
use std::borrow::Cow;
use std::path::Path;

/// Names of the files [`ShaderFiles::read_dir`] reads from `assets/shaders/`.
pub const RELOADABLE_FILES: [&str; 9] = [
    "common.wgsl",
    "micro_voxels.wgsl",
    "primary.wgsl",
    "far.wgsl",
    "shadow.wgsl",
    "lighting.wgsl",
    "water_grid.wgsl",
    "water.wgsl",
    "water_shade.wgsl",
];

/// Source text of the primary, far terrain, shadow and lighting passes (the lighting pass
/// carries the water surface march and shading).
#[derive(Clone, Debug)]
pub struct ShaderFiles {
    common: Cow<'static, str>,
    primary: Cow<'static, str>,
    far: Cow<'static, str>,
    shadow: Cow<'static, str>,
    lighting: Cow<'static, str>,
    water_grid: Cow<'static, str>,
    water: Cow<'static, str>,
    water_shade: Cow<'static, str>,
}

/// The shader files could not be read or are not valid WGSL.
#[derive(Debug, thiserror::Error)]
pub enum ShaderReloadError {
    /// A file could not be read.
    #[error("cannot read {file}: {source}")]
    Io {
        /// File name inside the shader directory.
        file: &'static str,
        /// Underlying error.
        source: std::io::Error,
    },
    /// A pass failed WGSL parsing or validation.
    #[error("{pass} shader: {message}")]
    Invalid {
        /// Which pass.
        pass: &'static str,
        /// The parser or validator message with source location.
        message: String,
    },
    /// The device rejected a pipeline built from valid WGSL (bindings that do not match).
    #[error("{pass} pipeline: {message}")]
    Pipeline {
        /// Which pass.
        pass: &'static str,
        /// The device error.
        message: String,
    },
}

impl ShaderFiles {
    /// The files embedded in the binary.
    pub fn embedded() -> Self {
        shaders::embedded_files()
    }

    /// Reads the files from `dir` (normally `assets/shaders`).
    pub fn read_dir(dir: &Path) -> Result<Self, ShaderReloadError> {
        let read = |file: &'static str| {
            std::fs::read_to_string(dir.join(file))
                .map(Cow::Owned)
                .map_err(|source| ShaderReloadError::Io { file, source })
        };
        Ok(Self {
            common: Cow::Owned(format!(
                "{}\n{}",
                read("common.wgsl")?,
                read("micro_voxels.wgsl")?
            )),
            primary: read("primary.wgsl")?,
            far: read("far.wgsl")?,
            shadow: read("shadow.wgsl")?,
            lighting: read("lighting.wgsl")?,
            water_grid: read("water_grid.wgsl")?,
            water: read("water.wgsl")?,
            water_shade: read("water_shade.wgsl")?,
        })
    }

    /// Assembles the files from the given texts (embedded constants of [`crate::shaders`]).
    pub(crate) fn from_parts(parts: [&'static str; 8]) -> Self {
        let [
            common,
            primary,
            far,
            shadow,
            lighting,
            water_grid,
            water,
            water_shade,
        ] = parts.map(Cow::Borrowed);
        Self {
            common,
            primary,
            far,
            shadow,
            lighting,
            water_grid,
            water,
            water_shade,
        }
    }

    /// Full source of the primary-ray pass.
    pub fn primary(&self) -> String {
        format!("{}{}\n{}", header(), self.common, self.primary)
    }

    /// Full source of the far terrain pass.
    pub fn far(&self) -> String {
        format!("{}{}\n{}", header(), self.common, self.far)
    }

    /// Full source of the sun-shadow pass.
    pub fn shadow(&self) -> String {
        format!("{}{}\n{}", header(), self.common, self.shadow)
    }

    /// Full source of the lighting pass.
    pub fn lighting(&self) -> String {
        format!(
            "{}{}\n{}\n{}\n{}\n{}",
            header(),
            self.common,
            self.water_grid,
            self.water,
            self.lighting,
            self.water_shade
        )
    }

    /// Parses and validates every pass; the first failure is returned with its location.
    pub fn validate(&self) -> Result<(), ShaderReloadError> {
        for (pass, source) in [
            ("primary", self.primary()),
            ("far", self.far()),
            ("shadow", self.shadow()),
            ("lighting", self.lighting()),
        ] {
            validate_wgsl(pass, &source)?;
        }
        Ok(())
    }
}

/// Parses and validates one WGSL module.
pub fn validate_wgsl(pass: &'static str, source: &str) -> Result<(), ShaderReloadError> {
    let invalid = |message: String| ShaderReloadError::Invalid { pass, message };
    let module = naga::front::wgsl::parse_str(source)
        .map_err(|e| invalid(e.emit_to_string_with_path(source, pass)))?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|e| invalid(e.emit_to_string(source)))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_files_are_valid() {
        ShaderFiles::embedded().validate().expect("valid");
    }

    #[test]
    fn broken_wgsl_is_reported_not_panicked() {
        let err = validate_wgsl("test", "fn main( { let x = ; }").expect_err("invalid");
        assert!(matches!(
            err,
            ShaderReloadError::Invalid { pass: "test", .. }
        ));
    }

    #[test]
    fn missing_directory_is_an_io_error() {
        let err = ShaderFiles::read_dir(Path::new("/nonexistent/shaders")).expect_err("io");
        assert!(matches!(err, ShaderReloadError::Io { .. }));
    }

    #[test]
    fn reloadable_list_matches_files_on_disk() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/shaders");
        for f in RELOADABLE_FILES {
            assert!(dir.join(f).exists(), "{f}");
        }
    }
}
