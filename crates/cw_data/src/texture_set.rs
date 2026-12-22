//! Photoscan texture sets (`assets/data/texture_sets.ron`).
//!
//! A set is a pair of packed PNGs (albedo + height, normal + roughness + AO) with its true tile size.
//! Materials opt in with `detail.texture_set`; the renderer decides what to do when the files are
//! missing. Rust never matches on set names: they are data keys only.

use crate::error::DataError;
use crate::registry::MaterialRegistry;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

/// Where a set comes from (provenance, checked into `assets/textures/cc0/SOURCES.md`).
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextureSource {
    /// Provider name, e.g. `polyhaven`.
    pub provider: String,
    /// The provider's asset id.
    pub asset_id: String,
    /// SPDX license identifier.
    pub license: String,
}

/// One photoscan texture set.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextureSetDef {
    /// Unique snake_case key referenced by `SurfaceDetail::texture_set`.
    pub name: String,
    /// Provenance.
    pub source: TextureSource,
    /// Path (relative to `assets/`) of the RGBA8 PNG: RGB albedo (sRGB), A height.
    pub albedo_height: String,
    /// Path (relative to `assets/`) of the RGBA8 PNG: RG normal XY (OpenGL), B roughness, A AO.
    pub normal_rough_ao: String,
    /// World size of one tile, metres (the scan's true dimension).
    pub tile_m: f32,
    /// Largest random rotation of a hex-tiling cell, degrees in `[0, 180]`.
    pub hex_rotation_deg: f32,
    /// Set used on the top projection instead (layered rock seen from above should not show stripes).
    #[serde(default)]
    pub top_set: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TextureSetFile {
    sets: Vec<TextureSetDef>,
}

/// All texture sets in file order (deterministic).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TextureSetRegistry {
    sets: Vec<TextureSetDef>,
    by_name: HashMap<String, usize>,
}

fn bad(set: &str, message: impl Into<String>) -> DataError {
    DataError::BadTextureSet {
        set: set.to_string(),
        message: message.into(),
    }
}

impl TextureSetRegistry {
    /// Parses RON text (`path` is only used in error messages).
    pub fn parse(text: &str, path: &Path) -> Result<Self, DataError> {
        let file: TextureSetFile = ron::from_str(text).map_err(|source| DataError::Parse {
            path: path.to_path_buf(),
            source: Box::new(source),
        })?;
        let by_name = file
            .sets
            .iter()
            .enumerate()
            .map(|(i, s)| (s.name.clone(), i))
            .collect();
        Ok(Self {
            sets: file.sets,
            by_name,
        })
    }

    /// Loads a texture set file.
    pub fn load_file(path: &Path) -> Result<Self, DataError> {
        let text = std::fs::read_to_string(path).map_err(|source| DataError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::parse(&text, path)
    }

    /// Loads `assets/data/texture_sets.ron`.
    pub fn load_bundled() -> Result<Self, DataError> {
        Self::load_file(&crate::assets_dir().join("data").join("texture_sets.ron"))
    }

    /// Number of sets.
    pub fn len(&self) -> usize {
        self.sets.len()
    }

    /// Whether there are no sets.
    pub fn is_empty(&self) -> bool {
        self.sets.is_empty()
    }

    /// The set called `name`.
    pub fn get(&self, name: &str) -> Option<&TextureSetDef> {
        self.by_name.get(name).map(|&i| &self.sets[i])
    }

    /// Position of the set called `name` in file order.
    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.by_name.get(name).copied()
    }

    /// Sets in file order.
    pub fn iter(&self) -> impl Iterator<Item = &TextureSetDef> {
        self.sets.iter()
    }

    /// Checks names, sizes, rotation ranges, `top_set` links and every material's `texture_set`.
    pub fn validate(&self, materials: &MaterialRegistry) -> Result<(), DataError> {
        self.validate_sets()?;
        for (_, m) in materials.iter() {
            if let Some(set) = &m.detail.texture_set
                && self.get(set).is_none()
            {
                return Err(bad(
                    &m.name,
                    format!(
                        "material `{}` references unknown texture set `{set}`",
                        m.name
                    ),
                ));
            }
        }
        Ok(())
    }

    /// The checks that need no material registry.
    fn validate_sets(&self) -> Result<(), DataError> {
        let mut seen: HashMap<&str, ()> = HashMap::new();
        for s in &self.sets {
            if seen.insert(&s.name, ()).is_some() {
                return Err(bad(&s.name, "duplicate name"));
            }
            if !(s.tile_m > 0.0 && s.tile_m.is_finite()) {
                return Err(bad(
                    &s.name,
                    format!("tile_m must be positive, got {}", s.tile_m),
                ));
            }
            if !(0.0..=180.0).contains(&s.hex_rotation_deg) {
                return Err(bad(
                    &s.name,
                    format!(
                        "hex_rotation_deg must be within [0, 180], got {}",
                        s.hex_rotation_deg
                    ),
                ));
            }
            if let Some(top) = &s.top_set {
                match self.get(top) {
                    None => return Err(bad(&s.name, format!("unknown top_set `{top}`"))),
                    Some(t) if t.top_set.is_some() => {
                        return Err(bad(
                            &s.name,
                            format!("top_set `{top}` has a top_set itself"),
                        ));
                    }
                    Some(_) => {}
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn materials() -> MaterialRegistry {
        MaterialRegistry::load_bundled().expect("materials")
    }

    #[test]
    fn bundled_data_validates() {
        let sets = TextureSetRegistry::load_bundled().expect("texture sets");
        assert_eq!(sets.len(), 4);
        sets.validate(&materials()).expect("valid");
        assert_eq!(sets.index_of("grey_rock_face"), Some(1));
        let names: Vec<&str> = sets.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names[0], "layered_sedimentary_face");
    }

    #[test]
    fn bundled_materials_reference_sets() {
        let reg = materials();
        let with_set = reg
            .iter()
            .filter(|(_, m)| m.detail.texture_set.is_some())
            .count();
        assert_eq!(with_set, 9, "five rocks and four soils");
    }

    fn one(extra: &str) -> TextureSetRegistry {
        let text = format!(
            "(sets: [(name: \"a\", source: (provider: \"p\", asset_id: \"x\", license: \"CC0-1.0\"), \
             albedo_height: \"a.png\", normal_rough_ao: \"b.png\", {extra})])"
        );
        TextureSetRegistry::parse(&text, Path::new("t.ron")).expect("parse")
    }

    #[test]
    fn rejects_bad_sets() {
        assert!(
            one("tile_m: 1.0, hex_rotation_deg: 0.0")
                .validate_sets()
                .is_ok()
        );
        assert!(
            one("tile_m: 0.0, hex_rotation_deg: 0.0")
                .validate_sets()
                .is_err()
        );
        assert!(
            one("tile_m: 1.0, hex_rotation_deg: 181.0")
                .validate_sets()
                .is_err()
        );
        assert!(
            one("tile_m: 1.0, hex_rotation_deg: -1.0")
                .validate_sets()
                .is_err()
        );
        assert!(
            one("tile_m: 1.0, hex_rotation_deg: 0.0, top_set: Some(\"nope\")")
                .validate_sets()
                .is_err()
        );
        // A top_set that itself has a top_set (here: pointing at itself).
        assert!(
            one("tile_m: 1.0, hex_rotation_deg: 0.0, top_set: Some(\"a\")")
                .validate_sets()
                .is_err()
        );
        let dup = TextureSetRegistry::parse(
            "(sets: [(name: \"a\", source: (provider: \"p\", asset_id: \"x\", license: \"l\"), albedo_height: \"\", normal_rough_ao: \"\", tile_m: 1.0, hex_rotation_deg: 0.0), \
             (name: \"a\", source: (provider: \"p\", asset_id: \"x\", license: \"l\"), albedo_height: \"\", normal_rough_ao: \"\", tile_m: 1.0, hex_rotation_deg: 0.0)])",
            Path::new("t.ron"),
        )
        .expect("parse");
        assert!(dup.validate_sets().is_err());
    }

    #[test]
    fn unknown_material_set_is_rejected() {
        // The single test set `a` does not contain the sets the bundled materials name.
        assert!(
            one("tile_m: 1.0, hex_rotation_deg: 0.0")
                .validate(&materials())
                .is_err()
        );
    }
}
