//! Landscape scatter rules (`assets/data/scatter.ron`): boulders, cliff-foot talus, fallen logs,
//! snags and woody shrubs that the smooth renderer anchors to the live voxel surface.
//!
//! Rules name materials as strings (data keys); [`ScatterRegistry::resolve`] turns them into
//! [`MaterialId`]s. Rust never matches on a rule or material name.
//!
//! A rule with [`ScatterRule::physical`] places *physical* props (ADR 0009): worldgen stamps them
//! into the voxels and the renderer draws its faceted mesh only as a proxy of those voxels. Rules
//! without it are render-only clutter.

use crate::error::DataError;
use crate::material::Phase;
use crate::registry::MaterialRegistry;
use crate::stamp::StampShape;
use cw_core::ids::MaterialId;
use serde::Deserialize;
use std::path::Path;

/// What a rule places.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub enum ScatterKind {
    /// An angular rock (one of a few faceted variants).
    Boulder,
    /// A tapered tree trunk lying on the ground, broken at both ends.
    FallenLog,
    /// A dead standing trunk, broken off at the top.
    Snag,
    /// A compact multi-stem woody shrub.
    Shrub,
}

/// Smallest size multiplier a physical prop may have: a stamp below 0.5 m is a handful of voxels.
pub const MIN_PHYSICAL_SCALE: f32 = 0.5;

/// What makes a scatter prop physical: the voxels it is stamped as.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhysicalProp {
    /// Name of the material of the stamped voxels (must be a solid).
    pub material: String,
    /// The shape of the stamp.
    pub stamp: StampShape,
}

/// One placement rule.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScatterRule {
    /// Unique snake_case key.
    pub name: String,
    /// What to place.
    pub kind: ScatterKind,
    /// Names of the surface materials the item may stand on (the topmost solid voxel).
    pub surface_materials: Vec<String>,
    /// Allowed ground slope as `(min, max)` degrees from horizontal.
    pub slope_range_deg: (f32, f32),
    /// Only within this distance (m) of open water (a liquid voxel at or above the ground level).
    #[serde(default)]
    pub near_water_m: Option<f32>,
    /// Only within this distance (m) of a steep face (cliff-foot talus aprons).
    #[serde(default)]
    pub near_steep_m: Option<f32>,
    /// Expected items per 100 m^2 of suitable ground.
    pub density_per_100m2: f32,
    /// Size multiplier range `(min, max)` of the nominal mesh (about 1 m across for boulders and
    /// shrubs, 4 m long for logs, 5 m tall for snags).
    pub scale_range: (f32, f32),
    /// 0 stands upright, 1 follows the surface normal fully.
    pub align_to_normal: f32,
    /// How far the item is sunk into the ground, m (scaled by the item size).
    pub sink_m: f32,
    /// Base colour, sRGB bytes.
    pub tint_srgb: [u8; 3],
    /// Perceptual roughness in `[0, 1]`.
    pub roughness: f32,
    /// Stamp the props into the voxels at generation (worldgen) instead of drawing them only.
    #[serde(default)]
    pub physical: Option<PhysicalProp>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScatterFile {
    rules: Vec<ScatterRule>,
}

/// A rule with its surface materials resolved to ids (sorted, unique).
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedScatterRule {
    /// The data of the rule.
    pub rule: ScatterRule,
    /// Surface materials by id.
    pub surfaces: Vec<MaterialId>,
    /// Material of the stamped voxels of a physical rule.
    pub physical_material: Option<MaterialId>,
}

impl ResolvedScatterRule {
    /// Whether the rule places physical (voxel-stamped) props.
    pub fn is_physical(&self) -> bool {
        self.physical_material.is_some()
    }
}

/// All scatter rules in file order (deterministic).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScatterRegistry {
    rules: Vec<ScatterRule>,
}

fn bad(rule: &str, message: impl Into<String>) -> DataError {
    DataError::BadScatter {
        rule: rule.to_string(),
        message: message.into(),
    }
}

impl ScatterRegistry {
    /// Parses RON text (`path` is only used in error messages).
    pub fn parse(text: &str, path: &Path) -> Result<Self, DataError> {
        let file: ScatterFile = ron::from_str(text).map_err(|source| DataError::Parse {
            path: path.to_path_buf(),
            source: Box::new(source),
        })?;
        Ok(Self { rules: file.rules })
    }

    /// Loads a scatter file.
    pub fn load_file(path: &Path) -> Result<Self, DataError> {
        let text = std::fs::read_to_string(path).map_err(|source| DataError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::parse(&text, path)
    }

    /// Loads `assets/data/scatter.ron`.
    pub fn load_bundled() -> Result<Self, DataError> {
        Self::load_file(&crate::assets_dir().join("data").join("scatter.ron"))
    }

    /// Number of rules.
    pub fn len(&self) -> usize {
        self.rules.len()
    }

    /// Whether there are no rules.
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Rules in file order.
    pub fn iter(&self) -> impl Iterator<Item = &ScatterRule> {
        self.rules.iter()
    }

    /// Checks every rule (names, ranges, densities, known surface materials).
    pub fn validate(&self, materials: &MaterialRegistry) -> Result<(), DataError> {
        self.resolve(materials).map(|_| ())
    }

    /// Validates and resolves the surface materials of every rule to ids.
    pub fn resolve(
        &self,
        materials: &MaterialRegistry,
    ) -> Result<Vec<ResolvedScatterRule>, DataError> {
        let mut seen = std::collections::BTreeSet::new();
        let mut out = Vec::with_capacity(self.rules.len());
        for r in &self.rules {
            if r.name.is_empty()
                || !r
                    .name
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
            {
                return Err(bad(&r.name, "name must be non-empty snake_case"));
            }
            if !seen.insert(r.name.as_str()) {
                return Err(bad(&r.name, "duplicate rule name"));
            }
            let finite = |v: f32| v.is_finite();
            let (smin, smax) = r.slope_range_deg;
            if !(finite(smin) && finite(smax) && 0.0 <= smin && smin <= smax && smax <= 90.0) {
                return Err(bad(
                    &r.name,
                    format!(
                        "slope_range_deg must satisfy 0 <= min <= max <= 90, got {smin}..{smax}"
                    ),
                ));
            }
            for (label, v) in [
                ("near_water_m", r.near_water_m),
                ("near_steep_m", r.near_steep_m),
            ] {
                if let Some(d) = v
                    && !(finite(d) && d > 0.0 && d <= 32.0)
                {
                    return Err(bad(
                        &r.name,
                        format!("{label} must be within (0, 32], got {d}"),
                    ));
                }
            }
            if !(finite(r.density_per_100m2) && r.density_per_100m2 > 0.0) {
                return Err(bad(
                    &r.name,
                    format!(
                        "density_per_100m2 must be positive, got {}",
                        r.density_per_100m2
                    ),
                ));
            }
            let (lo, hi) = r.scale_range;
            if !(finite(lo) && finite(hi) && 0.0 < lo && lo <= hi) {
                return Err(bad(
                    &r.name,
                    format!("scale_range must satisfy 0 < min <= max, got {lo}..{hi}"),
                ));
            }
            if !(0.0..=1.0).contains(&r.align_to_normal) {
                return Err(bad(&r.name, "align_to_normal must be within [0, 1]"));
            }
            if !(finite(r.sink_m) && (0.0..=1.0).contains(&r.sink_m)) {
                return Err(bad(&r.name, "sink_m must be within [0, 1]"));
            }
            if !(0.0..=1.0).contains(&r.roughness) {
                return Err(bad(&r.name, "roughness must be within [0, 1]"));
            }
            if r.surface_materials.is_empty() {
                return Err(bad(&r.name, "surface_materials must not be empty"));
            }
            let mut surfaces = Vec::with_capacity(r.surface_materials.len());
            for name in &r.surface_materials {
                let id = materials
                    .id_of(name)
                    .ok_or_else(|| bad(&r.name, format!("unknown surface material `{name}`")))?;
                surfaces.push(id);
            }
            surfaces.sort_by_key(|id| id.index());
            surfaces.dedup();
            let physical_material = match &r.physical {
                None => None,
                Some(p) => {
                    let id = materials.id_of(&p.material).ok_or_else(|| {
                        bad(
                            &r.name,
                            format!("unknown physical material `{}`", p.material),
                        )
                    })?;
                    if materials.get(id).is_none_or(|m| m.phase != Phase::Solid) {
                        return Err(bad(
                            &r.name,
                            format!("physical material `{}` is not a solid", p.material),
                        ));
                    }
                    let fits = match p.stamp {
                        StampShape::FacetedRock => r.kind == ScatterKind::Boulder,
                    };
                    if !fits {
                        return Err(bad(&r.name, "a FacetedRock stamp needs kind Boulder"));
                    }
                    if r.scale_range.0 < MIN_PHYSICAL_SCALE {
                        return Err(bad(
                            &r.name,
                            format!(
                                "a physical prop must be at least {MIN_PHYSICAL_SCALE} m (scale_range min {})",
                                r.scale_range.0
                            ),
                        ));
                    }
                    Some(id)
                }
            };
            out.push(ResolvedScatterRule {
                rule: r.clone(),
                surfaces,
                physical_material,
            });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn materials() -> MaterialRegistry {
        MaterialRegistry::load_bundled().expect("materials")
    }

    #[test]
    fn the_bundled_rules_load_and_resolve() {
        let reg = ScatterRegistry::load_bundled().expect("scatter.ron");
        let mats = materials();
        reg.validate(&mats).expect("valid");
        let resolved = reg.resolve(&mats).expect("resolved");
        assert_eq!(resolved.len(), reg.len());
        for kind in [
            ScatterKind::Boulder,
            ScatterKind::FallenLog,
            ScatterKind::Snag,
            ScatterKind::Shrub,
        ] {
            assert!(
                reg.iter().any(|r| r.kind == kind),
                "no rule places {kind:?}"
            );
        }
        // Cliff-foot talus and shoreline rules exist as data.
        assert!(reg.iter().any(|r| r.near_steep_m.is_some()));
        assert!(reg.iter().any(|r| r.near_water_m.is_some()));
        assert!(resolved.iter().all(|r| !r.surfaces.is_empty()));
        // Medium and large boulders are physical, the small clutter is not.
        assert!(resolved.iter().any(|r| r.is_physical()));
        assert!(resolved.iter().any(|r| !r.is_physical()));
        for r in resolved.iter().filter(|r| r.is_physical()) {
            assert!(r.rule.scale_range.0 >= MIN_PHYSICAL_SCALE);
        }
    }

    #[test]
    fn physical_props_need_a_solid_material_a_boulder_and_a_minimum_size() {
        let mats = materials();
        let with = |extra: &str| one(&format!("{GOOD}, {extra}"));
        let ok = with("physical: Some((material: \"granite\", stamp: FacetedRock))");
        let reg = parse(&ok).expect("parse");
        let resolved = reg.resolve(&mats).expect("valid");
        assert_eq!(resolved[0].physical_material, mats.id_of("granite"));
        for bad_rule in [
            with("physical: Some((material: \"no_such\", stamp: FacetedRock))"),
            with("physical: Some((material: \"water\", stamp: FacetedRock))"),
            with("physical: Some((material: \"sand\", stamp: FacetedRock))"),
            one(&format!(
                "{}, physical: Some((material: \"granite\", stamp: FacetedRock))",
                GOOD.replace("(0.5, 1.0)", "(0.3, 1.0)")
            )),
            format!(
                "(rules: [(name: \"r\", kind: Shrub, {GOOD}, physical: Some((material: \"granite\", stamp: FacetedRock)))])"
            ),
        ] {
            let reg = parse(&bad_rule).expect("parse");
            assert!(
                reg.validate(&mats).is_err(),
                "{bad_rule} should be rejected"
            );
        }
    }

    fn one(rule_fields: &str) -> String {
        format!("(rules: [(name: \"r\", kind: Boulder, {rule_fields})])")
    }

    const GOOD: &str = "surface_materials: [\"granite\"], slope_range_deg: (0.0, 30.0), density_per_100m2: 1.0, scale_range: (0.5, 1.0), align_to_normal: 0.5, sink_m: 0.1, tint_srgb: (100, 100, 100), roughness: 0.9";

    fn parse(text: &str) -> Result<ScatterRegistry, DataError> {
        ScatterRegistry::parse(text, Path::new("test.ron"))
    }

    #[test]
    fn a_minimal_rule_is_valid() {
        let reg = parse(&one(GOOD)).expect("parse");
        reg.validate(&materials()).expect("valid");
    }

    #[test]
    fn unknown_fields_and_bad_values_are_rejected() {
        assert!(parse(&one(&format!("{GOOD}, bogus: 1"))).is_err());
        let mats = materials();
        for (from, to) in [
            ("\"granite\"", "\"no_such_material\""),
            ("(0.0, 30.0)", "(40.0, 30.0)"),
            ("density_per_100m2: 1.0", "density_per_100m2: 0.0"),
            ("(0.5, 1.0)", "(0.0, 1.0)"),
            ("align_to_normal: 0.5", "align_to_normal: 1.5"),
            ("roughness: 0.9", "roughness: 2.0"),
            ("surface_materials: [\"granite\"]", "surface_materials: []"),
        ] {
            let reg = parse(&one(&GOOD.replace(from, to))).expect("parse");
            assert!(reg.validate(&mats).is_err(), "{to} should be rejected");
        }
        let with_water = format!("{GOOD}, near_water_m: Some(-1.0)");
        assert!(
            parse(&one(&with_water))
                .expect("parse")
                .validate(&mats)
                .is_err()
        );
        let dup = format!(
            "(rules: [(name: \"r\", kind: Snag, {GOOD}), (name: \"r\", kind: Shrub, {GOOD})])"
        );
        assert!(parse(&dup).expect("parse").validate(&mats).is_err());
    }
}
