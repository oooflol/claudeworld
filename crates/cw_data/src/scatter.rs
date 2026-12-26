//! Landscape scatter rules (`assets/data/scatter.ron`): boulders, cliff-foot talus, fallen logs,
//! snags, woody shrubs and the understory (mid-story shrubs, saplings, bracken and forest-floor
//! clutter) that the smooth renderer anchors to the live voxel surface.
//!
//! Besides slope, surface material and distance to water or cliffs, a rule may ask for nearby
//! wood or rock, shade under a canopy or open sky, an elevation band, and spawn small clumps
//! instead of singletons. All of these are optional data; Rust never names a species.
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
    /// A broad multi-stem deciduous shrub with large rounded leaves (hazel-like mid-story).
    HazelShrub,
    /// A dense, low evergreen needle shrub (juniper-like, often on rock or highland).
    JuniperShrub,
    /// A low arching cane shrub that can carry fruit (bramble or bilberry-like).
    BerryBush,
    /// A fern of arching pinnate fronds (bracken-like).
    Bracken,
    /// A young tree: a single slender stem with a small crown.
    Sapling,
    /// A rounded cushion of moss on the ground, rock or deadwood.
    MossCushion,
    /// Small fungi on the forest floor or on deadwood (caps or shelves).
    FloorFungi,
    /// A patch of fallen leaves and twigs.
    LeafLitter,
    /// A tussock of sedge or rush blades (damp ground and banks).
    SedgeClump,
    /// Leafy tendrils hanging from a cliff lip or a cave mouth into open air. For this kind
    /// [`ScatterRule::slope_range_deg`] is the steepness of the face it hangs over.
    HangingVine,
}

/// Upper bound (exclusive) of [`ScatterRule::style_layer`]: the foliage texture array of a
/// renderer holds at most this many card styles.
pub const MAX_STYLE_LAYERS: u32 = 16;
/// Largest distance (m) a proximity predicate (`near_*_m`) may ask for.
pub const MAX_NEAR_M: f32 = 32.0;
/// Most items one cluster may spawn.
pub const MAX_CLUSTER_COUNT: u32 = 32;
/// Largest cluster radius, m.
pub const MAX_CLUSTER_RADIUS_M: f32 = 8.0;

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

/// Heaviest loose item a hand may pick up, kg.
pub const MAX_PICKUP_KG: f32 = 30.0;

/// What the player gets for picking an item of a rule up by hand (loose stones, fallen sticks).
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScatterPickup {
    /// Name of the material it is made of (a solid or granular one).
    pub material: String,
    /// Mass of one item, kg.
    pub mass_kg: f32,
    /// What the prompt calls it.
    pub label: String,
}

/// A [`ScatterPickup`] with its material resolved and its mass in the inventory's unit.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedPickup {
    /// The material.
    pub material: MaterialId,
    /// Mass of one item, mg.
    pub mass_mg: u64,
    /// What the prompt calls it.
    pub label: String,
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
    /// Only within this distance (m) of wood: a tree trunk, a snag or a fallen log (moss,
    /// shelf fungi, leaf litter, shade-loving ferns).
    #[serde(default)]
    pub near_wood_m: Option<f32>,
    /// Only within this distance (m) of rock: a boulder or an exposed rock face (juniper,
    /// moss, crevice ferns).
    #[serde(default)]
    pub near_rock_m: Option<f32>,
    /// `Some(true)`: only under a canopy (shaded forest understory, foliage overhead);
    /// `Some(false)`: only under open sky (meadows and clearings); `None`: either.
    #[serde(default)]
    pub under_canopy: Option<bool>,
    /// Only where the ground lies within this altitude band `(min, max)`, metres.
    #[serde(default)]
    pub elevation_range_m: Option<(f32, f32)>,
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
    /// Colour of the accent parts (berries, florets, fungus stems), sRGB bytes; `None` uses
    /// [`Self::tint_srgb`].
    #[serde(default)]
    pub accent_tint_srgb: Option<[u8; 3]>,
    /// Colour the leaf cards turn to in autumn, sRGB bytes; `None` lets the renderer choose from
    /// the leaf type.
    #[serde(default)]
    pub autumn_tint_srgb: Option<[u8; 3]>,
    /// Colour of the spring blossom on the leaf cards, sRGB bytes; `None` for no blossom.
    #[serde(default)]
    pub blossom_tint_srgb: Option<[u8; 3]>,
    /// Perceptual roughness in `[0, 1]`.
    pub roughness: f32,
    /// Spawn a clump of `(min, max)` items around each placed one instead of a singleton
    /// (needs [`Self::cluster_radius_m`]).
    #[serde(default)]
    pub cluster_count: Option<(u32, u32)>,
    /// Radius (m) of a clump spawned by [`Self::cluster_count`].
    #[serde(default)]
    pub cluster_radius_m: Option<f32>,
    /// Foliage card style (texture layer) the renderer should use for the leaf cards, below
    /// [`MAX_STYLE_LAYERS`]; `None` lets the renderer choose from the kind.
    #[serde(default)]
    pub style_layer: Option<u32>,
    /// Stamp the props into the voxels at generation (worldgen) instead of drawing them only.
    #[serde(default)]
    pub physical: Option<PhysicalProp>,
    /// The items can be picked up by hand, for this material (not for physical props, which are
    /// dug as voxels).
    #[serde(default)]
    pub pickup: Option<ScatterPickup>,
    /// Prey that seeks shrub cover may hide in these items (dense shrubs, fern beds). The app
    /// hands them to the animal simulation as cover; nothing matches on the rule's name.
    #[serde(default)]
    pub animal_cover: bool,
    /// Browsing animals may feed at these items (leafy shrubs, bramble canes, saplings).
    #[serde(default)]
    pub browse: bool,
}

impl ScatterRule {
    /// Whether the rule uses one of the understory predicates (wood or rock nearby, canopy,
    /// elevation band or clustering).
    pub fn has_understory_predicates(&self) -> bool {
        self.near_wood_m.is_some()
            || self.near_rock_m.is_some()
            || self.under_canopy.is_some()
            || self.elevation_range_m.is_some()
            || self.cluster_count.is_some()
    }

    /// The accent colour, sRGB bytes ([`Self::accent_tint_srgb`] or the base tint).
    pub fn accent_srgb(&self) -> [u8; 3] {
        self.accent_tint_srgb.unwrap_or(self.tint_srgb)
    }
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
    /// What picking an item up gives, for the rules of loose items.
    pub pickup: Option<ResolvedPickup>,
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
                ("near_wood_m", r.near_wood_m),
                ("near_rock_m", r.near_rock_m),
            ] {
                if let Some(d) = v
                    && !(finite(d) && d > 0.0 && d <= MAX_NEAR_M)
                {
                    return Err(bad(
                        &r.name,
                        format!("{label} must be within (0, {MAX_NEAR_M}], got {d}"),
                    ));
                }
            }
            validate_understory(r)?;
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
                    if r.has_understory_predicates() {
                        return Err(bad(
                            &r.name,
                            "a physical prop supports only the slope, water and steep-face predicates",
                        ));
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
                pickup: r
                    .pickup
                    .as_ref()
                    .map(|p| resolve_pickup(r, p, materials))
                    .transpose()?,
            });
        }
        Ok(out)
    }
}

/// Checks the pickup of a rule and resolves its material.
fn resolve_pickup(
    r: &ScatterRule,
    p: &ScatterPickup,
    materials: &MaterialRegistry,
) -> Result<ResolvedPickup, DataError> {
    if r.physical.is_some() {
        return Err(bad(&r.name, "a physical prop is dug, not picked up"));
    }
    if p.label.trim().is_empty() {
        return Err(bad(&r.name, "the pickup label must not be empty"));
    }
    if !(p.mass_kg.is_finite() && p.mass_kg > 0.0 && p.mass_kg <= MAX_PICKUP_KG) {
        return Err(bad(
            &r.name,
            format!(
                "pickup mass_kg must be within (0, {MAX_PICKUP_KG}], got {}",
                p.mass_kg
            ),
        ));
    }
    let id = materials
        .id_of(&p.material)
        .ok_or_else(|| bad(&r.name, format!("unknown pickup material `{}`", p.material)))?;
    let held = |phase| matches!(phase, Phase::Solid | Phase::Granular);
    if !materials.get(id).is_some_and(|m| held(m.phase)) {
        return Err(bad(
            &r.name,
            format!("pickup material `{}` cannot be held", p.material),
        ));
    }
    Ok(ResolvedPickup {
        material: id,
        mass_mg: (f64::from(p.mass_kg) * 1.0e6).round() as u64,
        label: p.label.clone(),
    })
}

/// Checks the elevation band, clustering and style fields of a rule.
fn validate_understory(r: &ScatterRule) -> Result<(), DataError> {
    if let Some((lo, hi)) = r.elevation_range_m
        && !(lo.is_finite() && hi.is_finite() && lo <= hi)
    {
        return Err(bad(
            &r.name,
            format!("elevation_range_m must satisfy min <= max, got {lo}..{hi}"),
        ));
    }
    match (r.cluster_count, r.cluster_radius_m) {
        (None, None) => {}
        (Some((lo, hi)), Some(radius)) => {
            if !(1 <= lo && lo <= hi && hi <= MAX_CLUSTER_COUNT) {
                return Err(bad(
                    &r.name,
                    format!(
                        "cluster_count must satisfy 1 <= min <= max <= {MAX_CLUSTER_COUNT}, got {lo}..{hi}"
                    ),
                ));
            }
            if !(radius.is_finite() && radius > 0.0 && radius <= MAX_CLUSTER_RADIUS_M) {
                return Err(bad(
                    &r.name,
                    format!(
                        "cluster_radius_m must be within (0, {MAX_CLUSTER_RADIUS_M}], got {radius}"
                    ),
                ));
            }
        }
        _ => {
            return Err(bad(
                &r.name,
                "cluster_count and cluster_radius_m must be given together",
            ));
        }
    }
    if let Some(layer) = r.style_layer
        && layer >= MAX_STYLE_LAYERS
    {
        return Err(bad(
            &r.name,
            format!("style_layer must be below {MAX_STYLE_LAYERS}, got {layer}"),
        ));
    }
    Ok(())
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
            ScatterKind::HazelShrub,
            ScatterKind::JuniperShrub,
            ScatterKind::BerryBush,
            ScatterKind::Bracken,
            ScatterKind::Sapling,
            ScatterKind::MossCushion,
            ScatterKind::FloorFungi,
            ScatterKind::LeafLitter,
            ScatterKind::SedgeClump,
            ScatterKind::HangingVine,
        ] {
            assert!(
                reg.iter().any(|r| r.kind == kind),
                "no rule places {kind:?}"
            );
        }
        // Cliff-foot talus and shoreline rules exist as data.
        assert!(reg.iter().any(|r| r.near_steep_m.is_some()));
        assert!(reg.iter().any(|r| r.near_water_m.is_some()));
        // The understory uses shade, open sky, wood, rock, clumps and accent tints.
        assert!(reg.iter().any(|r| r.under_canopy == Some(true)));
        assert!(reg.iter().any(|r| r.under_canopy == Some(false)));
        assert!(reg.iter().any(|r| r.near_wood_m.is_some()));
        assert!(reg.iter().any(|r| r.near_rock_m.is_some()));
        assert!(reg.iter().any(|r| r.cluster_count.is_some()));
        assert!(reg.iter().any(|r| r.accent_tint_srgb.is_some()));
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
        // Every understory field defaults to `None`: old files keep loading unchanged.
        let r = reg.iter().next().expect("rule");
        assert!(!r.has_understory_predicates() && r.style_layer.is_none());
        // Without an accent tint the accent parts take the base tint.
        assert_eq!(r.accent_tint_srgb, None);
        assert_eq!(r.accent_srgb(), [100, 100, 100]);
        assert_eq!((r.autumn_tint_srgb, r.blossom_tint_srgb), (None, None));
        let accent = parse(&one(&format!(
            "{GOOD}, accent_tint_srgb: Some((40, 30, 90))"
        )))
        .expect("parse");
        let r = accent.iter().next().expect("rule");
        assert_eq!(r.accent_srgb(), [40, 30, 90]);
    }

    const UNDERSTORY: &str = "near_wood_m: Some(3.0), near_rock_m: Some(2.0), under_canopy: Some(true), elevation_range_m: Some((120.0, 900.0)), cluster_count: Some((2, 5)), cluster_radius_m: Some(0.8), style_layer: Some(5)";

    fn understory_rule(kind: &str, fields: &str) -> String {
        format!("(rules: [(name: \"r\", kind: {kind}, {GOOD}, {fields})])")
    }

    #[test]
    fn understory_kinds_and_predicates_parse_and_validate() {
        let mats = materials();
        for kind in [
            "HazelShrub",
            "JuniperShrub",
            "BerryBush",
            "Bracken",
            "Sapling",
            "MossCushion",
            "FloorFungi",
            "LeafLitter",
            "SedgeClump",
            "HangingVine",
        ] {
            let reg = parse(&understory_rule(kind, UNDERSTORY)).expect("parse");
            reg.validate(&mats).expect("valid");
            let r = reg.iter().next().expect("rule");
            assert!(r.has_understory_predicates());
            assert_eq!(r.cluster_count, Some((2, 5)));
            assert_eq!(r.elevation_range_m, Some((120.0, 900.0)));
            assert_eq!(r.under_canopy, Some(true));
            assert_eq!(r.style_layer, Some(5));
        }
        // Open-sky preference and a single-item clump are fine too.
        let open = UNDERSTORY
            .replace("Some(true)", "Some(false)")
            .replace("(2, 5)", "(1, 1)");
        parse(&understory_rule("SedgeClump", &open))
            .expect("parse")
            .validate(&mats)
            .expect("valid");
    }

    #[test]
    fn loose_items_resolve_to_exact_mass_and_bad_pickups_are_rejected() {
        let mats = materials();
        let resolved = ScatterRegistry::load_bundled()
            .expect("scatter.ron")
            .resolve(&mats)
            .expect("resolved");
        // The way out of the bare hands: loose stone and loose wood lie around.
        for tag in ["stone", "wood"] {
            let found = resolved.iter().filter_map(|r| r.pickup.as_ref()).any(|p| {
                let m = mats.get(p.material).expect("material");
                p.mass_mg > 0 && m.tags.iter().any(|t| t == tag)
            });
            assert!(found, "no loose {tag}");
        }
        let with = |pickup: &str| {
            let text = understory_rule("Boulder", &format!("pickup: Some({pickup})"));
            parse(&text).expect("parse").resolve(&mats)
        };
        let good = "(material: \"granite\", mass_kg: 1.5, label: \"loose stone\")";
        let p = with(good).expect("valid")[0].pickup.clone().expect("loose");
        assert_eq!((p.mass_mg, p.label.as_str()), (1_500_000, "loose stone"));
        for (from, to) in [
            ("granite", "unobtainium"),
            ("granite", "water"),
            ("1.5", "0.0"),
            ("1.5", "1000.0"),
            ("loose stone", " "),
        ] {
            assert!(with(&good.replace(from, to)).is_err(), "{from} -> {to}");
        }
    }

    #[test]
    fn bad_understory_values_are_rejected() {
        let mats = materials();
        for (from, to) in [
            ("near_wood_m: Some(3.0)", "near_wood_m: Some(0.0)"),
            ("near_wood_m: Some(3.0)", "near_wood_m: Some(40.0)"),
            ("near_rock_m: Some(2.0)", "near_rock_m: Some(-1.0)"),
            ("(120.0, 900.0)", "(900.0, 120.0)"),
            ("(2, 5)", "(0, 5)"),
            ("(2, 5)", "(6, 5)"),
            ("(2, 5)", "(2, 99)"),
            ("cluster_radius_m: Some(0.8)", "cluster_radius_m: Some(0.0)"),
            (
                "cluster_radius_m: Some(0.8)",
                "cluster_radius_m: Some(20.0)",
            ),
            ("cluster_radius_m: Some(0.8)", "cluster_radius_m: None"),
            ("cluster_count: Some((2, 5))", "cluster_count: None"),
            ("style_layer: Some(5)", "style_layer: Some(16)"),
        ] {
            let text = understory_rule("Bracken", &UNDERSTORY.replace(from, to));
            let reg = parse(&text).expect("parse");
            assert!(reg.validate(&mats).is_err(), "{to} should be rejected");
        }
        // Worldgen places physical props without the understory predicates.
        let physical = format!(
            "{}, physical: Some((material: \"granite\", stamp: FacetedRock))",
            "near_rock_m: Some(2.0)"
        );
        let reg = parse(&understory_rule("Boulder", &physical)).expect("parse");
        assert!(reg.validate(&mats).is_err());
        // An unknown kind is a parse error.
        assert!(parse(&understory_rule("Mangrove", "style_layer: None")).is_err());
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
