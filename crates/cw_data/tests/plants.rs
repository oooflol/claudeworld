//! The bundled plant data loads and validates against the materials; bad values and unknown
//! materials are rejected.

#![allow(clippy::expect_used)]

use cw_data::{MaterialRegistry, PlantRegistry, PlantsError};
use std::path::Path;

fn materials() -> MaterialRegistry {
    MaterialRegistry::load_bundled().expect("materials")
}

fn bundled_text() -> String {
    std::fs::read_to_string(PlantRegistry::bundled_path()).expect("read plants.ron")
}

fn parse_with(from: &str, to: &str) -> Result<PlantRegistry, PlantsError> {
    let text = bundled_text();
    assert!(text.contains(from), "test pattern `{from}` not in the file");
    PlantRegistry::parse(
        &text.replacen(from, to, 1),
        Path::new("plants.ron"),
        &materials(),
    )
}

fn message(r: Result<PlantRegistry, PlantsError>) -> String {
    match r {
        Err(e) => e.to_string(),
        Ok(_) => panic!("expected the data to be rejected"),
    }
}

#[test]
fn bundled_plants_load_and_name_real_materials() {
    let mats = materials();
    let reg = PlantRegistry::load_bundled(&mats).expect("bundled plants.ron");
    assert_eq!(reg.len(), 18);
    for name in ["oak", "conifer", "meadow_grass", "wildflower", "berry_bush"] {
        let id = reg.id_of(name).expect(name);
        let s = reg.get(id).expect("species");
        assert!(mats.id_of(&s.foliage_material).is_some(), "{name}");
        // The element fractions of the biomass fit in the dry mass.
        let ppm: u64 = s.element_ppm().iter().map(|&p| u64::from(p)).sum();
        assert!(ppm <= 1_000_000, "{name}");
        assert!(s.transpiration_nl_per_mg() > 0, "{name}");
    }
    // Trees are taller than shrubs, which are taller than grass.
    let h = |n: &str| reg.get(reg.id_of(n).expect(n)).expect("s").canopy_height_m;
    assert!(h("oak") > h("berry_bush") && h("berry_bush") > h("meadow_grass"));
    assert!(reg.soil().days_per_year > 0.0);
}

#[test]
fn unknown_materials_are_rejected() {
    let m = message(parse_with(
        "foliage_material: \"grass\"",
        "foliage_material: \"no_such_material\"",
    ));
    assert!(m.contains("no_such_material"), "{m}");
    let m = message(parse_with(
        "trunk_material: Some(\"oak_wood\")",
        "trunk_material: Some(\"adamantium\")",
    ));
    assert!(m.contains("adamantium"), "{m}");
    let m = message(parse_with(
        "fruit_material: Some(\"berries\")",
        "fruit_material: Some(\"nectar\")",
    ));
    assert!(m.contains("nectar"), "{m}");
}

#[test]
fn out_of_range_values_are_rejected() {
    // Temperatures must be ordered.
    let m = message(parse_with("temp_opt_k: 292.0", "temp_opt_k: 260.0"));
    assert!(m.contains("temp_min_k < temp_opt_k"), "{m}");
    // Saturation above 1.
    let m = message(parse_with("moisture_max: 0.92", "moisture_max: 1.5"));
    assert!(m.contains("moisture_max"), "{m}");
    // Negative growth.
    let m = message(parse_with(
        "max_growth_rate_per_day: 0.012",
        "max_growth_rate_per_day: -0.1",
    ));
    assert!(m.contains("max_growth_rate_per_day"), "{m}");
    // Stoichiometry above the dry mass.
    let m = message(parse_with("n_frac: 0.005", "n_frac: 0.9"));
    assert!(m.contains("sum above 1"), "{m}");
    // A seed that does not fit.
    let m = message(parse_with("seed_biomass_kg: 0.003", "seed_biomass_kg: 3.0"));
    assert!(m.contains("seed_biomass_kg"), "{m}");
    // Soil values.
    let m = message(parse_with("q10: 2.0", "q10: 0.0"));
    assert!(m.contains("q10"), "{m}");
}

#[test]
fn names_must_be_unique_snake_case_and_fields_known() {
    let m = message(parse_with("name: \"conifer\"", "name: \"oak\""));
    assert!(m.contains("twice"), "{m}");
    let m = message(parse_with("name: \"conifer\"", "name: \"Conifer\""));
    assert!(m.contains("snake_case"), "{m}");
    // `deny_unknown_fields`.
    let r = parse_with("root_depth_m: 3.0,", "root_depth_m: 3.0, bogus_field: 1.0,");
    assert!(matches!(r, Err(PlantsError::Data(_))), "{r:?}");
}
