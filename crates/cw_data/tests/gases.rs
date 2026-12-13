//! Tests of the gas registry and its validation.

#![allow(clippy::expect_used, clippy::panic)]

use cw_data::{GasError, GasKind, GasRegistry, GasValidation, MaterialRegistry};
use std::path::Path;

fn parse(text: &str) -> Result<GasRegistry, GasError> {
    GasRegistry::parse(text, Path::new("test.ron"))
}

fn gas(name: &str, formula: &str, mass: f32, extra: &str) -> String {
    format!(
        r#"(name: "{name}", display_name: "x", formula: {formula}, molar_mass_g_mol: {mass},
            cp_j_molk: 29.0, diffusivity_m2_s: 1.0e-5, kind: Gas{extra})"#
    )
}

fn one(g: &str) -> Result<GasRegistry, GasError> {
    parse(&format!("[{g}]"))
}

fn kind(r: Result<GasRegistry, GasError>) -> GasValidation {
    match r {
        Err(GasError::Invalid { kind, .. }) => kind,
        other => panic!("expected a validation error, got {other:?}"),
    }
}

#[test]
fn bundled_gases_load_and_match_air() {
    let gases = GasRegistry::load_bundled().expect("gases");
    assert_eq!(gases.len(), 8);
    for name in ["N2", "O2", "Ar", "CO2", "H2O", "CO", "soot", "H2"] {
        assert!(gases.id_of(name).is_some(), "{name}");
    }
    let soot = gases.get(gases.id_of("soot").expect("soot")).expect("soot");
    assert_eq!(soot.kind, GasKind::Aerosol);
    assert_eq!(soot.element_count("C"), 1);
    let materials = MaterialRegistry::load_bundled().expect("materials");
    let air = materials
        .get(materials.id_of("air").expect("air"))
        .expect("air");
    let x = gases.mole_fractions(air).expect("air composition");
    let o2 = x[gases.id_of("O2").expect("O2").index()];
    assert!((x.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!((o2 - 0.2095).abs() < 0.002, "O2 mole fraction {o2}");
}

#[test]
fn rejects_bad_definitions() {
    assert_eq!(
        kind(one(&gas("1x", "[(\"N\", 2)]", 28.014, ""))),
        GasValidation::BadName
    );
    assert!(matches!(
        kind(one(&gas("X", "[]", 28.0, ""))),
        GasValidation::BadFormula(_)
    ));
    assert!(matches!(
        kind(one(&gas("X", "[(\"Zz\", 1)]", 28.0, ""))),
        GasValidation::BadFormula(_)
    ));
    assert!(matches!(
        kind(one(&gas("N2", "[(\"N\", 2)]", 30.0, ""))),
        GasValidation::MolarMassMismatch { .. }
    ));
    let low_cp = gas("N2", "[(\"N\", 2)]", 28.014, "").replace("29.0", "8.0");
    assert!(matches!(
        kind(one(&low_cp)),
        GasValidation::HeatCapacityBelowR(_)
    ));
    let dup = format!(
        "[{}, {}]",
        gas("N2", "[(\"N\", 2)]", 28.014, ""),
        gas("N2", "[(\"N\", 2)]", 28.014, "")
    );
    assert_eq!(kind(parse(&dup)), GasValidation::DuplicateName);
    let zero_d = gas("N2", "[(\"N\", 2)]", 28.014, "").replace("1.0e-5", "0.0");
    assert!(matches!(
        kind(one(&zero_d)),
        GasValidation::NonPositive("diffusivity_m2_s", _)
    ));
}

#[test]
fn rejects_more_than_eight_species_and_unknown_fields() {
    let many: Vec<String> = (0..9)
        .map(|i| gas(&format!("A{i}"), "[(\"Ar\", 1)]", 39.948, ""))
        .collect();
    assert!(matches!(
        parse(&format!("[{}]", many.join(","))),
        Err(GasError::TooMany(9))
    ));
    assert!(matches!(
        one(&gas("N2", "[(\"N\", 2)]", 28.014, ", bogus: 1")),
        Err(GasError::Data(_))
    ));
}

#[test]
fn air_composition_with_an_unknown_species_is_rejected() {
    let gases = parse(&format!("[{}]", gas("N2", "[(\"N\", 2)]", 28.014, ""))).expect("one gas");
    let materials = MaterialRegistry::load_bundled().expect("materials");
    let air = materials
        .get(materials.id_of("air").expect("air"))
        .expect("air");
    assert!(matches!(
        gases.mole_fractions(air),
        Err(GasError::UnknownSpecies { .. })
    ));
}
