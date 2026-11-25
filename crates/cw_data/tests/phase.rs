//! Phase change data of materials: latent heats, products, saturation curves.

#![allow(clippy::expect_used)]

use cw_data::{DataError, GasRegistry, MaterialRegistry, ValidationKind};
use std::path::PathBuf;

/// Loads `air` plus the given materials `(name, phase, thermal fields)`.
fn load_case(case: &str, extra: &[(&str, &str, &str)]) -> Result<MaterialRegistry, DataError> {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(case);
    std::fs::create_dir_all(&dir).expect("dir");
    let mut text = String::from(
        "#![enable(implicit_some)]\n[(name: \"air\", display_name: \"Air\", phase: Gas, \
         density_kg_m3: 1.2, color_srgb: (1, 2, 3), \
         thermal: (specific_heat_j_kgk: 1000.0, conductivity_w_mk: 0.02), composition: [(\"N2\", 1.0)]),\n",
    );
    for (name, phase, thermal) in extra {
        let solid = if *phase == "Solid" {
            "hardness_mohs: 3.0, strength: (compressive_pa: 1.0e8, tensile_pa: 1.0e7), \
             hydraulic: (hydraulic_conductivity_m_s: 0.0, porosity: 0.0), "
        } else {
            ""
        };
        text.push_str(&format!(
            "(name: \"{name}\", display_name: \"{name}\", phase: {phase}, density_kg_m3: 1000.0, \
             color_srgb: (1, 2, 3), {solid}thermal: ({thermal}), composition: [(\"H2O\", 1.0)]),\n"
        ));
    }
    text.push_str("]\n");
    std::fs::write(dir.join("m.ron"), text).expect("write");
    MaterialRegistry::load_dir(&dir)
}

#[test]
fn phase_products_are_validated() {
    let base = "specific_heat_j_kgk: 2000.0, conductivity_w_mk: 1.0";
    let melt = |to: &str| {
        format!(
            "{base}, melting_point_k: 273.0, latent_heat_fusion_j_kg: 3.0e5, melts_to: \"{to}\""
        )
    };
    // A product that exists loads.
    let ok = load_case(
        "phase_ok",
        &[("cube", "Solid", &melt("slush")), ("slush", "Liquid", base)],
    );
    assert!(ok.is_ok(), "{ok:?}");
    // An unknown product, a circle and a melting point without latent heat are rejected.
    let unknown = load_case("phase_unknown", &[("cube", "Solid", &melt("nothing"))]);
    assert!(
        matches!(unknown, Err(DataError::BadPhaseProduct { .. })),
        "{unknown:?}"
    );
    let circle = load_case(
        "phase_circle",
        &[("a", "Solid", &melt("b")), ("b", "Solid", &melt("a"))],
    );
    assert!(
        matches!(circle, Err(DataError::BadPhaseProduct { .. })),
        "{circle:?}"
    );
    let no_latent = load_case(
        "phase_no_latent",
        &[(
            "a",
            "Solid",
            &format!("{base}, melting_point_k: 273.0, melts_to: \"a\""),
        )],
    );
    assert!(
        matches!(
            no_latent,
            Err(DataError::Invalid {
                kind: ValidationKind::BadThermal(_),
                ..
            })
        ),
        "{no_latent:?}"
    );
}

#[test]
fn boiling_products_need_a_curve_and_a_species() {
    let base = "specific_heat_j_kgk: 2000.0, conductivity_w_mk: 1.0";
    let boil = format!(
        "{base}, boiling_point_k: 373.0, latent_heat_vaporization_j_kg: 2.0e6, boils_to: \"H2O\""
    );
    let no_curve = load_case("phase_no_curve", &[("w", "Liquid", &boil)]);
    assert!(
        matches!(no_curve, Err(DataError::Invalid { .. })),
        "{no_curve:?}"
    );
    let with_curve = format!("{boil}, vapour_pressure: (a_pa: 610.0, b: 17.6, c_k: 243.0)");
    let reg = load_case("phase_curve", &[("w", "Liquid", &with_curve)]).expect("loads");
    let gases = GasRegistry::load_bundled().expect("gases");
    assert!(reg.validate_boiling_products(&gases).is_ok());
    let bad = with_curve.replace("\"H2O\"", "\"XeF6\"");
    let reg = load_case("phase_species", &[("w", "Liquid", &bad)]).expect("loads");
    assert!(matches!(
        reg.validate_boiling_products(&gases),
        Err(DataError::BadPhaseProduct { .. })
    ));
}

#[test]
fn bundled_phase_data_is_consistent() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let gases = GasRegistry::load_bundled().expect("gases");
    reg.validate_boiling_products(&gases).expect("species");
    let water = reg.get(reg.id_of("water").expect("water")).expect("water");
    let ice = reg.get(reg.id_of("ice").expect("ice")).expect("ice");
    assert_eq!(ice.thermal.melts_to.as_deref(), Some("water"));
    assert_eq!(water.thermal.boils_to.as_deref(), Some("H2O"));
    // The Magnus curve gives the known vapour pressures of water: 2.339 kPa at 20 C, 101.3 kPa
    // at 100 C (CRC Handbook), within 1 % and 3 %.
    let magnus = water.thermal.vapour_pressure.expect("curve");
    assert!((magnus.pressure_pa(293.15) / 2339.0 - 1.0).abs() < 0.01);
    assert!((magnus.pressure_pa(373.15) / 101_325.0 - 1.0).abs() < 0.03);
}
