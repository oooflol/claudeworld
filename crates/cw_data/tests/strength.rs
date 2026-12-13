//! Tests for the solid strength group and the reviewed granular values.

use cw_data::{DataError, MaterialRegistry, Phase, ValidationKind};
use std::path::PathBuf;

fn kind_of(case: &str) -> ValidationKind {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(case);
    match MaterialRegistry::load_dir(&dir) {
        Err(DataError::Invalid { kind, .. }) => kind,
        other => panic!("expected validation error for {case}, got {other:?}"),
    }
}

#[test]
fn strength_validation() {
    assert_eq!(kind_of("missing_strength"), ValidationKind::MissingStrength);
    assert_eq!(
        kind_of("unexpected_strength"),
        ValidationKind::UnexpectedStrength
    );
    assert!(matches!(
        kind_of("bad_strength"),
        ValidationKind::BadStrength(_)
    ));
}

#[test]
fn every_solid_has_plausible_strength() {
    let reg = MaterialRegistry::load_bundled().expect("load");
    for (_, m) in reg.iter() {
        match (m.phase, m.strength) {
            (Phase::Solid, Some(s)) => {
                // Intact rock, ore, wood and ice all lie between 0.5 MPa and 400 MPa; the metals
                // of M8 (wrought iron and mild steel, 250-500 MPa) lift the ceiling to 1 GPa.
                for v in [s.compressive_pa, s.tensile_pa] {
                    assert!((0.5e6..1000.0e6).contains(&v), "{}: {v} Pa", m.name);
                }
            }
            (Phase::Solid, None) => panic!("{} has no strength", m.name),
            (_, s) => assert!(s.is_none(), "{} must not have strength", m.name),
        }
    }
    let tensile = |n: &str| {
        reg.get(reg.id_of(n).expect(n))
            .and_then(|m| m.strength)
            .map(|s| s.tensile_pa)
            .expect(n)
    };
    let granite = reg
        .get(reg.id_of("granite").expect("granite"))
        .and_then(|m| m.strength)
        .expect("granite strength");
    assert_eq!(granite.compressive_pa, 130.0e6);
    assert_eq!(granite.tensile_pa, 10.0e6);
    assert!(tensile("shale") < tensile("sandstone"));
    assert!(tensile("sandstone") < tensile("granite"));
    assert!(tensile("ice") < tensile("shale"));
}

#[test]
fn granular_values_match_geotechnical_references() {
    let reg = MaterialRegistry::load_bundled().expect("load");
    let g = |n: &str| {
        reg.get(reg.id_of(n).expect(n))
            .and_then(|m| m.granular.clone())
            .expect(n)
    };
    // Dry sand and gravel are cohesionless; clay is 10..=50 kPa; loam/topsoil a few kPa.
    assert_eq!(g("sand").cohesion_dry_pa, 0.0);
    assert_eq!(g("gravel").cohesion_dry_pa, 0.0);
    assert!((10_000.0..=50_000.0).contains(&g("clay").cohesion_dry_pa));
    for soil in ["loam", "topsoil", "silt", "peat"] {
        assert!(
            (1_000.0..=10_000.0).contains(&g(soil).cohesion_dry_pa),
            "{soil}"
        );
    }
    // Dry sand 30..=36 deg, angular gravel 35..=40 deg.
    assert!((30.0..=36.0).contains(&g("sand").angle_of_repose_deg));
    assert!((35.0..=40.0).contains(&g("gravel").angle_of_repose_deg));
}
