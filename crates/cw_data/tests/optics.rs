//! Tests of the optical data of aerosols (the smoke renderer draws every aerosol with a mass
//! extinction coefficient, whatever its name).

#![allow(clippy::expect_used, clippy::panic)]

use cw_data::{GasError, GasId, GasRegistry, GasValidation};
use std::path::Path;

fn parse(text: &str) -> Result<GasRegistry, GasError> {
    GasRegistry::parse(text, Path::new("test.ron"))
}

fn aerosol(particle: &str) -> String {
    format!(
        r#"[(name: "dust", display_name: "x", formula: [("C", 1)], molar_mass_g_mol: 12.011,
            cp_j_molk: 8.5, diffusivity_m2_s: 1.0e-9, kind: Aerosol, particle: Some({particle}))]"#
    )
}

#[test]
fn soot_has_the_measured_optical_data() {
    let gases = GasRegistry::load_bundled().expect("gases");
    let soot = gases.get(gases.id_of("soot").expect("soot")).expect("soot");
    let p = soot.particle.expect("particle");
    // Flaming smoke: 8.7 +- 1.1 m2/g (Mulholland and Croarkin 2000), i.e. 7.6 to 9.8 m2/g.
    assert!(
        (7600.0..=9800.0).contains(&p.mass_extinction_m2_kg),
        "{}",
        p.mass_extinction_m2_kg
    );
    assert!((0.1..=0.5).contains(&p.single_scattering_albedo));
    // 1 mol of soot is 12.011 g: 104 m2 of extinction cross-section.
    let per_mol = soot.extinction_m2_per_mol();
    assert!((100.0..=110.0).contains(&per_mol), "{per_mol}");
    // Gases never extinguish; only aerosols with a coefficient render.
    let n2 = gases.get(gases.id_of("N2").expect("N2")).expect("N2");
    assert_eq!(n2.extinction_m2_per_mol(), 0.0);
    let visible: Vec<&str> = (0..gases.len())
        .filter_map(|i| gases.get(GasId(i as u8)))
        .filter(|g| g.extinction_m2_per_mol() > 0.0)
        .map(|g| g.name.as_str())
        .collect();
    assert_eq!(visible, ["soot"]);
}

#[test]
fn extinction_defaults_to_invisible() {
    let plain = parse(&aerosol("(diameter_m: 1.0e-6, density_kg_m3: 1000.0)"))
        .expect("an aerosol without optical data is valid");
    let g = plain.get(GasId(0)).expect("gas");
    assert_eq!(g.extinction_m2_per_mol(), 0.0);
}

#[test]
fn optical_data_is_validated() {
    for (extra, what) in [
        ("mass_extinction_m2_kg: -1.0", "negative"),
        ("mass_extinction_m2_kg: 1.0e9", "huge"),
        (
            "mass_extinction_m2_kg: 8700.0, single_scattering_albedo: 1.5",
            "albedo",
        ),
    ] {
        let r = parse(&aerosol(&format!(
            "(diameter_m: 1.0e-6, density_kg_m3: 1000.0, {extra})"
        )));
        match r {
            Err(GasError::Invalid { kind, .. }) => {
                assert!(
                    matches!(kind, GasValidation::BadParticle(_)),
                    "{what}: {kind:?}"
                );
            }
            other => panic!("{what} must be rejected, got {other:?}"),
        }
    }
}

#[test]
fn water_carries_its_measured_optics() {
    let reg = cw_data::MaterialRegistry::load_bundled().expect("materials");
    let water = reg.get(reg.id_of("water").expect("water")).expect("water");
    let o = water.optics.expect("water optics");
    assert!(o.validate().is_ok());
    // Pure water absorbs red far more than green (Pope and Fry 1997); dissolved organic matter
    // makes blue absorb more than green, so deep water turns olive / blue-green.
    let a = o.absorption_per_m;
    assert!(a[0] > 2.0 * a[1] && a[2] > a[1], "{a:?}");
    // A clear stream: the image of a 1 m deep bed keeps more than a third of its green light.
    assert!((-o.attenuation_per_m()[1]).exp() > 0.33);
}

#[test]
fn optics_are_validated_and_only_for_liquids() {
    let reg = cw_data::MaterialRegistry::load_bundled().expect("materials");
    let water = reg.get(reg.id_of("water").expect("water")).expect("water");
    let mut m = water.clone();
    let mut o = m.optics.expect("optics");
    o.absorption_per_m[0] = -0.1;
    m.optics = Some(o);
    assert!(matches!(
        m.validate(),
        Err(cw_data::ValidationKind::BadOptics(_))
    ));
    let mut o = water.optics.expect("optics");
    o.backscatter_ratio = 1.5;
    m.optics = Some(o);
    assert!(m.validate().is_err());
    let mut granite = reg
        .get(reg.id_of("granite").expect("granite"))
        .expect("granite")
        .clone();
    granite.optics = water.optics;
    assert!(granite.validate().is_err());
}
