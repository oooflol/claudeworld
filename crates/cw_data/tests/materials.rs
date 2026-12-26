//! Integration tests for material loading and validation.

use cw_core::ids::MaterialId;
use cw_data::{DataError, MaterialRegistry, Phase, ValidationKind};
use std::path::PathBuf;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn invalid(case: &str) -> (String, ValidationKind) {
    match MaterialRegistry::load_dir(&fixture(case)) {
        Err(DataError::Invalid {
            file,
            material,
            kind,
        }) => {
            let msg = DataError::Invalid {
                file: file.clone(),
                material: material.clone(),
                kind: kind.clone(),
            }
            .to_string();
            assert!(msg.contains(&material), "message names the material: {msg}");
            assert!(
                msg.contains(&file.display().to_string()),
                "message names the file: {msg}"
            );
            (
                file.file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
                kind,
            )
        }
        other => panic!("expected validation error for {case}, got {other:?}"),
    }
}

#[test]
fn bundled_assets_load_and_validate() {
    let reg = MaterialRegistry::load_bundled().expect("bundled materials load");
    assert_eq!(reg.id_of("air"), Some(MaterialId::AIR));
    assert_eq!(reg.get(MaterialId::AIR).map(|m| m.phase), Some(Phase::Gas));
    for name in [
        "air",
        "water",
        "ice",
        "granite",
        "basalt",
        "limestone",
        "sandstone",
        "clay",
        "sand",
        "gravel",
        "loam",
        "topsoil",
        "hematite",
        "malachite",
        "coal",
        "oak_wood",
        "foliage",
        "berries",
        "shale",
        "snow",
        "silt",
        "peat",
        "birch_wood",
        "willow_wood",
        "conifer_wood",
        "conifer_needles",
        "light_foliage",
        "fern_frond",
        "copper",
        "roasted_berries",
    ] {
        assert!(reg.id_of(name).is_some(), "missing bundled material {name}");
    }
    assert_eq!(reg.len(), 37);
}

#[test]
fn ids_follow_sorted_name_order_after_air() {
    let reg = MaterialRegistry::load_bundled().expect("load");
    let names: Vec<&str> = reg.iter().map(|(_, m)| m.name.as_str()).collect();
    assert_eq!(names[0], "air");
    let mut rest = names[1..].to_vec();
    rest.sort_unstable();
    assert_eq!(&names[1..], rest.as_slice());
    for (id, m) in reg.iter() {
        assert_eq!(reg.id_of(&m.name), Some(id));
        assert_eq!(reg.get(id).map(|x| &x.name), Some(&m.name));
    }
    assert!(reg.get(MaterialId(999)).is_none());
}

#[test]
fn granular_materials_have_sane_physics() {
    let reg = MaterialRegistry::load_bundled().expect("load");
    for (_, m) in reg.iter().filter(|(_, m)| m.phase == Phase::Granular) {
        let g = m.granular.as_ref().expect("granular group");
        assert!((20.0..50.0).contains(&g.angle_of_repose_deg), "{}", m.name);
    }
}

#[test]
fn hydraulic_data_is_complete_and_in_range() {
    let reg = MaterialRegistry::load_bundled().expect("load");
    for (_, m) in reg.iter() {
        match m.phase {
            Phase::Solid | Phase::Granular => {
                let k = m.hydraulic_conductivity_m_s().expect("conductivity");
                let n = m.porosity().expect("porosity");
                assert!(k >= 0.0 && (0.0..1.0).contains(&n), "{}", m.name);
                if m.phase == Phase::Solid {
                    // Intact rock is nearly impermeable (Freeze & Cherry 1979).
                    assert!(k <= 1.0e-9, "{} K = {k}", m.name);
                }
            }
            _ => {
                assert!(m.hydraulic_conductivity_m_s().is_none(), "{}", m.name);
                assert!(m.porosity().is_none(), "{}", m.name);
            }
        }
        if let Some(g) = &m.granular {
            assert!(g.cohesion_saturated_pa <= g.cohesion_wet_pa, "{}", m.name);
            // Face erosion threshold: positive; cohesionless grains stay below cohesive soils.
            assert!(
                g.critical_shear_stress_pa > 0.0 && g.critical_shear_stress_pa < 100.0,
                "{}",
                m.name
            );
            assert!(
                g.grain_diameter_m > 1.0e-7 && g.grain_diameter_m < 0.1,
                "{}",
                m.name
            );
        }
    }
    // Ordering of the conductivities: gravel > sand > loam > silt > clay.
    let k = |n: &str| {
        reg.get(reg.id_of(n).expect("id"))
            .and_then(|m| m.hydraulic_conductivity_m_s())
            .expect("k")
    };
    assert!(k("gravel") > k("sand") && k("sand") > k("loam"));
    assert!(k("loam") > k("silt") && k("silt") > k("clay"));
    assert!((1.0e-5..1.0e-3).contains(&k("sand")), "sand ~1e-4 m/s");
    assert!(k("clay") <= 1.0e-8, "clay ~1e-9 m/s");
}

#[test]
fn bad_hydraulic_values_are_rejected() {
    use ValidationKind as V;
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("bad_hydraulic");
    std::fs::create_dir_all(&dir).expect("dir");
    let air = "(name: \"air\", display_name: \"Air\", phase: Gas, density_kg_m3: 1.2, color_srgb: (1, 2, 3), \
               thermal: (specific_heat_j_kgk: 1000.0, conductivity_w_mk: 0.02), composition: [(\"N2\", 1.0)])";
    let solid = |hyd: &str| {
        format!(
            "(name: \"rock\", display_name: \"R\", phase: Solid, density_kg_m3: 2000.0, color_srgb: (9, 9, 9), \
             hardness_mohs: 3.0, strength: (compressive_pa: 1.0e8, tensile_pa: 1.0e7), {hyd} \
             thermal: (specific_heat_j_kgk: 800.0, conductivity_w_mk: 1.0), composition: [(\"SiO2\", 1.0)])"
        )
    };
    let load = |hyd: &str| {
        std::fs::write(
            dir.join("m.ron"),
            format!("#![enable(implicit_some)]\n[{air}, {}]", solid(hyd)),
        )
        .expect("write");
        match MaterialRegistry::load_dir(&dir) {
            Err(DataError::Invalid { kind, .. }) => Some(kind),
            Err(e) => panic!("unexpected error {e}"),
            Ok(_) => None,
        }
    };
    assert_eq!(load(""), Some(V::MissingHydraulic));
    assert!(matches!(
        load("hydraulic: (hydraulic_conductivity_m_s: -1.0, porosity: 0.1),"),
        Some(V::BadHydraulic(_))
    ));
    assert!(matches!(
        load("hydraulic: (hydraulic_conductivity_m_s: 1.0e-10, porosity: 1.0),"),
        Some(V::BadHydraulic(_))
    ));
    assert_eq!(
        load("hydraulic: (hydraulic_conductivity_m_s: 1.0e-10, porosity: 0.1),"),
        None
    );
}

#[test]
fn electrical_data_orders_the_conductors() {
    let reg = MaterialRegistry::load_bundled().expect("load");
    let conductors: Vec<_> = reg
        .iter()
        .filter_map(|(_, m)| m.electrical.map(|e| (m, e)))
        .collect();
    assert!(conductors.len() >= 3, "copper, iron and carbon conduct");
    for (m, e) in &conductors {
        assert_eq!(m.phase, Phase::Solid, "{}", m.name);
        assert!(e.validate().is_ok(), "{}", m.name);
    }
    let e = |n: &str| {
        reg.get(reg.id_of(n).expect("id"))
            .and_then(|m| m.electrical)
            .expect("electrical")
    };
    // Copper 1.68e-8 < iron 9.7e-8 << carbon 3.5e-5 ohm m (CRC Handbook).
    assert!(e("copper").resistivity_ohm_m < e("iron_ingot").resistivity_ohm_m);
    assert!(e("iron_ingot").resistivity_ohm_m * 100.0 < e("charcoal").resistivity_ohm_m);
    assert!(e("charcoal").luminous_efficacy_lm_per_w > 0.0);
    assert_eq!(e("copper").luminous_efficacy_lm_per_w, 0.0);
    // Insulators carry no electrical block.
    for n in ["granite", "oak_wood", "clay", "water"] {
        assert!(
            reg.get(reg.id_of(n).expect("id"))
                .and_then(|m| m.electrical)
                .is_none(),
            "{n}"
        );
    }
}

#[test]
fn bad_electrical_values_are_rejected() {
    use ValidationKind as V;
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("bad_electrical");
    std::fs::create_dir_all(&dir).expect("dir");
    let air = "(name: \"air\", display_name: \"Air\", phase: Gas, density_kg_m3: 1.2, color_srgb: (1, 2, 3), \
               thermal: (specific_heat_j_kgk: 1000.0, conductivity_w_mk: 0.02), composition: [(\"N2\", 1.0)])";
    let load = |elec: &str| {
        let metal = format!(
            "(name: \"metal\", display_name: \"M\", phase: Solid, density_kg_m3: 8000.0, color_srgb: (9, 9, 9), \
             hardness_mohs: 3.0, strength: (compressive_pa: 1.0e8, tensile_pa: 1.0e8), \
             hydraulic: (hydraulic_conductivity_m_s: 0.0, porosity: 0.0), {elec} \
             thermal: (specific_heat_j_kgk: 400.0, conductivity_w_mk: 100.0), composition: [(\"Fe\", 1.0)])"
        );
        std::fs::write(
            dir.join("m.ron"),
            format!("#![enable(implicit_some)]\n[{air}, {metal}]"),
        )
        .expect("write");
        match MaterialRegistry::load_dir(&dir) {
            Err(DataError::Invalid { kind, .. }) => Some(kind),
            Err(e) => panic!("unexpected error {e}"),
            Ok(_) => None,
        }
    };
    assert_eq!(load(""), None);
    assert_eq!(
        load("electrical: (resistivity_ohm_m: 1.0e-7, melt_temp_k: 1800.0),"),
        None
    );
    for bad in [
        "electrical: (resistivity_ohm_m: 0.0, melt_temp_k: 1800.0),",
        "electrical: (resistivity_ohm_m: 1.0e-7, melt_temp_k: -1.0),",
        "electrical: (resistivity_ohm_m: 1.0e-7, melt_temp_k: 1800.0, luminous_efficacy_lm_per_w: 700.0),",
    ] {
        assert!(matches!(load(bad), Some(V::BadElectrical(_))), "{bad}");
    }
}

#[test]
fn duplicate_name() {
    let (file, kind) = invalid("duplicate_name");
    assert_eq!(file, "b_second.ron");
    assert!(
        matches!(kind, ValidationKind::DuplicateName { first_file } if first_file == "a_first.ron")
    );
}

#[test]
fn non_positive_density() {
    assert!(matches!(
        invalid("non_positive_density").1,
        ValidationKind::NonPositiveDensity(_)
    ));
}

#[test]
fn missing_hardness() {
    assert_eq!(
        invalid("missing_hardness").1,
        ValidationKind::MissingHardness
    );
}

#[test]
fn missing_granular() {
    assert_eq!(
        invalid("missing_granular").1,
        ValidationKind::MissingGranular
    );
}

#[test]
fn unexpected_granular() {
    assert_eq!(
        invalid("unexpected_granular").1,
        ValidationKind::UnexpectedGranular
    );
}

#[test]
fn melting_not_below_boiling() {
    assert!(matches!(
        invalid("melting_ge_boiling").1,
        ValidationKind::MeltingNotBelowBoiling { .. }
    ));
}

#[test]
fn composition_must_sum_to_one() {
    assert!(matches!(
        invalid("composition_sum").1,
        ValidationKind::BadComposition(_)
    ));
}

#[test]
fn angle_of_repose_open_interval() {
    assert!(matches!(
        invalid("angle_zero").1,
        ValidationKind::BadAngleOfRepose(_)
    ));
    assert!(matches!(
        invalid("angle_ninety").1,
        ValidationKind::BadAngleOfRepose(_)
    ));
}

#[test]
fn name_must_be_snake_case() {
    assert_eq!(invalid("bad_name").1, ValidationKind::BadName);
}

#[test]
fn unknown_fields_are_rejected() {
    assert!(matches!(
        MaterialRegistry::load_dir(&fixture("unknown_field")),
        Err(DataError::Parse { .. })
    ));
}

#[test]
fn parse_errors_name_the_file() {
    let err = MaterialRegistry::load_dir(&fixture("parse_error")).expect_err("must fail");
    assert!(matches!(err, DataError::Parse { .. }));
    assert!(err.to_string().contains("bad.ron"));
}

#[test]
fn air_is_required() {
    assert!(matches!(
        MaterialRegistry::load_dir(&fixture("missing_air")),
        Err(DataError::MissingAir { .. })
    ));
}

#[test]
fn missing_directory_is_io_error() {
    assert!(matches!(
        MaterialRegistry::load_dir(&fixture("nope")),
        Err(DataError::Io { .. })
    ));
}

#[allow(clippy::expect_used)] // test helper, not a `#[test]` fn
/// Writes a directory with `air` plus `others` generated materials and loads it.
fn load_generated(case: &str, others: usize) -> Result<MaterialRegistry, DataError> {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(case);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let mut text = String::from("#![enable(implicit_some)]\n[\n");
    let entry = |name: &str, phase: &str| {
        format!(
            "(name: \"{name}\", display_name: \"{name}\", phase: {phase}, density_kg_m3: 1000.0, \
             color_srgb: (1, 2, 3), hardness_mohs: 3.0, \
             strength: (compressive_pa: 1.0e8, tensile_pa: 1.0e7), \
             hydraulic: (hydraulic_conductivity_m_s: 1.0e-10, porosity: 0.05), \
             thermal: (specific_heat_j_kgk: 800.0, conductivity_w_mk: 1.0), \
             composition: [(\"SiO2\", 1.0)]),\n"
        )
    };
    text.push_str(
        &entry("air", "Gas")
            .replace("hardness_mohs: 3.0, ", "")
            .replace("strength: (compressive_pa: 1.0e8, tensile_pa: 1.0e7), ", "")
            .replace(
                "hydraulic: (hydraulic_conductivity_m_s: 1.0e-10, porosity: 0.05), ",
                "",
            ),
    );
    for i in 0..others {
        text.push_str(&entry(&format!("mat_{i}"), "Solid"));
    }
    text.push_str("]\n");
    std::fs::write(dir.join("m.ron"), text).expect("write materials");
    MaterialRegistry::load_dir(&dir)
}

#[test]
fn material_count_limit_is_4096() {
    let at_limit = load_generated("limit_ok", cw_core::consts::MAX_MATERIALS - 1).expect("loads");
    assert_eq!(at_limit.len(), cw_core::consts::MAX_MATERIALS);
    let err = load_generated("limit_over", cw_core::consts::MAX_MATERIALS).expect_err("must fail");
    assert!(matches!(err, DataError::TooManyMaterials(4097)), "{err:?}");
}
