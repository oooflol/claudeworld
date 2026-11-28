//! The bundled tools load and validate, voxel masses are integer milligrams, and the carry
//! limit slows linearly.

#![allow(clippy::expect_used)]

use cw_data::{
    MaterialRegistry, MaterialRole, Phase, PlayerData, ToolsData, ToolsError, voxel_mass_mg,
};
use std::path::Path;

fn materials() -> MaterialRegistry {
    MaterialRegistry::load_bundled().expect("materials")
}

#[test]
fn voxel_mass_is_the_rounded_density_times_a_litre_over_a_thousand() {
    // 1 voxel = 1 litre / 1000 = 1e-3 m3 = 1e6 mm3: a density of d kg/m3 is d g, which is
    // d * 1000 mg.
    assert_eq!(voxel_mass_mg(2700.0), 2_700_000);
    assert_eq!(voxel_mass_mg(1000.0), 1_000_000);
    assert_eq!(voxel_mass_mg(1.2), 1200);
    // Rounded to the nearest milligram.
    assert_eq!(voxel_mass_mg(1234.5678), 1_234_568);
    let reg = materials();
    for (id, m) in reg.iter() {
        assert_eq!(
            reg.voxel_mass_mg(id),
            voxel_mass_mg(m.density_kg_m3),
            "{}",
            m.name
        );
        assert!(reg.voxel_mass_mg(id) > 0, "{}", m.name);
    }
}

#[test]
fn bundled_tools_load_and_every_role_has_a_material() {
    let reg = materials();
    let tools = ToolsData::load_bundled(&reg).expect("bundled tools.ron");
    assert!(
        (tools.hand.hardness_mohs - 2.5).abs() < 1e-6,
        "the hand is a fingernail"
    );
    for t in &tools.tools {
        assert!(!tools.head_candidates(t, &reg).is_empty(), "{}", t.name);
    }
    // A shovel takes a 2 x 2 x 1 footprint.
    let shovel = tools
        .tools
        .iter()
        .find(|t| t.footprint_voxels == (2, 2, 1))
        .expect("a tool with the shovel footprint");
    assert!(shovel.dig_rate_kg_s > 0.0);
}

fn text_with(from: &str, to: &str) -> String {
    let path = cw_data::assets_dir().join("data").join("tools.ron");
    let text = std::fs::read_to_string(path).expect("read");
    assert!(text.contains(from), "test pattern `{from}` not in the file");
    text.replace(from, to)
}

#[test]
fn nonsense_is_rejected() {
    let reg = materials();
    let parse = |text: String| ToolsData::parse(&text, Path::new("tools.ron"), &reg);
    assert!(matches!(
        parse(text_with("hardness_mohs: 2.5", "hardness_mohs: 0.0")),
        Err(ToolsError::Invalid { .. })
    ));
    assert!(matches!(
        parse(text_with(
            "head: Tag(\"stone\")",
            "head: Tag(\"no_such_tag\")"
        )),
        Err(ToolsError::Invalid { .. })
    ));
    assert!(matches!(
        parse(text_with(
            "footprint_voxels: (2, 2, 1)",
            "footprint_voxels: (0, 2, 1)"
        )),
        Err(ToolsError::Invalid { .. })
    ));
    assert!(matches!(
        parse(text_with("name: \"stone_pick\"", "name: \"wooden_shovel\"")),
        Err(ToolsError::Invalid { .. })
    ));
}

#[test]
fn a_role_matches_solids_and_loose_grains_but_never_a_liquid_or_a_gas() {
    let reg = materials();
    // The tag of the knappable stones is on a solid rock and on the gravel of a river bed.
    let role = MaterialRole::Tag("knappable".to_string());
    let phases: Vec<Phase> = reg
        .iter()
        .filter(|(_, m)| role.matches(m))
        .map(|(_, m)| m.phase)
        .collect();
    assert!(phases.contains(&Phase::Solid) && phases.contains(&Phase::Granular));
    // Liquid water carries the tag `water` and is never a part of a tool.
    let water = MaterialRole::Tag("water".to_string());
    assert!(
        reg.iter()
            .filter(|(_, m)| m.phase == Phase::Liquid || m.phase == Phase::Gas)
            .all(|(_, m)| !water.matches(m) && !role.matches(m))
    );
}

#[test]
fn carry_slows_linearly_from_the_limit_to_zero_at_twice_the_limit() {
    let data = PlayerData::load_bundled().expect("player");
    let limit = f64::from(data.carry.limit_kg);
    assert_eq!(data.carry.speed_factor(0.0), 1.0);
    assert_eq!(data.carry.speed_factor(limit), 1.0);
    assert!((data.carry.speed_factor(1.5 * limit) - 0.5).abs() < 1e-6);
    assert_eq!(data.carry.speed_factor(2.0 * limit), 0.0);
    assert_eq!(data.carry.speed_factor(3.0 * limit), 0.0);
}
