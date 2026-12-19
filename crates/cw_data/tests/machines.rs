//! Machines (M8): the bundled data loads, every machine is consistent, bad data is rejected.

#![allow(clippy::expect_used)]

use cw_data::{MachineError, MachineRegistry, MachineRole};
use std::path::Path;

const GOOD: &str = r#"(
    name: "m", display_name: "M", role: Kiln,
    chamber_volume_m3: 0.01, max_pressure_pa: 2.0e5, max_temp_k: 1000.0,
    thermal_mass_j_k: 1.0e4, heat_loss_w_k: 2.0, max_power_in_w: 1000.0, max_power_out_w: 0.0,
    efficiency: 0.5, size_voxels: (3, 3, 3), color_srgb: (1, 2, 3),
)"#;

fn parse(machine: &str) -> Result<MachineRegistry, MachineError> {
    MachineRegistry::parse(&format!("[{machine}]"), Path::new("test.ron"))
}

fn message(machine: &str) -> String {
    match parse(machine) {
        Err(MachineError::Invalid { message, .. }) => message,
        other => panic!("expected a validation error, got {other:?}"),
    }
}

#[test]
fn bundled_machines_load() {
    let reg = MachineRegistry::load_bundled().expect("machines");
    for name in [
        "kiln",
        "bloomery_furnace",
        "boiler",
        "steam_turbine",
        "electrolyzer",
        "ore_crusher",
        "pressure_tank",
        "gas_pipe",
    ] {
        assert!(reg.get(name).is_some(), "missing {name}");
    }
    assert_eq!(reg.len(), 8);
    assert_eq!(reg.with_role(MachineRole::Pipe).count(), 1);
    let kiln = reg.get("kiln").expect("kiln");
    assert_eq!(kiln.role, MachineRole::Kiln);
    assert!(kiln.chamber_volume_m3 <= kiln.box_volume_m3());
}

#[test]
fn the_turbine_gives_out_less_than_it_takes_in() {
    let reg = MachineRegistry::load_bundled().expect("machines");
    let t = reg.get("steam_turbine").expect("turbine");
    assert!(t.max_power_out_w <= t.max_power_in_w * t.efficiency * 1.001);
}

#[test]
fn the_electrolyzer_covers_the_power_of_its_reaction() {
    use cw_data::{GasRegistry, MaterialRegistry, ReactionRegistry};
    let materials = MaterialRegistry::load_bundled().expect("materials");
    let gases = GasRegistry::load_bundled().expect("gases");
    let reactions = ReactionRegistry::load_bundled(&materials, &gases).expect("reactions");
    let machines = MachineRegistry::load_bundled().expect("machines");
    let p = reactions
        .process("water_electrolysis")
        .expect("electrolysis");
    let e = machines.get("electrolyzer").expect("electrolyzer");
    assert!(f64::from(e.max_power_in_w) >= f64::from(p.power_w));
}

#[test]
fn the_good_example_loads() {
    assert_eq!(parse(GOOD).expect("good").len(), 1);
}

#[test]
fn out_of_range_values_are_rejected() {
    for (from, to, label) in [
        (
            "chamber_volume_m3: 0.01",
            "chamber_volume_m3: 0.0",
            "chamber_volume_m3",
        ),
        (
            "chamber_volume_m3: 0.01",
            "chamber_volume_m3: 1.0",
            "does not fit",
        ),
        (
            "max_pressure_pa: 2.0e5",
            "max_pressure_pa: -1.0",
            "max_pressure_pa",
        ),
        ("max_temp_k: 1000.0", "max_temp_k: 1.0e6", "max_temp_k"),
        (
            "thermal_mass_j_k: 1.0e4",
            "thermal_mass_j_k: 0.0",
            "thermal_mass_j_k",
        ),
        ("heat_loss_w_k: 2.0", "heat_loss_w_k: -2.0", "heat_loss_w_k"),
        ("efficiency: 0.5", "efficiency: 1.5", "efficiency"),
        ("efficiency: 0.5", "efficiency: 0.0", "efficiency"),
        (
            "size_voxels: (3, 3, 3)",
            "size_voxels: (0, 3, 3)",
            "size_voxels",
        ),
        (
            "size_voxels: (3, 3, 3)",
            "size_voxels: (3, 99, 3)",
            "size_voxels",
        ),
        ("max_power_in_w: 1000.0", "max_power_in_w: 0.0", "power"),
        ("max_power_out_w: 0.0", "max_power_out_w: 900.0", "exceeds"),
        ("name: \"m\"", "name: \"Bad Name\"", "snake_case"),
    ] {
        let m = message(&GOOD.replace(from, to));
        assert!(m.contains(label), "{to}: {m}");
    }
}

#[test]
fn a_pipe_has_no_power_ports() {
    let m = message(&GOOD.replace("role: Kiln", "role: Pipe"));
    assert!(m.contains("no power ports"), "{m}");
}

#[test]
fn unknown_fields_and_duplicates_are_rejected() {
    let extra = GOOD.replace("efficiency: 0.5,", "efficiency: 0.5, recipe: \"x\",");
    assert!(matches!(parse(&extra), Err(MachineError::Data(_))));
    assert!(matches!(
        parse(&format!("{GOOD},{GOOD}")),
        Err(MachineError::Invalid { .. })
    ));
}

#[test]
fn bundled_recipes_only_make_known_machines() {
    let materials = cw_data::MaterialRegistry::load_bundled().expect("materials");
    let tools = cw_data::ToolsData::load_bundled(&materials).expect("tools");
    let recipes = cw_data::RecipesData::load_bundled(&materials, &tools).expect("recipes");
    let machines = MachineRegistry::load_bundled().expect("machines");
    recipes.validate_machines(&machines).expect("valid");
}
