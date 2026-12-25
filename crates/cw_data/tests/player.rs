//! The bundled player data loads and the validation rejects nonsense.

#![allow(clippy::expect_used)] // test helpers, not `#[test]` functions

use cw_data::PlayerData;
use std::path::Path;

#[test]
fn bundled_player_loads() {
    let p = PlayerData::load_bundled().expect("bundled player.ron");
    assert!((p.body.width_m - 0.6).abs() < 1e-6);
    assert!((p.body.height_m - 1.8).abs() < 1e-6);
    assert!((p.body.eye_height_m - 1.65).abs() < 1e-6);
    assert!((p.movement.walk_speed_m_s - 1.4).abs() < 1e-6);
    assert!((p.movement.sprint_speed_mult - 1.65).abs() < 1e-6);
    assert!((p.movement.jump_height_m - 0.5).abs() < 1e-6);
    assert!((p.movement.step_up_height_m - 0.3).abs() < 1e-6);
}

fn text_with(from: &str, to: &str) -> String {
    let path = cw_data::assets_dir().join("data").join("player.ron");
    let text = std::fs::read_to_string(path).expect("read");
    assert!(text.contains(from), "test pattern `{from}` not in the file");
    text.replace(from, to)
}

#[test]
fn rejects_out_of_range_values() {
    let origin = Path::new("test.ron");
    for (from, to) in [
        ("eye_height_m: 1.65", "eye_height_m: 1.9"),
        ("mass_kg: 75.0", "mass_kg: -1.0"),
        ("walk_speed_m_s: 1.4", "walk_speed_m_s: 5.0"),
        ("step_up_height_m: 0.3", "step_up_height_m: 1.0"),
        ("sprint_speed_mult: 1.65", "sprint_speed_mult: 0.5"),
        ("sprint_energy_mult: 2.4", "sprint_energy_mult: 0.0"),
        ("fall_injury_speed_m_s: 7.7", "fall_injury_speed_m_s: 0.0"),
    ] {
        assert!(
            PlayerData::parse(&text_with(from, to), origin).is_err(),
            "{from} -> {to} must be rejected"
        );
    }
}

#[test]
fn a_file_without_the_sprint_and_feel_fields_gets_the_defaults() {
    let bundled = PlayerData::load_bundled().expect("bundled player.ron");
    let path = cw_data::assets_dir().join("data").join("player.ron");
    let text = std::fs::read_to_string(path).expect("read");
    let new = ["sprint_", "ground_", "corner_"];
    let old: Vec<&str> = text
        .lines()
        .filter(|l| !new.iter().any(|p| l.trim_start().starts_with(p)))
        .collect();
    let old = PlayerData::parse(&old.join("\n"), Path::new("old.ron")).expect("parses");
    assert_eq!(old.movement, bundled.movement);
}

#[test]
fn rejects_unknown_fields() {
    let text = text_with("injury: (", "injury: (\n        bogus: 1.0,");
    assert!(PlayerData::parse(&text, Path::new("test.ron")).is_err());
}

#[test]
fn the_needs_section_loads_and_the_validation_rejects_nonsense() {
    let p = PlayerData::load_bundled().expect("bundled player.ron");
    let n = &p.needs;
    // 1 MET is 3.5 mL O2 per kg and minute at 20.1 kJ/L.
    assert!((f64::from(n.metabolism.resting_w_per_kg) - 3.5e-3 * 20100.0 / 60.0).abs() < 0.01);
    assert!(n.air.o2_pressure_min_pa < n.air.o2_pressure_full_pa);
    assert!(n.heat.hypothermia_k < n.heat.set_point_k);
    let origin = Path::new("test.ron");
    for (from, to) in [
        ("o2_pressure_min_pa: 8000.0", "o2_pressure_min_pa: 20000.0"),
        ("fall_lethal_speed_m_s: 16.0", "fall_lethal_speed_m_s: 5.0"),
        ("hypothermia_k: 308.15", "hypothermia_k: 312.0"),
        ("respiratory_quotient: 0.85", "respiratory_quotient: 0.0"),
        ("reserve_kg: 3.0", "reserve_kg: -1.0"),
        ("oxygen: \"O2\"", "oxygen: \"\""),
    ] {
        assert!(
            PlayerData::parse(&text_with(from, to), origin).is_err(),
            "{from} -> {to} must be rejected"
        );
    }
}
