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
    assert!((p.movement.sprint_speed_m_s - 3.0).abs() < 1e-6);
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
        ("fall_injury_speed_m_s: 7.7", "fall_injury_speed_m_s: 0.0"),
    ] {
        assert!(
            PlayerData::parse(&text_with(from, to), origin).is_err(),
            "{from} -> {to} must be rejected"
        );
    }
}

#[test]
fn rejects_unknown_fields() {
    let text = text_with("injury: (", "injury: (\n        bogus: 1.0,");
    assert!(PlayerData::parse(&text, Path::new("test.ron")).is_err());
}
