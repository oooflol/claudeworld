//! The bundled animal data loads and validates; bad values, duplicate names and unknown fields
//! are rejected.

#![allow(clippy::expect_used)]

use cw_data::{AnimalRegistry, AnimalsError, Diet};
use std::path::Path;

fn bundled_text() -> String {
    std::fs::read_to_string(AnimalRegistry::bundled_path()).expect("read animals.ron")
}

fn parse_with(from: &str, to: &str) -> Result<AnimalRegistry, AnimalsError> {
    let text = bundled_text();
    assert!(text.contains(from), "test pattern `{from}` not in the file");
    AnimalRegistry::parse(&text.replacen(from, to, 1), Path::new("animals.ron"))
}

fn message(r: Result<AnimalRegistry, AnimalsError>) -> String {
    match r {
        Err(e) => e.to_string(),
        Ok(_) => panic!("expected the data to be rejected"),
    }
}

#[test]
fn bundled_animals_load() {
    let reg = AnimalRegistry::load_bundled().expect("bundled animals.ron");
    assert_eq!(reg.len(), 3);
    let get = |n: &str| reg.get(reg.id_of(n).expect(n)).expect("species");
    let (rabbit, deer, wolf) = (get("rabbit"), get("deer"), get("wolf"));
    assert_eq!(rabbit.diet, Diet::Herbivore);
    assert_eq!(deer.diet, Diet::Herbivore);
    assert_eq!(wolf.diet, Diet::Predator);
    assert!(rabbit.adult_mass_kg < deer.adult_mass_kg);
    // The wolf can hunt both herbivores and nothing bigger than its limit.
    assert!(wolf.prey_max_mass_kg >= deer.adult_mass_kg);
    for s in reg.species() {
        let ppm: u64 = s.element_ppm().iter().map(|&p| u64::from(p)).sum();
        assert!(ppm <= 1_000_000, "{}", s.name);
        assert!(s.run_speed_m_s >= s.walk_speed_m_s, "{}", s.name);
    }
}

#[test]
fn out_of_range_values_are_rejected() {
    let m = message(parse_with("adult_mass_kg: 1.8", "adult_mass_kg: -1.0"));
    assert!(m.contains("adult_mass_kg"), "{m}");
    let m = message(parse_with(
        "assimilation_efficiency: 0.6",
        "assimilation_efficiency: 1.0",
    ));
    assert!(m.contains("assimilation_efficiency"), "{m}");
    let m = message(parse_with("birth_mass_kg: 0.05", "birth_mass_kg: 5.0"));
    assert!(m.contains("birth_mass_kg"), "{m}");
    let m = message(parse_with(
        "litter_size: 5, // [Fe94]",
        "litter_size: 0, // [Fe94]",
    ));
    assert!(m.contains("litter_size"), "{m}");
    let m = message(parse_with(
        "c_frac: 0.15, // [Ste02]",
        "c_frac: 0.99, // [Ste02]",
    ));
    assert!(m.contains("sum above 1"), "{m}");
    // A herbivore cannot hunt; a predator must.
    let m = message(parse_with(
        "prey_max_mass_kg: 80.0",
        "prey_max_mass_kg: 0.0",
    ));
    assert!(m.contains("prey_max_mass_kg"), "{m}");
    let m = message(parse_with(
        "diet: Herbivore,\n            adult_mass_kg: 1.8",
        "diet: Herbivore,\n            adult_mass_kg: 1.8,\n            prey_max_mass_kg: 5.0",
    ));
    assert!(!m.is_empty());
}

#[test]
fn duplicate_names_are_rejected() {
    let m = message(parse_with("name: \"deer\"", "name: \"rabbit\""));
    assert!(m.contains("defined twice"), "{m}");
}

#[test]
fn unknown_fields_are_rejected() {
    let m = message(parse_with(
        "litter_size: 5, // [Fe94]",
        "litter_size: 5, bogus: 1, // [Fe94]",
    ));
    assert!(m.contains("bogus"), "{m}");
    let m = message(parse_with("height_m: 0.22,", "height_m: 0.22, wings: 2,"));
    assert!(m.contains("wings"), "{m}");
}
