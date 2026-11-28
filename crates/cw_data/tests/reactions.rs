//! Reactions: the bundled data loads and balances, bad data is rejected, the burn rate curves.

#![allow(clippy::expect_used)]

use cw_data::{GasRegistry, MaterialRegistry, ReactionRegistry};
use std::path::Path;

/// The respiration rule of the bundled data (the bundled foods need one to load).
const RESPIRATION: &str = r#"Respiration((
    name: "respiration", oxidiser: "O2", carbon_to: "CO2", hydrogen_to: "H2O", residue: "ash",
    min_j_per_mol_oxidiser: 380000.0, max_j_per_mol_oxidiser: 520000.0,
))"#;

/// Loads a list of rules; the respiration rule is added unless the text has one.
fn load(text: &str) -> Result<ReactionRegistry, cw_data::ReactionError> {
    let materials = MaterialRegistry::load_bundled().expect("materials");
    let gases = GasRegistry::load_bundled().expect("gases");
    let text = if text.contains("Respiration(") {
        text.to_string()
    } else {
        format!("{},{RESPIRATION}]", text.trim_end().trim_end_matches(']'))
    };
    ReactionRegistry::parse(&text, Path::new("test.ron"), &materials, &gases)
}

const GOOD: &str = r#"[Combustion((
    name: "r", fuel: "oak_wood",
    gas_reactants: [("O2", 41.18)],
    gas_products: [("CO2", 39.82), ("H2O", 29.76), ("CO", 0.1428), ("soot", 1.249), ("N2", 0.0714)],
    solid_products: [("ash", 0.008)],
    heat_of_reaction_j_kg: 17.5e6, ignition_temperature_k: 623.0,
    oxidiser: "O2", min_oxidiser_fraction: 0.14, burn_rate_kg_m2s: 0.015,
    oxidiser_factor: [(0.14, 0.3), (0.21, 1.0)],
    temperature_factor: [(290.0, 0.15), (1200.0, 1.0)],
))]"#;

#[test]
fn bundled_reactions_load_and_balance() {
    let materials = MaterialRegistry::load_bundled().expect("materials");
    let gases = GasRegistry::load_bundled().expect("gases");
    let reactions = ReactionRegistry::load_bundled(&materials, &gases).expect("reactions");
    let oak = reactions.for_fuel("oak_wood").expect("oak");
    assert_eq!(oak.solid_products[0].0, "ash");
    assert!(reactions.for_fuel("granite").is_none());
}

#[test]
fn the_good_example_loads() {
    assert_eq!(load(GOOD).expect("good").len(), 1);
}

#[test]
fn burn_rate_follows_the_curves() {
    let r = load(GOOD).expect("good");
    let r = r.for_fuel("oak_wood").expect("oak");
    // Below the oxidiser limit nothing burns.
    assert_eq!(r.burn_rate_at(0.13, 1500.0), 0.0);
    // Reference conditions: full rate.
    assert!((r.burn_rate_at(0.21, 1200.0) - 0.015).abs() < 1e-9);
    // Half way on both curves.
    let mid = r.burn_rate_at(0.175, 745.0);
    assert!((mid - 0.015 * 0.65 * 0.575).abs() < 1e-6, "{mid}");
    // Constant beyond the ends.
    assert!((r.burn_rate_at(0.5, 5000.0) - 0.015).abs() < 1e-9);
    assert!((r.burn_rate_at(0.21, 100.0) - 0.015 * 0.15).abs() < 1e-9);
}

#[test]
fn unbalanced_or_unknown_data_is_rejected() {
    // Too little oxygen: the atoms and the mass do not balance.
    let e = load(&GOOD.replace("41.18", "30.0")).expect_err("oxygen");
    assert!(e.to_string().contains("balance"), "{e}");
    // A product that is not a species.
    let e = load(&GOOD.replace("\"CO\"", "\"NO\"")).expect_err("species");
    assert!(e.to_string().contains("not a gas species"), "{e}");
    // A fuel that has no elements.
    let e = load(&GOOD.replace("oak_wood", "granite")).expect_err("elements");
    assert!(e.to_string().contains("elements"), "{e}");
    // An oxidiser that is not consumed.
    let e = load(&GOOD.replace("oxidiser: \"O2\"", "oxidiser: \"CO2\"")).expect_err("oxidiser");
    assert!(e.to_string().contains("oxidiser"), "{e}");
    // A curve that is not increasing.
    let e = load(&GOOD.replace("[(0.14, 0.3), (0.21, 1.0)]", "[(0.21, 0.3), (0.14, 1.0)]"))
        .expect_err("curve");
    assert!(e.to_string().contains("oxidiser_factor"), "{e}");
    // A solid product that is not a material.
    let e = load(&GOOD.replace("\"ash\"", "\"dust\"")).expect_err("solid");
    assert!(e.to_string().contains("not a material"), "{e}");
    // Two reactions for one fuel.
    let two = format!(
        "{}{}",
        GOOD.trim_end_matches(']'),
        GOOD.replacen('[', ",", 1)
    );
    let e = load(&two).expect_err("duplicate");
    assert!(e.to_string().contains("same"), "{e}");
}

#[test]
fn soot_settles_by_stokes() {
    let gases = GasRegistry::load_bundled().expect("gases");
    let soot = gases.get(gases.id_of("soot").expect("soot")).expect("soot");
    let v = soot.settling_velocity_m_s().expect("aerosol");
    // 1 um, 1000 kg/m3: 3.0e-5 m/s.
    assert!((v - 3.0e-5).abs() < 0.1e-5, "{v}");
    let n2 = gases.get(gases.id_of("N2").expect("N2")).expect("N2");
    assert!(n2.settling_velocity_m_s().is_none());
}

#[test]
fn foliage_is_a_fuel_with_its_own_reaction() {
    let materials = MaterialRegistry::load_bundled().expect("materials");
    let gases = GasRegistry::load_bundled().expect("gases");
    let reactions = ReactionRegistry::load_bundled(&materials, &gases).expect("reactions");
    let foliage = reactions.for_fuel("foliage").expect("foliage burns");
    let oak = reactions.for_fuel("oak_wood").expect("oak");
    // Thin, dry fuel: it ignites at a lower temperature and loses mass faster than wood.
    assert!(foliage.ignition_temperature_k < oak.ignition_temperature_k);
    assert!(foliage.burn_rate_at(0.21, 1200.0) > oak.burn_rate_at(0.21, 1200.0));
    // What is left is ash (the mineral matter).
    assert_eq!(foliage.solid_products[0].0, "ash");
    // The material carries the data the reaction balances against: an ultimate analysis that
    // adds up to less than one (the rest is mineral matter), and a bulk density below wood.
    let m = materials
        .get(materials.id_of("foliage").expect("foliage"))
        .expect("material");
    let sum: f32 = m.elements.iter().map(|(_, f)| f).sum();
    assert!((0.9..1.0).contains(&sum), "{sum}");
    let wood = materials
        .get(materials.id_of("oak_wood").expect("oak"))
        .expect("material");
    assert!(m.density_kg_m3 < wood.density_kg_m3 * 0.5);
    assert!(m.thermal.conductivity_w_mk < wood.thermal.conductivity_w_mk);
}
