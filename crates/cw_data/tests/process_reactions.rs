//! Process reactions (M8): the bundled rules load and balance, bad ones are rejected, the
//! conditions and the energy of a batch.

#![allow(clippy::expect_used)]

use cw_data::{GasRegistry, MaterialRegistry, ReactionError, ReactionRegistry};
use std::path::Path;

/// The respiration rule of the bundled data (the bundled foods need one to load).
const RESPIRATION: &str = r#"Respiration((
    name: "respiration", oxidiser: "O2", carbon_to: "CO2", hydrogen_to: "H2O", residue: "ash",
    min_j_per_mol_oxidiser: 380000.0, max_j_per_mol_oxidiser: 520000.0,
))"#;

fn load(rules: &str) -> Result<ReactionRegistry, ReactionError> {
    let materials = MaterialRegistry::load_bundled().expect("materials");
    let gases = GasRegistry::load_bundled().expect("gases");
    let text = format!("#![enable(implicit_some)]\n[{rules},{RESPIRATION}]");
    ReactionRegistry::parse(&text, Path::new("test.ron"), &materials, &gases)
}

const CALCINATION: &str = r#"Process((
    name: "calc", solid_reactants: [("limestone", 1.0)], gas_reactants: [],
    solid_products: [("quicklime", 0.5717)], gas_products: [("CO2", 9.7327)],
    min_temp_k: 1100.0, max_temp_k: 1700.0, min_pressure_pa: 1000.0, max_o2_fraction: 0.5,
    power_w: 0.0, enthalpy_j: 1.7e6, rate_per_s: 0.02,
))"#;

fn invalid_message(rules: &str) -> String {
    match load(rules) {
        Err(ReactionError::Invalid { message, .. }) => message,
        other => panic!("expected a validation error, got {other:?}"),
    }
}

#[test]
fn the_bundled_process_reactions_load_and_balance() {
    let materials = MaterialRegistry::load_bundled().expect("materials");
    let gases = GasRegistry::load_bundled().expect("gases");
    let reactions = ReactionRegistry::load_bundled(&materials, &gases).expect("reactions");
    for name in [
        "wood_pyrolysis",
        "limestone_calcination",
        "hematite_smelting",
        "copper_smelting",
        "water_electrolysis",
    ] {
        assert!(reactions.process(name).is_some(), "missing {name}");
    }
    assert!(reactions.processes().len() >= 4);
    // The combustion of charcoal is a fuel reaction like the others.
    assert!(reactions.for_fuel("charcoal").is_some());
    assert!(reactions.for_fuel("oak_wood").is_some());
}

#[test]
fn pyrolysis_needs_heat_and_no_air() {
    let materials = MaterialRegistry::load_bundled().expect("materials");
    let gases = GasRegistry::load_bundled().expect("gases");
    let reactions = ReactionRegistry::load_bundled(&materials, &gases).expect("reactions");
    let p = reactions.process("wood_pyrolysis").expect("pyrolysis");
    assert!(p.conditions_hold(650.0, 101_325.0, 0.0));
    assert!(!p.conditions_hold(500.0, 101_325.0, 0.0), "too cold");
    assert!(
        !p.conditions_hold(650.0, 101_325.0, 0.21),
        "air in the kiln"
    );
    assert!(!p.conditions_hold(1500.0, 101_325.0, 0.0), "gasified");
    assert_eq!(p.solid_products[0].0, "charcoal");
}

#[test]
fn the_electrolysis_work_exceeds_its_enthalpy_and_warms_the_chamber() {
    let materials = MaterialRegistry::load_bundled().expect("materials");
    let gases = GasRegistry::load_bundled().expect("gases");
    let reactions = ReactionRegistry::load_bundled(&materials, &gases).expect("reactions");
    let p = reactions
        .process("water_electrolysis")
        .expect("electrolysis");
    assert!(p.power_w > 0.0);
    assert!(p.work_per_batch_j() > f64::from(p.enthalpy_j));
    assert!(p.net_heat_j() < 0.0);
    // A thermal process takes its enthalpy from the chamber.
    let k = reactions.process("limestone_calcination").expect("lime");
    assert_eq!(k.work_per_batch_j(), 0.0);
    assert!(k.net_heat_j() > 0.0);
}

#[test]
fn every_bundled_process_balances_to_the_whole_element() {
    // Independent of the loader's tolerance: sum the atoms of carbon through each rule.
    let materials = MaterialRegistry::load_bundled().expect("materials");
    let gases = GasRegistry::load_bundled().expect("gases");
    let reactions = ReactionRegistry::load_bundled(&materials, &gases).expect("reactions");
    let carbon = |solids: &[(String, f32)], gas: &[(String, f32)]| -> f64 {
        let s: f64 = solids
            .iter()
            .map(|(n, kg)| {
                let m = materials.get(materials.id_of(n).expect(n)).expect(n);
                let f: f64 = m
                    .elements
                    .iter()
                    .filter(|(e, _)| e == "C")
                    .map(|(_, f)| f64::from(*f))
                    .sum();
                f64::from(*kg) * f / 0.012_011
            })
            .sum();
        let g: f64 = gas
            .iter()
            .map(|(n, mol)| {
                let g = gases.get(gases.id_of(n).expect(n)).expect(n);
                f64::from(*mol) * f64::from(g.element_count("C"))
            })
            .sum();
        s + g
    };
    for p in reactions.processes() {
        let a = carbon(&p.solid_reactants, &p.gas_reactants);
        let b = carbon(&p.solid_products, &p.gas_products);
        assert!(
            (a - b).abs() <= 0.02 * a.max(b),
            "{}: {a} mol of C in, {b} out",
            p.name
        );
    }
}

#[test]
fn the_good_example_loads() {
    let r = load(CALCINATION).expect("good");
    assert_eq!(r.processes().len(), 1);
    assert!(
        r.process("calc")
            .expect("calc")
            .conditions_hold(1200.0, 2000.0, 0.2)
    );
}

#[test]
fn an_unbalanced_rule_is_rejected() {
    // Less CO2 than the carbon of the stone: the element balance of C fails.
    let bad = CALCINATION.replace("9.7327", "7.0");
    assert!(invalid_message(&bad).contains("balance"));
    // Mass fails first when the quicklime is far too light too.
    let bad = CALCINATION.replace("0.5717", "0.9");
    assert!(invalid_message(&bad).contains("balance"));
}

#[test]
fn unknown_names_and_bad_numbers_are_rejected() {
    let m = invalid_message(&CALCINATION.replace("quicklime", "unobtainium"));
    assert!(m.contains("not a material"), "{m}");
    let m = invalid_message(&CALCINATION.replace("\"CO2\"", "\"XeF\""));
    assert!(m.contains("not a gas"), "{m}");
    let m = invalid_message(&CALCINATION.replace("max_temp_k: 1700.0", "max_temp_k: 1000.0"));
    assert!(m.contains("max_temp_k"), "{m}");
    let m = invalid_message(&CALCINATION.replace("rate_per_s: 0.02", "rate_per_s: 0.0"));
    assert!(m.contains("rate_per_s"), "{m}");
    let m = invalid_message(&CALCINATION.replace("power_w: 0.0", "power_w: -1.0"));
    assert!(m.contains("power_w"), "{m}");
    let m = invalid_message(&CALCINATION.replace("max_o2_fraction: 0.5", "max_o2_fraction: 1.5"));
    assert!(m.contains("max_o2_fraction"), "{m}");
    // A solid without an element analysis cannot be balanced.
    let m = invalid_message(&CALCINATION.replace("\"limestone\"", "\"granite\""));
    assert!(m.contains("elements"), "{m}");
}

#[test]
fn unknown_fields_and_duplicate_names_are_rejected() {
    let with_extra = CALCINATION.replace("rate_per_s: 0.02,", "rate_per_s: 0.02, extra: 1,");
    assert!(matches!(load(&with_extra), Err(ReactionError::Data(_))));
    let twice = format!("{CALCINATION},{CALCINATION}");
    assert!(invalid_message(&twice).contains("same name"));
}
