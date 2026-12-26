//! Food, the respiration rule and the recipes (M6 task D): the bundled data loads and balances,
//! bad data is rejected.

#![allow(clippy::expect_used)]

use cw_data::{
    GasRegistry, MaterialRegistry, PlayerData, ReactionRegistry, RecipeOutput, RecipesData,
    ToolsData, atomic_mass_g_mol,
};
use std::path::Path;

fn registries() -> (MaterialRegistry, GasRegistry) {
    (
        MaterialRegistry::load_bundled().expect("materials"),
        GasRegistry::load_bundled().expect("gases"),
    )
}

#[test]
fn the_bundled_foods_are_accepted_by_the_respiration_rule() {
    let (materials, gases) = registries();
    let reactions = ReactionRegistry::load_bundled(&materials, &gases).expect("reactions");
    let rule = reactions.respiration().expect("the respiration rule");
    let berries = materials
        .get(materials.id_of("berries").expect("berries"))
        .expect("berries");
    let st = reactions
        .food_stoichiometry(berries, &gases)
        .expect("accepted");
    // Per kg of fresh berries (C 6.446 %, H 10.486 %, O 82.71 %): 5.37 mol C, 104 mol H, 51.7
    // mol O; the oxygen needed is C + H/4 - O/2 = 5.53 mol.
    assert!((st.carbon_mol - 5.367).abs() < 0.01, "{st:?}");
    assert!((st.oxidiser_mol - 5.525).abs() < 0.01, "{st:?}");
    // The CO2 holds the carbon, the water the hydrogen, and the oxygen atoms balance:
    // food O + 2 O2 = 2 CO2 + H2O.
    assert_eq!(st.carbon_product_mol, st.carbon_mol);
    assert!((st.hydrogen_product_mol * 2.0 - st.hydrogen_mol).abs() < 1e-9);
    let o_in = st.oxygen_mol + 2.0 * st.oxidiser_mol;
    let o_out = 2.0 * st.carbon_product_mol + st.hydrogen_product_mol;
    assert!((o_in - o_out).abs() < 1e-9, "{o_in} against {o_out}");
    // The residue is the nitrogen and the mineral matter: 0.36 %.
    assert!((st.residue_kg - 0.0036).abs() < 1e-4, "{}", st.residue_kg);
    // Mass balance per kg: 1 kg of food and the oxygen = CO2 + H2O + residue.
    let molar = |name: &str| {
        gases
            .get(gases.id_of(name).expect("species"))
            .expect("species")
            .molar_mass_kg_mol()
    };
    let mass_in = 1.0 + st.oxidiser_mol * molar(&rule.oxidiser);
    let mass_out = st.carbon_product_mol * molar(&rule.carbon_to)
        + st.hydrogen_product_mol * molar(&rule.hydrogen_to)
        + st.residue_kg;
    assert!(
        (mass_in - mass_out).abs() / mass_in < 5e-4,
        "{mass_in} {mass_out}"
    );
    // Energy per mole of O2: a little under the 450 kJ of digestible matter (fibre).
    let per_mol = st.energy_j / st.oxidiser_mol;
    assert!((380e3..520e3).contains(&per_mol), "{per_mol}");
    // Only food is food.
    let granite = materials
        .get(materials.id_of("granite").expect("granite"))
        .expect("granite");
    assert!(reactions.food_stoichiometry(granite, &gases).is_none());
}

#[test]
fn the_body_reserve_burns_to_the_respiratory_quotient_of_the_data() {
    let (materials, gases) = registries();
    let reactions = ReactionRegistry::load_bundled(&materials, &gases).expect("reactions");
    let rule = reactions.respiration().expect("rule");
    let data = PlayerData::load_bundled().expect("player");
    let m = &data.needs.metabolism;
    let r = &data.needs.food.reserve;
    let st = rule
        .stoichiometry(&r.elements, r.energy_j_kg, &gases)
        .expect("the reserve");
    let rq = st.carbon_product_mol / st.oxidiser_mol;
    assert!(
        (rq / f64::from(m.respiratory_quotient) - 1.0).abs() < 1e-3,
        "{rq}"
    );
    let per_mol = st.energy_j / st.oxidiser_mol;
    assert!((per_mol / m.j_per_mol_o2() - 1.0).abs() < 1e-3, "{per_mol}");
    // The elements of the reserve are a whole (no mineral matter: no residue).
    assert!(st.residue_kg < 1e-3);
    assert!(atomic_mass_g_mol("C").is_some());
}

#[test]
fn a_food_needs_a_respiration_rule_and_one_it_accepts() {
    // Without the rule, a registry with food is rejected.
    let (materials, gases) = registries();
    let e = ReactionRegistry::parse("[]", Path::new("none.ron"), &materials, &gases)
        .expect_err("no rule");
    assert!(e.to_string().contains("respiration"), "{e}");
    // The rule accepts the bundled food, rejects a second rule and unknown species.
    let text = std::fs::read_to_string(cw_data::assets_dir().join("data").join("reactions.ron"))
        .expect("reactions.ron");
    assert!(ReactionRegistry::parse(&text, Path::new("ok.ron"), &materials, &gases).is_ok());
    let bad_species = text.replace("carbon_to: \"CO2\"", "carbon_to: \"N2\"");
    let e = ReactionRegistry::parse(&bad_species, Path::new("bad.ron"), &materials, &gases)
        .expect_err("N2 holds no carbon");
    assert!(e.to_string().contains("carbon"), "{e}");
    let bad_window = text.replace(
        "max_j_per_mol_oxidiser: 520000.0",
        "max_j_per_mol_oxidiser: 400000.0",
    );
    let e = ReactionRegistry::parse(&bad_window, Path::new("bad.ron"), &materials, &gases)
        .expect_err("berries are 432 kJ per mol of O2");
    assert!(e.to_string().contains("berries"), "{e}");
    let bad_residue = text.replace("residue: \"ash\"", "residue: \"oak_wood\"");
    let e = ReactionRegistry::parse(&bad_residue, Path::new("bad.ron"), &materials, &gases)
        .expect_err("the residue may not list elements");
    assert!(e.to_string().contains("elements"), "{e}");
}

#[test]
fn a_food_without_elements_or_with_no_energy_is_not_a_material() {
    let dir = std::env::temp_dir().join(format!("cw_food_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let air = std::fs::read_to_string(cw_data::materials_dir().join("air.ron")).expect("air");
    std::fs::write(dir.join("air.ron"), air).expect("write");
    let make = |extra: &str| {
        format!(
            "#![enable(implicit_some)]\n[(name: \"snack\", display_name: \"Snack\", phase: Solid, density_kg_m3: 500.0, color_srgb: (1, 2, 3), hardness_mohs: 1.0,
              thermal: (specific_heat_j_kgk: 1000.0, conductivity_w_mk: 0.1),
              strength: (compressive_pa: 1.0e6, tensile_pa: 5.0e5),
              hydraulic: (hydraulic_conductivity_m_s: 1.0e-9, porosity: 0.5),
              composition: [(\"H2O\", 1.0)], {extra})]"
        )
    };
    for (extra, what) in [
        ("food_energy_j_kg: 1.0e6", "elements"),
        (
            "food_energy_j_kg: -1.0, elements: [(\"C\", 0.5)]",
            "positive",
        ),
    ] {
        std::fs::write(dir.join("snack.ron"), make(extra)).expect("write");
        let e = MaterialRegistry::load_dir(&dir).expect_err("rejected");
        assert!(e.to_string().contains(what), "{extra}: {e}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn the_bundled_recipes_load_and_make_what_the_tools_are_made_of() {
    let (materials, _) = registries();
    let tools = ToolsData::load_bundled(&materials).expect("tools");
    let recipes = RecipesData::load_bundled(&materials, &tools).expect("recipes");
    for name in ["stone_axe", "stone_pick", "wooden_shovel", "fire_starter"] {
        let r = recipes.recipe(name).expect(name);
        let RecipeOutput::Tool(tool) = &r.output else {
            panic!("{name} makes a tool");
        };
        let def = tools.tool(tool).expect("tool");
        // The inputs are exactly the masses of the tool's parts.
        let total_mg = (f64::from(def.head_mass_kg + def.handle_mass_kg) * 1.0e6).round() as u64;
        assert_eq!(r.input_total_mg(), total_mg, "{name}");
    }
    // The axe from the spec: 1 kg of a knappable rock and 0.3 kg of wood.
    let axe = recipes.recipe("stone_axe").expect("axe");
    assert_eq!(axe.inputs.len(), 2);
    assert_eq!(axe.inputs[0].mass_kg, 1.0);
    assert_eq!(axe.inputs[1].mass_kg, 0.3);
    // Crafting runs at game time: a recipe takes its time over the day length factor.
    let factor = tools.game_time_factor;
    assert!((recipes.game_time_s(axe, factor) - axe.time_s / factor).abs() < 1e-3);
    // The fire starter lights, the others dig.
    assert_eq!(
        tools.tool("fire_starter").expect("starter").action,
        cw_data::ToolAction::Ignite
    );
    assert_eq!(
        tools.tool("stone_axe").expect("axe").action,
        cw_data::ToolAction::Dig
    );
}

#[test]
fn bad_recipes_are_rejected() {
    let (materials, _) = registries();
    let tools = ToolsData::load_bundled(&materials).expect("tools");
    let text = std::fs::read_to_string(cw_data::assets_dir().join("data").join("recipes.ron"))
        .expect("recipes.ron");
    let parse = |t: &str| RecipesData::parse(t, Path::new("r.ron"), &materials, &tools);
    assert!(parse(&text).is_ok());
    // A tool that is not in tools.ron.
    let e = parse(&text.replace("Tool(\"stone_axe\")", "Tool(\"laser\")")).expect_err("tool");
    assert!(e.to_string().contains("laser"), "{e}");
    // A mass that is not the tool's.
    let e = parse(&text.replacen("mass_kg: 1.0", "mass_kg: 1.1", 1)).expect_err("mass");
    assert!(e.to_string().contains("made of"), "{e}");
    // A role that is not the tool's.
    let e = parse(&text.replacen("Tag(\"knappable\")", "Tag(\"wood\")", 1)).expect_err("role");
    assert!(e.to_string().contains("role"), "{e}");
    // A tag that matches nothing.
    let e = parse(&text.replacen("Tag(\"wood\")", "Tag(\"unobtainium\")", 1)).expect_err("tag");
    assert!(e.to_string().contains("matches no material"), "{e}");
    // A time that is not positive.
    let e = parse(&text.replacen("time_s: 600.0", "time_s: 0.0", 1)).expect_err("time");
    assert!(e.to_string().contains("time_s"), "{e}");
    // Two recipes of one name.
    let e = parse(&text.replacen("name: \"stone_pick\"", "name: \"stone_axe\"", 1))
        .expect_err("duplicate");
    assert!(e.to_string().contains("twice"), "{e}");
}

/// The bundled materials with `from` replaced by `to` in the file of the resources.
fn with_resources(
    name: &str,
    from: &str,
    to: &str,
) -> Result<MaterialRegistry, cw_data::DataError> {
    let bundled = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/data/materials");
    let dir = std::env::temp_dir().join(format!("cw_roast_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    for file in std::fs::read_dir(&bundled).expect("materials") {
        let path = file.expect("entry").path();
        let mut text = std::fs::read_to_string(&path).expect("text");
        if path.ends_with("resources.ron") {
            assert!(text.contains(from), "{from}");
            text = text.replacen(from, to, 1);
        }
        std::fs::write(dir.join(path.file_name().expect("name")), text).expect("write");
    }
    let loaded = MaterialRegistry::load_dir(&dir);
    std::fs::remove_dir_all(&dir).ok();
    loaded
}

#[test]
fn roasting_makes_a_known_food_of_more_energy_and_no_new_matter() {
    let materials = registries().0;
    let mut roasts = 0;
    for (_, raw) in materials.iter() {
        let Some(r) = &raw.roasts_to else { continue };
        let into = materials.id_of(&r.into).and_then(|id| materials.get(id));
        let into = into.expect("the product");
        let of = |m: &cw_data::Material| m.food_energy_j_kg.expect("food");
        assert!(of(into) * r.mass_yield > of(raw), "{}", raw.name);
        assert!(into.served_k.is_some_and(|t| t > 310.0));
        roasts += 1;
    }
    assert!(roasts > 0);
    let rule = "roasts_to: (into: \"roasted_berries\", mass_yield: 0.65)";
    for (name, bad) in [
        (
            "unknown",
            "roasts_to: (into: \"no_such_food\", mass_yield: 0.65)",
        ),
        ("rock", "roasts_to: (into: \"iron_ore\", mass_yield: 0.65)"),
        (
            "little",
            "roasts_to: (into: \"roasted_berries\", mass_yield: 0.3)",
        ),
        (
            "matter",
            "roasts_to: (into: \"roasted_berries\", mass_yield: 0.95)",
        ),
    ] {
        let error = with_resources(name, rule, bad).expect_err(name).to_string();
        assert!(error.contains("berries"), "{name}: {error}");
    }
}
