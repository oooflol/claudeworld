//! Reactions: what a material does when it burns or is eaten (`assets/data/reactions.ron`).
//!
//! The file is a list of rules. A [`Rule::Combustion`] is a reaction of one fuel material (below);
//! a [`Rule::Respiration`] is the one general rule of how a body burns food (see
//! [`Respiration`]); a [`Rule::Process`] is an industrial reaction between solids and gases that
//! a machine chamber runs when its conditions hold (see [`ProcessReaction`], M8).
//!
//! A combustion reaction is data. It names a fuel material, the gas species it consumes and releases per
//! kilogram of fuel, the solid it leaves, the heat it releases, the temperature at which it
//! starts, the lowest oxidiser fraction that sustains it and how fast it burns. The systems that
//! run reactions read these fields and never name a material or a species.

use crate::error::DataError;
use crate::gas::{GasRegistry, atomic_mass_g_mol};
use crate::registry::MaterialRegistry;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Largest relative difference of the mass balance of a reaction (all masses in, all masses
/// out).
const MASS_TOLERANCE: f64 = 0.01;
/// Largest relative difference of the atoms of one element in and out.
const ELEMENT_TOLERANCE: f64 = 0.015;

/// A reaction as authored in RON. All amounts are per kilogram of fuel.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reaction {
    /// Stable key.
    pub name: String,
    /// The material that burns (by name). It needs `elements`.
    pub fuel: String,
    /// Gas species consumed, in mol per kg of fuel.
    pub gas_reactants: Vec<(String, f32)>,
    /// Gas species released, in mol per kg of fuel.
    pub gas_products: Vec<(String, f32)>,
    /// Solids left, in kg per kg of fuel (materials by name). A voxel that is used up turns into
    /// the first of them.
    pub solid_products: Vec<(String, f32)>,
    /// Heat released in J per kg of fuel burnt (the net heat of combustion at the reference
    /// state: water as vapour).
    pub heat_of_reaction_j_kg: f32,
    /// Temperature of the gas against a face of the fuel at which it ignites, in K.
    pub ignition_temperature_k: f32,
    /// The gas reactant whose mole fraction in the cell limits the burning.
    pub oxidiser: String,
    /// Mole fraction of the oxidiser below which the fuel does not burn.
    pub min_oxidiser_fraction: f32,
    /// Burn rate per exposed face area in kg/(m2 s) at the reference conditions (the oxidiser
    /// factor and the temperature factor are both 1).
    pub burn_rate_kg_m2s: f32,
    /// Factor of the burn rate against the mole fraction of the oxidiser in the gas at the face
    /// (piecewise linear, constant beyond the ends).
    pub oxidiser_factor: Vec<(f32, f32)>,
    /// Factor of the burn rate against the temperature of the gas at the face in K (piecewise
    /// linear, constant beyond the ends): the heat feedback of the flame.
    pub temperature_factor: Vec<(f32, f32)>,
}

/// One rule of `reactions.ron`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Rule {
    /// A material that burns in a gas: the fire's reaction.
    Combustion(Reaction),
    /// How a body burns the food in its gut: the general respiration rule.
    Respiration(Respiration),
    /// A reaction between solids and gases under conditions of temperature, pressure and power
    /// (pyrolysis, calcination, smelting, electrolysis): what the machines of M8 run.
    Process(ProcessReaction),
}

/// Largest relative difference of the mass balance of a [`ProcessReaction`] (looser than a
/// combustion: the solids are analysed to three or four digits).
const PROCESS_MASS_TOLERANCE: f64 = 0.02;
/// Largest relative difference of the atoms of one element in and out of a [`ProcessReaction`].
const PROCESS_ELEMENT_TOLERANCE: f64 = 0.02;
/// Largest enthalpy of a batch accepted, in J (a unit mistake guard).
const MAX_ENTHALPY_J: f32 = 1.0e9;

/// A general industrial reaction: it consumes solids (materials, in kg) and gases (in mol),
/// makes solids and gases, and absorbs or releases heat, per **batch**. A machine chamber
/// (see `machine.rs`) provides the conditions (temperature, pressure, power); the reaction
/// engine runs every rule whose conditions hold, at up to `rate_per_s` batches per second.
///
/// The rule balances in mass (2 %) and in every element (2 %): the elements of the solids come
/// from the `elements` of their materials (all solids of a process need them), those of the
/// gases from their formulas. The simulation rounds the amounts to whole micromoles and derives
/// the element inventory from them.
///
/// Energy: `enthalpy_j` is the heat the batch takes from the chamber at the reference state
/// (positive: endothermic, negative: exothermic). The electrical or mechanical work that a batch
/// consumes is `power_w / rate_per_s` joules; it goes into the chemistry first, so the heat taken
/// from the chamber is `enthalpy_j - power_w / rate_per_s` (negative when the machine is
/// inefficient: its waste heat warms the chamber).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProcessReaction {
    /// Stable key.
    pub name: String,
    /// Materials consumed, in kg per batch.
    pub solid_reactants: Vec<(String, f32)>,
    /// Gas species consumed, in mol per batch.
    pub gas_reactants: Vec<(String, f32)>,
    /// Materials made, in kg per batch.
    pub solid_products: Vec<(String, f32)>,
    /// Gas species made, in mol per batch.
    pub gas_products: Vec<(String, f32)>,
    /// Lowest chamber temperature at which the reaction runs, in K.
    pub min_temp_k: f32,
    /// Highest chamber temperature at which it runs, in K (`None`: no limit).
    pub max_temp_k: Option<f32>,
    /// Lowest chamber pressure at which it runs, in Pa (`None`: no limit).
    pub min_pressure_pa: Option<f32>,
    /// Highest mole fraction of the gas species `O2` at which it runs (`None`: no limit); the
    /// air must be shut out of pyrolysis.
    pub max_o2_fraction: Option<f32>,
    /// Electrical or mechanical power drawn at the full rate, in W (0 for a purely thermal
    /// reaction).
    pub power_w: f32,
    /// Heat taken from the chamber per batch before the work is counted, in J (positive:
    /// endothermic).
    pub enthalpy_j: f32,
    /// Most batches per second, at the reference conditions.
    pub rate_per_s: f32,
}

impl ProcessReaction {
    /// Electrical or mechanical work consumed by one batch, in J.
    pub fn work_per_batch_j(&self) -> f64 {
        f64::from(self.power_w) / f64::from(self.rate_per_s)
    }

    /// Heat one batch takes from the chamber in J, the work of the machine counted (negative:
    /// the batch warms the chamber).
    pub fn net_heat_j(&self) -> f64 {
        f64::from(self.enthalpy_j) - self.work_per_batch_j()
    }

    /// Whether the conditions of a chamber allow the reaction: its temperature in K, pressure in
    /// Pa and the mole fraction of the species `O2` in its gas.
    pub fn conditions_hold(&self, temperature_k: f32, pressure_pa: f32, o2_fraction: f32) -> bool {
        temperature_k >= self.min_temp_k
            && self.max_temp_k.is_none_or(|t| temperature_k <= t)
            && self.min_pressure_pa.is_none_or(|p| pressure_pa >= p)
            && self.max_o2_fraction.is_none_or(|x| o2_fraction <= x)
    }

    fn validate(&self, materials: &MaterialRegistry, gases: &GasRegistry) -> Result<(), String> {
        let positive = |v: f32| v.is_finite() && v > 0.0;
        if self.name.is_empty() {
            return Err("empty name".into());
        }
        if self.solid_reactants.is_empty() && self.gas_reactants.is_empty() {
            return Err("needs a reactant".into());
        }
        if self.solid_products.is_empty() && self.gas_products.is_empty() {
            return Err("needs a product".into());
        }
        for (name, amount) in self.solid_reactants.iter().chain(&self.solid_products) {
            let m = materials
                .id_of(name)
                .and_then(|id| materials.get(id))
                .ok_or_else(|| format!("`{name}` is not a material"))?;
            if !positive(*amount) {
                return Err(format!("mass of `{name}` must be positive"));
            }
            if m.elements.is_empty() {
                return Err(format!("solid `{name}` has no `elements` to balance"));
            }
        }
        for (name, amount) in self.gas_reactants.iter().chain(&self.gas_products) {
            if gases.id_of(name).is_none() {
                return Err(format!("`{name}` is not a gas species"));
            }
            if !positive(*amount) {
                return Err(format!("amount of `{name}` must be positive"));
            }
        }
        if !positive(self.min_temp_k) {
            return Err("min_temp_k must be positive".into());
        }
        if let Some(t) = self.max_temp_k
            && !(t.is_finite() && t > self.min_temp_k)
        {
            return Err("max_temp_k must exceed min_temp_k".into());
        }
        if let Some(p) = self.min_pressure_pa
            && !positive(p)
        {
            return Err("min_pressure_pa must be positive".into());
        }
        if let Some(x) = self.max_o2_fraction {
            if !(0.0..=1.0).contains(&x) {
                return Err("max_o2_fraction must be in [0, 1]".into());
            }
            if gases.id_of("O2").is_none() {
                return Err("max_o2_fraction needs the gas species `O2`".into());
            }
        }
        if !(self.power_w.is_finite() && self.power_w >= 0.0) {
            return Err("power_w must be zero or positive".into());
        }
        if !(self.enthalpy_j.is_finite() && self.enthalpy_j.abs() <= MAX_ENTHALPY_J) {
            return Err(format!(
                "enthalpy_j must be finite and within {MAX_ENTHALPY_J} J"
            ));
        }
        if !positive(self.rate_per_s) {
            return Err("rate_per_s must be positive".into());
        }
        self.check_balance(materials, gases)
    }

    /// Mass and element balance per batch.
    fn check_balance(
        &self,
        materials: &MaterialRegistry,
        gases: &GasRegistry,
    ) -> Result<(), String> {
        let gas_mass = |list: &[(String, f32)]| -> f64 {
            list.iter()
                .filter_map(|(n, mol)| {
                    let g = gases.get(gases.id_of(n)?)?;
                    Some(f64::from(*mol) * g.molar_mass_kg_mol())
                })
                .sum()
        };
        let solid_mass = |list: &[(String, f32)]| -> f64 {
            list.iter().map(|(_, kg)| f64::from(*kg)).sum::<f64>()
        };
        let mass_in = solid_mass(&self.solid_reactants) + gas_mass(&self.gas_reactants);
        let mass_out = solid_mass(&self.solid_products) + gas_mass(&self.gas_products);
        if ((mass_in - mass_out) / mass_in.max(mass_out)).abs() > PROCESS_MASS_TOLERANCE {
            return Err(format!(
                "mass balance: {mass_in:.5} kg in, {mass_out:.5} kg out per batch"
            ));
        }
        // Atoms of `element` in a list of solids and gases, in mol.
        let atoms = |solids: &[(String, f32)], gas: &[(String, f32)], element: &str| -> f64 {
            let in_solids: f64 = solids
                .iter()
                .filter_map(|(n, kg)| {
                    let m = materials.get(materials.id_of(n)?)?;
                    let fraction: f64 = m
                        .elements
                        .iter()
                        .filter(|(e, _)| e == element)
                        .map(|(_, f)| f64::from(*f))
                        .sum();
                    Some(f64::from(*kg) * fraction / element_kg_mol(element)?)
                })
                .sum();
            let in_gas: f64 = gas
                .iter()
                .filter_map(|(n, mol)| {
                    let g = gases.get(gases.id_of(n)?)?;
                    Some(f64::from(*mol) * f64::from(g.element_count(element)))
                })
                .sum();
            in_solids + in_gas
        };
        let mut elements: Vec<&str> = Vec::new();
        for (n, _) in self.solid_reactants.iter().chain(&self.solid_products) {
            if let Some(m) = materials.id_of(n).and_then(|id| materials.get(id)) {
                elements.extend(m.elements.iter().map(|(e, _)| e.as_str()));
            }
        }
        for (n, _) in self.gas_reactants.iter().chain(&self.gas_products) {
            if let Some(g) = gases.id_of(n).and_then(|id| gases.get(id)) {
                elements.extend(g.formula.iter().map(|(e, _)| e.as_str()));
            }
        }
        elements.sort_unstable();
        elements.dedup();
        for element in elements {
            if element_kg_mol(element).is_none() {
                return Err(format!("unknown element `{element}`"));
            }
            let atoms_in = atoms(&self.solid_reactants, &self.gas_reactants, element);
            let atoms_out = atoms(&self.solid_products, &self.gas_products, element);
            let scale = atoms_in.max(atoms_out);
            if scale > 0.0 && ((atoms_in - atoms_out) / scale).abs() > PROCESS_ELEMENT_TOLERANCE {
                return Err(format!(
                    "element balance of {element}: {atoms_in:.4} mol in, {atoms_out:.4} mol out per batch"
                ));
            }
        }
        Ok(())
    }
}

/// The respiration rule: a body burns the carbon, hydrogen and oxygen of what it has eaten with
/// the oxidiser it breathes, as a general rule like combustion, not one reaction per food.
///
/// Per kilogram of food, from the food's `elements` (an ultimate analysis, water included):
/// - the carbon becomes `carbon_to` (one carbon atom per atom the species holds), the hydrogen
///   becomes `hydrogen_to`;
/// - the oxidiser needed is whatever balances the oxygen atoms: the oxygen of the two products
///   less the oxygen the food holds already (so a sugar needs one O2 per CO2 and a fat much
///   more, and the water a berry holds comes out as water);
/// - everything the rule does not take (nitrogen and the other elements, and the mineral matter
///   the analysis leaves out) is the **residue**: it is not burnt, and leaves the body as mass of
///   the `residue` material;
/// - the heat is the food's own `food_energy_j_kg`, which must agree with the oxygen the burning
///   takes: about 450 kJ per mole of O2 for organic matter (the oxycaloric equivalent of 4.7 to
///   5.05 kcal per litre of O2 for fat to carbohydrate, Weir 1949; Thornton's rule), less for
///   food that holds fibre the body does not digest.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Respiration {
    /// Stable key.
    pub name: String,
    /// The gas species consumed (it holds oxygen only).
    pub oxidiser: String,
    /// The gas species the carbon becomes (it holds carbon and oxygen only).
    pub carbon_to: String,
    /// The gas species the hydrogen becomes (it holds hydrogen and oxygen only).
    pub hydrogen_to: String,
    /// The material that the residue is returned as (by name; it carries no `elements`).
    pub residue: String,
    /// Lowest energy per mole of oxidiser that a food may claim, in J/mol.
    pub min_j_per_mol_oxidiser: f32,
    /// Highest energy per mole of oxidiser, in J/mol (the most the elements can give).
    pub max_j_per_mol_oxidiser: f32,
}

/// What burning one kilogram of a material takes and gives under a [`Respiration`] rule. Every
/// amount is per kg of the material; the products are derived from the elements, so the element
/// books close by construction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stoichiometry {
    /// Oxidiser consumed, in mol.
    pub oxidiser_mol: f64,
    /// The carbon product released, in mol.
    pub carbon_product_mol: f64,
    /// The hydrogen product released, in mol.
    pub hydrogen_product_mol: f64,
    /// Mass not taken by the rule (nitrogen, minerals), in kg.
    pub residue_kg: f64,
    /// Carbon in the material, in mol.
    pub carbon_mol: f64,
    /// Hydrogen in the material, in mol.
    pub hydrogen_mol: f64,
    /// Oxygen in the material, in mol (atoms).
    pub oxygen_mol: f64,
    /// Heat released, in J.
    pub energy_j: f64,
}

/// Mass of an element in kg/mol.
fn element_kg_mol(element: &str) -> Option<f64> {
    atomic_mass_g_mol(element).map(|g| g * 1.0e-3)
}

impl Respiration {
    fn species<'a>(
        &self,
        name: &str,
        gases: &'a GasRegistry,
    ) -> Result<&'a crate::gas::Gas, String> {
        gases
            .id_of(name)
            .and_then(|id| gases.get(id))
            .ok_or_else(|| format!("`{name}` is not a gas species"))
    }

    /// Atoms of `element` and of the other elements in one molecule of the species.
    fn counts(g: &crate::gas::Gas, element: &str) -> (f64, f64) {
        let this = f64::from(g.element_count(element));
        let all: f64 = g.formula.iter().map(|(_, n)| f64::from(*n)).sum();
        (this, all - this)
    }

    fn validate(&self, materials: &MaterialRegistry, gases: &GasRegistry) -> Result<(), String> {
        if self.name.is_empty() {
            return Err("empty name".into());
        }
        let (o2, c, h) = (
            self.species(&self.oxidiser, gases)?,
            self.species(&self.carbon_to, gases)?,
            self.species(&self.hydrogen_to, gases)?,
        );
        let ok = Self::counts(o2, "O").0 > 0.0
            && Self::counts(o2, "O").1 == 0.0
            && Self::counts(c, "C").0 > 0.0
            && Self::counts(c, "O").0 > 0.0
            && Self::counts(c, "C").1 == Self::counts(c, "O").0
            && Self::counts(h, "H").0 > 0.0
            && Self::counts(h, "O").0 > 0.0
            && Self::counts(h, "H").1 == Self::counts(h, "O").0;
        if !ok {
            return Err(
                "oxidiser must hold only oxygen, carbon_to only carbon and oxygen, hydrogen_to only hydrogen and oxygen"
                    .into(),
            );
        }
        if !(self.min_j_per_mol_oxidiser.is_finite()
            && self.min_j_per_mol_oxidiser > 0.0
            && self.max_j_per_mol_oxidiser > self.min_j_per_mol_oxidiser)
        {
            return Err("energy window per mol of oxidiser must be positive and increasing".into());
        }
        let residue = materials
            .id_of(&self.residue)
            .and_then(|id| materials.get(id))
            .ok_or_else(|| format!("residue `{}` is not a material", self.residue))?;
        if !residue.elements.is_empty() {
            return Err(format!(
                "residue `{}` lists elements (it would hold atoms the books count)",
                self.residue
            ));
        }
        Ok(())
    }

    /// What burning a kilogram of a material of this ultimate analysis and food energy takes and
    /// gives, or why the rule does not accept it. The elements must be known, the carbon, the
    /// hydrogen and the oxygen of a food must be most of its mass (at least 90 %), the oxidiser
    /// it needs must be positive, and its energy per mole of oxidiser must lie in the window of
    /// the rule.
    pub fn stoichiometry(
        &self,
        elements: &[(String, f32)],
        energy_j_kg: f32,
        gases: &GasRegistry,
    ) -> Result<Stoichiometry, String> {
        let (o2, c, h) = (
            self.species(&self.oxidiser, gases)?,
            self.species(&self.carbon_to, gases)?,
            self.species(&self.hydrogen_to, gases)?,
        );
        let mut mol = [0.0_f64; 3];
        let mut taken = 0.0_f64;
        for (e, f) in elements {
            let kg_mol = element_kg_mol(e).ok_or_else(|| format!("unknown element `{e}`"))?;
            let i = match e.as_str() {
                "C" => 0,
                "H" => 1,
                "O" => 2,
                _ => continue,
            };
            mol[i] += f64::from(*f) / kg_mol;
            taken += f64::from(*f);
        }
        let [carbon_mol, hydrogen_mol, oxygen_mol] = mol;
        if taken < 0.9 {
            return Err(format!(
                "carbon, hydrogen and oxygen are {:.0} % of the mass, at least 90 % is needed",
                taken * 100.0
            ));
        }
        if carbon_mol <= 0.0 || hydrogen_mol <= 0.0 {
            return Err("needs carbon and hydrogen".into());
        }
        let carbon_product_mol = carbon_mol / Self::counts(c, "C").0;
        let hydrogen_product_mol = hydrogen_mol / Self::counts(h, "H").0;
        let o_atoms = carbon_product_mol * Self::counts(c, "O").0
            + hydrogen_product_mol * Self::counts(h, "O").0
            - oxygen_mol;
        let oxidiser_mol = o_atoms / Self::counts(o2, "O").0;
        if oxidiser_mol <= 0.0 {
            return Err("burning it needs no oxidiser (it is already oxidised)".into());
        }
        let per_mol = f64::from(energy_j_kg) / oxidiser_mol;
        if per_mol < f64::from(self.min_j_per_mol_oxidiser)
            || per_mol > f64::from(self.max_j_per_mol_oxidiser)
        {
            return Err(format!(
                "food_energy_j_kg {energy_j_kg} is {:.0} kJ per mol of {}, the rule accepts {:.0} to {:.0} kJ",
                per_mol / 1.0e3,
                self.oxidiser,
                self.min_j_per_mol_oxidiser / 1.0e3,
                self.max_j_per_mol_oxidiser / 1.0e3
            ));
        }
        Ok(Stoichiometry {
            oxidiser_mol,
            carbon_product_mol,
            hydrogen_product_mol,
            residue_kg: (1.0 - taken).max(0.0),
            carbon_mol,
            hydrogen_mol,
            oxygen_mol,
            energy_j: f64::from(energy_j_kg),
        })
    }
}

/// Value of a piecewise linear curve (points in increasing `x`, constant beyond the ends).
fn curve_at(points: &[(f32, f32)], x: f32) -> f32 {
    let Some(&(x0, y0)) = points.first() else {
        return 0.0;
    };
    if x <= x0 {
        return y0;
    }
    for w in points.windows(2) {
        let ((xa, ya), (xb, yb)) = (w[0], w[1]);
        if x <= xb {
            return ya + (yb - ya) * (x - xa) / (xb - xa);
        }
    }
    points.last().map_or(0.0, |p| p.1)
}

impl Reaction {
    /// Burn rate per exposed face area in kg/(m2 s) for an oxidiser mole fraction and a gas
    /// temperature; 0 below the minimum oxidiser fraction or the ignition temperature of the
    /// curve's start.
    pub fn burn_rate_at(&self, oxidiser_fraction: f32, temperature_k: f32) -> f32 {
        if oxidiser_fraction < self.min_oxidiser_fraction {
            return 0.0;
        }
        self.burn_rate_kg_m2s
            * curve_at(&self.oxidiser_factor, oxidiser_fraction)
            * curve_at(&self.temperature_factor, temperature_k)
    }

    fn validate(&self, materials: &MaterialRegistry, gases: &GasRegistry) -> Result<(), String> {
        let positive = |v: f32| v.is_finite() && v > 0.0;
        if self.name.is_empty() {
            return Err("empty name".into());
        }
        let fuel = materials
            .id_of(&self.fuel)
            .and_then(|id| materials.get(id))
            .ok_or_else(|| format!("fuel `{}` is not a material", self.fuel))?;
        if fuel.elements.is_empty() {
            return Err(format!("fuel `{}` has no `elements`", self.fuel));
        }
        if self.gas_reactants.is_empty() || self.gas_products.is_empty() {
            return Err("needs gas reactants and gas products".into());
        }
        if self.solid_products.is_empty() {
            return Err("needs a solid product (the voxel that is used up turns into it)".into());
        }
        for (name, amount) in self.gas_reactants.iter().chain(&self.gas_products) {
            if gases.id_of(name).is_none() {
                return Err(format!("`{name}` is not a gas species"));
            }
            if !positive(*amount) {
                return Err(format!("amount of `{name}` must be positive"));
            }
        }
        for (name, kg) in &self.solid_products {
            if materials.id_of(name).is_none() {
                return Err(format!("solid product `{name}` is not a material"));
            }
            if !positive(*kg) {
                return Err(format!("mass of `{name}` must be positive"));
            }
        }
        if !self.gas_reactants.iter().any(|(n, _)| *n == self.oxidiser) {
            return Err(format!(
                "oxidiser `{}` is not among the gas reactants",
                self.oxidiser
            ));
        }
        if !(positive(self.heat_of_reaction_j_kg)
            && positive(self.ignition_temperature_k)
            && positive(self.burn_rate_kg_m2s))
        {
            return Err(
                "heat_of_reaction_j_kg, ignition_temperature_k and burn_rate_kg_m2s must be positive"
                    .into(),
            );
        }
        if !(0.0..1.0).contains(&self.min_oxidiser_fraction) {
            return Err("min_oxidiser_fraction must be in [0, 1)".into());
        }
        for (label, curve) in [
            ("oxidiser_factor", &self.oxidiser_factor),
            ("temperature_factor", &self.temperature_factor),
        ] {
            let increasing = curve.windows(2).all(|w| w[0].0 < w[1].0);
            let factors = curve
                .iter()
                .all(|p| p.0.is_finite() && (0.0..=1.0).contains(&p.1));
            if curve.is_empty() || !increasing || !factors {
                return Err(format!(
                    "{label} needs points in increasing x with factors in [0, 1]"
                ));
            }
        }
        self.check_balance(fuel, materials, gases)
    }

    /// Mass and element balance per kg of fuel.
    fn check_balance(
        &self,
        fuel: &crate::Material,
        materials: &MaterialRegistry,
        gases: &GasRegistry,
    ) -> Result<(), String> {
        let species_mass = |list: &[(String, f32)]| -> f64 {
            list.iter()
                .filter_map(|(n, mol)| {
                    let g = gases.get(gases.id_of(n)?)?;
                    Some(f64::from(*mol) * g.molar_mass_kg_mol())
                })
                .sum()
        };
        let mass_in = 1.0 + species_mass(&self.gas_reactants);
        let mass_out = species_mass(&self.gas_products)
            + self
                .solid_products
                .iter()
                .map(|(_, kg)| f64::from(*kg))
                .sum::<f64>();
        if ((mass_in - mass_out) / mass_in).abs() > MASS_TOLERANCE {
            return Err(format!(
                "mass balance: {mass_in:.4} kg in, {mass_out:.4} kg out per kg of fuel"
            ));
        }
        // The solids must be what the fuel does not account for in its elements.
        let mut elements: Vec<&str> = fuel.elements.iter().map(|(e, _)| e.as_str()).collect();
        for (n, _) in self.gas_reactants.iter().chain(&self.gas_products) {
            if let Some(g) = gases.id_of(n).and_then(|id| gases.get(id)) {
                elements.extend(g.formula.iter().map(|(e, _)| e.as_str()));
            }
        }
        elements.sort_unstable();
        elements.dedup();
        for element in elements {
            let fuel_mol = fuel
                .elements
                .iter()
                .filter(|(e, _)| e == element)
                .map(|(_, f)| f64::from(*f))
                .sum::<f64>()
                / (atomic_mass_g_mol(element).unwrap_or(f64::INFINITY) * 1.0e-3);
            let atoms = |list: &[(String, f32)]| -> f64 {
                list.iter()
                    .filter_map(|(n, mol)| {
                        let g = gases.get(gases.id_of(n)?)?;
                        Some(f64::from(*mol) * f64::from(g.element_count(element)))
                    })
                    .sum()
            };
            let atoms_in = fuel_mol + atoms(&self.gas_reactants);
            let atoms_out = atoms(&self.gas_products);
            let scale = atoms_in.max(atoms_out);
            if scale > 0.0 && ((atoms_in - atoms_out) / scale).abs() > ELEMENT_TOLERANCE {
                return Err(format!(
                    "element balance of {element}: {atoms_in:.4} mol in, {atoms_out:.4} mol out per kg of fuel"
                ));
            }
        }
        // A solid product that lists elements would hold atoms the element ledger counts; the
        // ledger of the gases would lose them.
        for (name, _) in &self.solid_products {
            let counted = materials
                .id_of(name)
                .and_then(|id| materials.get(id))
                .is_some_and(|m| !m.elements.is_empty());
            if counted {
                return Err(format!(
                    "solid product `{name}` lists elements (it would hold atoms the gas ledger counts)"
                ));
            }
        }
        Ok(())
    }
}

/// Errors loading reactions.
#[derive(Debug, Error)]
pub enum ReactionError {
    /// Reading or parsing the file failed.
    #[error(transparent)]
    Data(#[from] DataError),
    /// A reaction failed validation.
    #[error("{} (reaction `{reaction}`): {message}", file.display())]
    Invalid {
        /// The file.
        file: PathBuf,
        /// The reaction.
        reaction: String,
        /// What is wrong.
        message: String,
    },
}

/// All reactions.
#[derive(Clone, Debug)]
pub struct ReactionRegistry {
    reactions: Vec<Reaction>,
    respiration: Option<Respiration>,
    processes: Vec<ProcessReaction>,
}

impl ReactionRegistry {
    /// Parses and validates RON text against the materials and gases (`origin` only names the
    /// file in errors). At most one reaction per fuel material.
    pub fn parse(
        text: &str,
        origin: &Path,
        materials: &MaterialRegistry,
        gases: &GasRegistry,
    ) -> Result<Self, ReactionError> {
        let rules: Vec<Rule> = ron::from_str(text).map_err(|source| DataError::Parse {
            path: origin.to_path_buf(),
            source: Box::new(source),
        })?;
        let mut reactions = Vec::new();
        let mut respirations = Vec::new();
        let mut processes: Vec<ProcessReaction> = Vec::new();
        for rule in rules {
            match rule {
                Rule::Combustion(r) => reactions.push(r),
                Rule::Respiration(r) => respirations.push(r),
                Rule::Process(r) => processes.push(r),
            }
        }
        for (i, p) in processes.iter().enumerate() {
            let invalid = |message: String| ReactionError::Invalid {
                file: origin.to_path_buf(),
                reaction: p.name.clone(),
                message,
            };
            p.validate(materials, gases).map_err(invalid)?;
            if processes[..i].iter().any(|o| o.name == p.name)
                || reactions.iter().any(|o| o.name == p.name)
            {
                return Err(ReactionError::Invalid {
                    file: origin.to_path_buf(),
                    reaction: p.name.clone(),
                    message: "another reaction has the same name".into(),
                });
            }
        }
        if let Some(r) = respirations.get(1) {
            return Err(ReactionError::Invalid {
                file: origin.to_path_buf(),
                reaction: r.name.clone(),
                message: "there is more than one respiration rule".into(),
            });
        }
        let respiration = respirations.pop();
        if let Some(r) = &respiration {
            r.validate(materials, gases)
                .map_err(|message| ReactionError::Invalid {
                    file: origin.to_path_buf(),
                    reaction: r.name.clone(),
                    message,
                })?;
        }
        // Every food must be one the rule accepts.
        for (_, m) in materials.iter() {
            let Some(energy) = m.food_energy_j_kg else {
                continue;
            };
            let invalid = |message: String| ReactionError::Invalid {
                file: origin.to_path_buf(),
                reaction: format!("food `{}`", m.name),
                message,
            };
            let rule = respiration
                .as_ref()
                .ok_or_else(|| invalid("there is no respiration rule to burn it".into()))?;
            rule.stoichiometry(&m.elements, energy, gases)
                .map_err(invalid)?;
        }
        for (i, r) in reactions.iter().enumerate() {
            let invalid = |message: String| ReactionError::Invalid {
                file: origin.to_path_buf(),
                reaction: r.name.clone(),
                message,
            };
            r.validate(materials, gases).map_err(invalid)?;
            if reactions[..i]
                .iter()
                .any(|o| o.fuel == r.fuel || o.name == r.name)
            {
                return Err(invalid(
                    "another reaction has the same name or the same fuel".into(),
                ));
            }
        }
        Ok(Self {
            reactions,
            respiration,
            processes,
        })
    }

    /// Loads and validates one file.
    pub fn load_file(
        path: &Path,
        materials: &MaterialRegistry,
        gases: &GasRegistry,
    ) -> Result<Self, ReactionError> {
        let text = std::fs::read_to_string(path).map_err(|source| DataError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let reg = Self::parse(&text, path, materials, gases)?;
        tracing::info!(count = reg.len(), file = %path.display(), "loaded reactions");
        Ok(reg)
    }

    /// Loads `assets/data/reactions.ron`.
    pub fn load_bundled(
        materials: &MaterialRegistry,
        gases: &GasRegistry,
    ) -> Result<Self, ReactionError> {
        Self::load_file(
            &crate::assets_dir().join("data").join("reactions.ron"),
            materials,
            gases,
        )
    }

    /// Multiplies the reference burn rate of every reaction by `factor` (a demo option, never a
    /// change of the data files: a fire in 0.8 m cells has no flame, and spread needs the burn
    /// rates of a larger fire, see the M5 outcome). The caller says so in its log.
    pub fn scale_burn_rates(&mut self, factor: f32) {
        for r in &mut self.reactions {
            r.burn_rate_kg_m2s *= factor;
        }
    }

    /// The respiration rule, if the data has one.
    pub fn respiration(&self) -> Option<&Respiration> {
        self.respiration.as_ref()
    }

    /// What burning a kilogram of the food `material` takes and gives under the respiration
    /// rule; `None` if the material is not food or there is no rule.
    pub fn food_stoichiometry(
        &self,
        material: &crate::Material,
        gases: &GasRegistry,
    ) -> Option<Stoichiometry> {
        self.respiration
            .as_ref()?
            .stoichiometry(&material.elements, material.food_energy_j_kg?, gases)
            .ok()
    }

    /// The process reactions (M8), in file order.
    pub fn processes(&self) -> &[ProcessReaction] {
        &self.processes
    }

    /// The process reaction called `name`.
    pub fn process(&self, name: &str) -> Option<&ProcessReaction> {
        self.processes.iter().find(|p| p.name == name)
    }

    /// Number of combustion reactions.
    pub fn len(&self) -> usize {
        self.reactions.len()
    }

    /// Whether there are no reactions.
    pub fn is_empty(&self) -> bool {
        self.reactions.is_empty()
    }

    /// Reactions in file order.
    pub fn iter(&self) -> impl Iterator<Item = &Reaction> {
        self.reactions.iter()
    }

    /// The reaction that burns the material called `fuel`.
    pub fn for_fuel(&self, fuel: &str) -> Option<&Reaction> {
        self.reactions.iter().find(|r| r.fuel == fuel)
    }
}
