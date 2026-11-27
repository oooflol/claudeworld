//! Reactions: what a material does when it burns (`assets/data/reactions.ron`).
//!
//! A reaction is data. It names a fuel material, the gas species it consumes and releases per
//! kilogram of fuel, the solid it leaves, the heat it releases, the temperature at which it
//! starts, the lowest oxidiser fraction that sustains it and how fast it burns. The systems that
//! run reactions read these fields and never name a material or a species (M8 extends the
//! format with reactions between gases and between materials).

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
        let reactions: Vec<Reaction> = ron::from_str(text).map_err(|source| DataError::Parse {
            path: origin.to_path_buf(),
            source: Box::new(source),
        })?;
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
        Ok(Self { reactions })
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

    /// Number of reactions.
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
