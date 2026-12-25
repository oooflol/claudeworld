//! Gas species: schema, validation and the registry (`assets/data/gases.ron`).

use crate::error::DataError;
use crate::material::Material;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Most gas species a cell can hold (the GPU state has 8 slots).
pub const MAX_GAS_SPECIES: usize = 8;
/// Universal gas constant in J/(mol K) (CODATA 2018, exact since the 2019 SI).
pub const GAS_CONSTANT_J_MOLK: f64 = 8.314_462_618;

/// Atomic weights in g/mol (IUPAC 2021 standard values) of the elements formulas and material
/// analyses may use (the gas elements and the metals and minerals of the M8 materials).
const ATOMIC_MASS_G_MOL: &[(&str, f64)] = &[
    ("H", 1.008),
    ("He", 4.0026),
    ("C", 12.011),
    ("N", 14.007),
    ("O", 15.999),
    ("Ne", 20.180),
    ("Na", 22.990),
    ("Mg", 24.305),
    ("Al", 26.982),
    ("Si", 28.085),
    ("P", 30.974),
    ("S", 32.06),
    ("Cl", 35.45),
    ("Ar", 39.948),
    ("K", 39.098),
    ("Ca", 40.078),
    ("Fe", 55.845),
    // Z = 29: the metal of the copper ore and of the wires.
    ("Cu", 63.546),
];
/// Atomic weight of an element in g/mol (`None` for an element the data does not know).
pub fn atomic_mass_g_mol(element: &str) -> Option<f64> {
    ATOMIC_MASS_G_MOL
        .iter()
        .find(|(e, _)| *e == element)
        .map(|(_, m)| *m)
}
/// Largest relative difference between the stated molar mass and the formula weight.
const MOLAR_MASS_TOLERANCE: f64 = 0.005;

/// Dynamic viscosity of air at 288 K in Pa s (Sutherland's law with the ISA constants, 1.789e-5).
pub const AIR_VISCOSITY_PA_S: f64 = 1.789e-5;
/// Mass density of air at the sea-level standard state in kg/m3 (the buoyancy of a settling
/// particle).
const AIR_DENSITY_KG_M3: f64 = 1.225;
/// Standard gravity in m/s2 (CGPM 1901).
const GRAVITY_M_S2: f64 = 9.806_65;

/// Index of a species in the registry (file order).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GasId(pub u8);

impl GasId {
    /// The index as `usize`.
    pub fn index(self) -> usize {
        usize::from(self.0)
    }
}

/// Whether a species exerts a partial pressure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GasKind {
    /// A real gas: partial pressure `n R T / V`, `cv = cp - R`.
    Gas,
    /// Condensed matter carried by the gas (smoke): no pressure, `cv = cp`.
    Aerosol,
}

/// The particles of an aerosol, for the settling velocity.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Particle {
    /// Effective (aerodynamic) diameter of a particle in metres.
    pub diameter_m: f32,
    /// Effective density of a particle in kg/m3 (a soot aggregate is far lighter than graphite).
    pub density_kg_m3: f32,
    /// Mass extinction coefficient at visible wavelengths in m2/kg: the optical depth of a path
    /// is `k * (mass per area of the particles along it)`. Zero (the default) makes the aerosol
    /// invisible. The renderer draws every aerosol with a non-zero value, whatever its name.
    #[serde(default)]
    pub mass_extinction_m2_kg: f32,
    /// Single scattering albedo (0 to 1): the share of the extinction that scatters light rather
    /// than absorbing it.
    #[serde(default)]
    pub single_scattering_albedo: f32,
}

/// Largest mass extinction coefficient accepted, in m2/kg: sub-micron aerosols reach
/// 1e4 m2/kg (10 m2/g) at best, a larger value is a unit mistake.
pub const MAX_MASS_EXTINCTION_M2_KG: f32 = 5.0e4;

/// A gas species as authored in RON.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gas {
    /// Stable key, alphanumeric starting with a letter (`N2`, `CO2`, `soot`); also the names
    /// used in material compositions.
    pub name: String,
    /// Human-readable name.
    pub display_name: String,
    /// Element counts of one molecule.
    pub formula: Vec<(String, u8)>,
    /// Molar mass in g/mol.
    pub molar_mass_g_mol: f32,
    /// Molar heat capacity at constant pressure in J/(mol K) (held constant by the model).
    pub cp_j_molk: f32,
    /// Molecular diffusivity in air in m2/s.
    pub diffusivity_m2_s: f32,
    /// Gas or aerosol.
    pub kind: GasKind,
    /// The particles of an aerosol (required for [`GasKind::Aerosol`], not allowed for gases).
    #[serde(default)]
    pub particle: Option<Particle>,
}

impl Gas {
    /// Molar mass in kg/mol.
    pub fn molar_mass_kg_mol(&self) -> f64 {
        f64::from(self.molar_mass_g_mol) * 1.0e-3
    }

    /// Molar heat capacity at constant volume in J/(mol K): `cp - R` for a gas, `cp` for an
    /// aerosol.
    pub fn cv_j_molk(&self) -> f64 {
        match self.kind {
            GasKind::Gas => f64::from(self.cp_j_molk) - GAS_CONSTANT_J_MOLK,
            GasKind::Aerosol => f64::from(self.cp_j_molk),
        }
    }

    /// Terminal (Stokes) settling velocity of the particles of an aerosol in m/s, `None` for a
    /// gas: `v = (rho_p - rho_air) g d^2 / (18 mu)`, valid for a particle Reynolds number far
    /// below 1 (Seinfeld and Pandis, "Atmospheric Chemistry and Physics", eq. 9.42; the slip
    /// correction of sub-micron particles, about 1.2 at 1 um, is left out).
    pub fn settling_velocity_m_s(&self) -> Option<f64> {
        let p = self.particle?;
        let d = f64::from(p.diameter_m);
        Some(
            (f64::from(p.density_kg_m3) - AIR_DENSITY_KG_M3) * GRAVITY_M_S2 * d * d
                / (18.0 * AIR_VISCOSITY_PA_S),
        )
    }

    /// Extinction cross-section per mole of the species in m2/mol (`k M`), 0 for a gas and for
    /// an aerosol that does not scatter or absorb light.
    pub fn extinction_m2_per_mol(&self) -> f64 {
        self.particle.map_or(0.0, |p| {
            f64::from(p.mass_extinction_m2_kg) * self.molar_mass_kg_mol()
        })
    }

    /// Moles of `element` in one mole of the species.
    pub fn element_count(&self, element: &str) -> u32 {
        self.formula
            .iter()
            .filter(|(e, _)| e == element)
            .map(|(_, n)| u32::from(*n))
            .sum()
    }

    /// Checks the physical and structural constraints.
    pub fn validate(&self) -> Result<(), GasValidation> {
        use GasValidation as V;
        let mut chars = self.name.chars();
        let name_ok = chars.next().is_some_and(|c| c.is_ascii_alphabetic())
            && chars.all(|c| c.is_ascii_alphanumeric() || c == '_');
        if !name_ok {
            return Err(V::BadName);
        }
        let positive = |v: f32| v.is_finite() && v > 0.0;
        if !positive(self.molar_mass_g_mol) {
            return Err(V::NonPositive("molar_mass_g_mol", self.molar_mass_g_mol));
        }
        if !positive(self.diffusivity_m2_s) {
            return Err(V::NonPositive("diffusivity_m2_s", self.diffusivity_m2_s));
        }
        if !positive(self.cp_j_molk) {
            return Err(V::NonPositive("cp_j_molk", self.cp_j_molk));
        }
        if self.kind == GasKind::Gas && f64::from(self.cp_j_molk) <= GAS_CONSTANT_J_MOLK {
            return Err(V::HeatCapacityBelowR(self.cp_j_molk));
        }
        match (self.kind, &self.particle) {
            (GasKind::Aerosol, None) => {
                return Err(V::BadParticle("an aerosol needs a particle group".into()));
            }
            (GasKind::Gas, Some(_)) => {
                return Err(V::BadParticle("only an aerosol has particles".into()));
            }
            (GasKind::Aerosol, Some(p)) => {
                if !(positive(p.diameter_m) && positive(p.density_kg_m3)) {
                    return Err(V::BadParticle(
                        "diameter_m and density_kg_m3 must be positive".into(),
                    ));
                }
                let k = p.mass_extinction_m2_kg;
                if !(k.is_finite() && (0.0..=MAX_MASS_EXTINCTION_M2_KG).contains(&k)) {
                    return Err(V::BadParticle(format!(
                        "mass_extinction_m2_kg must be in 0..={MAX_MASS_EXTINCTION_M2_KG}, got {k}"
                    )));
                }
                let w = p.single_scattering_albedo;
                if !(w.is_finite() && (0.0..=1.0).contains(&w)) {
                    return Err(V::BadParticle(format!(
                        "single_scattering_albedo must be in 0..=1, got {w}"
                    )));
                }
            }
            (GasKind::Gas, None) => {}
        }
        if self.formula.is_empty() || self.formula.iter().any(|(_, n)| *n == 0) {
            return Err(V::BadFormula(
                "needs at least one element, counts above 0".into(),
            ));
        }
        let mut weight = 0.0;
        for (element, count) in &self.formula {
            let Some((_, mass)) = ATOMIC_MASS_G_MOL.iter().find(|(e, _)| e == element) else {
                return Err(V::BadFormula(format!("unknown element `{element}`")));
            };
            weight += mass * f64::from(*count);
        }
        let stated = f64::from(self.molar_mass_g_mol);
        if ((stated - weight) / weight).abs() > MOLAR_MASS_TOLERANCE {
            return Err(V::MolarMassMismatch {
                stated_g_mol: self.molar_mass_g_mol,
                formula_g_mol: weight as f32,
            });
        }
        Ok(())
    }
}

/// Why a gas definition was rejected.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum GasValidation {
    /// The name is empty or has characters other than letters, digits and `_`.
    #[error("name must be alphanumeric and start with a letter")]
    BadName,
    /// Another species with the same name exists.
    #[error("duplicate species name")]
    DuplicateName,
    /// A value that must be positive is not.
    #[error("{0} must be positive and finite, got {1}")]
    NonPositive(&'static str, f32),
    /// `cp` of a gas must exceed R so that `cv` is positive.
    #[error("cp_j_molk {0} must exceed the gas constant (cv would not be positive)")]
    HeatCapacityBelowR(f32),
    /// The particle group is missing, not allowed or out of range.
    #[error("invalid particle: {0}")]
    BadParticle(String),
    /// Empty formula, zero counts or an unknown element.
    #[error("invalid formula: {0}")]
    BadFormula(String),
    /// The molar mass differs from the formula weight by more than 0.5 %.
    #[error(
        "molar mass {stated_g_mol} g/mol differs from the formula weight {formula_g_mol} g/mol"
    )]
    MolarMassMismatch {
        /// Value in the file.
        stated_g_mol: f32,
        /// Sum of the atomic weights.
        formula_g_mol: f32,
    },
}

/// Errors loading gas data.
#[derive(Debug, Error)]
pub enum GasError {
    /// Reading or parsing the file failed.
    #[error(transparent)]
    Data(#[from] DataError),
    /// A species definition failed validation.
    #[error("{} (gas `{gas}`): {kind}", file.display())]
    Invalid {
        /// The file.
        file: PathBuf,
        /// The species name.
        gas: String,
        /// What is wrong.
        kind: GasValidation,
    },
    /// More species than a cell can hold.
    #[error("too many gas species ({0}); at most {MAX_GAS_SPECIES} are supported")]
    TooMany(usize),
    /// A material composition names something that is not a species.
    #[error("material `{material}` lists `{name}` in its composition, which is not a gas species")]
    UnknownSpecies {
        /// The material (air).
        material: String,
        /// The composition entry.
        name: String,
    },
}

/// All gas species.
#[derive(Debug, Clone)]
pub struct GasRegistry {
    gases: Vec<Gas>,
    by_name: HashMap<String, GasId>,
}

impl GasRegistry {
    /// Parses and validates RON text (`origin` only names the file in errors).
    pub fn parse(text: &str, origin: &Path) -> Result<Self, GasError> {
        let list: Vec<Gas> = ron::from_str(text).map_err(|source| DataError::Parse {
            path: origin.to_path_buf(),
            source: Box::new(source),
        })?;
        if list.len() > MAX_GAS_SPECIES {
            return Err(GasError::TooMany(list.len()));
        }
        let mut by_name = HashMap::new();
        for (i, gas) in list.iter().enumerate() {
            let invalid = |kind| GasError::Invalid {
                file: origin.to_path_buf(),
                gas: gas.name.clone(),
                kind,
            };
            gas.validate().map_err(invalid)?;
            if by_name.insert(gas.name.clone(), GasId(i as u8)).is_some() {
                return Err(invalid(GasValidation::DuplicateName));
            }
        }
        Ok(Self {
            gases: list,
            by_name,
        })
    }

    /// Loads and validates one file.
    pub fn load_file(path: &Path) -> Result<Self, GasError> {
        let text = std::fs::read_to_string(path).map_err(|source| DataError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let reg = Self::parse(&text, path)?;
        tracing::info!(count = reg.len(), file = %path.display(), "loaded gas species");
        Ok(reg)
    }

    /// Loads `assets/data/gases.ron`.
    pub fn load_bundled() -> Result<Self, GasError> {
        Self::load_file(&crate::assets_dir().join("data").join("gases.ron"))
    }

    /// Number of species.
    pub fn len(&self) -> usize {
        self.gases.len()
    }

    /// Whether there are no species.
    pub fn is_empty(&self) -> bool {
        self.gases.is_empty()
    }

    /// The species with this id.
    pub fn get(&self, id: GasId) -> Option<&Gas> {
        self.gases.get(id.index())
    }

    /// The id of the species called `name`.
    pub fn id_of(&self, name: &str) -> Option<GasId> {
        self.by_name.get(name).copied()
    }

    /// Species in id order.
    pub fn iter(&self) -> impl Iterator<Item = (GasId, &Gas)> {
        self.gases
            .iter()
            .enumerate()
            .map(|(i, g)| (GasId(i as u8), g))
    }

    /// Checks that every entry of `material`'s composition is a species of this registry and
    /// returns the **mole fractions** per species (summing to 1) that the mass fractions of the
    /// composition correspond to. Species not named get 0. This is how the ambient air is
    /// defined: `air.ron` gives the mass fractions, this gives what the atmosphere holds.
    pub fn mole_fractions(&self, material: &Material) -> Result<Vec<f64>, GasError> {
        let mut moles = vec![0.0f64; self.gases.len()];
        for (name, mass_fraction) in &material.composition {
            let id = self.id_of(name).ok_or_else(|| GasError::UnknownSpecies {
                material: material.name.clone(),
                name: name.clone(),
            })?;
            moles[id.index()] +=
                f64::from(*mass_fraction) / self.gases[id.index()].molar_mass_kg_mol();
        }
        let sum: f64 = moles.iter().sum();
        for m in &mut moles {
            *m /= sum;
        }
        Ok(moles)
    }
}
