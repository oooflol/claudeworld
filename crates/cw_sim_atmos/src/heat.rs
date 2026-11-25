//! Heat of the matter in the cells (ADR 0005, task B): named constants and the per-material
//! tables derived from the data registries.
//!
//! The matter of a cell (every voxel that is not gas: rock, soil, ice, liquid water) has one
//! temperature. Its state is one integer, the **enthalpy** `E` in joules, measured from 0 K with
//! the phase offsets below, so that
//!
//! ```text
//! E = C T + H0,   C = sum(m cp)  (J/K),   H0 = sum(m eps)  (J)
//! ```
//!
//! `eps` is the enthalpy offset of a material relative to the root of its melting chain, chosen so
//! that the enthalpy is continuous across a phase change: for a material that `melts_to` a
//! product at `T_m` with latent heat `L`, `eps_product = eps + L - (cp_product - cp) T_m`. Then a
//! conversion changes `C` and `H0` but not `E`: the latent heat needs no bookkeeping of its own
//! while the matter melts (it is the energy between `C T_m + H0` and `C T_m + H0 + L`, over which
//! the temperature stays at `T_m`). Only boiling, which moves matter into the gas, has to move
//! energy between accounts (see `phase`).

use cw_data::{GasRegistry, Magnus, MaterialRegistry, Phase};
use cw_sim::units::FULL_FILL;

/// Heat transfer coefficient between the gas of a cell and the surface of the matter in contact
/// with it, in W/(m2 K). Natural convection of air at a wall: 2 to 25 W/(m2 K) (Incropera,
/// Fundamentals of Heat and Mass Transfer, table 1.1); 10 is the middle of that range and also
/// what building physics uses for the combined film coefficient of an interior wall (about 8).
pub const CONVECTIVE_COEFFICIENT_W_M2K: f32 = 10.0;
/// Matter hotter than this radiates `emissivity * sigma * (T^4 - T_neighbour^4)` into the face
/// neighbours. At 500 K a black surface radiates 3.5 kW/m2, as much as natural convection removes
/// at a surface-air difference of 350 K, so below this the radiation is not worth a term.
pub const RADIATION_THRESHOLD_K: f32 = 500.0;
/// Stefan-Boltzmann constant in W/(m2 K4) (CODATA 2018).
pub const STEFAN_BOLTZMANN_W_M2K4: f64 = 5.670_374_419e-8;
/// Ticks between the runs of the heat pass (conduction, convection, radiation, phase checks).
/// Rock has a diffusivity of about 1e-6 m2/s, a cell of 0.8 m needs `dx^2 / (6 alpha)` = 1e5 s
/// for an explicit step to be unstable, so a step of 1 s is far inside the limit.
pub const HEAT_INTERVAL_TICKS: u32 = 20;
/// Runs without any change after which a tile (and its neighbours) stops running the heat pass.
pub const HEAT_QUIET_RUNS: u32 = 3;
/// Largest share of the temperature difference that one exchange between two heat reservoirs may
/// remove in one run (keeps the explicit step from overshooting).
pub const HEAT_EXCHANGE_LIMIT: f32 = 0.5;
/// Most materials that can change phase (the cell statics identify the next transition among
/// them).
pub const MAX_TRANSITIONS: usize = 8;
/// Kinds of phase change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransitionKind {
    /// A solid becomes a liquid (one whole voxel).
    Melt,
    /// A liquid becomes a gas (fill steps of a voxel).
    Boil,
}

/// A material that changes phase when its cell passes a temperature.
#[derive(Clone, Debug, PartialEq)]
pub struct Transition {
    /// Index of the material.
    pub material: usize,
    /// Melting or boiling.
    pub kind: TransitionKind,
    /// Temperature of the transition in K.
    pub temp_k: f32,
    /// Latent heat of one conversion event in J: of a whole voxel for a melt, of one fill step of
    /// liquid for a boil.
    pub latent_event_j: f64,
    /// Melt: the index of the product material. Boil: unused.
    pub product_material: usize,
    /// Melt into a liquid: the fill steps of the product that the mass of one voxel makes (the
    /// product voxel is filled to this level). 0 for a product that is not a liquid.
    pub product_fill: u8,
    /// Boil: the species slot of the vapour.
    pub species: usize,
}

/// What the heat model needs to know of one material.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MaterialHeat {
    /// Whether voxels of the material are matter (anything but gas).
    pub matter: bool,
    /// Whether the material is a liquid (its mass scales with the fill level).
    pub liquid: bool,
    /// Heat capacity of a full voxel in J/K.
    pub capacity_j_k: f32,
    /// Enthalpy offset of a full voxel in J.
    pub offset_j: f32,
    /// Thermal conductivity in W/(m K).
    pub conductivity_w_mk: f32,
    /// Emissivity.
    pub emissivity: f32,
    /// Index in [`HeatTables::transitions`], `u8::MAX` for none.
    pub transition: u8,
}

/// Condensation of the vapour of the one liquid that boils into a species (all constants in the
/// units of the state).
#[derive(Clone, Debug, PartialEq)]
pub struct Vapour {
    /// Species slot of the vapour.
    pub species: usize,
    /// The liquid it condenses to (material index).
    pub liquid_material: usize,
    /// Boiling point of the liquid in K.
    pub boiling_point_k: f32,
    /// Vapour of one fill step of the liquid, in umol.
    pub step_umol: u32,
    /// Mass of one fill step of the liquid in kg.
    pub step_mass_kg: f64,
    /// Matter enthalpy that leaves with one boiled fill step at the boiling point, in J: the
    /// enthalpy of the liquid plus the latent heat.
    pub step_matter_j: u32,
    /// Gas energy that comes with one boiled fill step at the boiling point, in mJ: the vapour
    /// as a gas at the boiling point.
    pub step_gas_mj: u32,
    /// The energy a fill step carries into the bound account (the latent heat held by the
    /// vapour), in J: `step_matter_j` minus the gas energy in J. A condensing step gives this
    /// back to the matter.
    pub step_bound_j: u32,
    /// Saturation pressure curve.
    pub magnus: Magnus,
}

/// The static data of the matter of one cell, as the GPU holds it (eight words).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MatterStatics {
    /// Heat capacity of the matter in J/K (0: no matter).
    pub capacity_j_k: u32,
    /// Enthalpy offset in J.
    pub offset_j: i32,
    /// Temperature of the next phase change in K (with `l_up_j > 0`).
    pub t_up_k: f32,
    /// Latent heat of one conversion at that temperature in J (0: none).
    pub l_up_j: u32,
    /// Mean thermal conductivity of the matter voxels in W/(m K).
    pub conductivity_w_mk: f32,
    /// Mean emissivity times 255.
    pub emissivity_u8: u8,
    /// Gas-matter contacts inside the cell, in voxel faces.
    pub a_int: u16,
    /// Contacts towards the +x, +y, +z neighbour cell, in voxel faces: matter on both sides.
    pub mm: [u8; 3],
    /// Gas in this cell, matter in the neighbour.
    pub gm: [u8; 3],
    /// Matter in this cell, gas in the neighbour.
    pub mg: [u8; 3],
}

impl MatterStatics {
    /// The eight words of the GPU: capacity, offset, `t_up` (bits), `l_up`, conductivity (bits),
    /// `mg` and the emissivity, `gm`, `mm` and `a_int`.
    pub fn words(&self) -> [u32; 8] {
        let pack = |c: [u8; 3]| {
            u32::from(c[0] & 127) | (u32::from(c[1] & 127) << 7) | (u32::from(c[2] & 127) << 14)
        };
        [
            self.capacity_j_k,
            self.offset_j as u32,
            self.t_up_k.to_bits(),
            self.l_up_j,
            self.conductivity_w_mk.to_bits(),
            pack(self.mg) | (u32::from(self.emissivity_u8) << 21),
            pack(self.gm),
            pack(self.mm) | (u32::from(self.a_int.min(2047)) << 21),
        ]
    }

    /// Reads the words back (tests).
    pub fn from_words(w: &[u32]) -> Self {
        let unpack = |v: u32| {
            [
                (v & 127) as u8,
                ((v >> 7) & 127) as u8,
                ((v >> 14) & 127) as u8,
            ]
        };
        Self {
            capacity_j_k: w[0],
            offset_j: w[1] as i32,
            t_up_k: f32::from_bits(w[2]),
            l_up_j: w[3],
            conductivity_w_mk: f32::from_bits(w[4]),
            emissivity_u8: ((w[5] >> 21) & 255) as u8,
            a_int: (w[7] >> 21) as u16,
            mg: unpack(w[5]),
            gm: unpack(w[6]),
            mm: unpack(w[7]),
        }
    }

    /// The enthalpy in J at which the matter reaches `t_up_k` (the start of the plateau).
    pub fn plateau_start_j(&self) -> f64 {
        f64::from(self.capacity_j_k) * f64::from(self.t_up_k) + f64::from(self.offset_j)
    }

    /// The enthalpy in J of the matter at the temperature `t_k` (below the plateau).
    pub fn enthalpy_j(&self, t_k: f64) -> f64 {
        f64::from(self.capacity_j_k) * t_k + f64::from(self.offset_j)
    }

    /// The temperature in K of the matter holding `e_j` (the plateau included).
    pub fn temperature_k(&self, e_j: f64) -> f64 {
        if self.capacity_j_k == 0 {
            return 0.0;
        }
        let c = f64::from(self.capacity_j_k);
        let lin = (e_j - f64::from(self.offset_j)) / c;
        if self.l_up_j == 0 {
            return lin;
        }
        let de = e_j - self.plateau_start_j();
        if de <= 0.0 {
            lin
        } else if de < f64::from(self.l_up_j) {
            f64::from(self.t_up_k)
        } else {
            f64::from(self.t_up_k) + (de - f64::from(self.l_up_j)) / c
        }
    }
}

/// Why the heat tables could not be built.
#[derive(Debug, thiserror::Error)]
pub enum HeatError {
    /// The data is inconsistent.
    #[error("heat data: {0}")]
    Data(String),
    /// A phase product names a gas species that does not exist.
    #[error(transparent)]
    Registry(#[from] cw_data::DataError),
}

/// All heat data of the materials, in the order of the material ids.
#[derive(Clone, Debug)]
pub struct HeatTables {
    /// Per material.
    pub materials: Vec<MaterialHeat>,
    /// Materials that change phase.
    pub transitions: Vec<Transition>,
    /// The condensable vapour, if the data defines a liquid that boils.
    pub vapour: Option<Vapour>,
}

impl HeatTables {
    /// Derives the tables; checks that the enthalpy offsets of a product agree between all the
    /// materials that melt into it.
    pub fn new(registry: &MaterialRegistry, gases: &GasRegistry) -> Result<Self, HeatError> {
        registry.validate_boiling_products(gases)?;
        let n = registry.len();
        let mut materials = vec![MaterialHeat::default(); n];
        let mut offset_j_kg: Vec<Option<f64>> = vec![None; n];
        let product_of: Vec<Option<usize>> = registry
            .iter()
            .map(|(_, m)| {
                m.thermal
                    .melts_to
                    .as_ref()
                    .and_then(|p| registry.id_of(p))
                    .map(|id| id.index())
            })
            .collect();
        let mut is_product = vec![false; n];
        for p in product_of.iter().flatten() {
            is_product[*p] = true;
        }
        for (i, root) in is_product.iter().enumerate() {
            if !root {
                offset_j_kg[i] = Some(0.0);
            }
        }
        // Propagate along the melting chains (acyclic by validation, so n passes are enough).
        for _ in 0..n {
            for (id, m) in registry.iter() {
                let (Some(p), Some(eps)) = (product_of[id.index()], offset_j_kg[id.index()]) else {
                    continue;
                };
                let Some(prod) = registry.iter().nth(p).map(|(_, pm)| pm) else {
                    continue;
                };
                let (Some(t_m), Some(l)) =
                    (m.thermal.melting_point_k, m.thermal.latent_heat_fusion_j_kg)
                else {
                    continue;
                };
                let eps_p = eps + f64::from(l)
                    - (f64::from(prod.thermal.specific_heat_j_kgk)
                        - f64::from(m.thermal.specific_heat_j_kgk))
                        * f64::from(t_m);
                match offset_j_kg[p] {
                    None => offset_j_kg[p] = Some(eps_p),
                    // Another material melts into the same product: they must agree.
                    Some(old) if (old - eps_p).abs() > 1.0e-3 * eps_p.abs().max(1.0e3) => {
                        return Err(HeatError::Data(format!(
                            "`{}` and another material melt into `{}` with different enthalpy offsets ({old:.0} and {eps_p:.0} J/kg)",
                            m.name, prod.name
                        )));
                    }
                    Some(_) => {}
                }
            }
        }
        let mut transitions: Vec<Transition> = Vec::new();
        for (id, m) in registry.iter() {
            let i = id.index();
            let t = &m.thermal;
            let mass_kg = f64::from(m.density_kg_m3) * cw_sim::units::VOXEL_SIZE_M64.powi(3);
            let eps = offset_j_kg[i].unwrap_or(0.0);
            materials[i] = MaterialHeat {
                matter: m.phase != Phase::Gas,
                liquid: m.phase == Phase::Liquid,
                capacity_j_k: (mass_kg * f64::from(t.specific_heat_j_kgk)) as f32,
                offset_j: (mass_kg * eps) as f32,
                conductivity_w_mk: t.conductivity_w_mk,
                emissivity: t.emissivity,
                transition: u8::MAX,
            };
            if m.phase == Phase::Gas {
                continue;
            }
            if let (Some(to), Some(t_m), Some(l)) = (
                t.melts_to.as_ref(),
                t.melting_point_k,
                t.latent_heat_fusion_j_kg,
            ) {
                let product = registry
                    .id_of(to)
                    .ok_or_else(|| HeatError::Data(format!("unknown product `{to}`")))?;
                let prod_m = registry
                    .get(product)
                    .ok_or_else(|| HeatError::Data(format!("unknown product `{to}`")))?;
                let product_fill = if prod_m.phase == Phase::Liquid {
                    (f64::from(FULL_FILL) * f64::from(m.density_kg_m3)
                        / f64::from(prod_m.density_kg_m3))
                    .round()
                    .clamp(1.0, f64::from(FULL_FILL)) as u8
                } else {
                    0
                };
                materials[i].transition = transitions.len() as u8;
                transitions.push(Transition {
                    material: i,
                    kind: TransitionKind::Melt,
                    temp_k: t_m,
                    latent_event_j: mass_kg * f64::from(l),
                    product_material: product.index(),
                    product_fill,
                    species: 0,
                });
            }
            if let (Some(species), Some(t_b), Some(l)) = (
                t.boils_to.as_ref(),
                t.boiling_point_k,
                t.latent_heat_vaporization_j_kg,
            ) {
                let slot = gases
                    .id_of(species)
                    .ok_or_else(|| HeatError::Data(format!("unknown species `{species}`")))?
                    .index();
                let step_mass = mass_kg / f64::from(FULL_FILL);
                if materials[i].transition != u8::MAX {
                    return Err(HeatError::Data(format!(
                        "`{}` both melts and boils: not supported",
                        m.name
                    )));
                }
                materials[i].transition = transitions.len() as u8;
                transitions.push(Transition {
                    material: i,
                    kind: TransitionKind::Boil,
                    temp_k: t_b,
                    latent_event_j: step_mass * f64::from(l),
                    product_material: 0,
                    product_fill: 0,
                    species: slot,
                });
            }
        }
        if transitions.len() > MAX_TRANSITIONS {
            return Err(HeatError::Data(format!(
                "{} materials change phase, at most {MAX_TRANSITIONS} are supported",
                transitions.len()
            )));
        }
        // Chains whose latent heat is not positive or whose enthalpy offsets are not finite
        // would break the energy bookkeeping.
        for tr in &transitions {
            if !(tr.latent_event_j > 0.0 && tr.latent_event_j < 1.0e9) {
                return Err(HeatError::Data("latent heat out of range".into()));
            }
        }
        let vapour = Self::vapour(registry, gases, &offset_j_kg, &transitions);
        Ok(Self {
            materials,
            transitions,
            vapour,
        })
    }

    /// The first liquid (lowest material id) that boils into a species defines the vapour the
    /// kernels condense.
    fn vapour(
        registry: &MaterialRegistry,
        gases: &GasRegistry,
        offset_j_kg: &[Option<f64>],
        transitions: &[Transition],
    ) -> Option<Vapour> {
        let tr = transitions
            .iter()
            .find(|t| t.kind == TransitionKind::Boil)?;
        let m = registry.iter().nth(tr.material).map(|(_, m)| m)?;
        let gas = gases.get(cw_data::GasId(tr.species as u8))?;
        let t = &m.thermal;
        let mass_kg = f64::from(m.density_kg_m3) * cw_sim::units::VOXEL_SIZE_M64.powi(3);
        let step_mass_kg = mass_kg / f64::from(FULL_FILL);
        let step_umol = (step_mass_kg / gas.molar_mass_kg_mol() * 1.0e6).round();
        let t_b = f64::from(t.boiling_point_k?);
        let eps = offset_j_kg[tr.material].unwrap_or(0.0);
        // Matter side: the enthalpy of the liquid of one step at T_b plus the latent heat.
        let cp = f64::from(t.specific_heat_j_kgk);
        let latent = f64::from(t.latent_heat_vaporization_j_kg?);
        let step_matter_j = (step_mass_kg * (cp * t_b + eps + latent)).round();
        // Gas side: the vapour of the step as an ideal gas of constant cv at T_b.
        let step_gas_mj = (step_umol * 1.0e-6 * gas.cv_j_molk() * t_b * 1.0e3).round();
        if !(step_matter_j > 0.0 && step_gas_mj > 0.0 && step_matter_j * 1.0e3 > step_gas_mj * 1.01)
        {
            return None;
        }
        Some(Vapour {
            species: tr.species,
            liquid_material: tr.material,
            boiling_point_k: t_b as f32,
            step_umol: step_umol as u32,
            step_mass_kg,
            step_matter_j: step_matter_j as u32,
            step_gas_mj: step_gas_mj as u32,
            step_bound_j: (step_matter_j - (step_gas_mj / 1.0e3).round()) as u32,
            magnus: t.vapour_pressure?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tables() -> (MaterialRegistry, GasRegistry, HeatTables) {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let gases = GasRegistry::load_bundled().expect("gases");
        let heat = HeatTables::new(&reg, &gases).expect("tables");
        (reg, gases, heat)
    }

    #[test]
    fn enthalpy_is_continuous_across_the_melting_point() {
        let (reg, _, heat) = tables();
        let ice = reg.id_of("ice").expect("ice").index();
        let water = reg.id_of("water").expect("water").index();
        let t_m = 273.15f64;
        let h = |i: usize, t: f64| {
            f64::from(heat.materials[i].capacity_j_k) * t + f64::from(heat.materials[i].offset_j)
        };
        // Water at the melting point holds exactly the latent heat of one voxel of ice more
        // than the ice (the voxels differ in mass: compare per kilogram).
        let m_ice = f64::from(
            reg.get(reg.id_of("ice").expect("ice"))
                .expect("ice")
                .density_kg_m3,
        ) * 1.0e-3;
        let m_water = f64::from(
            reg.get(reg.id_of("water").expect("water"))
                .expect("water")
                .density_kg_m3,
        ) * 1.0e-3;
        let per_kg = |i: usize, m: f64, t: f64| h(i, t) / m;
        let jump = per_kg(water, m_water, t_m) - per_kg(ice, m_ice, t_m);
        assert!((jump - 3.3355e5).abs() < 1.0, "{jump} J/kg");
        assert_eq!(heat.materials[ice].offset_j, 0.0);
        let tr = &heat.transitions[usize::from(heat.materials[ice].transition)];
        assert_eq!(tr.kind, TransitionKind::Melt);
        assert_eq!(tr.product_material, water);
        // 917 / 998 of a voxel of liquid: 234 fill steps of 255.
        assert_eq!(tr.product_fill, 234);
        assert!((tr.latent_event_j - 0.917 * 3.3355e5).abs() < 1.0);
    }

    #[test]
    fn the_vapour_constants_follow_the_data() {
        let (reg, gases, heat) = tables();
        let v = heat.vapour.as_ref().expect("water boils");
        assert_eq!(v.species, gases.id_of("H2O").expect("H2O").index());
        assert_eq!(
            v.liquid_material,
            reg.id_of("water").expect("water").index()
        );
        // One fill step is 1/255 dm3 of water: 3.914 g = 0.2173 mol.
        assert!(
            (f64::from(v.step_umol) - 217_270.0).abs() < 50.0,
            "{}",
            v.step_umol
        );
        // The step takes 3.914 g x (cp T_b + offset + L_v) from the matter, about 14 kJ, and brings
        // n cv T_b = 0.2173 mol x 25.3 J/(mol K) x 373 K = 2.05 kJ to the gas.
        assert!(
            (f64::from(v.step_matter_j) - 14_000.0).abs() < 200.0,
            "{}",
            v.step_matter_j
        );
        assert!(
            (f64::from(v.step_gas_mj) - 2.05e6).abs() < 0.05e6,
            "{}",
            v.step_gas_mj
        );
        assert!(v.step_bound_j > 11_000 && v.step_bound_j < 13_000);
    }

    #[test]
    fn statics_round_trip_and_the_plateau_holds_the_temperature() {
        let s = MatterStatics {
            capacity_j_k: 2000,
            offset_j: -5000,
            t_up_k: 273.15,
            l_up_j: 300_000,
            conductivity_w_mk: 2.2,
            emissivity_u8: 247,
            a_int: 200,
            mm: [1, 2, 64],
            gm: [3, 0, 7],
            mg: [64, 64, 5],
        };
        assert_eq!(MatterStatics::from_words(&s.words()), s);
        let start = s.plateau_start_j();
        assert!((s.temperature_k(start - 2000.0) - 272.15).abs() < 1e-4);
        assert!((s.temperature_k(start + 1.0) - 273.15).abs() < 1e-4);
        assert!((s.temperature_k(start + 299_999.0) - 273.15).abs() < 1e-4);
        assert!((s.temperature_k(start + 300_000.0 + 2000.0) - 274.15).abs() < 1e-4);
    }
}
