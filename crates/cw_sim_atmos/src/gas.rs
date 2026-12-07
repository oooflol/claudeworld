//! Gas tables derived from the species registry, and the ambient reservoir (the standard
//! atmosphere outside the window).

use crate::config::AmbientConfig;
use crate::units::{ENERGY_UNIT_J, GRAVITY_M_S2, MOLE_UNIT_MOL, VOXEL_VOLUME_M3};
use cw_data::{GAS_CONSTANT_J_MOLK, GasKind, GasRegistry, MAX_GAS_SPECIES};

/// Species slots of a cell.
pub const SLOTS: usize = MAX_GAS_SPECIES;

/// Per-species constants as the kernels need them (slots beyond the registry are all zero, so
/// they never hold anything and do not matter).
#[derive(Clone, Debug, PartialEq)]
pub struct GasTables {
    /// Number of species.
    pub count: usize,
    /// Species names.
    pub names: Vec<String>,
    /// Molar heat capacity at constant pressure in J/(mol K).
    pub cp_j_molk: [f64; SLOTS],
    /// Molar heat capacity at constant volume in J/(mol K).
    pub cv_j_molk: [f64; SLOTS],
    /// Molar mass in kg/mol.
    pub molar_mass_kg_mol: [f64; SLOTS],
    /// 1 for species with a partial pressure, 0 for aerosols.
    pub pressure_weight: [f64; SLOTS],
    /// Molecular diffusivity in m2/s.
    pub diffusivity_m2_s: [f64; SLOTS],
}

impl GasTables {
    /// Builds the tables from the registry.
    pub fn new(gases: &GasRegistry) -> Self {
        let mut t = Self {
            count: gases.len(),
            names: Vec::new(),
            cp_j_molk: [0.0; SLOTS],
            cv_j_molk: [0.0; SLOTS],
            molar_mass_kg_mol: [0.0; SLOTS],
            pressure_weight: [0.0; SLOTS],
            diffusivity_m2_s: [0.0; SLOTS],
        };
        for (id, g) in gases.iter() {
            let i = id.index();
            t.names.push(g.name.clone());
            t.cp_j_molk[i] = f64::from(g.cp_j_molk);
            t.cv_j_molk[i] = g.cv_j_molk();
            t.molar_mass_kg_mol[i] = g.molar_mass_kg_mol();
            t.pressure_weight[i] = f64::from(u8::from(g.kind == GasKind::Gas));
            t.diffusivity_m2_s[i] = f64::from(g.diffusivity_m2_s);
        }
        t
    }

    /// The uniform block of the kernels: for each of cp, cv, molar mass, pressure weight and
    /// diffusivity the low and the high half of the species slots as a vec4 (10 vec4s).
    pub fn uniform_block(&self) -> [[f32; 4]; 10] {
        let mut out = [[0.0f32; 4]; 10];
        let columns = [
            &self.cp_j_molk,
            &self.cv_j_molk,
            &self.molar_mass_kg_mol,
            &self.pressure_weight,
            &self.diffusivity_m2_s,
        ];
        for (k, column) in columns.iter().enumerate() {
            for i in 0..SLOTS {
                out[2 * k + i / 4][i % 4] = column[i] as f32;
            }
        }
        out
    }

    /// The slot of the species called `name`.
    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }
}

/// State of one cell: amounts in umol per species and energy in mJ.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CellState {
    /// Amount per species in umol.
    pub moles: [u32; SLOTS],
    /// Internal energy of the gas in mJ.
    pub energy: u32,
}

/// One level of the ambient table as the kernels read it: `[p_pa, t_k, rho_kg_m3, n_umol_m3,
/// c_0 .. c_7 (umol/m3), 0, 0, 0, 0]`.
pub type AmbientLevel = [f32; 16];

/// The reservoir outside the window: a hydrostatic standard atmosphere of fixed composition.
#[derive(Clone, Debug)]
pub struct Ambient {
    cfg: AmbientConfig,
    /// Mole fractions per slot.
    x: [f64; SLOTS],
    /// The composition the ambient was made with (what `set_conditions` scales from).
    x_base: [f64; SLOTS],
    mean_molar_mass_kg_mol: f64,
    cv_mean_j_molk: f64,
    tables: GasTables,
}

impl Ambient {
    /// `mole_fractions` has one entry per species (from `GasRegistry::mole_fractions`).
    pub fn new(cfg: AmbientConfig, tables: &GasTables, mole_fractions: &[f64]) -> Self {
        let mut x = [0.0; SLOTS];
        for (slot, &f) in x.iter_mut().zip(mole_fractions) {
            *slot = f;
        }
        let mean_molar_mass_kg_mol = (0..SLOTS).map(|i| x[i] * tables.molar_mass_kg_mol[i]).sum();
        let cv_mean_j_molk = (0..SLOTS).map(|i| x[i] * tables.cv_j_molk[i]).sum();
        Self {
            cfg,
            x,
            x_base: x,
            mean_molar_mass_kg_mol,
            cv_mean_j_molk,
            tables: tables.clone(),
        }
    }

    /// Changes the sea-level temperature (the climate's air of the day) and, with `vapour`
    /// `(slot, mole fraction)`, the share of one species (the water vapour of the humidity); the
    /// other species keep their proportions as the base composition had them.
    pub fn set_conditions(&mut self, sea_level_temperature_k: f64, vapour: Option<(usize, f64)>) {
        self.cfg.sea_level_temperature_k = sea_level_temperature_k;
        self.x = self.x_base;
        if let Some((slot, fraction)) = vapour
            && slot < SLOTS
        {
            let others: f64 = (0..SLOTS)
                .filter(|&i| i != slot)
                .map(|i| self.x_base[i])
                .sum();
            let fraction = fraction.clamp(0.0, 0.5);
            let scale = if others > 0.0 {
                (1.0 - fraction) / others
            } else {
                0.0
            };
            for i in 0..SLOTS {
                self.x[i] = if i == slot {
                    fraction
                } else {
                    self.x_base[i] * scale
                };
            }
        }
        self.mean_molar_mass_kg_mol = (0..SLOTS)
            .map(|i| self.x[i] * self.tables.molar_mass_kg_mol[i])
            .sum();
        self.cv_mean_j_molk = (0..SLOTS)
            .map(|i| self.x[i] * self.tables.cv_j_molk[i])
            .sum();
    }

    /// The configuration.
    pub fn config(&self) -> &AmbientConfig {
        &self.cfg
    }

    /// Mole fraction of the species in slot `i`.
    pub fn mole_fraction(&self, i: usize) -> f64 {
        self.x[i]
    }

    /// Altitude above sea level in metres of the world height `y_m`.
    pub fn altitude_m(&self, y_m: f64) -> f64 {
        y_m - self.cfg.sea_level_y_m
    }

    /// Temperature in K at the world height `y_m`.
    pub fn temperature_k(&self, y_m: f64) -> f64 {
        self.cfg.sea_level_temperature_k - self.cfg.lapse_k_m * self.altitude_m(y_m)
    }

    /// Pressure in Pa at the world height `y_m`: the barometric formula of the standard
    /// atmosphere (ISA, ISO 2533), isothermal when the lapse rate is 0.
    pub fn pressure_pa(&self, y_m: f64) -> f64 {
        let h = self.altitude_m(y_m);
        let (p0, t0, l) = (
            self.cfg.sea_level_pressure_pa,
            self.cfg.sea_level_temperature_k,
            self.cfg.lapse_k_m,
        );
        let gm_r = GRAVITY_M_S2 * self.mean_molar_mass_kg_mol / GAS_CONSTANT_J_MOLK;
        if l > 0.0 {
            p0 * (1.0 - l * h / t0).powf(gm_r / l)
        } else {
            p0 * (-gm_r * h / t0).exp()
        }
    }

    /// Density in kg/m3 at the world height `y_m`.
    pub fn density_kg_m3(&self, y_m: f64) -> f64 {
        self.pressure_pa(y_m) * self.mean_molar_mass_kg_mol
            / (GAS_CONSTANT_J_MOLK * self.temperature_k(y_m))
    }

    /// The table entry for the world height `y_m`.
    pub fn level(&self, y_m: f64) -> AmbientLevel {
        let (p, t) = (self.pressure_pa(y_m), self.temperature_k(y_m));
        let n_umol_m3 = p / (GAS_CONSTANT_J_MOLK * t) / MOLE_UNIT_MOL;
        let mut out = [0.0f32; 16];
        out[0] = p as f32;
        out[1] = t as f32;
        out[2] = (p * self.mean_molar_mass_kg_mol / (GAS_CONSTANT_J_MOLK * t)) as f32;
        out[3] = n_umol_m3 as f32;
        for i in 0..SLOTS {
            out[4 + i] = (self.x[i] * n_umol_m3) as f32;
        }
        out
    }

    /// The state of a cell of `gas_voxels` gas voxels at the world height `y_m` (its centre) when
    /// it holds ambient air: `n = P V / (R T)` split by the mole fractions, energy `T sum(n cv)`.
    /// Amounts are rounded to the unit and saturate at the `u32` range.
    pub fn fill(&self, y_m: f64, gas_voxels: u32) -> CellState {
        let (p, t) = (self.pressure_pa(y_m), self.temperature_k(y_m));
        let v = f64::from(gas_voxels) * VOXEL_VOLUME_M3;
        let n_tot_umol = p * v / (GAS_CONSTANT_J_MOLK * t) / MOLE_UNIT_MOL;
        let mut s = CellState::default();
        let mut cv_sum = 0.0;
        for i in 0..SLOTS {
            let n = (self.x[i] * n_tot_umol)
                .round()
                .clamp(0.0, f64::from(u32::MAX));
            s.moles[i] = n as u32;
            cv_sum += n * MOLE_UNIT_MOL * self.tables.cv_j_molk[i];
        }
        s.energy = (t * cv_sum / ENERGY_UNIT_J)
            .round()
            .clamp(0.0, f64::from(u32::MAX)) as u32;
        s
    }

    /// Mean molar heat capacity at constant volume of the ambient air in J/(mol K).
    pub fn cv_mean_j_molk(&self) -> f64 {
        self.cv_mean_j_molk
    }

    /// Mean molar mass of the ambient air in kg/mol.
    pub fn mean_molar_mass_kg_mol(&self) -> f64 {
        self.mean_molar_mass_kg_mol
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_data::MaterialRegistry;

    fn ambient() -> (GasTables, Ambient) {
        let gases = GasRegistry::load_bundled().expect("gases");
        let materials = MaterialRegistry::load_bundled().expect("materials");
        let air = materials
            .get(materials.id_of("air").expect("air"))
            .expect("air");
        let x = gases.mole_fractions(air).expect("composition");
        let tables = GasTables::new(&gases);
        let a = Ambient::new(AmbientConfig::default(), &tables, &x);
        (tables, a)
    }

    #[test]
    fn standard_atmosphere_values() {
        let (_, a) = ambient();
        let sea = a.config().sea_level_y_m;
        assert!((a.pressure_pa(sea) - 101_325.0).abs() < 1e-6);
        assert!((a.temperature_k(sea + 1000.0) - 281.5).abs() < 1e-9);
        // ISA: 89 875 Pa at 1 km (T0 = 288.15 K); with 288 K and our mean molar mass within 0.5 %.
        let p1k = a.pressure_pa(sea + 1000.0);
        assert!((p1k - 89_875.0).abs() / 89_875.0 < 0.005, "{p1k}");
        // Density at sea level about 1.225 kg/m3.
        assert!((a.density_kg_m3(sea) - 1.225).abs() < 0.02);
    }

    #[test]
    fn fill_matches_the_ideal_gas_law() {
        let (tables, a) = ambient();
        let y = a.config().sea_level_y_m + 10.0;
        let s = a.fill(y, 512);
        let n_tot: f64 = s.moles.iter().map(|&n| f64::from(n)).sum::<f64>() * MOLE_UNIT_MOL;
        let t = a.temperature_k(y);
        let p = n_tot * GAS_CONSTANT_J_MOLK * t / (512.0 * VOXEL_VOLUME_M3);
        assert!((p / a.pressure_pa(y) - 1.0).abs() < 1e-6);
        // U = P V / (gamma - 1) with the mean cv: U = n cv T.
        let u = f64::from(s.energy) * ENERGY_UNIT_J;
        assert!((u / (n_tot * a.cv_mean_j_molk() * t) - 1.0).abs() < 1e-5);
        assert_eq!(tables.index_of("O2"), Some(1));
        // Oxygen is about a fifth of the air.
        let o2 = f64::from(s.moles[1]) * MOLE_UNIT_MOL / n_tot;
        assert!((o2 - 0.2095).abs() < 0.002);
    }
}
