//! Sediment channels: one per granular material, with the transport parameters derived from the
//! material data (grain size, density, porosity). The GPU kernels (`hydro_sediment.wgsl`) read
//! them from a small table.
//!
//! Formulas (all with SI units, no tuning constants):
//!
//! * relative grain density `s = rho_grain / rho_water` with `rho_grain = rho_bulk / (1 - n)`
//!   (porosity `n`); a material lighter than water (snow) has `s <= 1`, floats, and is never
//!   suspended;
//! * `D* = d [(s - 1) g / nu^2]^(1/3)`;
//! * settling velocity (Soulsby 1997, *Dynamics of marine sands*, eq. 100):
//!   `w_s = nu / d (sqrt(10.36^2 + 1.049 D*^3) - 10.36)`;
//! * critical Shields parameter (Soulsby and Whitehouse 1997):
//!   `theta_c = 0.30 / (1 + 1.2 D*) + 0.055 (1 - exp(-0.020 D*))`;
//! * transport (Meyer-Peter and Mueller 1948) `q_s = 8 (theta - theta_c)^1.5 sqrt((s - 1) g d^3)`
//!   per unit width, used by the kernel as the equilibrium transport.
//!
//! Cohesion of clay, silt and loam enters through the critical shear stress `tau_c` of the
//! material (`cw_data::Granular::critical_shear_stress_pa`) in both paths: the entrainment
//! threshold of the bed is `theta = max(theta_c, tau_c / ((rho_s - rho) g d))` (`theta_entrain`),
//! and bank faces erode at
//!
//! * face erosion rate (Partheniades form, Hanson and Simon 2001) `E = k_d (tau - tau_c)` with
//!   `k_d = 0.2 tau_c^-0.5` cm3/(N s) = `0.2e-6 tau_c^-0.5` m3/(N s), so there is no tuning
//!   constant.

use crate::HydroError;
use cw_core::ids::MaterialId;
use cw_data::{MaterialRegistry, Phase};
use cw_sim::units::GRAVITY_M_S2;

/// Most sediment channels (granular materials) the GPU state holds.
pub const MAX_CHANNELS: usize = 8;
/// Density of water in kg/m3.
pub const WATER_DENSITY_KG_M3: f64 = 1000.0;
/// Kinematic viscosity of water at 20 degrees C in m2/s.
pub const KINEMATIC_VISCOSITY_M2_S: f64 = 1.0e-6;
/// First bit of the cell flags that hold the depth of the soil store in mm (16 bits; the lateral
/// seepage derives the water table of a cell from it).
pub const SOIL_DEPTH_SHIFT: u32 = 16;
/// Bits of the cell flags that hold the surface channel plus one (0 = no erodible surface).
pub const SURFACE_CHANNEL_SHIFT: u32 = 8;

/// First bit of the cell flags that hold the root cohesion of the cell (7 bits, task D of M7a).
pub const ROOT_SHIFT: u32 = 1;
/// Mask of the root cohesion steps (after shifting by [`ROOT_SHIFT`]).
pub const ROOT_MASK: u32 = 127;
/// Pascals of root cohesion per step of the flag bits (0 to 25.4 kPa).
pub const ROOT_STEP_PA: f32 = 200.0;
/// Critical shear stress the roots add per Pa of root cohesion, in Pa/Pa: the shear strength
/// of root-permeated soil follows the root cohesion and the detachment resistance of the
/// surface follows the strength (Pollen and Simon 2005 find root-reinforced bank soil needing
/// 5 to 50 Pa more than bare soil; 10 kPa of roots add 10 Pa here, which nearly doubles the
/// 12 Pa of loam). The shader has the same constant per step (`ROOT_TAU_STEP_PA`).
pub const ROOT_TAU_PER_PA: f32 = 0.001;

/// The flag bits (already shifted) for `cohesion_pa` of root cohesion.
pub fn root_flag_bits(cohesion_pa: f32) -> u32 {
    let steps = (cohesion_pa / ROOT_STEP_PA)
        .round()
        .clamp(0.0, ROOT_MASK as f32) as u32;
    steps << ROOT_SHIFT
}

/// Critical shear stress in Pa that the root cohesion in the flag bits `flags` adds.
pub fn root_tau_pa(flags: u32) -> f32 {
    ((flags >> ROOT_SHIFT) & ROOT_MASK) as f32 * ROOT_STEP_PA * ROOT_TAU_PER_PA
}

/// `vec4`s per channel in the table of the kernels.
pub const TABLE_VECS_PER_CHANNEL: usize = 3;

/// Transport parameters of one granular material.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Channel {
    /// The material.
    pub material: MaterialId,
    /// Median grain diameter `d50` in m.
    pub diameter_m: f64,
    /// Grain density over water density `s`.
    pub relative_density: f64,
    /// Porosity of the bed material.
    pub porosity: f64,
    /// Settling velocity in m/s (0 for a material that does not sink).
    pub settling_m_s: f64,
    /// Critical Shields parameter.
    pub theta_c: f64,
    /// Tangent of the angle of repose of the material (the largest bed slope erosion digs).
    pub repose_tan: f64,
    /// Critical shear stress of bank faces in Pa.
    pub critical_shear_pa: f64,
    /// Shields parameter below which the *bed* of this material does not move: the larger of
    /// the Shields threshold `theta_c` and the one that belongs to the critical shear stress of
    /// the material, `tau_c / ((rho_s - rho) g d)`, so the face and bed paths agree (cohesive
    /// soil resists the bed as it resists the face).
    pub theta_entrain: f64,
    /// Detachment coefficient `k_d = 0.2e-6 tau_c^-0.5` of the face erosion in m3/(N s).
    pub detachment_m3_n_s: f64,
    /// Whether the material takes part (it is heavier than water).
    pub active: bool,
}

impl Channel {
    /// The channel of a granular material of bulk density `density_kg_m3`, porosity, grain
    /// diameter `d50`, angle of repose `repose_deg` and critical shear stress of faces
    /// `critical_shear_pa`.
    pub fn new(
        material: MaterialId,
        density_kg_m3: f64,
        porosity: f64,
        diameter_m: f64,
        repose_deg: f64,
        critical_shear_pa: f64,
    ) -> Self {
        let grain = density_kg_m3 / (1.0 - porosity);
        let s = grain / WATER_DENSITY_KG_M3;
        let active = s > 1.0 && diameter_m > 0.0;
        let (settling, theta_c) = if active {
            let nu = KINEMATIC_VISCOSITY_M2_S;
            let d_star = diameter_m * ((s - 1.0) * GRAVITY_M_S2 / (nu * nu)).cbrt();
            (
                nu / diameter_m * ((10.36f64 * 10.36 + 1.049 * d_star.powi(3)).sqrt() - 10.36),
                0.30 / (1.0 + 1.2 * d_star) + 0.055 * (1.0 - (-0.020 * d_star).exp()),
            )
        } else {
            (0.0, f64::INFINITY)
        };
        Self {
            material,
            diameter_m,
            relative_density: s,
            porosity,
            settling_m_s: settling,
            theta_c,
            repose_tan: repose_deg.to_radians().tan(),
            critical_shear_pa,
            theta_entrain: if active {
                theta_c.max(
                    critical_shear_pa
                        / ((s - 1.0) * WATER_DENSITY_KG_M3 * GRAVITY_M_S2 * diameter_m),
                )
            } else {
                f64::INFINITY
            },
            detachment_m3_n_s: 0.2e-6 / critical_shear_pa.sqrt(),
            active,
        }
    }

    /// Shear velocity-free MPM transport per unit width (m^2/s of solids) at Shields parameter
    /// `theta`.
    pub fn mpm_transport_m2_s(&self, theta: f64) -> f64 {
        if !self.active || theta <= self.theta_c {
            return 0.0;
        }
        8.0 * (theta - self.theta_c).powf(1.5)
            * ((self.relative_density - 1.0) * GRAVITY_M_S2 * self.diameter_m.powi(3)).sqrt()
    }

    /// Shields parameter of a flow of depth `h_m` and discharge per unit width `q_m2_s` over
    /// this material with Manning roughness `n`: `tau = rho g n^2 q^2 / h^(7/3)` over
    /// `(rho_s - rho) g d`.
    pub fn shields(&self, manning_n: f64, h_m: f64, q_m2_s: f64) -> f64 {
        manning_n * manning_n * q_m2_s * q_m2_s
            / ((self.relative_density - 1.0) * self.diameter_m * h_m.powf(7.0 / 3.0))
    }
}

/// The channels of a registry: every granular material, in material id order.
#[derive(Clone, Debug)]
pub struct SedimentParams {
    channels: Vec<Channel>,
    /// Channel plus one per material index (0 = not a channel).
    lookup: Vec<u8>,
}

impl SedimentParams {
    /// Reads the granular materials of the registry; fails if there are more than
    /// [`MAX_CHANNELS`].
    pub fn new(registry: &MaterialRegistry) -> Result<Self, HydroError> {
        let n = registry
            .iter()
            .map(|(id, _)| id.index() + 1)
            .max()
            .unwrap_or(0);
        let mut channels = Vec::new();
        let mut lookup = vec![0u8; n];
        for (id, m) in registry.iter() {
            if m.phase != Phase::Granular {
                continue;
            }
            let Some(g) = &m.granular else {
                continue;
            };
            if channels.len() == MAX_CHANNELS {
                return Err(HydroError::Readback(format!(
                    "more than {MAX_CHANNELS} granular materials: the sediment state has {MAX_CHANNELS} channels"
                )));
            }
            channels.push(Channel::new(
                id,
                f64::from(m.density_kg_m3),
                f64::from(g.porosity),
                f64::from(g.grain_diameter_m),
                f64::from(g.angle_of_repose_deg),
                f64::from(g.critical_shear_stress_pa),
            ));
            lookup[id.index()] = channels.len() as u8;
        }
        Ok(Self { channels, lookup })
    }

    /// The channels, in index order.
    pub fn channels(&self) -> &[Channel] {
        &self.channels
    }

    /// Number of channels.
    pub fn len(&self) -> usize {
        self.channels.len()
    }

    /// Whether there are no channels.
    pub fn is_empty(&self) -> bool {
        self.channels.is_empty()
    }

    /// Channel index of a material, `None` if it is not granular.
    pub fn channel_of(&self, material: MaterialId) -> Option<usize> {
        match self.lookup.get(material.index()) {
            Some(&c) if c > 0 => Some(usize::from(c) - 1),
            _ => None,
        }
    }

    /// The material of channel `index`.
    pub fn material(&self, index: usize) -> Option<MaterialId> {
        self.channels.get(index).map(|c| c.material)
    }

    /// The table the kernels read: per channel `(d, s - 1, w_s, theta_entrain)`, then
    /// `(1 - n, sqrt((s - 1) g d^3), active, tan(angle of repose))`, then `(tau_c, k_d, 0, 0)`.
    pub fn gpu_table(&self) -> Vec<[f32; 4]> {
        let mut t = Vec::with_capacity(TABLE_VECS_PER_CHANNEL * MAX_CHANNELS);
        for c in &self.channels {
            let sm1 = (c.relative_density - 1.0).max(0.0);
            t.push([
                c.diameter_m as f32,
                sm1 as f32,
                c.settling_m_s as f32,
                if c.active {
                    c.theta_entrain as f32
                } else {
                    1.0e30
                },
            ]);
            t.push([
                (1.0 - c.porosity) as f32,
                (sm1 * GRAVITY_M_S2 * c.diameter_m.powi(3)).sqrt() as f32,
                if c.active { 1.0 } else { 0.0 },
                c.repose_tan as f32,
            ]);
            t.push([
                c.critical_shear_pa as f32,
                c.detachment_m3_n_s as f32,
                0.0,
                0.0,
            ]);
        }
        t.resize(TABLE_VECS_PER_CHANNEL * MAX_CHANNELS, [0.0; 4]);
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_bits_round_trip_and_raise_tau_by_a_tenth_of_a_percent_of_the_cohesion() {
        assert_eq!(root_flag_bits(0.0), 0);
        let bits = root_flag_bits(10_000.0);
        assert_eq!(bits & 1, 0, "bit 0 is the blocked flag");
        assert!((root_tau_pa(bits) - 10.0).abs() < 1e-4);
        // The ceiling of the field (20 kPa) and anything above saturates at 127 steps.
        assert!((root_tau_pa(root_flag_bits(20_000.0)) - 20.0).abs() < 1e-4);
        assert_eq!(root_flag_bits(1.0e9), 127 << ROOT_SHIFT);
        // The bits stay clear of the surface channel (8..12) and the soil depth (16..32).
        assert_eq!(root_flag_bits(1.0e9) & !0xFE, 0);
    }

    fn registry() -> MaterialRegistry {
        MaterialRegistry::load_bundled().expect("bundled materials")
    }

    #[test]
    fn channels_follow_the_granular_materials() {
        let reg = registry();
        let p = SedimentParams::new(&reg).expect("params");
        let granular = reg
            .iter()
            .filter(|(_, m)| m.phase == Phase::Granular)
            .count();
        assert_eq!(p.len(), granular);
        assert!(p.len() <= MAX_CHANNELS);
        for (i, c) in p.channels().iter().enumerate() {
            assert_eq!(p.channel_of(c.material), Some(i));
        }
        let water = reg.id_of("water").expect("water");
        assert_eq!(p.channel_of(water), None);
    }

    #[test]
    fn settling_and_threshold_match_published_values() {
        // Quartz sand of 0.4 mm: w_s about 5 cm/s (Soulsby 1997 table), theta_c about 0.035.
        let sand = Channel::new(
            MaterialId::from_index(1).expect("id"),
            1600.0,
            0.4,
            4.0e-4,
            34.0,
            1.0,
        );
        assert!(
            (sand.settling_m_s - 0.05).abs() < 0.015,
            "{}",
            sand.settling_m_s
        );
        assert!((sand.theta_c - 0.035).abs() < 0.01, "{}", sand.theta_c);
        // Gravel of 1 cm: theta_c tends to 0.055.
        let gravel = Channel::new(
            MaterialId::from_index(2).expect("id"),
            1700.0,
            0.36,
            1.0e-2,
            34.0,
            1.0,
        );
        assert!((gravel.theta_c - 0.055).abs() < 0.005, "{}", gravel.theta_c);
        assert!(gravel.settling_m_s > 0.3 && gravel.settling_m_s < 0.6);
        // Clay of 1 um settles at the Stokes rate, about 1e-6 m/s.
        let clay = Channel::new(
            MaterialId::from_index(3).expect("id"),
            1800.0,
            0.32,
            1.0e-6,
            34.0,
            1.0,
        );
        assert!(clay.settling_m_s > 1.0e-7 && clay.settling_m_s < 1.0e-5);
        // Snow is lighter than water.
        let snow = Channel::new(
            MaterialId::from_index(4).expect("id"),
            300.0,
            0.67,
            1.0e-3,
            34.0,
            1.0,
        );
        assert!(!snow.active);
    }

    #[test]
    fn repose_limit_follows_the_material() {
        let reg = registry();
        let p = SedimentParams::new(&reg).expect("params");
        let table = p.gpu_table();
        for (i, c) in p.channels().iter().enumerate() {
            let g = reg
                .get(c.material)
                .and_then(|m| m.granular.as_ref())
                .expect("granular");
            let expect = f64::from(g.angle_of_repose_deg).to_radians().tan();
            assert!((f64::from(table[TABLE_VECS_PER_CHANNEL * i + 1][3]) - expect).abs() < 1.0e-5);
        }
        // gravel stands steeper than sand
        let tan = |name: &str| {
            let id = reg.id_of(name).expect("material");
            p.channels()[p.channel_of(id).expect("channel")].repose_tan
        };
        assert!(tan("gravel") > tan("sand"));
    }

    #[test]
    fn cohesionless_face_stress_agrees_with_the_shields_stress() {
        // Sand and gravel use the Shields stress of the bed path for their faces too, so that
        // the two erosion paths agree: tau_c = theta_c (rho_s - rho) g d.
        let reg = registry();
        let p = SedimentParams::new(&reg).expect("params");
        for name in ["sand", "gravel"] {
            let c = p.channels()[p.channel_of(reg.id_of(name).expect("id")).expect("channel")];
            let shields = c.theta_c
                * (c.relative_density - 1.0)
                * WATER_DENSITY_KG_M3
                * GRAVITY_M_S2
                * c.diameter_m;
            assert!(
                (c.critical_shear_pa - shields).abs() < 0.05 * shields,
                "{name}: {} Pa vs Shields {shields} Pa",
                c.critical_shear_pa
            );
            // k_d = 0.2 tau_c^-0.5 cm3/(N s)
            let kd_cm3 = c.detachment_m3_n_s * 1.0e6;
            assert!((kd_cm3 - 0.2 / c.critical_shear_pa.sqrt()).abs() < 1.0e-9);
        }
        // Cohesive soil resists more than the loose grains of the same size would.
        let tau = |n: &str| p.channels()[p.channel_of(reg.id_of(n).expect("id")).expect("c")];
        assert!(tau("loam").critical_shear_pa > 10.0 * tau("sand").critical_shear_pa);
    }

    #[test]
    fn mpm_vanishes_at_the_threshold() {
        let sand = Channel::new(
            MaterialId::from_index(1).expect("id"),
            1600.0,
            0.4,
            4.0e-4,
            34.0,
            1.0,
        );
        assert_eq!(sand.mpm_transport_m2_s(sand.theta_c), 0.0);
        assert!(sand.mpm_transport_m2_s(2.0 * sand.theta_c) > 0.0);
    }
}
