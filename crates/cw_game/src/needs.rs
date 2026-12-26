//! The needs of the player: breathing, body heat, body water and the health they feed (M6 task C,
//! ADR 0006).
//!
//! The model is plain arithmetic on the state of [`Needs`] and the constants of
//! [`NeedsParams`], which come from `assets/data/player.ron` and the registries; it knows the
//! world only through what it is handed ([`AirSense`], the outcome of its last air request) and
//! what it asks of it ([`AirRequest`]).
//!
//! # What crosses into the world is an integer, and is booked
//!
//! The body keeps **integer buffers** for everything it owes the air (CO2 in umol, vapour as a
//! water mass in `W`, heat in mJ) and for what it has asked for and not yet got. A request that
//! the atmosphere (`cw_sim::AirPort`) applies moves exactly the amounts in it; one it refuses
//! goes back into the buffers. Fractions of a unit are carried, never dropped. So the oxygen,
//! CO2 and water the body exchanges with the air and the heat it loses are exact against the
//! atmosphere's ledger, and the water store, the bladder, the vapour owed and the water in
//! flight to the world sum to the water the body has taken in, minus what the world holds.
//!
//! # The model
//!
//! - **Metabolic rate** `M = rate_per_kg x mass x activity factor`, plus shivering. Oxygen use is
//!   `M / (oxycaloric J per mol)`, carbon dioxide `RQ` times that.
//! - **O2 store.** Burnt every tick; refilled from the air through the lungs: the uptake wanted
//!   is `eps x (use + deficit / tau)` with `eps` the partial-pressure ramp of the data (full
//!   above `o2_pressure_full_pa`, none below `o2_pressure_min_pa`) and zero with the head under
//!   water or in rock. A tick in which the store cannot pay the use is hypoxia. Without an
//!   atmosphere the lungs breathe the standard air of the data, which never runs out.
//! - **Core temperature.** `C dT/dt = M - Q_dry - Q_evaporation - heat of the gases given` plus
//!   the sensible energy of the oxygen taken in. `Q_dry = U (T_core - T_air)` with the
//!   conductance of the tissue, the clothing and the still-air surface in series; shivering and
//!   sweating are proportional controllers around the set point. Everything the body loses that
//!   is not latent heat of vapour goes into the head cell's gas, in mJ, through the port.
//! - **Exposure** (R11 stage 3, constants in the `exposure` section). The clothes hold rain and
//!   the water one stood in; soaked they insulate less. Their surface sits between two
//!   resistances, tissue with clothing and the air (which wind lowers), so what a fire puts on
//!   the surface and what drying takes from it reach the core in the share `R_air / R_total`.
//!   A fire warms only a body below its set point: one turns away before it gets too hot.
//! - **Water.** The reserve drains through breath, sweat and insensible loss and the basal
//!   urine, all at physical rates times the day length factor, which a test sets to 1. Only the
//!   physical evaporation goes to the air as vapour (air and heat are physical, decision 1);
//!   the game-time rest of it and the urine go to the bladder as liquid. Drinking and voiding
//!   are in [`crate::water`].
//! - **Food** (task D). What the body burns comes from the **gut** (food eaten, per material in
//!   milligrams) and, when the gut is empty, from the **energy store** (joules; the body's own
//!   reserve). Both burn through the general respiration rule of `reactions.ron`
//!   (`cw_data::Respiration`): per kilogram, the food's elements give the CO2, the H2O, the
//!   oxygen needed and the residue, and the heat is its `food_energy_j_kg`. The energy the
//!   metabolism draws is the **physical** `M x dt`: food burns at the physical metabolic rate,
//!   so every mole of oxygen it takes comes from the head cell and every mole of CO2, every drop
//!   of vapour and every joule of heat goes back through the air port, booked in the
//!   atmosphere's ledger exactly as breathing is. No gas leaves the books. The gut pays first,
//!   in id order, then the store. What the gut holds beyond that is absorbed into the store at
//!   `absorption_w` while the store has room (the food's mass goes to the body, its
//!   undigestible part to the residue). Starving (store and gut empty) does damage, and the
//!   body burns its own tissue at the reserve's composition: the metabolism, the heat and the
//!   oxygen use go on (`NeedsTotals::tissue_burnt_mg`).
//! - **The stores are scaled, not the rates** (user decision after the review of task D). To
//!   keep a game day's hunger at the day length factor `F` (36), the energy store, the gut
//!   capacity, the absorption rate and the waste-pile threshold of `player.ron` (physical
//!   values, with their sources) are divided by `F` in [`NeedsParams::new`]: a full store
//!   lasts as many game days as the physical store lasts real days, and a berry is worth what
//!   it really is (2.39 MJ/kg) and covers `F` times more of a game day. The water reserve keeps
//!   its game-time drain (see the water bullet); metabolic water is physical and simply goes to
//!   the reserve.
//! - **Damage** per second from data for each hazard; see [`Hazard`].
//!
//! # Limits (documented, not hidden)
//!
//! The reserve is a body mass that is burnt and never replaced by anything but absorbed food:
//! it is booked as `reserve_burnt_mg` (a body mass) and the mass of the food that was absorbed
//! as `absorbed_mg`, with no element-by-element account of the absorption. The latent heat of
//! the water the body evaporates is carried off by the vapour and not booked in the cell's
//! energy (`NeedsTotals::latent_j` counts it). Immersion soaks the clothes but does not itself
//! change the heat loss.
//!
//! The water in the clothes is outside the water ledger of the world: neither the rain that
//! falls nor the vapour of the air misses it (`wetted_mg = dried_mg + wet_mg` in the body's own
//! books). The warmth of a fire is a gift to the body (`fire_heat_j`): what the fire gives to its
//! own air is in the books of the atmosphere and is not reduced by it.

use crate::exposure::Exposure;
use cw_core::ids::MaterialId;
use cw_data::{
    GasKind, GasRegistry, MaterialRegistry, NeedsData, Phase, PlayerData, ReactionRegistry,
    Stoichiometry,
};
use cw_sim::units::{FULL_FILL, VOXEL_SIZE_M64, W_PER_FILL};
use cw_sim::{AIR_SLOTS, AirOutcome, AirRequest, AirView};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

/// Gas constant in J/(mol K) (CODATA 2018), for the partial pressures of the head cell.
const GAS_CONSTANT_J_MOLK: f64 = cw_data::GAS_CONSTANT_J_MOLK;
/// Residue the body holds until it is this much (mg) at physical scale, then it is dropped at
/// the feet as waste; the threshold of a game is this over the day length factor.
pub const WASTE_DROP_PHYSICAL_MG: u64 = 20_000;
/// Seconds in a day.
const DAY_S: f64 = 86_400.0;
/// 1 clo in m2 K/W (Gagge 1941).
const CLO_M2K_W: f64 = 0.155;
/// Core temperature is kept within these bounds so that a bug elsewhere cannot make the body
/// run away numerically (K).
const CORE_BOUNDS_K: (f64, f64) = (273.15, 330.0);
/// Ticks without a delivery after which the owed buffers are dropped (and counted), when an
/// atmosphere is attached but never accepts the request (the head is outside its window).
const UNDELIVERED_LIMIT_TICKS: u32 = 400;

/// Why the needs cannot be built.
#[derive(Debug, Error, PartialEq)]
pub enum NeedsError {
    /// A species of `player.ron` is not in `gases.ron`.
    #[error("player.ron names the gas species `{0}`, which gases.ron does not have")]
    UnknownSpecies(String),
    /// The smoke species must be an aerosol.
    #[error("player.ron: the smoke species `{0}` is not an aerosol")]
    SmokeNotAerosol(String),
    /// A toxin species must be a gas.
    #[error("player.ron: the toxin `{0}` is not a gas")]
    ToxinNotGas(String),
    /// No liquid material is tagged `water`.
    #[error("no liquid material is tagged `water`")]
    NoWater,
    /// `reactions.ron` has no respiration rule.
    #[error("reactions.ron has no respiration rule")]
    NoRespiration,
    /// The respiration rule's species are not the ones the lungs exchange.
    #[error("the respiration rule must use the oxygen, carbon dioxide and vapour of player.ron")]
    RespirationSpecies,
    /// A food or the reserve has no stoichiometry (the loader should have caught a food).
    #[error("`{0}` cannot be burnt by the respiration rule: {1}")]
    Food(String, String),
}

/// What burning one milligram of a food (or of the body's reserve) takes and gives, from the
/// respiration rule and the material's elements. Amounts per milligram: mol per kg is umol per
/// mg, so the numbers are those of `cw_data::Stoichiometry`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FoodSpec {
    /// Heat released in J per mg.
    pub energy_j_mg: f64,
    /// Oxygen taken in umol per mg.
    pub o2_umol_mg: f64,
    /// CO2 given in umol per mg.
    pub co2_umol_mg: f64,
    /// Water given in umol per mg (the hydrogen of the food, with the water it holds).
    pub h2o_umol_mg: f64,
    /// Mass not burnt, returned as residue, in mg per mg.
    pub residue_mg_mg: f64,
    /// Carbon in the food in umol per mg.
    pub carbon_umol_mg: f64,
    /// Hydrogen in the food in umol per mg.
    pub hydrogen_umol_mg: f64,
    /// Oxygen atoms in the food in umol per mg.
    pub oxygen_umol_mg: f64,
}

impl From<&Stoichiometry> for FoodSpec {
    fn from(s: &Stoichiometry) -> Self {
        Self {
            energy_j_mg: s.energy_j / 1.0e6,
            o2_umol_mg: s.oxidiser_mol,
            co2_umol_mg: s.carbon_product_mol,
            h2o_umol_mg: s.hydrogen_product_mol,
            residue_mg_mg: s.residue_kg,
            carbon_umol_mg: s.carbon_mol,
            hydrogen_umol_mg: s.hydrogen_mol,
            oxygen_umol_mg: s.oxygen_mol,
        }
    }
}

/// What the body is doing, which sets the metabolic rate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Activity {
    /// Standing, looking.
    #[default]
    Idle,
    /// Walking.
    Walking,
    /// Sprinting.
    Sprinting,
    /// Digging.
    Digging,
    /// Swimming.
    Swimming,
}

/// What hurts the player: the sources of damage, each with a rate in the data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Hazard {
    /// The O2 store cannot pay the oxygen use (suffocation, drowning, thin air).
    Hypoxia,
    /// A toxic gas in the air (CO2, CO).
    Toxic,
    /// Smoke in the air.
    Smoke,
    /// Core temperature below the hypothermia limit.
    Cold,
    /// Core temperature above the hyperthermia limit.
    Heat,
    /// The water reserve is empty.
    Thirst,
    /// Hot air or touching a burning voxel.
    Burning,
    /// A fall.
    Fall,
    /// A body that hit the player.
    Impact,
    /// A body that pins the player.
    Crush,
    /// The energy store is empty and the gut too.
    Hunger,
}

/// Number of [`Hazard`]s.
pub const HAZARDS: usize = 11;

impl Hazard {
    /// Index into the damage arrays.
    pub const fn index(self) -> usize {
        self as usize
    }

    /// All hazards in index order.
    pub const ALL: [Hazard; HAZARDS] = [
        Hazard::Hypoxia,
        Hazard::Toxic,
        Hazard::Smoke,
        Hazard::Cold,
        Hazard::Heat,
        Hazard::Thirst,
        Hazard::Burning,
        Hazard::Fall,
        Hazard::Impact,
        Hazard::Crush,
        Hazard::Hunger,
    ];

    /// A word for the HUD and the log.
    pub const fn label(self) -> &'static str {
        match self {
            Hazard::Hypoxia => "suffocation",
            Hazard::Toxic => "poisonous air",
            Hazard::Smoke => "smoke",
            Hazard::Cold => "cold",
            Hazard::Heat => "heat",
            Hazard::Thirst => "thirst",
            Hazard::Burning => "burns",
            Hazard::Fall => "a fall",
            Hazard::Impact => "a blow",
            Hazard::Crush => "being crushed",
            Hazard::Hunger => "hunger",
        }
    }
}

/// The constants of the needs model: the data and what the registries add to it.
#[derive(Clone, Debug)]
pub struct NeedsParams {
    /// The `needs` section of `player.ron`.
    pub data: NeedsData,
    /// Body mass in kg.
    pub body_mass_kg: f64,
    /// Metabolic rate of sprinting as a multiple of walking's.
    pub sprint_energy_mult: f32,
    /// Day length factor of the water mass flows (86400 s / day length; 1 in a test).
    pub game_time_factor: f64,
    /// Gas slot of oxygen.
    pub slot_o2: usize,
    /// Gas slot of carbon dioxide.
    pub slot_co2: usize,
    /// Gas slot of water vapour.
    pub slot_vapour: usize,
    /// Molar heat capacity at constant volume by slot in J/(mol K).
    pub cv_j_molk: [f64; AIR_SLOTS],
    /// Molar mass by slot in kg/mol.
    pub molar_mass_kg_mol: [f64; AIR_SLOTS],
    /// Toxins: slot, threshold in Pa, damage in hp/s per Pa.
    toxins: Vec<(usize, f64, f64)>,
    /// Smoke: slot, threshold in kg/m3, damage in hp/s per kg/m3.
    smoke: (usize, f64, f64),
    /// The O2 store when full, in umol.
    pub o2_store_full_umol: u64,
    /// The liquid water material.
    pub water_material: MaterialId,
    /// `W` per kg of water (a full voxel is `255 x 6250` W).
    pub w_per_kg: f64,
    /// Vapour is exchanged in lumps of this many `W` ...
    pub lump_w: u64,
    /// ... which are this many umol of vapour (one fill step of a voxel reduced by their gcd, so
    /// that the mass is the same on both sides exactly).
    pub lump_umol: u64,
    /// The water reserve when full, in `W`.
    pub reserve_w: u64,
    /// The bladder is emptied at this many `W`.
    pub bladder_void_w: u64,
    /// Heat capacity of the body in J/K.
    pub heat_capacity_j_k: f64,
    /// Whole-body conductance from the core to still air with dry clothes in W/K.
    pub conductance_w_k: f64,
    /// Foods served warm: heat capacity in J/(mg K) and temperature in K.
    served: BTreeMap<MaterialId, (f64, f64)>,
    /// Water the clothes hold when soaked, in mg.
    pub soaked_mg: u64,
    /// Raw food roasted at a time, in mg.
    pub roast_mg: u64,
    /// The foods: what each food material takes and gives when burnt (by material id).
    pub foods: BTreeMap<MaterialId, FoodSpec>,
    /// What the body's own reserve takes and gives when burnt.
    pub reserve: FoodSpec,
    /// The material the residue of burning is returned as.
    pub residue_material: MaterialId,
    /// The gut holds at most this many mg (the physical capacity over the day length factor).
    pub gut_capacity_mg: u64,
    /// The body drops its residue as a pile of waste when it owes this many mg (the physical
    /// threshold over the day length factor).
    pub waste_drop_mg: u64,
    /// One eat action moves this many mg.
    pub bite_mg: u64,
    /// The energy store when full, in J (the physical store over the day length factor).
    pub energy_store_full_j: u64,
    /// Food energy handed to the store at most, in W (the physical rate over the day length
    /// factor).
    pub absorption_w: f64,
    /// `W` of water per umol of vapour (metabolic water).
    pub w_per_umol_h2o: f64,
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

impl NeedsParams {
    /// Builds the constants. `game_time_factor` is the day length factor (`ToolsData`'s, 36 by
    /// default).
    pub fn new(
        data: &PlayerData,
        gases: &GasRegistry,
        registry: &MaterialRegistry,
        reactions: &ReactionRegistry,
        game_time_factor: f64,
    ) -> Result<Self, NeedsError> {
        let n = &data.needs;
        let slot = |name: &str| {
            gases
                .id_of(name)
                .map(|id| id.index())
                .ok_or_else(|| NeedsError::UnknownSpecies(name.to_string()))
        };
        let (slot_o2, slot_co2, slot_vapour) = (
            slot(&n.air.oxygen)?,
            slot(&n.air.carbon_dioxide)?,
            slot(&n.air.vapour)?,
        );
        let mut cv_j_molk = [0.0; AIR_SLOTS];
        let mut molar_mass_kg_mol = [0.0; AIR_SLOTS];
        for (id, g) in gases.iter() {
            cv_j_molk[id.index()] = g.cv_j_molk();
            molar_mass_kg_mol[id.index()] = g.molar_mass_kg_mol();
        }
        let mut toxins = Vec::new();
        for t in &n.air.toxins {
            let s = slot(&t.species)?;
            if gases
                .iter()
                .any(|(id, g)| id.index() == s && g.kind != GasKind::Gas)
            {
                return Err(NeedsError::ToxinNotGas(t.species.clone()));
            }
            toxins.push((
                s,
                f64::from(t.threshold_pa),
                f64::from(t.damage_hp_per_s_per_kpa) / 1.0e3,
            ));
        }
        let smoke_slot = slot(&n.air.smoke.species)?;
        if gases
            .iter()
            .any(|(id, g)| id.index() == smoke_slot && g.kind == GasKind::Gas)
        {
            return Err(NeedsError::SmokeNotAerosol(n.air.smoke.species.clone()));
        }
        // The liquid the body drinks and gives back: the first liquid tagged `water`, as the
        // water simulations find it.
        let (water_material, water) = registry
            .iter()
            .find(|(_, m)| m.phase == Phase::Liquid && m.tags.iter().any(|t| t == "water"))
            .ok_or(NeedsError::NoWater)?;
        let voxel_kg = f64::from(water.density_kg_m3) * VOXEL_SIZE_M64.powi(3);
        let w_per_kg = f64::from(FULL_FILL) * W_PER_FILL as f64 / voxel_kg;
        // The same step as `cw_sim_atmos` condenses and boils: a fill step of the liquid as
        // vapour, rounded to whole umol.
        let step_umol = (voxel_kg / f64::from(FULL_FILL) / molar_mass_kg_mol[slot_vapour] * 1.0e6)
            .round()
            .max(1.0) as u64;
        let g = gcd(W_PER_FILL, step_umol);
        let o2_store_full_umol = (f64::from(n.air.o2_store_l_stp)
            / f64::from(n.metabolism.molar_volume_stp_l_mol)
            * 1.0e6)
            .round() as u64;
        let h = &n.heat;
        // The stores of food are the physical ones divided by the day length factor.
        let store_scale = game_time_factor.max(1.0);
        let rule = reactions.respiration().ok_or(NeedsError::NoRespiration)?;
        if rule.oxidiser != n.air.oxygen
            || rule.carbon_to != n.air.carbon_dioxide
            || rule.hydrogen_to != n.air.vapour
        {
            return Err(NeedsError::RespirationSpecies);
        }
        let mut foods = BTreeMap::new();
        let mut served = BTreeMap::new();
        for (id, m) in registry.iter() {
            if let Some(t) = m.served_k {
                let j_mg_k = f64::from(m.thermal.specific_heat_j_kgk) * 1.0e-6;
                served.insert(id, (j_mg_k, f64::from(t)));
            }
            if m.food_energy_j_kg.is_some() {
                let st = reactions
                    .food_stoichiometry(m, gases)
                    .ok_or_else(|| NeedsError::Food(m.name.clone(), "not accepted".into()))?;
                foods.insert(id, FoodSpec::from(&st));
            }
        }
        let reserve = rule
            .stoichiometry(&n.food.reserve.elements, n.food.reserve.energy_j_kg, gases)
            .map_err(|e| NeedsError::Food("the reserve".into(), e))?;
        let residue_material = registry
            .id_of(&rule.residue)
            .ok_or_else(|| NeedsError::Food(rule.residue.clone(), "no such material".into()))?;
        let r_total = f64::from(h.tissue_resistance_m2k_w)
            + f64::from(h.clothing_insulation_clo) * CLO_M2K_W
            + 1.0 / f64::from(h.convection_w_m2k + h.radiation_w_m2k);
        Ok(Self {
            data: n.clone(),
            body_mass_kg: f64::from(data.body.mass_kg),
            sprint_energy_mult: data.movement.sprint_energy_mult,
            game_time_factor,
            slot_o2,
            slot_co2,
            slot_vapour,
            cv_j_molk,
            molar_mass_kg_mol,
            toxins,
            smoke: (
                smoke_slot,
                f64::from(n.air.smoke.threshold_kg_m3),
                f64::from(n.air.smoke.damage_hp_per_s_per_g_m3) * 1.0e3,
            ),
            o2_store_full_umol,
            water_material,
            w_per_kg,
            lump_w: W_PER_FILL / g,
            lump_umol: step_umol / g,
            reserve_w: (f64::from(n.water.reserve_kg) * w_per_kg).round() as u64,
            bladder_void_w: (f64::from(n.water.bladder_void_kg) * w_per_kg).round() as u64,
            heat_capacity_j_k: f64::from(h.specific_heat_j_kgk) * f64::from(data.body.mass_kg),
            conductance_w_k: f64::from(h.body_surface_area_m2) / r_total,
            served,
            soaked_mg: (f64::from(n.exposure.soaked_kg) * 1.0e6).round().max(1.0) as u64,
            roast_mg: (f64::from(n.food.roast_kg) * 1.0e6).round() as u64,
            foods,
            reserve: FoodSpec::from(&reserve),
            residue_material,
            gut_capacity_mg: (f64::from(n.food.gut_capacity_kg) * 1.0e6 / store_scale).round()
                as u64,
            waste_drop_mg: (WASTE_DROP_PHYSICAL_MG as f64 / store_scale)
                .round()
                .max(1.0) as u64,
            bite_mg: (f64::from(n.food.bite_kg) * 1.0e6).round() as u64,
            energy_store_full_j: (f64::from(n.food.energy_store_mj) * 1.0e6 / store_scale).round()
                as u64,
            absorption_w: f64::from(n.food.absorption_w) / store_scale,
            w_per_umol_h2o: molar_mass_kg_mol[slot_vapour] * 1.0e-6 * w_per_kg,
        })
    }

    /// Whole lumps of vapour in `umol`.
    pub fn lumps_of(&self, umol: u32) -> u64 {
        u64::from(umol) / self.lump_umol.max(1)
    }

    /// Metabolic rate at rest (1 MET) in W.
    pub fn resting_w(&self) -> f64 {
        f64::from(self.data.metabolism.resting_w_per_kg) * self.body_mass_kg
    }

    /// Metabolic rate of an activity in W, without shivering.
    pub fn activity_w(&self, a: Activity) -> f64 {
        let f = &self.data.metabolism.activity;
        let factor = match a {
            Activity::Idle => f.idle,
            Activity::Walking => f.walking,
            Activity::Sprinting => f.walking * self.sprint_energy_mult,
            Activity::Digging => f.digging,
            Activity::Swimming => f.swimming,
        };
        self.resting_w() * f64::from(factor)
    }

    /// Oxygen use in umol per second at a metabolic rate in W.
    pub fn o2_umol_per_s(&self, metabolic_w: f64) -> f64 {
        metabolic_w / self.data.metabolism.j_per_mol_o2() * 1.0e6
    }

    /// What the head cell is to the body: from its state, or the standard air of the data when
    /// there is no atmosphere (`connected` false) or the cell was not read.
    pub fn sense(&self, view: Option<&AirView>) -> AirSense {
        let a = &self.data.air;
        let Some(v) = view else {
            return AirSense {
                available: true,
                o2_pressure_pa: f64::from(a.ambient_o2_pressure_pa),
                temperature_k: f64::from(a.ambient_temperature_k),
                toxic_hp_per_s: 0.0,
                smoke_hp_per_s: 0.0,
                from_atmosphere: false,
            };
        };
        let temperature_k = f64::from(v.temperature_k);
        if v.gas_voxels == 0 || temperature_k <= 0.0 {
            return AirSense {
                available: false,
                o2_pressure_pa: 0.0,
                temperature_k: f64::from(a.ambient_temperature_k),
                toxic_hp_per_s: 0.0,
                smoke_hp_per_s: 0.0,
                from_atmosphere: true,
            };
        }
        let volume_m3 = f64::from(v.gas_voxels) * 1.0e-3;
        // Partial pressure of a species: n R T / V.
        let pressure = |slot: usize| {
            f64::from(v.umol[slot]) * 1.0e-6 * GAS_CONSTANT_J_MOLK * temperature_k / volume_m3
        };
        let toxic_hp_per_s = self
            .toxins
            .iter()
            .map(|&(slot, threshold_pa, rate)| (pressure(slot) - threshold_pa).max(0.0) * rate)
            .sum();
        let (slot, threshold, rate) = self.smoke;
        let kg_m3 = f64::from(v.umol[slot]) * 1.0e-6 * self.molar_mass_kg_mol[slot] / volume_m3;
        AirSense {
            available: true,
            o2_pressure_pa: pressure(self.slot_o2),
            temperature_k,
            toxic_hp_per_s,
            smoke_hp_per_s: (kg_m3 - threshold).max(0.0) * rate,
            from_atmosphere: true,
        }
    }
}

/// The air at the head as the body feels it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AirSense {
    /// There is gas to breathe (not rock).
    pub available: bool,
    /// Partial pressure of the oxygen in Pa.
    pub o2_pressure_pa: f64,
    /// Temperature of the gas in K.
    pub temperature_k: f64,
    /// Damage of the toxic gases in hp/s.
    pub toxic_hp_per_s: f64,
    /// Damage of the smoke in hp/s.
    pub smoke_hp_per_s: f64,
    /// Read from the atmosphere (false: the standard air of the data).
    pub from_atmosphere: bool,
}

/// What one tick of burning took and gave, at game time.
#[derive(Clone, Copy, Debug, Default)]
struct Products {
    o2_umol: f64,
    co2_umol: f64,
    h2o_umol: f64,
    residue_mg: f64,
}

impl Products {
    /// Burning `mg` milligrams of what `spec` describes.
    fn add(&mut self, spec: &FoodSpec, mg: f64) {
        self.o2_umol += spec.o2_umol_mg * mg;
        self.co2_umol += spec.co2_umol_mg * mg;
        self.h2o_umol += spec.h2o_umol_mg * mg;
        self.residue_mg += spec.residue_mg_mg * mg;
    }
}

/// The result of the burning of a tick.
#[derive(Clone, Copy, Debug)]
struct Burn {
    /// Oxygen the burning took at game time, in umol (floating point, before banking).
    o2_umol: f64,
    /// CO2 it gave at game time, in umol.
    co2_umol: f64,
    /// Fraction of the energy the metabolism wanted that was met, 0 to 1.
    supplied: f64,
    /// Energy wanted and not met, in J.
    shortfall_j: f64,
}

/// What a tick of the needs is given.
#[derive(Clone, Copy, Debug)]
pub struct StepInput {
    /// Tick length in s.
    pub dt_s: f64,
    /// What the body does.
    pub activity: Activity,
    /// The head is under a liquid: no breathing.
    pub head_submerged: bool,
    /// The air at the head.
    pub air: AirSense,
    /// The body touches a burning voxel this tick.
    pub contact_burn: bool,
    /// An atmosphere answers requests (else the lungs breathe [`StepInput::air`] without taking it
    /// from anywhere and the buffers are not kept).
    pub connected: bool,
    /// Wind, rain, fire and water on the body.
    pub exposure: Exposure,
    /// A request may be posted this tick (the port has none pending).
    pub may_post: bool,
}

/// Running totals, for the HUD and the exact books of the tests. Units in the names.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NeedsTotals {
    /// Oxygen burnt in umol.
    pub o2_burnt_umol: u64,
    /// Oxygen taken from the air in umol.
    pub o2_taken_umol: u64,
    /// CO2 produced in umol.
    pub co2_produced_umol: u64,
    /// CO2 delivered to the air in umol.
    pub co2_given_umol: u64,
    /// Water that left the reserve as vapour (the physical evaporation), in W.
    pub vapour_produced_w: u64,
    /// The rest of the game-time evaporation (`factor - 1` times the physical), moved from the
    /// reserve to the bladder as liquid, in W.
    #[serde(default)]
    pub time_scale_liquid_w: u64,
    /// Vapour delivered to the air in umol.
    pub vapour_given_umol: u64,
    /// Heat delivered to the air in mJ (negative: taken out of it).
    pub heat_given_mj: i64,
    /// Latent heat of evaporation carried away by the vapour, in J.
    pub latent_j: f64,
    /// Water drunk, in W.
    pub drunk_w: u64,
    /// Water given to the world (urine), in W.
    pub voided_w: u64,
    /// Water made for a new body at a respawn, in W (the one place the player makes water).
    pub created_w: u64,
    /// Water of a dead body that the world had no room for or that was below a fill step, in W.
    pub discarded_water_w: u64,
    /// Amounts dropped because the atmosphere never accepted them (umol of CO2, W of vapour,
    /// mJ of heat; zero in every working setup).
    pub discarded_co2_umol: u64,
    /// See above.
    pub discarded_vapour_w: u64,
    /// See above.
    pub discarded_heat_mj: u64,
    /// Food moved from the inventory into the gut, in mg.
    #[serde(default)]
    pub eaten_mg: u64,
    /// Food burnt from the gut, in mg.
    #[serde(default)]
    pub gut_burnt_mg: u64,
    /// Food absorbed from the gut into the energy store (and the body), in mg.
    #[serde(default)]
    pub absorbed_mg: u64,
    /// Energy the metabolism drew from the gut, in J (the energy of the food burnt).
    #[serde(default)]
    pub gut_energy_j: u64,
    /// Energy the metabolism drew from the store, in J.
    #[serde(default)]
    pub reserve_energy_j: u64,
    /// Energy that the gut handed to the store, in J.
    #[serde(default)]
    pub absorbed_energy_j: u64,
    /// Mass of the body's reserve that was burnt, in mg (a body mass: it is not in any ledger of
    /// the world).
    #[serde(default)]
    pub reserve_burnt_mg: u64,
    /// Water the burning gave, in umol (the water of the food and its hydrogen).
    #[serde(default)]
    pub h2o_umol: u64,
    /// The water of the burning as water for the body, in `W` (metabolic water).
    #[serde(default)]
    pub metabolic_water_w: u64,
    /// Residue of the burning and of the absorption, in mg.
    #[serde(default)]
    pub residue_mg: u64,
    /// Energy a new body's store is made of at a respawn, in J (the one place the player makes
    /// energy and body mass).
    #[serde(default)]
    pub created_energy_j: u64,
    /// Energy of a dead body's store, in J.
    #[serde(default)]
    pub discarded_energy_j: u64,
    /// Energy the body was owed and had neither food nor store for, in J: burnt from its own
    /// tissue while starving.
    #[serde(default)]
    pub unmet_energy_j: u64,
    /// Body tissue burnt while starving (at the reserve's composition), in mg.
    #[serde(default)]
    pub tissue_burnt_mg: u64,
    /// Water that got into the clothes, in mg.
    #[serde(default)]
    pub wetted_mg: u64,
    /// Water that dried out of them, in mg.
    #[serde(default)]
    pub dried_mg: u64,
    /// Heat fires gave the body, in J.
    #[serde(default)]
    pub fire_heat_j: f64,
    /// Heat warm meals gave the body, in J.
    #[serde(default)]
    pub meal_heat_j: f64,
    /// Raw food put on a fire, in mg.
    #[serde(default)]
    pub roasted_raw_mg: u64,
    /// The part of it that left as steam, in mg.
    #[serde(default)]
    pub roasted_steam_mg: u64,
}

/// What a tick of the needs did.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StepOutput {
    /// Damage dealt this tick by each hazard in hp, indexed by [`Hazard::index`].
    pub damage_hp: [f64; HAZARDS],
    /// Oxygen was short this tick (the store could not pay the use).
    pub short_of_oxygen: bool,
}

/// What the clothed surface of the body passes on in a tick.
struct Skin {
    /// Conductance from the core to the air, W/K.
    conductance_w_k: f64,
    /// Warmth of the fires that reaches the core, W.
    fire_w: f64,
    /// What the drying of the clothes takes from the core, W.
    drying_w: f64,
}

/// The state of the body's needs.
#[derive(Clone, Debug, PartialEq)]
pub struct Needs {
    /// Oxygen in the store in umol.
    pub o2_store_umol: u64,
    /// Core temperature in K.
    pub core_k: f64,
    /// Water reserve in `W`.
    pub water_w: u64,
    /// Urine in the bladder in `W`.
    pub bladder_w: u64,
    /// CO2 owed to the air in umol.
    pub co2_owed_umol: u64,
    /// Vapour owed to the air as water in `W`.
    pub vapour_owed_w: u64,
    /// Heat owed to the air in mJ (negative: the air owes the body).
    pub heat_owed_mj: i64,
    /// What is in the gut, per food material in mg.
    pub gut: BTreeMap<MaterialId, u64>,
    /// The energy store in J.
    pub energy_store_j: u64,
    /// Residue of burning and absorbing that the body has not yet returned to the world, in mg
    /// (of `NeedsParams::residue_material`).
    pub residue_mg: u64,
    /// Water in the clothes and on the skin, in mg.
    pub wet_mg: u64,
    /// What is in the request that the atmosphere has not answered yet.
    inflight: Option<AirRequest>,
    // Fractions of a unit carried from tick to tick.
    carry_o2_burnt: f64,
    carry_o2_intake: f64,
    carry_co2: f64,
    carry_vapour_w: f64,
    carry_extra_w: f64,
    carry_urine_w: f64,
    carry_heat_mj: f64,
    carry_energy_j: f64,
    carry_gut_j: f64,
    carry_absorb_j: f64,
    carry_store_j: f64,
    carry_h2o_umol: f64,
    carry_metabolic_w: f64,
    carry_residue_mg: f64,
    carry_reserve_mg: f64,
    carry_tissue_mg: f64,
    carry_wet_mg: f64,
    carry_dry_mg: f64,
    undelivered_ticks: u32,
    /// Totals.
    pub totals: NeedsTotals,
}

impl Needs {
    /// A body at rest: full stores, the core at the set point, an empty bladder.
    pub fn new(p: &NeedsParams) -> Self {
        Self {
            o2_store_umol: p.o2_store_full_umol,
            core_k: f64::from(p.data.heat.set_point_k),
            water_w: p.reserve_w,
            bladder_w: 0,
            co2_owed_umol: 0,
            vapour_owed_w: 0,
            heat_owed_mj: 0,
            gut: BTreeMap::new(),
            energy_store_j: p.energy_store_full_j,
            residue_mg: 0,
            wet_mg: 0,
            inflight: None,
            carry_o2_burnt: 0.0,
            carry_o2_intake: 0.0,
            carry_co2: 0.0,
            carry_vapour_w: 0.0,
            carry_extra_w: 0.0,
            carry_urine_w: 0.0,
            carry_heat_mj: 0.0,
            carry_energy_j: 0.0,
            carry_gut_j: 0.0,
            carry_absorb_j: 0.0,
            carry_store_j: 0.0,
            carry_h2o_umol: 0.0,
            carry_metabolic_w: 0.0,
            carry_residue_mg: 0.0,
            carry_reserve_mg: 0.0,
            carry_tissue_mg: 0.0,
            carry_wet_mg: 0.0,
            carry_dry_mg: 0.0,
            undelivered_ticks: 0,
            totals: NeedsTotals::default(),
        }
    }

    /// The O2 store as a fraction of full.
    pub fn o2_fraction(&self, p: &NeedsParams) -> f64 {
        self.o2_store_umol as f64 / p.o2_store_full_umol as f64
    }

    /// The water reserve as a fraction of full.
    pub fn water_fraction(&self, p: &NeedsParams) -> f64 {
        self.water_w as f64 / p.reserve_w as f64
    }

    /// Room in the reserve in `W`.
    pub fn water_room_w(&self, p: &NeedsParams) -> u64 {
        p.reserve_w.saturating_sub(self.water_w)
    }

    /// Adds water to the reserve (drunk); returns what did not fit.
    pub fn credit_water(&mut self, p: &NeedsParams, w: u64) -> u64 {
        let room = self.water_room_w(p);
        let take = w.min(room);
        self.water_w += take;
        self.totals.drunk_w += take;
        w - take
    }

    /// Takes urine out of the bladder to give to the world: everything above the part that a
    /// whole number of `unit_w` cannot hold stays. Returns the amount taken.
    pub fn take_bladder(&mut self, unit_w: u64) -> u64 {
        let take = self.bladder_w / unit_w * unit_w;
        self.bladder_w -= take;
        take
    }

    /// Puts back urine the world did not take, and counts what it did as voided.
    pub fn settle_void(&mut self, given_w: u64, applied_w: u64) {
        self.bladder_w += given_w - applied_w;
        self.totals.voided_w += applied_w;
    }

    /// Water held by the body in `W`: the reserve, the bladder and what is owed to the air or in
    /// the request on its way (the quantity that the water ledger of a test adds to the world's).
    pub fn water_total_w(&self, p: &NeedsParams) -> u64 {
        let in_flight = self
            .inflight
            .map_or(0, |r| p.lumps_of(r.give_umol[p.slot_vapour]) * p.lump_w);
        self.water_w + self.bladder_w + self.vapour_owed_w + in_flight
    }

    /// Books the outcome of the request posted last tick.
    pub fn settle_air(&mut self, p: &NeedsParams, outcome: &AirOutcome) {
        let Some(req) = self.inflight.take() else {
            return;
        };
        let lumps = p.lumps_of(req.give_umol[p.slot_vapour]);
        if !outcome.applied {
            // Nothing happened: everything goes back.
            self.co2_owed_umol += u64::from(req.give_umol[p.slot_co2]);
            self.vapour_owed_w += lumps * p.lump_w;
            self.heat_owed_mj += i64::from(req.energy_mj);
            return;
        }
        let t = &mut self.totals;
        let taken = u64::from(outcome.taken_umol[p.slot_o2]);
        self.o2_store_umol += taken;
        t.o2_taken_umol += taken;
        t.co2_given_umol += u64::from(outcome.given_umol[p.slot_co2]);
        t.vapour_given_umol += u64::from(outcome.given_umol[p.slot_vapour]);
        t.heat_given_mj += i64::from(outcome.energy_mj);
        // A removal the cell could not fully give stays owed.
        self.heat_owed_mj += i64::from(req.energy_mj) - i64::from(outcome.energy_mj);
        // The sensible energy of the oxygen breathed in warms the body.
        self.core_k += f64::from(outcome.taken_energy_mj) * 1.0e-3 / p.heat_capacity_j_k;
        self.undelivered_ticks = 0;
    }

    /// One tick: burns oxygen, moves heat and water, and builds the request for the air.
    /// Returns the damage and the request to post (when `input.may_post`).
    pub fn step(&mut self, p: &NeedsParams, input: &StepInput) -> (StepOutput, Option<AirRequest>) {
        let d = &p.data;
        let dt = input.dt_s;
        let air = &input.air;
        let mut out = StepOutput::default();

        // ---- metabolism ------------------------------------------------------------------
        let shiver_w = ((f64::from(d.heat.set_point_k) - self.core_k)
            * f64::from(d.heat.shiver_gain_w_k))
        .clamp(0.0, f64::from(d.heat.shiver_max_w));
        let wanted_w = p.activity_w(input.activity) + shiver_w;
        // What the body burns: the gut first, then the store (see `Needs::burn`). The oxygen
        // and the heat that reach the world are the physical part of it.
        let burn = self.burn(p, wanted_w, dt);
        if burn.shortfall_j > 0.0 {
            out.damage_hp[Hazard::Hunger.index()] =
                f64::from(d.food.starvation_damage_hp_per_s) * dt;
        }
        let metabolic_w = wanted_w * burn.supplied;
        let o2_f = burn.o2_umol;
        self.carry_o2_burnt += o2_f;
        let want = self.carry_o2_burnt.floor();
        self.carry_o2_burnt -= want;
        let want = want as u64;
        let burnt = want.min(self.o2_store_umol);
        self.o2_store_umol -= burnt;
        self.totals.o2_burnt_umol += burnt;
        if burnt < want {
            out.short_of_oxygen = true;
            out.damage_hp[Hazard::Hypoxia.index()] =
                f64::from(d.air.hypoxia_damage_hp_per_s) * dt * (want - burnt) as f64 / want as f64;
        }
        // CO2 follows the oxygen the body really burnt, in the proportion of what it burns.
        let co2_per_o2 = if burn.o2_umol > 0.0 {
            burn.co2_umol / burn.o2_umol
        } else {
            f64::from(d.metabolism.respiratory_quotient)
        };
        self.carry_co2 += burnt as f64 * co2_per_o2;
        let co2 = self.carry_co2.floor();
        self.carry_co2 -= co2;
        self.co2_owed_umol += co2 as u64;
        self.totals.co2_produced_umol += co2 as u64;
        let o2_mol_s = burnt as f64 * 1.0e-6 / dt;

        // ---- water the body loses to the air ---------------------------------------------
        let heat = &d.heat;
        let excess_k = self.core_k - f64::from(heat.set_point_k);
        let sweat_kg_s = (excess_k * f64::from(heat.sweat_gain_kg_s_k))
            .clamp(0.0, f64::from(heat.sweat_max_kg_s));
        let insensible_kg_s = f64::from(heat.insensible_water_kg_day) / DAY_S;
        let breath_kg_s = f64::from(d.air.exhaled_vapour_mol_per_mol_o2)
            * o2_mol_s
            * p.molar_mass_kg_mol[p.slot_vapour];
        let evaporated_kg_s = sweat_kg_s + insensible_kg_s + breath_kg_s;
        // The reserve pays at game time, the air and the heat at physical rates (decision 1):
        // only the physical evaporation goes to the air as vapour. The rest of the game-time
        // loss, `(factor - 1)` times as much, leaves as liquid with the urine (bladder), so the
        // air of a sealed room gets the humidity (and, when it condenses, the latent heat) of a
        // real body and the water is still conserved exactly.
        self.carry_vapour_w += evaporated_kg_s * dt * p.w_per_kg;
        let loss = self.carry_vapour_w.floor();
        self.carry_vapour_w -= loss;
        let paid = (loss as u64).min(self.water_w);
        self.water_w -= paid;
        self.vapour_owed_w += paid;
        self.totals.vapour_produced_w += paid;
        self.carry_extra_w +=
            evaporated_kg_s * dt * (p.game_time_factor - 1.0).max(0.0) * p.w_per_kg;
        let extra = self.carry_extra_w.floor();
        self.carry_extra_w -= extra;
        let paid = (extra as u64).min(self.water_w);
        self.water_w -= paid;
        self.bladder_w += paid;
        self.totals.time_scale_liquid_w += paid;
        // Urine: reserve to bladder.
        self.carry_urine_w +=
            f64::from(d.water.urine_kg_day) / DAY_S * dt * p.game_time_factor * p.w_per_kg;
        let urine = self.carry_urine_w.floor();
        self.carry_urine_w -= urine;
        let paid = (urine as u64).min(self.water_w);
        self.water_w -= paid;
        self.bladder_w += paid;
        if self.water_w == 0 {
            out.damage_hp[Hazard::Thirst.index()] =
                f64::from(d.water.dehydration_damage_hp_per_s) * dt;
        }

        // ---- heat ------------------------------------------------------------------------
        let skin = self.weather_the_clothes(p, &input.exposure, dt);
        let q_dry_w = skin.conductance_w_k * (self.core_k - air.temperature_k);
        let latent_w = f64::from(heat.latent_heat_j_kg) * evaporated_kg_s;
        // Sensible energy of what is exhaled: the CO2 and the vapour (only the physical
        // evaporation goes to the air) leave at the exhaled temperature, debited from the body.
        let t_exh = f64::from(d.air.exhaled_air_temperature_k);
        let co2_mol = co2 * 1.0e-6;
        let vapour_mol = evaporated_kg_s * dt / p.molar_mass_kg_mol[p.slot_vapour];
        let cv_co2 = p.cv_j_molk[p.slot_co2];
        let cv_vap = p.cv_j_molk[p.slot_vapour];
        let body_gas_j = co2_mol * cv_co2 * t_exh + vapour_mol * cv_vap * t_exh;
        let cell_gas_j = body_gas_j;
        self.core_k +=
            (metabolic_w * dt - q_dry_w * dt - latent_w * dt - body_gas_j) / p.heat_capacity_j_k;
        self.core_k += (skin.fire_w - skin.drying_w) * dt / p.heat_capacity_j_k;
        self.core_k = self.core_k.clamp(CORE_BOUNDS_K.0, CORE_BOUNDS_K.1);
        self.totals.latent_j += (latent_w + skin.drying_w) * dt;
        self.totals.fire_heat_j += skin.fire_w * dt;
        self.carry_heat_mj += (q_dry_w * dt + cell_gas_j) * 1.0e3;
        let whole = self.carry_heat_mj.floor();
        self.carry_heat_mj -= whole;
        self.heat_owed_mj += whole as i64;

        // ---- damage from the air and the body --------------------------------------------
        out.damage_hp[Hazard::Toxic.index()] = air.toxic_hp_per_s * dt;
        out.damage_hp[Hazard::Smoke.index()] = air.smoke_hp_per_s * dt;
        out.damage_hp[Hazard::Cold.index()] = (f64::from(heat.hypothermia_k) - self.core_k)
            .max(0.0)
            * f64::from(heat.hypothermia_damage_hp_per_s_k)
            * dt;
        out.damage_hp[Hazard::Heat.index()] = (self.core_k - f64::from(heat.hyperthermia_k))
            .max(0.0)
            * f64::from(heat.hyperthermia_damage_hp_per_s_k)
            * dt;
        let air_burn = if air.available {
            (air.temperature_k - f64::from(heat.burn_air_temperature_k)).max(0.0)
                * f64::from(heat.burn_damage_hp_per_s_k)
        } else {
            0.0
        };
        let contact = if input.contact_burn {
            f64::from(heat.contact_burn_damage_hp_per_s)
        } else {
            0.0
        };
        out.damage_hp[Hazard::Burning.index()] = (air_burn + contact) * dt;

        // ---- the request -----------------------------------------------------------------
        // Oxygen wanted: the use plus a refill of the deficit, scaled by how well the air
        // allows the lungs to take it, and never more than the store has room for.
        let a = &d.air;
        let eps = if air.available && !input.head_submerged {
            ((air.o2_pressure_pa - f64::from(a.o2_pressure_min_pa))
                / f64::from(a.o2_pressure_full_pa - a.o2_pressure_min_pa))
            .clamp(0.0, 1.0)
        } else {
            0.0
        };
        let deficit = p.o2_store_full_umol.saturating_sub(self.o2_store_umol) as f64;
        self.carry_o2_intake += eps * (o2_f + deficit * dt / f64::from(a.refill_time_s));
        let room = p.o2_store_full_umol.saturating_sub(self.o2_store_umol);
        let take = (self.carry_o2_intake.floor().max(0.0) as u64).min(room);
        self.carry_o2_intake = (self.carry_o2_intake - take as f64).clamp(0.0, 1.0);
        if !input.connected {
            // No atmosphere: the lungs take the oxygen from the standard air of the data (none
            // with the head under water). There is nothing to give to: what the body owes is
            // dropped, and counted, rather than kept for ever.
            self.o2_store_umol += take;
            self.totals.o2_taken_umol += take;
            self.discard_owed(p);
            return (out, None);
        }
        if !input.may_post || self.inflight.is_some() {
            return (out, None);
        }
        let lumps = self.vapour_owed_w / p.lump_w;
        let mut req = AirRequest::default();
        req.take_umol[p.slot_o2] = take.min(u64::from(u32::MAX)) as u32;
        let co2_give = self.co2_owed_umol.min(u64::from(u32::MAX));
        req.give_umol[p.slot_co2] = co2_give as u32;
        let vap_lumps = lumps.min(u64::from(u32::MAX) / p.lump_umol.max(1));
        req.give_umol[p.slot_vapour] = (vap_lumps * p.lump_umol) as u32;
        let heat_mj = self
            .heat_owed_mj
            .clamp(-i64::from(i32::MAX), i64::from(i32::MAX));
        req.energy_mj = heat_mj as i32;
        self.co2_owed_umol -= co2_give;
        self.vapour_owed_w -= vap_lumps * p.lump_w;
        self.heat_owed_mj -= heat_mj;
        self.inflight = Some(req);
        self.undelivered_ticks += 1;
        if self.undelivered_ticks > UNDELIVERED_LIMIT_TICKS {
            self.discard_owed(p);
            self.undelivered_ticks = 0;
        }
        (out, Some(req))
    }

    /// Wets and dries the clothes for one tick, and what the body feels of it.
    fn weather_the_clothes(&mut self, p: &NeedsParams, on: &Exposure, dt: f64) -> Skin {
        let (h, x) = (&p.data.heat, &p.data.exposure);
        let area_m2 = f64::from(h.body_surface_area_m2);
        let wet = self.wetness(p);
        // Two resistances: core to the surface of the clothes, and from there to the air.
        let clothing = f64::from(h.clothing_insulation_clo) * CLO_M2K_W;
        let r_in = f64::from(h.tissue_resistance_m2k_w)
            + clothing * (1.0 - f64::from(x.soaked_insulation_loss) * wet);
        let forced =
            f64::from(x.wind_convection_w_m2k) * on.wind_m_s.powf(f64::from(x.wind_exponent));
        let convection = f64::from(h.convection_w_m2k).max(forced);
        let r_air = 1.0 / (convection + f64::from(h.radiation_w_m2k));
        let to_core = r_air / (r_in + r_air);

        // The glow warms the clothes, and part of it dries them.
        let glow_w = on.glow_w_m2 * f64::from(x.fire_facing_area_m2);
        let glow_drying_w = glow_w * f64::from(x.fire_drying_share) * wet;
        let air_drying_w = area_m2
            * f64::from(x.lewis_k_kpa)
            * convection
            * f64::from(x.vapour_deficit_kpa)
            * wet
            * (1.0 - on.immersion);
        let short_k = f64::from(h.set_point_k) - self.core_k;
        let wants_warmth = (short_k / f64::from(x.fire_comfort_k)).clamp(0.0, 1.0);

        let rain_mg = on.rain_mm_h / 3600.0 * f64::from(x.rain_area_m2) * dt * 1.0e6;
        self.carry_wet_mg += rain_mg;
        let caught = self.carry_wet_mg.floor();
        self.carry_wet_mg -= caught;
        let soaked_by_water = (on.immersion * p.soaked_mg as f64) as u64;
        let after = (self.wet_mg + caught as u64)
            .min(p.soaked_mg)
            .max(soaked_by_water);
        self.totals.wetted_mg += after - self.wet_mg;
        self.wet_mg = after;

        self.carry_dry_mg +=
            (glow_drying_w + air_drying_w) * dt / f64::from(h.latent_heat_j_kg) * 1.0e6;
        let dried = self.carry_dry_mg.floor();
        self.carry_dry_mg -= dried;
        let dried = (dried as u64).min(self.wet_mg);
        self.wet_mg -= dried;
        self.totals.dried_mg += dried;
        Skin {
            conductance_w_k: area_m2 / (r_in + r_air),
            fire_w: to_core * (glow_w - glow_drying_w) * wants_warmth,
            drying_w: to_core * air_drying_w,
        }
    }

    /// How soaked the clothes are, 0 (dry) to 1.
    pub fn wetness(&self, p: &NeedsParams) -> f64 {
        self.wet_mg as f64 / p.soaked_mg as f64
    }

    /// Burns what the metabolism needs for one tick. The energy drawn is `wanted_w x dt`, at the
    /// physical rate (the stores are scaled instead). The gut pays first, material by material in id order, whole
    /// milligrams; when the gut is empty the store pays, in joules. The products come from the
    /// respiration rule, per milligram of what was burnt, and are banked as whole units (the
    /// fractions are carried), so the CO2, the water and the residue are integers whose sum is
    /// the elements of what was burnt to within the carry. Then the gut hands the store what it
    /// holds beyond that, up to the absorption rate and the room in the store.
    fn burn(&mut self, p: &NeedsParams, wanted_w: f64, dt: f64) -> Burn {
        let demand_j = wanted_w * dt;
        let mut owed = self.carry_energy_j + demand_j;
        let mut sum = Products::default();
        while owed >= 1.0e-9 {
            let Some((&id, &mg)) = self.gut.iter().next() else {
                break;
            };
            let Some(spec) = p.foods.get(&id) else {
                // Not a food (the data changed under a save): returned as residue.
                self.gut.remove(&id);
                sum.residue_mg += mg as f64;
                continue;
            };
            let n = ((owed / spec.energy_j_mg).floor() as u64).min(mg);
            if n > 0 {
                sum.add(spec, n as f64);
                owed -= n as f64 * spec.energy_j_mg;
                self.totals.gut_burnt_mg += n;
                self.carry_gut_j += n as f64 * spec.energy_j_mg;
                let whole = self.carry_gut_j.floor();
                self.carry_gut_j -= whole;
                self.totals.gut_energy_j += whole as u64;
            }
            if n == mg {
                self.gut.remove(&id);
            } else {
                if let Some(held) = self.gut.get_mut(&id) {
                    *held = mg - n;
                }
                break;
            }
        }
        let mut shortfall_j = 0.0;
        if self.gut.is_empty() && owed >= 1.0 {
            let want = owed.floor();
            let draw = want.min(self.energy_store_j as f64);
            self.energy_store_j -= draw as u64;
            self.totals.reserve_energy_j += draw as u64;
            owed -= draw;
            let per_j = 1.0 / p.reserve.energy_j_mg;
            sum.add(&p.reserve, draw * per_j);
            self.carry_reserve_mg += draw * per_j;
            let whole = self.carry_reserve_mg.floor();
            self.carry_reserve_mg -= whole;
            self.totals.reserve_burnt_mg += whole as u64;
            if draw < want {
                // Store and gut are empty: the body burns its own tissue (at the reserve's
                // composition) and starves. It keeps breathing: a starving body still uses
                // oxygen at the metabolic rate, so a sealed room runs down either way.
                shortfall_j = want - draw;
                owed -= shortfall_j;
                self.totals.unmet_energy_j += shortfall_j.round() as u64;
                sum.add(&p.reserve, shortfall_j * per_j);
                self.carry_tissue_mg += shortfall_j * per_j;
                let whole = self.carry_tissue_mg.floor();
                self.carry_tissue_mg -= whole;
                self.totals.tissue_burnt_mg += whole as u64;
            }
        }
        self.carry_energy_j = owed.max(0.0);
        self.absorb(p, dt, &mut sum);

        let bank = |carry: &mut f64, add: f64| -> u64 {
            *carry += add;
            let whole = carry.floor();
            *carry -= whole;
            whole as u64
        };
        let h2o = bank(&mut self.carry_h2o_umol, sum.h2o_umol);
        let res = bank(&mut self.carry_residue_mg, sum.residue_mg);
        self.totals.h2o_umol += h2o;
        self.totals.residue_mg += res;
        self.residue_mg += res;
        // Metabolic water: into the reserve while it has room, else the bladder.
        let w = bank(&mut self.carry_metabolic_w, h2o as f64 * p.w_per_umol_h2o);
        let into_reserve = w.min(self.water_room_w(p));
        self.water_w += into_reserve;
        self.bladder_w += w - into_reserve;
        self.totals.metabolic_water_w += w;
        Burn {
            o2_umol: sum.o2_umol,
            co2_umol: sum.co2_umol,
            supplied: 1.0,
            shortfall_j,
        }
    }

    /// Hands food from the gut to the energy store: the energy of whole milligrams, up to the
    /// absorption rate and the room in the store. The residue share of what is absorbed is
    /// returned as residue.
    fn absorb(&mut self, p: &NeedsParams, dt: f64, sum: &mut Products) {
        let room = p.energy_store_full_j.saturating_sub(self.energy_store_j) as f64;
        if self.gut.is_empty() || room <= 0.0 {
            self.carry_absorb_j = 0.0;
            return;
        }
        let mut budget = self.carry_absorb_j + (p.absorption_w * dt).min(room);
        while budget > 0.0 {
            let Some((&id, &mg)) = self.gut.iter().next() else {
                break;
            };
            let Some(spec) = p.foods.get(&id) else {
                self.gut.remove(&id);
                sum.residue_mg += mg as f64;
                continue;
            };
            let n = ((budget / spec.energy_j_mg).floor() as u64).min(mg);
            if n > 0 {
                budget -= n as f64 * spec.energy_j_mg;
                self.carry_store_j += n as f64 * spec.energy_j_mg;
                let whole = self.carry_store_j.floor();
                self.carry_store_j -= whole;
                self.energy_store_j =
                    (self.energy_store_j + whole as u64).min(p.energy_store_full_j);
                self.totals.absorbed_mg += n;
                self.totals.absorbed_energy_j += whole as u64;
                sum.residue_mg += n as f64 * spec.residue_mg_mg;
            }
            if n == mg {
                self.gut.remove(&id);
            } else {
                if let Some(held) = self.gut.get_mut(&id) {
                    *held = mg - n;
                }
                break;
            }
        }
        self.carry_absorb_j = budget.max(0.0);
    }

    /// Mass in the gut in mg.
    pub fn gut_mg(&self) -> u64 {
        self.gut.values().sum()
    }

    /// The energy store as a fraction of full.
    pub fn energy_fraction(&self, p: &NeedsParams) -> f64 {
        self.energy_store_j as f64 / p.energy_store_full_j as f64
    }

    /// Moves up to `mg` of a food from the caller (who has taken it from the inventory) into
    /// the gut; returns what fits. Not food, or a full gut, gives zero.
    pub fn room_for(&self, p: &NeedsParams, id: MaterialId, mg: u64) -> u64 {
        if !p.foods.contains_key(&id) {
            return 0;
        }
        mg.min(p.gut_capacity_mg.saturating_sub(self.gut_mg()))
    }

    /// Puts `mg` of food into the gut (the caller took it from the inventory and asked
    /// [`Needs::room_for`]). A meal that is served warm gives its warmth to the body.
    pub fn eat(&mut self, p: &NeedsParams, id: MaterialId, mg: u64) {
        if let Some((j_mg_k, served_k)) = p.served.get(&id) {
            let heat_j = mg as f64 * j_mg_k * (served_k - self.core_k).max(0.0);
            self.core_k += heat_j / p.heat_capacity_j_k;
            self.totals.meal_heat_j += heat_j;
        }
        if mg > 0 {
            *self.gut.entry(id).or_insert(0) += mg;
            self.totals.eaten_mg += mg;
        }
    }

    /// Takes the residue the body owes the world, in mg.
    pub fn take_residue_mg(&mut self) -> u64 {
        std::mem::take(&mut self.residue_mg)
    }

    fn discard_owed(&mut self, p: &NeedsParams) {
        self.totals.discarded_co2_umol += self.co2_owed_umol;
        self.totals.discarded_vapour_w += self.vapour_owed_w;
        self.totals.discarded_heat_mj += self.heat_owed_mj.unsigned_abs();
        self.co2_owed_umol = 0;
        self.vapour_owed_w = 0;
        self.heat_owed_mj = 0;
        let _ = p;
    }

    /// Whether every need is comfortable (health may regenerate).
    pub fn comfortable(&self, p: &NeedsParams) -> bool {
        let h = &p.data.heat;
        self.o2_fraction(p) >= 0.5
            && self.water_fraction(p) >= 0.1
            && self.energy_fraction(p) >= 0.1
            && self.core_k > f64::from(h.hypothermia_k)
            && self.core_k < f64::from(h.hyperthermia_k)
    }

    /// The needs as written to the player file. Amounts in a request that has not been answered
    /// go back into the buffers (a save never loses them; if the atmosphere had already applied
    /// that request the amounts exist twice, by at most one tick of exhaled gas).
    pub fn to_save(&self, p: &NeedsParams, registry: &MaterialRegistry) -> NeedsSave {
        let mut s = NeedsSave {
            o2_store_umol: self.o2_store_umol,
            core_k: self.core_k,
            water_w: self.water_w,
            bladder_w: self.bladder_w,
            co2_owed_umol: self.co2_owed_umol,
            vapour_owed_w: self.vapour_owed_w,
            heat_owed_mj: self.heat_owed_mj,
            totals: self.totals,
            gut: self
                .gut
                .iter()
                .map(|(&id, &mg)| {
                    (
                        registry
                            .get(id)
                            .map_or_else(|| format!("#{}", id.0), |m| m.name.clone()),
                        mg,
                    )
                })
                .collect(),
            energy_store_j: Some(self.energy_store_j),
            residue_mg: self.residue_mg,
            wet_mg: self.wet_mg,
        };
        if let Some(r) = &self.inflight {
            s.co2_owed_umol += u64::from(r.give_umol[p.slot_co2]);
            s.vapour_owed_w += p.lumps_of(r.give_umol[p.slot_vapour]) * p.lump_w;
            s.heat_owed_mj += i64::from(r.energy_mj);
        }
        s
    }

    /// Restores the needs from the player file; values outside their range are clamped.
    ///
    /// A gut that names a material the registry does not have is an error (the mass is never
    /// dropped silently). A file without a store (older than the food) has a full one.
    pub fn from_save(
        p: &NeedsParams,
        s: &NeedsSave,
        registry: &MaterialRegistry,
    ) -> Result<Self, String> {
        let mut n = Self::new(p);
        for (name, mg) in &s.gut {
            let id = registry
                .id_of(name)
                .ok_or_else(|| format!("the saved gut holds the unknown material `{name}`"))?;
            *n.gut.entry(id).or_insert(0) += *mg;
        }
        if let Some(j) = s.energy_store_j {
            n.energy_store_j = j.min(p.energy_store_full_j);
        }
        n.residue_mg = s.residue_mg;
        n.wet_mg = s.wet_mg.min(p.soaked_mg);
        n.o2_store_umol = s.o2_store_umol.min(p.o2_store_full_umol);
        if s.core_k.is_finite() {
            n.core_k = s.core_k.clamp(CORE_BOUNDS_K.0, CORE_BOUNDS_K.1);
        }
        n.water_w = s.water_w.min(p.reserve_w);
        n.bladder_w = s.bladder_w;
        n.co2_owed_umol = s.co2_owed_umol;
        n.vapour_owed_w = s.vapour_owed_w;
        n.heat_owed_mj = s.heat_owed_mj;
        n.totals = s.totals;
        Ok(n)
    }
}

/// The needs in the player file (version 3; the gut, the store and the residue are version 4's
/// and have defaults, so an older file reads with an empty gut and a full store).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NeedsSave {
    /// Oxygen in the store in umol.
    pub o2_store_umol: u64,
    /// Core temperature in K.
    pub core_k: f64,
    /// Water reserve in `W` (1/255 of a hydro unit).
    pub water_w: u64,
    /// Urine in the bladder in `W`.
    pub bladder_w: u64,
    /// CO2 owed to the air in umol.
    #[serde(default)]
    pub co2_owed_umol: u64,
    /// Vapour owed to the air as water in `W`.
    #[serde(default)]
    pub vapour_owed_w: u64,
    /// Heat owed to the air in mJ.
    #[serde(default)]
    pub heat_owed_mj: i64,
    /// Totals of the books.
    #[serde(default)]
    pub totals: NeedsTotals,
    /// The gut: food by material name, in mg (version 4).
    #[serde(default)]
    pub gut: Vec<(String, u64)>,
    /// The energy store in J; none (an older file) is a full store.
    #[serde(default)]
    pub energy_store_j: Option<u64>,
    /// Residue owed to the world, in mg.
    #[serde(default)]
    pub residue_mg: u64,
    /// Water in the clothes, in mg (version 5).
    #[serde(default)]
    pub wet_mg: u64,
}
