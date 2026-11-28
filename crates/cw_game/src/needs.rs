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
//!   water or in rock. A tick in which the store cannot pay the use is hypoxia.
//! - **Core temperature.** `C dT/dt = M - Q_dry - Q_evaporation - heat of the gases given` plus
//!   the sensible energy of the oxygen taken in. `Q_dry = U (T_core - T_air)` with the
//!   conductance of the tissue, the clothing and the still-air surface in series; shivering and
//!   sweating are proportional controllers around the set point. Everything the body loses that
//!   is not latent heat of vapour goes into the head cell's gas, in mJ, through the port.
//! - **Water.** The reserve drains through breath, sweat and insensible loss and the basal
//!   urine, all at physical rates times the day length factor, which a test sets to 1. Only the
//!   physical evaporation goes to the air as vapour (air and heat are physical, decision 1);
//!   the game-time rest of it and the urine go to the bladder as liquid. Drinking and voiding
//!   are in [`crate::water`].
//! - **Damage** per second from data for each hazard; see [`Hazard`].
//!
//! # Limits (documented, not hidden)
//!
//! Food and the energy store are task D: shivering and activity cost nothing from a store here.
//! The metabolic water and the carbon of the CO2 do not come from a body mass. The latent heat of
//! the water the body evaporates is carried off by the vapour and not booked in the cell's
//! energy (`NeedsTotals::latent_j` counts it). Immersion does not change the heat loss.

use cw_core::ids::MaterialId;
use cw_data::{GasKind, GasRegistry, MaterialRegistry, NeedsData, Phase, PlayerData};
use cw_sim::units::{FULL_FILL, VOXEL_SIZE_M64, W_PER_FILL};
use cw_sim::{AIR_SLOTS, AirOutcome, AirRequest, AirView};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Gas constant in J/(mol K) (CODATA 2018), for the partial pressures of the head cell.
const GAS_CONSTANT_J_MOLK: f64 = cw_data::GAS_CONSTANT_J_MOLK;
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
}

/// Number of [`Hazard`]s.
pub const HAZARDS: usize = 10;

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
    /// Whole-body conductance from the core to the air in W/K.
    pub conductance_w_k: f64,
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
        let r_total = f64::from(h.tissue_resistance_m2k_w)
            + f64::from(h.clothing_insulation_clo) * CLO_M2K_W
            + 1.0 / f64::from(h.convection_w_m2k + h.radiation_w_m2k);
        Ok(Self {
            data: n.clone(),
            body_mass_kg: f64::from(data.body.mass_kg),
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
            Activity::Sprinting => f.sprinting,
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
    /// An atmosphere answers requests (else nothing is exchanged and the buffers are not kept).
    pub connected: bool,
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
}

/// What a tick of the needs did.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StepOutput {
    /// Damage dealt this tick by each hazard in hp, indexed by [`Hazard::index`].
    pub damage_hp: [f64; HAZARDS],
    /// Oxygen was short this tick (the store could not pay the use).
    pub short_of_oxygen: bool,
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
            inflight: None,
            carry_o2_burnt: 0.0,
            carry_o2_intake: 0.0,
            carry_co2: 0.0,
            carry_vapour_w: 0.0,
            carry_extra_w: 0.0,
            carry_urine_w: 0.0,
            carry_heat_mj: 0.0,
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
        let metabolic_w = p.activity_w(input.activity) + shiver_w;
        let o2_f = p.o2_umol_per_s(metabolic_w) * dt;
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
        // CO2 follows the oxygen the body really burnt.
        self.carry_co2 += burnt as f64 * f64::from(d.metabolism.respiratory_quotient);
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
        let q_dry_w = p.conductance_w_k * (self.core_k - air.temperature_k);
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
        self.core_k = self.core_k.clamp(CORE_BOUNDS_K.0, CORE_BOUNDS_K.1);
        self.totals.latent_j += latent_w * dt;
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
        if !input.connected {
            // No atmosphere: nothing to exchange with. What the body owes is dropped, and
            // counted, rather than kept for ever.
            self.discard_owed(p);
            return (out, None);
        }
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
            && self.core_k > f64::from(h.hypothermia_k)
            && self.core_k < f64::from(h.hyperthermia_k)
    }

    /// The needs as written to the player file. Amounts in a request that has not been answered
    /// go back into the buffers (a save never loses them; if the atmosphere had already applied
    /// that request the amounts exist twice, by at most one tick of exhaled gas).
    pub fn to_save(&self, p: &NeedsParams) -> NeedsSave {
        let mut s = NeedsSave {
            o2_store_umol: self.o2_store_umol,
            core_k: self.core_k,
            water_w: self.water_w,
            bladder_w: self.bladder_w,
            co2_owed_umol: self.co2_owed_umol,
            vapour_owed_w: self.vapour_owed_w,
            heat_owed_mj: self.heat_owed_mj,
            totals: self.totals,
        };
        if let Some(r) = &self.inflight {
            s.co2_owed_umol += u64::from(r.give_umol[p.slot_co2]);
            s.vapour_owed_w += p.lumps_of(r.give_umol[p.slot_vapour]) * p.lump_w;
            s.heat_owed_mj += i64::from(r.energy_mj);
        }
        s
    }

    /// Restores the needs from the player file; values outside their range are clamped.
    pub fn from_save(p: &NeedsParams, s: &NeedsSave) -> Self {
        let mut n = Self::new(p);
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
        n
    }
}

/// The needs in the player file (version 3).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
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
}
