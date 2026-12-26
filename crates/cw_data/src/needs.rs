//! The needs of the player (`assets/data/player.ron`, section `needs`, M6 task C): metabolism,
//! breathing, body heat, body water and health. The sources are in the data file; the model that
//! reads them is `cw_game::needs`.

use serde::{Deserialize, Serialize};

/// Multiples of the resting metabolic rate for each activity (METs).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActivityFactors {
    /// Standing or moving the view only.
    pub idle: f32,
    /// Walking (sprinting is `MovementData::sprint_energy_mult` times it).
    pub walking: f32,
    /// Digging with a tool.
    pub digging: f32,
    /// Swimming.
    pub swimming: f32,
}

/// How fast the body burns oxygen.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetabolismData {
    /// Metabolic rate at one MET in W per kg of body mass.
    pub resting_w_per_kg: f32,
    /// Energy released per litre of O2 (dry, at 0 C and 101.325 kPa) in J.
    pub oxycaloric_j_per_l: f32,
    /// Molar volume of an ideal gas at 0 C and 101.325 kPa in L/mol.
    pub molar_volume_stp_l_mol: f32,
    /// CO2 produced per O2 consumed (mol/mol).
    pub respiratory_quotient: f32,
    /// Multiples of the resting rate by activity.
    pub activity: ActivityFactors,
}

impl MetabolismData {
    /// Energy released per mole of O2 consumed in J.
    pub fn j_per_mol_o2(&self) -> f64 {
        f64::from(self.oxycaloric_j_per_l) * f64::from(self.molar_volume_stp_l_mol)
    }
}

/// A gas that harms when inspired above a partial pressure.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToxinData {
    /// Name of the species in `gases.ron`.
    pub species: String,
    /// Partial pressure above which it harms, in Pa.
    pub threshold_pa: f32,
    /// Damage per second per kPa above the threshold, in hp.
    pub damage_hp_per_s_per_kpa: f32,
}

/// An aerosol (smoke) that harms above a mass concentration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SmokeData {
    /// Name of the aerosol species in `gases.ron`.
    pub species: String,
    /// Mass concentration above which it harms, in kg/m3.
    pub threshold_kg_m3: f32,
    /// Damage per second per g/m3 above the threshold, in hp.
    pub damage_hp_per_s_per_g_m3: f32,
}

/// Breathing and the oxygen store.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AirData {
    /// Name of the oxygen species.
    pub oxygen: String,
    /// Name of the carbon dioxide species.
    pub carbon_dioxide: String,
    /// Name of the water vapour species.
    pub vapour: String,
    /// The O2 the body holds when full, in litres at STP.
    pub o2_store_l_stp: f32,
    /// Time constant of the refill from the deficit in s.
    pub refill_time_s: f32,
    /// Inspired O2 partial pressure at and above which the uptake is complete, in Pa.
    pub o2_pressure_full_pa: f32,
    /// Inspired O2 partial pressure at and below which there is no uptake, in Pa.
    pub o2_pressure_min_pa: f32,
    /// Water vapour exhaled per mole of O2 consumed (mol/mol).
    pub exhaled_vapour_mol_per_mol_o2: f32,
    /// Temperature of the exhaled gas in K.
    pub exhaled_air_temperature_k: f32,
    /// Damage per second while the O2 store is empty, in hp.
    pub hypoxia_damage_hp_per_s: f32,
    /// O2 partial pressure of the air when there is no atmosphere to read, in Pa.
    pub ambient_o2_pressure_pa: f32,
    /// Temperature of the air when there is no atmosphere to read, in K.
    pub ambient_temperature_k: f32,
    /// Gases that harm.
    pub toxins: Vec<ToxinData>,
    /// Smoke that harms.
    pub smoke: SmokeData,
}

/// Body heat.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeatData {
    /// Body surface area in m2.
    pub body_surface_area_m2: f32,
    /// Specific heat of the body in J/(kg K).
    pub specific_heat_j_kgk: f32,
    /// Set point of the core temperature in K.
    pub set_point_k: f32,
    /// Resistance from the core to the skin in m2 K/W.
    pub tissue_resistance_m2k_w: f32,
    /// Insulation of the clothing in clo (1 clo = 0.155 m2 K/W).
    pub clothing_insulation_clo: f32,
    /// Convection coefficient of the skin or clothing surface in W/(m2 K).
    pub convection_w_m2k: f32,
    /// Radiation coefficient (linearised) in W/(m2 K).
    pub radiation_w_m2k: f32,
    /// Shivering heat per K of core temperature below the set point in W/K.
    pub shiver_gain_w_k: f32,
    /// Largest shivering heat in W.
    pub shiver_max_w: f32,
    /// Sweat per K of core temperature above the set point in kg/(s K).
    pub sweat_gain_kg_s_k: f32,
    /// Largest sweat rate in kg/s.
    pub sweat_max_kg_s: f32,
    /// Latent heat of evaporation of sweat and breath water in J/kg.
    pub latent_heat_j_kg: f32,
    /// Water lost through the skin without sweating in kg/day.
    pub insensible_water_kg_day: f32,
    /// Core temperature below which hypothermia damages, in K.
    pub hypothermia_k: f32,
    /// Damage per second per K below it, in hp.
    pub hypothermia_damage_hp_per_s_k: f32,
    /// Core temperature above which hyperthermia damages, in K.
    pub hyperthermia_k: f32,
    /// Damage per second per K above it, in hp.
    pub hyperthermia_damage_hp_per_s_k: f32,
    /// Air temperature above which breathing and standing in it burns, in K.
    pub burn_air_temperature_k: f32,
    /// Damage per second per K above it, in hp.
    pub burn_damage_hp_per_s_k: f32,
    /// Damage per second while touching a burning voxel, in hp.
    pub contact_burn_damage_hp_per_s: f32,
}

/// What the weather and a fire do to the body (the wet clothes, the wind, the glow).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExposureData {
    /// Forced convection in wind of `v` m/s: this times `v ^ wind_exponent`, in W/(m2 K).
    pub wind_convection_w_m2k: f32,
    /// See `wind_convection_w_m2k`.
    pub wind_exponent: f32,
    /// Water the clothes and the skin hold when soaked, in kg.
    pub soaked_kg: f32,
    /// Area that catches rain, in m2 (1 mm of rain on it is 1 kg per m2).
    pub rain_area_m2: f32,
    /// Share of the clothing's insulation lost when soaked.
    pub soaked_insulation_loss: f32,
    /// Evaporative over convective coefficient (Lewis relation), in K/kPa.
    pub lewis_k_kpa: f32,
    /// How far the vapour pressure of the air lies below that of the wet clothes, in kPa.
    pub vapour_deficit_kpa: f32,
    /// Area of the body that faces a fire, in m2.
    pub fire_facing_area_m2: f32,
    /// Share of the glow on soaked clothes that dries them instead of warming the body.
    pub fire_drying_share: f32,
    /// The warmth of a fire is taken up in full this far below the set point of the core, in K,
    /// and less and less above that (one turns away or steps back).
    pub fire_comfort_k: f32,
    /// A fire farther away than this is not felt, in m.
    pub fire_reach_m: f32,
    /// Nothing colder than this counts as a fire, in K.
    pub fire_min_k: f32,
    /// Temperature at which a burning voxel glows, in K.
    pub burning_voxel_k: f32,
    /// Glowing area of a burning voxel, in m2.
    pub burning_voxel_area_m2: f32,
    /// Glow from which the body feels a fire, in W/m2.
    pub fire_felt_w_m2: f32,
    /// Height above the head up to which a roof shelters, in m.
    pub roof_reach_m: f32,
    /// Distance within which a wall shelters, in m.
    pub wall_reach_m: f32,
}

/// Body water.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WaterData {
    /// The reserve above the dehydration threshold when full, in kg.
    pub reserve_kg: f32,
    /// Basal urine in kg/day (physical rate; the day length factor applies).
    pub urine_kg_day: f32,
    /// The bladder is emptied at this mass in kg.
    pub bladder_void_kg: f32,
    /// Drinking rate in kg/s.
    pub drink_rate_kg_s: f32,
    /// Reach for drinking in m.
    pub drink_reach_m: f32,
    /// Damage per second while the reserve is empty, in hp.
    pub dehydration_damage_hp_per_s: f32,
}

/// Health and what hurts it besides the needs.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HealthData {
    /// Full health in hp.
    pub max_hp: f32,
    /// Regeneration in hp/s while the needs are met.
    pub regen_hp_per_s: f32,
    /// Landing speed at which the damage of a fall is the whole health, in m/s.
    pub fall_lethal_speed_m_s: f32,
    /// Damage per second while a body pins the player, in hp.
    pub crush_hp_per_s: f32,
    /// Distance within which the player picks up a stash, in m.
    pub stash_pickup_radius_m: f32,
}

/// The body's own reserve, which burns when the gut is empty: its elements and its energy per
/// kg, checked against the same respiration rule as a food (`reactions.ron`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReserveData {
    /// Ultimate analysis of the reserve as (element, mass fraction).
    pub elements: Vec<(String, f32)>,
    /// Energy released per kg of reserve burnt, in J.
    pub energy_j_kg: f32,
}

/// Food: the gut, the energy store and starvation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoodData {
    /// The most food the gut holds, in kg.
    pub gut_capacity_kg: f32,
    /// The mass one eat action moves from the inventory into the gut, in kg.
    pub bite_kg: f32,
    /// The energy store when full, in MJ.
    pub energy_store_mj: f32,
    /// The most food energy the gut hands to the store, in W of game time (J per second of
    /// game time); the gut first burns what the metabolism needs.
    pub absorption_w: f32,
    /// The mass of raw food roasted at a time, in kg.
    pub roast_kg: f32,
    /// Damage per second while the energy store is empty, in hp.
    pub starvation_damage_hp_per_s: f32,
    /// What the body burns when the gut is empty.
    pub reserve: ReserveData,
}

/// The `needs` section of `player.ron`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NeedsData {
    /// Metabolism.
    pub metabolism: MetabolismData,
    /// Breathing.
    pub air: AirData,
    /// Body heat.
    pub heat: HeatData,
    /// Wind, rain and fire.
    pub exposure: ExposureData,
    /// Body water.
    pub water: WaterData,
    /// Health.
    pub health: HealthData,
    /// Food.
    pub food: FoodData,
}

fn positive(name: &str, v: f32) -> Result<(), String> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(format!("needs.{name} must be positive and finite, got {v}"))
    }
}

fn non_negative(name: &str, v: f32) -> Result<(), String> {
    if v.is_finite() && v >= 0.0 {
        Ok(())
    } else {
        Err(format!(
            "needs.{name} must be non-negative and finite, got {v}"
        ))
    }
}

impl NeedsData {
    /// Checks every value against its range. `fall_injury_speed_m_s` is the injury speed of the
    /// `injury` section, which the lethal fall speed must exceed.
    pub fn validate(&self, fall_injury_speed_m_s: f32) -> Result<(), String> {
        let (m, a, h, w, hp) = (
            &self.metabolism,
            &self.air,
            &self.heat,
            &self.water,
            &self.health,
        );
        positive("metabolism.resting_w_per_kg", m.resting_w_per_kg)?;
        positive("metabolism.oxycaloric_j_per_l", m.oxycaloric_j_per_l)?;
        positive(
            "metabolism.molar_volume_stp_l_mol",
            m.molar_volume_stp_l_mol,
        )?;
        positive("metabolism.respiratory_quotient", m.respiratory_quotient)?;
        let f = &m.activity;
        for (n, v) in [
            ("idle", f.idle),
            ("walking", f.walking),
            ("digging", f.digging),
            ("swimming", f.swimming),
        ] {
            positive(&format!("metabolism.activity.{n}"), v)?;
        }
        if m.respiratory_quotient > 1.5 || m.resting_w_per_kg > 5.0 {
            return Err(
                "needs.metabolism: respiratory quotient above 1.5 or rate above 5 W/kg".into(),
            );
        }
        for (n, s) in [
            ("oxygen", &a.oxygen),
            ("carbon_dioxide", &a.carbon_dioxide),
            ("vapour", &a.vapour),
            ("smoke.species", &a.smoke.species),
        ] {
            if s.is_empty() {
                return Err(format!("needs.air.{n} is empty"));
            }
        }
        positive("air.o2_store_l_stp", a.o2_store_l_stp)?;
        positive("air.refill_time_s", a.refill_time_s)?;
        positive("air.o2_pressure_full_pa", a.o2_pressure_full_pa)?;
        non_negative("air.o2_pressure_min_pa", a.o2_pressure_min_pa)?;
        if a.o2_pressure_min_pa >= a.o2_pressure_full_pa {
            return Err("needs.air.o2_pressure_min_pa must be below o2_pressure_full_pa".into());
        }
        non_negative(
            "air.exhaled_vapour_mol_per_mol_o2",
            a.exhaled_vapour_mol_per_mol_o2,
        )?;
        positive("air.exhaled_air_temperature_k", a.exhaled_air_temperature_k)?;
        non_negative("air.hypoxia_damage_hp_per_s", a.hypoxia_damage_hp_per_s)?;
        positive("air.ambient_o2_pressure_pa", a.ambient_o2_pressure_pa)?;
        positive("air.ambient_temperature_k", a.ambient_temperature_k)?;
        for t in &a.toxins {
            if t.species.is_empty() {
                return Err("needs.air.toxins: an entry without a species".into());
            }
            non_negative("air.toxins.threshold_pa", t.threshold_pa)?;
            non_negative(
                "air.toxins.damage_hp_per_s_per_kpa",
                t.damage_hp_per_s_per_kpa,
            )?;
        }
        non_negative("air.smoke.threshold_kg_m3", a.smoke.threshold_kg_m3)?;
        non_negative(
            "air.smoke.damage_hp_per_s_per_g_m3",
            a.smoke.damage_hp_per_s_per_g_m3,
        )?;
        for (n, v) in [
            ("heat.body_surface_area_m2", h.body_surface_area_m2),
            ("heat.specific_heat_j_kgk", h.specific_heat_j_kgk),
            ("heat.set_point_k", h.set_point_k),
            ("heat.tissue_resistance_m2k_w", h.tissue_resistance_m2k_w),
            ("heat.convection_w_m2k", h.convection_w_m2k),
            ("heat.radiation_w_m2k", h.radiation_w_m2k),
            ("heat.sweat_max_kg_s", h.sweat_max_kg_s),
            ("heat.latent_heat_j_kg", h.latent_heat_j_kg),
            ("heat.hypothermia_k", h.hypothermia_k),
            ("heat.hyperthermia_k", h.hyperthermia_k),
            ("heat.burn_air_temperature_k", h.burn_air_temperature_k),
        ] {
            positive(n, v)?;
        }
        for (n, v) in [
            ("heat.clothing_insulation_clo", h.clothing_insulation_clo),
            ("heat.shiver_gain_w_k", h.shiver_gain_w_k),
            ("heat.shiver_max_w", h.shiver_max_w),
            ("heat.sweat_gain_kg_s_k", h.sweat_gain_kg_s_k),
            ("heat.insensible_water_kg_day", h.insensible_water_kg_day),
            (
                "heat.hypothermia_damage_hp_per_s_k",
                h.hypothermia_damage_hp_per_s_k,
            ),
            (
                "heat.hyperthermia_damage_hp_per_s_k",
                h.hyperthermia_damage_hp_per_s_k,
            ),
            ("heat.burn_damage_hp_per_s_k", h.burn_damage_hp_per_s_k),
            (
                "heat.contact_burn_damage_hp_per_s",
                h.contact_burn_damage_hp_per_s,
            ),
        ] {
            non_negative(n, v)?;
        }
        if !(h.hypothermia_k < h.set_point_k && h.set_point_k < h.hyperthermia_k) {
            return Err(
                "needs.heat: hypothermia_k < set_point_k < hyperthermia_k must hold".into(),
            );
        }
        if h.burn_air_temperature_k < h.hyperthermia_k {
            return Err("needs.heat.burn_air_temperature_k is below the hyperthermia limit".into());
        }
        let x = &self.exposure;
        for (n, v) in [
            ("exposure.wind_convection_w_m2k", x.wind_convection_w_m2k),
            ("exposure.wind_exponent", x.wind_exponent),
            ("exposure.soaked_kg", x.soaked_kg),
            ("exposure.rain_area_m2", x.rain_area_m2),
            ("exposure.lewis_k_kpa", x.lewis_k_kpa),
            ("exposure.vapour_deficit_kpa", x.vapour_deficit_kpa),
            ("exposure.fire_facing_area_m2", x.fire_facing_area_m2),
            ("exposure.fire_comfort_k", x.fire_comfort_k),
            ("exposure.fire_reach_m", x.fire_reach_m),
            ("exposure.fire_min_k", x.fire_min_k),
            ("exposure.burning_voxel_k", x.burning_voxel_k),
            ("exposure.burning_voxel_area_m2", x.burning_voxel_area_m2),
            ("exposure.fire_felt_w_m2", x.fire_felt_w_m2),
            ("exposure.roof_reach_m", x.roof_reach_m),
            ("exposure.wall_reach_m", x.wall_reach_m),
        ] {
            positive(n, v)?;
        }
        for (n, v) in [
            ("soaked_insulation_loss", x.soaked_insulation_loss),
            ("fire_drying_share", x.fire_drying_share),
        ] {
            if !(0.0..1.0).contains(&v) {
                return Err(format!("needs.exposure.{n} must be 0 to below 1, got {v}"));
            }
        }
        // The scan for burning voxels covers this radius.
        if x.fire_reach_m > 8.0 {
            return Err("needs.exposure.fire_reach_m is above 8 m".into());
        }
        positive("water.reserve_kg", w.reserve_kg)?;
        positive("water.bladder_void_kg", w.bladder_void_kg)?;
        positive("water.drink_rate_kg_s", w.drink_rate_kg_s)?;
        positive("water.drink_reach_m", w.drink_reach_m)?;
        non_negative("water.urine_kg_day", w.urine_kg_day)?;
        non_negative(
            "water.dehydration_damage_hp_per_s",
            w.dehydration_damage_hp_per_s,
        )?;
        let f = &self.food;
        positive("food.gut_capacity_kg", f.gut_capacity_kg)?;
        positive("food.bite_kg", f.bite_kg)?;
        positive("food.roast_kg", f.roast_kg)?;
        positive("food.energy_store_mj", f.energy_store_mj)?;
        positive("food.absorption_w", f.absorption_w)?;
        non_negative(
            "food.starvation_damage_hp_per_s",
            f.starvation_damage_hp_per_s,
        )?;
        positive("food.reserve.energy_j_kg", f.reserve.energy_j_kg)?;
        if f.bite_kg > f.gut_capacity_kg {
            return Err("needs.food.bite_kg exceeds the gut capacity".into());
        }
        positive("health.max_hp", hp.max_hp)?;
        non_negative("health.regen_hp_per_s", hp.regen_hp_per_s)?;
        non_negative("health.crush_hp_per_s", hp.crush_hp_per_s)?;
        positive("health.stash_pickup_radius_m", hp.stash_pickup_radius_m)?;
        if hp.fall_lethal_speed_m_s <= fall_injury_speed_m_s {
            return Err(
                "needs.health.fall_lethal_speed_m_s must exceed injury.fall_injury_speed_m_s"
                    .into(),
            );
        }
        Ok(())
    }
}
