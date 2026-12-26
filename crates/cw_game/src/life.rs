//! Life: the needs, the health they feed, the water port, death and respawn (M6 task C).
//!
//! [`Life::tick`] is what the player does once per simulation tick after its body has moved
//! ([`crate::Player::live`] calls it): it settles what the atmosphere and the hydro did with the
//! last requests, reads the air at the head, steps the needs, drinks, voids, picks up stashes,
//! turns the damage events of the tick into health loss and, at zero health, drops the inventory
//! into the world and starts a new life at the spawn point.
//!
//! # Damage
//!
//! Health is a number of hit points from 0 to `max_hp`. Each source has a rate in data (see
//! [`Hazard`]). The events that already exist are consumed here:
//!
//! - [`PlayerEvent::Landed`] (injurious): `max_hp x (v - v_injury) / (v_lethal - v_injury)`.
//! - [`PlayerEvent::Injured`] `Impact`: `max_hp x damage_fraction` per event; each event is a
//!   separate blow.
//! - [`PlayerEvent::Injured`] `Crush`: A2 reports the crush every tick while a body pins the
//!   player. Charging each report as a blow would count one pin dozens of times, so a pin is one
//!   *episode*: the damage of an episode is that of its strongest tick (the increase over the
//!   strongest so far is charged as it comes) plus `crush_hp_per_s` for as long as the reports
//!   continue. A tick without a report ends the episode.
//!
//! Health regenerates at `regen_hp_per_s` in a tick without damage while every need is
//! comfortable ([`Needs::comfortable`]).

use crate::death::{Stash, StashSave, drop_inventory};
use crate::exposure::{
    Exposure, HeatSource, LOOK_AROUND_INTERVAL_TICKS, UNDER_COVER, Weather, glow_w_m2, shelter,
};
use crate::interaction::Aim;
use crate::inventory::Inventory;
use crate::needs::{Activity, HAZARDS, Hazard, Needs, NeedsParams, NeedsSave, StepInput};
use crate::player::{InjuryCause, PlayerEvent};
use crate::water::{DrinkStatus, WaterLane, WaterOutput, find_drink_target, touches_burning};
use cw_core::glam::DVec3;
use cw_core::ids::MaterialId;
use cw_data::{InjuryData, MaterialRegistry};
use cw_physics::{MaterialClasses, StepReport};
use cw_sim::{AirOutcome, AirPort, CouplingPort, SimEvent, SoilMoisture};
use cw_voxel::{UnloadedPolicy, VoxelWorld};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Ticks between looks at the voxels around the body for fire (a few thousand voxel reads).
pub const CONTACT_BURN_INTERVAL_TICKS: u64 = 4;
/// How far outside the body's box a burning voxel still burns it, in m.
pub const CONTACT_BURN_MARGIN_M: f64 = 0.05;
/// Time constant of the recent-damage display, in s.
const RECENT_DAMAGE_TAU_S: f64 = 3.0;
/// Waste lands on a pile of waste within this distance of the feet, in m, else on a new pile.
const WASTE_PILE_RADIUS_M: f64 = 1.0;

/// Why an eat action moved nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EatError {
    /// The material has no food energy.
    NotFood,
    /// The inventory holds none of it.
    NoneLeft,
    /// The gut is full.
    GutFull,
}

/// What became of a portion of raw food on a fire.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Roasted {
    /// The raw food.
    pub raw: MaterialId,
    /// Mass of it, mg.
    pub raw_mg: u64,
    /// The roasted food.
    pub into: MaterialId,
    /// Mass of it, mg; the difference is steam.
    pub into_mg: u64,
}

/// The life of a player: needs, health, the water port, stashes and the spawn point.
#[derive(Clone, Debug)]
pub struct Life {
    params: Arc<NeedsParams>,
    needs: Needs,
    hp: f64,
    spawn_m: DVec3,
    stashes: Vec<Stash>,
    lane: WaterLane,
    crush_peak_fraction: f32,
    contact_burn: bool,
    /// Shelter and glow of the fires at the last look around.
    shelter: f32,
    glow_w_m2: f64,
    ticks: u64,
    deaths: u32,
    /// Damage of the last tick by hazard, and a decaying sum for the display.
    last_damage_hp: [f64; HAZARDS],
    recent_damage_hp: [f64; HAZARDS],
}

/// The world as the life sees it in one tick.
pub struct LiveEnv<'a> {
    /// Materials.
    pub registry: &'a MaterialRegistry,
    /// Classes by phase (for the water and the aim).
    pub classes: &'a MaterialClasses,
    /// What a ray does at an unloaded chunk.
    pub unloaded: UnloadedPolicy,
    /// The atmosphere, through its port.
    pub air: &'a AirPort,
    /// The hydro, through the lane of the coupling port (none without a hydro).
    pub hydro: Option<&'a CouplingPort>,
    /// The surface of the hydro water (none without a hydro).
    pub moisture: Option<&'a dyn SoilMoisture>,
    /// Injury data (the fall).
    pub injury: InjuryData,
    /// The weather in the open.
    pub weather: Weather,
    /// Hot things near the player that are not made of voxels.
    pub heat_sources: &'a [HeatSource],
}

/// What the player hands to its life in a tick.
pub struct LifeInput<'a> {
    /// What the body does.
    pub activity: Activity,
    /// The use key is held.
    pub drink: bool,
    /// What the last step of the body reported.
    pub report: &'a StepReport,
    /// Feet, in world metres.
    pub feet_m: DVec3,
    /// Eye, in world metres.
    pub eye_m: DVec3,
    /// View yaw and pitch in radians.
    pub view: (f32, f32),
    /// Box of the body: min and max in world metres.
    pub body_box: (DVec3, DVec3),
    /// Events of the tick (landings, blows), oldest first.
    pub events: &'a [PlayerEvent],
    /// Tick length in s.
    pub dt_s: f64,
}

/// What a life tick did.
#[derive(Default)]
pub struct LifeOutput {
    /// Events for the simulations.
    pub sim_events: Vec<SimEvent>,
    /// Events for the app (deaths).
    pub events: Vec<PlayerEvent>,
    /// The player died this tick and must be put back at the spawn point.
    pub respawn: Option<DVec3>,
}

/// The life in the player file (version 3).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LifeSave {
    /// Needs.
    pub needs: NeedsSave,
    /// Health in hp.
    pub health_hp: f64,
    /// Where the player respawns, in world metres.
    pub spawn_point_m: [f64; 3],
    /// Stashes left by earlier deaths.
    #[serde(default)]
    pub stashes: Vec<StashSave>,
    /// Deaths so far.
    #[serde(default)]
    pub deaths: u32,
}

impl Life {
    /// A new life at full health with full stores.
    pub fn new(params: Arc<NeedsParams>, spawn_m: DVec3) -> Self {
        let needs = Needs::new(&params);
        let hp = f64::from(params.data.health.max_hp);
        Self {
            params,
            needs,
            hp,
            spawn_m,
            stashes: Vec::new(),
            lane: WaterLane::new(),
            crush_peak_fraction: 0.0,
            contact_burn: false,
            shelter: 0.0,
            glow_w_m2: 0.0,
            ticks: 0,
            deaths: 0,
            last_damage_hp: [0.0; HAZARDS],
            recent_damage_hp: [0.0; HAZARDS],
        }
    }

    /// A life from the player file. A stash that names a material the registry does not have is
    /// an error (nothing is dropped silently).
    pub fn from_save(
        params: Arc<NeedsParams>,
        save: &LifeSave,
        registry: &MaterialRegistry,
    ) -> Result<Self, String> {
        let mut life = Self::new(Arc::clone(&params), DVec3::from_array(save.spawn_point_m));
        life.needs = Needs::from_save(&params, &save.needs, registry)?;
        life.hp = save
            .health_hp
            .clamp(0.0, f64::from(params.data.health.max_hp));
        for s in &save.stashes {
            let stash = Stash::from_save(s, registry)
                .ok_or_else(|| "a saved stash names an unknown material".to_string())?;
            life.stashes.push(stash);
        }
        life.deaths = save.deaths;
        Ok(life)
    }

    /// The life as written to the player file.
    pub fn to_save(&self, registry: &MaterialRegistry) -> LifeSave {
        LifeSave {
            needs: self.needs.to_save(&self.params, registry),
            health_hp: self.hp,
            spawn_point_m: self.spawn_m.to_array(),
            stashes: self.stashes.iter().map(|s| s.to_save(registry)).collect(),
            deaths: self.deaths,
        }
    }

    /// The constants of the needs, shared.
    pub fn params_arc(&self) -> Arc<NeedsParams> {
        Arc::clone(&self.params)
    }

    /// The constants of the needs.
    pub fn params(&self) -> &NeedsParams {
        &self.params
    }

    /// The state of the needs.
    pub fn needs(&self) -> &Needs {
        &self.needs
    }

    /// The state of the needs, for tests and the debug tools.
    pub fn needs_mut(&mut self) -> &mut Needs {
        &mut self.needs
    }

    /// Health in hp.
    pub fn health_hp(&self) -> f64 {
        self.hp
    }

    /// Full health in hp.
    pub fn max_hp(&self) -> f64 {
        f64::from(self.params.data.health.max_hp)
    }

    /// Sets the health (debug tools and tests).
    pub fn set_health_hp(&mut self, hp: f64) {
        self.hp = hp.clamp(0.0, self.max_hp());
    }

    /// Where the player starts a new life.
    pub fn spawn_m(&self) -> DVec3 {
        self.spawn_m
    }

    /// Stashes lying in the world.
    pub fn stashes(&self) -> &[Stash] {
        &self.stashes
    }

    /// How many times the player has died.
    pub fn deaths(&self) -> u32 {
        self.deaths
    }

    /// What the drinking is doing.
    pub fn drink_status(&self) -> DrinkStatus {
        self.lane.status()
    }

    /// Eats one bite (`NeedsParams::bite_mg`) of a food from the inventory: moves it into the
    /// gut, as much as the inventory holds and the gut has room for. Returns the mass moved in
    /// mg.
    pub fn eat(
        &mut self,
        inventory: &mut Inventory,
        material: MaterialId,
    ) -> Result<u64, EatError> {
        let p = Arc::clone(&self.params);
        if !p.foods.contains_key(&material) {
            return Err(EatError::NotFood);
        }
        let have = inventory.material_mg(material);
        if have == 0 {
            return Err(EatError::NoneLeft);
        }
        let take = self.needs.room_for(&p, material, p.bite_mg.min(have));
        if take == 0 {
            return Err(EatError::GutFull);
        }
        inventory
            .take(material, take)
            .map_err(|_| EatError::NoneLeft)?;
        self.needs.eat(&p, material, take);
        Ok(take)
    }

    /// Roasts a portion (`NeedsParams::roast_mg`) of a raw food of the inventory: the roasted
    /// food takes its place and the rest leaves as steam. Whether there is a fire is the caller's
    /// business. Returns what became of it, or `None` when it cannot be roasted or there is not
    /// enough of it.
    pub fn roast(
        &mut self,
        inventory: &mut Inventory,
        registry: &MaterialRegistry,
        raw: MaterialId,
    ) -> Option<Roasted> {
        let roasting = registry.get(raw)?.roasts_to.as_ref()?;
        let into = registry.id_of(&roasting.into)?;
        let raw_mg = inventory.material_mg(raw).min(self.params.roast_mg);
        let into_mg = (raw_mg as f64 * f64::from(roasting.mass_yield)).floor() as u64;
        if into_mg == 0 {
            return None;
        }
        inventory
            .exchange(&[(raw, raw_mg)], &[(into, into_mg)])
            .ok()?;
        self.needs.totals.roasted_raw_mg += raw_mg;
        self.needs.totals.roasted_steam_mg += raw_mg - into_mg;
        Some(Roasted {
            raw,
            raw_mg,
            into,
            into_mg,
        })
    }

    /// How sheltered the head is, 0 to 1 (see [`crate::shelter`]).
    pub fn shelter(&self) -> f32 {
        self.shelter
    }

    /// Whether there is a roof over the head that keeps the rain off.
    pub fn is_under_cover(&self) -> bool {
        self.shelter > UNDER_COVER
    }

    /// Whether the body feels the glow of a fire.
    pub fn is_by_a_fire(&self) -> bool {
        self.glow_w_m2 >= f64::from(self.params.data.exposure.fire_felt_w_m2)
    }

    /// Damage of the last tick by hazard (hp).
    pub fn last_damage_hp(&self) -> &[f64; HAZARDS] {
        &self.last_damage_hp
    }

    /// Damage over the last seconds by hazard (hp, decaying), for the display.
    pub fn recent_damage_hp(&self) -> &[f64; HAZARDS] {
        &self.recent_damage_hp
    }

    /// Water held by the body, in `W`, including what is owed to the air and on its way to or
    /// from the world: the player's term of a water ledger. A request to the hydro counts as
    /// the world's from the moment it is posted (a give) or as the body's from the moment it
    /// is applied (a take), so the sum with the hydro's and the voxels' is exact once the lane
    /// is empty ([`Life::water_in_flight_w`] is zero).
    pub fn water_total_w(&self) -> u64 {
        self.needs.water_total_w(&self.params)
    }

    /// Water that is in a request to the hydro: `(taking, giving)` in `W`.
    pub fn water_in_flight_w(&self) -> (u64, u64) {
        self.lane.in_flight_w()
    }

    /// One tick of life. See the module documentation for the order.
    #[allow(clippy::too_many_lines)]
    pub fn tick(
        &mut self,
        env: &LiveEnv<'_>,
        input: &LifeInput<'_>,
        world: &mut VoxelWorld,
        inventory: &mut Inventory,
    ) -> LifeOutput {
        let p = Arc::clone(&self.params);
        let dt = input.dt_s;
        let mut out = LifeOutput::default();
        self.ticks += 1;

        // 1. What the atmosphere and the hydro did with the last requests.
        if let Some(outcome) = env.air.take_outcome() {
            self.needs.settle_air(&p, &outcome);
        }
        if let Some(port) = env.hydro {
            let results = port.take_body_results();
            self.lane.settle(&p, &mut self.needs, &results);
        }

        // 2. The air at the head.
        let head = input
            .eye_m
            .div_euclid(DVec3::splat(f64::from(cw_core::consts::VOXEL_SIZE_M)))
            .as_ivec3();
        env.air.set_head(Some(head.to_array()));
        let connected = env.air.connected();
        let view = env.air.view();
        let air = p.sense(if connected { view.as_ref() } else { None });
        if self.ticks % CONTACT_BURN_INTERVAL_TICKS == 1 {
            self.contact_burn = touches_burning(
                world,
                input.body_box.0,
                input.body_box.1,
                CONTACT_BURN_MARGIN_M,
            );
        }
        if self.ticks % LOOK_AROUND_INTERVAL_TICKS == 1 {
            let x = &p.data.exposure;
            let middle_m = 0.5 * (input.body_box.0 + input.body_box.1);
            self.shelter = shelter(world, env.registry, x, input.eye_m);
            self.glow_w_m2 = glow_w_m2(world, env.registry, x, env.heat_sources, middle_m);
        }
        let may_post = connected && !env.air.request_pending();
        let (mut step, request) = self.needs.step(
            &p,
            &StepInput {
                dt_s: dt,
                activity: input.activity,
                head_submerged: input.report.eye_submerged,
                air,
                contact_burn: self.contact_burn,
                connected,
                exposure: Exposure::new(
                    env.weather,
                    self.shelter,
                    self.glow_w_m2,
                    input.report.immersion,
                ),
                may_post,
            },
        );
        if let Some(request) = request
            && !env.air.post(request)
        {
            // The port still holds a request (cannot happen with one writer): put it back.
            self.needs.settle_air(&p, &AirOutcome::default());
        }

        // 3. Drinking, voiding, stashes.
        let mut water = WaterOutput::default();
        if input.drink && !input.report.eye_submerged {
            let aim = Aim::from_view(input.eye_m, input.view.0, input.view.1);
            let target = find_drink_target(
                world,
                env.registry,
                env.classes,
                p.water_material,
                env.moisture,
                &aim,
                p.data.water.drink_reach_m,
                env.unloaded,
            );
            self.lane.drink(
                &p,
                &mut self.needs,
                world,
                env.hydro,
                target,
                dt,
                &mut water,
            );
        } else {
            self.lane = {
                let mut l = std::mem::take(&mut self.lane);
                l.reset_drinking();
                l
            };
        }
        self.lane.void(
            &p,
            &mut self.needs,
            world,
            env.hydro,
            input.feet_m,
            &mut water,
        );
        out.sim_events.append(&mut water.events);
        let centre =
            input.feet_m + DVec3::new(0.0, 0.5 * (input.body_box.1.y - input.body_box.0.y), 0.0);
        let radius = f64::from(p.data.health.stash_pickup_radius_m);
        let mut i = 0;
        while i < self.stashes.len() {
            if (DVec3::from_array(self.stashes[i].position_m) - centre).length() <= radius {
                if self.stashes[i].waste {
                    i += 1;
                    continue;
                }
                let s = self.stashes.remove(i);
                for (m, mg) in s.materials {
                    if inventory.add(m, mg).is_err() {
                        // Overflow of 64 bits of milligrams: keep it on the ground.
                        self.stashes.insert(
                            i,
                            Stash {
                                position_m: s.position_m,
                                materials: [(m, mg)].into_iter().collect(),
                                waste: false,
                            },
                        );
                        i += 1;
                    }
                }
            } else {
                i += 1;
            }
        }

        // The residue of the food returns to the world at the feet, as waste.
        if self.needs.residue_mg >= p.waste_drop_mg {
            let mg = self.needs.take_residue_mg();
            self.drop_waste(p.residue_material, mg, input.feet_m);
        }

        // 4. The damage events of the tick.
        let max_hp = f64::from(p.data.health.max_hp);
        let inj = env.injury;
        let lethal = f64::from(p.data.health.fall_lethal_speed_m_s);
        let mut crush_seen = false;
        for e in input.events {
            match *e {
                PlayerEvent::Landed {
                    impact_speed_m_s,
                    injurious: true,
                } => {
                    let v = f64::from(impact_speed_m_s);
                    let v0 = f64::from(inj.fall_injury_speed_m_s);
                    step.damage_hp[Hazard::Fall.index()] +=
                        max_hp * ((v - v0) / (lethal - v0)).max(0.0);
                }
                PlayerEvent::Injured {
                    damage_fraction,
                    cause: InjuryCause::Impact { .. },
                    ..
                } => {
                    step.damage_hp[Hazard::Impact.index()] += max_hp * f64::from(damage_fraction);
                }
                PlayerEvent::Injured {
                    damage_fraction,
                    cause: InjuryCause::Crush { .. },
                    ..
                } => {
                    crush_seen = true;
                    let excess = (damage_fraction - self.crush_peak_fraction).max(0.0);
                    self.crush_peak_fraction = self.crush_peak_fraction.max(damage_fraction);
                    step.damage_hp[Hazard::Crush.index()] += max_hp * f64::from(excess);
                }
                _ => {}
            }
        }
        if crush_seen {
            step.damage_hp[Hazard::Crush.index()] += f64::from(p.data.health.crush_hp_per_s) * dt;
        } else {
            self.crush_peak_fraction = 0.0;
        }

        // 5. Health.
        let total: f64 = step.damage_hp.iter().sum();
        self.last_damage_hp = step.damage_hp;
        let decay = (-dt / RECENT_DAMAGE_TAU_S).exp();
        for (r, d) in self.recent_damage_hp.iter_mut().zip(step.damage_hp) {
            *r = *r * decay + d;
        }
        self.hp -= total;
        if total == 0.0 && self.hp > 0.0 && self.needs.comfortable(&p) {
            self.hp = (self.hp + f64::from(p.data.health.regen_hp_per_s) * dt).min(max_hp);
        }
        if self.hp <= 0.0 {
            let cause = Hazard::ALL
                .into_iter()
                .max_by(|a, b| {
                    step.damage_hp[a.index()]
                        .partial_cmp(&step.damage_hp[b.index()])
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap_or(Hazard::Hypoxia);
            self.die(env, input, world, inventory, cause, &mut out);
        }
        out
    }

    /// Puts `mg` of waste on the pile within [`WASTE_PILE_RADIUS_M`] of the feet, or on a new
    /// pile there.
    fn drop_waste(&mut self, material: MaterialId, mg: u64, feet_m: DVec3) {
        let pile = self.stashes.iter_mut().find(|s| {
            s.waste && (DVec3::from_array(s.position_m) - feet_m).length() <= WASTE_PILE_RADIUS_M
        });
        match pile {
            Some(s) => *s.materials.entry(material).or_insert(0) += mg,
            None => self.stashes.push(Stash {
                position_m: feet_m.to_array(),
                materials: [(material, mg)].into_iter().collect(),
                waste: true,
            }),
        }
    }

    /// Death: the inventory goes back into the world, the water of the body too, and the player
    /// starts again at the spawn point with full stores and an empty inventory.
    ///
    /// The body's water (reserve and bladder) is given to the world where it fell, to the hydro
    /// when its window holds the place and else as liquid voxels (what is below one fill step
    /// of a voxel, 4 g, or has no room, is counted in `discarded_water_w`). The new body's
    /// reserve is made from nothing and counted in `created_w`: a respawn is the one place where
    /// the player makes water. What the old body still owed the air (CO2, vapour, heat) carries
    /// over, and so do the totals, so the books of a ledger across a death still close.
    fn die(
        &mut self,
        env: &LiveEnv<'_>,
        input: &LifeInput<'_>,
        world: &mut VoxelWorld,
        inventory: &mut Inventory,
        cause: Hazard,
        out: &mut LifeOutput,
    ) {
        let p = Arc::clone(&self.params);
        // What is in the gut and what the body still owes the world goes back with the rest.
        for (id, mg) in std::mem::take(&mut self.needs.gut) {
            if inventory.add(id, mg).is_err() {
                self.needs.gut.insert(id, mg);
            }
        }
        let residue = self.needs.take_residue_mg();
        if inventory.add(p.residue_material, residue).is_err() {
            self.needs.residue_mg = residue;
        }
        let report = drop_inventory(world, env.registry, inventory, input.feet_m);
        let voxels: u32 = report.voxels.values().sum();
        let stash_mg = report.stash.as_ref().map_or(0, Stash::mass_mg);
        out.sim_events.extend(report.events);
        if let Some(stash) = report.stash {
            self.stashes.push(stash);
        }
        self.deaths += 1;
        out.events.push(PlayerEvent::Died {
            hazard: cause,
            position_m: input.feet_m.to_array(),
            voxels_dropped: voxels,
            stash_mg,
        });
        let mut old = std::mem::replace(&mut self.needs, Needs::new(&p));
        let water = old.water_w + old.bladder_w;
        old.water_w = 0;
        old.bladder_w = 0;
        self.needs.totals = old.totals;
        self.needs.co2_owed_umol = old.co2_owed_umol;
        self.needs.vapour_owed_w = old.vapour_owed_w;
        self.needs.heat_owed_mj = old.heat_owed_mj;
        // The new body's clothes are dry; the water of the old ones is left to dry.
        self.needs.totals.dried_mg += old.wet_mg;
        self.needs.totals.created_w += p.reserve_w;
        self.needs.totals.discarded_energy_j += old.energy_store_j;
        self.needs.totals.created_energy_j += p.energy_store_full_j;
        let mut events = Vec::new();
        let left = self.lane.release(
            &p,
            world,
            env.registry,
            env.hydro,
            input.feet_m,
            water,
            &mut events,
        );
        self.needs.totals.discarded_water_w += left;
        out.sim_events.append(&mut events);
        self.hp = f64::from(p.data.health.max_hp);
        self.crush_peak_fraction = 0.0;
        self.contact_burn = false;
        out.respawn = Some(self.spawn_m);
        out.events.push(PlayerEvent::Respawned {
            position_m: self.spawn_m.to_array(),
        });
    }
}
