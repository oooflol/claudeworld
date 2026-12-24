//! One animal's tick: life processes, decision, and action. Everything runs in id order, so the
//! outcome never depends on anything but the state and the seeded random streams.

use crate::agent::{Animal, AnimalId, BehaviorState, DeathCause};
use crate::ai::{Grid, Senses, decide};
use crate::ledger::{C, ELEMENTS, split_intake};
use crate::locomotion::Terrain;
use crate::subsystem::Animals;
use crate::understory::UnderstoryIndex;
use cw_core::rng::Pcg32;
use cw_sim::ForageMap;
use glam::{DVec2, DVec3};
use std::f64::consts::TAU;

/// Everything a tick shares between the animals.
pub(crate) struct Env<'a> {
    pub terrain: Terrain<'a>,
    pub map: &'a ForageMap,
    pub hunters: &'a Grid,
    pub everyone: &'a Grid,
    pub understory: &'a UnderstoryIndex,
    pub rng: &'a dyn Fn(&[u64]) -> Pcg32,
    pub tick: u64,
    pub dt_s: f64,
    pub dt_days: f64,
}

fn xz(p: DVec3) -> DVec2 {
    DVec2::new(p.x, p.z)
}

fn wrap_pi(a: f64) -> f64 {
    (a + std::f64::consts::PI).rem_euclid(TAU) - std::f64::consts::PI
}

impl Animals {
    /// Runs animal `i` for one tick.
    pub(crate) fn step(&mut self, i: usize, env: &Env<'_>) {
        if self.agents[i].died.is_some() {
            return;
        }
        let sp = self.agents[i].species.index();
        if !self.agents[i].grounded {
            let clearance = self.species[sp].clearance_voxels;
            let a = &mut self.agents[i];
            if let Some(p) = env.terrain.snap(a.pos_m, clearance) {
                a.pos_m = p;
                a.grounded = true;
            }
        }
        if let Some(cause) = self.live(i, env) {
            self.remove_body(i, cause, false);
            return;
        }
        let id = self.agents[i].id;
        if (id.0 + env.tick).is_multiple_of(u64::from(self.cfg.decide_period_ticks.max(1))) {
            let mut rng = (env.rng)(&[id.0]);
            let d = {
                let senses = Senses {
                    terrain: &env.terrain,
                    forage: env.map,
                    species: &self.species,
                    agents: &self.agents,
                    hunters: env.hunters,
                    everyone: env.everyone,
                    understory: env.understory,
                    cfg: &self.cfg,
                };
                decide(&senses, i, &mut rng)
            };
            let a = &mut self.agents[i];
            a.state = d.state;
            a.goal_m = d.goal_m;
            a.target = d.target;
            match d.state {
                BehaviorState::Graze | BehaviorState::Browse => {
                    a.food_memory_m = Some(xz(a.pos_m));
                }
                BehaviorState::Drink => a.water_memory_m = Some(xz(a.pos_m)),
                _ => {}
            }
            if d.state != BehaviorState::Hunt {
                a.chase_s = 0.0;
            }
            if !matches!(
                d.state,
                BehaviorState::Flee
                    | BehaviorState::Hide
                    | BehaviorState::SeekWater
                    | BehaviorState::Drink
            ) {
                self.try_reproduce(i, &mut rng);
            }
        }
        self.act(i, env);
    }

    /// Ageing, hunger, thirst and the carbon burnt by the metabolism. Returns the cause of
    /// death if the animal does not survive the tick.
    fn live(&mut self, i: usize, env: &Env<'_>) -> Option<DeathCause> {
        let (cfg, info) = (&self.cfg, &self.species[self.agents[i].species.index()]);
        let a = &mut self.agents[i];
        let d = env.dt_days;
        a.age_days += d;
        a.repro_cooldown_days = (a.repro_cooldown_days - d as f32).max(0.0);
        a.rest_s = (a.rest_s - env.dt_s as f32).max(0.0);
        a.energy_frac -= (d / f64::from(cfg.energy_reserve_days)) as f32;
        a.hydration_frac = if cfg.needs_water {
            a.hydration_frac - (d / f64::from(cfg.hydration_reserve_days)) as f32
        } else {
            1.0
        };
        let burn_ug = info.scale_at_age(a.age_days)
            * f64::from(info.spec.food_need_kg_per_day)
            * (info.assim_ppm as f64 * 1.0e-6)
            * f64::from(cfg.food_carbon_frac)
            * 1.0e9
            * d;
        let burn = (burn_ug.round() as u64).min(a.elements_ug[C]);
        a.elements_ug[C] -= burn;
        self.ledger.respired_out_ug[C] += u128::from(burn);
        if a.age_days >= f64::from(info.spec.max_age_days) {
            Some(DeathCause::OldAge)
        } else if a.energy_frac <= 0.0 {
            Some(DeathCause::Starvation)
        } else if a.hydration_frac <= 0.0 {
            Some(DeathCause::Dehydration)
        } else {
            None
        }
    }

    /// The animal dies where it stands: its whole body goes to the soil (or out of the world,
    /// when `harvest` is set).
    pub(crate) fn remove_body(&mut self, i: usize, cause: DeathCause, harvest: bool) {
        let a = &mut self.agents[i];
        let ug = std::mem::take(&mut a.elements_ug);
        let cell = a.cell();
        a.died = Some(cause);
        if harvest {
            for e in 0..ELEMENTS {
                self.ledger.harvested_out_ug[e] += u128::from(ug[e]);
            }
        } else {
            self.deposit(cell, ug);
        }
        match cause {
            DeathCause::Starvation => self.stats.starved += 1,
            DeathCause::Dehydration => self.stats.dehydrated += 1,
            DeathCause::OldAge => self.stats.aged += 1,
            DeathCause::Predation => self.stats.kills += 1,
            DeathCause::Cull => self.stats.culled += 1,
        }
    }

    /// Room in the body of animal `i` before it holds a full-grown stock of each element.
    fn room(&self, i: usize) -> [u64; ELEMENTS] {
        let a = &self.agents[i];
        let cap = self.species[a.species.index()].stock_at_age(a.age_days);
        std::array::from_fn(|e| cap[e].saturating_sub(a.elements_ug[e]))
    }

    /// Animal `j` takes in `intake` (plant tissue or a carcass) worth `eaten_kg` of food.
    pub(crate) fn eat(
        &mut self,
        j: usize,
        intake: [u64; ELEMENTS],
        eaten_kg: f64,
        cell: (i32, i32),
    ) {
        let info = &self.species[self.agents[j].species.index()];
        let absorbed = split_intake(intake, info.assim_ppm, self.room(j));
        let need_kg =
            f64::from(info.spec.food_need_kg_per_day) * info.scale_at_age(self.agents[j].age_days);
        let gain = eaten_kg / (need_kg * f64::from(self.cfg.energy_reserve_days));
        let a = &mut self.agents[j];
        for e in 0..ELEMENTS {
            a.elements_ug[e] += absorbed.retained[e];
        }
        a.energy_frac = (a.energy_frac + gain as f32).min(1.0);
        self.ledger.respired_out_ug[C] += u128::from(absorbed.respired_c);
        self.deposit(cell, absorbed.deposit);
    }

    fn try_reproduce(&mut self, i: usize, rng: &mut Pcg32) {
        let cfg = &self.cfg;
        let a = &self.agents[i];
        let info = &self.species[a.species.index()];
        let litter = usize::from(info.spec.litter_size);
        if a.age_days < f64::from(info.maturity_days)
            || a.repro_cooldown_days > 0.0
            || a.energy_frac < info.spec.repro_min_energy_frac
            || (cfg.needs_water && a.hydration_frac < cfg.repro_min_hydration_frac)
            || self.agents.len() + self.births.len() + litter > cfg.max_animals
        {
            return;
        }
        let birth = info.stock_at_age(0.0);
        let adult = info.stock_at_age(f64::from(info.maturity_days));
        let total: [u64; ELEMENTS] = std::array::from_fn(|e| birth[e] * litter as u64);
        if (0..ELEMENTS).any(|e| a.elements_ug[e] < total[e] + adult[e] / 2) {
            return;
        }
        let cost = (litter as f64 * f64::from(info.spec.birth_mass_kg)
            / (f64::from(info.spec.food_need_kg_per_day) * f64::from(cfg.energy_reserve_days)))
        .min(0.5) as f32;
        let (species, pos_m, cooldown) = (a.species, a.pos_m, info.spec.repro_cooldown_days);
        let a = &mut self.agents[i];
        for e in 0..ELEMENTS {
            a.elements_ug[e] -= total[e];
        }
        a.repro_cooldown_days = cooldown;
        a.energy_frac = (a.energy_frac - cost).max(0.05);
        for _ in 0..litter {
            let id = AnimalId(self.next_id);
            self.next_id += 1;
            let mut young = Animal::new(id, species, pos_m, 0.0, birth);
            young.yaw_rad = (f64::from(rng.next_f32()) * TAU) as f32;
            young.repro_cooldown_days = cooldown;
            young.grounded = true;
            self.births.push(young);
        }
        self.stats.births += litter as u64;
    }

    fn act(&mut self, i: usize, env: &Env<'_>) {
        let a = &self.agents[i];
        let spec = &self.species[a.species.index()].spec;
        let (walk, run) = (
            f64::from(spec.walk_speed_m_s),
            f64::from(spec.run_speed_m_s),
        );
        match a.state {
            BehaviorState::Idle => {}
            BehaviorState::Wander | BehaviorState::SeekFood | BehaviorState::SeekWater => {
                self.walk(i, env, a.goal_m, walk);
            }
            BehaviorState::Flee => self.walk(i, env, a.goal_m, run),
            // Creeps into the middle of its cover, crouched.
            BehaviorState::Hide => self.walk(i, env, a.goal_m, walk * self.cfg.hide_speed_frac),
            // Browsing feeds through the same conserved graze requests as grazing.
            BehaviorState::Graze | BehaviorState::Browse => self.graze(i, env),
            BehaviorState::Drink => self.drink(i, env),
            BehaviorState::Hunt => self.hunt(i, env),
        }
    }

    /// Turns towards `goal` and walks at `speed` m/s; drops the goal on arrival or when blocked.
    fn walk(&mut self, i: usize, env: &Env<'_>, goal: Option<DVec2>, speed_m_s: f64) {
        let Some(goal) = goal else { return };
        let info = &self.species[self.agents[i].species.index()];
        let (clearance, stride) = (
            info.clearance_voxels,
            f64::from(info.spec.body.length_m) * 0.8,
        );
        let turn = f64::from(self.cfg.turn_rate_rad_s) * env.dt_s;
        let a = &mut self.agents[i];
        let to = goal - xz(a.pos_m);
        let dist = to.length();
        if dist < 0.05 {
            a.goal_m = None;
            return;
        }
        let diff = wrap_pi(to.x.atan2(to.y) - f64::from(a.yaw_rad));
        let yaw = f64::from(a.yaw_rad) + diff.clamp(-turn, turn);
        a.yaw_rad = wrap_pi(yaw) as f32;
        let step = (speed_m_s * env.dt_s).min(dist);
        let m = env
            .terrain
            .advance(a.pos_m, DVec2::new(yaw.sin(), yaw.cos()), step, clearance);
        a.pos_m = m.pos_m;
        a.walk_phase = (f64::from(a.walk_phase) + m.moved_m / stride * TAU).rem_euclid(TAU) as f32;
        if m.blocked || dist <= step + 0.05 {
            a.goal_m = None;
        }
    }

    fn graze(&mut self, i: usize, env: &Env<'_>) {
        let a = &self.agents[i];
        let period = u64::from(self.cfg.graze_period_ticks.max(1));
        if !(a.id.0 + env.tick).is_multiple_of(period) {
            return;
        }
        let info = &self.species[a.species.index()];
        let need_kg = f64::from(info.spec.food_need_kg_per_day) * info.scale_at_age(a.age_days);
        let max_mg =
            (need_kg * 1.0e6 * env.dt_days * period as f64 * f64::from(self.cfg.intake_multiplier))
                .round()
                .max(1.0) as u64;
        let (cell, id) = (a.cell(), a.id);
        self.forage.request_graze(cell, max_mg);
        self.pending_now.entry(cell).or_default().push((id, max_mg));
    }

    fn drink(&mut self, i: usize, env: &Env<'_>) {
        let info = &self.species[self.agents[i].species.index()];
        let a = &mut self.agents[i];
        let gain = (self.cfg.drink_rate_per_s * env.dt_s as f32).min(1.0 - a.hydration_frac);
        a.hydration_frac += gain;
        self.stats.drunk_l += f64::from(gain)
            * f64::from(self.cfg.hydration_reserve_days)
            * f64::from(info.spec.water_need_l_per_day)
            * info.scale_at_age(a.age_days);
    }

    fn hunt(&mut self, i: usize, env: &Env<'_>) {
        let a = &mut self.agents[i];
        a.chase_s += env.dt_s as f32;
        if a.chase_s > self.cfg.max_chase_s {
            a.target = None;
            a.chase_s = 0.0;
            a.rest_s = self.cfg.rest_after_chase_s;
            a.state = BehaviorState::Idle;
            return;
        }
        let prey = a.target.and_then(|t| self.index_of(t));
        let Some(j) = prey.filter(|&j| self.agents[j].died.is_none()) else {
            let a = &mut self.agents[i];
            a.target = None;
            a.state = BehaviorState::Idle;
            return;
        };
        let (here, there) = (xz(self.agents[i].pos_m), xz(self.agents[j].pos_m));
        if (there - here).length() <= self.cfg.catch_distance_m {
            self.predate(i, j);
        } else {
            let run = f64::from(
                self.species[self.agents[i].species.index()]
                    .spec
                    .run_speed_m_s,
            );
            self.walk(i, env, Some(there), run);
        }
    }

    /// Predator `i` catches prey `j`: the predator digests its share of the carcass, the rest
    /// (undigested, surplus, bones and offal) goes to the soil where the prey stood.
    fn predate(&mut self, i: usize, j: usize) {
        let prey_kg = self.agents[j].mass_kg(&self.species[self.agents[j].species.index()]);
        let cell = self.agents[j].cell();
        let intake = std::mem::take(&mut self.agents[j].elements_ug);
        self.agents[j].died = Some(DeathCause::Predation);
        self.stats.kills += 1;
        self.eat(i, intake, prey_kg, cell);
        let a = &mut self.agents[i];
        a.target = None;
        a.chase_s = 0.0;
        a.state = BehaviorState::Idle;
    }
}
