//! Needs-based decisions: a priority list (flee or hide, drink, eat or hunt, wander) evaluated
//! once per decision period per animal, from a spatial hash of the animals, the understory spots
//! and cheap random look-outs for food and water. No pathfinding: movement steers straight at
//! the goal.

use crate::agent::{Animal, AnimalId, BehaviorState, SpeciesInfo, cell_of};
use crate::config::{AnimalsConfig, FORAGE_CELL_M};
use crate::locomotion::{Terrain, ground_of, voxel_of};
use crate::understory::{UnderstoryIndex, UnderstorySpot};
use cw_core::rng::Pcg32;
use cw_sim::ForageMap;
use glam::{DVec2, DVec3};

/// Spatial hash of animal indices: entries sorted by `(row, column, index)`.
#[derive(Default)]
pub struct Grid {
    cell_m: f64,
    items: Vec<(i32, i32, u32)>,
}

impl Grid {
    /// Indexes the animals for which `keep` is true.
    pub fn build(cell_m: f64, agents: &[Animal], keep: impl Fn(&Animal) -> bool) -> Self {
        let mut items: Vec<_> = agents
            .iter()
            .enumerate()
            .filter(|(_, a)| a.died.is_none() && keep(a))
            .map(|(i, a)| {
                (
                    (a.pos_m.z / cell_m).floor() as i32,
                    (a.pos_m.x / cell_m).floor() as i32,
                    i as u32,
                )
            })
            .collect();
        items.sort_unstable();
        Self { cell_m, items }
    }

    /// Calls `f` with the index of every entry in the grid cells that touch the disc of
    /// `radius_m` around `centre`, in a fixed order.
    pub fn query(&self, centre: DVec3, radius_m: f64, mut f: impl FnMut(usize)) {
        let (z0, z1) = (
            ((centre.z - radius_m) / self.cell_m).floor() as i32,
            ((centre.z + radius_m) / self.cell_m).floor() as i32,
        );
        let (x0, x1) = (
            ((centre.x - radius_m) / self.cell_m).floor() as i32,
            ((centre.x + radius_m) / self.cell_m).floor() as i32,
        );
        for row in z0..=z1 {
            let lo = self.items.partition_point(|&(r, c, _)| (r, c) < (row, x0));
            for &(r, c, i) in &self.items[lo..] {
                if r != row || c > x1 {
                    break;
                }
                f(i as usize);
            }
        }
    }
}

/// What the decision needs to look at.
pub struct Senses<'a> {
    /// Ground and water.
    pub terrain: &'a Terrain<'a>,
    /// Edible biomass per cell.
    pub forage: &'a ForageMap,
    /// Species data.
    pub species: &'a [SpeciesInfo],
    /// All animals, sorted by id.
    pub agents: &'a [Animal],
    /// Animals that hunt.
    pub hunters: &'a Grid,
    /// Every animal.
    pub everyone: &'a Grid,
    /// Shrubs and saplings to hide in and browse at.
    pub understory: &'a UnderstoryIndex,
    /// Settings.
    pub cfg: &'a AnimalsConfig,
}

/// What an animal decided.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Decision {
    /// New state.
    pub state: BehaviorState,
    /// Where to walk to.
    pub goal_m: Option<DVec2>,
    /// What to hunt.
    pub target: Option<AnimalId>,
}

impl Decision {
    fn new(state: BehaviorState) -> Self {
        Self {
            state,
            goal_m: None,
            target: None,
        }
    }
    fn to(state: BehaviorState, goal: DVec2) -> Self {
        Self {
            goal_m: Some(goal),
            ..Self::new(state)
        }
    }
}

fn xz(p: DVec3) -> DVec2 {
    DVec2::new(p.x, p.z)
}

/// A random point within `radius` of `c` (uniform over the disc).
fn probe_point(c: DVec2, radius: f64, rng: &mut Pcg32) -> DVec2 {
    let r = radius * f64::from(rng.next_f32()).sqrt();
    let a = f64::from(rng.next_f32()) * std::f64::consts::TAU;
    c + DVec2::new(a.cos(), a.sin()) * r
}

/// Nearest of `(distance squared, id)` pairs, ties to the lower id.
fn better(best: &mut Option<(f64, AnimalId, usize)>, d2: f64, id: AnimalId, i: usize) {
    if best.is_none_or(|(bd, bid, _)| d2 < bd || (d2 == bd && id < bid)) {
        *best = Some((d2, id, i));
    }
}

/// Decides what animal `i` does next.
pub fn decide(s: &Senses<'_>, i: usize, rng: &mut Pcg32) -> Decision {
    let a = &s.agents[i];
    let sp = &s.species[a.species.index()];
    let cfg = s.cfg;
    let here = xz(a.pos_m);

    // 1. Flee from the nearest animal that hunts us, to shrub cover if it seeks cover; an animal
    //    hidden in cover stays put unless the threat comes close.
    if sp.spec.flee_radius_m > 0.0 {
        let r = f64::from(sp.spec.flee_radius_m);
        let mut best = None;
        s.hunters.query(a.pos_m, r, |j| {
            let b = &s.agents[j];
            let bs = &s.species[b.species.index()];
            let d2 = (xz(b.pos_m) - here).length_squared();
            if j != i
                && b.species != a.species
                && sp.spec.adult_mass_kg <= bs.spec.prey_max_mass_kg
                && d2 <= r * r
            {
                better(&mut best, d2, b.id, j);
            }
        });
        if let Some((d2, _, j)) = best {
            let threat = xz(s.agents[j].pos_m);
            let alert_r = r * cfg.hide_alert_frac;
            if sp.spec.seeks_shrub_cover {
                if let Some(spot) = s.understory.containing(a.pos_m, cfg.cover_margin_m)
                    && d2 > alert_r * alert_r
                {
                    return Decision::to(BehaviorState::Hide, spot.centre());
                }
                if let Some(spot) = find_cover(s, a, threat, alert_r) {
                    return Decision::to(BehaviorState::Flee, spot.centre());
                }
            }
            let away = (here - threat).try_normalize();
            let dir = away.unwrap_or_else(|| DVec2::new(rng.next_f32().into(), 1.0).normalize());
            return Decision::to(BehaviorState::Flee, here + dir * r);
        }
    }

    // 2. Drink.
    if cfg.needs_water {
        let seeking = matches!(a.state, BehaviorState::SeekWater | BehaviorState::Drink);
        if a.hydration_frac < cfg.thirsty_frac || (seeking && a.hydration_frac < cfg.hydrated_frac)
        {
            if water_within(s, a, cfg.drink_reach_m) {
                return Decision::new(BehaviorState::Drink);
            }
            return seek_water(s, a, rng);
        }
    }

    // 3. Eat or hunt.
    let feeding = matches!(
        a.state,
        BehaviorState::SeekFood
            | BehaviorState::Graze
            | BehaviorState::Browse
            | BehaviorState::Hunt
    );
    if a.energy_frac < cfg.hungry_frac || (feeding && a.energy_frac < cfg.satiated_frac) {
        if sp.hunts
            && a.rest_s <= 0.0
            && let Some(d) = find_prey(s, i)
        {
            return d;
        }
        if sp.grazes {
            if sp.spec.browses_shrubs
                && let Some(d) = find_browse(s, a)
            {
                return d;
            }
            return find_food(s, a, rng);
        }
    }

    // 5. Wander or stand.
    if rng.next_f32() < 0.35 {
        return Decision::new(BehaviorState::Idle);
    }
    let heading = f64::from(a.yaw_rad) + (f64::from(rng.next_f32()) - 0.5) * 2.0;
    let dist = 3.0 + f64::from(rng.next_f32()) * 6.0;
    Decision::to(
        BehaviorState::Wander,
        here + DVec2::new(heading.sin(), heading.cos()) * dist,
    )
}

fn find_prey(s: &Senses<'_>, i: usize) -> Option<Decision> {
    let a = &s.agents[i];
    let sp = &s.species[a.species.index()];
    let here = xz(a.pos_m);
    let r = f64::from(sp.spec.vision_radius_m);
    let mut best = None;
    s.everyone.query(a.pos_m, r, |j| {
        let b = &s.agents[j];
        let d2 = (xz(b.pos_m) - here).length_squared();
        if j != i
            && b.species != a.species
            && s.species[b.species.index()].spec.adult_mass_kg <= sp.spec.prey_max_mass_kg
            && d2 <= r * r
        {
            better(&mut best, d2, b.id, j);
        }
    });
    best.map(|(_, id, _)| Decision {
        target: Some(id),
        ..Decision::new(BehaviorState::Hunt)
    })
}

/// Shrub cover within `cover_search_m` that does not lie towards the threat and is farther than
/// `alert_r` from it: the nearest such spot, ties to the lower index.
fn find_cover<'s>(
    s: &'s Senses<'_>,
    a: &Animal,
    threat: DVec2,
    alert_r: f64,
) -> Option<&'s UnderstorySpot> {
    let cfg = s.cfg;
    let here = xz(a.pos_m);
    let to_threat = (threat - here).normalize_or_zero();
    let mut best: Option<(f64, usize)> = None;
    s.understory
        .query(here, a.pos_m.y, cfg.cover_search_m, |k, spot| {
            if !spot.cover {
                return;
            }
            let to_spot = spot.centre() - here;
            let d2 = to_spot.length_squared();
            let towards = to_spot.normalize_or_zero().dot(to_threat);
            let safe = (spot.centre() - threat).length() > alert_r + f64::from(spot.radius_m);
            if towards < cfg.cover_max_threat_cos && safe && best.is_none_or(|(bd, _)| d2 < bd) {
                best = Some((d2, k));
            }
        });
    best.map(|(_, k)| &s.understory.spots()[k])
}

/// A browser at the edge of a browseable shrub feeds there; else it walks to the nearest edge
/// within `browse_search_m` whose forage cell holds food. `None` when there is no such shrub.
fn find_browse(s: &Senses<'_>, a: &Animal) -> Option<Decision> {
    let cfg = s.cfg;
    let here = xz(a.pos_m);
    let edible = |p: DVec2| s.forage.edible_mg_at(cell_of(p.x, p.y)) >= cfg.min_graze_mg;
    let mut best: Option<(f64, DVec2, bool)> = None;
    s.understory
        .query(here, a.pos_m.y, cfg.browse_search_m, |_, spot| {
            if !spot.browseable {
                return;
            }
            let c = spot.centre();
            let r = f64::from(spot.radius_m);
            let out = (here - c).try_normalize().unwrap_or(DVec2::X);
            let edge = c + out * r;
            let at_edge = (here - c).length() <= r + cfg.browse_reach_m;
            let (goal, d2) = if at_edge {
                (here, 0.0)
            } else {
                (edge, (edge - here).length_squared())
            };
            if edible(goal) && best.is_none_or(|(bd, _, _)| d2 < bd) {
                best = Some((d2, goal, at_edge));
            }
        });
    best.map(|(_, goal, at_edge)| {
        if at_edge {
            Decision::new(BehaviorState::Browse)
        } else {
            Decision::to(BehaviorState::SeekFood, goal)
        }
    })
}

fn find_food(s: &Senses<'_>, a: &Animal, rng: &mut Pcg32) -> Decision {
    let cfg = s.cfg;
    let here = xz(a.pos_m);
    let edible = |p: DVec2| {
        let c = cell_of(p.x, p.y);
        s.forage.edible_mg_at(c) >= cfg.min_graze_mg
    };
    if edible(here) {
        return Decision::new(BehaviorState::Graze);
    }
    // Keep walking to a goal that still has food.
    if let (BehaviorState::SeekFood, Some(g)) = (a.state, a.goal_m)
        && edible(g)
        && (g - here).length() > 0.3
    {
        return Decision::to(BehaviorState::SeekFood, g);
    }
    let r = f64::from(s.species[a.species.index()].spec.vision_radius_m);
    let mut best: Option<(f64, DVec2)> = None;
    // The neighbouring cells first, then random look-outs within sight.
    let ring = (0..8).map(|k| {
        let t = f64::from(k) * std::f64::consts::FRAC_PI_4;
        here + DVec2::new(t.cos(), t.sin()) * FORAGE_CELL_M * 1.5
    });
    let looks = (0..cfg.search_probes).map(|_| probe_point(here, r, rng));
    for p in ring.chain(looks.collect::<Vec<_>>()) {
        let d2 = (p - here).length_squared();
        if edible(p) && best.is_none_or(|(bd, _)| d2 < bd) {
            best = Some((d2, p));
        }
    }
    if let Some((_, p)) = best {
        return Decision::to(BehaviorState::SeekFood, p);
    }
    explore(BehaviorState::SeekFood, a, here, a.food_memory_m, rng)
}

/// Walks on in search of something that is out of sight: towards the place where it last found
/// it (animals remember where they grazed and drank), else in a wandering line.
fn explore(
    state: BehaviorState,
    a: &Animal,
    here: DVec2,
    memory: Option<DVec2>,
    rng: &mut Pcg32,
) -> Decision {
    if a.state == state
        && let Some(g) = a.goal_m
        && (g - here).length() > 0.5
    {
        return Decision::to(state, g);
    }
    let jitter = (f64::from(rng.next_f32()) - 0.5) * 0.8;
    let heading = match memory.map(|m| m - here).filter(|d| d.length() > 3.0) {
        Some(d) => d.x.atan2(d.y) + jitter,
        None => f64::from(a.yaw_rad) + jitter * 3.0,
    };
    let dist = 6.0 + f64::from(rng.next_f32()) * 10.0;
    Decision::to(
        state,
        here + DVec2::new(heading.sin(), heading.cos()) * dist,
    )
}

fn water_at(s: &Senses<'_>, p: DVec2, ref_y: i32) -> bool {
    s.terrain.has_water(voxel_of(p.x), voxel_of(p.y), ref_y)
}

/// Whether open water lies within `reach` of the animal.
fn water_within(s: &Senses<'_>, a: &Animal, reach: f64) -> bool {
    let here = xz(a.pos_m);
    let ref_y = ground_of(a.pos_m.y);
    (0..16).any(|k| {
        let t = f64::from(k) * std::f64::consts::TAU / 16.0;
        let d = if k % 2 == 0 { reach } else { reach * 0.5 };
        water_at(s, here + DVec2::new(t.cos(), t.sin()) * d, ref_y)
    }) || water_at(s, here, ref_y)
}

fn seek_water(s: &Senses<'_>, a: &Animal, rng: &mut Pcg32) -> Decision {
    let here = xz(a.pos_m);
    let ref_y = ground_of(a.pos_m.y);
    if let (BehaviorState::SeekWater, Some(g)) = (a.state, a.goal_m)
        && water_at(s, g, ref_y)
        && (g - here).length() > 0.3
    {
        return Decision::to(BehaviorState::SeekWater, g);
    }
    let r = f64::from(s.species[a.species.index()].spec.vision_radius_m);
    let mut best: Option<(f64, DVec2)> = None;
    for _ in 0..s.cfg.search_probes {
        let p = probe_point(here, r, rng);
        let d2 = (p - here).length_squared();
        if best.is_none_or(|(bd, _)| d2 < bd) && water_at(s, p, ref_y) {
            best = Some((d2, p));
        }
    }
    match best {
        Some((_, p)) => Decision::to(BehaviorState::SeekWater, p),
        None => explore(BehaviorState::SeekWater, a, here, a.water_memory_m, rng),
    }
}
