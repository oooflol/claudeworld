//! Animals and the understory: prey that seeks shrub cover hides in it, browsers feed at the edge
//! of browseable shrubs through the conserved graze port, and the books and the state hash stay
//! exact and deterministic with spots in play.

#![allow(clippy::expect_used)]

mod common;
use common::*;

use cw_sim_animals::{BehaviorState, UnderstorySpot};
use glam::DVec2;

fn spot(x: f32, z: f32, radius_m: f32, browseable: bool) -> UnderstorySpot {
    UnderstorySpot {
        pos_xz: [x, z],
        y_m: 0.0,
        radius_m,
        cover: true,
        browseable,
    }
}

fn xz_of(s: &Scene, id: cw_sim_animals::AnimalId) -> DVec2 {
    let v = s.view(id).expect("alive");
    DVec2::new(v.pos_m.x, v.pos_m.z)
}

#[test]
fn a_fleeing_rabbit_runs_into_shrub_cover_and_hides_there() {
    let cover = spot(1.0, 7.0, 1.0, false);
    let opts = Opts {
        meadow: 0,
        ..Opts::default()
    };
    // A fed wolf only roams; the rabbit still fears it.
    let mut s = scene(&opts, |a, reg| {
        a.set_understory(vec![cover, spot(-9.0, 0.0, 1.0, false)]);
        let rabbit = spawn_at(a, reg, "rabbit", 0.0, 0.0);
        let wolf = spawn_at(a, reg, "wolf", -14.0, 0.0);
        a.animal_mut(rabbit).expect("rabbit").energy_frac = 1.0;
        a.animal_mut(wolf).expect("wolf").energy_frac = 1.0;
        vec![rabbit, wolf]
    });
    let rabbit = s.ids[0];
    let mut hid = false;
    for _ in 0..20 {
        s.run(4);
        let v = s.view(rabbit).expect("rabbit");
        if v.state == BehaviorState::Hide {
            hid = true;
            break;
        }
        assert_eq!(v.state, BehaviorState::Flee, "{v:?}");
    }
    assert!(hid, "the rabbit never hid");
    let d = (xz_of(&s, rabbit) - cover.centre()).length();
    assert!(d <= 1.5, "in the shrub, not towards the wolf's spot: {d} m");
    // Hidden, it creeps to the middle and stays while the wolf keeps its distance.
    s.run(40);
    let v = s.view(rabbit).expect("rabbit");
    assert_eq!(v.state, BehaviorState::Hide);
    assert!((xz_of(&s, rabbit) - cover.centre()).length() < 0.5);
    s.assert_exact();
}

/// A rabbit already in cover, a fed wolf `wolf_m` metres away: the state after the first
/// decision.
fn hidden_rabbit_reacts(wolf_m: f64, in_cover: bool) -> BehaviorState {
    let opts = Opts {
        meadow: 0,
        ..Opts::default()
    };
    let mut s = scene(&opts, |a, reg| {
        if in_cover {
            a.set_understory(vec![spot(0.0, 0.0, 1.0, false)]);
        }
        let rabbit = spawn_at(a, reg, "rabbit", 0.0, 0.0);
        let wolf = spawn_at(a, reg, "wolf", -wolf_m, 0.0);
        a.animal_mut(rabbit).expect("rabbit").energy_frac = 1.0;
        a.animal_mut(wolf).expect("wolf").energy_frac = 1.0;
        vec![rabbit, wolf]
    });
    s.run(4);
    s.view(s.ids[0]).expect("rabbit").state
}

#[test]
fn a_hidden_rabbit_notices_threats_only_close_by() {
    // In the open it bolts from a wolf 12 m away; in cover it lies still.
    assert_eq!(hidden_rabbit_reacts(12.0, false), BehaviorState::Flee);
    assert_eq!(hidden_rabbit_reacts(12.0, true), BehaviorState::Hide);
    // Unless the wolf walks right up to the bush.
    assert_eq!(hidden_rabbit_reacts(4.0, true), BehaviorState::Flee);
}

#[test]
fn a_hungry_deer_walks_to_a_browseable_shrub_and_browses_at_its_edge() {
    let shrub = spot(3.0, 0.0, 1.0, true);
    let mut s = scene(&Opts::default(), |a, reg| {
        // A fern bed nearer to the deer is no browse.
        a.set_understory(vec![shrub, spot(-4.0, 2.5, 1.0, false)]);
        let deer = spawn_at(a, reg, "deer", -4.0, 0.0);
        a.animal_mut(deer).expect("deer").energy_frac = 0.5;
        vec![deer]
    });
    let deer = s.ids[0];
    s.run(1);
    let start = (xz_of(&s, deer) - shrub.centre()).length();
    let mut browsed = false;
    for _ in 0..60 {
        s.run(4);
        let v = s.view(deer).expect("deer");
        if v.state == BehaviorState::Browse {
            browsed = true;
            break;
        }
        assert!(
            matches!(v.state, BehaviorState::SeekFood | BehaviorState::Idle),
            "{v:?}"
        );
    }
    assert!(browsed, "the deer never browsed");
    let d = (xz_of(&s, deer) - shrub.centre()).length();
    assert!(start > 6.0 && d <= 1.0 + 0.6 + 0.05, "at the edge: {d} m");
    // It feeds there through the plants' graze port, and the books stay exact.
    let before = s.animals.snapshot().stats.grazed_mg;
    s.run_checked(10);
    let snap = s.animals.snapshot();
    assert!(snap.stats.grazed_mg > before, "{:?}", snap.stats);
}

/// Shrubs and fern beds over the meadow (some browseable) around `(cx, cz)`.
fn thicket(cx: f32, cz: f32) -> Vec<UnderstorySpot> {
    (0..12)
        .map(|k| {
            let t = k as f32;
            let (x, z) = (cx - 5.0 + t, cz + 4.0 - (t * 1.7) % 9.0);
            spot(x, z, 0.6 + 0.1 * (t % 4.0), k % 3 != 0)
        })
        .collect()
}

#[test]
fn the_books_close_exactly_with_animals_hiding_and_browsing() {
    let opts = Opts {
        meadow: 60,
        ..Opts::default()
    };
    // Rabbits with a hungry wolf in one corner, hungry deer out of its sight in the other.
    let mut s = scene(&opts, |a, reg| {
        let mut spots = thicket(-12.0, -12.0);
        spots.extend(thicket(18.0, 18.0));
        a.set_understory(spots);
        let mut ids = Vec::new();
        for k in 0..6 {
            let t = f64::from(k);
            ids.push(spawn_at(a, reg, "rabbit", -15.0 + t, -13.0 - 0.4 * t));
        }
        for k in 0..2 {
            let id = spawn_at(a, reg, "deer", 16.0 + 3.0 * f64::from(k), 20.0);
            a.animal_mut(id).expect("deer").energy_frac = 0.5;
            ids.push(id);
        }
        let wolf = spawn_at(a, reg, "wolf", -23.0, -23.0);
        a.animal_mut(wolf).expect("wolf").energy_frac = 0.4;
        ids.push(wolf);
        ids
    });
    let (mut hid, mut browsed) = (false, false);
    for _ in 0..60 {
        s.run(PERIOD);
        s.assert_exact();
        let snap = s.animals.snapshot();
        hid |= snap.animals.iter().any(|v| v.state == BehaviorState::Hide);
        browsed |= snap
            .animals
            .iter()
            .any(|v| v.state == BehaviorState::Browse);
    }
    assert!(hid && browsed, "hid {hid} browsed {browsed}");
}

fn hash_run(spots: Vec<UnderstorySpot>) -> u64 {
    let opts = Opts {
        seed: 9,
        meadow: 12,
        ..Opts::default()
    };
    let mut s = scene(&opts, move |a, reg| {
        a.set_understory(spots);
        let mut ids = Vec::new();
        for k in 0..5 {
            ids.push(spawn_at(a, reg, "rabbit", f64::from(k) - 2.0, 0.0));
        }
        let deer = spawn_at(a, reg, "deer", 0.0, -3.0);
        a.animal_mut(deer).expect("deer").energy_frac = 0.5;
        ids.push(deer);
        let w = spawn_at(a, reg, "wolf", -15.0, 0.0);
        a.animal_mut(w).expect("wolf").energy_frac = 0.4;
        ids.push(w);
        ids
    });
    s.run(800);
    s.sim.state_hash(&s.world)
}

#[test]
fn understory_runs_are_deterministic_whatever_the_order_of_the_spots() {
    let a = hash_run(thicket(0.0, 0.0));
    assert_eq!(a, hash_run(thicket(0.0, 0.0)));
    let mut reversed = thicket(0.0, 0.0);
    reversed.reverse();
    assert_eq!(
        a,
        hash_run(reversed),
        "the spots are kept in a canonical order"
    );
    assert_ne!(a, hash_run(Vec::new()), "the spots change what happens");
}
