//! Fire plume (ADR 0005, "Fire plume"): a fire of about 1 MW in calm air makes a column, a fire in
//! a sealed room puts nothing beyond its walls and its smoke gathers under the ceiling, the books
//! stay exact, two runs are identical.

#![allow(clippy::expect_used, clippy::needless_range_loop)]

mod common;

use common::scene::{GROUND, Scene, p, window_atoms};
use cw_sim_atmos::WindowSnapshot;
use cw_voxel::Voxel;

/// Burn rate multiplier of the open fire (a real slab of oak of this size burns at a tenth of
/// the 1 MW that it makes here, for hours).
const OPEN_RATE: f64 = 20.0;
/// Metres per cell.
const CELL: f64 = 0.8;

/// Cells of the window with their absolute coordinates and slots.
fn cells(snap: &WindowSnapshot) -> impl Iterator<Item = ([i32; 3], usize)> + '_ {
    let o = snap.origin_cell;
    let d = snap.dims.map(|n| n as i32);
    (0..d[2]).flat_map(move |z| {
        (0..d[1]).flat_map(move |y| {
            (0..d[0]).map(move |x| {
                let c = [o[0] + x, o[1] + y, o[2] + z];
                let g = [0, 1, 2].map(|a| c[a].rem_euclid(d[a]) as usize);
                (c, (g[2] * d[1] as usize + g[1]) * d[0] as usize + g[0])
            })
        })
    })
}

fn soot_of(s: &Scene, snap: &WindowSnapshot, slot: usize) -> u64 {
    u64::from(snap.grid.moles[slot * cw_sim_atmos::SLOTS + s.slot("soot")])
}

/// An open slab of oak, 2.4 m square, 2 voxels thick, on the ground, in a tall window.
fn open_scene(plume: bool, rate: f64) -> Option<Scene> {
    Scene::windowed(rate, [32, 48, 32], plume, |world, reg| {
        let wood = Voxel::from_material(reg.id_of("oak_wood").expect("oak"));
        world.fill_box(p(96, GROUND, 96), p(120, GROUND + 2, 120), wood);
    })
}

const FOCUS: [f64; 3] = [10.8, 26.0, 10.8];

/// McCaffrey centreline velocity (m/s) at height z (m) for Q (kW).
fn mccaffrey(q_kw: f64, z: f64) -> f64 {
    let x = z / q_kw.powf(0.4);
    let (k, eta) = if x < 0.08 {
        (6.84, 0.5)
    } else if x < 0.2 {
        (1.93, 0.0)
    } else {
        (1.12, -1.0 / 3.0)
    };
    k * q_kw.powf(0.2) * x.powf(eta)
}

#[test]
fn a_one_megawatt_fire_makes_a_rising_column() {
    let Some(mut s) = open_scene(true, OPEN_RATE) else {
        return;
    };
    s.run(FOCUS, 100);
    s.handle.ignite_at([108, GROUND + 1, 108], 17);
    let ground_cell = GROUND / 8;
    // (time s, height of the top of the soot above the ground in m) every 5 ticks.
    let mut tops: Vec<(f64, f64)> = Vec::new();
    let mut power = Vec::new();
    for k in 0..120 {
        s.run(FOCUS, 5);
        let st = s.handle.stats();
        power.push(st.fire_power_w);
        let snap = s.handle.snapshot().expect("snapshot").expect("window");
        // The front of the smoke: the highest cell with 100 umol of soot (about 0.01 1/m).
        let top = cells(&snap)
            .filter(|(_, slot)| soot_of(&s, &snap, *slot) >= 100)
            .map(|(c, _)| f64::from(c[1] - ground_cell + 1) * CELL)
            .fold(0.0, f64::max);
        tops.push((f64::from(k + 1) * 0.25, top));
    }
    // The heat release rate of the first 15 s (the slab burns at a steady rate).
    let q_w = power[..60].iter().sum::<f64>() / 60.0;
    let q_kw = q_w * 1.0e-3;
    eprintln!("Q = {q_kw:.0} kW, soot top over time: {tops:?}");
    assert!(
        (400.0..3000.0).contains(&q_kw),
        "the scripted fire makes {q_kw} kW"
    );
    // Rise speed between 4 m and 12 m against McCaffrey at 8 m.
    let reach = |z: f64| tops.iter().find(|t| t.1 >= z).map(|t| t.0);
    let (t1, t2) = (reach(4.0).expect("4 m"), reach(12.0).expect("12 m"));
    let speed = 8.0 / (t2 - t1).max(0.25);
    let model = mccaffrey(q_kw, 8.0);
    eprintln!("rise {speed:.1} m/s, McCaffrey {model:.1} m/s");
    assert!(
        speed > model / 2.0 && speed < model * 2.0,
        "the soot top rose at {speed} m/s, McCaffrey says {model}"
    );
    // After 30 s most of the soot is above the flame height and the column has the width of
    // Heskestad's plume at mid height.
    let snap = s.handle.snapshot().expect("snapshot").expect("window");
    let d_m = (4.0f64 * 5.76 / std::f64::consts::PI).sqrt();
    let flame = 0.235 * q_kw.powf(0.4) - 1.02 * d_m;
    let (mut above, mut total) = (0u64, 0u64);
    let (mut sum_r2, mut sum_n) = (0.0f64, 0.0f64);
    let mid = 8.0;
    let mut rings = [0u64; 16];
    for (c, slot) in cells(&snap) {
        let n = soot_of(&s, &snap, slot);
        let z = f64::from(c[1] - ground_cell) * CELL;
        total += n;
        if z > flame {
            above += n;
        }
        if (mid - 1.6..mid + 1.6).contains(&z) {
            let dx = (f64::from(c[0]) + 0.5) * CELL - 10.8;
            let dz = (f64::from(c[2]) + 0.5) * CELL - 10.8;
            rings[(((dx * dx + dz * dz).sqrt() / CELL) as usize).min(15)] += n;
            sum_r2 += n as f64 * (dx * dx + dz * dz);
            sum_n += n as f64;
        }
    }
    assert!(total > 0, "no soot");
    eprintln!(
        "flame {flame:.1} m, soot above it {:.2}",
        above as f64 / total as f64
    );
    assert!(
        above * 2 > total,
        "only {above} of {total} umol of soot above the flame"
    );
    assert!(sum_n > 0.0, "no soot at mid height");
    eprintln!("soot by ring of 0.8 m at mid height: {rings:?}");
    // Heskestad's b is the radius of a Gaussian profile `exp(-(r/b)^2)`, whose rms radius is b.
    let b_meas = (sum_r2 / sum_n).sqrt();
    let z0 = 0.083 * q_kw.powf(0.4) - 1.02 * d_m;
    let b_model = 0.12 * (mid - z0);
    eprintln!("plume radius at {mid} m: {b_meas:.2} m, Heskestad {b_model:.2} m");
    assert!(
        b_meas > b_model / 2.0 && b_meas < b_model * 2.0,
        "radius {b_meas} against {b_model}"
    );
    assert!(s.handle.ledger().is_exact());
}

/// A sealed room carved into the ground (cells 4.. in x and z, 8 to 16 in y), `size` cells in x
/// and z and 8 cells high, with `fuel` voxels of oak; the walls, the floor and the ceiling are
/// granite.
fn room_scene(size: i32, fuel: &[[i32; 3]], rate: f64) -> Option<Scene> {
    Scene::windowed(rate, [32, 24, 32], true, |world, reg| {
        world.fill_box(
            p(32, 64, 32),
            p(32 + 8 * size, 128, 32 + 8 * size),
            Voxel::AIR,
        );
        let wood = Voxel::from_material(reg.id_of("oak_wood").expect("oak"));
        for f in fuel {
            world.set(p(f[0], f[1], f[2]), wood);
        }
    })
}

/// Checks that no cell without gas (the walls, the ceiling, the ground) holds anything.
fn assert_nothing_in_the_walls(snap: &WindowSnapshot) {
    let mut solid = 0;
    for (_, slot) in cells(snap) {
        let c = snap.grid.cell(slot);
        if c.s0 & 1023 == 0 {
            solid += 1;
            assert!(
                c.moles.iter().all(|&m| m == 0) && c.energy == 0,
                "gas or heat in a solid cell"
            );
        }
    }
    assert!(solid > 0);
}

/// A slab of oak of 1.6 m by 1.6 m in the middle of a sealed room of 6.4 m by 6.4 m by 6.4 m
/// burns for 35 s (at 3 times the data's rate); returns the soot per level of the room.
fn room_fire_soot(plume: bool) -> Option<[u64; 8]> {
    let mut fuel = Vec::new();
    for x in 56..72 {
        for z in 56..72 {
            fuel.push([x, 64, z]);
        }
    }
    let mut s = Scene::windowed(3.0, [32, 24, 32], plume, |world, reg| {
        world.fill_box(p(32, 64, 32), p(96, 128, 96), Voxel::AIR);
        let wood = Voxel::from_material(reg.id_of("oak_wood").expect("oak"));
        for f in &fuel {
            world.set(p(f[0], f[1], f[2]), wood);
        }
    })?;
    let focus = [6.4, 7.0, 6.4];
    s.run(focus, 100);
    s.handle.ignite_at([64, 64, 64], 12);
    s.run(focus, 700);
    let snap = s.handle.snapshot().expect("snapshot").expect("window");
    assert_nothing_in_the_walls(&snap);
    assert!(s.handle.ledger().is_exact());
    let soot = s.slot("soot");
    let mut by_level = [0u64; 8];
    for (c, slot) in cells(&snap) {
        let l = c[1] - 8;
        if (0..8).contains(&l) && (4..12).contains(&c[0]) && (4..12).contains(&c[2]) {
            by_level[l as usize] += u64::from(snap.grid.moles[slot * cw_sim_atmos::SLOTS + soot]);
        }
    }
    Some(by_level)
}

#[test]
fn a_fire_in_a_sealed_room_stays_inside_and_its_smoke_gathers_under_the_ceiling() {
    let (Some(with), Some(without)) = (room_fire_soot(true), room_fire_soot(false)) else {
        return;
    };
    eprintln!("soot by level with the plume {with:?}, without {without:?}");
    let total: u64 = with.iter().sum();
    assert!(total > 0);
    // Without the plume the smoke sits at the floor, at the fire; with it the ceiling layer holds
    // clearly more than the floor layer (the resolved flow of a sealed room under pressure mixes
    // part of it back).
    assert!(without[7] < without[0], "without the plume {without:?}");
    assert!(with[7] * 3 > with[0] * 5, "with the plume {with:?}");
    let top_half: u64 = with[4..].iter().sum();
    assert!(top_half * 100 > total * 52, "with the plume {with:?}");
}

#[test]
fn a_voxel_burning_in_a_sealed_room_keeps_exact_books_with_the_plume() {
    // One voxel at 400 times the data's burn rate (it is then limited by the air that flows to
    // it, a real voxel of oak burns for hours at the data's rate) burns to ash; the gas of the
    // window gains exactly its inventory of every element and nothing is in the walls.
    let fuel = [[44, 64, 44]];
    let Some(mut s) = room_scene(6, &fuel, 400.0) else {
        return;
    };
    let focus = [6.0, 7.0, 6.0];
    s.run(focus, 100);
    let before = window_atoms(&s);
    s.handle.ignite_at([44, 64, 44], 1);
    let mut done = false;
    for _ in 0..600 {
        s.run(focus, 100);
        let st = s.handle.stats();
        if st.ignitions >= 1 && st.burning_voxels == 0 {
            done = true;
            break;
        }
    }
    assert!(done, "the voxel did not burn away: {:?}", s.handle.stats());
    s.run(focus, 100);
    let snap = s.handle.snapshot().expect("snapshot").expect("window");
    assert_nothing_in_the_walls(&snap);
    let books = s.handle.fire_summary().books;
    assert_eq!(books.burnt_voxels, 1);
    let after = window_atoms(&s);
    assert!(s.handle.ledger().is_exact());
    let table = &s.tables.reactions[0];
    for (k, e) in s.tables.elements.iter().enumerate() {
        let delta = after[k] as i128 - before[k] as i128;
        assert_eq!(delta, i128::from(table.fuel_atoms_umol[k]), "element {e}");
    }
}

#[test]
fn identical_plumes_are_identical() {
    let run = || -> Option<(u64, cw_sim_atmos::FireSummary)> {
        let mut s = open_scene(true, OPEN_RATE)?;
        s.run(FOCUS, 100);
        s.handle.ignite_at([108, GROUND + 1, 108], 17);
        s.run(FOCUS, 300);
        let snap = s.handle.snapshot().expect("snapshot").expect("window");
        assert!(s.handle.ledger().is_exact());
        Some((snap.grid.hash(), s.handle.fire_summary()))
    };
    let (Some(a), Some(b)) = (run(), run()) else {
        return;
    };
    assert_eq!(a.0, b.0);
    assert_eq!(a.1.books, b.1.books);
    assert_eq!(a.1.burning, b.1.burning);
}

/// Furthest cell (x) that burned along the beam of the spread test (oak from cell 10 to 15, stone
/// from 16 to 21, oak beyond), 6000 ticks after lighting its end.
fn beam_reach(rate: f64, plume: bool) -> Option<(i32, f64)> {
    let mut s = Scene::windowed(rate, [32, 24, 32], plume, |world, reg| {
        let wood = Voxel::from_material(reg.id_of("oak_wood").expect("oak"));
        let stone = Voxel::from_material(reg.id_of("granite").expect("granite"));
        world.fill_box(p(80, GROUND, 160), p(128, GROUND + 2, 162), wood);
        world.fill_box(p(128, GROUND, 160), p(176, GROUND + 2, 162), stone);
        world.fill_box(p(176, GROUND, 160), p(200, GROUND + 2, 162), wood);
    })?;
    let focus = [14.0, 13.5, 13.2];
    s.run(focus, 100);
    s.handle.ignite_at([81, GROUND, 160], 1);
    let mut furthest = 10;
    let mut heat_first_minute_j = 0.0;
    for k in 0..120 {
        s.run(focus, 50);
        if k < 24 {
            heat_first_minute_j = s.handle.fire_summary().books.heat_j;
        }
        for (v, _, _) in s.handle.fire_summary().burning {
            furthest = furthest.max(v[0].div_euclid(8));
        }
    }
    // Mean heat release of the first 60 s in kW.
    Some((furthest, heat_first_minute_j / 60.0 * 1.0e-3))
}

/// Measurement for ADR 0005 (run with `--ignored --nocapture`): how far the fire climbs along the
/// beam at several burn rate multipliers, with and without the plume. Reaching cell 15 is the
/// pass mark of the spread test.
#[test]
#[ignore = "measurement"]
fn spread_along_the_beam_against_the_burn_rate() {
    for plume in [false, true] {
        for rate in [1.0, 2.0, 4.0, 5.0, 6.0, 8.0, 10.0, 20.0, 40.0] {
            if let Some((r, kw)) = beam_reach(rate, plume) {
                eprintln!(
                    "plume {plume} rate x{rate}: furthest cell {r} (pass at 15), mean {kw:.1} kW in the first 60 s"
                );
            }
        }
    }
}

/// Highest cell (y) that burned along a vertical post of oak (2 x 2 voxels, 6 cells = 4.8 m tall
/// on the ground), 6000 ticks after lighting its foot.
fn post_reach(rate: f64, plume: bool) -> Option<i32> {
    let mut s = Scene::windowed(rate, [32, 24, 32], plume, |world, reg| {
        let wood = Voxel::from_material(reg.id_of("oak_wood").expect("oak"));
        world.fill_box(p(100, GROUND, 100), p(102, GROUND + 48, 102), wood);
    })?;
    let focus = [10.0, 15.0, 10.0];
    s.run(focus, 100);
    s.handle.ignite_at([100, GROUND, 100], 1);
    let mut highest = GROUND / 8;
    for _ in 0..120 {
        s.run(focus, 50);
        for (v, _, _) in s.handle.fire_summary().burning {
            highest = highest.max(v[1].div_euclid(8));
        }
    }
    Some(highest)
}

/// Measurement for ADR 0005: how high the fire climbs up a post (cell 20 is the foot, 25 the top).
#[test]
#[ignore = "measurement"]
fn climb_up_a_post_against_the_burn_rate() {
    for plume in [false, true] {
        for rate in [1.0, 2.0, 4.0, 10.0, 20.0, 40.0] {
            if let Some(r) = post_reach(rate, plume) {
                eprintln!("post: plume {plume} rate x{rate}: highest cell {r} (top at 25)");
            }
        }
    }
}
