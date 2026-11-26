//! Fire (M5 task C): burn rate against the data, element conservation, a fire in a sealed box,
//! spread along a wooden beam and not across stone, determinism.
//!
//! The scenes burn with a faster rate than the bundled data (`FAST_RATE`: the minutes of a real
//! log would be hours of simulation); the burn-rate test uses the bundled data itself.

#![allow(clippy::expect_used, clippy::needless_range_loop)]

mod common;

use cw_data::{GasRegistry, MaterialRegistry, ReactionRegistry};
use cw_sim_atmos::fire::{BURNING_STATE_BIT, CellView, CellViews, Fire, FireTables, TOTAL_MICRO};
use cw_sim_atmos::{GasTables, SLOTS};
use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};

use common::scene::{GROUND, Scene, box_scene, p, window_atoms};

#[test]
fn the_burn_rate_matches_the_data_at_fixed_conditions() {
    // No GPU: a voxel of oak on the floor of a cell of hot air, with the state of the cell held
    // fixed, burns at the rate of the data per exposed face.
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let gases = GasRegistry::load_bundled().expect("gases");
    let reactions = ReactionRegistry::load_bundled(&reg, &gases).expect("reactions");
    let gas_tables = GasTables::new(&gases);
    let tables = FireTables::new(&reactions, &gases, &reg, &gas_tables).expect("tables");
    let rate = f64::from(tables.reactions[0].reaction.burn_rate_at(0.2095, 1200.0));
    let mut world = VoxelWorld::new(VoxelBounds::new(p(0, 0, 0), p(64, 64, 64)));
    let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
    world.fill_box(p(0, 0, 0), p(64, 8, 64), granite);
    let wood = Voxel::from_material(reg.id_of("oak_wood").expect("oak"));
    // Inside cell (1, 1, 1): five faces see air, the one below sees granite.
    world.set(p(12, 8, 12), wood);
    let mut fire = Fire::new(tables.clone());
    let cell = [1, 1, 1];
    let n_o2 = 4_500_000u32;
    let mut moles = [0u32; SLOTS];
    moles[gases.id_of("O2").expect("O2").index()] = n_o2;
    moles[gases.id_of("N2").expect("N2").index()] = 17_000_000;
    let cv: f64 = (0..SLOTS)
        .map(|s| f64::from(moles[s]) * 1.0e-6 * gas_tables.cv_j_molk[s])
        .sum();
    let energy_mj = (1200.0 * cv * 1.0e3) as u32;
    let mut views = CellViews::new(vec![CellView::new(&tables, cell, 0, 500, moles, energy_mj)]);
    views.mark_usable(|_| true);
    fire.request_ignition([12, 8, 12], 0);
    assert_eq!(fire.ignite_scan(&mut world, &views), 1);
    let ticks = 2000;
    for _ in 0..ticks {
        fire.burn(&mut world, &views, None);
    }
    let burnt_kg = fire.books().fuel_kg;
    let seconds = f64::from(ticks) * 0.05;
    let expected = 5.0 * 0.01 * rate;
    let measured = burnt_kg / seconds;
    assert!(
        (measured / expected - 1.0).abs() < 0.01,
        "measured {measured:.3e} kg/s, data says {expected:.3e}"
    );
    // The heat is the heat of reaction per kg, the oxygen the stoichiometry of the data.
    let r = &tables.reactions[0];
    let heat = fire.books().heat_j / burnt_kg;
    assert!((heat / f64::from(r.reaction.heat_of_reaction_j_kg) - 1.0).abs() < 1.0e-3);
    let o2 = fire.books().consumed_umol[gases.id_of("O2").expect("O2").index()] as f64 * 1.0e-6;
    assert!((o2 / burnt_kg / 41.18 - 1.0).abs() < 0.01);
    assert!(fire.books().fuel_kg < 0.75);
    assert_eq!(TOTAL_MICRO, 255 * 4096);
}

#[test]
fn a_fire_in_a_sealed_box_goes_out_below_the_oxygen_limit_and_leaves_the_predicted_co2() {
    // A box of 2 x 2 x 2 cells (1.6 m, 4.1 m3: 35.8 mol of oxygen) with one voxel of oak.
    let Some(mut s) = box_scene(3.0, [4, 8, 4], [2, 2, 2], &[[36, 64, 36]]) else {
        return;
    };
    let focus = [3.6, 7.0, 3.6];
    s.run(focus, 100);
    let before = window_atoms(&s);
    let co2 = s.slot("CO2");
    let o2 = s.slot("O2");
    let box_cells = [
        [4, 8, 4],
        [5, 8, 4],
        [4, 9, 4],
        [5, 9, 4],
        [4, 8, 5],
        [5, 8, 5],
        [4, 9, 5],
        [5, 9, 5],
    ];
    let box_moles = |s: &Scene, slot: usize| -> f64 {
        let snap = s.handle.snapshot().expect("snapshot").expect("window");
        box_cells
            .iter()
            .map(|c| f64::from(snap.cell(*c).expect("cell").0.moles[slot]))
            .sum::<f64>()
            * 1.0e-6
    };
    let gas_slots: Vec<usize> = (0..SLOTS)
        .filter(|&i| i != s.slot("soot") && i < s.gases.len())
        .collect();
    let box_gas = |s: &Scene| -> f64 { gas_slots.iter().map(|&i| box_moles(s, i)).sum() };
    let (o2_0, co2_0, gas_0) = (box_moles(&s, o2), box_moles(&s, co2), box_gas(&s));
    s.handle.ignite_at([36, 64, 36], 0);
    let mut out_at = None;
    for k in 0..600 {
        s.run(focus, 100);
        let st = s.handle.stats();
        if st.ignitions > 0 && st.burning_voxels == 0 {
            out_at = Some(k);
            break;
        }
    }
    s.run(focus, 100);
    let out_at = out_at.expect("the fire went out");
    let books = s.handle.fire_summary().books;
    let burnt_kg = books.fuel_kg;
    // The fuel did not run out: the voxel is still wood, no longer burning.
    let v = s.world.get(p(36, 64, 36));
    assert_eq!(v.material(), s.id("oak_wood"), "the voxel is used up");
    assert_eq!(v.state() & BURNING_STATE_BIT, 0);
    assert!(burnt_kg < 0.6, "burnt {burnt_kg} kg");
    // Oxygen fraction at the end: just under the limit of the data.
    let limit = f64::from(s.reactions.iter().next().expect("r").min_oxidiser_fraction);
    let x_o2 = box_moles(&s, o2) / box_gas(&s);
    assert!(
        x_o2 < limit + 0.002 && x_o2 > limit - 0.02,
        "O2 fraction {x_o2:.4}, limit {limit} (out after {out_at} x 100 ticks)"
    );
    // Predicted amount of fuel from the limit: o2_0 - a m = limit (gas_0 + b m).
    let table = &s.tables.reactions[0];
    let per_kg = 1.0 / table.voxel_mass_kg;
    let umol = |list: &[(usize, u64)], slot: usize| -> f64 {
        list.iter()
            .find(|(i, _)| *i == slot)
            .map_or(0.0, |(_, n)| *n as f64 * 1.0e-6 * per_kg)
    };
    let a = umol(&table.reactants, o2);
    let gas_made: f64 = table
        .products
        .iter()
        .filter(|(i, _)| *i != s.slot("soot"))
        .map(|(i, _)| umol(&table.products, *i))
        .sum();
    let b = gas_made - a;
    let predicted_kg = (o2_0 - limit * gas_0) / (a + limit * b);
    assert!(
        (burnt_kg / predicted_kg - 1.0).abs() < 0.1,
        "burnt {burnt_kg:.4} kg, the oxygen limit predicts {predicted_kg:.4} kg"
    );
    // The carbon dioxide is what the fuel makes. Not to the micromole: the water that condenses
    // on the cold walls fills gas voxels with liquid, and the cell keeps its density when its gas
    // volume changes (task A: the displaced gas goes to the surroundings, counted as exported),
    // which took 0.13 % of the CO2 out of this sealed box. The element ledger is exact where
    // nothing condenses (next test).
    let co2_made = box_moles(&s, co2) - co2_0;
    let co2_books = books.released_umol[co2] as f64 * 1.0e-6;
    assert!(
        (co2_made / co2_books - 1.0).abs() < 0.005,
        "box gained {co2_made} mol of CO2, the books say {co2_books}"
    );
    assert!((co2_books / burnt_kg - umol(&table.products, co2)).abs() < 0.05);
    assert!(s.handle.ledger().is_exact());
    let _ = before;
}

#[test]
fn burning_a_pile_conserves_every_element_exactly() {
    // A box of 4 x 4 x 4 cells (33 m3) holds enough oxygen for three voxels of oak to burn
    // away; they become ash and every atom they held is in the gas.
    let fuel = [[44, 64, 44], [45, 64, 44], [44, 65, 44]];
    // 40 times the data's rate: with the plume the products and the heat leave the burning cell, the
    // fire burns at the cold-gas rate of the data (0.15 of the reference), and at 4 times the rate
    // the last voxel needs more than the 3000 s that the loop below allows.
    let Some(mut s) = box_scene(40.0, [4, 8, 4], [6, 4, 6], &fuel) else {
        return;
    };
    let focus = [6.0, 7.0, 6.0];
    s.run(focus, 100);
    let before = window_atoms(&s);
    s.handle.ignite_at([44, 64, 44], 2);
    let mut done = false;
    for _ in 0..600 {
        s.run(focus, 100);
        let st = s.handle.stats();
        if st.ignitions >= 3 && st.burning_voxels == 0 {
            done = true;
            break;
        }
    }
    assert!(done, "the pile did not burn away: {:?}", s.handle.stats());
    s.run(focus, 60);
    let books = s.handle.fire_summary().books;
    assert_eq!(books.burnt_voxels, 3);
    let ash = s.id("ash");
    for f in fuel {
        assert_eq!(s.world.get(p(f[0], f[1], f[2])).material(), ash);
    }
    let table = &s.tables.reactions[0];
    let after = window_atoms(&s);
    assert!(s.handle.ledger().is_exact());
    for (k, e) in s.tables.elements.iter().enumerate() {
        let delta = after[k] as i128 - before[k] as i128;
        let inventory = 3 * i128::from(table.fuel_atoms_umol[k]);
        assert_eq!(delta, inventory, "element {e}");
        assert_eq!(books.fuel_atoms_umol[k] as i128, inventory, "books of {e}");
    }
    // The inventory is the analysis of the wood within 2 % (checked when the tables are built):
    // 3 voxels of 0.75 kg hold 1.1138 kg of carbon.
    let carbon = s.tables.elements.iter().position(|e| e == "C").expect("C");
    let grams = 3.0 * table.fuel_atoms_umol[carbon] as f64 * 1.0e-6 * 12.011;
    assert!((grams / 1113.75 - 1.0).abs() < 0.02, "{grams} g of carbon");
}

/// Voxel coordinates of the cells that held burning voxels so far, from the books.
fn burning_x_cells(s: &Scene, seen: &mut std::collections::BTreeSet<i32>) {
    for (v, _, _) in s.handle.fire_summary().burning {
        seen.insert(v[0].div_euclid(8));
    }
}

fn beam_scene() -> Option<Scene> {
    // (Burns ten times faster than the data: the beam is lit end to end in minutes.)
    // A beam of 2 x 2 voxels on the ground (cell row y = 20, z = 20): oak from x = 80 to 128
    // (cells 10-15), granite from 128 to 176 (cells 16-21), oak again from 176 to 200 (22-24).
    Scene::new(10.0, |world, reg| {
        let wood = Voxel::from_material(reg.id_of("oak_wood").expect("oak"));
        let stone = Voxel::from_material(reg.id_of("granite").expect("granite"));
        world.fill_box(p(80, GROUND, 160), p(128, GROUND + 2, 162), wood);
        world.fill_box(p(128, GROUND, 160), p(176, GROUND + 2, 162), stone);
        world.fill_box(p(176, GROUND, 160), p(200, GROUND + 2, 162), wood);
    })
}

#[test]
fn fire_spreads_along_a_wooden_beam_and_not_across_stone() {
    let Some(mut s) = beam_scene() else { return };
    let focus = [14.0, 13.5, 13.2];
    s.run(focus, 100);
    s.handle.ignite_at([81, GROUND, 160], 1);
    let mut seen = std::collections::BTreeSet::new();
    for _ in 0..120 {
        s.run(focus, 50);
        burning_x_cells(&s, &mut seen);
    }
    let st = s.handle.stats();
    assert!(st.ledger_ok);
    // The fire went on from the first cell into the next ones.
    let furthest = *seen.iter().max().expect("burned somewhere");
    assert!(
        furthest >= 15,
        "fire reached cell {furthest} only; cells that burned: {seen:?}"
    );
    // The far oak beyond three cells of stone never caught.
    assert!(
        seen.iter().all(|&c| c < 16),
        "fire crossed the stone: {seen:?}"
    );
    let far = s.world.get(p(180, GROUND, 160));
    assert_eq!(far.material(), s.id("oak_wood"));
    assert_eq!(far.state() & BURNING_STATE_BIT, 0);
    // Stone is never touched.
    assert_eq!(s.world.get(p(140, GROUND, 160)).material(), s.id("granite"));
}

#[test]
fn identical_fires_are_identical() {
    let run = || -> Option<(u64, cw_sim_atmos::FireSummary)> {
        let mut s = beam_scene()?;
        let focus = [14.0, 13.5, 13.2];
        s.run(focus, 100);
        s.handle.ignite_at([81, GROUND, 160], 1);
        s.run(focus, 1500);
        let snap = s.handle.snapshot().expect("snapshot").expect("window");
        Some((snap.grid.hash(), s.handle.fire_summary()))
    };
    let (Some(a), Some(b)) = (run(), run()) else {
        return;
    };
    assert!(!a.1.burning.is_empty(), "nothing burned");
    assert_eq!(a.0, b.0);
    assert_eq!(a.1.burning, b.1.burning);
    assert_eq!(a.1.books, b.1.books);
}

#[test]
fn smoke_settles_onto_the_floor_and_is_booked_as_deposited() {
    // Particles of 50 um settle at 7.6 cm/s (Stokes): smoke released at the top of a sealed box
    // of 2 x 2 x 2 cells reaches its floor within minutes. Everything that left the gas is in
    // the deposited account, and what is in the air plus what was deposited is what was released.
    let Some(mut s) = Scene::custom(1.0, 5.0e-5, |world, _| {
        world.fill_box(p(32, 64, 32), p(48, 80, 48), Voxel::AIR);
    }) else {
        return;
    };
    let focus = [3.6, 7.0, 3.6];
    s.run(focus, 100);
    let soot = s.slot("soot");
    let released = 4_000_000i32;
    for x in 4..6 {
        for z in 4..6 {
            let mut d = [0; SLOTS];
            d[soot] = released / 4;
            s.handle.add_source([x, 9, z], d, 0);
        }
    }
    s.run(focus, 60);
    let at = |s: &Scene, y: i32| -> u64 {
        let snap = s.handle.snapshot().expect("snapshot").expect("window");
        let mut n = 0u64;
        for x in 4..6 {
            for z in 4..6 {
                n += u64::from(snap.cell([x, y, z]).expect("cell").0.moles[soot]);
            }
        }
        n
    };
    assert!(at(&s, 9) + at(&s, 8) > 2_000_000, "released into the box");
    s.run(focus, 400);
    assert!(at(&s, 8) > 0, "no smoke came down");
    s.run(focus, 4000);
    s.run(focus, 20);
    let ledger = s.handle.ledger();
    assert!(ledger.is_exact(), "{:?}", ledger.violations);
    let deposited = ledger.deposited[soot];
    assert!(deposited > 3_600_000, "deposited {deposited}");
    let air = at(&s, 8) + at(&s, 9);
    assert_eq!(
        air + deposited,
        u64::try_from(released).expect("positive"),
        "air {air} + deposited {deposited}"
    );
}

/// Cost of the burning voxels (CPU only): a lattice of 10 400 oak voxels with six exposed faces
/// each, in cells of hot air that stay as they are. Prints ns per voxel and tick.
/// `cargo test -p cw_sim_atmos --release --test fire bench_ -- --ignored --nocapture`
#[test]
#[ignore]
fn bench_ten_thousand_burning_voxels() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let gases = GasRegistry::load_bundled().expect("gases");
    let reactions = ReactionRegistry::load_bundled(&reg, &gases).expect("reactions");
    let gas_tables = GasTables::new(&gases);
    let tables = FireTables::new(&reactions, &gases, &reg, &gas_tables).expect("tables");
    let mut world = VoxelWorld::new(VoxelBounds::new(p(0, 0, 0), p(128, 64, 128)));
    let wood = Voxel::from_material(reg.id_of("oak_wood").expect("oak"));
    // A checkerboard of 40 x 13 x 40 sites: every second one is oak.
    let mut count = 0;
    for z in 8..48 {
        for y in 8..21 {
            for x in 8..48 {
                if (x + y + z) % 2 == 0 {
                    world.set(p(x, y, z), wood);
                    count += 1;
                }
            }
        }
    }
    let mut fire = Fire::new(tables.clone());
    let mut moles = [0u32; SLOTS];
    moles[gases.id_of("O2").expect("O2").index()] = 4_500_000;
    moles[gases.id_of("N2").expect("N2").index()] = 17_000_000;
    let cv: f64 = (0..SLOTS)
        .map(|s| f64::from(moles[s]) * 1.0e-6 * gas_tables.cv_j_molk[s])
        .sum();
    let energy_mj = (1000.0 * cv * 1.0e3) as u32;
    let mut list = Vec::new();
    for z in 0..16 {
        for y in 0..8 {
            for x in 0..16 {
                list.push(CellView::new(&tables, [x, y, z], 0, 512, moles, energy_mj));
            }
        }
    }
    let mut views = CellViews::new(list);
    views.mark_usable(|_| true);
    fire.request_ignition([28, 14, 28], 22);
    fire.ignite_scan(&mut world, &views);
    let n = fire.burning_voxels();
    assert!(n > 9000, "{n} of {count} burning");
    let mut times = Vec::new();
    for _ in 0..40 {
        let t = std::time::Instant::now();
        fire.burn(&mut world, &views, None);
        times.push(t.elapsed().as_secs_f64());
    }
    times.sort_by(f64::total_cmp);
    let median = times[times.len() / 2];
    eprintln!(
        "BENCH {n} burning voxels: median {:.3} ms per tick = {:.0} ns per voxel",
        median * 1e3,
        median * 1e9 / n as f64
    );
    // The ignition scan (every 4 ticks) with a hot lattice around.
    let t = std::time::Instant::now();
    fire.ignite_scan(&mut world, &views);
    eprintln!(
        "BENCH ignition scan {:.3} ms",
        t.elapsed().as_secs_f64() * 1e3
    );
}

/// CPU cost of the plume for the stress pile (a checkerboard cube of 28 x 28 x 28 voxels of oak,
/// 10 976 voxels, as `--set fuel_pile` places it), with and without the plume, and the number of
/// source records per tick. Statics are the pile's: the pocket cells inside have no open faces.
/// `cargo test -p cw_sim_atmos --release --test fire bench_plume -- --ignored --nocapture`
#[test]
#[ignore]
fn bench_plume_of_the_stress_pile() {
    use cw_sim_atmos::config::AmbientConfig;
    use cw_sim_atmos::plume::{PlumeEnv, Statics};
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let gases = GasRegistry::load_bundled().expect("gases");
    let reactions = ReactionRegistry::load_bundled(&reg, &gases).expect("reactions");
    let gas_tables = GasTables::new(&gases);
    let tables = FireTables::new(&reactions, &gases, &reg, &gas_tables).expect("tables");
    let wood = Voxel::from_material(reg.id_of("oak_wood").expect("oak"));
    let pile_world = || {
        let mut world = VoxelWorld::new(VoxelBounds::new(p(0, 0, 0), p(256, 640, 256)));
        for z in 0..28 {
            for y in 0..28 {
                for x in 0..28 {
                    if (x + y + z) % 2 == 0 {
                        world.set(p(36 + x, 8 + y, 36 + z), wood);
                    }
                }
            }
        }
        world
    };
    let mut world = pile_world();
    // Window of 16 x 80 x 16 cells; the pile occupies cells 4..8, 1..5, 4..8.
    let dims = [16i32, 80, 16];
    let in_pile =
        |c: [i32; 3]| (4..8).contains(&c[0]) && (1..5).contains(&c[1]) && (4..8).contains(&c[2]);
    let mut words = Vec::new();
    for z in 0..dims[2] {
        for y in 0..dims[1] {
            for x in 0..dims[0] {
                let c = [x, y, z];
                let area = |d: [i32; 3]| -> u32 {
                    let n = [c[0] + d[0], c[1] + d[1], c[2] + d[2]];
                    match (in_pile(c), in_pile(n)) {
                        (true, true) => 0,
                        (true, false) | (false, true) => 32,
                        _ => 64,
                    }
                };
                let gas = if in_pile(c) { 256 } else { 512 };
                words.push([
                    gas,
                    area([1, 0, 0]) | (area([0, 1, 0]) << 8) | (area([0, 0, 1]) << 16),
                ]);
            }
        }
    }
    let mut moles = [0u32; SLOTS];
    moles[gases.id_of("O2").expect("O2").index()] = 4_500_000;
    moles[gases.id_of("N2").expect("N2").index()] = 17_000_000;
    let cv: f64 = (0..SLOTS)
        .map(|s| f64::from(moles[s]) * 1.0e-6 * gas_tables.cv_j_molk[s])
        .sum();
    let energy_mj = (400.0 * cv * 1.0e3) as u32;
    let mut list = Vec::new();
    for z in 3..9 {
        for y in 0..6 {
            for x in 3..9 {
                list.push(CellView::new(&tables, [x, y, z], 0, 512, moles, energy_mj));
            }
        }
    }
    let mut views = CellViews::new(list);
    views.mark_usable(|_| true);
    let ambient = AmbientConfig::default();
    let pending = |_: [i32; 3]| false;
    let env = PlumeEnv {
        statics: Statics {
            words: &words,
            dims,
            origin: [0, 0, 0],
        },
        pending: &pending,
        ambient: &ambient,
    };
    let mut fire = Fire::new(tables.clone());
    fire.request_ignition([50, 22, 50], 30);
    fire.ignite_scan(&mut world, &views);
    let n = fire.burning_voxels();
    assert!(n > 9000, "{n} burning");
    let mut with_plume = Vec::new();
    let mut without = Vec::new();
    let mut records = (0, 0);
    for tick in 0..300 {
        // Same fire for both: the plume does not change what the fire burns.
        let t = std::time::Instant::now();
        let out = fire.burn(&mut world, &views, Some(&env));
        let dt = t.elapsed().as_secs_f64();
        if tick >= 100 {
            with_plume.push(dt);
            records = (out.deltas.len(), out.plume.cells as usize);
            without.push(out.plume_ms * 1e-3);
        }
    }
    with_plume.sort_by(f64::total_cmp);
    without.sort_by(f64::total_cmp);
    eprintln!(
        "BENCH pile: {n} burning voxels, burn with plume median {:.3} ms; post-processing and plume {:.3} ms; {} source records per tick of which {} placed by the plume; {} columns",
        with_plume[with_plume.len() / 2] * 1e3,
        without[without.len() / 2] * 1e3,
        records.0,
        records.1,
        fire.plume().columns()
    );
    // The same fire without the plume.
    let mut plain = Vec::new();
    let mut fire2 = Fire::new(tables.clone());
    let mut world2 = pile_world();
    fire2.request_ignition([50, 22, 50], 30);
    fire2.ignite_scan(&mut world2, &views);
    for tick in 0..300 {
        let t = std::time::Instant::now();
        fire2.burn(&mut world2, &views, None);
        if tick >= 100 {
            plain.push(t.elapsed().as_secs_f64());
        }
    }
    plain.sort_by(f64::total_cmp);
    eprintln!(
        "BENCH same fire without the plume: median {:.3} ms per tick",
        plain[plain.len() / 2] * 1e3
    );
}
