//! Analytical checks of the micro-voxel black-box compiler.

use cw_core::ids::MaterialId;
use cw_data::MaterialRegistry;
use cw_sim_industry::{
    BenchSupply, BlackBoxNode, Blueprint, DEFAULT_SOURCE_RESISTANCE_OHM, MicroGrid,
    REFERENCE_AMBIENT_K, bake_micro_mesh, best_conductor, cell_pos, compile_blackbox,
    heater_element,
};
use std::sync::Arc;

const CELL_M: f64 = 0.001;
const AMBIENT_K: f32 = REFERENCE_AMBIENT_K as f32;

#[allow(clippy::expect_used)] // test helper, not a `#[test]` fn
fn registry() -> MaterialRegistry {
    MaterialRegistry::load_bundled().expect("materials")
}

#[allow(clippy::expect_used)] // test helper, not a `#[test]` fn
fn resistivity(reg: &MaterialRegistry, id: MaterialId) -> f64 {
    f64::from(
        reg.get(id)
            .and_then(|m| m.electrical)
            .expect("conductor")
            .resistivity_ohm_m,
    )
}

/// A bar along x from `x0` to `x1` (exclusive) with an `a x a` cross-section at `(y, z)`.
fn bar(g: &mut MicroGrid, x0: u8, x1: u8, y: u8, z: u8, a: u8, m: MaterialId) {
    g.fill_box((x0, y, z), (x1, y + a, z + a), Some(m));
}

#[allow(clippy::expect_used)] // test helper, not a `#[test]` fn
/// Ports A and B on the occupied cells of the planes `x = xa` and `x = xb`.
fn end_ports(g: &mut MicroGrid, xa: u8, xb: u8) {
    let a = g.add_port("A").expect("port");
    g.add_port_box(a, (xa, 0, 0), (xa + 1, 32, 32))
        .expect("terminals");
    let b = g.add_port("B").expect("port");
    g.add_port_box(b, (xb, 0, 0), (xb + 1, 32, 32))
        .expect("terminals");
}

fn within(actual: f64, expected: f64, rel: f64) -> bool {
    ((actual - expected) / expected).abs() <= rel
}

#[test]
fn straight_bar_matches_rho_l_over_a() {
    let reg = registry();
    let cu = best_conductor(&reg).expect("conductor");
    let rho = resistivity(&reg, cu);
    for (len, a) in [(32u8, 4u8), (20, 1), (12, 7)] {
        let mut g = MicroGrid::new(CELL_M as f32).expect("grid");
        bar(&mut g, 0, len, 10, 10, a, cu);
        end_ports(&mut g, 0, len - 1);
        let bb = compile_blackbox(&g, &reg).expect("compile");
        // The ports pin the centres of the end cells: the conducting length is len - 1 cells.
        let l_m = f64::from(len - 1) * CELL_M;
        let area_m2 = (f64::from(a) * CELL_M).powi(2);
        let expected = rho * l_m / area_m2;
        let r = bb.port_to_port_resistance_ohm(0, 1);
        assert!(
            within(r, expected, 0.01),
            "{len} x {a}^2: R = {r:e}, rho L / A = {expected:e}"
        );
        // Y is symmetric with rows summing to zero (no current to ground).
        let y = &bb.conductance_matrix_s;
        assert_eq!(y[1].to_bits(), y[2].to_bits());
        assert!((y[0] + y[1]).abs() <= 1e-9 * y[0]);
    }
    let bb =
        compile_blackbox(&Blueprint::ResistorBar.build(&reg).expect("bp"), &reg).expect("compile");
    let expected = rho * 31.0 * CELL_M / (16.0 * CELL_M * CELL_M);
    assert!(within(bb.port_to_port_resistance_ohm(0, 1), expected, 0.01));
}

#[test]
fn series_and_parallel_resistors_match_analytical() {
    let reg = registry();
    let cu = best_conductor(&reg).expect("conductor");
    let fe = reg
        .iter()
        .filter_map(|(id, m)| m.electrical.map(|e| (id, e.resistivity_ohm_m)))
        .filter(|(id, _)| *id != cu)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(id, _)| id)
        .expect("a second conductor");
    let (rho_cu, rho_fe) = (resistivity(&reg, cu), resistivity(&reg, fe));
    let area = |a: u8| (f64::from(a) * CELL_M).powi(2);

    // Series: 2 x 2 bar, cells 0..12 of one metal and 12..30 of the other. The interface lies
    // half a cell past the centre of cell 11, so the lengths are 11.5 and 17.5 cells.
    let mut g = MicroGrid::new(CELL_M as f32).expect("grid");
    bar(&mut g, 0, 12, 8, 8, 2, cu);
    bar(&mut g, 12, 30, 8, 8, 2, fe);
    end_ports(&mut g, 0, 29);
    let r1 = rho_cu * 11.5 * CELL_M / area(2);
    let r2 = rho_fe * 17.5 * CELL_M / area(2);
    let r = compile_blackbox(&g, &reg)
        .expect("compile")
        .port_to_port_resistance_ohm(0, 1);
    assert!(within(r, r1 + r2, 0.02), "series {r:e} vs {:e}", r1 + r2);

    // Parallel: a 3 x 3 conductor bar and a 2 x 2 bar of the other metal, apart, between the
    // same two port planes.
    let mut g = MicroGrid::new(CELL_M as f32).expect("grid");
    bar(&mut g, 0, 25, 4, 4, 3, cu);
    bar(&mut g, 0, 25, 20, 20, 2, fe);
    end_ports(&mut g, 0, 24);
    let r1 = rho_cu * 24.0 * CELL_M / area(3);
    let r2 = rho_fe * 24.0 * CELL_M / area(2);
    let expected = r1 * r2 / (r1 + r2);
    let r = compile_blackbox(&g, &reg)
        .expect("compile")
        .port_to_port_resistance_ohm(0, 1);
    assert!(within(r, expected, 0.02), "parallel {r:e} vs {expected:e}");
}

#[allow(clippy::expect_used)] // test helper, not a `#[test]` fn
/// Busbars 8 x 8 mm, joined by a `neck x neck` cross-section 6 mm long.
fn busbar_with_neck(reg: &MaterialRegistry, neck: u8) -> MicroGrid {
    let cu = best_conductor(reg).expect("conductor");
    let mut g = MicroGrid::new(CELL_M as f32).expect("grid");
    bar(&mut g, 0, 12, 12, 12, 8, cu);
    let off = 12 + (8 - neck) / 2;
    bar(&mut g, 12, 18, off, off, neck, cu);
    bar(&mut g, 18, 30, 12, 12, 8, cu);
    end_ports(&mut g, 0, 29);
    g
}

#[test]
fn thin_neck_fuses_before_thick_busbar() {
    let reg = registry();
    let thin = compile_blackbox(&busbar_with_neck(&reg, 1), &reg).expect("compile");
    let thick = compile_blackbox(&busbar_with_neck(&reg, 8), &reg).expect("compile");
    let (i_thin, i_thick) = (
        thin.fuse_current_a.expect("thin fuses"),
        thick.fuse_current_a.expect("thick fuses"),
    );
    assert!(i_thin < i_thick, "thin {i_thin} A, thick {i_thick} A");
    let hot = thin.hot_spot_node.expect("hot spot");
    assert!(
        thin.nodes[hot].hot_spot && thin.nodes[hot].cells <= 8,
        "the neck is the hot spot"
    );
    assert!(thin.bottleneck_max_power_w > 0.0);

    // Driven at a current: below the rating it settles intact, above it blows open.
    let run = |bb: &Arc<_>, current_a: f64, seconds: u32| {
        let mut node = BlackBoxNode::new(Arc::clone(bb), AMBIENT_K);
        let y00 = node.model().conductance_s(0, 0);
        let v = current_a / y00;
        let mut last = None;
        for _ in 0..seconds * 10 {
            last = Some(node.step(&[v, 0.0], 0.1));
        }
        assert!(node.invariants().is_ok(), "{:?}", node.ledger());
        last.expect("stepped")
    };
    let thin = Arc::new(thin);
    let thick = Arc::new(thick);
    let below = run(&thin, 0.9 * i_thin, 600);
    assert!(!below.blown, "90 % of the rating holds: {below:?}");
    let above = run(&thin, 1.1 * i_thin, 600);
    assert!(above.blown, "110 % of the rating blows: {above:?}");
    assert_eq!(
        above.port_currents_a,
        vec![0.0, 0.0],
        "open circuit after blowing"
    );
    assert_eq!(above.electrical_power_w, 0.0);
    let busbar = run(&thick, 1.1 * i_thin, 600);
    assert!(
        !busbar.blown,
        "the thick bar carries the current that blew the neck"
    );
}

#[test]
fn energy_and_mass_conservation() {
    let reg = registry();
    for bp in Blueprint::CIRCUITS {
        let grid = bp.build(&reg).expect("blueprint");
        let bb = Arc::new(compile_blackbox(&grid, &reg).expect("compile"));
        let mut exact = 0.0;
        for (i, c) in grid.cells().iter().enumerate() {
            if let Some(id) = c {
                let rho = f64::from(reg.get(*id).expect("material").density_kg_m3);
                exact += rho * CELL_M.powi(3);
                assert_eq!(cw_sim_industry::cell_index(cell_pos(i)), i);
            }
        }
        assert!(within(bb.total_mass_kg, exact, 1e-6), "{bp:?} mass");
        assert!(within(grid.total_mass_kg(&reg), exact, 1e-6));

        let mut node = BlackBoxNode::new(Arc::clone(&bb), AMBIENT_K);
        let supply = BenchSupply {
            emf_v: 12.0,
            source_resistance_ohm: DEFAULT_SOURCE_RESISTANCE_OHM,
        };
        let mut lit = false;
        for _ in 0..300 {
            let r = node.step_bench(supply, 1.0 / 60.0);
            let e = &r.eval;
            assert!(
                (e.heat_power_w + e.light_power_w - e.electrical_power_w).abs()
                    <= 1e-12 * e.electrical_power_w.max(1.0),
                "{bp:?}: heat + light = electrical"
            );
            if !e.blown {
                let vi = r.terminal_voltage_v * r.current_a;
                assert!(
                    (vi - e.electrical_power_w).abs() <= 1e-9 * vi.max(1.0),
                    "{bp:?}: V I = {vi} vs {}",
                    e.electrical_power_w
                );
            }
            lit |= e.light_power_w > 0.0;
            assert!(node.invariants().is_ok(), "{bp:?}: {:?}", node.ledger());
        }
        assert_eq!(
            lit,
            bp == Blueprint::MicroLamp,
            "{bp:?}: only the filament gives light"
        );
        assert!(node.ledger().electrical_in_j > 0.0);
    }
}

#[test]
fn compilation_is_deterministic() {
    let reg = registry();
    for bp in Blueprint::CIRCUITS {
        let (g1, g2) = (bp.build(&reg).expect("bp"), bp.build(&reg).expect("bp"));
        assert_eq!(g1.content_hash(), g2.content_hash());
        let (a, b) = (
            compile_blackbox(&g1, &reg).expect("compile"),
            compile_blackbox(&g2, &reg).expect("compile"),
        );
        assert_eq!(a.compiled_hash, b.compiled_hash);
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a.conductance_matrix_s), bits(&b.conductance_matrix_s));
        assert_eq!(a, b);
        assert_eq!(bake_micro_mesh(&g1, &reg), bake_micro_mesh(&g2, &reg));
    }
    // A one-cell edit changes both hashes.
    let mut g = Blueprint::ResistorBar.build(&reg).expect("bp");
    let before = compile_blackbox(&g, &reg).expect("compile");
    g.set((10, 14, 14), None).expect("erase");
    let after = compile_blackbox(&g, &reg).expect("compile");
    assert_ne!(before.source_hash, after.source_hash);
    assert_ne!(before.compiled_hash, after.compiled_hash);
}

#[test]
fn lamp_glows_and_heater_heats() {
    let reg = registry();
    let lamp = Arc::new(
        compile_blackbox(&Blueprint::MicroLamp.build(&reg).expect("bp"), &reg).expect("compile"),
    );
    let mut node = BlackBoxNode::new(Arc::clone(&lamp), AMBIENT_K);
    let supply = BenchSupply {
        emf_v: 12.0,
        source_resistance_ohm: DEFAULT_SOURCE_RESISTANCE_OHM,
    };
    let mut last = None;
    for _ in 0..600 {
        last = Some(node.step_bench(supply, 1.0 / 60.0));
    }
    let r = last.expect("stepped");
    assert!(!r.eval.blown, "{r:?}");
    assert!(r.eval.hot_spot_temp_k > 1800.0, "white hot: {r:?}");
    assert!(r.eval.luminous_flux_lm > 50.0, "{r:?}");
    assert!(lamp.luminous_fraction > 0.0 && lamp.luminous_fraction < 0.01);

    let heater =
        compile_blackbox(&Blueprint::FuseHeater.build(&reg).expect("bp"), &reg).expect("compile");
    let element = heater_element(&reg).expect("heater material");
    let hot = heater.hot_spot_node.expect("hot spot");
    assert_ne!(
        heater.nodes[hot].material, element,
        "the neck, not the heater, is the bottleneck"
    );
    assert_eq!(heater.fuse_node, Some(hot), "the neck is what melts");
    // It holds (hot) at 12 V and blows at 24 V on the bench.
    let heater = Arc::new(heater);
    for (emf_v, blows) in [(12.0, false), (24.0, true)] {
        let mut node = BlackBoxNode::new(Arc::clone(&heater), AMBIENT_K);
        let supply = BenchSupply {
            emf_v,
            source_resistance_ohm: DEFAULT_SOURCE_RESISTANCE_OHM,
        };
        let mut max_k = 0.0_f64;
        for _ in 0..60 * 120 {
            max_k = max_k.max(node.step_bench(supply, 1.0 / 60.0).eval.max_temp_k);
        }
        assert_eq!(
            node.state().blown,
            blows,
            "{emf_v} V: fuse {:?} A",
            heater.fuse_current_a
        );
        assert!(
            max_k > 800.0,
            "{emf_v} V heats the element to a glow: {max_k} K"
        );
        if blows {
            assert_eq!(node.state().failed_node, Some(hot));
        }
    }
}

#[test]
fn mesh_is_watertight_and_greedy() {
    let reg = registry();
    let cu = best_conductor(&reg).expect("conductor");
    let mut g = MicroGrid::new(CELL_M as f32).expect("grid");
    g.set((5, 5, 5), Some(cu)).expect("set");
    let m = bake_micro_mesh(&g, &reg);
    assert_eq!(m.triangle_count(), 12);
    assert_eq!(m.bounds_m, [CELL_M as f32; 3]);
    // A bar merges into one quad per side.
    g.fill_box((0, 0, 0), (32, 2, 3), Some(cu));
    g.set((5, 5, 5), None).expect("erase");
    let m = bake_micro_mesh(&g, &reg);
    assert_eq!(m.triangle_count(), 12);
    // Every normal points away from the face's triangle centroid side (outward winding).
    for tri in m.indices.chunks(3) {
        let p = |i: u32| m.vertices[i as usize].position_m;
        let (a, b, c) = (p(tri[0]), p(tri[1]), p(tri[2]));
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let want = m.vertices[tri[0] as usize].normal;
        assert!(n[0] * want[0] + n[1] * want[1] + n[2] * want[2] > 0.0);
    }
    for bp in Blueprint::CIRCUITS {
        let m = bake_micro_mesh(&bp.build(&reg).expect("bp"), &reg);
        assert!(
            m.triangle_count() > 0 && m.triangle_count() < 2000,
            "{bp:?}"
        );
    }
}

/// `cargo test --release -p cw_sim_industry --test micro bench_compile_full_block -- --ignored
/// --nocapture`: a solid 32^3 conductor block with ports on two opposite faces.
#[test]
#[ignore = "benchmark"]
fn bench_compile_full_block() {
    let reg = registry();
    let cu = best_conductor(&reg).expect("conductor");
    let mut g = MicroGrid::new(CELL_M as f32).expect("grid");
    g.fill_box((0, 0, 0), (32, 32, 32), Some(cu));
    end_ports(&mut g, 0, 31);
    let mut times = Vec::new();
    let mut last = None;
    for _ in 0..5 {
        let t = std::time::Instant::now();
        last = Some(compile_blackbox(&g, &reg).expect("compile"));
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(f64::total_cmp);
    let bb = last.expect("compiled");
    let rho = resistivity(&reg, cu);
    let expected = rho * 31.0 * CELL_M / (32.0 * CELL_M).powi(2);
    println!(
        "full 32^3 block: median {:.2} ms (min {:.2}), {:?}, R = {:e} vs {:e}",
        times[2],
        times[0],
        bb.stats,
        bb.port_to_port_resistance_ohm(0, 1),
        expected
    );
    for bp in Blueprint::CIRCUITS {
        let g = bp.build(&reg).expect("bp");
        let t = std::time::Instant::now();
        let bb = compile_blackbox(&g, &reg).expect("compile");
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let mut node = BlackBoxNode::new(Arc::new(bb.clone()), AMBIENT_K);
        let t = std::time::Instant::now();
        for _ in 0..1000 {
            node.step(&[1.0, 0.0], 1.0 / 60.0);
        }
        let tick_us = t.elapsed().as_secs_f64() * 1e3;
        println!(
            "{bp:?}: compile {ms:.2} ms, {} nodes, R = {:.4e} ohm, fuse {:?} A, hot {:.1} W, lum {:.4}, mass {:.3} g, tick {tick_us:.2} us",
            bb.nodes.len(),
            bb.port_to_port_resistance_ohm(0, 1),
            bb.fuse_current_a,
            bb.bottleneck_max_power_w,
            bb.luminous_fraction,
            bb.total_mass_kg * 1e3,
        );
    }
}
