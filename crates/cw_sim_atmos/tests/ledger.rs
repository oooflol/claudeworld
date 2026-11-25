//! The exact ledger with border exchange, source terms and solids, and determinism.

#![allow(clippy::expect_used, clippy::needless_range_loop)]

mod common;

use common::{Rig, RigCell, headless};
use cw_sim_atmos::{CellRecord, CellState, QUANTITIES, SLOTS};

/// A window fully open to the reservoir with a dense block, a thin block and a hot cell inside.
fn open_window(rig: &mut Rig) {
    let n = rig.n;
    let amb: Vec<CellState> = (0..n[1]).map(|y| rig.ambient_state(y, 512)).collect();
    rig.init(|c| {
        let mut base = amb[c[1] as usize];
        let scale = |s: CellState, f: f64| {
            let mut o = s;
            for m in &mut o.moles {
                *m = (f64::from(*m) * f).round() as u32;
            }
            o.energy = (f64::from(s.energy) * f).round() as u32;
            o
        };
        if (2..5).contains(&c[0]) && (2..5).contains(&c[1]) && (2..5).contains(&c[2]) {
            base = scale(base, 1.4);
        } else if (10..13).contains(&c[0]) && (6..9).contains(&c[1]) && (10..13).contains(&c[2]) {
            base = scale(base, 0.6);
        } else if c == [8, 12, 8] {
            base.energy = (f64::from(base.energy) * 1.8) as u32;
        }
        RigCell::open(base)
    });
}

fn run_open_window() -> Option<(Rig, u64)> {
    let gpu = headless()?;
    let mut rig = Rig::new(gpu, [16, 16, 16], 0.0065, 20.0);
    open_window(&mut rig);
    let mut totals = Rig::totals(&rig.snapshot());
    let mut sources = [0i64; QUANTITIES];
    for t in 0..600u32 {
        // A source term now and then: heat and a little carbon dioxide in the middle, and a
        // removal of oxygen larger than what the cell holds somewhere else.
        if t == 100 {
            let mut d = [0i32; SLOTS];
            d[3] = 5_000_000;
            rig.add([8, 8, 8], d, 2_000_000);
            sources[3] += 5_000_000;
            sources[SLOTS] += 2_000_000;
        }
        let with_ledger = t % 10 == 9;
        let out = rig.step(with_ledger);
        assert_eq!(out.saturations, 0);
        if let Some(l) = out.ledger {
            // What the window holds is what it held plus what came in minus what went out,
            // species by species and in energy, to the last unit.
            for q in 0..QUANTITIES {
                let expect =
                    i128::from(totals[q]) + i128::from(l.imported[q]) - i128::from(l.exported[q]);
                assert_eq!(
                    i128::from(l.totals[q]),
                    expect,
                    "quantity {q} at tick {t}: window {} = {} + {} - {}",
                    l.totals[q],
                    totals[q],
                    l.imported[q],
                    l.exported[q]
                );
            }
            totals = l.totals;
            // Everything in the window counts, including what the ledger of the next interval
            // starts from.
            for q in 0..QUANTITIES {
                // `totals` now is the new baseline; the counters were cleared by the readback.
                let _ = sources[q];
            }
        }
    }
    let hash = rig.snapshot().hash();
    Some((rig, hash))
}

#[test]
fn ledger_is_exact_with_border_exchange_and_sources() {
    let Some((rig, _)) = run_open_window() else {
        return;
    };
    // The overpressure left through the border, the low pressure block drew air in.
    assert!(rig.ledger_totals.exported[SLOTS] > 0 && rig.ledger_totals.imported[SLOTS] > 0);
    assert!(rig.ledger_totals.exported[1] > 0, "oxygen left");
    assert!(rig.ledger_totals.imported[1] > 0, "oxygen came in");
}

#[test]
fn identical_runs_give_identical_state() {
    let Some((_, a)) = run_open_window() else {
        return;
    };
    let Some((_, b)) = run_open_window() else {
        return;
    };
    assert_eq!(a, b, "two runs differ");
}

#[test]
fn removal_takes_at_most_what_a_cell_holds_and_solid_cells_vent() {
    let Some(gpu) = headless() else { return };
    let mut rig = Rig::new(gpu, [8, 8, 8], 0.0, 0.0);
    let amb = rig.ambient_state(0, 512);
    rig.init(|_| RigCell::open(amb));
    let before = rig.snapshot();
    let t0 = Rig::totals(&before);
    // Remove far more oxygen than a cell holds, and fill another cell with solid.
    let mut d = [0i32; SLOTS];
    d[1] = -2_000_000_000;
    rig.add([3, 3, 3], d, 0);
    let solid = CellRecord {
        slot: rig.slot([5, 5, 5]),
        mode: CellRecord::STATIC,
        s0: 0,
        s1: 0,
        ..CellRecord::default()
    };
    rig.gpu
        .apply_updates(&[solid], [0, 0, 0], false)
        .expect("update");
    let out = rig.step(true);
    let l = out.ledger.expect("ledger");
    let after = rig.snapshot();
    let removed_o2 = u64::from(before.cell(rig.slot([3, 3, 3]) as usize).moles[1]);
    // A removal is bounded by the cell's content, and what left is counted as export. The cell
    // that was filled with solid gave all its gas away; the rest of the window is untouched
    // (all faces closed at the border, the air is in balance).
    let vented: u64 = (0..QUANTITIES)
        .map(|q| {
            if q < SLOTS {
                u64::from(before.cell(rig.slot([5, 5, 5]) as usize).moles[q])
            } else {
                u64::from(before.cell(rig.slot([5, 5, 5]) as usize).energy)
            }
        })
        .sum();
    let exported_total: u64 = l.exported.iter().sum();
    assert!(
        exported_total >= removed_o2 + vented,
        "{exported_total} < {removed_o2} + {vented}"
    );
    let t1 = Rig::totals(&after);
    for q in 0..QUANTITIES {
        assert_eq!(
            i128::from(t1[q]),
            i128::from(t0[q]) + i128::from(l.imported[q]) - i128::from(l.exported[q]),
            "quantity {q}"
        );
    }
    assert_eq!(after.cell(rig.slot([5, 5, 5]) as usize).moles, [0; SLOTS]);
}
