//! Changing the gas volume of a cell (water rises, a voxel is dug).

#![allow(clippy::expect_used)]

mod common;

use common::{Rig, RigCell, headless};
use cw_sim_atmos::{CellRecord, QUANTITIES, SLOTS};

/// A cell with an open face keeps its density when its gas volume changes (the displaced gas goes
/// to the surroundings, counted as export); a sealed cell keeps its moles and changes pressure.
#[test]
fn volume_changes_keep_density_in_open_cells_and_moles_in_sealed_ones() {
    let Some(gpu) = headless() else { return };
    let mut rig = Rig::new(gpu, [8, 8, 8], 0.0, 0.0);
    let amb = rig.ambient_state(0, 512);
    rig.init(|_| RigCell::open(amb));
    let before = rig.snapshot();
    let half = |plus: u32| CellRecord {
        mode: CellRecord::STATIC,
        s0: 256,
        s1: plus,
        ..CellRecord::default()
    };
    let open = CellRecord {
        slot: rig.slot([3, 3, 3]),
        ..half(0x40_40_40)
    };
    let sealed = CellRecord {
        slot: rig.slot([5, 5, 5]),
        ..half(0)
    };
    rig.gpu
        .apply_updates(&[open, sealed], [0, 0, 0], false)
        .expect("update");
    let after = rig.snapshot();
    let open_before = before.cell(rig.slot([3, 3, 3]) as usize);
    let open_after = after.cell(rig.slot([3, 3, 3]) as usize);
    for i in 0..SLOTS {
        let want = (f64::from(open_before.moles[i]) / 2.0).round();
        assert!(
            (f64::from(open_after.moles[i]) - want).abs() <= 1.0,
            "species {i}"
        );
    }
    assert_eq!(
        after.cell(rig.slot([5, 5, 5]) as usize).moles,
        before.cell(rig.slot([5, 5, 5]) as usize).moles
    );
    let out = rig.step(true);
    let l = out.ledger.expect("ledger");
    let t0 = Rig::totals(&before);
    let t1 = Rig::totals(&rig.snapshot());
    for q in 0..QUANTITIES {
        assert_eq!(
            i128::from(t1[q]),
            i128::from(t0[q]) + i128::from(l.imported[q]) - i128::from(l.exported[q]),
            "quantity {q}"
        );
    }
    assert!(l.exported[SLOTS] > 0);
}
