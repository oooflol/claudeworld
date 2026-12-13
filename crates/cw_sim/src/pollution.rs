//! The pollution port (M8 task A): what industry puts into the air of a cell and the plants feel,
//! without the two crates depending on each other.
//!
//! Direction: industry to plants. The machines post a [`PollutionDeposit`] (soot that settled on
//! a cell, in exact micrograms); the plants take the deposits at their next tick and add them to
//! the pollution burden of the cell, which washes out over game days and stresses what grows
//! there (see `cw_sim_plants`). Deposits are merged per cell in a sorted map, so the order in
//! which machines post them, or the thread they post from, never changes the outcome. The
//! pollution is a stress, not a nutrient: it does not enter the C, N, P, K ledger of the plants,
//! so nothing is created in it or lost from it.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

/// A hydro cell `(x, z)` in absolute cell coordinates (the same cells as the forage port).
pub type PollutionCell = (i32, i32);

/// Soot that settled on one cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PollutionDeposit {
    /// The cell.
    pub cell: PollutionCell,
    /// Soot (or any particulate or toxic deposition, counted as soot mass), in micrograms.
    pub soot_ug: u64,
}

/// Shared mailbox from the machines to the plants. Cheap to clone.
#[derive(Clone, Default)]
pub struct PollutionPort {
    inner: Arc<Mutex<BTreeMap<PollutionCell, u64>>>,
}

impl PollutionPort {
    /// A new, empty port.
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> MutexGuard<'_, BTreeMap<PollutionCell, u64>> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Industry side: posts a deposit. Deposits on the same cell add up (saturating at
    /// `u64::MAX`, which no real burden reaches: 1.8e13 kg).
    pub fn post(&self, deposit: PollutionDeposit) {
        if deposit.soot_ug == 0 {
            return;
        }
        let mut s = self.lock();
        let e = s.entry(deposit.cell).or_default();
        *e = e.saturating_add(deposit.soot_ug);
    }

    /// Plant side: takes the deposits posted since the last call, sorted by cell.
    pub fn take_deposits(&self) -> Vec<PollutionDeposit> {
        std::mem::take(&mut *self.lock())
            .into_iter()
            .map(|(cell, soot_ug)| PollutionDeposit { cell, soot_ug })
            .collect()
    }

    /// Soot posted and not yet taken, in micrograms (for tests and the debug overlay).
    pub fn pending_ug(&self) -> u128 {
        self.lock().values().map(|&v| u128::from(v)).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deposits_merge_per_cell_and_come_out_sorted() {
        let p = PollutionPort::new();
        let d = |x, z, ug| PollutionDeposit {
            cell: (x, z),
            soot_ug: ug,
        };
        p.post(d(2, 0, 5));
        p.post(d(-1, 9, 7));
        p.post(d(2, 0, 3));
        p.post(d(0, 0, 0));
        assert_eq!(p.pending_ug(), 15);
        assert_eq!(p.take_deposits(), vec![d(-1, 9, 7), d(2, 0, 8)]);
        assert!(p.take_deposits().is_empty());
        assert_eq!(p.pending_ug(), 0);
    }

    #[test]
    fn a_clone_shares_the_mailbox_and_saturation_does_not_wrap() {
        let p = PollutionPort::new();
        let q = p.clone();
        q.post(PollutionDeposit {
            cell: (0, 0),
            soot_ug: u64::MAX,
        });
        p.post(PollutionDeposit {
            cell: (0, 0),
            soot_ug: 10,
        });
        assert_eq!(p.take_deposits()[0].soot_ug, u64::MAX);
    }
}
