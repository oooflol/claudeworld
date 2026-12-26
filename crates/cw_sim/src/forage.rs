//! The forage port (M7b task A): what the plants and the animals exchange without depending on
//! each other.
//!
//! Directions:
//! - plants to animals: a [`ForageMap`], the edible living biomass per hydro cell, published
//!   periodically by the plants (a snapshot: it can be stale by one period);
//! - animals to plants: [`ForagePort::request_graze`] (take up to so many milligrams of living
//!   biomass from a cell) and [`ForagePort::deposit_organic`] (put manure or a carcass into the
//!   soil organic pool of a cell, as exact micrograms of C, N, P and K);
//! - plants to animals again: the [`GrazeResult`] of each cell with the exact elements that left
//!   the living plants, which the animals then own and must account for.
//!
//! Requests and deposits are merged per cell in sorted maps, so the order in which animals post
//! them (or the thread they post from) never changes what the plants do. Nothing is created or
//! destroyed here: what is taken from the plants arrives in a result, what is deposited arrives
//! in the soil.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

/// A hydro cell `(x, z)` in absolute cell coordinates.
pub type ForageCell = (i32, i32);

/// Number of tracked elements (C, N, P, K).
pub const FORAGE_ELEMENTS: usize = 4;

/// Edible living biomass per cell, as of the last publication.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ForageMap {
    /// Increases with every new map.
    pub version: u64,
    /// Edible biomass in milligrams of the cells that have any, sorted by cell.
    pub edible_mg: BTreeMap<ForageCell, u64>,
}

impl ForageMap {
    /// Edible biomass of `cell` in milligrams (0 where there is none).
    pub fn edible_mg_at(&self, cell: ForageCell) -> u64 {
        self.edible_mg.get(&cell).copied().unwrap_or(0)
    }

    /// The cells with edible biomass inside the square of `radius_cells` around `centre`, with
    /// their biomass, sorted by cell.
    pub fn edible_near(
        &self,
        centre: ForageCell,
        radius_cells: i32,
    ) -> impl Iterator<Item = (ForageCell, u64)> + '_ {
        let lo = (centre.0 - radius_cells, centre.1 - radius_cells);
        let hi = (centre.0 + radius_cells, centre.1 + radius_cells);
        self.edible_mg
            .range((lo.0, i32::MIN)..=(hi.0, i32::MAX))
            .filter(move |((_, z), _)| *z >= lo.1 && *z <= hi.1)
            .map(|(&c, &mg)| (c, mg))
    }
}

/// What the plants gave up in one cell: the living biomass and its exact elements.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GrazeResult {
    /// The cell.
    pub cell: ForageCell,
    /// Living dry biomass taken, milligrams.
    pub biomass_mg: u64,
    /// Carbon, nitrogen, phosphorus and potassium in it, micrograms.
    pub elements_ug: [u64; FORAGE_ELEMENTS],
}

/// A request to graze one cell (the requests of a cell are summed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrazeRequest {
    /// The cell.
    pub cell: ForageCell,
    /// Most the animals want from it, milligrams.
    pub max_mg: u64,
}

#[derive(Default)]
struct PortState {
    map: Arc<ForageMap>,
    graze: BTreeMap<ForageCell, u64>,
    deposits: BTreeMap<ForageCell, [u64; FORAGE_ELEMENTS]>,
    results: BTreeMap<ForageCell, GrazeResult>,
}

/// Shared mailbox between the plants and the animals. Cheap to clone.
#[derive(Clone, Default)]
pub struct ForagePort {
    inner: Arc<Mutex<PortState>>,
}

impl ForagePort {
    /// A new, empty port.
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> MutexGuard<'_, PortState> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    // ---- animal side ------------------------------------------------------------------------

    /// Animal side: the latest edible map (a cheap shared copy).
    pub fn map(&self) -> Arc<ForageMap> {
        Arc::clone(&self.lock().map)
    }

    /// Animal side: asks for up to `max_mg` milligrams of living biomass of `cell`. The plants
    /// answer with a [`GrazeResult`] at their next tick; requests for the same cell add up.
    pub fn request_graze(&self, cell: ForageCell, max_mg: u64) {
        if max_mg == 0 {
            return;
        }
        let mut s = self.lock();
        let e = s.graze.entry(cell).or_default();
        *e = e.saturating_add(max_mg);
    }

    /// Animal side: puts organic matter (manure, a carcass) into the soil of `cell`: exact
    /// micrograms of C, N, P and K. Deposits on the same cell add up.
    pub fn deposit_organic(&self, cell: ForageCell, elements_ug: [u64; FORAGE_ELEMENTS]) {
        if elements_ug == [0; FORAGE_ELEMENTS] {
            return;
        }
        let mut s = self.lock();
        let e = s.deposits.entry(cell).or_default();
        for (a, b) in e.iter_mut().zip(elements_ug) {
            *a += b;
        }
    }

    /// Animal side: the deposits the plants have not taken yet, sorted by cell (for a save).
    pub fn pending_deposits(&self) -> Vec<(ForageCell, [u64; FORAGE_ELEMENTS])> {
        self.lock()
            .deposits
            .iter()
            .map(|(&c, &ug)| (c, ug))
            .collect()
    }

    /// Animal side: takes the graze results since the last call, sorted by cell. What a result
    /// holds left the living plants for good: the caller owns those elements now.
    pub fn take_graze_results(&self) -> Vec<GrazeResult> {
        std::mem::take(&mut self.lock().results)
            .into_values()
            .collect()
    }

    // ---- plant side -------------------------------------------------------------------------

    /// Plant side: publishes a new edible map (`edible_mg` per cell with any).
    pub fn publish_map(&self, edible_mg: BTreeMap<ForageCell, u64>) {
        let mut s = self.lock();
        let version = s.map.version + 1;
        s.map = Arc::new(ForageMap { version, edible_mg });
    }

    /// Plant side: takes the graze requests since the last call, sorted by cell.
    pub fn take_graze_requests(&self) -> Vec<GrazeRequest> {
        std::mem::take(&mut self.lock().graze)
            .into_iter()
            .map(|(cell, max_mg)| GrazeRequest { cell, max_mg })
            .collect()
    }

    /// Plant side: takes the organic deposits since the last call, sorted by cell.
    pub fn take_deposits(&self) -> Vec<(ForageCell, [u64; FORAGE_ELEMENTS])> {
        std::mem::take(&mut self.lock().deposits)
            .into_iter()
            .collect()
    }

    /// Plant side: posts what was grazed (merged per cell).
    pub fn post_graze_results(&self, results: impl IntoIterator<Item = GrazeResult>) {
        let mut s = self.lock();
        for r in results {
            let e = s.results.entry(r.cell).or_insert(GrazeResult {
                cell: r.cell,
                ..GrazeResult::default()
            });
            e.biomass_mg += r.biomass_mg;
            for (a, b) in e.elements_ug.iter_mut().zip(r.elements_ug) {
                *a += b;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_and_deposits_merge_per_cell_and_come_out_sorted() {
        let p = ForagePort::new();
        p.request_graze((2, 0), 5);
        p.request_graze((1, 9), 7);
        p.request_graze((2, 0), 3);
        p.request_graze((0, 0), 0);
        let r = p.take_graze_requests();
        assert_eq!(
            r,
            vec![
                GrazeRequest {
                    cell: (1, 9),
                    max_mg: 7
                },
                GrazeRequest {
                    cell: (2, 0),
                    max_mg: 8
                },
            ]
        );
        assert!(p.take_graze_requests().is_empty());
        p.deposit_organic((3, 3), [1, 2, 3, 4]);
        p.deposit_organic((3, 3), [1, 0, 0, 0]);
        p.deposit_organic((0, 1), [0; 4]);
        assert_eq!(p.pending_deposits(), vec![((3, 3), [2, 2, 3, 4])]);
        assert_eq!(p.take_deposits(), vec![((3, 3), [2, 2, 3, 4])]);
        assert!(p.pending_deposits().is_empty());
    }

    #[test]
    fn results_merge_and_the_map_is_queryable() {
        let p = ForagePort::new();
        let g = |mg, c| GrazeResult {
            cell: (1, 1),
            biomass_mg: mg,
            elements_ug: [c, 0, 0, 0],
        };
        p.post_graze_results([g(2, 5), g(3, 6)]);
        assert_eq!(p.take_graze_results(), vec![g(5, 11)]);
        assert!(p.take_graze_results().is_empty());
        p.publish_map(BTreeMap::from([((0, 0), 10), ((5, 5), 20), ((9, 1), 30)]));
        let m = p.map();
        assert_eq!(m.version, 1);
        assert_eq!(m.edible_mg_at((5, 5)), 20);
        assert_eq!(m.edible_mg_at((6, 5)), 0);
        let near: Vec<_> = m.edible_near((4, 4), 2).collect();
        assert_eq!(near, vec![((5, 5), 20)]);
    }
}
