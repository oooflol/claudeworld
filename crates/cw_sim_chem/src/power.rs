//! Power networks: producers (turbines, from the pressure drop of the gas through them) and
//! consumers (electrolysers, crushers) joined by undirected links.
//!
//! The links split the machines into connected networks (union-find, rebuilt when a link is
//! added). Each step a network offers the shaft power its turbines produced this step. External
//! taps (loads outside the factory, set with `Factory::set_power_tap_w` on any machine of the
//! network) are served first, in id order: they are small auxiliary loads. Then the
//! consumers, in id order, take what they ask for (the power their runnable reactions need, at
//! most the machine's `max_power_in_w`) until it is used up. The energy handed out never exceeds
//! the energy generated; a consumer in turn can only use the energy it was handed (see the rate
//! limit in [`crate::reaction_engine`]).

use crate::ledger::Books;
use crate::machine::{ChemTables, Machine};
use cw_data::MachineRole;

/// The power links and the networks they form.
#[derive(Clone, Debug, Default)]
pub struct PowerGrid {
    links: Vec<(usize, usize)>,
    /// Network of each machine index (valid when `built_for == machines.len()`).
    network: Vec<usize>,
    built_for: usize,
    dirty: bool,
    /// Scratch: power left per network, in W.
    remaining_w: Vec<f64>,
}

impl PowerGrid {
    /// The links, as machine indices (low, high).
    pub fn links(&self) -> &[(usize, usize)] {
        &self.links
    }

    pub(crate) fn connect(&mut self, lo: usize, hi: usize) {
        let at = self.links.partition_point(|l| *l <= (lo, hi));
        self.links.insert(at, (lo, hi));
        self.dirty = true;
    }

    /// Takes a link out; returns whether it was there.
    pub(crate) fn disconnect(&mut self, lo: usize, hi: usize) -> bool {
        let before = self.links.len();
        self.links.retain(|l| *l != (lo, hi));
        self.dirty = true;
        self.links.len() != before
    }

    /// Drops the links of machine `i` and renumbers those after it.
    pub(crate) fn remove_machine(&mut self, i: usize) {
        self.links.retain(|l| l.0 != i && l.1 != i);
        for l in &mut self.links {
            l.0 -= usize::from(l.0 > i);
            l.1 -= usize::from(l.1 > i);
        }
        self.dirty = true;
    }

    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }

    /// Recomputes the network of every machine (the smallest index of its component).
    fn rebuild(&mut self, n: usize) {
        let mut parent: Vec<usize> = (0..n).collect();
        for &(a, b) in &self.links {
            let (ra, rb) = (Self::find(&mut parent, a), Self::find(&mut parent, b));
            let (lo, hi) = (ra.min(rb), ra.max(rb));
            parent[hi] = lo;
        }
        self.network = (0..n).map(|i| Self::find(&mut parent, i)).collect();
        self.built_for = n;
        self.dirty = false;
    }

    /// Sets `power_out_w` of the producers from this step's shaft work and shares it among the
    /// consumers of each network, setting their `power_in_w`.
    pub(crate) fn allocate(
        &mut self,
        t: &ChemTables,
        machines: &mut [Machine],
        books: &mut Books,
        dt_s: f64,
    ) {
        let n = machines.len();
        if self.dirty || self.built_for != n {
            self.rebuild(n);
        }
        self.remaining_w.clear();
        self.remaining_w.resize(n, 0.0);
        for (i, m) in machines.iter_mut().enumerate() {
            m.power_in_w = 0.0;
            m.power_exported_w = 0.0;
            if m.shaft_j > 0.0 {
                m.power_out_w = m.shaft_j / dt_s;
                books.energy.shaft_generated_j += m.shaft_j;
                self.remaining_w[self.network[i]] += m.power_out_w;
            }
        }
        for (i, m) in machines.iter_mut().enumerate() {
            if m.power_tap_w <= 0.0 {
                continue;
            }
            let left = &mut self.remaining_w[self.network[i]];
            let given = m.power_tap_w.min(*left);
            if given > 0.0 {
                *left -= given;
                m.power_exported_w = given;
                m.exported_j += given * dt_s;
                books.energy.power_exported_j += given * dt_s;
            }
        }
        for (i, m) in machines.iter_mut().enumerate() {
            if m.ruptured || m.power_demand_w <= 0.0 {
                continue;
            }
            if !matches!(
                t.def(m).role,
                MachineRole::Electrolyzer | MachineRole::Crusher
            ) {
                continue;
            }
            let left = &mut self.remaining_w[self.network[i]];
            let given = m.power_demand_w.min(*left);
            if given > 0.0 {
                *left -= given;
                m.power_in_w = given;
                books.energy.power_allocated_j += given * dt_s;
            }
        }
    }
}
