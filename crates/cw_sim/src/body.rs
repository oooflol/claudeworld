//! The air port of the player's body (M6 task C): a narrow mailbox between the player (in
//! `cw_game`) and the atmosphere (`cw_sim_atmos`), the way [`crate::coupling`] is for water.
//!
//! The player says where its head is ([`AirPort::set_head`]) and what its lungs and skin want of
//! the air ([`AirPort::post`]); the atmosphere reads back the head's cell with the probe
//! mechanism it already has for fire (no new readback), publishes its state
//! ([`AirPort::view`]) and applies the request **exactly, in integers, in the same tick it read
//! the cell**, so what a take may remove is the state the update lands on. It reports what it
//! did in an [`AirOutcome`] and books the movement in its ledger like any source term.
//!
//! - **Takes** (the oxygen breathed in) are limited to what the cell holds and carry their
//!   sensible energy (`cv T` per mole) out of the cell; the outcome says how much was taken and
//!   how much energy went with it. Nothing is invented: the player credits its store with the
//!   applied amount.
//! - **Gives** (carbon dioxide, vapour) and the **energy** (heat of the body, the heat of the
//!   gases exchanged) are added in full or, when the cell cannot take them this tick (outside
//!   the window, no gas, being rewritten by something else), not at all; the outcome says which,
//!   and the player keeps what was not delivered.
//!
//! Latency: a request posted after the player's tick N is applied by the atmosphere's tick
//! N + 1 to the cell its probe read in that tick, which is the cell of the head position of tick
//! N - 1 (one tick of walking, 7 cm, behind), and its outcome is there for the player's tick
//! N + 1.

use cw_data::MAX_GAS_SPECIES;
use std::sync::{Arc, Mutex, MutexGuard};

/// Species slots of a cell (the atmosphere's 8).
pub const AIR_SLOTS: usize = MAX_GAS_SPECIES;

/// The gas of the cell at the player's head as the atmosphere's probe read it back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AirView {
    /// Atmosphere tick at which the state was read (it is the state after the step of the tick
    /// before).
    pub tick: u64,
    /// Absolute cell coordinates (0.8 m cells).
    pub cell: [i32; 3],
    /// Gas voxels of the cell (its volume is this times 1 L); 0 means no gas to breathe.
    pub gas_voxels: u32,
    /// Amount of each species in umol.
    pub umol: [u32; AIR_SLOTS],
    /// Internal energy of the gas in mJ.
    pub energy_mj: u32,
    /// Temperature of the gas in K.
    pub temperature_k: f32,
}

/// What the body wants of the air in one tick. Species are slots of the gas registry (the
/// player finds them by name).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AirRequest {
    /// Amounts to take from the cell in umol, limited to what it holds.
    pub take_umol: [u32; AIR_SLOTS],
    /// Amounts to add to the cell in umol.
    pub give_umol: [u32; AIR_SLOTS],
    /// Change of the gas energy in mJ: positive heats the cell, negative takes energy out (at
    /// most what the cell holds).
    pub energy_mj: i32,
}

/// What the atmosphere did with a request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AirOutcome {
    /// Atmosphere tick that applied it.
    pub tick: u64,
    /// The cell it was applied to (meaningful when `applied`).
    pub cell: [i32; 3],
    /// The request was applied. When not, nothing happened and all the amounts below are zero.
    pub applied: bool,
    /// Amounts really taken in umol.
    pub taken_umol: [u32; AIR_SLOTS],
    /// Amounts really given in umol.
    pub given_umol: [u32; AIR_SLOTS],
    /// Energy really moved in mJ (the sign of the request; a removal may be smaller). Without
    /// the sensible energy of the takes (below).
    pub energy_mj: i32,
    /// The internal energy that left the cell with the amounts taken, in mJ: each mole taken
    /// carries `cv T` of the cell, so taking oxygen does not warm the rest of the gas. The
    /// player's body gains it.
    pub taken_energy_mj: u32,
}

#[derive(Default)]
struct State {
    head_voxel: Option<[i32; 3]>,
    request: Option<AirRequest>,
    view: Option<AirView>,
    outcome: Option<AirOutcome>,
    connected: bool,
}

/// Shared mailbox between the player and the atmosphere. Cheap to clone.
#[derive(Clone, Default)]
pub struct AirPort {
    inner: Arc<Mutex<State>>,
}

impl AirPort {
    /// A new port with no atmosphere connected.
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    // ---- player side ------------------------------------------------------------------------

    /// Where the head is: the absolute voxel containing it. The atmosphere reads that cell back
    /// from the next tick on. `None` stops the reading (fly mode, dead).
    pub fn set_head(&self, voxel: Option<[i32; 3]>) {
        self.lock().head_voxel = voxel;
    }

    /// Posts the request for the atmosphere's next tick. Returns `false` and posts nothing
    /// while an earlier request has not been taken by the atmosphere (the caller keeps its
    /// books until an outcome says what was delivered, so it never has two in flight).
    pub fn post(&self, request: AirRequest) -> bool {
        let mut s = self.lock();
        if s.request.is_some() {
            return false;
        }
        s.request = Some(request);
        true
    }

    /// The outcome of the last request the atmosphere applied or refused, once.
    pub fn take_outcome(&self) -> Option<AirOutcome> {
        self.lock().outcome.take()
    }

    /// The latest state of the head cell, `None` before the first one.
    pub fn view(&self) -> Option<AirView> {
        self.lock().view
    }

    /// Whether an atmosphere is attached (it answers requests). Without one the player runs on
    /// the standard air of its data and exchanges nothing.
    pub fn connected(&self) -> bool {
        self.lock().connected
    }

    /// Whether a posted request is still waiting for the atmosphere.
    pub fn request_pending(&self) -> bool {
        self.lock().request.is_some()
    }

    // ---- atmosphere side --------------------------------------------------------------------

    /// Atmosphere side: marks the port as served.
    pub fn attach(&self) {
        self.lock().connected = true;
    }

    /// Atmosphere side: the head voxel to probe.
    pub fn head_voxel(&self) -> Option<[i32; 3]> {
        self.lock().head_voxel
    }

    /// Atmosphere side: publishes the state of the head cell, or `None` when it is outside the
    /// window or not read.
    pub fn publish_view(&self, view: Option<AirView>) {
        self.lock().view = view;
    }

    /// Atmosphere side: takes the posted request.
    pub fn take_request(&self) -> Option<AirRequest> {
        self.lock().request.take()
    }

    /// Atmosphere side: publishes what was done with the request.
    pub fn publish_outcome(&self, outcome: AirOutcome) {
        self.lock().outcome = Some(outcome);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_is_taken_once_and_its_outcome_once() {
        let port = AirPort::new();
        assert!(!port.connected());
        port.attach();
        assert!(port.connected());
        let r = AirRequest {
            energy_mj: 5,
            ..AirRequest::default()
        };
        assert!(port.post(r));
        assert!(
            !port.post(r),
            "a second post waits for the first to be taken"
        );
        assert!(port.request_pending());
        assert_eq!(port.take_request(), Some(r));
        assert_eq!(port.take_request(), None);
        port.publish_outcome(AirOutcome {
            applied: true,
            ..AirOutcome::default()
        });
        assert!(port.take_outcome().is_some());
        assert!(port.take_outcome().is_none());
    }
}
