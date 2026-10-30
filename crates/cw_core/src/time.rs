//! Simulation time.

use crate::consts::TICK_RATE_HZ;
use serde::{Deserialize, Serialize};

/// Duration of one simulation tick in seconds.
pub const TICK_DT_S: f64 = 1.0 / TICK_RATE_HZ as f64;

/// Index of a simulation tick since world creation.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct SimTick(pub u64);

impl SimTick {
    /// The following tick.
    pub fn next(self) -> Self {
        Self(self.0 + 1)
    }

    /// Simulated seconds elapsed at the start of this tick.
    pub fn seconds(self) -> f64 {
        self.0 as f64 * TICK_DT_S
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tick_time() {
        assert_eq!(TICK_DT_S, 0.05);
        assert_eq!(SimTick(40).seconds(), 2.0);
        assert_eq!(SimTick(1).next(), SimTick(2));
    }
}
