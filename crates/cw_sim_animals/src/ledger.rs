//! The exact element books of the animals, in integer micrograms of C, N, P and K.
//!
//! `spawned + foraged_in == living + deposited_out + respired_out + harvested_out`, per element,
//! at every tick. Predation and births move elements between animals and need no entry.

use cw_sim::FORAGE_ELEMENTS;
use serde::{Deserialize, Serialize};

/// Number of tracked elements (C, N, P, K).
pub const ELEMENTS: usize = FORAGE_ELEMENTS;
/// Index of carbon.
pub const C: usize = 0;
/// Index of nitrogen.
pub const N: usize = 1;

/// Sources and sinks of the animals' elements, micrograms (C, N, P, K).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnimalLedger {
    /// Animals that appeared from outside the books (initial scenes, the Lab).
    pub spawned_ug: [u128; ELEMENTS],
    /// Living plant tissue received through the forage port.
    pub foraged_in_ug: [u128; ELEMENTS],
    /// Given to the soil through the forage port: manure, carcasses, bones.
    pub deposited_out_ug: [u128; ELEMENTS],
    /// Carbon breathed out (only index 0 is ever non-zero).
    pub respired_out_ug: [u128; ELEMENTS],
    /// Taken out of the world by the player (harvested carcasses, culls).
    pub harvested_out_ug: [u128; ELEMENTS],
    /// The part of `deposited_out_ug` posted during the latest tick: the plants book it as
    /// `organic_in` one tick later (when registered before the animals).
    pub deposit_in_transit_ug: [u128; ELEMENTS],
}

impl AnimalLedger {
    /// What the living animals must hold, per element.
    pub fn expected_living(&self, e: usize) -> i128 {
        (self.spawned_ug[e] + self.foraged_in_ug[e]) as i128
            - (self.deposited_out_ug[e] + self.respired_out_ug[e] + self.harvested_out_ug[e])
                as i128
    }

    /// Compares the books with the stock of the living animals; returns the violations.
    pub fn check(&self, living_ug: &[u128; ELEMENTS]) -> Vec<String> {
        (0..ELEMENTS)
            .filter(|&e| self.expected_living(e) != living_ug[e] as i128)
            .map(|e| {
                format!(
                    "animal ledger element {e}: books say {} ug, animals hold {} ug",
                    self.expected_living(e),
                    living_ug[e]
                )
            })
            .collect()
    }
}

/// Counters of what happened (informational, not part of the identity).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AnimalStats {
    /// Births.
    pub births: u64,
    /// Animals eaten by predators.
    pub kills: u64,
    /// Deaths from hunger.
    pub starved: u64,
    /// Deaths from thirst.
    pub dehydrated: u64,
    /// Deaths from old age.
    pub aged: u64,
    /// Animals removed by the Lab or the player.
    pub culled: u64,
    /// Plant biomass eaten, mg.
    pub grazed_mg: u64,
    /// Water drunk, litres (not booked anywhere: the hydro offers no port for it yet).
    pub drunk_l: f64,
}

/// What an animal does with what it ate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Absorbed {
    /// Goes into the body.
    pub retained: [u64; ELEMENTS],
    /// Goes to the soil: the undigested part and the surplus of N, P and K.
    pub deposit: [u64; ELEMENTS],
    /// Surplus carbon, breathed out.
    pub respired_c: u64,
}

/// Splits `intake` into what the body keeps and what leaves it. `assim_ppm` of each element is
/// digested; of that the body takes at most `room` (its stock up to the full-grown stock), the
/// surplus carbon is respired and the other surplus excreted. Nothing is lost:
/// `intake == retained + deposit + respired_c` per element.
pub fn split_intake(intake: [u64; ELEMENTS], assim_ppm: u64, room: [u64; ELEMENTS]) -> Absorbed {
    let mut out = Absorbed::default();
    for e in 0..ELEMENTS {
        let digested = (u128::from(intake[e]) * u128::from(assim_ppm) / 1_000_000) as u64;
        let kept = digested.min(room[e]);
        let surplus = digested - kept;
        out.retained[e] = kept;
        out.deposit[e] = intake[e] - digested;
        if e == C {
            out.respired_c = surplus;
        } else {
            out.deposit[e] += surplus;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_intake_loses_nothing() {
        for (intake, ppm, room) in [
            ([1000, 50, 7, 3], 600_000, [10_000, 10_000, 10_000, 10_000]),
            ([1000, 50, 7, 3], 600_000, [100, 0, 3, 1]),
            ([999_999_999, 1, 0, 12345], 999_999, [5, 5, 5, 5]),
        ] {
            let a = split_intake(intake, ppm, room);
            for e in 0..ELEMENTS {
                let c = if e == C { a.respired_c } else { 0 };
                assert_eq!(a.retained[e] + a.deposit[e] + c, intake[e]);
                assert!(a.retained[e] <= room[e]);
            }
        }
    }

    #[test]
    fn ledger_flags_drift() {
        let mut l = AnimalLedger::default();
        l.spawned_ug[1] = 100;
        assert!(l.check(&[0, 100, 0, 0]).is_empty());
        assert_eq!(l.check(&[0, 99, 0, 0]).len(), 1);
    }
}
