//! Soil nutrients: exact integer stocks per column and the ledger that closes them.
//!
//! Every stock is an integer number of micrograms of one element. Nothing is created or
//! destroyed except through a named source or sink of the [`NutrientLedger`]:
//!
//! - sources: the initial stock of a column, mineral supply (weathering, deposition), ash put on
//!   the soil, organic matter put on the soil by animals (manure, carcasses), carbon dioxide
//!   taken up by growing plants;
//! - sinks: leaching with the drainage water, carbon dioxide released by decomposition, living
//!   tissue taken out by people (`harvested`) and by grazers (`grazed`);
//! - transfers (no ledger entry): available soil to living plants (growth), plants to organic
//!   litter (death), organic litter to available soil (mineralisation), plant to plant (seeds).
//!
//! At any time, per element: `initial + weathering + ash_in + organic_in + co2_in == available +
//! organic + living + leached + co2_out + harvested + combusted + grazed`.

use cw_data::{CELL_AREA_M2, SoilData};
use serde::{Deserialize, Serialize};

/// Number of tracked elements.
pub const ELEMENTS: usize = 4;
/// Index of carbon in the element arrays.
pub const C: usize = 0;
/// Index of nitrogen.
pub const N: usize = 1;
/// Index of phosphorus.
pub const P: usize = 2;
/// Index of potassium.
pub const K: usize = 3;
/// Symbols of the elements in array order.
pub const SYMBOLS: [&str; ELEMENTS] = ["C", "N", "P", "K"];

/// Micrograms in a gram.
const UG_PER_G: f64 = 1.0e6;

/// Micrograms in `g_m2` grams per m^2 over one cell.
pub fn g_m2_to_ug(g_m2: f32) -> u64 {
    (f64::from(g_m2) * UG_PER_G * CELL_AREA_M2).round() as u64
}

/// Grams per m^2 of `ug` micrograms in one cell.
pub fn ug_to_g_m2(ug: u64) -> f64 {
    ug as f64 / (UG_PER_G * CELL_AREA_M2)
}

/// The nutrient stocks of one column, in micrograms. Index with [`C`], [`N`], [`P`], [`K`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SoilColumn {
    /// Mineral nutrients plants can take up. The carbon entry is always 0.
    pub available_ug: [u64; ELEMENTS],
    /// Litter and soil organic matter.
    pub organic_ug: [u64; ELEMENTS],
}

/// The stocks a new column can be created with (see `PlantLayer::add_column`).
pub type SoilStock = SoilColumn;

impl SoilColumn {
    /// A fresh column with the default stocks of the soil data, booked as initial stock.
    pub fn fresh(data: &SoilData, ledger: &mut NutrientLedger) -> Self {
        let a = data.initial_available_g_m2;
        let o = data.initial_organic_g_m2;
        // The organic array of the data is N, P, K, C; ours is C, N, P, K.
        let stock = Self {
            available_ug: [0, g_m2_to_ug(a[0]), g_m2_to_ug(a[1]), g_m2_to_ug(a[2])],
            organic_ug: [
                g_m2_to_ug(o[3]),
                g_m2_to_ug(o[0]),
                g_m2_to_ug(o[1]),
                g_m2_to_ug(o[2]),
            ],
        };
        stock.book_initial(ledger);
        stock
    }

    /// Books the stocks as initial (for a column created with explicit stocks).
    pub fn book_initial(&self, ledger: &mut NutrientLedger) {
        for e in 0..ELEMENTS {
            ledger.initial[e] += u128::from(self.available_ug[e] + self.organic_ug[e]);
        }
    }

    /// Available nutrient `element` in g per m^2.
    pub fn available_g_m2(&self, element: usize) -> f64 {
        ug_to_g_m2(self.available_ug[element])
    }

    /// Adds the mineral supply of one update (micrograms per element).
    pub fn weather(&mut self, supply_ug: [u64; ELEMENTS], ledger: &mut NutrientLedger) {
        for e in 0..ELEMENTS {
            self.available_ug[e] += supply_ug[e];
            ledger.weathering[e] += u128::from(supply_ug[e]);
        }
    }

    /// Mineralises `fraction` of every organic pool: N, P and K become available, the carbon
    /// leaves as carbon dioxide.
    pub fn mineralise(&mut self, fraction: f64, ledger: &mut NutrientLedger) {
        for e in 0..ELEMENTS {
            let amount = ((self.organic_ug[e] as f64 * fraction) as u64).min(self.organic_ug[e]);
            self.organic_ug[e] -= amount;
            if e == C {
                ledger.co2_out[C] += u128::from(amount);
            } else {
                self.available_ug[e] += amount;
            }
        }
    }

    /// Leaches `fraction[e]` of each available pool with the drainage water.
    pub fn leach(&mut self, fraction: [f64; ELEMENTS], ledger: &mut NutrientLedger) {
        for e in N..ELEMENTS {
            let amount =
                ((self.available_ug[e] as f64 * fraction[e]) as u64).min(self.available_ug[e]);
            self.available_ug[e] -= amount;
            ledger.leached[e] += u128::from(amount);
        }
    }

    /// Puts ash on the soil: its N, P and K become available at once, its carbon (char) joins
    /// the organic pool. Booked as an `ash_in` source.
    pub fn add_ash(&mut self, ash_ug: [u64; ELEMENTS], ledger: &mut NutrientLedger) {
        for e in 0..ELEMENTS {
            if e == C {
                self.organic_ug[C] += ash_ug[C];
            } else {
                self.available_ug[e] += ash_ug[e];
            }
            ledger.ash_in[e] += u128::from(ash_ug[e]);
        }
    }

    /// Puts organic matter (manure, a carcass) into the organic pool: every element, carbon
    /// included, joins the litter. Booked as an `organic_in` source.
    pub fn add_organic(&mut self, organic_ug: [u64; ELEMENTS], ledger: &mut NutrientLedger) {
        for e in 0..ELEMENTS {
            self.organic_ug[e] += organic_ug[e];
            ledger.organic_in[e] += u128::from(organic_ug[e]);
        }
    }
}

/// Per-update rates derived from the soil data and the update interval.
#[derive(Clone, Debug)]
pub struct SoilRates {
    weathering_ug_per_update: [f64; ELEMENTS],
    mineralisation_per_update: f64,
    leaching_per_update: [f64; ELEMENTS],
    q10: f64,
    reference_temperature_k: f64,
    moisture_opt: f64,
    field_capacity: f64,
}

impl SoilRates {
    /// Rates for updates `dt_days` game days apart.
    pub fn new(data: &SoilData, dt_days: f64) -> Self {
        let per_day = |per_year: f32| f64::from(per_year) / f64::from(data.days_per_year) * dt_days;
        let w = data.weathering_g_m2_year;
        let l = data.leaching_per_year;
        Self {
            weathering_ug_per_update: [
                0.0,
                per_day(w[0]) * UG_PER_G * CELL_AREA_M2,
                per_day(w[1]) * UG_PER_G * CELL_AREA_M2,
                per_day(w[2]) * UG_PER_G * CELL_AREA_M2,
            ],
            mineralisation_per_update: per_day(data.mineralisation_per_year),
            leaching_per_update: [0.0, per_day(l[0]), per_day(l[1]), per_day(l[2])],
            q10: f64::from(data.q10),
            reference_temperature_k: f64::from(data.reference_temperature_k),
            moisture_opt: f64::from(data.moisture_opt),
            field_capacity: f64::from(data.field_capacity),
        }
    }

    /// Mineral supply of update number `index` in micrograms: the same for every column, whole
    /// numbers that add up to the exact rate (`floor(rate (n + 1)) - floor(rate n)`).
    pub fn weathering_increment(&self, index: u64) -> [u64; ELEMENTS] {
        let mut out = [0u64; ELEMENTS];
        for (o, rate) in out.iter_mut().zip(self.weathering_ug_per_update) {
            let cum = |n: u64| (rate * n as f64).floor() as u64;
            *o = cum(index + 1) - cum(index);
        }
        out
    }

    /// Share of the organic pools mineralised in one update at temperature `temperature_k` and
    /// soil saturation `saturation`: a Q10 law times a moisture factor that peaks at the
    /// optimum and falls to a tenth when dry or waterlogged.
    pub fn mineralisation_fraction(&self, temperature_k: f64, saturation: f64) -> f64 {
        let t = self
            .q10
            .powf((temperature_k - self.reference_temperature_k) / 10.0);
        // Below freezing the microbes are idle.
        let t = if temperature_k < 273.15 {
            0.0
        } else {
            t.min(8.0)
        };
        let width = self.moisture_opt.max(1.0 - self.moisture_opt).max(1.0e-3);
        let m = (1.0 - ((saturation - self.moisture_opt) / width).powi(2)).max(0.1);
        self.mineralisation_per_update * t * m
    }

    /// Shares of the available pools leached in one update: the yearly rate times how far the
    /// soil is above field capacity (the drainage that carries the nutrients).
    pub fn leach_fractions(&self, saturation: f64) -> [f64; ELEMENTS] {
        let drain = ((saturation - self.field_capacity) / (1.0 - self.field_capacity).max(1.0e-3))
            .clamp(0.0, 1.0);
        self.leaching_per_update.map(|r| r * drain)
    }
}

/// Stocks summed over all columns, in micrograms per element.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Totals {
    /// Available mineral nutrients.
    pub available: [u128; ELEMENTS],
    /// Litter and soil organic matter.
    pub organic: [u128; ELEMENTS],
    /// In living plants.
    pub living: [u128; ELEMENTS],
}

/// The sources and sinks of the nutrients, in micrograms per element (C, N, P, K).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NutrientLedger {
    /// Stocks the columns were created with.
    pub initial: [u128; ELEMENTS],
    /// Mineral supply: weathering of the rock and soil, deposition and fixation.
    pub weathering: [u128; ELEMENTS],
    /// Ash put on the soil (fire).
    pub ash_in: [u128; ELEMENTS],
    /// Organic matter put on the soil by animals (manure, carcasses); the animals took it from
    /// plants (`grazed`) or from other animals.
    pub organic_in: [u128; ELEMENTS],
    /// Carbon dioxide taken from the air by growing plants (carbon only).
    pub co2_in: [u128; ELEMENTS],
    /// Lost with the drainage water.
    pub leached: [u128; ELEMENTS],
    /// Carbon dioxide released by decomposition, and the carbon and nitrogen that left burnt
    /// plants as gas.
    pub co2_out: [u128; ELEMENTS],
    /// Living tissue taken out of the plants and out of the world: chopped, picked or dug up
    /// (it is in the inventory of whoever took it).
    pub harvested: [u128; ELEMENTS],
    /// Phosphorus and potassium that left burnt plants; they come back as `ash_in`.
    pub combusted: [u128; ELEMENTS],
    /// Living tissue taken by grazers through the forage port; the animals own it now.
    pub grazed: [u128; ELEMENTS],
}

impl NutrientLedger {
    /// What must be in the stores: the sources minus the sinks, per element.
    pub fn expected_stored(&self, element: usize) -> i128 {
        (self.initial[element]
            + self.weathering[element]
            + self.ash_in[element]
            + self.organic_in[element]
            + self.co2_in[element]) as i128
            - (self.leached[element]
                + self.co2_out[element]
                + self.harvested[element]
                + self.combusted[element]
                + self.grazed[element]) as i128
    }

    /// The violations of the identity against the stocks actually found, one text per element
    /// that does not close (empty when the books are exact).
    pub fn violations(&self, totals: &Totals) -> Vec<String> {
        let mut out = Vec::new();
        for e in 0..ELEMENTS {
            let stored = (totals.available[e] + totals.organic[e] + totals.living[e]) as i128;
            let expected = self.expected_stored(e);
            if stored != expected {
                out.push(format!(
                    "{} ledger drifts by {} ug (stores {stored}, ledger {expected})",
                    SYMBOLS[e],
                    stored - expected
                ));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data() -> SoilData {
        SoilData {
            days_per_year: 120.0,
            initial_available_g_m2: [4.0, 0.8, 12.0],
            initial_organic_g_m2: [200.0, 30.0, 5.0, 3000.0],
            weathering_g_m2_year: [2.0, 0.05, 2.0],
            mineralisation_per_year: 0.05,
            q10: 2.0,
            reference_temperature_k: 283.15,
            moisture_opt: 0.6,
            field_capacity: 0.6,
            leaching_per_year: [0.8, 0.01, 0.3],
            light_extinction: 0.5,
            stress_mortality_gain: 5.0,
            maturity_fraction: 0.25,
            root_decay_days: 60.0,
            pollution: cw_data::PollutionData {
                washout_days: 30.0,
                threshold_g_m2: 2.0,
                tolerance_g_m2: 20.0,
            },
        }
    }

    #[test]
    fn a_column_of_soil_closes_its_books_through_every_process() {
        let d = data();
        let rates = SoilRates::new(&d, 0.002);
        let mut ledger = NutrientLedger::default();
        let mut col = SoilColumn::fresh(&d, &mut ledger);
        for n in 0..5000 {
            col.weather(rates.weathering_increment(n), &mut ledger);
            col.mineralise(rates.mineralisation_fraction(288.0, 0.6), &mut ledger);
            col.leach(rates.leach_fractions(0.9), &mut ledger);
        }
        col.add_ash([10, 20, 30, 40], &mut ledger);
        let mut totals = Totals::default();
        for e in 0..ELEMENTS {
            totals.available[e] = u128::from(col.available_ug[e]);
            totals.organic[e] = u128::from(col.organic_ug[e]);
        }
        assert!(ledger.violations(&totals).is_empty());
        assert!(ledger.leached[N] > 0 && ledger.co2_out[C] > 0);
    }

    #[test]
    fn weathering_increments_add_up_to_the_rate() {
        let rates = SoilRates::new(&data(), 0.002);
        let total: u64 = (0..10_000).map(|n| rates.weathering_increment(n)[K]).sum();
        // 2 g/m^2/year over 0.16 m^2 for 20 game days of 120 per year.
        let expect = 2.0 * 0.16 * 1.0e6 * 20.0 / 120.0;
        assert!((total as f64 - expect).abs() <= 1.0, "{total} vs {expect}");
    }

    #[test]
    fn cold_soil_does_not_mineralise_and_dry_soil_is_slow() {
        let rates = SoilRates::new(&data(), 0.002);
        assert_eq!(rates.mineralisation_fraction(268.0, 0.6), 0.0);
        let warm = rates.mineralisation_fraction(293.0, 0.6);
        assert!(warm > rates.mineralisation_fraction(283.0, 0.6));
        assert!(warm > 3.0 * rates.mineralisation_fraction(293.0, 0.0));
        assert_eq!(rates.leach_fractions(0.5)[N], 0.0);
        assert!(rates.leach_fractions(1.0)[N] > rates.leach_fractions(0.8)[N]);
    }
}
