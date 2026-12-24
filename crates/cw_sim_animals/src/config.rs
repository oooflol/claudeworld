//! Settings of the animal simulation that are not species data.

/// Game seconds per simulated second (the same 40-minute day as the plants).
pub const DAY_LENGTH_FACTOR: f64 = 36.0;
/// Seconds in a game day.
pub const GAME_DAY_S: f64 = 86_400.0;
/// Side of a forage cell (a hydro column) in metres: 4 voxels.
pub const FORAGE_CELL_M: f64 = 0.4;

/// How the animals run.
#[derive(Clone, Debug, PartialEq)]
pub struct AnimalsConfig {
    /// Game seconds per simulated second (tests raise it to run a season in few ticks).
    pub time_factor: f64,
    /// Every animal re-decides what to do once per this many ticks (staggered by id).
    pub decide_period_ticks: u32,
    /// A grazing animal asks the plants for a bite once per this many ticks.
    pub graze_period_ticks: u32,
    /// Game days a full energy reserve lasts without food.
    pub energy_reserve_days: f32,
    /// Game days a full water reserve lasts without drinking.
    pub hydration_reserve_days: f32,
    /// Whether animals get thirsty (scenes without water switch it off).
    pub needs_water: bool,
    /// How many times the daily food need an animal can eat per unit time while grazing.
    pub intake_multiplier: f32,
    /// Carbon mass fraction of food (dry plant matter and meat are both close to 0.45); sets the
    /// carbon an animal respires per game day.
    pub food_carbon_frac: f32,
    /// Energy below which an animal looks for food.
    pub hungry_frac: f32,
    /// Energy at which a feeding animal stops.
    pub satiated_frac: f32,
    /// Hydration below which an animal looks for water.
    pub thirsty_frac: f32,
    /// Hydration at which a drinking animal stops, and above which it may reproduce.
    pub hydrated_frac: f32,
    /// Hydration an animal needs to reproduce.
    pub repro_min_hydration_frac: f32,
    /// Hydration gained per simulated second of drinking.
    pub drink_rate_per_s: f32,
    /// Share of the adult lifespan after which an animal is full grown and may reproduce.
    pub maturity_frac_of_lifespan: f32,
    /// Distance in metres at which a predator catches its prey.
    pub catch_distance_m: f64,
    /// Distance in metres from open water at which an animal drinks.
    pub drink_reach_m: f64,
    /// Longest step up or down in voxels.
    pub step_voxels: i32,
    /// Deepest water an animal wades through, m.
    pub max_wade_depth_m: f32,
    /// Longest chase in simulated seconds before a predator gives up.
    pub max_chase_s: f32,
    /// Rest in simulated seconds after a failed chase.
    pub rest_after_chase_s: f32,
    /// Turn rate in rad/s.
    pub turn_rate_rad_s: f32,
    /// Smallest edible biomass of a cell worth grazing, mg.
    pub min_graze_mg: u64,
    /// Random look-outs per search for food or water.
    pub search_probes: u32,
    /// Side of a cell of the sensing grid, m.
    pub grid_cell_m: f64,
    /// No births beyond this many animals.
    pub max_animals: usize,
    /// How far a fleeing animal that seeks shrub cover looks for it, m.
    pub cover_search_m: f64,
    /// An animal counts as inside cover within the spot's radius plus this, m.
    pub cover_margin_m: f64,
    /// A spot is no cover if the direction to it is within this cosine of the direction to the
    /// threat (it would run into the threat).
    pub cover_max_threat_cos: f64,
    /// Share of its flee radius at which a hidden animal still notices a threat and bolts.
    pub hide_alert_frac: f64,
    /// Speed of a hiding animal creeping into its cover, as a share of its walking speed.
    pub hide_speed_frac: f64,
    /// How far a hungry browser looks for a browseable shrub, m.
    pub browse_search_m: f64,
    /// A browser feeds within this distance outside the edge of a shrub, m.
    pub browse_reach_m: f64,
}

impl Default for AnimalsConfig {
    fn default() -> Self {
        Self {
            time_factor: DAY_LENGTH_FACTOR,
            decide_period_ticks: 4,
            graze_period_ticks: 5,
            energy_reserve_days: 3.0,
            hydration_reserve_days: 2.0,
            needs_water: true,
            intake_multiplier: 8.0,
            food_carbon_frac: 0.45,
            hungry_frac: 0.75,
            satiated_frac: 0.95,
            thirsty_frac: 0.45,
            hydrated_frac: 0.95,
            repro_min_hydration_frac: 0.6,
            drink_rate_per_s: 0.05,
            maturity_frac_of_lifespan: 0.1,
            catch_distance_m: 0.8,
            drink_reach_m: 1.0,
            step_voxels: 3,
            max_wade_depth_m: 0.3,
            max_chase_s: 30.0,
            rest_after_chase_s: 20.0,
            turn_rate_rad_s: 10.0,
            min_graze_mg: 100,
            search_probes: 16,
            grid_cell_m: 8.0,
            max_animals: 2000,
            cover_search_m: 16.0,
            cover_margin_m: 0.5,
            cover_max_threat_cos: 0.3,
            hide_alert_frac: 0.3,
            hide_speed_frac: 0.25,
            browse_search_m: 14.0,
            browse_reach_m: 0.6,
        }
    }
}

impl AnimalsConfig {
    /// Game days that pass in `dt_s` simulated seconds.
    pub fn days(&self, dt_s: f64) -> f64 {
        dt_s * self.time_factor / GAME_DAY_S
    }
}
