//! Weather and season for the scene shaders: rain, snow, wet surfaces, snow cover, the alpine
//! snow line and the season of the foliage.
//!
//! * [`WeatherInput`] is what the application hands in each frame (from the climate, in physical
//!   units, plus optional [`WeatherOverrides`] for debugging and screenshots). The renderer never
//!   sees the climate.
//! * [`WeatherTracker`] turns it into the smoothed [`WeatherState`]: precipitation maps to
//!   `0..1` intensities, surfaces wet up while it rains and dry slowly after it stops, snow
//!   settles and melts, and the snow line drifts with the temperature.
//! * [`season_weights`] splits the year into spring, summer, autumn and winter weights that sum
//!   to one; through the whole summer the summer weight is exactly 1, so the shaders change
//!   nothing and the summer look is the baseline.
//!
//! Everything goes to the shaders in two `vec4`s of the `Env` uniform ([`WeatherUniform`]).

/// Rain rate at which the rain intensity reaches `1 - 1/e`, mm/h (a moderate shower).
pub const RAIN_SCALE_MM_H: f32 = 4.0;
/// Snowfall (water equivalent) at which the snow intensity reaches `1 - 1/e`, mm/h.
pub const SNOW_SCALE_MM_H: f32 = 1.0;
/// Snow on the ground (water equivalent) that covers it completely, mm (about 25 cm of snow).
pub const SNOW_FULL_COVER_MM: f32 = 25.0;
/// Snow line when nothing gives one: above every mountain, m.
pub const NO_SNOW_LINE_M: f32 = 1.0e5;
/// Alpine snow starts this far below the snow line (`SNOW_LINE_BAND_M.x` in smooth_terrain.wgsl).
const SNOW_LINE_BELOW_M: f32 = 12.0;
/// Day of the year (days since the March equinox) without a climate: high summer.
pub const DEFAULT_SEASON_DAY: f32 = 100.0;
/// Days per year without a climate.
pub const DEFAULT_YEAR_DAYS: f32 = 365.0;
/// Time constant of the rain and snow intensities, s.
const PRECIP_SMOOTHING_S: f32 = 2.5;
/// Time constant of surfaces wetting in full rain, s (light rain wets more slowly).
const WETTING_S: f32 = 40.0;
/// Time constant of surfaces drying after the rain, s.
const DRYING_S: f32 = 420.0;
/// Time constant of snow settling in full snowfall, s.
const SNOW_SETTLING_S: f32 = 60.0;
/// Time constant of the snow cover melting away, s.
const SNOW_MELT_S: f32 = 900.0;
/// Time constant of the snow line, s.
const SNOW_LINE_SMOOTHING_S: f32 = 30.0;
/// Longest step the tracker integrates at once, s (a stalled frame never jumps the weather).
const MAX_STEP_S: f64 = 1.0;

/// Season keyframes over the phase of the year (0 = March equinox, 0.25 = June solstice): each
/// is fully one season, and the weights blend smoothly between neighbours (cyclic).
const SEASON_KEYS: [(f32, usize); 7] = [
    (0.07, SPRING),
    (0.17, SUMMER),
    (0.40, SUMMER),
    (0.52, AUTUMN),
    (0.62, AUTUMN),
    (0.72, WINTER),
    (0.92, WINTER),
];
const SPRING: usize = 0;
const SUMMER: usize = 1;
const AUTUMN: usize = 2;
const WINTER: usize = 3;

/// Debug and screenshot overrides (`--set weather_rain=..` and the debug panel). A set value
/// replaces what the climate says and is taken at once, without smoothing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WeatherOverrides {
    /// Rain intensity, 0..1.
    pub rain: Option<f32>,
    /// Snowfall intensity, 0..1.
    pub snow: Option<f32>,
    /// Surface wetness, 0..1.
    pub wetness: Option<f32>,
    /// Snow cover, 0..1.
    pub snow_cover: Option<f32>,
    /// Snow line, m (world height).
    pub snow_line_y_m: Option<f32>,
}

/// The weather at the camera as the application sees it, in physical units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeatherInput {
    /// Rain falling at the camera, mm/h.
    pub rain_mm_h: f32,
    /// Snow falling at the camera (water equivalent), mm/h.
    pub snow_mm_h: f32,
    /// Snow on the ground at the camera (water equivalent), mm; `None` without a climate (the
    /// cover then follows the falling snow).
    pub snow_depth_mm: Option<f32>,
    /// World height of the freezing level, m (`None`: no alpine snow).
    pub snow_line_y_m: Option<f32>,
    /// Days since the March equinox.
    pub day_of_year: f32,
    /// Days per year.
    pub year_days: f32,
    /// Continuous clock, s (any monotonic time; the smoothing runs on it).
    pub time_s: f64,
    /// Overrides that replace the values above.
    pub overrides: WeatherOverrides,
}

impl Default for WeatherInput {
    fn default() -> Self {
        Self {
            rain_mm_h: 0.0,
            snow_mm_h: 0.0,
            snow_depth_mm: None,
            snow_line_y_m: None,
            day_of_year: DEFAULT_SEASON_DAY,
            year_days: DEFAULT_YEAR_DAYS,
            time_s: 0.0,
            overrides: WeatherOverrides::default(),
        }
    }
}

/// The smoothed weather the shaders draw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeatherState {
    /// Rain intensity, 0..1.
    pub rain_intensity: f32,
    /// Snowfall intensity, 0..1.
    pub snow_intensity: f32,
    /// Surface wetness, 0..1 (rises in rain, dries after it).
    pub wetness: f32,
    /// Snow cover of the ground everywhere, 0..1.
    pub snow_cover: f32,
    /// World height above which mountains carry snow in any weather, m.
    pub snow_line_y_m: f32,
    /// Phase of the year, 0..1 (0 = March equinox, 0.25 = June solstice).
    pub season_phase: f32,
}

impl Default for WeatherState {
    fn default() -> Self {
        Self {
            rain_intensity: 0.0,
            snow_intensity: 0.0,
            wetness: 0.0,
            snow_cover: 0.0,
            snow_line_y_m: NO_SNOW_LINE_M,
            season_phase: DEFAULT_SEASON_DAY / DEFAULT_YEAR_DAYS,
        }
    }
}

/// Which parts of the weather shading a pipeline keeps: the `WET_FX`, `SNOW_FX` and `SEASON_FX`
/// pipeline constants of smooth_terrain.wgsl.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GroundFx {
    /// Wet darkening, puddles and the water film.
    pub wet: bool,
    /// Lying snow (global cover and the alpine band).
    pub snow: bool,
    /// Seasonal tint of the turf.
    pub season: bool,
}

impl GroundFx {
    /// Number of distinct variants.
    pub const COUNT: usize = 8;

    /// The variant with bit 0 wet, bit 1 snow, bit 2 season (`index` inverted).
    pub fn from_index(i: usize) -> Self {
        Self {
            wet: i & 1 != 0,
            snow: i & 2 != 0,
            season: i & 4 != 0,
        }
    }

    /// Index of this variant in `0..COUNT`.
    pub fn index(self) -> usize {
        usize::from(self.wet) | usize::from(self.snow) << 1 | usize::from(self.season) << 2
    }

    /// The pipeline-overridable constants of this variant.
    pub fn constants(self) -> [(&'static str, f64); 3] {
        let f = |on: bool| if on { 1.0 } else { 0.0 };
        [
            ("WET_FX", f(self.wet)),
            ("SNOW_FX", f(self.snow)),
            ("SEASON_FX", f(self.season)),
        ]
    }
}

/// The two `vec4`s of `Env` (smooth_terrain.wgsl): `weather` = (rain, snowfall, wetness, snow
/// cover) and `season` = (snow line m, spring, autumn, winter weight; summer is the rest).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct WeatherUniform {
    pub weather: [f32; 4],
    pub season: [f32; 4],
}

impl WeatherState {
    /// The shader values of this state.
    pub(crate) fn uniform(&self) -> WeatherUniform {
        let [spring, _, autumn, winter] = season_weights(self.season_phase);
        WeatherUniform {
            weather: [
                self.rain_intensity,
                self.snow_intensity,
                self.wetness,
                self.snow_cover,
            ],
            season: [self.snow_line_y_m, spring, autumn, winter],
        }
    }

    /// The parts of the weather shading that can change ground whose top lies at `top_y_m`
    /// (`weather_on`, `snow_amount` and `season_foliage` in smooth_terrain.wgsl). The voxel
    /// terrain draws with the rest compiled out.
    pub(crate) fn ground_fx(&self, top_y_m: f32) -> GroundFx {
        let u = self.uniform();
        GroundFx {
            wet: u.weather[2] > 0.0,
            snow: u.weather[3] > 0.0 || top_y_m > self.snow_line_y_m - SNOW_LINE_BELOW_M,
            season: u.season[1..].iter().any(|&w| w > 0.0),
        }
    }

    /// Whether anything falls from the sky (the precipitation pass draws).
    pub fn precipitating(&self) -> bool {
        self.rain_intensity > 0.0 || self.snow_intensity > 0.0
    }
}

/// Rain intensity 0..1 for a rain rate in mm/h (`1 - exp(-rate / RAIN_SCALE_MM_H)`).
pub fn rain_intensity(rain_mm_h: f32) -> f32 {
    saturating(rain_mm_h, RAIN_SCALE_MM_H)
}

/// Snowfall intensity 0..1 for a snowfall (water equivalent) in mm/h.
pub fn snow_intensity(snow_mm_h: f32) -> f32 {
    saturating(snow_mm_h, SNOW_SCALE_MM_H)
}

/// Snow cover 0..1 for snow on the ground (water equivalent) in mm.
pub fn snow_cover(snow_mm: f32) -> f32 {
    if !snow_mm.is_finite() {
        return 0.0;
    }
    let t = (snow_mm / SNOW_FULL_COVER_MM).clamp(0.0, 1.0);
    t * (2.0 - t)
}

fn saturating(x: f32, scale: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    (1.0 - (-x / scale).exp()).clamp(0.0, 1.0)
}

fn unit(x: f32) -> f32 {
    if x.is_finite() {
        x.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn smootherstep01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Spring, summer, autumn and winter weights (sum 1) at phase `phase` of the year (wraps). The
/// summer weight is exactly 1 from mid May to mid August (phase 0.17 to 0.40).
pub fn season_weights(phase: f32) -> [f32; 4] {
    let p = if phase.is_finite() {
        phase.rem_euclid(1.0)
    } else {
        0.25
    };
    let n = SEASON_KEYS.len();
    // The keyframe interval [a, b) that holds p (the last one wraps over the year's end).
    let mut out = [0.0; 4];
    for i in 0..n {
        let (a, sa) = SEASON_KEYS[i];
        let (mut b, sb) = SEASON_KEYS[(i + 1) % n];
        let mut q = p;
        if i + 1 == n {
            b += 1.0;
            if q < a {
                q += 1.0;
            }
        }
        if q >= a && q < b {
            let t = smootherstep01((q - a) / (b - a));
            out[sa] += 1.0 - t;
            out[sb] += t;
            return out;
        }
    }
    out[SUMMER] = 1.0;
    out
}

/// Smooths the [`WeatherInput`] into the [`WeatherState`].
#[derive(Clone, Debug, Default)]
pub struct WeatherTracker {
    input: WeatherInput,
    state: WeatherState,
    last_s: Option<f64>,
}

impl WeatherTracker {
    /// Sets what the next [`WeatherTracker::advance`] moves towards.
    pub fn set(&mut self, input: WeatherInput) {
        self.input = input;
    }

    /// The state of the last [`WeatherTracker::advance`].
    pub fn state(&self) -> WeatherState {
        self.state
    }

    /// Advances to the clock of the last [`WeatherTracker::set`]. The first call takes the
    /// targets as they are (a screenshot of a storm is wet from its first frame).
    pub fn advance(&mut self) -> WeatherState {
        let input = self.input;
        let o = input.overrides;
        let now = input.time_s;
        let first = self.last_s.is_none();
        let dt = self.last_s.map_or(0.0, |t| now - t).clamp(0.0, MAX_STEP_S) as f32;
        self.last_s = Some(now);
        // Approach `target` with time constant `tau_s` (at once on the first call).
        let ease = |cur: f32, target: f32, tau_s: f32| {
            if first {
                target
            } else {
                cur + (target - cur) * (1.0 - (-dt / tau_s.max(1.0e-3)).exp())
            }
        };
        let s = &mut self.state;
        s.rain_intensity = match o.rain {
            Some(v) => unit(v),
            None => ease(
                s.rain_intensity,
                rain_intensity(input.rain_mm_h),
                PRECIP_SMOOTHING_S,
            ),
        };
        s.snow_intensity = match o.snow {
            Some(v) => unit(v),
            None => ease(
                s.snow_intensity,
                snow_intensity(input.snow_mm_h),
                PRECIP_SMOOTHING_S,
            ),
        };
        // Wetness: a downpour soaks surfaces in a minute, a drizzle slowly; drying takes minutes.
        s.wetness = match o.wetness {
            Some(v) => unit(v),
            None => {
                let target = s.rain_intensity.sqrt();
                let tau = if target > s.wetness {
                    WETTING_S / (0.25 + s.rain_intensity)
                } else {
                    DRYING_S
                };
                unit(ease(s.wetness, target, tau))
            }
        };
        // Snow cover: the climate's snow on the ground, or at least the falling snow settling.
        s.snow_cover = match o.snow_cover {
            Some(v) => unit(v),
            None => {
                let target = input
                    .snow_depth_mm
                    .map_or(0.0, snow_cover)
                    .max(s.snow_intensity);
                let tau = if target > s.snow_cover {
                    SNOW_SETTLING_S / (0.25 + s.snow_intensity)
                } else {
                    SNOW_MELT_S
                };
                unit(ease(s.snow_cover, target, tau))
            }
        };
        let line_target = o
            .snow_line_y_m
            .or(input.snow_line_y_m)
            .filter(|y| y.is_finite())
            .unwrap_or(NO_SNOW_LINE_M);
        s.snow_line_y_m = if o.snow_line_y_m.is_some() || s.snow_line_y_m >= NO_SNOW_LINE_M {
            line_target
        } else {
            ease(s.snow_line_y_m, line_target, SNOW_LINE_SMOOTHING_S)
        };
        let year = if input.year_days.is_finite() && input.year_days > 1.0 {
            input.year_days
        } else {
            DEFAULT_YEAR_DAYS
        };
        let day = if input.day_of_year.is_finite() {
            input.day_of_year
        } else {
            DEFAULT_SEASON_DAY
        };
        s.season_phase = (day / year).rem_euclid(1.0);
        *s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(t: f64, f: impl FnOnce(&mut WeatherInput)) -> WeatherInput {
        let mut i = WeatherInput {
            time_s: t,
            ..WeatherInput::default()
        };
        f(&mut i);
        i
    }

    #[test]
    fn ground_fx_keeps_only_what_can_show() {
        let mut w = WeatherTracker::default();
        w.set(at(0.0, |_| {}));
        let summer = w.advance();
        assert_eq!(summer.ground_fx(500.0), GroundFx::default());
        let wet = WeatherState {
            wetness: 0.1,
            ..summer
        };
        assert_eq!(
            wet.ground_fx(0.0),
            GroundFx {
                wet: true,
                ..GroundFx::default()
            }
        );
        let snowy = WeatherState {
            snow_cover: 0.1,
            ..summer
        };
        assert!(snowy.ground_fx(0.0).snow);
        let alpine = WeatherState {
            snow_line_y_m: 100.0,
            ..summer
        };
        assert!(!alpine.ground_fx(100.0 - SNOW_LINE_BELOW_M - 1.0).snow);
        assert!(alpine.ground_fx(100.0 - SNOW_LINE_BELOW_M + 1.0).snow);
        w.set(at(1.0, |i| i.day_of_year = 0.55 * DEFAULT_YEAR_DAYS));
        assert!(w.advance().ground_fx(0.0).season);
        for i in 0..GroundFx::COUNT {
            assert_eq!(GroundFx::from_index(i).index(), i);
        }
        let terrain = include_str!("../assets/shaders/smooth_terrain.wgsl");
        let band = format!("SNOW_LINE_BAND_M: vec2<f32> = vec2<f32>({SNOW_LINE_BELOW_M:.1},");
        assert!(terrain.contains(&band));
        for (name, _) in GroundFx::default().constants() {
            assert!(terrain.contains(&format!("override {name}: bool = true;")));
        }
    }

    #[test]
    fn precipitation_maps_smoothly_into_the_unit_range() {
        assert_eq!(rain_intensity(0.0), 0.0);
        assert_eq!(rain_intensity(-3.0), 0.0);
        assert_eq!(rain_intensity(f32::NAN), 0.0);
        assert_eq!(snow_intensity(f32::INFINITY), 0.0);
        let mut prev = 0.0;
        for i in 1..200 {
            let r = rain_intensity(i as f32 * 0.25);
            assert!(r > prev && r <= 1.0);
            prev = r;
        }
        assert!(rain_intensity(1.0e6) <= 1.0);
        assert!((snow_cover(SNOW_FULL_COVER_MM) - 1.0).abs() < 1e-6);
        assert_eq!(snow_cover(0.0), 0.0);
        assert_eq!(snow_cover(1.0e9), 1.0);
    }

    #[test]
    fn overrides_are_clamped_and_taken_at_once() {
        let mut w = WeatherTracker::default();
        w.set(at(0.0, |_| {}));
        w.advance();
        w.set(at(0.016, |i| {
            i.overrides = WeatherOverrides {
                rain: Some(3.0),
                snow: Some(-1.0),
                wetness: Some(0.4),
                snow_cover: Some(f32::NAN),
                snow_line_y_m: Some(120.0),
            };
        }));
        let s = w.advance();
        assert_eq!(s.rain_intensity, 1.0);
        assert_eq!(s.snow_intensity, 0.0);
        assert_eq!(s.wetness, 0.4);
        assert_eq!(s.snow_cover, 0.0);
        assert_eq!(s.snow_line_y_m, 120.0);
    }

    #[test]
    fn surfaces_wet_in_rain_and_dry_slowly_after_it() {
        let mut w = WeatherTracker::default();
        let mut t = 0.0;
        w.set(at(t, |_| {}));
        assert_eq!(w.advance().wetness, 0.0);
        // A downpour: wetness rises monotonically and nearly saturates within a few minutes.
        let mut prev = 0.0;
        for _ in 0..(180 * 30) {
            t += 1.0 / 30.0;
            w.set(at(t, |i| i.rain_mm_h = 30.0));
            let s = w.advance();
            assert!(s.wetness >= prev);
            prev = s.wetness;
        }
        assert!(prev > 0.95, "{prev}");
        // The rain stops: drying is slower than wetting, and smooth.
        let mut after_minute = 0.0;
        for k in 0..(600 * 30) {
            t += 1.0 / 30.0;
            w.set(at(t, |_| {}));
            let s = w.advance();
            assert!(s.wetness <= prev + 1e-6);
            assert!(prev - s.wetness < 0.01, "no jump");
            prev = s.wetness;
            if k == 60 * 30 {
                after_minute = s.wetness;
            }
        }
        assert!(
            after_minute > 0.75,
            "still wet after a minute: {after_minute}"
        );
        assert!(prev < 0.4, "mostly dry after ten minutes: {prev}");
        // A stalled frame (clock jump) moves at most one second.
        let before = prev;
        t += 1000.0;
        w.set(at(t, |_| {}));
        assert!(before - w.advance().wetness < 0.01);
    }

    #[test]
    fn the_first_frame_starts_at_the_targets() {
        let mut w = WeatherTracker::default();
        w.set(at(5.0, |i| {
            i.rain_mm_h = 1.0e3;
            i.snow_depth_mm = Some(100.0);
            i.snow_line_y_m = Some(300.0);
        }));
        let s = w.advance();
        assert!(s.rain_intensity > 0.999 && s.wetness > 0.999);
        assert_eq!(s.snow_cover, 1.0);
        assert_eq!(s.snow_line_y_m, 300.0);
        // Falling snow alone settles into a cover.
        let mut w = WeatherTracker::default();
        w.set(at(0.0, |i| i.overrides.snow = Some(0.8)));
        assert_eq!(w.advance().snow_cover, 0.8);
    }

    #[test]
    fn the_summer_is_the_identity_and_the_weights_are_a_partition() {
        for k in 0..=1000 {
            let p = k as f32 / 1000.0;
            let w = season_weights(p);
            let sum: f32 = w.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "{p}: {w:?}");
            assert!(w.iter().all(|&x| (0.0..=1.0).contains(&x)));
            if (0.17..=0.40).contains(&p) {
                assert_eq!(w, [0.0, 1.0, 0.0, 0.0], "{p}");
            }
        }
        // The default day (no climate) is high summer: zero shift in the shaders.
        let u = WeatherState::default().uniform();
        assert_eq!(u.season[1..], [0.0, 0.0, 0.0]);
        assert_eq!(u.weather, [0.0; 4]);
        // The seasons where they belong (and continuous over the new year).
        assert!(season_weights(0.07)[SPRING] == 1.0);
        assert!(season_weights(0.57)[AUTUMN] == 1.0);
        assert!(season_weights(0.80)[WINTER] == 1.0);
        let a = season_weights(0.9999);
        let b = season_weights(0.0);
        for k in 0..4 {
            assert!((a[k] - b[k]).abs() < 1e-3);
        }
        assert_eq!(season_weights(1.25), season_weights(0.25));
        assert_eq!(season_weights(f32::NAN), [0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn the_tracker_is_deterministic() {
        let run = || {
            let mut w = WeatherTracker::default();
            let mut out = Vec::new();
            for k in 0..500 {
                let t = f64::from(k) * 0.02;
                w.set(at(t, |i| {
                    i.rain_mm_h = (k % 97) as f32 * 0.3;
                    i.snow_mm_h = (k % 31) as f32 * 0.1;
                    i.snow_depth_mm = Some((k % 13) as f32);
                    i.snow_line_y_m = Some(200.0 + k as f32);
                    i.day_of_year = k as f32;
                }));
                out.push(w.advance());
            }
            out
        };
        assert_eq!(run(), run());
    }
}
