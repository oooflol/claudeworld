//! The engine: a `kira` manager with a listener, the four looping beds and a pool of positioned
//! voices for the one-shots. Without a device every call does nothing.

use crate::ambience::{AmbientLevels, compute_ambient_gains, outdoor_cutoffs_hz};
use crate::synth::{BedKind, SAMPLE_RATE_HZ, SfxKind, SoundBank};
use cw_core::glam::{DVec3, Mat3, Quat, Vec3};
use cw_core::rng::Pcg32;
use kira::backend::{Backend, DefaultBackend};
use kira::effect::filter::{FilterBuilder, FilterHandle};
use kira::listener::ListenerHandle;
use kira::sound::static_sound::{StaticSoundData, StaticSoundHandle, StaticSoundSettings};
use kira::track::{
    MainTrackBuilder, SpatialTrackBuilder, SpatialTrackHandle, TrackBuilder, TrackHandle,
};
use kira::{AudioManager, AudioManagerSettings, Decibels, Easing, Frame, Tween};
use std::fmt::Display;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Volume of a new engine, 0 to 1.
const DEFAULT_VOLUME: f32 = 0.7;
/// Level of each bed at full gain, in the order of [`BedKind`], and of the one-shots.
const BED_LEVEL: [f32; 4] = [0.5, 0.4, 0.5, 0.6];
const SFX_LEVEL: f32 = 0.55;
/// Positioned one-shots that sound at the same time; one more takes the voice of the oldest.
const VOICES: usize = 16;
/// Distances at which a positioned one-shot is at full level and no longer heard, m.
const SFX_REACH_M: (f32, f32) = (2.0, 60.0);
/// How fast the beds follow the weather and the walk, and the listener the camera, s.
const BED_TWEEN_S: f32 = 0.4;
const LISTENER_TWEEN_S: f32 = 0.03;
/// A one-shot starts this long after its voice was moved: the place is there from the first sample.
const START_DELAY: Duration = Duration::from_millis(10);
/// Level changes of a one-shot around its gain (a share).
const GAIN_JITTER: f32 = 0.12;
const JITTER_SEED: u64 = 0x0070_6974_6368;

/// What the ambient beds follow, every frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AmbientAudio {
    /// Wind near the ground, m/s.
    pub wind_speed_m_s: f32,
    /// Rain, 0 to 1.
    pub rain_intensity: f32,
    /// Shelter by rock or a roof, 0 (open sky) to 1 (deep in a cave).
    pub underground: f32,
    /// The nearest water, world metres.
    pub water_m: Option<DVec3>,
    /// The nearest burning machine, world metres.
    pub fire_m: Option<DVec3>,
}

/// Plays the sounds of the game, or nothing without a device.
pub struct AudioEngine {
    live: Option<Live<DefaultBackend>>,
    volume: f32,
    muted: bool,
}

impl AudioEngine {
    /// Opens the audio device if `enabled`. When there is none the engine stays silent and the
    /// log says why; a disabled engine never touches the audio system.
    pub fn new(enabled: bool) -> Self {
        let mut engine = Self {
            live: enabled.then(|| Live::open(Default::default())).flatten(),
            volume: DEFAULT_VOLUME,
            muted: false,
        };
        engine.apply_volume();
        engine
    }

    /// Whether there is a device to play on.
    pub fn is_live(&self) -> bool {
        self.live.is_some()
    }

    /// Moves the ears to `pos_m`, looking along `forward` with `up` overhead.
    pub fn update_listener(&mut self, pos_m: DVec3, forward: Vec3, up: Vec3) {
        if let Some(live) = &mut self.live {
            live.update_listener(pos_m, forward, up);
        }
    }

    /// Lets the beds follow the surroundings of the listener.
    pub fn update_ambience(&mut self, env: AmbientAudio) {
        if let Some(live) = &mut self.live {
            live.update_ambience(&env);
        }
    }

    /// Plays a one-shot at `pos_m` in the world, or at the ears without a place. Its pitch
    /// varies by up to the share `pitch_jitter` either way.
    pub fn play_one_shot(
        &mut self,
        kind: SfxKind,
        pos_m: Option<DVec3>,
        gain: f32,
        pitch_jitter: f32,
    ) {
        self.play_pitched(kind, pos_m, gain, 1.0, pitch_jitter);
    }

    /// Like [`AudioEngine::play_one_shot`] around `pitch` (1: as synthesized).
    pub fn play_pitched(
        &mut self,
        kind: SfxKind,
        pos_m: Option<DVec3>,
        gain: f32,
        pitch: f32,
        pitch_jitter: f32,
    ) {
        if let Some(live) = self.live.as_mut().filter(|_| !self.muted) {
            live.play(kind, pos_m, gain, pitch, pitch_jitter);
        }
    }

    /// The master volume, 0 to 1.
    pub fn master_volume(&self) -> f32 {
        self.volume
    }

    /// Sets the master volume, 0 to 1.
    pub fn set_master_volume(&mut self, v: f32) {
        let v = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
        if v != self.volume {
            self.volume = v;
            self.apply_volume();
        }
    }

    /// Whether the engine is muted.
    pub fn is_muted(&self) -> bool {
        self.muted
    }

    /// Silences everything, or lets it sound again.
    pub fn set_muted(&mut self, muted: bool) {
        if muted != self.muted {
            self.muted = muted;
            self.apply_volume();
        }
    }

    fn apply_volume(&mut self) {
        let level = if self.muted { 0.0 } else { self.volume };
        if let Some(live) = &mut self.live {
            live.set_volume(level);
        }
    }
}

/// An open device with everything that plays on it.
struct Live<B: Backend> {
    manager: AudioManager<B>,
    listener: ListenerHandle,
    listener_m: DVec3,
    wind: OutdoorBed,
    rain: OutdoorBed,
    water: PlacedBed,
    fire: PlacedBed,
    /// One-shots without a place.
    hand: TrackHandle,
    voices: Vec<SpatialTrackHandle>,
    next_voice: usize,
    sfx: Vec<StaticSoundData>,
    jitter: Pcg32,
}

/// A bed that is everywhere, behind a low-pass filter.
struct OutdoorBed {
    track: TrackHandle,
    filter: FilterHandle,
    _sound: StaticSoundHandle,
}

/// A bed that comes from a place.
struct PlacedBed {
    track: SpatialTrackHandle,
    /// It was heard at the last update: its place moves smoothly.
    heard: bool,
    _sound: StaticSoundHandle,
}

impl<B: Backend> Live<B> {
    /// Synthesizes the sounds and starts the beds, silent; `None` when the device or a track
    /// cannot be had.
    fn open(backend_settings: B::Settings) -> Option<Self> {
        let started = Instant::now();
        let settings = AudioManagerSettings {
            main_track_builder: MainTrackBuilder::new().volume(Decibels::SILENCE),
            backend_settings,
            capacities: Default::default(),
            internal_buffer_size: 128,
        };
        let Ok(mut manager) = AudioManager::<B>::new(settings) else {
            tracing::warn!("no audio device: running silently");
            return None;
        };
        let opened_ms = started.elapsed().as_secs_f64() * 1000.0;
        let bank = SoundBank::generate();
        let synth_ms = started.elapsed().as_secs_f64() * 1000.0 - opened_ms;
        let origin = [0.0; 3];
        let listener = logged(manager.add_listener(origin, [0.0, 0.0, 0.0, 1.0]))?;
        let wind = OutdoorBed::start(&mut manager, bank.bed(BedKind::Wind))?;
        let rain = OutdoorBed::start(&mut manager, bank.bed(BedKind::Rain))?;
        let water = PlacedBed::start(&mut manager, &listener, bank.bed(BedKind::Water))?;
        let fire = PlacedBed::start(&mut manager, &listener, bank.bed(BedKind::Fire))?;
        let hand = logged(manager.add_sub_track(TrackBuilder::new()))?;
        let mut voices = Vec::with_capacity(VOICES);
        for _ in 0..VOICES {
            let track = SpatialTrackBuilder::new().distances(SFX_REACH_M);
            voices.push(logged(
                manager.add_spatial_sub_track(&listener, origin, track),
            )?);
        }
        let mono = |k| sound(bank.sfx(k).iter().map(|s| Frame::from_mono(*s)).collect());
        tracing::info!(
            opened_ms = format!("{opened_ms:.1}"),
            synth_ms = format!("{synth_ms:.1}"),
            "audio ready"
        );
        Some(Self {
            manager,
            listener,
            listener_m: DVec3::ZERO,
            wind,
            rain,
            water,
            fire,
            hand,
            voices,
            next_voice: 0,
            sfx: SfxKind::ALL.map(mono).into(),
            jitter: Pcg32::from_seed(JITTER_SEED),
        })
    }

    fn update_listener(&mut self, pos_m: DVec3, forward: Vec3, up: Vec3) {
        self.listener_m = pos_m;
        self.listener
            .set_position(pos_m.as_vec3().to_array(), tween(LISTENER_TWEEN_S));
        if let Some(q) = ear_rotation(forward, up) {
            self.listener
                .set_orientation(q.to_array(), tween(LISTENER_TWEEN_S));
        }
    }

    fn update_ambience(&mut self, env: &AmbientAudio) {
        let distance = |at: Option<DVec3>| at.map(|p| p.distance(self.listener_m) as f32);
        let levels = AmbientLevels {
            wind_speed_m_s: env.wind_speed_m_s,
            rain_intensity: env.rain_intensity,
            underground: env.underground,
            water_distance_m: distance(env.water_m),
            fire_distance_m: distance(env.fire_m),
        };
        let gains = compute_ambient_gains(&levels);
        let (wind_hz, rain_hz) = outdoor_cutoffs_hz(&levels);
        let level = |kind: BedKind| BED_LEVEL[kind as usize];
        self.wind.set(gains.wind * level(BedKind::Wind), wind_hz);
        self.rain.set(gains.rain * level(BedKind::Rain), rain_hz);
        self.water
            .set(gains.water * level(BedKind::Water), env.water_m);
        self.fire.set(gains.fire * level(BedKind::Fire), env.fire_m);
    }

    fn play(&mut self, kind: SfxKind, pos_m: Option<DVec3>, gain: f32, pitch: f32, jitter: f32) {
        let mut around = |share: f32| 1.0 + share * (2.0 * self.jitter.next_f32() - 1.0);
        let rate = (pitch * around(jitter)).clamp(0.25, 4.0);
        let gain = gain.clamp(0.0, 1.5) * around(GAIN_JITTER);
        let sound = self.sfx[kind as usize]
            .volume(decibels(SFX_LEVEL * gain))
            .playback_rate(f64::from(rate))
            .start_time(START_DELAY);
        let played = match pos_m {
            None => self.hand.play(sound),
            Some(at) => {
                let voice = &mut self.voices[self.next_voice];
                self.next_voice = (self.next_voice + 1) % VOICES;
                voice.set_position(at.as_vec3().to_array(), tween(0.0));
                voice.play(sound)
            }
        };
        if let Err(e) = played {
            tracing::debug!(?kind, "sound dropped: {e}");
        }
    }

    /// `volume` 0 to 1 is squared, which is nearer to how loud it seems.
    fn set_volume(&mut self, volume: f32) {
        let level = decibels(volume * volume);
        self.manager.main_track().set_volume(level, tween(0.05));
    }
}

impl OutdoorBed {
    fn start<B: Backend>(manager: &mut AudioManager<B>, samples: &[f32]) -> Option<Self> {
        let mut builder = TrackBuilder::new().volume(Decibels::SILENCE);
        let filter = builder.add_effect(FilterBuilder::new());
        let mut track = logged(manager.add_sub_track(builder))?;
        // The right ear hears the loop half a turn later, which makes the sound wide.
        let half = samples.len() / 2;
        let late = samples[half..].iter().chain(&samples[..half]);
        let wide = samples.iter().zip(late).map(|(l, r)| Frame::new(*l, *r));
        let sound = logged(track.play(sound(wide.collect()).loop_region(0.0..)))?;
        Some(Self {
            track,
            filter,
            _sound: sound,
        })
    }

    fn set(&mut self, amplitude: f32, cutoff_hz: f32) {
        self.track
            .set_volume(decibels(amplitude), tween(BED_TWEEN_S));
        self.filter
            .set_cutoff(f64::from(cutoff_hz), tween(BED_TWEEN_S));
    }
}

impl PlacedBed {
    fn start<B: Backend>(
        manager: &mut AudioManager<B>,
        listener: &ListenerHandle,
        samples: &[f32],
    ) -> Option<Self> {
        // The gain falls with the distance already: the track only turns it to its direction.
        let builder = SpatialTrackBuilder::new()
            .volume(Decibels::SILENCE)
            .attenuation_function(None::<Easing>);
        let mut track = logged(manager.add_spatial_sub_track(listener, [0.0; 3], builder))?;
        let mono = samples.iter().map(|s| Frame::from_mono(*s)).collect();
        let sound = logged(track.play(sound(mono).loop_region(0.0..)))?;
        Some(Self {
            track,
            heard: false,
            _sound: sound,
        })
    }

    fn set(&mut self, amplitude: f32, at_m: Option<DVec3>) {
        self.track
            .set_volume(decibels(amplitude), tween(BED_TWEEN_S));
        if let Some(at) = at_m {
            let time_s = if self.heard { BED_TWEEN_S } else { 0.0 };
            self.track
                .set_position(at.as_vec3().to_array(), tween(time_s));
        }
        self.heard = at_m.is_some();
    }
}

fn logged<T, E: Display>(result: Result<T, E>) -> Option<T> {
    result
        .inspect_err(|e| tracing::warn!("running silently: {e}"))
        .ok()
}

fn sound(frames: Arc<[Frame]>) -> StaticSoundData {
    StaticSoundData {
        sample_rate: SAMPLE_RATE_HZ,
        frames,
        settings: StaticSoundSettings::new(),
        slice: None,
    }
}

fn tween(seconds: f32) -> Tween {
    Tween {
        duration: Duration::from_secs_f32(seconds),
        ..Tween::default()
    }
}

fn decibels(amplitude: f32) -> Decibels {
    if amplitude > 0.001 {
        Decibels(20.0 * amplitude.log10())
    } else {
        Decibels::SILENCE
    }
}

/// The rotation that turns -z ahead, y up and x to the right ear to a view along `forward`;
/// `None` for a view straight along `up`.
fn ear_rotation(forward: Vec3, up: Vec3) -> Option<Quat> {
    let ahead = forward.try_normalize()?;
    let right = ahead.cross(up).try_normalize()?;
    Some(Quat::from_mat3(&Mat3::from_cols(
        right,
        right.cross(ahead),
        -ahead,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use kira::backend::Renderer;
    use std::sync::{Mutex, PoisonError};

    /// The device of the tests: it renders into memory when asked.
    type Tap = Arc<Mutex<Option<Renderer>>>;
    struct TestBackend(Tap);

    impl Backend for TestBackend {
        type Settings = Option<Tap>;
        type Error = ();

        fn setup(tap: Self::Settings, _: usize) -> Result<(Self, u32), ()> {
            Ok((Self(tap.ok_or(())?), SAMPLE_RATE_HZ))
        }

        fn start(&mut self, renderer: Renderer) -> Result<(), ()> {
            *self.0.lock().unwrap_or_else(PoisonError::into_inner) = Some(renderer);
            Ok(())
        }
    }

    struct Rig {
        live: Live<TestBackend>,
        tap: Tap,
    }

    impl Rig {
        fn new() -> Self {
            let tap = Tap::default();
            let mut live = Live::open(Some(Arc::clone(&tap))).expect("the test device");
            live.set_volume(1.0);
            live.update_listener(DVec3::ZERO, Vec3::Z, Vec3::Y);
            let mut rig = Self { live, tap };
            rig.hear(0.2);
            rig
        }

        /// The levels (rms) of the left and the right ear over the next `seconds`.
        fn hear(&mut self, seconds: f32) -> (f32, f32) {
            let mut tap = self.tap.lock().expect("tap");
            let renderer = tap.as_mut().expect("started");
            let blocks = (seconds * SAMPLE_RATE_HZ as f32 / 512.0).ceil() as usize;
            let (mut sum, mut out) = ([0.0f32; 2], [0.0; 1024]);
            for _ in 0..blocks {
                renderer.on_start_processing();
                renderer.process(&mut out, 2);
                for frame in out.chunks(2) {
                    sum[0] += frame[0] * frame[0];
                    sum[1] += frame[1] * frame[1];
                }
            }
            let rms = sum.map(|s| (s / (blocks * 512) as f32).sqrt());
            (rms[0], rms[1])
        }

        fn ambience(&mut self, env: AmbientAudio) -> (f32, f32) {
            self.live.update_ambience(&env);
            self.hear(0.6);
            self.hear(1.0)
        }
    }

    #[test]
    fn a_disabled_engine_takes_every_call() {
        let mut e = AudioEngine::new(false);
        assert!(!e.is_live());
        e.update_listener(DVec3::new(1.0, f64::NAN, 3.0), Vec3::Y, Vec3::Y);
        e.update_ambience(AmbientAudio {
            wind_speed_m_s: 12.0,
            rain_intensity: 2.0,
            underground: -1.0,
            water_m: Some(DVec3::ONE),
            fire_m: None,
        });
        for kind in SfxKind::ALL {
            e.play_one_shot(kind, None, 1.0, 0.1);
            e.play_one_shot(kind, Some(DVec3::splat(1.0e9)), f32::NAN, -3.0);
        }
        e.set_master_volume(7.0);
        assert_eq!(e.master_volume(), 1.0);
        e.set_master_volume(f32::NAN);
        assert_eq!(e.master_volume(), 0.0);
        e.set_muted(true);
        assert!(e.is_muted());
    }

    #[test]
    fn a_device_that_does_not_open_leaves_the_game_silent() {
        assert!(Live::<TestBackend>::open(None).is_none());
    }

    #[test]
    fn one_shots_come_from_their_side_and_fade_with_distance() {
        let mut rig = Rig::new();
        assert_eq!(rig.hear(0.3), (0.0, 0.0), "quiet until something sounds");
        // Looking along +z, +x is on the left.
        let mut at = |x: f64, z: f64| {
            let place = Some(DVec3::new(x, 0.0, z));
            rig.live.play(SfxKind::ChopWood, place, 1.0, 1.0, 0.0);
            let heard = rig.hear(0.4);
            rig.hear(0.4);
            heard
        };
        let (left, right) = at(3.0, 0.0);
        assert!(left > 1.5 * right, "{left} {right}");
        let (left, right) = at(-3.0, 0.0);
        assert!(right > 1.5 * left, "{left} {right}");
        let (near, far, gone) = (at(0.0, 3.0).0, at(0.0, 20.0).0, at(0.0, 80.0).0);
        assert!(near > 4.0 * far && far > 0.0 && gone == 0.0, "{near} {far}");
        // More at once than there are voices, and one in the hand.
        for i in 0..3 * VOICES {
            let place = Some(DVec3::new(i as f64, 0.0, 5.0));
            rig.live.play(SfxKind::StepSoft, place, 1.0, 1.0, 0.1);
        }
        rig.live.play(SfxKind::WireClick, None, 1.0, 1.0, 0.1);
        assert!(rig.hear(0.3).0 > 0.0);
    }

    #[test]
    fn beds_follow_the_weather_the_shelter_and_the_volume() {
        let mut rig = Rig::new();
        let storm = AmbientAudio {
            wind_speed_m_s: 14.0,
            rain_intensity: 1.0,
            ..AmbientAudio::default()
        };
        let calm = rig.ambience(AmbientAudio::default());
        let open = rig.ambience(storm);
        let cave = rig.ambience(AmbientAudio {
            underground: 1.0,
            ..storm
        });
        assert!(open.0 > 4.0 * calm.0, "{open:?} {calm:?}");
        assert!(cave.0 < 0.2 * open.0, "{cave:?} {open:?}");
        // A stream on the right of a sheltered listener.
        let stream = rig.ambience(AmbientAudio {
            underground: 1.0,
            water_m: Some(DVec3::new(-3.0, 0.0, 0.0)),
            ..AmbientAudio::default()
        });
        assert!(stream.1 > 1.3 * stream.0, "{stream:?}");
        rig.live.set_volume(0.0);
        rig.hear(0.2);
        assert_eq!(rig.hear(0.5), (0.0, 0.0));
    }

    #[test]
    fn the_ears_turn_with_the_view() {
        let q = ear_rotation(Vec3::Z, Vec3::Y).expect("level");
        assert!((q * Vec3::NEG_Z - Vec3::Z).length() < 1e-5);
        assert!((q * Vec3::X - Vec3::NEG_X).length() < 1e-5);
        let down = ear_rotation(Vec3::new(0.0, -0.99, 0.1), Vec3::Y).expect("steep");
        assert!((down * Vec3::X - Vec3::NEG_X).length() < 1e-4);
        assert!(ear_rotation(Vec3::Y, Vec3::Y).is_none());
        assert!(ear_rotation(Vec3::ZERO, Vec3::Y).is_none());
    }
}
