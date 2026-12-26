//! The sound bank: every sound of the game computed at startup from seeded noise and decaying
//! tones, mono at [`SAMPLE_RATE_HZ`]. The same build gives the same samples every time.

use cw_core::rng::{Pcg32, derive_seed};
use std::f32::consts::TAU;

/// Sample rate of every buffer, Hz.
pub const SAMPLE_RATE_HZ: u32 = 44_100;
const RATE: f32 = SAMPLE_RATE_HZ as f32;
/// Largest sample of every buffer.
pub const PEAK: f32 = 0.9;
/// Length of the beds, s, and of the crossfade that closes their loop.
const BED_S: f32 = 3.0;
const CROSSFADE_S: f32 = 0.25;
/// Fades at the ends of the one-shots, s.
const FADE_IN_S: f32 = 0.001;
const FADE_OUT_S: f32 = 0.02;
const SEED: u64 = 0x6377_5f61_7564_696f;

/// A looping ambient sound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BedKind {
    /// Breezy rush.
    Wind,
    /// Patter of drops.
    Rain,
    /// Bubbling stream.
    Water,
    /// Rumble and crackle of a hearth.
    Fire,
}

impl BedKind {
    /// Every bed, in the order of the enum.
    pub const ALL: [Self; 4] = [Self::Wind, Self::Rain, Self::Water, Self::Fire];
}

/// A short sound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SfxKind {
    /// Step on grass, soil or moss.
    StepSoft,
    /// Step on rock or metal.
    StepHard,
    /// Step on wood.
    StepWood,
    /// Step in snow.
    StepSnow,
    /// Step in shallow water.
    StepWater,
    /// Shovelling loose ground.
    DigSoft,
    /// Pick on rock.
    DigHard,
    /// Axe in wood.
    ChopWood,
    /// A tree creaks and hits the ground.
    TreeFall,
    /// Leaves rustle under a picking hand.
    HarvestRustle,
    /// A micro-voxel is set.
    SculptAdd,
    /// A micro-voxel is chipped off.
    SculptCarve,
    /// A wire snaps onto a terminal.
    WireClick,
    /// A knife switch falls shut or open.
    SwitchSnap,
    /// A fuse blows.
    FusePop,
    /// A tool snaps.
    ToolBreak,
    /// A machine is set down.
    MachinePlace,
    /// Food hisses on a fire.
    Sizzle,
}

impl SfxKind {
    /// Every one-shot, in the order of the enum.
    pub const ALL: [Self; 18] = [
        Self::StepSoft,
        Self::StepHard,
        Self::StepWood,
        Self::StepSnow,
        Self::StepWater,
        Self::DigSoft,
        Self::DigHard,
        Self::ChopWood,
        Self::TreeFall,
        Self::HarvestRustle,
        Self::SculptAdd,
        Self::SculptCarve,
        Self::WireClick,
        Self::SwitchSnap,
        Self::FusePop,
        Self::ToolBreak,
        Self::MachinePlace,
        Self::Sizzle,
    ];
}

/// Every sound of the game.
pub struct SoundBank {
    beds: Vec<Vec<f32>>,
    sfx: Vec<Vec<f32>>,
}

impl SoundBank {
    /// Synthesizes everything.
    pub fn generate() -> Self {
        Self {
            beds: BedKind::ALL.map(bed).into(),
            sfx: SfxKind::ALL.map(one_shot).into(),
        }
    }

    /// The samples of a bed: they loop without a seam.
    pub fn bed(&self, kind: BedKind) -> &[f32] {
        &self.beds[kind as usize]
    }

    /// The samples of a one-shot.
    pub fn sfx(&self, kind: SfxKind) -> &[f32] {
        &self.sfx[kind as usize]
    }
}

fn samples(seconds: f32) -> usize {
    (seconds * RATE) as usize
}

/// A one-pole low-pass filter; what it takes away is the high-pass.
#[derive(Clone, Copy)]
struct Pole {
    share: f32,
    low: f32,
}

impl Pole {
    fn new(cutoff_hz: f32) -> Self {
        Self {
            share: 1.0 - (-TAU * cutoff_hz / RATE).exp(),
            low: 0.0,
        }
    }

    fn low(&mut self, x: f32) -> f32 {
        self.low += self.share * (x - self.low);
        self.low
    }

    fn high(&mut self, x: f32) -> f32 {
        x - self.low(x)
    }
}

/// Noise between two frequencies.
struct Band {
    high: [Pole; 2],
    low: [Pole; 2],
}

impl Band {
    fn new((from_hz, to_hz): (f32, f32)) -> Self {
        Self {
            high: [Pole::new(from_hz); 2],
            low: [Pole::new(to_hz); 2],
        }
    }

    fn next(&mut self, rng: &mut Pcg32) -> f32 {
        let mut x = white(rng);
        for p in &mut self.low {
            x = p.low(x);
        }
        for p in &mut self.high {
            x = p.high(x);
        }
        x
    }
}

fn white(rng: &mut Pcg32) -> f32 {
    2.0 * rng.next_f32() - 1.0
}

/// A number between `lo` and `hi`.
fn between(rng: &mut Pcg32, (lo, hi): (f32, f32)) -> f32 {
    lo + (hi - lo) * rng.next_f32()
}

/// A buffer that sounds are added to. In a loop, what runs over the end goes on at the start.
struct Mixer {
    out: Vec<f32>,
    looped: bool,
    rng: Pcg32,
}

/// When a sound starts, how fast it rises and dies away (time constant), all s, and its gain.
#[derive(Clone, Copy)]
struct Hit {
    at_s: f32,
    rise_s: f32,
    decay_s: f32,
    gain: f32,
}

/// A hit that starts at once.
fn hit(decay_s: f32, gain: f32) -> Hit {
    Hit {
        at_s: 0.0,
        rise_s: 0.001,
        decay_s,
        gain,
    }
}

impl Hit {
    fn at(self, at_s: f32) -> Self {
        Self { at_s, ..self }
    }

    fn rise(self, rise_s: f32) -> Self {
        Self { rise_s, ..self }
    }
}

impl Mixer {
    fn new(seconds: f32, looped: bool, rng: Pcg32) -> Self {
        Self {
            out: vec![0.0; samples(seconds)],
            looped,
            rng,
        }
    }

    /// Adds `source` (called with the time since the hit, s) under the envelope of `h`.
    fn add(&mut self, h: Hit, mut source: impl FnMut(f32, &mut Pcg32) -> f32) {
        let (start, len) = (samples(h.at_s), self.out.len());
        // After seven time constants a sound is 60 dB down.
        let mut n = samples(h.rise_s + 7.0 * h.decay_s).min(len);
        if !self.looped {
            n = n.min(len.saturating_sub(start));
        }
        let keep = (-1.0 / (h.decay_s * RATE)).exp();
        let mut level = h.gain;
        for i in 0..n {
            let t = i as f32 / RATE;
            let rise = (t / h.rise_s).min(1.0);
            if rise >= 1.0 {
                level *= keep;
            }
            self.out[(start + i) % len] += level * rise * source(t, &mut self.rng);
        }
    }

    /// A burst of noise between two frequencies.
    fn noise(&mut self, h: Hit, band_hz: (f32, f32)) {
        let mut band = Band::new(band_hz);
        self.add(h, |_, rng| band.next(rng));
    }

    /// A tone that glides from one frequency to another within its time constant.
    fn tone(&mut self, h: Hit, (from_hz, to_hz): (f32, f32)) {
        let mut phase = 0.0f32;
        self.add(h, |t, _| {
            let hz = from_hz + (to_hz - from_hz) * (t / h.decay_s).min(1.0);
            phase = (phase + hz / RATE).fract();
            (TAU * phase).sin()
        });
    }

    /// The modes of a struck body: tones at `ratios` of `base_hz`, the higher the shorter.
    fn ring(&mut self, h: Hit, base_hz: f32, ratios: &[f32]) {
        for (k, ratio) in ratios.iter().enumerate() {
            let share = 1.0 / (k + 1) as f32;
            let mode = Hit {
                decay_s: h.decay_s * share.sqrt(),
                gain: h.gain * share,
                ..h
            };
            self.tone(mode, (base_hz * ratio, base_hz * ratio));
        }
    }

    /// `count` short bursts of noise at random times within `span_s`.
    fn grains(&mut self, count: u32, span_s: (f32, f32), h: Hit, band_hz: (f32, f32)) {
        for _ in 0..count {
            let at_s = between(&mut self.rng, span_s);
            let gain = h.gain * between(&mut self.rng, (0.3, 1.0));
            let decay_s = h.decay_s * between(&mut self.rng, (0.5, 1.5));
            let grain = Hit {
                at_s,
                gain,
                decay_s,
                ..h
            };
            self.noise(grain, band_hz);
        }
    }

    /// The buffer without its offset, scaled to [`PEAK`].
    fn normalized(mut self) -> Vec<f32> {
        let n = self.out.len().max(1) as f32;
        let mean = self.out.iter().sum::<f32>() / n;
        self.out.iter_mut().for_each(|s| *s -= mean);
        let peak = self.out.iter().fold(0.0f32, |p, s| p.max(s.abs()));
        let gain = PEAK / peak.max(1.0e-6);
        self.out.iter_mut().for_each(|s| *s *= gain);
        self.out
    }

    /// The finished one-shot, faded at both ends.
    fn finish(self) -> Vec<f32> {
        let mut out = self.normalized();
        let n = out.len();
        for (i, s) in out.iter_mut().enumerate() {
            let fade_in = i as f32 / (FADE_IN_S * RATE);
            let fade_out = (n - 1 - i) as f32 / (FADE_OUT_S * RATE);
            *s *= fade_in.min(fade_out).min(1.0);
        }
        out
    }
}

/// `len` samples of `next`, crossfaded so that the last runs on into the first.
fn looped(len: usize, mut next: impl FnMut() -> f32) -> Vec<f32> {
    let fade = samples(CROSSFADE_S).min(len);
    let mut out: Vec<f32> = (0..len).map(|_| next()).collect();
    for (i, s) in out.iter_mut().take(fade).enumerate() {
        // Equal power, for noise that does not correlate.
        let (into, out_of) = (0.25 * TAU * i as f32 / fade as f32).sin_cos();
        *s = *s * into + next() * out_of;
    }
    out
}

fn bed(kind: BedKind) -> Vec<f32> {
    let mut rng = Pcg32::from_seed(derive_seed(SEED, &[0, kind as u64]));
    let mut m = Mixer::new(BED_S, true, rng.clone());
    let len = m.out.len();
    // Slow swells that close with the loop: whole cycles per loop.
    let swell = |i: usize, cycles: f32| (TAU * cycles * i as f32 / len as f32).sin();
    match kind {
        BedKind::Wind => {
            // Pink noise: three poles an octave or two apart, with the top taken off.
            let mut poles = [40.0, 250.0, 1_600.0].map(Pole::new);
            let (mut top, mut floor) = (Pole::new(1_200.0), Pole::new(60.0));
            m.out = looped(len, || {
                let x = white(&mut rng);
                let [a, b, c] = &mut poles;
                let pink = 6.0 * a.low(x) + 2.0 * b.low(x) + 0.5 * c.low(x);
                floor.high(top.low(pink))
            });
            for (i, s) in m.out.iter_mut().enumerate() {
                *s *= 1.0 + 0.25 * swell(i, 1.0) + 0.15 * swell(i, 3.0);
            }
        }
        BedKind::Rain => {
            let mut hiss = Band::new((1_800.0, 9_000.0));
            m.out = looped(len, || 0.35 * hiss.next(&mut rng));
            m.grains(700, (0.0, BED_S), hit(0.004, 0.8), (1_500.0, 7_000.0));
            for _ in 0..160 {
                let at_s = between(&mut m.rng, (0.0, BED_S));
                let hz = between(&mut m.rng, (1_800.0, 4_200.0));
                let gain = between(&mut m.rng, (0.02, 0.1));
                m.tone(hit(0.005, gain).at(at_s), (hz, 0.8 * hz));
            }
        }
        BedKind::Water => {
            let mut flow = Band::new((220.0, 900.0));
            m.out = looped(len, || 0.8 * flow.next(&mut rng));
            for (i, s) in m.out.iter_mut().enumerate() {
                *s *= 1.0 + 0.2 * swell(i, 2.0) + 0.15 * swell(i, 5.0);
            }
            // A bubble sings higher as it closes.
            for _ in 0..70 {
                let at_s = between(&mut m.rng, (0.0, BED_S));
                let hz = between(&mut m.rng, (380.0, 1_150.0));
                let decay_s = between(&mut m.rng, (0.012, 0.04));
                let gain = between(&mut m.rng, (0.04, 0.16));
                m.tone(hit(decay_s, gain).at(at_s).rise(0.004), (hz, 1.5 * hz));
            }
        }
        BedKind::Fire => {
            let mut rumble = Band::new((35.0, 170.0));
            m.out = looped(len, || 4.0 * rumble.next(&mut rng));
            for (i, s) in m.out.iter_mut().enumerate() {
                *s *= 1.0 + 0.2 * swell(i, 2.0) + 0.1 * swell(i, 7.0);
            }
            m.grains(26, (0.0, BED_S), hit(0.004, 1.1), (900.0, 6_000.0));
            m.grains(60, (0.0, BED_S), hit(0.002, 0.4), (2_000.0, 8_000.0));
        }
    }
    m.normalized()
}

fn one_shot(kind: SfxKind) -> Vec<f32> {
    let rng = Pcg32::from_seed(derive_seed(SEED, &[1, kind as u64]));
    let new = |seconds| Mixer::new(seconds, false, rng.clone());
    let mut m;
    match kind {
        SfxKind::StepSoft => {
            m = new(0.2);
            m.tone(hit(0.03, 0.5).rise(0.006), (95.0, 60.0));
            m.noise(hit(0.035, 1.2).rise(0.008), (120.0, 900.0));
            m.grains(8, (0.02, 0.1), hit(0.006, 0.4), (800.0, 3_500.0));
        }
        SfxKind::StepHard => {
            m = new(0.16);
            m.tone(hit(0.02, 0.5), (170.0, 110.0));
            m.noise(hit(0.008, 1.3), (700.0, 5_000.0));
            m.noise(hit(0.02, 0.5).at(0.035), (1_200.0, 6_000.0));
        }
        SfxKind::StepWood => {
            m = new(0.24);
            m.ring(hit(0.045, 0.8), 145.0, &[1.0, 2.3, 3.9]);
            m.noise(hit(0.012, 0.8), (250.0, 2_200.0));
        }
        SfxKind::StepSnow => {
            m = new(0.3);
            m.noise(hit(0.06, 0.7).rise(0.03), (200.0, 1_400.0));
            m.grains(45, (0.01, 0.19), hit(0.005, 0.9), (900.0, 4_200.0));
        }
        SfxKind::StepWater => {
            m = new(0.42);
            m.noise(hit(0.07, 1.0).rise(0.012), (350.0, 3_200.0));
            for (at_s, hz) in [(0.05, 520.0), (0.11, 760.0), (0.17, 610.0), (0.24, 900.0)] {
                m.tone(hit(0.022, 0.28).at(at_s).rise(0.004), (hz, 1.5 * hz));
            }
        }
        SfxKind::DigSoft => {
            m = new(0.3);
            m.tone(hit(0.04, 0.6).rise(0.004), (110.0, 65.0));
            m.noise(hit(0.06, 1.0).rise(0.02), (250.0, 2_400.0));
            m.grains(18, (0.08, 0.22), hit(0.006, 0.5), (600.0, 3_500.0));
        }
        SfxKind::DigHard => {
            m = new(0.35);
            m.ring(hit(0.07, 0.35), 1_900.0, &[1.0, 1.52, 2.37, 3.1]);
            m.noise(hit(0.007, 1.3), (900.0, 8_000.0));
            m.tone(hit(0.025, 0.4), (210.0, 140.0));
            m.grains(9, (0.05, 0.22), hit(0.004, 0.35), (1_500.0, 6_000.0));
        }
        SfxKind::ChopWood => {
            m = new(0.32);
            m.ring(hit(0.06, 1.0), 185.0, &[1.0, 2.1, 3.4, 5.2]);
            m.noise(hit(0.01, 1.2), (400.0, 4_000.0));
        }
        SfxKind::TreeFall => {
            m = new(0.6);
            // The creak: fibres that let go ever faster, on a tone that sinks.
            let mut at_s = 0.0;
            while at_s < 0.34 {
                m.ring(
                    hit(0.012, 0.35).at(at_s),
                    330.0 - 350.0 * at_s,
                    &[1.0, 2.7, 4.1],
                );
                at_s += 0.034 - 0.06 * at_s;
            }
            m.tone(hit(0.07, 1.3).at(0.36).rise(0.004), (75.0, 38.0));
            m.noise(hit(0.05, 1.5).at(0.36).rise(0.004), (60.0, 1_100.0));
            m.grains(25, (0.38, 0.56), hit(0.008, 0.3), (1_000.0, 5_000.0));
        }
        SfxKind::HarvestRustle => {
            m = new(0.42);
            m.noise(hit(0.08, 0.25).rise(0.06), (1_800.0, 6_500.0));
            m.grains(50, (0.0, 0.34), hit(0.007, 0.6), (1_600.0, 7_000.0));
        }
        SfxKind::SculptAdd => {
            m = new(0.08);
            m.tone(hit(0.012, 0.8), (620.0, 480.0));
            m.noise(hit(0.004, 0.5), (800.0, 5_000.0));
        }
        SfxKind::SculptCarve => {
            m = new(0.13);
            m.noise(hit(0.008, 1.0), (1_600.0, 8_000.0));
            m.ring(hit(0.015, 0.3), 2_300.0, &[1.0, 1.6]);
            m.grains(6, (0.02, 0.09), hit(0.003, 0.5), (2_000.0, 8_000.0));
        }
        SfxKind::WireClick => {
            m = new(0.12);
            m.ring(hit(0.018, 0.4), 3_100.0, &[1.0, 1.47]);
            m.noise(hit(0.002, 1.0), (1_500.0, 9_000.0));
            m.noise(hit(0.002, 0.7).at(0.028), (1_500.0, 9_000.0));
        }
        SfxKind::SwitchSnap => {
            m = new(0.2);
            m.noise(hit(0.004, 0.6), (900.0, 6_000.0));
            m.noise(hit(0.007, 1.6).at(0.03), (500.0, 7_000.0));
            m.ring(hit(0.03, 0.4).at(0.03), 1_250.0, &[1.0, 1.9, 2.8]);
            m.tone(hit(0.02, 0.5).at(0.03), (240.0, 160.0));
        }
        SfxKind::FusePop => {
            m = new(0.3);
            m.noise(hit(0.012, 1.8), (400.0, 12_000.0));
            m.tone(hit(0.03, 0.8), (420.0, 90.0));
            m.grains(30, (0.02, 0.24), hit(0.002, 0.7), (3_000.0, 11_000.0));
        }
        SfxKind::ToolBreak => {
            m = new(0.38);
            m.noise(hit(0.006, 1.4), (600.0, 7_000.0));
            m.ring(hit(0.035, 0.7), 270.0, &[1.0, 2.6, 4.3]);
            m.noise(hit(0.01, 0.9).at(0.045), (500.0, 5_000.0));
            m.grains(14, (0.07, 0.3), hit(0.006, 0.5), (900.0, 5_000.0));
        }
        SfxKind::MachinePlace => {
            m = new(0.5);
            m.tone(hit(0.08, 1.4).rise(0.004), (85.0, 42.0));
            m.noise(hit(0.03, 1.2), (80.0, 900.0));
            m.ring(hit(0.05, 0.2), 410.0, &[1.0, 1.7, 2.9]);
        }
        SfxKind::Sizzle => {
            m = new(0.6);
            // Steam that swells and dies away, with fat spitting in it.
            m.noise(hit(0.13, 0.7).rise(0.05), (2_600.0, 9_500.0));
            m.grains(60, (0.03, 0.5), hit(0.003, 0.7), (3_200.0, 11_000.0));
        }
    }
    m.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(s: &[f32]) -> f32 {
        (s.iter().map(|x| x * x).sum::<f32>() / s.len() as f32).sqrt()
    }

    fn largest_step(s: &[f32]) -> f32 {
        s.windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn every_sound_is_audible_bounded_and_as_long_as_it_should_be() {
        let bank = SoundBank::generate();
        let beds = BedKind::ALL.map(|k| (format!("{k:?}"), bank.bed(k), (2.0, 4.0)));
        let sfx = SfxKind::ALL.map(|k| (format!("{k:?}"), bank.sfx(k), (0.06, 0.6)));
        for (name, s, (shortest, longest)) in beds.into_iter().chain(sfx) {
            let seconds = s.len() as f32 / RATE;
            assert!((shortest..=longest).contains(&seconds), "{name}: {seconds}");
            assert!(s.iter().all(|x| x.is_finite() && x.abs() <= 0.95), "{name}");
            // Well above the noise floor, and not one lonely peak.
            assert!(rms(s) > 0.02, "{name}: rms {}", rms(s));
        }
    }

    #[test]
    fn synthesis_repeats_bit_for_bit_and_no_two_sounds_are_the_same() {
        let bits = |b: &SoundBank| -> Vec<Vec<u32>> {
            let all = b.beds.iter().chain(&b.sfx);
            all.map(|s| s.iter().map(|x| x.to_bits()).collect())
                .collect()
        };
        let first = bits(&SoundBank::generate());
        assert_eq!(first, bits(&SoundBank::generate()));
        for (i, a) in first.iter().enumerate() {
            assert!(first[i + 1..].iter().all(|b| a != b));
        }
    }

    #[test]
    fn one_shots_start_and_end_in_silence_and_loops_have_no_seam() {
        let bank = SoundBank::generate();
        for k in SfxKind::ALL {
            let s = bank.sfx(k);
            assert_eq!((s[0], s[s.len() - 1]), (0.0, 0.0), "{k:?}");
            assert!(rms(&s[s.len() - 60..]) < 0.01, "{k:?} is cut off");
        }
        for k in BedKind::ALL {
            let s = bank.bed(k);
            let seam = (s[0] - s[s.len() - 1]).abs();
            assert!(seam <= largest_step(s), "{k:?}: {seam}");
            // The crossfade neither dips nor swells.
            let half = samples(0.5 * CROSSFADE_S);
            let share = rms(&s[half / 2..half * 3 / 2]) / rms(s);
            assert!((0.5..1.8).contains(&share), "{k:?}: {share}");
        }
    }
}
