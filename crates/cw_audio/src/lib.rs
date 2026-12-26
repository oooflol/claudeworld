//! Procedural spatial audio. [`synth`] computes every sound from noise and decaying tones (there
//! are no audio files), [`ambience`] turns the weather and the distances into the gains of the
//! looping beds, and [`AudioEngine`] plays both through `kira`, or stays silent.

pub mod ambience;
mod engine;
pub mod synth;

pub use ambience::{AmbientGains, AmbientLevels, compute_ambient_gains};
pub use engine::{AmbientAudio, AudioEngine};
pub use synth::{BedKind, SfxKind, SoundBank};
