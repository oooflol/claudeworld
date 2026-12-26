//! Procedural spatial audio. [`synth`] computes every sound from noise and decaying tones (there
//! are no audio files), [`ambience`] turns the weather and the distances into the gains of the
//! looping beds, [`scheduler`] decides when birds, owls and dripping caves are heard, and
//! [`AudioEngine`] plays it all through `kira`, or stays silent.

pub mod ambience;
mod engine;
pub mod scheduler;
pub mod synth;

pub use ambience::{AmbientGains, AmbientLevels, compute_ambient_gains};
pub use engine::{AmbientAudio, AudioEngine};
pub use scheduler::{AmbientCall, AmbientScheduler};
pub use synth::{BedKind, SfxKind, SoundBank};
