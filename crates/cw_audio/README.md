# cw_audio

Procedural spatial audio. Every sound is computed at startup from seeded noise and decaying tones; there are no audio files. The crate knows nothing of materials, weather or machines: `cw_app` decides what sounds and passes plain values.

**Public API**
- `AudioEngine::new(enabled)`: opens the default output device. Disabled, or when the device fails (logged), every call is a no-op and `is_live()` is false.
  - `update_listener(position_m, forward, up)` and `update_ambience(AmbientAudio, dt_s)`, once per frame.
  - `play_one_shot(kind, position_m, gain, pitch_jitter)` and `play_pitched(..)`: a sound in the world, or in the player's hands without a position.
  - `set_master_volume`, `set_muted` and their getters.
- `SoundBank`, `BedKind` (looping wind, rain, water, fire, leaves, crickets), `SfxKind` (steps, digging, chopping, sculpting, wiring, machines, sizzling food, birds, owl, cave drips).
- `compute_ambient_gains(&AmbientLevels) -> AmbientGains`: pure mixing of the beds from the weather, the sun, the foliage, the air temperature and the shelter.
- `AmbientScheduler::step(dt_s, &AmbientLevels) -> Option<AmbientCall>`: when a bird (day, woodland), an owl (night, woodland) or a drip (cave) is heard, from where, how loud and how high. The same seed and steps give the same calls. A muted engine does not step it.

Same build, same samples: the synthesis has fixed seeds and reads no clock. Tests run against an in-memory backend and open no device.

**Dependencies.** `cw_core` (random numbers, vectors), `kira` (mixer, `cpal` output), `tracing`.
