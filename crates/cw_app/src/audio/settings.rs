//! The volume and the mute toggle in `audio_settings.ron` in the world directory.

use crate::world_files;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// The save next to the world's other files.
pub const SAVE_FILE: &str = "audio_settings.ron";
const VERSION: u32 = 1;
/// Frames without a change after which one is written: a dragged slider is written once.
const SETTLE_FRAMES: u32 = 60;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Saved {
    version: u32,
    /// Master volume, 0 to 1.
    volume: f32,
    muted: bool,
}

/// The settings and the file they are kept in.
pub struct SettingsFile {
    path: PathBuf,
    now: Saved,
    /// Frames until a change is written (`None`: the file is up to date).
    due: Option<u32>,
}

impl SettingsFile {
    /// The settings saved in `dir`, or `default` (volume, muted).
    pub fn open(dir: &Path, default: (f32, bool)) -> Self {
        let path = dir.join(SAVE_FILE);
        let mut now = Saved {
            version: VERSION,
            volume: default.0,
            muted: default.1,
        };
        world_files::load_or_set_aside(&path, |text| {
            now = read(text)?;
            Ok(())
        });
        Self {
            path,
            now,
            due: None,
        }
    }

    /// Volume and mute.
    pub fn get(&self) -> (f32, bool) {
        (self.now.volume, self.now.muted)
    }

    /// Takes the settings over; a change is written once it has settled.
    pub fn set(&mut self, volume: f32, muted: bool) {
        if self.get() != (volume, muted) {
            self.now = Saved {
                volume,
                muted,
                ..self.now
            };
            self.due = Some(SETTLE_FRAMES);
        }
    }

    /// One frame.
    pub fn frame(&mut self) {
        match self.due {
            Some(0) => self.save(),
            Some(left) => self.due = Some(left - 1),
            None => {}
        }
    }

    /// Writes a change that waits.
    pub fn save(&mut self) {
        if self.due.take().is_none() {
            return;
        }
        let text = ron::to_string(&self.now).map_err(Into::into);
        if let Err(e) = text.and_then(|text| world_files::write(&self.path, &text)) {
            tracing::error!("cannot save {}: {e:#}", self.path.display());
        }
    }
}

fn read(text: &str) -> Result<Saved> {
    let saved: Saved = ron::from_str(text)?;
    ensure!(
        saved.version <= VERSION,
        "version {} is newer than this build ({VERSION})",
        saved.version
    );
    ensure!(
        (0.0..=1.0).contains(&saved.volume),
        "a volume of {}",
        saved.volume
    );
    Ok(saved)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::GameAudio;
    use crate::world_files::test_dir;
    use cw_data::MaterialRegistry;
    use cw_ui::SoundSettings;
    use std::sync::Arc;

    const DEFAULT: (f32, bool) = (0.7, false);

    #[test]
    fn volume_and_mute_survive_a_restart_and_are_written_once_they_settle() {
        let dir = test_dir("audio_settings");
        let mut file = SettingsFile::open(&dir, DEFAULT);
        assert_eq!(file.get(), DEFAULT);
        file.set(DEFAULT.0, DEFAULT.1);
        file.save();
        assert!(!dir.join(SAVE_FILE).exists(), "nothing changed");
        for step in 1..=5 {
            file.set(0.7 - 0.1 * step as f32, step == 5);
            file.frame();
            assert!(!dir.join(SAVE_FILE).exists(), "still dragging");
        }
        let set = file.get();
        for _ in 0..=SETTLE_FRAMES {
            file.frame();
        }
        assert_eq!(SettingsFile::open(&dir, DEFAULT).get(), set);
        assert!(set.1 && (set.0 - 0.2).abs() < 1e-6);
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn a_broken_file_is_set_aside() {
        let dir = test_dir("audio_settings_bad");
        for text in ["(vol", "(version:1,volume:7.0,muted:false)"] {
            std::fs::write(dir.join(SAVE_FILE), text).expect("write");
            assert_eq!(SettingsFile::open(&dir, DEFAULT).get(), DEFAULT);
            assert!(!dir.join(SAVE_FILE).exists());
            assert!(dir.join("audio_settings.ron.bad").exists());
        }
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn a_run_without_sound_is_silent_and_leaves_the_file_alone() {
        let dir = test_dir("audio_settings_mute");
        let text = "(version:1,volume:0.9,muted:false)";
        std::fs::write(dir.join(SAVE_FILE), text).expect("write");
        let registry = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
        let mut audio = GameAudio::new(registry, false, Some(&dir));
        assert!(!audio.settings().available);
        audio.apply(&SoundSettings {
            volume: 0.1,
            muted: true,
            available: false,
        });
        audio.save();
        let kept = std::fs::read_to_string(dir.join(SAVE_FILE));
        assert_eq!(kept.expect("file"), text);
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }
}
