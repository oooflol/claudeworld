//! The sound of the game: what happened in a frame, as [`Cue`]s of the tools and the player's
//! steps, and the weather, water and fire around the camera go to the `cw_audio` engine. Scripted
//! runs, `--mute` and `CW_MUTE` keep the audio device closed; everything here then runs silently.

mod settings;
mod surface;
mod surroundings;

use crate::sim_industry::{IndustryTool, corner_m, ember_temp_k, size_m};
use cw_audio::{AmbientAudio, AudioEngine, SfxKind};
use cw_core::glam::{DVec3, Vec3};
use cw_core::ids::MaterialId;
use cw_data::MaterialRegistry;
use cw_sim::SoilMoisture;
use cw_ui::SoundSettings;
use cw_voxel::VoxelWorld;
use settings::SettingsFile;
use std::path::Path;
use std::sync::Arc;
pub use surface::Surface;
use surroundings::Surroundings;

/// Environment variable that keeps the game silent when it is set.
pub const MUTE_ENV: &str = "CW_MUTE";
/// A machine burns audibly above this temperature, K.
const BURNING_K: f32 = 600.0;
/// Pitch changes of the one-shots (a share).
const PITCH_JITTER: f32 = 0.07;
/// Loudness of a step, and loudness and pitch of one in a sprint.
const WALK_GAIN: f32 = 0.55;
const SPRINT_GAIN: f32 = 0.9;
const SPRINT_PITCH: f32 = 1.1;
/// Feet immersed by this share of the body splash.
const WET_IMMERSION: f32 = 0.015;
/// Snow cover from which the ground crunches, and the shelter under which none lies.
const SNOWY_COVER: f32 = 0.35;
const SHELTERED: f32 = 0.5;

/// A sound that something in the game asks for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cue {
    /// The sound.
    pub kind: SfxKind,
    /// Where, world metres (`None`: in the player's hands).
    pub at_m: Option<DVec3>,
    /// Loudness, 1 for the plain sound.
    pub gain: f32,
    /// Pitch, 1 for the plain sound.
    pub pitch: f32,
}

impl Cue {
    /// A sound in the player's hands.
    pub fn hand(kind: SfxKind) -> Self {
        Self {
            kind,
            at_m: None,
            gain: 1.0,
            pitch: 1.0,
        }
    }

    /// A sound in the world.
    pub fn at(kind: SfxKind, at_m: DVec3) -> Self {
        Self {
            at_m: Some(at_m),
            ..Self::hand(kind)
        }
    }

    /// A stroke that digs or cuts `material` (`None`: nothing to hear).
    pub fn stroke(registry: &MaterialRegistry, material: MaterialId) -> Option<Self> {
        let surface = Surface::of(registry.get(material)?);
        Some(Self::hand(surface.dig()))
    }

    /// A loose piece of `material` lifted off the ground: its stroke, softer and higher.
    pub fn pickup(registry: &MaterialRegistry, material: MaterialId) -> Option<Self> {
        Some(Self {
            gain: 0.5,
            pitch: 1.2,
            ..Self::stroke(registry, material)?
        })
    }
}

/// A foot that came down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Step {
    /// What it stands on.
    pub material: MaterialId,
    /// Immersed share of the body.
    pub immersion: f32,
    /// Height of the feet, world metres.
    pub feet_y_m: f64,
    /// The player sprints.
    pub sprinting: bool,
}

/// The weather at the camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outdoors {
    /// Wind near the ground, m/s.
    pub wind_speed_m_s: f32,
    /// Rain, 0 to 1.
    pub rain_intensity: f32,
    /// Snow cover, 0 to 1.
    pub snow_cover: f32,
    /// World height above which snow lies in any weather, m.
    pub snow_line_y_m: f32,
    /// Height of the drawn sun over the horizon, degrees.
    pub sun_elevation_deg: f32,
    /// Air temperature, deg C.
    pub temperature_c: f32,
}

/// The audio of the app.
pub struct GameAudio {
    engine: AudioEngine,
    registry: Arc<MaterialRegistry>,
    surroundings: Surroundings,
    /// Where the volume and the mute toggle are kept.
    file: Option<SettingsFile>,
}

impl GameAudio {
    /// Opens the audio device if `enabled`, with the volume and the mute toggle saved in the
    /// world directory `dir`. A run without sound (`--mute`) leaves the saved settings alone.
    pub fn new(registry: Arc<MaterialRegistry>, enabled: bool, dir: Option<&Path>) -> Self {
        let mut engine = AudioEngine::new(enabled);
        let file = dir.filter(|_| enabled).map(|dir| {
            let default = (engine.master_volume(), engine.is_muted());
            let file = SettingsFile::open(dir, default);
            let (volume, muted) = file.get();
            engine.set_master_volume(volume);
            engine.set_muted(muted);
            file
        });
        Self {
            engine,
            surroundings: Surroundings::new(&registry),
            registry,
            file,
        }
    }

    /// Writes changed settings now (at the end of the game).
    pub fn save(&mut self) {
        if let Some(file) = &mut self.file {
            file.save();
        }
    }

    /// The part of a frame that needs the world: looks for shelter, foliage and water around the ears.
    pub fn look_around(
        &mut self,
        world: &VoxelWorld,
        water: Option<&dyn SoilMoisture>,
        ears_m: DVec3,
    ) {
        if self.engine.is_live() {
            self.surroundings.update(world, water, ears_m);
        }
    }

    /// Plays a frame seen from `ears_m` along `forward`: the beds follow `outdoors` and the
    /// burning machines, the `step` and the `cues` sound, and the wildlife calls now and then
    /// (`dt_s`: the time since the last frame, s).
    pub fn frame(
        &mut self,
        (ears_m, forward): (DVec3, Vec3),
        outdoors: &Outdoors,
        industry: Option<&IndustryTool>,
        step: Option<Step>,
        cues: &[Cue],
        dt_s: f32,
    ) {
        if let Some(file) = &mut self.file {
            file.frame();
        }
        if !self.engine.is_live() {
            return;
        }
        self.engine.update_listener(ears_m, forward, Vec3::Y);
        let env = AmbientAudio {
            wind_speed_m_s: outdoors.wind_speed_m_s,
            rain_intensity: outdoors.rain_intensity,
            underground: self.surroundings.underground,
            water_m: self.surroundings.water_m,
            fire_m: industry.and_then(|i| nearest_fire(i, ears_m)),
            sun_elevation_deg: outdoors.sun_elevation_deg,
            canopy_cover: self.surroundings.canopy_cover,
            temperature_c: outdoors.temperature_c,
        };
        self.engine.update_ambience(env, dt_s);
        let sheltered = self.surroundings.underground > SHELTERED;
        let step = step.and_then(|s| step_cue(&self.registry, &s, outdoors, sheltered));
        for cue in step.iter().chain(&one_of_each(cues)) {
            self.engine
                .play_pitched(cue.kind, cue.at_m, cue.gain, cue.pitch, PITCH_JITTER);
        }
    }

    /// What the controls card shows.
    pub fn settings(&self) -> SoundSettings {
        SoundSettings {
            volume: self.engine.master_volume(),
            muted: self.engine.is_muted(),
            available: self.engine.is_live(),
        }
    }

    /// Takes over what was set on the controls card.
    pub fn apply(&mut self, settings: &SoundSettings) {
        self.engine.set_master_volume(settings.volume);
        self.engine.set_muted(settings.muted);
        if let Some(file) = &mut self.file {
            file.set(self.engine.master_volume(), self.engine.is_muted());
        }
    }
}

/// The first cue of every kind: several ticks in one frame do not add up to a bang.
fn one_of_each(cues: &[Cue]) -> Vec<Cue> {
    let mut out: Vec<Cue> = Vec::new();
    for cue in cues {
        if out.iter().all(|c| c.kind != cue.kind) {
            out.push(*cue);
        }
    }
    out
}

/// The sound of a step in this weather; no snow lies where it is `sheltered`.
fn step_cue(
    registry: &MaterialRegistry,
    step: &Step,
    outdoors: &Outdoors,
    sheltered: bool,
) -> Option<Cue> {
    let surface = Surface::of(registry.get(step.material)?);
    let on_the_mountain = step.feet_y_m > f64::from(outdoors.snow_line_y_m);
    let snowy = !sheltered && (outdoors.snow_cover > SNOWY_COVER || on_the_mountain);
    let (gain, pitch) = if step.sprinting {
        (SPRINT_GAIN, SPRINT_PITCH)
    } else {
        (WALK_GAIN, 1.0)
    };
    Some(Cue {
        gain,
        pitch,
        ..Cue::hand(surface.step(snowy, step.immersion > WET_IMMERSION))
    })
}

/// The middle of the burning machine nearest to `from_m`.
fn nearest_fire(industry: &IndustryTool, from_m: DVec3) -> Option<DVec3> {
    let snap = industry.handle.snapshot();
    let fires = snap.machines.iter().filter_map(|m| {
        let def = industry.definitions().get(&m.def_name)?;
        let burns = !m.ruptured && ember_temp_k(m, def.max_power_in_w) > BURNING_K;
        burns.then(|| corner_m(m.pos_voxel) + (0.5 * size_m(def)).as_dvec3())
    });
    fires.min_by(|a, b| {
        let distance = |p: &DVec3| p.distance_squared(from_m);
        distance(a).total_cmp(&distance(b))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::coords::VoxelPos;
    use cw_data::Phase;

    const DRY: Outdoors = Outdoors {
        wind_speed_m_s: 3.0,
        rain_intensity: 0.0,
        snow_cover: 0.0,
        snow_line_y_m: 1.0e5,
        sun_elevation_deg: 40.0,
        temperature_c: 15.0,
    };

    #[test]
    fn steps_follow_the_ground_the_snow_the_water_and_the_gait() {
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let hard = |m: &cw_data::Material| Surface::of(m) == Surface::Hard;
        let (material, _) = registry.iter().find(|(_, m)| hard(m)).expect("rock");
        let step = Step {
            material,
            immersion: 0.0,
            feet_y_m: 40.0,
            sprinting: false,
        };
        let cue = |step: Step, outdoors: Outdoors, sheltered| {
            step_cue(&registry, &step, &outdoors, sheltered).expect("a sound")
        };
        let walk = cue(step, DRY, false);
        assert_eq!(walk.kind, SfxKind::StepHard);
        let snow = Outdoors {
            snow_cover: 0.8,
            ..DRY
        };
        assert_eq!(cue(step, snow, false).kind, SfxKind::StepSnow);
        assert_eq!(cue(step, snow, true).kind, SfxKind::StepHard, "in a cave");
        let mountain = Outdoors {
            snow_line_y_m: 30.0,
            ..DRY
        };
        assert_eq!(cue(step, mountain, false).kind, SfxKind::StepSnow);
        let wading = Step {
            immersion: 0.1,
            ..step
        };
        assert_eq!(cue(wading, snow, false).kind, SfxKind::StepWater);
        let sprinting = Step {
            sprinting: true,
            ..step
        };
        let sprint = cue(sprinting, DRY, false);
        assert!(sprint.gain > walk.gain && sprint.pitch > walk.pitch);
    }

    #[test]
    fn many_ticks_in_a_frame_sound_once() {
        let dig = Cue::hand(SfxKind::DigSoft);
        let cues = [dig, Cue::hand(SfxKind::FusePop), dig, dig];
        assert_eq!(one_of_each(&cues), cues[..2]);
    }

    #[test]
    fn the_nearest_burning_machine_is_heard_and_a_cold_one_is_not() {
        let mut rig = crate::sim_industry::rig::Rig::new(None);
        let defs = Arc::clone(rig.tool.definitions());
        let burner = defs
            .iter()
            .max_by(|a, b| a.max_temp_k.total_cmp(&b.max_temp_k))
            .expect("a furnace");
        let place = |x| {
            let pos = VoxelPos::new(x, 0, 0);
            let id = rig.tool.place_built(&burner.name, pos, Vec::new());
            id.expect("placed")
        };
        let (near, far) = (place(10), place(60));
        rig.run(2);
        assert_eq!(nearest_fire(&rig.tool, DVec3::ZERO), None);
        let heat_j = 700.0 * f64::from(burner.thermal_mass_j_k);
        for id in [far, near] {
            rig.tool.handle.add_heat_j(id, heat_j);
        }
        rig.run(1);
        let at = nearest_fire(&rig.tool, DVec3::ZERO).expect("a fire");
        assert!((1.0..3.0).contains(&at.x), "{at}");
        let at = nearest_fire(&rig.tool, DVec3::new(9.0, 0.0, 0.0)).expect("a fire");
        assert!(at.x > 6.0, "{at}");
    }

    #[test]
    fn a_silent_game_takes_every_call() {
        let registry = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
        let mut audio = GameAudio::new(Arc::clone(&registry), false, None);
        let ground = registry.iter().find(|(_, m)| m.phase == Phase::Granular);
        let step = Step {
            material: ground.expect("ground").0,
            immersion: 0.0,
            feet_y_m: 0.0,
            sprinting: true,
        };
        let cues = [Cue::hand(SfxKind::ToolBreak)];
        audio.frame((DVec3::ZERO, Vec3::Z), &DRY, None, Some(step), &cues, 0.02);
        let mut settings = audio.settings();
        assert!(!settings.available);
        settings.muted = true;
        settings.volume = 0.2;
        audio.apply(&settings);
        assert_eq!(audio.settings(), settings);
    }
}
