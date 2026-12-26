//! What a material sounds like under a boot, a shovel or a pick, from its phase, hardness and
//! tags.

use cw_audio::SfxKind;
use cw_data::{Material, Phase};

/// Solids at least this hard ring under the pick, Mohs.
const HARD_MOHS: f32 = 2.0;

/// How a material answers to a touch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Surface {
    /// Loose ground and soft solids.
    Soft,
    /// Rock, ore, metal, ice.
    Hard,
    /// Timber.
    Wood,
    /// Leaves, grass, berries.
    Foliage,
    /// Snow.
    Snow,
    /// A liquid.
    Water,
}

impl Surface {
    /// The surface of a material.
    pub fn of(m: &Material) -> Self {
        let has = |tags: &[&str]| m.tags.iter().any(|t| tags.contains(&t.as_str()));
        match m.phase {
            Phase::Liquid => Self::Water,
            _ if has(&["snow"]) => Self::Snow,
            _ if has(&["wood"]) => Self::Wood,
            _ if has(&["foliage", "berries"]) => Self::Foliage,
            // Grains give way however hard each of them is.
            Phase::Granular | Phase::Gas => Self::Soft,
            Phase::Solid if has(&["rock", "stone", "metal", "ore", "ice"]) => Self::Hard,
            Phase::Solid if m.hardness_mohs.is_some_and(|h| h >= HARD_MOHS) => Self::Hard,
            Phase::Solid => Self::Soft,
        }
    }

    /// The sound of a step on it; `snowy` ground is covered and feet that are `wet` stand in
    /// water.
    pub fn step(self, snowy: bool, wet: bool) -> SfxKind {
        match self {
            _ if wet => SfxKind::StepWater,
            Self::Water => SfxKind::StepWater,
            _ if snowy => SfxKind::StepSnow,
            Self::Snow => SfxKind::StepSnow,
            Self::Hard => SfxKind::StepHard,
            Self::Wood => SfxKind::StepWood,
            Self::Soft | Self::Foliage => SfxKind::StepSoft,
        }
    }

    /// The sound of a stroke that takes it away.
    pub fn dig(self) -> SfxKind {
        match self {
            Self::Hard => SfxKind::DigHard,
            Self::Wood => SfxKind::ChopWood,
            Self::Foliage => SfxKind::HarvestRustle,
            Self::Soft | Self::Snow | Self::Water => SfxKind::DigSoft,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_data::MaterialRegistry;

    #[test]
    fn every_material_sounds_like_its_tags_and_phase() {
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let expected = [
            ("wood", Surface::Wood),
            ("rock", Surface::Hard),
            ("metal", Surface::Hard),
            ("ore", Surface::Hard),
            ("soil", Surface::Soft),
            ("sediment", Surface::Soft),
            ("foliage", Surface::Foliage),
            ("snow", Surface::Snow),
            ("liquid", Surface::Water),
        ];
        for (tag, surface) in expected {
            let tagged = |m: &&Material| m.tags.iter().any(|t| t == tag);
            let all: Vec<_> = registry.iter().map(|(_, m)| m).filter(tagged).collect();
            assert!(!all.is_empty(), "{tag}");
            for m in all {
                assert_eq!(Surface::of(m), surface, "{} has the tag {tag}", m.name);
            }
        }
    }

    #[test]
    fn untagged_solids_go_by_their_hardness() {
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let solid = registry.iter().find(|(_, m)| m.phase == Phase::Solid);
        let mut m = solid.expect("a solid").1.clone();
        m.tags.clear();
        for (mohs, surface) in [(1.0, Surface::Soft), (6.0, Surface::Hard)] {
            m.hardness_mohs = Some(mohs);
            assert_eq!(Surface::of(&m), surface);
        }
    }

    #[test]
    fn water_and_snow_cover_the_ground() {
        assert_eq!(Surface::Hard.step(false, false), SfxKind::StepHard);
        assert_eq!(Surface::Hard.step(true, false), SfxKind::StepSnow);
        assert_eq!(Surface::Hard.step(true, true), SfxKind::StepWater);
        assert_eq!(Surface::Wood.dig(), SfxKind::ChopWood);
    }
}
