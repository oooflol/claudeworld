//! Animal species data (`assets/data/animals.ron`, M7b task A).
//!
//! A species is pure data: size, speeds, senses, metabolism, reproduction, diet and
//! stoichiometry. The animal simulation (`cw_sim_animals`) reads these properties and never
//! matches on a species name.

use crate::error::DataError;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Index of a species in the registry (file order).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct AnimalId(pub u16);

impl AnimalId {
    /// The index as `usize`.
    pub fn index(self) -> usize {
        usize::from(self.0)
    }
}

/// What an animal eats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Diet {
    /// Eats plants only.
    Herbivore,
    /// Hunts other animals.
    Predator,
    /// Eats plants and hunts.
    Omnivore,
}

/// The box a species is drawn as (task C of M7b): size and two colours.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnimalBody {
    /// Length of the body box, m.
    pub length_m: f32,
    /// Width of the body box, m.
    pub width_m: f32,
    /// Height of the body box (ground to back), m.
    pub height_m: f32,
    /// Main colour, sRGB.
    pub body_color_srgb: [u8; 3],
    /// Accent colour (belly, ears, tail), sRGB.
    pub accent_color_srgb: [u8; 3],
}

/// One animal species. Values follow the literature ranges quoted in `animals.ron`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnimalSpecies {
    /// Stable snake_case key.
    pub name: String,
    /// Name shown to the player.
    pub display_name: String,
    /// What it eats.
    pub diet: Diet,
    /// Mass of a full-grown animal, kg.
    pub adult_mass_kg: f32,
    /// Mass at birth, kg.
    pub birth_mass_kg: f32,
    /// Age at which it dies of old age, game days.
    pub max_age_days: f32,
    /// Walking speed, m/s (physical).
    pub walk_speed_m_s: f32,
    /// Running speed, m/s (physical).
    pub run_speed_m_s: f32,
    /// Distance at which it notices food, prey and threats, m.
    pub vision_radius_m: f32,
    /// Distance of a predator at which it flees, m (0 for animals that never flee).
    pub flee_radius_m: f32,
    /// Basal metabolic rate, W (physical; the animal books it at game time).
    pub basal_metabolic_rate_w: f32,
    /// Fresh food (dry plant matter or meat) it needs per game day, kg.
    pub food_need_kg_per_day: f32,
    /// Water it needs per game day, litres.
    pub water_need_l_per_day: f32,
    /// Share of the eaten mass that becomes body (the rest is excreted), in (0, 1).
    pub assimilation_efficiency: f32,
    /// Share of the energy reserve above which it may reproduce, in (0, 1).
    pub repro_min_energy_frac: f32,
    /// Game days between litters.
    pub repro_cooldown_days: f32,
    /// Young per litter.
    pub litter_size: u8,
    /// Predators hunt species whose adult mass is at most this, kg (0 for herbivores).
    pub prey_max_mass_kg: f32,
    /// Carbon, mass fraction of the body.
    pub c_frac: f32,
    /// Nitrogen, mass fraction of the body.
    pub n_frac: f32,
    /// Phosphorus, mass fraction of the body.
    pub p_frac: f32,
    /// Potassium, mass fraction of the body.
    pub k_frac: f32,
    /// How it is drawn.
    pub body: AnimalBody,
}

/// Contents of `animals.ron`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnimalsFile {
    /// The species, in file order (their index is their [`AnimalId`]).
    pub species: Vec<AnimalSpecies>,
}

/// Errors loading the animal data.
#[derive(Debug, Error)]
pub enum AnimalsError {
    /// Reading or parsing the file failed.
    #[error(transparent)]
    Data(#[from] DataError),
    /// A value is out of its range.
    #[error("{} (animals): {message}", file.display())]
    Invalid {
        /// The file.
        file: PathBuf,
        /// What is wrong.
        message: String,
    },
}

fn finite_in(name: &str, v: f32, lo: f32, hi: f32) -> Result<(), String> {
    if v.is_finite() && v >= lo && v <= hi {
        Ok(())
    } else {
        Err(format!("{name} must be within {lo}..={hi}, got {v}"))
    }
}

fn positive_up_to(name: &str, v: f32, hi: f32) -> Result<(), String> {
    if v.is_finite() && v > 0.0 && v <= hi {
        Ok(())
    } else {
        Err(format!("{name} must be within (0, {hi}], got {v}"))
    }
}

impl AnimalSpecies {
    /// Element content in parts per million of the body mass, in the order C, N, P, K.
    pub fn element_ppm(&self) -> [u32; 4] {
        let ppm = |f: f32| (f64::from(f) * 1.0e6).round() as u32;
        [
            ppm(self.c_frac),
            ppm(self.n_frac),
            ppm(self.p_frac),
            ppm(self.k_frac),
        ]
    }

    /// Checks every value.
    pub fn validate(&self) -> Result<(), String> {
        let n = &self.name;
        if n.is_empty() || !n.chars().all(|c| c.is_ascii_lowercase() || c == '_') {
            return Err(format!("species name `{n}` is not snake_case"));
        }
        if self.display_name.is_empty() {
            return Err(format!("{n}.display_name is empty"));
        }
        positive_up_to(&format!("{n}.adult_mass_kg"), self.adult_mass_kg, 1.0e4)?;
        positive_up_to(&format!("{n}.birth_mass_kg"), self.birth_mass_kg, 1.0e3)?;
        if self.birth_mass_kg >= self.adult_mass_kg {
            return Err(format!("{n}: birth_mass_kg must be below adult_mass_kg"));
        }
        positive_up_to(&format!("{n}.max_age_days"), self.max_age_days, 1.0e5)?;
        positive_up_to(&format!("{n}.walk_speed_m_s"), self.walk_speed_m_s, 30.0)?;
        positive_up_to(&format!("{n}.run_speed_m_s"), self.run_speed_m_s, 40.0)?;
        if self.run_speed_m_s < self.walk_speed_m_s {
            return Err(format!(
                "{n}: run_speed_m_s must be at least walk_speed_m_s"
            ));
        }
        positive_up_to(&format!("{n}.vision_radius_m"), self.vision_radius_m, 500.0)?;
        finite_in(
            &format!("{n}.flee_radius_m"),
            self.flee_radius_m,
            0.0,
            500.0,
        )?;
        positive_up_to(
            &format!("{n}.basal_metabolic_rate_w"),
            self.basal_metabolic_rate_w,
            1.0e4,
        )?;
        positive_up_to(
            &format!("{n}.food_need_kg_per_day"),
            self.food_need_kg_per_day,
            1.0e3,
        )?;
        positive_up_to(
            &format!("{n}.water_need_l_per_day"),
            self.water_need_l_per_day,
            1.0e3,
        )?;
        let a = self.assimilation_efficiency;
        if !(a.is_finite() && a > 0.0 && a < 1.0) {
            return Err(format!(
                "{n}.assimilation_efficiency must be within (0, 1), got {a}"
            ));
        }
        let r = self.repro_min_energy_frac;
        if !(r.is_finite() && r > 0.0 && r < 1.0) {
            return Err(format!(
                "{n}.repro_min_energy_frac must be within (0, 1), got {r}"
            ));
        }
        positive_up_to(
            &format!("{n}.repro_cooldown_days"),
            self.repro_cooldown_days,
            1.0e5,
        )?;
        if self.litter_size == 0 || self.litter_size > 32 {
            return Err(format!("{n}.litter_size must be within 1..=32"));
        }
        finite_in(
            &format!("{n}.prey_max_mass_kg"),
            self.prey_max_mass_kg,
            0.0,
            1.0e4,
        )?;
        match self.diet {
            Diet::Herbivore if self.prey_max_mass_kg != 0.0 => {
                return Err(format!("{n}: a herbivore has prey_max_mass_kg 0"));
            }
            Diet::Predator | Diet::Omnivore if self.prey_max_mass_kg <= 0.0 => {
                return Err(format!("{n}: a hunter needs prey_max_mass_kg > 0"));
            }
            _ => {}
        }
        let fracs = [self.c_frac, self.n_frac, self.p_frac, self.k_frac];
        for (what, v) in ["c_frac", "n_frac", "p_frac", "k_frac"].iter().zip(fracs) {
            positive_up_to(&format!("{n}.{what}"), v, 1.0)?;
        }
        if fracs.iter().sum::<f32>() > 1.0 {
            return Err(format!("{n}: c, n, p and k fractions sum above 1"));
        }
        let b = &self.body;
        positive_up_to(&format!("{n}.body.length_m"), b.length_m, 10.0)?;
        positive_up_to(&format!("{n}.body.width_m"), b.width_m, 5.0)?;
        positive_up_to(&format!("{n}.body.height_m"), b.height_m, 5.0)?;
        Ok(())
    }
}

/// The animal species, validated.
#[derive(Clone, Debug, PartialEq)]
pub struct AnimalRegistry {
    species: Vec<AnimalSpecies>,
    by_name: BTreeMap<String, AnimalId>,
}

impl AnimalRegistry {
    /// Validates `file` and builds the registry.
    pub fn from_file_data(file: AnimalsFile) -> Result<Self, String> {
        if file.species.is_empty() {
            return Err("no species defined".to_owned());
        }
        if file.species.len() > usize::from(u16::MAX) {
            return Err("too many species".to_owned());
        }
        let mut by_name = BTreeMap::new();
        for (i, s) in file.species.iter().enumerate() {
            s.validate()?;
            if by_name.insert(s.name.clone(), AnimalId(i as u16)).is_some() {
                return Err(format!("species `{}` is defined twice", s.name));
            }
        }
        Ok(Self {
            species: file.species,
            by_name,
        })
    }

    /// Parses and validates RON text (`origin` only names the file in errors).
    pub fn parse(text: &str, origin: &Path) -> Result<Self, AnimalsError> {
        let file: AnimalsFile = ron::from_str(text).map_err(|source| DataError::Parse {
            path: origin.to_path_buf(),
            source: Box::new(source),
        })?;
        Self::from_file_data(file).map_err(|message| AnimalsError::Invalid {
            file: origin.to_path_buf(),
            message,
        })
    }

    /// Loads and validates an animals file.
    pub fn load_file(path: &Path) -> Result<Self, AnimalsError> {
        let text = std::fs::read_to_string(path).map_err(|source| DataError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::parse(&text, path)
    }

    /// Path of the bundled `assets/data/animals.ron`.
    pub fn bundled_path() -> PathBuf {
        crate::assets_dir().join("data").join("animals.ron")
    }

    /// Loads `assets/data/animals.ron`.
    pub fn load_bundled() -> Result<Self, AnimalsError> {
        Self::load_file(&Self::bundled_path())
    }

    /// Number of species.
    pub fn len(&self) -> usize {
        self.species.len()
    }

    /// Whether there are no species (never true for a loaded registry).
    pub fn is_empty(&self) -> bool {
        self.species.is_empty()
    }

    /// The species with this id.
    pub fn get(&self, id: AnimalId) -> Option<&AnimalSpecies> {
        self.species.get(id.index())
    }

    /// Id of the species called `name`.
    pub fn id_of(&self, name: &str) -> Option<AnimalId> {
        self.by_name.get(name).copied()
    }

    /// The species in id order.
    pub fn species(&self) -> &[AnimalSpecies] {
        &self.species
    }

    /// Iterates `(id, species)` in id order.
    pub fn iter(&self) -> impl Iterator<Item = (AnimalId, &AnimalSpecies)> {
        self.species
            .iter()
            .enumerate()
            .map(|(i, s)| (AnimalId(i as u16), s))
    }
}
