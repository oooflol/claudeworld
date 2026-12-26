//! The living world on disk (R11 stage 3): `plants_state.ron` and `animals_state.ron` in the world
//! directory.
//!
//! Both states are taken at the end of the same tick, asked for while no tick runs, so what the
//! animals have eaten and dropped is in exactly one of the two files. The simulation thread only
//! copies its state (some milliseconds for 50 000 columns); the text is made and written on a
//! thread of its own.
//!
//! The voxels of the plants are saved with the chunks. After a crash the files can be younger than
//! the chunks; a voxel that is missing then counts as chopped, as any missing voxel does, and the
//! books stay exact.

use crate::sim_host::Lease;
use crate::world_files;
use anyhow::{Context, Result};
use cw_sim_animals::{Animals, AnimalsHandle, AnimalsSave};
use cw_sim_plants::{Plants, PlantsHandle, PlantsSave};
use std::path::{Path, PathBuf};
use std::thread::JoinHandle;
use std::time::Instant;

/// The saves next to the world's other files.
pub const PLANTS_FILE: &str = "plants_state.ron";
/// See [`PLANTS_FILE`].
pub const ANIMALS_FILE: &str = "animals_state.ron";
/// Time between two saves while playing, s.
const SAVE_EVERY_S: f64 = 60.0;

/// Puts the saved plants of the world in `dir` back (after their materials and the forage port are
/// attached). `false`: there are none, or they were set aside, and the world must be seeded.
pub fn restore_plants(plants: &mut Plants, dir: &Path) -> bool {
    world_files::load_or_set_aside(&dir.join(PLANTS_FILE), |text| {
        let save = PlantsSave::from_ron(text)?;
        plants.restore(&save)?;
        tracing::info!(columns = save.column_count(), "plants loaded");
        Ok(())
    })
}

/// Puts the saved animals of the world in `dir` back; `false` as for [`restore_plants`].
pub fn restore_animals(animals: &mut Animals, dir: &Path) -> bool {
    world_files::load_or_set_aside(&dir.join(ANIMALS_FILE), |text| {
        let save = AnimalsSave::from_ron(text)?;
        animals.restore(&save)?;
        tracing::info!(animals = save.animal_count(), "animals loaded");
        Ok(())
    })
}

/// Saves the plants and the animals of a world, now and then and at the end.
pub struct NatureSaver {
    dir: PathBuf,
    plants: Option<PlantsHandle>,
    animals: Option<AnimalsHandle>,
    age_s: f64,
    /// Asked for, and the tick that answers has not been seen yet.
    asked: bool,
    writer: Option<JoinHandle<()>>,
}

impl NatureSaver {
    /// Saves to `dir` what there is of the two.
    pub fn new(dir: &Path, plants: Option<PlantsHandle>, animals: Option<AnimalsHandle>) -> Self {
        Self {
            dir: dir.to_path_buf(),
            plants,
            animals,
            age_s: 0.0,
            asked: false,
            writer: None,
        }
    }

    /// Asks both for their state at the end of the next tick. `_between_ticks` proves that none is
    /// running: otherwise the two could answer in different ticks.
    pub fn ask(&mut self, _between_ticks: &Lease<'_>) {
        if let Some(p) = &self.plants {
            p.request_save();
        }
        if let Some(a) = &self.animals {
            a.request_save();
        }
        self.asked = true;
    }

    /// One frame that has the world: asks for a save when it is time, and hands the answer to the
    /// writer.
    pub fn frame(&mut self, lease: &Lease<'_>, dt_s: f64) {
        self.age_s += dt_s;
        if self.asked {
            // Between ticks both have answered or neither has.
            let Some(answer) = self.answer() else { return };
            self.join();
            let write = move || answer.write();
            let thread = std::thread::Builder::new().name("save nature".to_owned());
            match thread.spawn(write) {
                Ok(writer) => self.writer = Some(writer),
                Err(e) => tracing::error!("cannot save the plants and animals: {e}"),
            }
        } else if self.age_s >= SAVE_EVERY_S
            && self.writer.as_ref().is_none_or(JoinHandle::is_finished)
        {
            self.age_s = 0.0;
            self.ask(lease);
        }
    }

    /// Writes what was asked for with [`NatureSaver::ask`] before the last tick, and waits for it.
    pub fn finish(&mut self) {
        self.join();
        if let Some(answer) = self.answer() {
            answer.write();
        }
    }

    /// The states asked for, once the tick has run.
    fn answer(&mut self) -> Option<Answer> {
        let plants = self.plants.as_ref().and_then(PlantsHandle::take_save);
        let animals = self.animals.as_ref().and_then(AnimalsHandle::take_save);
        if plants.is_none() && animals.is_none() {
            return None;
        }
        self.asked = false;
        Some(Answer {
            dir: self.dir.clone(),
            plants,
            animals,
        })
    }

    fn join(&mut self) {
        if self.writer.take().is_some_and(|w| w.join().is_err()) {
            tracing::error!("the writer of the plants and animals panicked");
        }
    }
}

/// The states of one tick.
struct Answer {
    dir: PathBuf,
    plants: Option<PlantsSave>,
    animals: Option<AnimalsSave>,
}

impl Answer {
    fn write(&self) {
        let started = Instant::now();
        let plants = (self.plants.as_ref()).map(|p| (PLANTS_FILE, p.to_ron().map_err(Into::into)));
        let animals =
            (self.animals.as_ref()).map(|a| (ANIMALS_FILE, a.to_ron().map_err(Into::into)));
        for (file, text) in plants.into_iter().chain(animals) {
            let text: Result<String> = text;
            let bytes = text.as_ref().map_or(0, String::len);
            let written = text.and_then(|t| world_files::write(&self.dir.join(file), &t));
            match written.with_context(|| format!("cannot save {file}")) {
                Ok(()) => {
                    let ms = started.elapsed().as_secs_f64() * 1e3;
                    tracing::debug!(file, bytes, ms, "saved");
                }
                Err(e) => tracing::error!("{e:#}"),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world_files::test_dir;
    use cw_core::glam::DVec3;
    use cw_data::{AnimalRegistry, MaterialRegistry, PlantRegistry};
    use cw_sim::{ForagePort, Subsystem};
    use cw_sim_animals::AnimalsConfig;
    use cw_sim_plants::PlantsConfig;
    use std::sync::Arc;

    fn empty() -> (Plants, Animals) {
        let materials = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
        let species = Arc::new(PlantRegistry::load_bundled(&materials).expect("plants"));
        let (mut plants, _) = Plants::new(species, PlantsConfig::default());
        plants.set_materials(materials).expect("plans");
        let port = ForagePort::new();
        plants.set_forage(port.clone());
        let species = AnimalRegistry::load_bundled().expect("animals");
        let (animals, _) = Animals::new(&species, AnimalsConfig::default(), port);
        (plants, animals)
    }

    fn seeded() -> (Plants, Animals) {
        let (mut plants, mut animals) = empty();
        let species: Vec<_> = plants.layer().registry().iter().map(|(id, _)| id).collect();
        for (x, id) in (0..).zip(species) {
            plants.layer_mut().plant((x, 3), id, 20_000);
        }
        for x in 0..4 {
            animals.spawn(
                cw_data::AnimalId(x % 2),
                DVec3::new(x.into(), 0.0, 0.0),
                9.0,
            );
        }
        (plants, animals)
    }

    #[test]
    fn a_world_finds_its_plants_and_animals_again() {
        let dir = test_dir("nature_round_trip");
        let (mut plants, mut animals) = empty();
        assert!(!restore_plants(&mut plants, &dir) && !restore_animals(&mut animals, &dir));
        let (old_plants, old_animals) = seeded();
        Answer {
            dir: dir.clone(),
            plants: Some(old_plants.to_save()),
            animals: Some(old_animals.to_save()),
        }
        .write();
        assert!(restore_plants(&mut plants, &dir) && restore_animals(&mut animals, &dir));
        assert_eq!(plants.state_hash(), old_plants.state_hash());
        assert_eq!(animals.state_hash(), old_animals.state_hash());
        assert_eq!(animals.animals().len(), 4);
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn files_that_cannot_be_read_are_set_aside_and_the_world_starts_afresh() {
        let dir = test_dir("nature_bad");
        let (plants, animals) = seeded();
        let half = |t: String| t[..t.len() / 2].to_owned();
        let bad_plants = half(plants.to_save().to_ron().expect("text"));
        let bad_animals = half(animals.to_save().to_ron().expect("text"));
        std::fs::write(dir.join(PLANTS_FILE), &bad_plants).expect("write");
        std::fs::write(dir.join(ANIMALS_FILE), &bad_animals).expect("write");
        let (mut plants, mut animals) = empty();
        let fresh = (plants.state_hash(), animals.state_hash());
        assert!(!restore_plants(&mut plants, &dir) && !restore_animals(&mut animals, &dir));
        assert_eq!((plants.state_hash(), animals.state_hash()), fresh);
        for (file, text) in [(PLANTS_FILE, bad_plants), (ANIMALS_FILE, bad_animals)] {
            assert!(!dir.join(file).exists());
            let aside = std::fs::read_to_string(dir.join(format!("{file}.bad")));
            assert_eq!(aside.expect("kept"), text);
        }
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }
}
