//! Lab hot reload: material RON files into the GPU table, WGSL files into the voxel pipelines.
//! Errors are returned as text for the Lab panel; the running state is kept on any failure.

use crate::lab::LabState;
use crate::sim_animals::AnimalsTool;
use crate::sim_industry::IndustryTool;
use anyhow::{Result, bail};
use cw_data::{AnimalRegistry, MaterialRegistry, PlantRegistry};
use cw_render::{Renderer, ShaderFiles};
use cw_sim_plants::PlantsHandle;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

/// Directory of the WGSL sources (`assets/shaders`).
pub fn shader_dir() -> PathBuf {
    let materials = cw_data::materials_dir();
    // assets/data/materials -> assets/shaders
    materials
        .ancestors()
        .nth(2)
        .map_or_else(|| PathBuf::from("assets"), Path::to_path_buf)
        .join("shaders")
}

/// Newest modification time of the files with `extension` in `dir` (none if unreadable).
fn newest(dir: &Path, extension: &str) -> Option<SystemTime> {
    std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == extension))
        .filter_map(|e| e.metadata().ok()?.modified().ok())
        .max()
}

/// Modification time of one file (none if unreadable).
fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).ok().and_then(|m| m.modified().ok())
}

/// Newest modification time over the material and shader directories, `plants.ron`,
/// `animals.ron`, `machines.ron` and `reactions.ron`.
pub fn watched_stamp() -> Option<SystemTime> {
    newest(&cw_data::materials_dir(), "ron")
        .max(newest(&shader_dir(), "wgsl"))
        .max(modified(&PlantRegistry::bundled_path()))
        .max(modified(&AnimalRegistry::bundled_path()))
        .max(modified(&data_file("machines.ron")))
        .max(modified(&data_file("reactions.ron")))
}

/// A file of `assets/data`.
fn data_file(name: &str) -> PathBuf {
    cw_data::assets_dir().join("data").join(name)
}

/// Checks that every material of `old` still has its id and name in `new`: the world stores ids.
pub fn check_ids_stable(old: &MaterialRegistry, new: &MaterialRegistry) -> Result<()> {
    for (id, m) in old.iter() {
        match new.get(id) {
            Some(n) if n.name == m.name => {}
            Some(n) => bail!(
                "material ids changed (`{}` is now `{}`); restart the lab to apply",
                m.name,
                n.name
            ),
            None => bail!(
                "material `{}` was removed; restart the lab to apply",
                m.name
            ),
        }
    }
    Ok(())
}

/// The living-world parts of the Lab that reload their species data with the rest.
pub struct LiveData<'a> {
    /// The plants, if they run.
    pub plants: Option<&'a PlantsHandle>,
    /// The animals, if they run.
    pub animals: Option<&'a mut AnimalsTool>,
    /// The industry, if it runs.
    pub industry: Option<&'a mut IndustryTool>,
}

/// Reloads materials, shaders, the plant, animal, machine and reaction data. Materials, plants,
/// animals and the industry data are validated first (a failing industry reload changes nothing); shaders are validated and built inside an error scope. The plants and
/// the animals take the new species data at their next tick (and refuse it if the species
/// changed). Returns a one-line summary.
pub fn reload(
    renderer: Option<&mut Renderer>,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    current: &MaterialRegistry,
    live: LiveData<'_>,
) -> Result<String> {
    let LiveData {
        plants,
        animals,
        industry,
    } = live;
    let registry = MaterialRegistry::load_bundled()?;
    check_ids_stable(current, &registry)?;
    let plant_data = plants
        .map(|_| PlantRegistry::load_bundled(&registry))
        .transpose()?;
    let animal_data = animals
        .as_ref()
        .map(|_| AnimalRegistry::load_bundled())
        .transpose()?;
    if let Some(tool) = industry {
        tool.reload()?;
    }
    let files = ShaderFiles::read_dir(&shader_dir())?;
    // Shaders first: if they fail nothing has changed yet.
    // The smooth renderer has no shader or material tables to reload yet.
    if let Some(renderer) = renderer {
        renderer.reload_shaders(device, &files)?;
        renderer.reload_materials(queue, &registry)?;
    }
    if let (Some(handle), Some(data)) = (plants, plant_data) {
        handle.reload(Arc::new(data));
    }
    if let (Some(tool), Some(data)) = (animals, animal_data) {
        tool.reload(Arc::new(data), &registry);
    }
    Ok(format!(
        "reloaded {} materials, the plant, animal, machine and reaction data and the voxel shaders",
        registry.len()
    ))
}

/// Runs a requested or file-triggered reload and records the result in `lab`.
pub fn process(
    lab: &mut LabState,
    interactive: bool,
    renderer: Option<&mut Renderer>,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    current: &MaterialRegistry,
    mut live: LiveData<'_>,
) {
    if let Some(tool) = live.animals.as_deref_mut() {
        tool.poll_reload();
    }
    let plants = live.plants;
    // The plants apply reloaded data at their next tick; a refusal shows up here.
    if let Some(Err(e)) = plants.and_then(PlantsHandle::take_reload_result) {
        lab.error = Some(format!("plant data not applied: {e}"));
    }
    if interactive && lab.watch_due() {
        let stamp = watched_stamp();
        if lab.watch.stamp.is_some() && stamp != lab.watch.stamp {
            lab.reload_requested = true;
        }
        lab.watch.stamp = stamp;
    }
    if !std::mem::take(&mut lab.reload_requested) {
        return;
    }
    match reload(renderer, device, queue, current, live) {
        Ok(msg) => {
            tracing::info!("{msg}");
            lab.status = msg;
            lab.error = None;
        }
        Err(e) => {
            tracing::warn!(error = %e, "lab reload failed; keeping the running data and shaders");
            lab.error = Some(format!("reload failed: {e:#}"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_dir_exists() {
        assert!(shader_dir().join("primary.wgsl").exists());
    }

    #[test]
    fn identical_registries_have_stable_ids() {
        let a = MaterialRegistry::load_bundled().expect("materials");
        let b = MaterialRegistry::load_bundled().expect("materials");
        assert!(check_ids_stable(&a, &b).is_ok());
        assert!(watched_stamp().is_some());
    }

    #[test]
    fn removed_material_is_reported() {
        let a = MaterialRegistry::load_bundled().expect("materials");
        let dir = std::env::temp_dir().join("cw_lab_one_material");
        std::fs::create_dir_all(&dir).expect("dir");
        std::fs::write(dir.join("a.ron"), "[]").expect("write");
        if let Ok(empty) = MaterialRegistry::load_dir(&dir) {
            assert!(check_ids_stable(&a, &empty).is_err());
        }
    }
}
