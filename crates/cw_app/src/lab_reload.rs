//! Lab hot reload: material RON files into the GPU table, WGSL files into the voxel pipelines.
//! Errors are returned as text for the Lab panel; the running state is kept on any failure.

use crate::lab::LabState;
use anyhow::{Result, bail};
use cw_data::MaterialRegistry;
use cw_render::{Renderer, ShaderFiles};
use std::path::{Path, PathBuf};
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

/// Newest modification time over the material and shader directories.
pub fn watched_stamp() -> Option<SystemTime> {
    newest(&cw_data::materials_dir(), "ron").max(newest(&shader_dir(), "wgsl"))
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

/// Reloads materials and shaders. Materials are validated first; shaders are validated and
/// built inside an error scope. Returns a one-line summary.
pub fn reload(
    renderer: &mut Renderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    current: &MaterialRegistry,
) -> Result<String> {
    let registry = MaterialRegistry::load_bundled()?;
    check_ids_stable(current, &registry)?;
    let files = ShaderFiles::read_dir(&shader_dir())?;
    // Shaders first: if they fail nothing has changed yet.
    renderer.reload_shaders(device, &files)?;
    renderer.reload_materials(queue, &registry)?;
    Ok(format!(
        "reloaded {} materials and the voxel shaders",
        registry.len()
    ))
}

/// Runs a requested or file-triggered reload and records the result in `lab`.
pub fn process(
    lab: &mut LabState,
    interactive: bool,
    renderer: &mut Renderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    current: &MaterialRegistry,
) {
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
    match reload(renderer, device, queue, current) {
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
