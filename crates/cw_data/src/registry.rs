//! The material registry.

use crate::error::{DataError, ValidationKind};
use crate::material::Material;
use cw_core::consts::{MAX_MATERIALS, VOXEL_SIZE_M};
use cw_core::ids::MaterialId;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Name of the mandatory empty material.
const AIR_NAME: &str = "air";

/// Rounding allowed in the elements of a roasted food, share of the raw mass.
const ELEMENT_TOLERANCE: f32 = 1.0e-4;

/// All loaded materials, addressable by [`MaterialId`] or name.
///
/// Id assignment: `air` is always [`MaterialId::AIR`] (0); every other material gets the next
/// ids in **sorted name order**. Ids are therefore stable for a given set of material names but
/// shift when materials are added. Save files must persist a name-to-id table and remap on load.
#[derive(Debug)]
pub struct MaterialRegistry {
    materials: Vec<Material>,
    by_name: HashMap<String, MaterialId>,
    /// Mass of one voxel of each material in milligrams, by id (see [`voxel_mass_mg`]).
    voxel_mass_mg: Vec<u64>,
}

/// Mass in milligrams of one voxel of a material of bulk density `density_kg_m3`:
/// `round(density_kg_m3 x voxel_volume_m3 x 1e6)`. The inventory of the player counts in these
/// integers, so digging and placing are exact moves (M6, ADR 0006). For granular materials the
/// density is the dry bulk density, so the water a soil holds is not part of its voxel mass.
pub fn voxel_mass_mg(density_kg_m3: f32) -> u64 {
    // The voxel edge as a decimal, so that 0.1 f32 does not leak its binary error into the mass.
    let edge_m = (f64::from(VOXEL_SIZE_M) * 1.0e6).round() / 1.0e6;
    let volume_m3 = edge_m * edge_m * edge_m;
    (f64::from(density_kg_m3) * volume_m3 * 1.0e6).round() as u64
}

impl MaterialRegistry {
    /// Loads every `*.ron` file in `dir` (non-recursive, in sorted file-name order).
    ///
    /// Each file contains a RON list of [`Material`] definitions, for one material or a family.
    pub fn load_dir(dir: &Path) -> Result<Self, DataError> {
        let io = |path: &Path| {
            let path = path.to_path_buf();
            move |source| DataError::Io { path, source }
        };

        let mut files: Vec<PathBuf> = Vec::new();
        for entry in std::fs::read_dir(dir).map_err(io(dir))? {
            let path = entry.map_err(io(dir))?.path();
            if path.extension().is_some_and(|e| e == "ron") {
                files.push(path);
            }
        }
        files.sort();

        let mut defined: Vec<(PathBuf, Material)> = Vec::new();
        let mut first_file: HashMap<String, String> = HashMap::new();
        for path in files {
            let text = std::fs::read_to_string(&path).map_err(io(&path))?;
            let list: Vec<Material> = ron::from_str(&text).map_err(|source| DataError::Parse {
                path: path.clone(),
                source: Box::new(source),
            })?;
            let file_name = path
                .file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
            for material in list {
                let invalid = |kind| DataError::Invalid {
                    file: path.clone(),
                    material: material.name.clone(),
                    kind,
                };
                material.validate().map_err(invalid)?;
                if let Some(first) = first_file.get(&material.name) {
                    return Err(invalid(ValidationKind::DuplicateName {
                        first_file: first.clone(),
                    }));
                }
                first_file.insert(material.name.clone(), file_name.clone());
                defined.push((path.clone(), material));
            }
        }

        let air_at = defined
            .iter()
            .position(|(_, m)| m.name == AIR_NAME)
            .ok_or_else(|| DataError::MissingAir {
                dir: dir.to_path_buf(),
            })?;
        let (_, air) = defined.remove(air_at);
        defined.sort_by(|a, b| a.1.name.cmp(&b.1.name));

        let mut materials = Vec::with_capacity(defined.len() + 1);
        materials.push(air);
        materials.extend(defined.into_iter().map(|(_, m)| m));
        if materials.len() > MAX_MATERIALS {
            return Err(DataError::TooManyMaterials(materials.len()));
        }
        let by_name = materials
            .iter()
            .enumerate()
            .filter_map(|(i, m)| MaterialId::from_index(i).map(|id| (m.name.clone(), id)))
            .collect();

        tracing::info!(count = materials.len(), dir = %dir.display(), "loaded materials");
        let voxel_mass_mg = materials
            .iter()
            .map(|m| voxel_mass_mg(m.density_kg_m3))
            .collect();
        let registry = Self {
            materials,
            by_name,
            voxel_mass_mg,
        };
        registry.validate_melting_products()?;
        registry.validate_roasting()?;
        Ok(registry)
    }

    /// Checks that every `melts_to` names a material of the registry and that following the
    /// products never returns to a material already seen.
    fn validate_melting_products(&self) -> Result<(), DataError> {
        for (_, m) in self.iter() {
            let bad = |message: String| DataError::BadPhaseProduct {
                material: m.name.clone(),
                message,
            };
            let mut at = m;
            let mut steps = 0usize;
            while let Some(next) = &at.thermal.melts_to {
                let id = self
                    .id_of(next)
                    .ok_or_else(|| bad(format!("melts_to names unknown material `{next}`")))?;
                if self.get(id).is_none() {
                    return Err(bad(format!("melts_to names unknown material `{next}`")));
                }
                steps += 1;
                if steps > self.len() {
                    return Err(bad("melts_to leads in a circle".into()));
                }
                at = &self.materials[id.index()];
            }
        }
        Ok(())
    }

    /// Checks that every `roasts_to` names a food that is worth roasting and that nothing in it
    /// comes from nowhere: of no element more than the raw food held, and more energy.
    fn validate_roasting(&self) -> Result<(), DataError> {
        for (_, raw) in self.iter() {
            let Some(r) = &raw.roasts_to else { continue };
            let bad = |message: String| DataError::BadRoasting {
                material: raw.name.clone(),
                message,
            };
            let roasted = (self.id_of(&r.into).and_then(|id| self.get(id)))
                .ok_or_else(|| bad(format!("roasts_to names unknown material `{}`", r.into)))?;
            let energy = |m: &Material| m.food_energy_j_kg.unwrap_or(0.0);
            if energy(roasted) * r.mass_yield <= energy(raw) {
                return Err(bad(format!("`{}` gives no more energy", r.into)));
            }
            for (element, share) in &roasted.elements {
                let had = raw.elements.iter().find(|(e, _)| e == element);
                if share * r.mass_yield > had.map_or(0.0, |(_, f)| *f) + ELEMENT_TOLERANCE {
                    return Err(bad(format!("`{}` holds more {element}", r.into)));
                }
            }
        }
        Ok(())
    }

    /// Checks that every `boils_to` names a species of `gases` (the two registries are loaded
    /// separately, so this is checked by whoever uses both).
    pub fn validate_boiling_products(&self, gases: &crate::GasRegistry) -> Result<(), DataError> {
        for (_, m) in self.iter() {
            if let Some(species) = &m.thermal.boils_to
                && gases.id_of(species).is_none()
            {
                return Err(DataError::BadPhaseProduct {
                    material: m.name.clone(),
                    message: format!("boils_to names unknown gas species `{species}`"),
                });
            }
        }
        Ok(())
    }

    /// Loads the bundled materials from the workspace `assets/` directory.
    pub fn load_bundled() -> Result<Self, DataError> {
        Self::load_dir(&crate::materials_dir())
    }

    /// Looks up a material by id.
    pub fn get(&self, id: MaterialId) -> Option<&Material> {
        self.materials.get(id.index())
    }

    /// Mass of one voxel of the material in milligrams (`round(density x 1e-3 m3 x 1e6)`,
    /// computed once at load); 0 for an id outside the registry.
    pub fn voxel_mass_mg(&self, id: MaterialId) -> u64 {
        self.voxel_mass_mg.get(id.index()).copied().unwrap_or(0)
    }

    /// Looks up a material id by its stable name.
    pub fn id_of(&self, name: &str) -> Option<MaterialId> {
        self.by_name.get(name).copied()
    }

    /// Number of materials, including air.
    pub fn len(&self) -> usize {
        self.materials.len()
    }

    /// Whether the registry is empty (never true for a loaded registry).
    pub fn is_empty(&self) -> bool {
        self.materials.is_empty()
    }

    /// Iterates `(id, material)` in id order.
    pub fn iter(&self) -> impl Iterator<Item = (MaterialId, &Material)> {
        self.materials
            .iter()
            .enumerate()
            .filter_map(|(i, m)| MaterialId::from_index(i).map(|id| (id, m)))
    }
}
