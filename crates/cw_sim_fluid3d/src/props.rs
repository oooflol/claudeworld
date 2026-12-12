//! Material classes the water automaton needs, read from the registry (never matched by name,
//! except that the liquid used at the grid interface is the first liquid tagged `water`).

use cw_core::ids::MaterialId;
use cw_data::{MaterialRegistry, Phase};
use cw_voxel::Voxel;

/// Cell class: gas (open, empty).
pub(crate) const GAS: u8 = 0;
/// Cell class: a liquid voxel.
pub(crate) const LIQUID: u8 = 1;
/// Cell class: solid or granular matter, and everything water may not enter.
pub(crate) const WALL: u8 = 2;

/// Fill level of a full voxel.
pub const FULL: u32 = 255;

/// Errors of the water automaton setup.
#[derive(Debug, thiserror::Error)]
pub enum FluidError {
    /// The registry has no liquid tagged `water`.
    #[error("the registry has no liquid tagged `water`")]
    NoWater,
}

/// Per-material tables.
#[derive(Clone, Debug)]
pub struct Props {
    class: Vec<u8>,
    /// Materials the top-down ground scan sees through (`Material::canopy_permeable`).
    canopy: Vec<bool>,
    density: Vec<f32>,
    water: MaterialId,
}

impl Props {
    /// Builds the tables from the registry.
    pub fn new(registry: &MaterialRegistry) -> Result<Self, FluidError> {
        let n = registry
            .iter()
            .map(|(id, _)| id.index() + 1)
            .max()
            .unwrap_or(1);
        let mut class = vec![GAS; n];
        let mut canopy = vec![false; n];
        let mut density = vec![0.0; n];
        let mut water = None;
        for (id, m) in registry.iter() {
            let i = id.index();
            class[i] = match m.phase {
                Phase::Gas => GAS,
                Phase::Liquid => LIQUID,
                Phase::Solid | Phase::Granular => WALL,
            };
            canopy[i] = m.canopy_permeable;
            density[i] = m.density_kg_m3;
            if water.is_none() && m.phase == Phase::Liquid && m.tags.iter().any(|t| t == "water") {
                water = Some(id);
            }
        }
        Ok(Self {
            class,
            canopy,
            density,
            water: water.ok_or(FluidError::NoWater)?,
        })
    }

    /// The liquid the grid interface exchanges.
    pub fn water(&self) -> MaterialId {
        self.water
    }

    /// Class of a voxel's material.
    #[inline]
    pub(crate) fn class_of(&self, v: Voxel) -> u8 {
        self.class.get(v.material().index()).copied().unwrap_or(GAS)
    }

    /// Whether a voxel is terrain ground for the top-down ground scan: a wall that is not
    /// canopy-permeable. Canopy voxels are still walls for the 3D automaton (water cannot enter
    /// them), they just never make a cave ceiling.
    #[inline]
    pub(crate) fn is_ground(&self, v: Voxel) -> bool {
        self.class_of(v) == WALL
            && !self
                .canopy
                .get(v.material().index())
                .copied()
                .unwrap_or(false)
    }

    /// Density of a material in kg/m3.
    #[inline]
    pub(crate) fn density(&self, material: MaterialId) -> f32 {
        self.density.get(material.index()).copied().unwrap_or(0.0)
    }

    /// Makes `material` a liquid of the given density (tests of the layering rule).
    pub fn set_liquid_for_tests(&mut self, material: MaterialId, density_kg_m3: f32) {
        if let Some(d) = self.density.get_mut(material.index()) {
            *d = density_kg_m3;
            self.class[material.index()] = LIQUID;
        }
    }
}

/// Fill level 1..=255 of a liquid voxel (`aux` 0 means full).
#[inline]
pub(crate) fn fill_of(v: Voxel) -> u32 {
    match v.aux() {
        0 => FULL,
        a => u32::from(a),
    }
}

/// A liquid voxel of `material` with fill level `fill` (1..=255).
#[inline]
pub(crate) fn liquid(material: MaterialId, fill: u32) -> Voxel {
    debug_assert!((1..=FULL).contains(&fill));
    Voxel::from_material(material).with_aux(fill as u8)
}
