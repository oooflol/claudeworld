//! The plant layer as a save file (`plants_state.ron` in a world directory): every column with its
//! soil and stands, the nutrient and water books and the periods run.
//!
//! A world has tens of thousands of columns, so columns and stands are written as tuples without
//! field names, one compact line in all; species are named once in a table, so a save survives
//! new species and a change of their order. Columns are sorted by cell: the same state always
//! gives the same text.
//!
//! The roots are not saved as such: their published form follows from the columns. A save whose
//! books do not close is refused.

use super::{Cell, Column, Params, Placed, PlantLayer, Stand, WaterLedger, materialize};
use crate::soil::{ELEMENTS, NutrientLedger, SoilColumn};
use cw_data::SpeciesId;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

/// Version of the format this build writes.
const VERSION: u32 = 1;

/// Why a save of the plants cannot be used.
#[derive(Debug, Error)]
pub enum PlantsSaveError {
    /// The text is not a save, or the save cannot be written as text.
    #[error("plants save: {0}")]
    Format(String),
    /// Written by another version of the game.
    #[error("plants save of version {found}; this build reads {VERSION}")]
    Version {
        /// The version of the file.
        found: u32,
    },
    /// The save names a species the data does not have.
    #[error("plants save: unknown species `{0}`")]
    UnknownSpecies(String),
    /// The save contradicts itself.
    #[error("plants save: {0}")]
    Inconsistent(String),
}

/// A species of a save.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct SpeciesSave {
    name: String,
    /// Voxels in its plan: the voxel indices of the stands mean something only in the same plan.
    plan_voxels: u32,
}

/// The voxels of a stand: stage, ground height of the anchor, placed (plan index, position,
/// mass in mg), lost plan indices, how many of them burned, pending fruit (plan index, biomass
/// in mg at which it grows back), drawn by something else.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct VoxelsSave(
    u8,
    Option<i32>,
    Vec<(u32, [i32; 3], u64)>,
    Vec<u32>,
    u32,
    Vec<(u32, u64)>,
    bool,
);

/// A stand: index in the species table, biomass in mg, age in updates, elements in µg, their
/// remainders in thousandths of a µg, growth and loss not yet realised in µg, voxels (none: a
/// stand that never had any).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct StandSave(
    u16,
    u64,
    u32,
    [u64; ELEMENTS],
    [u32; ELEMENTS],
    (u32, u32),
    Option<VoxelsSave>,
);

/// A column: cell, available and organic stocks in µg, then (transpired water below a hydro unit
/// in nL, live and dead root cohesion in mPa, root depth in steps, soot in µg), and the stands.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct ColumnSave(
    Cell,
    [u64; ELEMENTS],
    [u64; ELEMENTS],
    (u64, u32, u32, u8, u64),
    Vec<StandSave>,
);

/// A saved plant layer (see [`PlantLayer::to_save`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlantsSave {
    version: u32,
    periods: u64,
    species: Vec<SpeciesSave>,
    ledger: NutrientLedger,
    water: WaterLedger,
    /// Transpired hydro units per climate block that were not released yet.
    pending_hu: Vec<((i32, i32), u64)>,
    columns: Vec<ColumnSave>,
}

impl PlantsSave {
    /// The save as (compact) RON text.
    pub fn to_ron(&self) -> Result<String, PlantsSaveError> {
        ron::to_string(self).map_err(|e| PlantsSaveError::Format(e.to_string()))
    }

    /// Parses RON text.
    pub fn from_ron(text: &str) -> Result<Self, PlantsSaveError> {
        let save: Self = ron::from_str(text).map_err(|e| PlantsSaveError::Format(e.to_string()))?;
        if save.version != VERSION {
            return Err(PlantsSaveError::Version {
                found: save.version,
            });
        }
        Ok(save)
    }

    /// Columns in the save.
    pub fn column_count(&self) -> usize {
        self.columns.len()
    }
}

fn save_stand(s: &Stand) -> StandSave {
    let bare = s.stage == 0
        && s.anchor_y.is_none()
        && s.placed.is_empty()
        && s.lost.is_empty()
        && s.burned == 0
        && s.pending_fruit.is_empty()
        && !s.no_voxels;
    let voxels = (!bare).then(|| {
        VoxelsSave(
            s.stage,
            s.anchor_y,
            s.placed.iter().map(|p| (p.idx, p.pos, p.mass_mg)).collect(),
            s.lost.clone(),
            s.burned,
            s.pending_fruit.clone(),
            s.no_voxels,
        )
    });
    StandSave(
        s.species.0,
        s.biomass_mg,
        s.age_updates,
        s.living_ug,
        s.elem_rem_milli_ug,
        (s.grow_acc_ug, s.loss_acc_ug),
        voxels,
    )
}

/// What the species table of a save means today: the id, and the voxels of its plan if they are
/// still the ones the save knew.
struct Known {
    id: SpeciesId,
    plan_voxels: Option<u32>,
}

fn load_stand(
    save: &StandSave,
    known: &[Known],
    has_plans: bool,
    cell: Cell,
) -> Result<Stand, PlantsSaveError> {
    let bad = |what: &str| PlantsSaveError::Inconsistent(format!("cell {cell:?}: {what}"));
    let StandSave(species, biomass_mg, age_updates, living_ug, rem, (grow, loss), voxels) = save;
    let k = known
        .get(usize::from(*species))
        .ok_or_else(|| bad("a stand of no species of the table"))?;
    let mut stand = Stand {
        biomass_mg: *biomass_mg,
        age_updates: *age_updates,
        living_ug: *living_ug,
        elem_rem_milli_ug: *rem,
        grow_acc_ug: *grow,
        loss_acc_ug: *loss,
        ..Stand::new(k.id)
    };
    let Some(VoxelsSave(stage, anchor_y, placed, lost, burned, fruit, no_voxels)) = voxels else {
        return Ok(stand);
    };
    stand.no_voxels = *no_voxels;
    // The shape of the species changed: the plant forgets its voxels and is drawn anew.
    let Some(len) = k.plan_voxels.filter(|_| has_plans) else {
        return Ok(stand);
    };
    let mut indices = (placed.iter().map(|p| p.0))
        .chain(lost.iter().copied())
        .chain(fruit.iter().map(|f| f.0));
    if indices.any(|i| i >= len) || usize::from(*stage) > materialize::STAGES {
        return Err(bad("a voxel outside the plan of its species"));
    }
    stand.stage = *stage;
    stand.anchor_y = *anchor_y;
    stand.placed = placed
        .iter()
        .map(|&(idx, pos, mass_mg)| Placed { idx, pos, mass_mg })
        .collect();
    stand.lost.clone_from(lost);
    stand.burned = *burned;
    stand.pending_fruit.clone_from(fruit);
    Ok(stand)
}

impl PlantLayer {
    fn plan_voxels(&self, species: usize) -> u32 {
        self.mat.as_ref().map_or(0, |m| m.plan_len(species)) as u32
    }

    /// The layer as a save; `periods` counts the updates every column has had.
    pub fn to_save(&self, periods: u64) -> PlantsSave {
        let mut columns: Vec<ColumnSave> = self
            .columns()
            .map(|(cell, c)| {
                ColumnSave(
                    cell,
                    c.soil.available_ug,
                    c.soil.organic_ug,
                    (
                        c.water_rem_nl,
                        c.live_root_mpa,
                        c.dead_root_mpa,
                        c.root_depth_q,
                        c.soot_ug,
                    ),
                    c.stands.iter().map(save_stand).collect(),
                )
            })
            .collect();
        columns.sort_unstable_by_key(|c| c.0);
        PlantsSave {
            version: VERSION,
            periods,
            species: self
                .registry()
                .iter()
                .map(|(id, s)| SpeciesSave {
                    name: s.name.clone(),
                    plan_voxels: self.plan_voxels(id.index()),
                })
                .collect(),
            ledger: self.books.ledger,
            water: self.books.water,
            pending_hu: self
                .books
                .pending_hu
                .iter()
                .map(|(&b, &hu)| (b, hu))
                .collect(),
            columns,
        }
    }

    /// Replaces the columns and the books with those of `save`; the settings, the habitat and the
    /// materials stay. Returns the periods the save has run. On an error nothing has changed.
    pub fn restore(&mut self, save: &PlantsSave) -> Result<u64, PlantsSaveError> {
        let known = save
            .species
            .iter()
            .map(|s| {
                let id = (self.registry().id_of(&s.name))
                    .ok_or_else(|| PlantsSaveError::UnknownSpecies(s.name.clone()))?;
                let same = s.plan_voxels == self.plan_voxels(id.index());
                Ok(Known {
                    id,
                    plan_voxels: same.then_some(s.plan_voxels),
                })
            })
            .collect::<Result<Vec<_>, PlantsSaveError>>()?;
        // Built aside with the same data, checked as a whole, then moved in.
        let mut new = Self::new(self.registry().clone(), self.cfg.clone());
        new.books.ledger = save.ledger;
        new.books.water = save.water;
        new.books.pending_hu = save.pending_hu.iter().copied().collect::<BTreeMap<_, _>>();
        for ColumnSave(cell, available_ug, organic_ug, rest, stands) in &save.columns {
            let mut stands = stands
                .iter()
                .map(|s| load_stand(s, &known, self.mat.is_some(), *cell))
                .collect::<Result<Vec<_>, _>>()?;
            sort_stands(&new.params, &mut stands);
            if stands.windows(2).any(|w| w[0].species == w[1].species) {
                return Err(PlantsSaveError::Inconsistent(format!(
                    "cell {cell:?}: a species twice"
                )));
            }
            let &(water_rem_nl, live_root_mpa, dead_root_mpa, root_depth_q, soot_ug) = rest;
            let column = Column {
                soil: SoilColumn {
                    available_ug: *available_ug,
                    organic_ug: *organic_ug,
                },
                stands,
                water_rem_nl,
                live_root_mpa,
                dead_root_mpa,
                root_depth_q,
                soot_ug,
            };
            (new.books.roots).set(*cell, column.root_cohesion_pa(), column.root_depth_m());
            let slice = new.slice_of(*cell);
            if new.slices[slice].insert(*cell, column).is_some() {
                return Err(PlantsSaveError::Inconsistent(format!(
                    "cell {cell:?} twice"
                )));
            }
        }
        if let Some(first) = new.check().into_iter().next() {
            return Err(PlantsSaveError::Inconsistent(first));
        }
        self.slices = new.slices;
        self.books = new.books;
        Ok(save.periods)
    }
}

/// Sorts the stands of a column: tallest species first, then by id.
pub(super) fn sort_stands(params: &Params, stands: &mut [Stand]) {
    let height_m = |s: &Stand| params.species[s.species.index()].height_m;
    stands.sort_by(|a, b| (height_m(b).total_cmp(&height_m(a))).then(a.species.cmp(&b.species)));
}
