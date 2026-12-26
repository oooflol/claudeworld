//! Voxel materialisation of the plant population layer (M7a task C).
//!
//! A stand of a species with a voxel plan (ground cover, shrub or tree, decided from the species
//! data: a trunk material and the canopy height, a fruit material) is drawn into the
//! [`VoxelWorld`] in stages 1 to 3, each stage a superset of the one before: grass blades on the
//! ground, a bush with its berries, a sapling that grows into a tree. Nothing here names a species
//! or a material: shapes come from the data's materials and heights.
//!
//! # Mass
//!
//! Every plan voxel accounts for `mass_mg` of the stand's biomass: the mass of a voxel of its
//! material (`density * 1000` mg), scaled down by an integer ratio when the whole plan would weigh
//! more than half of what one 0.4 m cell of the species can hold at all (a cell is 0.16 m^2: a
//! tree of real mass cannot stand on it). A stage is reached once the biomass covers the mass of
//! all its voxels (5 % more, so a stand at the margin does not flicker) and left again when it
//! falls below. Placing and removing the voxels of a stage book nothing: the voxels are a view of
//! the biomass, which stays where it was.
//!
//! # External edits
//!
//! Every update of a column checks the voxels it placed:
//! - a voxel that is air now (or anything but ash) was chopped, dug or picked: its mass and the
//!   elements in it leave the stand and are booked as `harvested` (a picked fruit grows back once
//!   the stand has grown by its mass);
//! - a voxel that is a material tagged `ash` burned: its carbon and nitrogen are booked as
//!   `co2_out`, its phosphorus and potassium go to the soil as ash (`combusted` and `ash_in`);
//!   a stand that lost more than three quarters of its stage's voxels is burnt out and the rest
//!   of its tissue goes to the litter.

use super::{Books, Cell, Column, Params, Placed, PlantLayer, Stand};
use crate::soil::{C, ELEMENTS, K, N, P};
use cw_core::coords::VoxelPos;
use cw_core::glam::IVec3;
use cw_core::ids::MaterialId;
use cw_core::rng::{Pcg32, derive_seed};
use cw_data::{MaterialRegistry, Phase, PlantRegistry, PlantSpecies, SpeciesId};
use cw_flora::{EnvFactors, PlantMaterials, generate_skeleton, voxelize};
use cw_voxel::{ChunkSlot, Voxel, VoxelWorld};
use std::collections::BTreeSet;
use std::sync::Arc;

/// Voxel columns along one side of a cell (the cell is 0.4 m).
const CELL_VOXELS: i32 = 4;
/// Cells between two tree anchors (a tree stands in one cell of each block of this many cells
/// per side; the other stands of the block hold biomass without voxels).
const TREE_BLOCK_CELLS: i32 = 8;
/// Cells between two shrub anchors.
const SHRUB_BLOCK_CELLS: i32 = 2;
/// The plan of a species weighs at most this share of the carrying capacity of a cell.
const PLAN_MASS_SHARE: f64 = 0.5;
/// Highest stage.
pub(super) const STAGES: usize = 3;
/// Shapes of the tree stages: trunk height as a share of the full height, and the horizontal
/// and vertical radii of the crown in voxels (the last stage scales with the height).
const TREE_TRUNK_SHARE: [f32; STAGES] = [0.25, 0.6, 1.0];
/// `cw_flora` growth parameter of the three stages of a tree.
const TREE_GROWTH_T: [f32; STAGES] = [0.20, 0.42, 0.65];
/// `cw_flora` growth parameter of the three stages of a shrub.
const SHRUB_GROWTH_T: [f32; STAGES] = [0.35, 0.65, 0.95];
/// Longest trunk of a tree in voxels (4 m: the voxel plan is a stylised version of the plant).
const TREE_MAX_HEIGHT_VOXELS: i32 = 40;
/// Shortest full trunk.
const TREE_MIN_HEIGHT_VOXELS: i32 = 12;
/// Share of burnt voxels above which a plant is burnt out (in quarters).
const BURNT_OUT_QUARTERS: u32 = 3;

/// What happened during materialisation (summed over calls).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MaterializeStats {
    /// Voxels placed.
    pub placed: u64,
    /// Voxels removed because the stand shrank.
    pub removed: u64,
    /// Voxels found chopped, dug or picked.
    pub harvested: u64,
    /// Voxels found burnt.
    pub burned: u64,
    /// Stands burnt out.
    pub burnt_out: u64,
}

impl MaterializeStats {
    fn add(&mut self, o: &Self) {
        self.placed += o.placed;
        self.removed += o.removed;
        self.harvested += o.harvested;
        self.burned += o.burned;
        self.burnt_out += o.burnt_out;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Cover,
    Shrub,
    Tree,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Trunk,
    Foliage,
    Fruit,
}

#[derive(Clone, Debug)]
struct PlanVoxel {
    /// Offset from the anchor (ground cover: `x` is the slot, `y` and `z` zero).
    off: [i32; 3],
    material: MaterialId,
    role: Role,
    /// First stage that has this voxel, 1 to 3.
    min_stage: u8,
    mass_mg: u64,
}

#[derive(Clone, Debug)]
struct SpeciesPlan {
    kind: Kind,
    voxels: Vec<PlanVoxel>,
    /// Mass of all voxels up to each stage (index 0 is 0).
    cost: [u64; STAGES + 1],
    /// Number of voxels up to each stage.
    count: [u32; STAGES + 1],
}

impl SpeciesPlan {
    fn block(&self) -> i32 {
        match self.kind {
            Kind::Cover => 1,
            Kind::Shrub => SHRUB_BLOCK_CELLS,
            Kind::Tree => TREE_BLOCK_CELLS,
        }
    }

    /// Whether the stand of `species` in `cell` is the one of its block that carries voxels.
    fn eligible(&self, cell: Cell, species: SpeciesId) -> bool {
        let b = self.block();
        if b == 1 {
            return true;
        }
        let seed = derive_seed(
            0x7EE5_0001,
            &[
                cell.0.div_euclid(b) as u32 as u64,
                cell.1.div_euclid(b) as u32 as u64,
                u64::from(species.0),
            ],
        );
        let mut rng = Pcg32::from_seed(seed);
        let ox = rng.range_i32(0, b);
        let oz = rng.range_i32(0, b);
        cell.0.rem_euclid(b) == ox && cell.1.rem_euclid(b) == oz
    }

    /// The voxel column (absolute) of every slot or the anchor of `cell`.
    fn columns(&self, cell: Cell, species: SpeciesId) -> Columns {
        let mut rng = Pcg32::from_seed(derive_seed(
            0x7EE5_0002,
            &[
                cell.0 as u32 as u64,
                cell.1 as u32 as u64,
                u64::from(species.0),
            ],
        ));
        let mut perm: [u8; 16] = std::array::from_fn(|i| i as u8);
        for i in (1..16).rev() {
            let j = rng.range_i32(0, i as i32 + 1) as usize;
            perm.swap(i, j);
        }
        let o = (cell.0 * CELL_VOXELS, cell.1 * CELL_VOXELS);
        Columns { perm, origin: o }
    }
}

struct Columns {
    perm: [u8; 16],
    origin: (i32, i32),
}

impl Columns {
    fn column(&self, slot: usize) -> (i32, i32) {
        let c = i32::from(self.perm[slot]);
        (
            self.origin.0 + c % CELL_VOXELS,
            self.origin.1 + c / CELL_VOXELS,
        )
    }
}

/// The voxel plans of all species and the material classes the reconciliation needs.
pub(crate) struct MatTables {
    materials: Arc<MaterialRegistry>,
    species: Vec<SpeciesPlan>,
    /// Per material index: tagged `ash`.
    ash: Vec<bool>,
    /// Per material index: used by some plant (never ground).
    plant: Vec<bool>,
    /// Per material index: solid or granular, so a plant can stand on it.
    ground: Vec<bool>,
}

impl MatTables {
    pub(crate) fn materials(&self) -> Arc<MaterialRegistry> {
        Arc::clone(&self.materials)
    }

    pub(crate) fn new(
        registry: &PlantRegistry,
        materials: Arc<MaterialRegistry>,
        params: &Params,
    ) -> Result<Self, String> {
        let mut species = Vec::with_capacity(registry.len());
        let mut plant = vec![false; materials.len()];
        for (id, s) in registry.iter() {
            let bmax = params.species[id.index()].bmax_mg;
            let plan = build_plan(id, s, &materials, bmax)?;
            for v in &plan.voxels {
                if let Some(slot) = plant.get_mut(v.material.index()) {
                    *slot = true;
                }
            }
            species.push(plan);
        }
        let mut ash = vec![false; materials.len()];
        let mut ground = vec![false; materials.len()];
        for (id, m) in materials.iter() {
            ash[id.index()] = m.tags.iter().any(|t| t == "ash");
            ground[id.index()] = matches!(m.phase, Phase::Solid | Phase::Granular)
                && !plant[id.index()]
                && !ash[id.index()];
        }
        Ok(Self {
            materials,
            species,
            ash,
            plant,
            ground,
        })
    }

    /// Voxels in the plan of the species with index `species`.
    pub(crate) fn plan_len(&self, species: usize) -> usize {
        self.species.get(species).map_or(0, |p| p.voxels.len())
    }

    fn is_ash(&self, m: MaterialId) -> bool {
        self.ash.get(m.index()).copied().unwrap_or(false)
    }
}

fn build_plan(
    species_id: SpeciesId,
    s: &PlantSpecies,
    materials: &MaterialRegistry,
    bmax_mg: f64,
) -> Result<SpeciesPlan, String> {
    let id = |name: &str| {
        materials
            .id_of(name)
            .ok_or_else(|| format!("species `{}`: unknown material `{name}`", s.name))
    };
    let foliage = id(&s.foliage_material)?;
    let trunk = s.trunk_material.as_deref().map(id).transpose()?;
    let fruit = s.fruit_material.as_deref().map(id).transpose()?;
    let kind = if trunk.is_none() {
        Kind::Cover
    } else if fruit.is_none() && s.canopy_height_m >= 3.0 {
        Kind::Tree
    } else {
        Kind::Shrub
    };
    let mut voxels: Vec<PlanVoxel> = Vec::new();
    let mut seen: BTreeSet<[i32; 3]> = BTreeSet::new();
    let mut push = |off: [i32; 3], role: Role, material: MaterialId, stage: u8| {
        if seen.insert(off) {
            voxels.push(PlanVoxel {
                off,
                material,
                role,
                min_stage: stage,
                mass_mg: 0,
            });
        }
    };
    let flora = match (&s.morphology, kind) {
        (Some(morph), Kind::Shrub | Kind::Tree) => {
            PlantMaterials::resolve(s, materials).map(|m| (morph, m))
        }
        _ => None,
    };
    if let Some((morph, mats)) = flora {
        let ts = if kind == Kind::Tree {
            TREE_GROWTH_T
        } else {
            SHRUB_GROWTH_T
        };
        let seed = derive_seed(0xF102_A001, &[u64::from(species_id.0)]);
        for (st, &t) in ts.iter().enumerate() {
            let skel = generate_skeleton(morph, seed, t, EnvFactors::default());
            for (off, v) in voxelize(morph, &skel, mats, seed, t) {
                let role = if Some(v.material()) == trunk {
                    Role::Trunk
                } else if Some(v.material()) == fruit {
                    Role::Fruit
                } else {
                    Role::Foliage
                };
                push([off.x, off.y, off.z], role, v.material(), st as u8 + 1);
            }
        }
    } else {
        match kind {
            Kind::Cover => {
                for (slot, stage) in [(0, 1), (1, 2), (2, 2), (3, 3)] {
                    push([slot, 0, 0], Role::Foliage, foliage, stage);
                }
            }
            Kind::Shrub => {
                let stem = trunk.unwrap_or(foliage);
                let stem_role = if trunk.is_some() {
                    Role::Trunk
                } else {
                    Role::Foliage
                };
                push([0, 0, 0], stem_role, stem, 1);
                push([0, 1, 0], Role::Foliage, foliage, 1);
                for off in [[1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1]] {
                    push(off, Role::Foliage, foliage, 2);
                }
                for off in [[1, 1, 0], [-1, 1, 0], [0, 1, 1], [0, 1, -1], [0, 2, 0]] {
                    push(off, Role::Foliage, foliage, 3);
                }
                if let Some(f) = fruit {
                    push([1, 0, 1], Role::Fruit, f, 2);
                    for off in [[-1, 0, -1], [1, 0, -1], [-1, 0, 1]] {
                        push(off, Role::Fruit, f, 3);
                    }
                }
            }
            Kind::Tree => {
                let trunk = trunk.unwrap_or(foliage);
                let full = ((s.canopy_height_m * 3.0) as i32)
                    .clamp(TREE_MIN_HEIGHT_VOXELS, TREE_MAX_HEIGHT_VOXELS);
                let rh = [1, 2, (full / 10).max(3)];
                let rv = [1, 2, (full / 14).max(2)];
                for st in 0..STAGES {
                    let stage = st as u8 + 1;
                    let t = ((full as f32 * TREE_TRUNK_SHARE[st]) as i32).max(4);
                    for dy in 0..t {
                        push([0, dy, 0], Role::Trunk, trunk, stage);
                    }
                    let centre = t - 1;
                    let (h, v) = (rh[st], rv[st]);
                    for dy in -v..=v {
                        for dz in -h..=h {
                            for dx in -h..=h {
                                // Inside the ellipsoid, integer arithmetic.
                                if (dx * dx + dz * dz) * v * v + dy * dy * h * h <= h * h * v * v
                                    && !(dx == 0 && dz == 0 && centre + dy < t)
                                {
                                    push([dx, centre + dy, dz], Role::Foliage, foliage, stage);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // Masses: a voxel of the material, scaled to fit the cell when needed.
    let raw: Vec<u64> = voxels
        .iter()
        .map(|v| materials.voxel_mass_mg(v.material).max(1))
        .collect();
    let total: u64 = raw.iter().sum();
    let cap = (bmax_mg * PLAN_MASS_SHARE) as u64;
    for (v, r) in voxels.iter_mut().zip(&raw) {
        v.mass_mg = if total > cap {
            (u128::from(*r) * u128::from(cap) / u128::from(total)).max(1) as u64
        } else {
            *r
        };
    }
    let mut cost = [0u64; STAGES + 1];
    let mut count = [0u32; STAGES + 1];
    for v in &voxels {
        for st in usize::from(v.min_stage)..=STAGES {
            cost[st] += v.mass_mg;
            count[st] += 1;
        }
    }
    Ok(SpeciesPlan {
        kind,
        voxels,
        cost,
        count,
    })
}

enum Ground {
    /// A chunk on the way was not loaded.
    Unloaded,
    /// No ground a plant can stand on.
    None,
    /// The top ground voxel is at this height.
    At(i32),
}

/// The highest voxel of the column `(x, z)` that is not air, a plant or ash.
fn ground_top(world: &VoxelWorld, t: &MatTables, x: i32, z: i32) -> Ground {
    let b = world.bounds();
    if x < b.min.0.x || x >= b.max.0.x || z < b.min.0.z || z >= b.max.0.z {
        return Ground::None;
    }
    let mut y = b.max.0.y - 1;
    let mut unloaded = false;
    while y >= b.min.0.y {
        let cp = VoxelPos(IVec3::new(x, y, z)).chunk();
        let chunk_floor = cp.origin().0.y;
        match world.slot(cp) {
            None => {
                unloaded = true;
                y = chunk_floor - 1;
            }
            Some(ChunkSlot::Uniform(v)) if *v == Voxel::AIR => y = chunk_floor - 1,
            _ => {
                while y >= chunk_floor.max(b.min.0.y) {
                    let m = world.get(VoxelPos(IVec3::new(x, y, z))).material();
                    if m.index() != 0 {
                        if t.ground.get(m.index()).copied().unwrap_or(false) {
                            return Ground::At(y);
                        }
                        let skip = t.plant.get(m.index()).copied().unwrap_or(false) || t.is_ash(m);
                        if !skip {
                            return Ground::None;
                        }
                    }
                    y -= 1;
                }
            }
        }
    }
    if unloaded {
        Ground::Unloaded
    } else {
        Ground::None
    }
}

enum Place {
    Done,
    Retry,
    Blocked,
}

fn try_place(world: &mut VoxelWorld, pos: VoxelPos, material: MaterialId) -> Place {
    if !world.bounds().contains(pos) {
        return Place::Blocked;
    }
    if !world.is_loaded(pos.chunk()) {
        return Place::Retry;
    }
    if world.get(pos) != Voxel::AIR {
        return Place::Blocked;
    }
    if world.set(pos, Voxel::from_material(material)) {
        Place::Done
    } else {
        Place::Retry
    }
}

/// Takes `mg` of biomass out of `stand` together with its share of every element; returns the
/// elements taken, in micrograms.
fn take_mass(stand: &mut Stand, mg: u64) -> [u64; ELEMENTS] {
    let m = mg.min(stand.biomass_mg);
    let mut out = [0u64; ELEMENTS];
    if m == 0 {
        return out;
    }
    for e in 0..ELEMENTS {
        out[e] = if m >= stand.biomass_mg {
            stand.living_ug[e]
        } else {
            (u128::from(stand.living_ug[e]) * u128::from(m) / u128::from(stand.biomass_mg)) as u64
        };
        stand.living_ug[e] -= out[e];
    }
    stand.biomass_mg -= m;
    out
}

fn lost_cost(plan: &SpeciesPlan, stand: &Stand, stage: usize) -> u64 {
    stand
        .lost
        .iter()
        .map(|&i| &plan.voxels[i as usize])
        .filter(|v| usize::from(v.min_stage) <= stage)
        .map(|v| v.mass_mg)
        .sum()
}

fn step_stand(
    t: &MatTables,
    books: &mut Books,
    cell: Cell,
    col: &mut Column,
    i: usize,
    world: &mut VoxelWorld,
    stats: &mut MaterializeStats,
) {
    let species = col.stands[i].species;
    let Some(plan) = t.species.get(species.index()) else {
        return;
    };
    {
        let stand = &col.stands[i];
        if stand.no_voxels {
            return;
        }
        // The cheap exit: nothing stands and the stand is too small for the first stage.
        if stand.placed.is_empty()
            && stand.stage == 0
            && u128::from(stand.biomass_mg) * 20 < u128::from(plan.cost[1]) * 21
        {
            return;
        }
        if !plan.eligible(cell, species) {
            return;
        }
        // A voxel in an unloaded chunk cannot be looked at: try again later.
        if stand
            .placed
            .iter()
            .any(|p| !world.is_loaded(VoxelPos(IVec3::from(p.pos)).chunk()))
        {
            return;
        }
    }

    // 1. What happened to the voxels since the last visit.
    let Column { soil, stands, .. } = col;
    let stand = &mut stands[i];
    let mut picked: Vec<(u32, u64)> = Vec::new();
    let old = std::mem::take(&mut stand.placed);
    let mut kept = Vec::with_capacity(old.len());
    for p in old {
        let pv = &plan.voxels[p.idx as usize];
        let now = world.get(VoxelPos(IVec3::from(p.pos))).material();
        if now == pv.material {
            kept.push(p);
            continue;
        }
        let el = take_mass(stand, p.mass_mg);
        if t.is_ash(now) {
            books.ledger.co2_out[C] += u128::from(el[C]);
            books.ledger.co2_out[N] += u128::from(el[N]);
            books.ledger.combusted[P] += u128::from(el[P]);
            books.ledger.combusted[K] += u128::from(el[K]);
            soil.add_ash([0, 0, el[P], el[K]], &mut books.ledger);
            stand.burned += 1;
            stand.lost.push(p.idx);
            stats.burned += 1;
        } else {
            for e in 0..ELEMENTS {
                books.ledger.harvested[e] += u128::from(el[e]);
            }
            if pv.role == Role::Fruit {
                picked.push((p.idx, p.mass_mg));
            } else {
                stand.lost.push(p.idx);
            }
            stats.harvested += 1;
        }
    }
    stand.placed = kept;
    for (idx, mass) in picked {
        stand.pending_fruit.push((idx, stand.biomass_mg + mass));
    }

    // 2. Burnt out: the rest of the tissue becomes litter.
    let stage_voxels = plan.count[usize::from(stand.stage).min(STAGES)];
    if stand.stage > 0 && stand.burned > 0 && stand.burned * 4 > stage_voxels * BURNT_OUT_QUARTERS {
        for e in 0..ELEMENTS {
            soil.organic_ug[e] += stand.living_ug[e];
            stand.living_ug[e] = 0;
        }
        stand.biomass_mg = 0;
        stand.placed.clear();
        stand.stage = 0;
        stats.burnt_out += 1;
        return;
    }
    if stand.biomass_mg == 0 {
        stand.placed.clear();
        return;
    }

    // 3. The stage the biomass pays for.
    let cost = |stand: &Stand, s: usize| plan.cost[s].saturating_sub(lost_cost(plan, stand, s));
    let mut stage = usize::from(stand.stage);
    loop {
        if stage >= STAGES {
            break;
        }
        let next = cost(stand, stage + 1);
        if next > 0 && u128::from(stand.biomass_mg) * 20 >= u128::from(next) * 21 {
            stage += 1;
        } else {
            break;
        }
    }
    while stage > 0 && stand.biomass_mg < cost(stand, stage) {
        stage -= 1;
    }
    // Voxels of a stage that is gone.
    if stage < usize::from(stand.stage) {
        let old = std::mem::take(&mut stand.placed);
        for p in old {
            let pv = &plan.voxels[p.idx as usize];
            if usize::from(pv.min_stage) > stage {
                if world.set(VoxelPos(IVec3::from(p.pos)), Voxel::AIR) {
                    stats.removed += 1;
                } else {
                    stand.placed.push(p);
                }
            } else {
                stand.placed.push(p);
            }
        }
        stand
            .pending_fruit
            .retain(|&(i, _)| usize::from(plan.voxels[i as usize].min_stage) <= stage);
    }
    stand.stage = stage as u8;
    if stage == 0 {
        return;
    }

    // 4. Place what is missing (a new stage, grown fruit), as far as the biomass pays for it.
    let lost_in_stage = stand
        .lost
        .iter()
        .filter(|&&i| usize::from(plan.voxels[i as usize].min_stage) <= stage)
        .count();
    let missing =
        stand.placed.len() + lost_in_stage + stand.pending_fruit.len() < plan.count[stage] as usize;
    let ripe = stand
        .pending_fruit
        .iter()
        .any(|&(_, need)| stand.biomass_mg >= need);
    if !missing && !ripe {
        return;
    }
    let columns = plan.columns(cell, species);
    let mut placed_mass: u64 = stand.placed.iter().map(|p| p.mass_mg).sum();
    // Plan voxels that are placed or lost (a plan can have tens of thousands of voxels).
    let mut done = vec![false; plan.voxels.len()];
    for p in &stand.placed {
        done[p.idx as usize] = true;
    }
    for &l in &stand.lost {
        done[l as usize] = true;
    }
    for idx in 0..plan.voxels.len() {
        let pv = &plan.voxels[idx];
        let idx32 = idx as u32;
        if usize::from(pv.min_stage) > stage || done[idx] {
            continue;
        }
        let pending = stand.pending_fruit.iter().position(|&(i, _)| i == idx32);
        if let Some(k) = pending
            && stand.biomass_mg < stand.pending_fruit[k].1
        {
            continue;
        }
        if placed_mass + pv.mass_mg > stand.biomass_mg {
            continue;
        }
        let (x, y, z) = match plan.kind {
            Kind::Cover => {
                let (x, z) = columns.column(pv.off[0] as usize);
                match ground_top(world, t, x, z) {
                    Ground::At(g) => (x, g + 1, z),
                    Ground::Unloaded => continue,
                    Ground::None => {
                        stand.lost.push(idx32);
                        continue;
                    }
                }
            }
            Kind::Shrub | Kind::Tree => {
                let (ax, az) = {
                    // The anchor column is the first slot of the permutation.
                    columns.column(0)
                };
                let g = match stand.anchor_y {
                    Some(g) => g,
                    None => match ground_top(world, t, ax, az) {
                        Ground::At(g) => {
                            stand.anchor_y = Some(g);
                            g
                        }
                        // Water or air under the anchor, or the chunk is not there yet: wait.
                        Ground::Unloaded | Ground::None => break,
                    },
                };
                (ax + pv.off[0], g + 1 + pv.off[1], az + pv.off[2])
            }
        };
        match try_place(world, VoxelPos(IVec3::new(x, y, z)), pv.material) {
            Place::Done => {
                stand.placed.push(Placed {
                    idx: idx32,
                    pos: [x, y, z],
                    mass_mg: pv.mass_mg,
                });
                placed_mass += pv.mass_mg;
                if let Some(k) = pending {
                    stand.pending_fruit.remove(k);
                }
                stats.placed += 1;
            }
            Place::Retry => {}
            Place::Blocked => {
                stand.lost.push(idx32);
                if let Some(k) = pending {
                    stand.pending_fruit.remove(k);
                }
            }
        }
    }
}

impl PlantLayer {
    /// Attaches the materials, which turns the voxel plans on: from now on
    /// [`PlantLayer::materialize_slice`] draws the stands into the world.
    pub fn set_materials(&mut self, materials: Arc<MaterialRegistry>) -> Result<(), String> {
        self.mat = Some(MatTables::new(
            &self.params.registry,
            materials,
            &self.params,
        )?);
        Ok(())
    }

    /// What materialisation did so far.
    pub fn materialize_stats(&self) -> &MaterializeStats {
        &self.mat_stats
    }

    /// Reconciles and draws the stands of the slice of `tick` (the one `update_slice` just
    /// updated): finds chopped, picked and burnt voxels and books them, promotes and demotes
    /// stages and places the voxels. Does nothing without materials. Never touches an unloaded
    /// chunk and never overwrites a voxel that is not air.
    pub fn materialize_slice(&mut self, tick: u64, world: &mut VoxelWorld) -> MaterializeStats {
        let slice = (tick % self.params.period) as usize;
        self.materialize_one(slice, world)
    }

    /// Runs [`PlantLayer::materialize_slice`] for every slice (tests and fast-forward).
    pub fn materialize_all(&mut self, world: &mut VoxelWorld) -> MaterializeStats {
        let mut total = MaterializeStats::default();
        for s in 0..self.slices.len() {
            total.add(&self.materialize_one(s, world));
        }
        total
    }

    fn materialize_one(&mut self, slice: usize, world: &mut VoxelWorld) -> MaterializeStats {
        let mut stats = MaterializeStats::default();
        let Self {
            slices, books, mat, ..
        } = self;
        let Some(t) = mat.as_ref() else {
            return stats;
        };
        for (&cell, col) in slices[slice].iter_mut() {
            for i in 0..col.stands.len() {
                step_stand(t, books, cell, col, i, world, &mut stats);
            }
            col.stands.retain(|s| s.biomass_mg > 0);
        }
        self.mat_stats.add(&stats);
        stats
    }
}
