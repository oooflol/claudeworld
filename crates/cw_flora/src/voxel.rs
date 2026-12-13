//! Rasterizing a skeleton into 10 cm voxels and placing the result in a world.

use crate::skeleton::{BranchSegment, PlantSkeleton};
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::coords::VoxelPos;
use cw_core::glam::{IVec3, Vec3};
use cw_data::{GrowthForm, MaterialRegistry, PlantMorphology, PlantSpecies};
use cw_voxel::{Voxel, VoxelWorld};

/// Spacing of the points stamped along an axis, m. Below a voxel, so the stamped voxels of an
/// axis are always 26-connected.
const AXIS_STEP_M: f32 = 0.04;
const EMPTY: u8 = 0;
const WOOD: u8 = 1;
const LEAF: u8 = 2;
const FRUIT: u8 = 3;

/// The voxel materials a plant is built from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlantMaterials {
    /// Trunk and branches; `None` for a plant whose stems are as soft as its leaves.
    pub trunk: Option<Voxel>,
    /// Leaves, needles, blades.
    pub foliage: Voxel,
    /// Fruit, for species that bear it.
    pub fruit: Option<Voxel>,
}

impl PlantMaterials {
    /// Looks up the materials named by `species`; `None` if one of them is unknown.
    pub fn resolve(species: &PlantSpecies, mats: &MaterialRegistry) -> Option<Self> {
        let find = |name: &String| mats.id_of(name).map(Voxel::from_material);
        let optional = |name: &Option<String>| match name {
            Some(n) => find(n).map(Some),
            None => Some(None),
        };
        Some(Self {
            trunk: optional(&species.trunk_material)?,
            foliage: find(&species.foliage_material)?,
            fruit: optional(&species.fruit_material)?,
        })
    }
}

/// Hash of a voxel position to `[0, 1)`: a pure function, so overlapping tufts agree.
fn hash01(seed: u64, p: IVec3, salt: u64) -> f32 {
    let mut h = seed ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for c in [p.x, p.y, p.z] {
        h = (h ^ (c as i64 as u64)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 31;
    }
    h = (h ^ (h >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((h ^ (h >> 27)) >> 40) as f32 / 16_777_216.0
}

/// Voxel containing `p` (x and z voxels are centred on their integer, y voxels rest on it).
fn voxel_of(p: Vec3) -> IVec3 {
    IVec3::new(
        (p.x / VOXEL_SIZE_M).round() as i32,
        (p.y / VOXEL_SIZE_M).floor() as i32,
        (p.z / VOXEL_SIZE_M).round() as i32,
    )
}

/// Centre of a voxel, m.
fn centre_of(v: IVec3) -> Vec3 {
    Vec3::new(v.x as f32, v.y as f32 + 0.5, v.z as f32) * VOXEL_SIZE_M
}

/// Dense scratch grid over the bounding box of a plant.
struct Grid {
    lo: IVec3,
    dim: IVec3,
    cells: Vec<u8>,
}

impl Grid {
    fn new(lo: IVec3, hi: IVec3) -> Self {
        let dim = hi - lo + IVec3::ONE;
        let n = (dim.x as usize) * (dim.y as usize) * (dim.z as usize);
        Self {
            lo,
            dim,
            cells: vec![EMPTY; n],
        }
    }

    fn index(&self, v: IVec3) -> Option<usize> {
        let r = v - self.lo;
        let inside = r.cmpge(IVec3::ZERO).all() && r.cmplt(self.dim).all();
        inside.then(|| (r.x + self.dim.x * (r.y + self.dim.y * r.z)) as usize)
    }

    fn put(&mut self, v: IVec3, kind: u8, over: bool) {
        if let Some(i) = self.index(v)
            && (self.cells[i] == EMPTY || over && kind == WOOD)
        {
            self.cells[i] = kind;
        }
    }

    /// Marks the voxels within `r` m of `c`.
    fn ball(&mut self, c: Vec3, r: f32) {
        let reach = (r / VOXEL_SIZE_M).ceil() as i32;
        let o = voxel_of(c);
        for dz in -reach..=reach {
            for dy in -reach..=reach {
                for dx in -reach..=reach {
                    let v = o + IVec3::new(dx, dy, dz);
                    if centre_of(v).distance_squared(c) <= r * r {
                        self.put(v, WOOD, true);
                    }
                }
            }
        }
    }

    /// Rasterizes a tapered capsule.
    fn capsule(&mut self, s: &BranchSegment) {
        let len = s.start_m.distance(s.end_m);
        let n = ((len / AXIS_STEP_M).ceil() as usize).max(1);
        for i in 0..=n {
            let u = i as f32 / n as f32;
            let (p, r) = (s.start_m.lerp(s.end_m, u), s.r0_m + (s.r1_m - s.r0_m) * u);
            self.put(voxel_of(p), WOOD, true);
            let stride = ((0.4 * r / AXIS_STEP_M) as usize).max(1);
            if r >= VOXEL_SIZE_M * 0.5 && (i % stride == 0 || i == n) {
                self.ball(p, r);
            }
        }
    }
}

/// Segments that carry a tuft of leaves: the tip of every axis, and every joint of the primary
/// shoots of a herb (its fronds are foliage along their whole length).
fn bears_foliage(form: GrowthForm, s: &BranchSegment) -> bool {
    s.is_terminal || (form == GrowthForm::Herb && s.order == 1)
}

/// Rasterizes `skel` into voxels relative to the base of the plant, wood first, then foliage and
/// fruit. Wood is stamped continuously, so it forms one 26-connected body from `(0, 0, 0)`.
/// Foliage forms dappled ellipsoidal tufts at the shoot tips that hang lower the more negative
/// the gravitropism. From `growth_t = 0.5` a share `fruit_fraction` of the foliage is fruit.
pub fn voxelize(
    morph: &PlantMorphology,
    skel: &PlantSkeleton,
    mats: PlantMaterials,
    seed: u64,
    growth_t: f32,
) -> Vec<(IVec3, Voxel)> {
    let t = growth_t.clamp(0.0, 1.0);
    let droop = (-morph.gravitropism).max(0.0);
    let rx = morph.foliage_cluster_radius_m * (0.5 + 0.5 * t);
    let ry = rx * (1.0 + 1.2 * droop);
    let drop = 0.8 * (ry - rx);
    let margin = Vec3::new(rx, ry + drop, rx) + Vec3::splat(VOXEL_SIZE_M);
    let r_max = skel.segments.iter().map(|s| s.r0_m).fold(0.0, f32::max);
    let (mut lo, mut hi) = (Vec3::ZERO, Vec3::ZERO);
    for s in &skel.segments {
        for p in [s.start_m, s.end_m] {
            (lo, hi) = (lo.min(p), hi.max(p));
        }
    }
    let pad = margin + Vec3::splat(r_max);
    let mut grid = Grid::new(voxel_of(lo - pad), voxel_of(hi + pad));
    for s in &skel.segments {
        grid.capsule(s);
    }
    let fill = morph.foliage_density * (0.6 + 0.4 * skel.vigor);
    let fruit = mats.fruit.is_some() && t >= 0.5;
    for s in skel
        .segments
        .iter()
        .filter(|s| bears_foliage(morph.form, s))
    {
        let c = s.end_m - Vec3::Y * drop;
        let o = voxel_of(c);
        let reach = IVec3::new(
            (rx / VOXEL_SIZE_M).ceil() as i32,
            (ry / VOXEL_SIZE_M).ceil() as i32,
            (rx / VOXEL_SIZE_M).ceil() as i32,
        );
        for dz in -reach.z..=reach.z {
            for dy in -reach.y..=reach.y {
                for dx in -reach.x..=reach.x {
                    let v = o + IVec3::new(dx, dy, dz);
                    let d = (centre_of(v) - c) / Vec3::new(rx, ry, rx);
                    let d2 = d.length_squared();
                    if d2 > 1.0 || hash01(seed, v, 1) >= fill * (1.0 - 0.45 * d2) {
                        continue;
                    }
                    let kind = if fruit && hash01(seed, v, 2) < morph.fruit_fraction {
                        FRUIT
                    } else {
                        LEAF
                    };
                    grid.put(v, kind, false);
                }
            }
        }
    }
    let wood = mats.trunk.unwrap_or(mats.foliage);
    let mut out = Vec::new();
    for pass in [WOOD, LEAF, FRUIT] {
        for (i, &kind) in grid.cells.iter().enumerate() {
            if kind != pass {
                continue;
            }
            let i = i as i32;
            let (x, rest) = (i % grid.dim.x, i / grid.dim.x);
            let v = grid.lo + IVec3::new(x, rest % grid.dim.y, rest / grid.dim.y);
            let voxel = match kind {
                WOOD => wood,
                FRUIT => mats.fruit.unwrap_or(mats.foliage),
                _ => mats.foliage,
            };
            out.push((v, voxel));
        }
    }
    out
}

/// Stamps `voxels` into `world` with the base of the plant at `anchor` (the first air voxel
/// above the ground). Voxels outside the world are skipped. Wood, the material of the first
/// voxel, replaces air and foliage; foliage and fruit only fill air. The lowest wood voxels
/// also grow two voxels down into any air beneath them, so a trunk on a slope never floats.
pub fn stamp_into_world(world: &mut VoxelWorld, anchor: VoxelPos, voxels: &[(IVec3, Voxel)]) {
    let Some(&(_, wood)) = voxels.first() else {
        return;
    };
    let bounds = world.bounds();
    // Materials of the list that wood may push aside: its leaves and fruit.
    let mut soft = Vec::new();
    for &(_, v) in voxels {
        if v.material() != wood.material() && !soft.contains(&v.material()) {
            soft.push(v.material());
        }
    }
    let put = |world: &mut VoxelWorld, p: IVec3, v: Voxel, is_wood: bool| {
        let pos = VoxelPos(anchor.0 + p);
        if !bounds.contains(pos) {
            return;
        }
        let there = world.get(pos);
        let replaces = there.is_air() || is_wood && soft.contains(&there.material());
        if replaces {
            world.set(pos, v);
        }
    };
    for &(p, v) in voxels {
        let is_wood = v == wood;
        put(world, p, v, is_wood);
        if is_wood && p.y == 0 {
            for down in 1..=2 {
                put(world, p - IVec3::new(0, down, 0), v, false);
            }
        }
    }
}
