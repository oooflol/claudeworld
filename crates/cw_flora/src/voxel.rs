//! Rasterizing a skeleton into 10 cm voxels and placing the result in a world.

use crate::skeleton::{BranchSegment, PlantSkeleton};
use cw_core::consts::VOXEL_SIZE_M;
use cw_core::coords::VoxelPos;
use cw_core::glam::{IVec3, Vec3};
use cw_data::{GrowthForm, MaterialRegistry, PlantMorphology, PlantSpecies};
use cw_voxel::{Voxel, VoxelWorld};

/// Spacing of the points stamped along an axis, m.
const AXIS_STEP_M: f32 = 0.04;
const EMPTY: u8 = 0;
const WOOD: u8 = 1;
const LEAF: u8 = 2;
const FRUIT: u8 = 3;

const FACE_DIRS: [IVec3; 6] = [
    IVec3::X,
    IVec3::NEG_X,
    IVec3::Y,
    IVec3::NEG_Y,
    IVec3::Z,
    IVec3::NEG_Z,
];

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

/// Hash of a voxel position to `[0, 1)`: a pure function, so overlapping sprays agree.
fn hash01(seed: u64, p: IVec3, salt: u64) -> f32 {
    let mut h = seed ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for c in [p.x, p.y, p.z] {
        h = (h ^ (c as i64 as u64)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 31;
    }
    h = (h ^ (h >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((h ^ (h >> 27)) >> 40) as f32 / 16_777_216.0
}

/// Smooth trilinear value noise in `[0, 1]` used to break up foliage spray silhouettes.
fn vnoise3(seed: u64, p: Vec3) -> f32 {
    let i = p.floor().as_ivec3();
    let f = p - i.as_vec3();
    let u = f * f * (Vec3::splat(3.0) - 2.0 * f);
    let c = |dx, dy, dz| hash01(seed, i + IVec3::new(dx, dy, dz), 7);
    let x00 = c(0, 0, 0) + (c(1, 0, 0) - c(0, 0, 0)) * u.x;
    let x10 = c(0, 1, 0) + (c(1, 1, 0) - c(0, 1, 0)) * u.x;
    let x01 = c(0, 0, 1) + (c(1, 0, 1) - c(0, 0, 1)) * u.x;
    let x11 = c(0, 1, 1) + (c(1, 1, 1) - c(0, 1, 1)) * u.x;
    let y0 = x00 + (x10 - x00) * u.y;
    let y1 = x01 + (x11 - x01) * u.y;
    y0 + (y1 - y0) * u.z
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

    fn get(&self, v: IVec3) -> u8 {
        self.index(v).map_or(EMPTY, |i| self.cells[i])
    }

    fn put(&mut self, v: IVec3, kind: u8, over: bool) {
        if let Some(i) = self.index(v)
            && (self.cells[i] == EMPTY || over && kind == WOOD)
        {
            self.cells[i] = kind;
        }
    }

    /// Walks from `from` to `to` one face-adjacent step at a time, stamping `WOOD`, so thin
    /// branches stay 6-connected for structural checks.
    fn bridge_wood(&mut self, mut cur: IVec3, to: IVec3) {
        self.put(cur, WOOD, true);
        while cur != to {
            let d = to - cur;
            if d.x != 0 {
                cur.x += d.x.signum();
            } else if d.y != 0 {
                cur.y += d.y.signum();
            } else {
                cur.z += d.z.signum();
            }
            self.put(cur, WOOD, true);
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

    /// Rasterizes a tapered, 6-connected capsule.
    fn capsule(&mut self, s: &BranchSegment) {
        let len = s.start_m.distance(s.end_m);
        let n = ((len / AXIS_STEP_M).ceil() as usize).max(1);
        let mut prev = voxel_of(s.start_m);
        self.put(prev, WOOD, true);
        for i in 0..=n {
            let u = i as f32 / n as f32;
            let (p, r) = (s.start_m.lerp(s.end_m, u), s.r0_m + (s.r1_m - s.r0_m) * u);
            let cur = voxel_of(p);
            self.bridge_wood(prev, cur);
            prev = cur;
            let stride = ((0.4 * r / AXIS_STEP_M) as usize).max(1);
            if r >= VOXEL_SIZE_M * 0.5 && (i % stride == 0 || i == n) {
                self.ball(p, r);
            }
        }
    }

    /// Stamps one flattened, noise-warped organic leaf spray around `c`.
    #[allow(clippy::too_many_arguments)]
    fn spray(
        &mut self,
        c: Vec3,
        rx: f32,
        ry: f32,
        fill: f32,
        fruit: bool,
        fruit_frac: f32,
        seed: u64,
    ) {
        let o = voxel_of(c);
        let reach = IVec3::new(
            (rx / VOXEL_SIZE_M).ceil() as i32 + 1,
            (ry / VOXEL_SIZE_M).ceil() as i32 + 1,
            (rx / VOXEL_SIZE_M).ceil() as i32 + 1,
        );
        // Scale threshold by fill so sparser vigor shrinks the organic spray instead of leaving
        // disconnected single-voxel confetti.
        let limit = 0.72 + 0.28 * fill;
        for dz in -reach.z..=reach.z {
            for dy in -reach.y..=reach.y {
                for dx in -reach.x..=reach.x {
                    let v = o + IVec3::new(dx, dy, dz);
                    let d = (centre_of(v) - c) / Vec3::new(rx, ry, rx);
                    let warp = (vnoise3(seed, v.as_vec3() * 0.35) - 0.5) * 0.65;
                    let metric = d.length() + warp;
                    if metric > limit {
                        continue;
                    }
                    // Light edge scalloping only on the outer skin; connectivity pruning removes
                    // any isolated specks afterwards.
                    if metric > limit - 0.16 && hash01(seed, v, 1) > fill {
                        continue;
                    }
                    let kind = if fruit && hash01(seed, v, 2) < fruit_frac {
                        FRUIT
                    } else {
                        LEAF
                    };
                    self.put(v, kind, false);
                }
            }
        }
    }

    /// Drops thin 1-voxel-wide vertical weeping strands from a spray for drooping species.
    fn weep_strands(&mut self, c: Vec3, rx: f32, strand_len_m: f32, seed: u64) {
        let o = voxel_of(c);
        let r = (rx / VOXEL_SIZE_M).floor() as i32;
        let max_drop = (strand_len_m / VOXEL_SIZE_M).round() as i32;
        if max_drop <= 0 {
            return;
        }
        for dz in -r..=r {
            for dx in -r..=r {
                if dx * dx + dz * dz > r * r {
                    continue;
                }
                let top = o + IVec3::new(dx, 0, dz);
                if self.get(top) == EMPTY {
                    continue;
                }
                let h = hash01(seed, top, 11);
                if h > 0.28 {
                    continue;
                }
                let len = 1 + ((h / 0.28) * max_drop as f32) as i32;
                for dy in 1..=len {
                    self.put(top - IVec3::new(0, dy, 0), LEAF, false);
                }
            }
        }
    }

    /// Removes any foliage/fruit voxel not 6-connected to the wood skeleton (or `(0, 0, 0)`),
    /// ensuring zero floating leaves at generation or when branches are chopped.
    fn prune_disconnected(&mut self) {
        let mut visited = vec![false; self.cells.len()];
        let mut queue = Vec::new();
        for (i, &kind) in self.cells.iter().enumerate() {
            if kind == WOOD {
                visited[i] = true;
                queue.push(self.pos_of(i));
            }
        }
        if queue.is_empty()
            && let Some(i) = self.index(IVec3::ZERO)
            && self.cells[i] != EMPTY
        {
            visited[i] = true;
            queue.push(IVec3::ZERO);
        }
        let mut head = 0;
        while head < queue.len() {
            let p = queue[head];
            head += 1;
            for d in FACE_DIRS {
                let q = p + d;
                if let Some(qi) = self.index(q)
                    && !visited[qi]
                    && self.cells[qi] != EMPTY
                {
                    visited[qi] = true;
                    queue.push(q);
                }
            }
        }
        for (cell, &seen) in self.cells.iter_mut().zip(visited.iter()) {
            if !seen {
                *cell = EMPTY;
            }
        }
    }

    fn pos_of(&self, i: usize) -> IVec3 {
        let i = i as i32;
        let (x, rest) = (i % self.dim.x, i / self.dim.x);
        self.lo + IVec3::new(x, rest % self.dim.y, rest / self.dim.y)
    }
}

/// Segments that carry foliage sprays: terminal twigs, herb fronds, and conifer lateral boughs.
fn bears_foliage(morph: &PlantMorphology, s: &BranchSegment) -> bool {
    s.is_terminal
        || (morph.form == GrowthForm::Herb && s.order == 1)
        || (morph.apical_dominance >= 0.7 && s.order >= 1)
}

/// Rasterizes `skel` into voxels relative to the base of the plant, wood first, then foliage and
/// fruit. Wood is 6-connected from `(0, 0, 0)`, foliage forms flattened noise-warped organic sprays
/// (plus hanging strands for weeping species), and any voxel not 6-connected to the plant is
/// pruned so chopping a branch never strands leaves in mid-air.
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
    let ry = (rx
        * if morph.apical_dominance >= 0.7 {
            0.45
        } else {
            0.58
        })
    .max(VOXEL_SIZE_M * 1.4);
    let strand_len_m = if droop > 0.25 { rx * 2.2 * droop } else { 0.0 };
    let margin = Vec3::new(rx, ry + strand_len_m, rx) + Vec3::splat(VOXEL_SIZE_M * 2.0);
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
    let fill = (morph.foliage_density * (0.6 + 0.4 * skel.vigor)).clamp(0.2, 1.0);
    let fruit = mats.fruit.is_some() && t >= 0.5;
    let is_conifer_bough = morph.apical_dominance >= 0.7;
    for s in skel.segments.iter().filter(|s| bears_foliage(morph, s)) {
        if is_conifer_bough && s.order >= 1 {
            // Flat needle boughs along the lateral branch, tapering toward the tip.
            for &u in &[0.35_f32, 0.7, 1.0] {
                let scale = 1.05 - 0.35 * u;
                let c = s.start_m.lerp(s.end_m, u);
                grid.spray(
                    c,
                    rx * scale,
                    ry * scale,
                    fill,
                    fruit,
                    morph.fruit_fraction,
                    seed,
                );
            }
        } else if morph.form == GrowthForm::Herb {
            let c = s.start_m.lerp(s.end_m, 0.7);
            grid.spray(
                c,
                rx * 0.75,
                ry * 0.65,
                fill,
                fruit,
                morph.fruit_fraction,
                seed,
            );
        } else {
            // Broadleaf / shrub: two overlapping flattened sprays along the outer twig so
            // foliage flows along branches instead of sitting as a sphere on the tip.
            let mid = s.start_m.lerp(s.end_m, 0.55);
            grid.spray(
                mid,
                rx * 0.85,
                ry * 0.85,
                fill,
                fruit,
                morph.fruit_fraction,
                seed,
            );
            grid.spray(s.end_m, rx, ry, fill, fruit, morph.fruit_fraction, seed);
            if strand_len_m > 0.0 {
                grid.weep_strands(s.end_m, rx * 0.85, strand_len_m, seed);
            }
        }
    }
    grid.prune_disconnected();
    let wood = mats.trunk.unwrap_or(mats.foliage);
    let mut out = Vec::new();
    for pass in [WOOD, LEAF, FRUIT] {
        for (i, &kind) in grid.cells.iter().enumerate() {
            if kind != pass {
                continue;
            }
            let v = grid.pos_of(i);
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
