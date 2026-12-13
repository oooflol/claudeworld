//! Read-only view of the world as the structural analyses need it: voxel classes from material
//! properties, run scanning with uniform-chunk skipping and the "ground" definition.

use cw_core::consts::CHUNK_SIZE;
use cw_core::coords::VoxelPos;
use cw_core::glam::IVec3;
use cw_data::{MaterialRegistry, Phase};
use cw_voxel::{ChunkSlot, Voxel, VoxelBounds, VoxelWorld};

/// How a voxel takes part in structural analysis. Derived from the material phase only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    /// Gas or liquid: carries no load and may be overwritten by debris.
    Empty,
    /// Rigid solid: connected through faces, carries load according to its strength.
    Rigid,
    /// Granular matter: not rigid, but rigid things can rest on it (it is "ground").
    Granular,
}

/// Material properties flattened into tables indexed by material id.
pub(crate) struct Props {
    class: Vec<Class>,
    load_bearing: Vec<bool>,
    liquid: Vec<bool>,
    tensile_pa: Vec<f32>,
    compressive_pa: Vec<f32>,
    density_kg_m3: Vec<f32>,
}

impl Props {
    pub(crate) fn new(registry: &MaterialRegistry) -> Self {
        let n = registry
            .iter()
            .map(|(id, _)| id.index() + 1)
            .max()
            .unwrap_or(1);
        let mut p = Props {
            class: vec![Class::Empty; n],
            load_bearing: vec![false; n],
            liquid: vec![false; n],
            tensile_pa: vec![0.0; n],
            compressive_pa: vec![0.0; n],
            density_kg_m3: vec![0.0; n],
        };
        for (id, m) in registry.iter() {
            let i = id.index();
            p.class[i] = match m.phase {
                Phase::Solid => Class::Rigid,
                Phase::Granular => Class::Granular,
                Phase::Liquid | Phase::Gas => Class::Empty,
            };
            p.load_bearing[i] = m.phase == Phase::Solid && !m.canopy_permeable;
            p.liquid[i] = m.phase == Phase::Liquid;
            p.tensile_pa[i] = m.strength.map_or(0.0, |s| s.tensile_pa);
            p.compressive_pa[i] = m.strength.map_or(0.0, |s| s.compressive_pa);
            p.density_kg_m3[i] = m.density_kg_m3;
        }
        p
    }

    #[inline]
    pub(crate) fn class(&self, v: Voxel) -> Class {
        self.class
            .get(v.material().index())
            .copied()
            .unwrap_or(Class::Empty)
    }

    /// Whether a solid can carry structural load (non-canopy solids like wood, rock, metal).
    /// Canopy-permeable solids (foliage, grass) can hang from load-bearing neighbours but cannot
    /// hold up a severed wooden branch.
    #[inline]
    pub(crate) fn is_load_bearing(&self, v: Voxel) -> bool {
        self.load_bearing
            .get(v.material().index())
            .copied()
            .unwrap_or(false)
    }

    /// Whether the voxel's material is a liquid.
    #[inline]
    pub(crate) fn is_liquid(&self, v: Voxel) -> bool {
        self.liquid
            .get(v.material().index())
            .copied()
            .unwrap_or(false)
    }

    /// Tensile strength of the voxel's material in pascals (0 for non-solids).
    pub(crate) fn tensile_pa(&self, v: Voxel) -> f32 {
        self.tensile_pa
            .get(v.material().index())
            .copied()
            .unwrap_or(0.0)
    }

    /// Compressive strength of the voxel's material in pascals (0 for non-solids).
    pub(crate) fn compressive_pa(&self, v: Voxel) -> f32 {
        self.compressive_pa
            .get(v.material().index())
            .copied()
            .unwrap_or(0.0)
    }

    /// Density of the voxel's material in kg/m^3.
    pub(crate) fn density_kg_m3(&self, v: Voxel) -> f32 {
        self.density_kg_m3
            .get(v.material().index())
            .copied()
            .unwrap_or(0.0)
    }
}

/// The world plus material classes, with the scanning helpers shared by the analyses.
pub(crate) struct Terrain<'a> {
    pub(crate) world: &'a VoxelWorld,
    pub(crate) props: &'a Props,
    pub(crate) bounds: VoxelBounds,
    /// Streamed world: an unloaded chunk is "not generated here" and counts as ground.
    pub(crate) streamed: bool,
}

impl<'a> Terrain<'a> {
    pub(crate) fn new(world: &'a VoxelWorld, props: &'a Props) -> Self {
        Self {
            world,
            props,
            bounds: world.bounds(),
            streamed: world.edits_need_loaded(),
        }
    }

    #[inline]
    pub(crate) fn class_at(&self, p: IVec3) -> Class {
        self.props.class(self.world.get(VoxelPos(p)))
    }

    #[inline]
    pub(crate) fn is_rigid(&self, p: IVec3) -> bool {
        self.class_at(p) == Class::Rigid
    }

    #[inline]
    pub(crate) fn is_load_bearing(&self, p: IVec3) -> bool {
        self.props.is_load_bearing(self.world.get(VoxelPos(p)))
    }

    /// Whether `p`'s column of load-bearing solids reaches ground without passing through canopy.
    pub(crate) fn column_load_anchored(&self, p: IVec3) -> bool {
        let mut y = p.y;
        loop {
            if y <= self.bounds.min.0.y {
                return true;
            }
            let below = VoxelPos::new(p.x, y - 1, p.z);
            let c = below.chunk();
            if let Some(ChunkSlot::Uniform(v)) = self.world.slot(c) {
                if self.props.is_load_bearing(*v) {
                    y = c.origin().0.y;
                    continue;
                }
                return self.bottom_supported(p.x, y, p.z);
            }
            if self.is_load_bearing(below.0) {
                y -= 1;
            } else {
                return self.bottom_supported(p.x, y, p.z);
            }
        }
    }

    /// Lowest `y0` such that all voxels `(x, y0..=y, z)` are rigid, given that `(x, y, z)` is.
    /// Uniform rigid chunks are skipped whole.
    pub(crate) fn scan_down(&self, x: i32, y: i32, z: i32) -> i32 {
        let mut y = y;
        loop {
            if y <= self.bounds.min.0.y {
                return self.bounds.min.0.y;
            }
            let below = VoxelPos::new(x, y - 1, z);
            let c = below.chunk();
            if let Some(ChunkSlot::Uniform(v)) = self.world.slot(c) {
                if self.props.class(*v) == Class::Rigid {
                    y = c.origin().0.y;
                    continue;
                }
                return y;
            }
            if self.is_rigid(below.0) {
                y -= 1;
            } else {
                return y;
            }
        }
    }

    /// Exclusive top `y1` such that all voxels `(x, y..y1, z)` are rigid, given that
    /// `(x, y, z)` is. Uniform rigid chunks are skipped whole.
    pub(crate) fn scan_up(&self, x: i32, y: i32, z: i32) -> i32 {
        let mut y = y;
        loop {
            if y + 1 >= self.bounds.max.0.y {
                return self.bounds.max.0.y;
            }
            let above = VoxelPos::new(x, y + 1, z);
            let c = above.chunk();
            if let Some(ChunkSlot::Uniform(v)) = self.world.slot(c) {
                if self.props.class(*v) == Class::Rigid {
                    y = c.origin().0.y + CHUNK_SIZE - 1;
                    continue;
                }
                return y + 1;
            }
            if self.is_rigid(above.0) {
                y += 1;
            } else {
                return y + 1;
            }
        }
    }

    /// Whether a rigid run whose lowest voxel is `(x, y0, z)` rests on ground: the world
    /// bottom, granular matter, or (streamed worlds) a chunk that is not loaded.
    pub(crate) fn bottom_supported(&self, x: i32, y0: i32, z: i32) -> bool {
        if y0 <= self.bounds.min.0.y {
            return true;
        }
        let below = VoxelPos::new(x, y0 - 1, z);
        if self.streamed && !self.world.is_loaded(below.chunk()) {
            return true;
        }
        self.class_at(below.0) == Class::Granular
    }

    /// Whether the rigid voxel `p` is held up by its own column: the run below it reaches
    /// ground. Cheap (chunk skipping); the first test of the connectivity search.
    pub(crate) fn column_anchored(&self, p: IVec3) -> bool {
        let y0 = self.scan_down(p.x, p.y, p.z);
        self.bottom_supported(p.x, y0, p.z)
    }

    /// Whether the rigid voxel `p` is itself part of the ground by position: at the world's
    /// bottom or side faces, resting on granular matter, or touching a chunk that is not loaded
    /// (streamed worlds).
    pub(crate) fn anchored_at(&self, p: IVec3) -> bool {
        let b = self.bounds;
        if p.y <= b.min.0.y
            || p.x <= b.min.0.x
            || p.z <= b.min.0.z
            || p.x >= b.max.0.x - 1
            || p.z >= b.max.0.z - 1
        {
            return true;
        }
        if self.class_at(p - IVec3::Y) == Class::Granular {
            return true;
        }
        if self.streamed {
            let l = VoxelPos(p).local_in_chunk();
            let edge = CHUNK_SIZE as u32 - 1;
            if l.x == 0 || l.y == 0 || l.z == 0 || l.x == edge || l.y == edge || l.z == edge {
                for d in NEIGHBOURS {
                    let n = VoxelPos(p + d);
                    if b.contains(n) && !self.world.is_loaded(n.chunk()) {
                        return true;
                    }
                }
            }
        }
        false
    }
}

/// The six face neighbours in a fixed order (down first, so searches prefer to go down).
pub(crate) const NEIGHBOURS: [IVec3; 6] = [
    IVec3::new(0, -1, 0),
    IVec3::new(-1, 0, 0),
    IVec3::new(1, 0, 0),
    IVec3::new(0, 0, -1),
    IVec3::new(0, 0, 1),
    IVec3::new(0, 1, 0),
];
