//! Smooth terrain renderer (Stage 1): meshes a [`cw_voxel::VoxelWorld`] with Surface Nets or
//! Dual Contouring and draws it with three shadow cascades, the "look B" lighting of the ray
//! marcher, a smooth far terrain and instanced multi-LOD trees, as a sibling of [`cw_render`] for side-by-side comparison.

pub mod ambient_particles;
mod atmos;
pub mod bodies;
pub mod botanical;
mod cascade_cache;
pub mod celestial;
pub mod chunk_mirror;
pub mod clouds;
mod dirty_queue;
pub mod dynamic;
mod exposure;
pub mod far_mesh;
pub mod far_relief;
pub mod far_surface;
pub mod far_worker;
pub mod fauna;
pub mod foliage_season;
pub mod foliage_tex;
pub mod frustum;
pub mod ground_cover;
mod gtao;
mod hydro_surface;
pub mod impostors;
pub mod lights;
pub mod mesh_worker;
pub mod mesher;
pub mod micro_devices;
pub mod physical;
pub mod plumes;
mod post;
pub mod precip;
pub mod renderer;
mod resolve;
mod resolve_fused;
mod roof;
pub mod scan_tex;
pub mod scatter;
pub mod seam_field;
mod sky_vis;
mod smoke;
pub mod terrain_tex;
pub mod trees;
mod uniform_skip;
pub mod water;
pub mod weather;
pub mod wind;

pub use bodies::{BodyAppearance, BodyCell, BodyFrame, BodyInstance, TreeBody};
pub use clouds::{CloudWeather, WEATHER_SIZE, coverage_byte};
pub use far_relief::SurfaceSampler;
pub use mesher::{
    CellMask, ChunkMesh, MAX_LOD, MaterialEntry, MaterialTable, Vertex, WaterMesh, WaterVertex,
    mesh_chunk, mesh_chunk_lod, mesh_chunk_lod_masked, mesh_chunk_water_lod,
};
pub use micro_devices::machines;
pub use micro_devices::sculpt_overlay::{PORT_COLORS_SRGB, SculptHighlight, SculptOverlay};
pub use micro_devices::wires::{WireMeshes, WireSpan};
pub use micro_devices::{MaterialGlow, MicroDeviceInstance, MicroDeviceMesh, MicroDeviceVertex};
pub use physical::{PhysicalProxy, prop_intact};
pub use renderer::SmoothRenderer;
pub use trees::{
    SmoothTreeInstance, TreeArchetype, TreeDetailTier, TreeMesh, TreeVertex, build_tree_mesh,
};

/// Which dual mesher places the vertices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MesherKind {
    /// Mean of the edge crossings of the blurred density field.
    #[default]
    SurfaceNets,
    /// Quadratic-error-function vertex with tight surface normals (sharp ledges).
    DualContouring,
}

impl MesherKind {
    /// Name for the command line and the debug panel.
    pub fn label(self) -> &'static str {
        match self {
            Self::SurfaceNets => "Surface Nets",
            Self::DualContouring => "Dual Contouring",
        }
    }

    /// Parses `surface_nets` or `dual_contouring`.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "surface_nets" => Some(Self::SurfaceNets),
            "dual_contouring" => Some(Self::DualContouring),
            _ => None,
        }
    }
}

/// Meshing statistics for the debug panel.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SmoothStats {
    /// The active mesher.
    pub mesher: MesherKind,
    /// Chunks that currently have a (non-empty) terrain mesh.
    pub total_chunks: usize,
    /// Chunks inside the regions drawn by the last frame's main pass.
    pub drawn_chunks: usize,
    /// Regions (4 x 4 x 4 chunks) with a terrain or water mesh on the GPU.
    pub total_regions: usize,
    /// Regions drawn by the last frame's main pass (inside the view frustum).
    pub drawn_regions: usize,
    /// Triangles of all chunk meshes.
    pub total_triangles: u64,
    /// Triangles drawn by the last frame's main pass.
    pub drawn_triangles: u64,
    /// Terrain triangles of the far clipmap (all tiles).
    pub far_triangles: u64,
    /// Far clipmap tiles (terrain) and how many the last frame's main pass drew.
    pub far_tiles: (usize, usize),
    /// Shadow cascades (of 3) re-rendered by the last frame; the others reused their depth map.
    pub cascades_rendered: usize,
    /// Chunk meshes per level of detail (10, 20, 40, 80 cm cells).
    pub lod_counts: [usize; 4],
    /// Chunks waiting to be (re-)meshed, including level-of-detail changes and the chunks being
    /// meshed on the worker threads.
    pub pending_chunks: usize,
    /// Of those, chunks being meshed on the worker threads.
    pub in_flight_chunks: usize,
    /// Chunks recorded as empty without meshing them (no surface can reach them).
    pub skipped_uniform: u64,
    /// Chunk meshing jobs since the mesher was selected.
    pub mesh_jobs: u64,
    /// Mean single-thread meshing time of the most recent batch, in milliseconds per chunk.
    pub last_ms_per_chunk: f32,
    /// Mean single-thread meshing time of all jobs since the mesher was selected.
    pub avg_ms_per_chunk: f32,
    /// GPU bytes of the chunk meshes.
    pub mesh_vram_bytes: u64,
    /// Samples per pixel of the main pass (1: no MSAA).
    pub msaa_samples: u32,
    /// Instanced trees handed to the renderer.
    pub tree_count: usize,
    /// Trees drawn by the last frame's main pass per level of detail (under 90 m, 90 to 300 m,
    /// 300 to 900 m).
    pub trees_drawn: [usize; 3],
    /// Triangles of the trees drawn by the last frame's main pass.
    pub tree_triangles: u64,
    /// GPU bytes of the tree meshes and instance buffers.
    pub tree_vram_bytes: u64,
    /// Botanical tree tier in use.
    pub tree_tier: TreeDetailTier,
    /// Ground-cover instances alive (grass, flower, fern, reed).
    pub cover_instances: [usize; crate::ground_cover::COVER_KINDS],
    /// Triangles of all ground-cover instances.
    pub cover_triangles: u64,
    /// GPU bytes of the ground-cover meshes and instance buffers.
    pub cover_vram_bytes: u64,
    /// Scatter items (boulders, logs, snags, shrubs) drawn by the main pass.
    pub scatter_instances: usize,
    /// Triangles of the drawn scatter items.
    pub scatter_triangles: u64,
    /// GPU bytes of the scatter meshes and instance buffers.
    pub scatter_vram_bytes: u64,
    /// Chunks that currently have a water surface mesh.
    pub water_chunks: usize,
    /// Water triangles drawn by the last frame (chunk water, far water, hydro patches).
    pub water_triangles: u64,
    /// Hydro grid patches drawn by the last frame (two triangles each, dry ones collapse).
    pub hydro_patches: u64,
    /// Dynamic boxes handed to the renderer.
    pub dynamic_boxes: usize,
    /// Dynamic boxes drawn by the last frame's main pass (inside the view frustum).
    pub dynamic_drawn: usize,
    /// Rigid bodies handed to the renderer (ADR 0009 proxies).
    pub bodies: usize,
    /// Bodies drawn by the last frame's main pass.
    pub bodies_drawn: usize,
    /// Voxel-body meshes cached.
    pub body_meshes: usize,
    /// Placed micro-components and their wires handed to the renderer.
    pub micro_devices: usize,
    /// Of them, drawn by the last frame's main pass.
    pub micro_drawn: usize,
    /// Physical props tracked (ADR 0009).
    pub physical_props: usize,
    /// Physical props intact (drawn as proxies).
    pub physical_intact: usize,
    /// Procedural animals handed to the renderer.
    pub fauna_animals: usize,
    /// Animals drawn by the last frame's main pass.
    pub fauna_drawn: usize,
    /// Ambient particles (pollen, falling leaves, fireflies) drawn by the last frame.
    pub ambient_particles: usize,
    /// Rain streaks and snowflakes drawn.
    pub precip_particles: usize,
    /// Triangles of the animals drawn by the last frame's main pass.
    pub fauna_triangles: u64,
    /// Point lights in use.
    pub point_lights: usize,
}

/// Errors of the smooth renderer.
#[derive(Debug, thiserror::Error)]
pub enum SmoothError {
    /// The far terrain maps are unusable.
    #[error("invalid far terrain: {0}")]
    InvalidFarTerrain(String),
}
