//! wgpu side of the smooth renderer: chunk mesh cache batched into 4 x 4 x 4 chunk regions, the
//! far clipmap, three (partly cached) shadow cascades, the main pass (sky, terrain regions, far
//! terrain, instanced trees; no MSAA) and the offscreen read-back.

use crate::ambient_particles::gpu::ParticlesGpu;
use crate::ambient_particles::{AmbientAnchors, AmbientConditions, AmbientParticles, Crown};
use crate::atmos::{AERIAL_FAR_M, AtmosGpu, AtmosUniform, SKY_SH_BYTES, altitude_km};
use crate::bodies::{BodiesGpu, BodyFrame, BodyInstance};
use crate::cascade_cache::{self, CachedCascade, ShadowChange};
use crate::chunk_mirror::ChunkMirror;
use crate::clouds::{CloudFrame, CloudWeather, CloudsGpu};
use crate::dirty_queue::{DIRTY_DATA, DIRTY_LOD, DirtyQueue, chunk_distance_m, priority_m};
use crate::dynamic::{self, DynamicGpu};
use crate::exposure::{self, ExposureGpu, ExposureUniform};
use crate::far_mesh::{FarClipmap, FarTile, REBUILD_DISTANCE_M, clipmap_centre};
use crate::far_relief::SurfaceSampler;
use crate::far_surface::FarSurfaceGpu;
use crate::far_surface::SURFACE_SETS;
use crate::far_worker::{FarJob, FarPoll, FarWorker};
use crate::fauna::{FaunaInstance, gpu::FaunaGpu};
use crate::frustum::Frustum;
use crate::ground_cover::CoverGpu;
use crate::gtao::{AO_FORMAT, GtaoInputs, GtaoPass, half_size};
use crate::hydro_surface::HydroSurface;
use crate::mesh_worker::{MeshContext, MeshJob, MeshOutput, MeshResult, MeshWorker};
use crate::mesher::{ChunkMesh, MAX_LOD, MaterialTable, Vertex, WaterMesh};
use crate::physical::{PhysicalProxy, PropTracker};
use crate::post::PostPass;
use crate::resolve::{DISPLAY_FORMAT, HISTORY_FORMAT, ResolvePass, ResolveUniform, jitter_px};
use crate::resolve_fused::FusedTarget;
use crate::scan_tex::ScanTextures;
use crate::scatter::{ScatterCanopy, ScatterGpu, ScatterPoint, collect_scatter};
use crate::seam_field::{self, SeamField};
use crate::terrain_tex::{MATERIAL_SLOTS, MaterialGpu, TerrainTextures, material_gpu_table};
use crate::trees::{SmoothTreeInstance, TreeGpu};
use crate::uniform_skip::surely_empty;
use crate::water::WaterGpu;
use crate::weather::GroundFx;
use crate::{MesherKind, SmoothError, SmoothStats};
use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::ChunkPos;
use cw_core::glam::{DVec3, IVec3, Mat4, Vec2, Vec3, Vec4};
use cw_data::{MaterialRegistry, PlantRegistry, TextureSetRegistry};
use cw_render::timing::{GpuTimer, smooth_slots};
use cw_render::{
    CameraView, DynamicBox, FarTerrainData, GpuTimings, PointLight, RenderSettings, SyncStats,
    ViewMode, WaterGrid, WaterState,
};
use cw_voxel::{ChunkDelta, ChunkSlot, VoxelRead, VoxelWorld};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

const TERRAIN_WGSL: &str = include_str!("../assets/shaders/smooth_terrain.wgsl");

/// The terrain shader source with the photoscan code compiled in (`scan`) or out.
fn terrain_wgsl(scan: bool) -> String {
    if scan {
        TERRAIN_WGSL.to_string()
    } else {
        TERRAIN_WGSL.replace(
            "const SCAN_ENABLED: bool = true;",
            "const SCAN_ENABLED: bool = false;",
        )
    }
}
const SHADOW_WGSL: &str = include_str!("../assets/shaders/smooth_shadow.wgsl");

/// Motion vectors: current minus previous NDC position of every opaque pixel.
const VELOCITY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
/// Octahedral world normals of the opaque pixels (half floats: renderable on every device,
/// `Rg16Snorm` would need an extra device feature).
const NORMAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
/// Sharpness of the contrast adaptive sharpening in the present pass.
/// Aerial perspective distances are multiplied by this before the atmosphere is marched, so a few
/// kilometres of terrain gain the haze of tens: the world is small compared to the real
/// atmosphere's scale and would otherwise look crystal clear.
const AERIAL_DISTANCE_SCALE: f32 = 12.0;
/// In full rain the aerial perspective distances grow by this share (rain mist and spray).
const STORM_HAZE: f32 = 1.4;
const CAS_SHARPNESS: f32 = 0.45;
/// A camera jump of more than this many metres in one frame drops the temporal history.
const RESET_DISTANCE_M: f64 = 25.0;
/// A view direction change below this cosine (about 32 degrees) in one frame drops the history.
const RESET_COS_ANGLE: f32 = 0.85;

/// Colour targets of every opaque pass: direct light, motion vector, octahedral normal and
/// ambient light (the HDR format for both lights).
pub(crate) fn opaque_targets(hdr: wgpu::TextureFormat) -> [Option<wgpu::ColorTargetState>; 4] {
    let target = |format| {
        Some(wgpu::ColorTargetState {
            format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })
    };
    [
        target(hdr),
        target(VELOCITY_FORMAT),
        target(NORMAL_FORMAT),
        target(hdr),
    ]
}

/// Resolution of one shadow cascade.
const SHADOW_SIZE: u32 = 2048;
/// Number of cascades.
const CASCADES: usize = 3;
/// Far edge of every cascade's slice of the view frustum, in metres of view depth.
const SPLITS_M: [f32; CASCADES] = [35.0, 140.0, 450.0];
/// Near plane of the camera and start of the first cascade.
const NEAR_M: f32 = 0.1;
/// How far towards the sun a shadow caster can sit and still be drawn, in metres.
const CASTER_REACH_M: f32 = 600.0;
/// Samples per pixel of the main pass. 1 (no MSAA): at native resolution 4x MSAA cost ~16 ms
/// of a 26 ms frame in bandwidth and resolve, for edges the dense meshes barely show.
const SAMPLES: u32 = 1;
/// The ambient particles re-gather their anchors when the camera moved this far, m.
const AMBIENT_ANCHOR_MOVE_M: f64 = 4.0;
/// ... or, after the scatter or the trees changed, at most once per this many frames.
const AMBIENT_ANCHOR_FRAMES: u32 = 30;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Chunk offset slots at the start (grown on demand). Slot 0 is the far terrain.
const INITIAL_SLOTS: usize = 4096;
/// Horizontal camera distance (to the chunk centre) where level of detail 1, 2 and 3 start. Level
/// 0 (10 cm) stays a lean 32 m disc (triangles and shadow cost); the coarse levels reach further
/// so the midground keeps detail out to the 160 m streaming edge, where level 3 takes over.
const LOD_THRESHOLDS_M: [f32; 3] = [32.0, 64.0, 112.0];
/// Width of the outer ring of the loaded voxel terrain that morphs towards the far terrain, m
/// (keep in sync with `SEAM_MORPH_BAND_M` in smooth_terrain.wgsl).
const SEAM_MORPH_BAND_M: f32 = 20.0;
/// A meshed chunk keeps its level until the distance is this far past the threshold.
const LOD_HYSTERESIS_M: f32 = 6.0;
/// A level-of-detail scan of the meshed chunks is spread over this many syncs.
const LOD_SCAN_FRAMES: usize = 8;
/// Queue entries re-bucketed between budget checks.
const REBUCKET_SLICE: usize = 1024;
/// Coarsest chunk level of detail that collects landscape scatter (112 m out, near the 120 m cull
/// distance of the woody mid-story; ground cover stops at level 1, 64 m).
const SCATTER_MAX_LOD: u8 = 2;
/// Most chunks whose scatter is re-collected per sync after the trees changed.
const SCATTER_REFRESH_BATCH: usize = 64;
/// Share of the sync budget re-bucketing the queue may take (the rest meshes).
const REBUCKET_BUDGET_SHARE: u32 = 4;
/// Starting guess for the wall time of one meshing job in ms.
const DEFAULT_JOB_MS: f32 = 1.5;
/// Share of the sync budget the meshing may take (finished jobs in, new jobs out); the region
/// rebuild gets the rest.
const MESH_BUDGET_SHARE: f32 = 0.5;
/// Work kept queued for each meshing thread, ms (about three 60 Hz frames: frames without the
/// world or a long frame must not leave the threads idle).
const WORK_AHEAD_MS: f32 = 48.0;
/// Fewest jobs kept in flight per meshing thread.
const MIN_JOBS_PER_THREAD: usize = 4;
/// Most jobs in flight (bounds how stale the priority order of the queued jobs can get).
const MAX_IN_FLIGHT: usize = 1024;
/// Level of detail of the coarse stand-in of a chunk without any mesh (40 cm cells, about 10x
/// cheaper than 10 cm ones).
const COARSE_LOD: u8 = 2;
/// Chunks queued or in flight beyond which a chunk without any mesh is meshed coarse first.
const COARSE_FIRST_BACKLOG: usize = 16;
/// Queue pops between deadline checks while submitting jobs.
const DEADLINE_CHECK_POPS: usize = 16;

/// Progress of the level-of-detail scan over the meshed chunks.
#[derive(Debug, Default)]
struct LodScan {
    /// Chunk column of the camera the last scan was started for.
    cell: Option<(i64, i64)>,
    /// The camera changed column while a scan ran: scan again when it is done.
    again: bool,
    /// Next chunk to check (`None`: no scan in progress).
    cursor: Option<ChunkPos>,
    /// Chunks checked per sync.
    slice: usize,
}

/// A budgeted sync that took this many budgets logs where its time went.
const SLOW_SYNC_BUDGETS: u32 = 3;

/// Where the budgeted syncs spent their time, logged at debug level every
/// [`SyncProfile::SYNCS`] syncs.
#[derive(Debug, Default)]
struct SyncProfile {
    syncs: u32,
    /// Milliseconds in: copying changed chunks into the mirror, queueing them, re-bucketing and
    /// the LOD scan, taking results, submitting jobs, rebuilding regions, refreshing scatter.
    ms: [f64; 7],
    /// `ms` when the current sync started (for the breakdown of a slow one).
    at_sync_start: [f64; 7],
    taken: u64,
    submitted: u64,
    skipped: u64,
    regions: u64,
    /// Sum over the syncs of the jobs in flight when the sync started.
    outstanding: u64,
}

impl SyncProfile {
    const SYNCS: u32 = 240;

    fn add(&mut self, phase: usize, since: Instant) -> Instant {
        let now = Instant::now();
        self.ms[phase] += (now - since).as_secs_f64() * 1000.0;
        now
    }

    fn start_sync(&mut self) {
        self.at_sync_start = self.ms;
    }

    /// Counts a sync; logs one that took over [`SLOW_SYNC_BUDGETS`] budgets, and the means after
    /// [`SyncProfile::SYNCS`].
    fn end_sync(&mut self, took: Duration, budget: Duration, backlog: usize, dirty_regions: usize) {
        if took > budget * SLOW_SYNC_BUDGETS {
            let ms: Vec<String> = (0..self.ms.len())
                .map(|i| format!("{:.1}", self.ms[i] - self.at_sync_start[i]))
                .collect();
            tracing::debug!(
                took_ms = took.as_secs_f64() * 1000.0,
                phases_ms = ms.join(" "),
                "slow smooth sync (mirror absorb queue take submit flush scatter)"
            );
        }
        self.syncs += 1;
        if self.syncs < Self::SYNCS {
            return;
        }
        let n = f64::from(self.syncs);
        let ms = self.ms.map(|v| format!("{:.2}", v / n));
        tracing::debug!(
            mirror_ms = ms[0],
            absorb_ms = ms[1],
            queue_ms = ms[2],
            take_ms = ms[3],
            submit_ms = ms[4],
            flush_ms = ms[5],
            scatter_ms = ms[6],
            taken_per_sync = format!("{:.1}", self.taken as f64 / n),
            submitted_per_sync = format!("{:.1}", self.submitted as f64 / n),
            skipped_per_sync = format!("{:.1}", self.skipped as f64 / n),
            regions_per_sync = format!("{:.1}", self.regions as f64 / n),
            in_flight_at_start = format!("{:.0}", self.outstanding as f64 / n),
            backlog,
            dirty_regions,
            "smooth meshing profile"
        );
        *self = Self::default();
    }
}

/// Level of detail for a chunk `distance_m` from the camera. A chunk that already has a mesh at
/// level `current` keeps it while the distance stays within the hysteresis band around its
/// thresholds, so walking back and forth across a boundary never re-meshes.
fn target_lod(distance_m: f32, current: Option<u8>) -> u8 {
    if let Some(c) = current {
        let c = usize::from(c.min(MAX_LOD));
        let lo = if c == 0 {
            f32::NEG_INFINITY
        } else {
            LOD_THRESHOLDS_M[c - 1] - LOD_HYSTERESIS_M
        };
        let hi = LOD_THRESHOLDS_M
            .get(c)
            .map_or(f32::INFINITY, |t| t + LOD_HYSTERESIS_M);
        if distance_m >= lo && distance_m < hi {
            return c as u8;
        }
    }
    LOD_THRESHOLDS_M
        .iter()
        .filter(|&&t| distance_m >= t)
        .count() as u8
}

/// Position of a region of [`REGION_CHUNKS`]^3 chunks.
type RegionPos = (i32, i32, i32);

/// Chunks per region side.
const REGION_CHUNKS: i32 = 4;
/// Region edge in metres.
const REGION_M: f32 = REGION_CHUNKS as f32 * CHUNK_SIZE as f32 * VOXEL_SIZE_M;
/// Cull margin of a region box: the largest overshoot of a chunk mesh outside its chunk box.
const REGION_MARGIN_M: f32 = 1.5;
/// Margin of a far clipmap tile box (the far terrain is also pushed down under the voxels).
const FAR_MARGIN_M: f32 = 2.0;

/// World position of the lower corner of a region, in metres.
fn region_origin(rp: RegionPos) -> DVec3 {
    DVec3::new(f64::from(rp.0), f64::from(rp.1), f64::from(rp.2)) * f64::from(REGION_M)
}

/// The region a chunk belongs to.
fn region_of(pos: ChunkPos) -> RegionPos {
    (
        pos.0.x.div_euclid(REGION_CHUNKS),
        pos.0.y.div_euclid(REGION_CHUNKS),
        pos.0.z.div_euclid(REGION_CHUNKS),
    )
}

/// The CPU meshes of one chunk, kept so that editing a chunk re-meshes only that chunk and the
/// region it sits in is rebuilt by concatenation.
struct CpuChunk {
    terrain: ChunkMesh,
    water: WaterMesh,
    /// Level of detail the meshes were built at.
    lod: u8,
}

/// Vertex motion below which a re-meshed terrain chunk counts as unchanged for the shadow
/// cascades, in metres. Settling sand and erosion jitter move vertices by millimetres; the finest
/// cached cascade has decimetre texels.
const SHADOW_GEOMETRY_EPSILON_M: f32 = 0.02;

/// Whether two terrain meshes cast the same shadow: identical triangles (indices) and vertices
/// within [`SHADOW_GEOMETRY_EPSILON_M`] of each other. Materials, normals and AO do not matter.
fn same_terrain_geometry(a: &ChunkMesh, b: &ChunkMesh) -> bool {
    a.indices == b.indices
        && a.vertices.len() == b.vertices.len()
        && a.vertices.iter().zip(&b.vertices).all(|(x, y)| {
            (Vec3::from(x.pos) - Vec3::from(y.pos)).length_squared()
                <= SHADOW_GEOMETRY_EPSILON_M * SHADOW_GEOMETRY_EPSILON_M
        })
}

/// Concatenates the meshes of the chunks of region `rp` into one terrain and one water mesh with
/// positions in region-local metres (chunk-local position plus the chunk's offset in the region),
/// in a fixed chunk order. Also returns how many chunks have terrain.
fn merge_region(cpu: &BTreeMap<ChunkPos, CpuChunk>, rp: RegionPos) -> (ChunkMesh, WaterMesh, u32) {
    let chunk_m = CHUNK_SIZE as f32 * VOXEL_SIZE_M;
    let mut chunks = Vec::with_capacity((REGION_CHUNKS * REGION_CHUNKS * REGION_CHUNKS) as usize);
    for dz in 0..REGION_CHUNKS {
        for dy in 0..REGION_CHUNKS {
            for dx in 0..REGION_CHUNKS {
                let pos = ChunkPos(IVec3::new(
                    rp.0 * REGION_CHUNKS + dx,
                    rp.1 * REGION_CHUNKS + dy,
                    rp.2 * REGION_CHUNKS + dz,
                ));
                if let Some(c) = cpu.get(&pos) {
                    chunks.push((Vec3::new(dx as f32, dy as f32, dz as f32) * chunk_m, c));
                }
            }
        }
    }
    // Sized up front: the merge writes every byte once.
    let total = |f: &dyn Fn(&CpuChunk) -> (usize, usize)| {
        chunks.iter().fold((0, 0), |(v, i), (_, c)| {
            let (dv, di) = f(c);
            (v + dv, i + di)
        })
    };
    let (tv, ti) = total(&|c| (c.terrain.vertices.len(), c.terrain.indices.len()));
    let (wv, wi) = total(&|c| (c.water.vertices.len(), c.water.indices.len()));
    let mut terrain = ChunkMesh::default();
    terrain.vertices.reserve_exact(tv);
    terrain.indices.reserve_exact(ti);
    let mut water = WaterMesh::default();
    water.vertices.reserve_exact(wv);
    water.indices.reserve_exact(wi);
    let mut terrain_chunks = 0u32;
    for (off, c) in chunks {
        if !c.terrain.is_empty() {
            terrain_chunks += 1;
            let base = terrain.vertices.len() as u32;
            terrain.vertices.extend(c.terrain.vertices.iter().map(|v| {
                let mut v = *v;
                v.pos = (Vec3::from(v.pos) + off).to_array();
                v
            }));
            terrain
                .indices
                .extend(c.terrain.indices.iter().map(|i| i + base));
        }
        if !c.water.is_empty() {
            let base = water.vertices.len() as u32;
            water.vertices.extend(c.water.vertices.iter().map(|v| {
                let mut v = *v;
                v.pos = (Vec3::from(v.pos) + off).to_array();
                v
            }));
            water
                .indices
                .extend(c.water.indices.iter().map(|i| i + base));
        }
    }
    (terrain, water, terrain_chunks)
}

/// Vertex and index buffer of one mesh on the GPU.
struct GpuBuf {
    vertex: wgpu::Buffer,
    index: wgpu::Buffer,
    index_count: u32,
    bytes: u64,
}

/// A region merged and uploaded, not yet installed.
struct BuiltRegion {
    terrain: Option<GpuBuf>,
    water: Option<GpuBuf>,
    terrain_chunks: u32,
}

/// The merged meshes of one region on the GPU: terrain and water share one offset slot.
struct GpuRegion {
    terrain: Option<GpuBuf>,
    water: Option<GpuBuf>,
    /// Offset slot (camera-relative region origin).
    slot: u32,
    /// Chunks with a terrain mesh in the region.
    terrain_chunks: u32,
}

/// A clipmap rebuild is requested when the camera is this share of [`REBUILD_DISTANCE_M`] from the
/// camera the current one was built for, centred one rebuild distance ahead in the direction of
/// travel (so it is ready when the camera gets there).
const FAR_PREFETCH_SHARE: f64 = 0.75;
/// Bytes of a finished clipmap uploaded per frame (tiles as new buffers, the surface into the
/// set not drawn); the whole clipmap swaps in at once when all is there.
const FAR_UPLOAD_BYTES_PER_FRAME: u64 = 8 << 20;

/// A finished clipmap being uploaded over a few frames.
struct FarIncoming {
    map: FarClipmap,
    /// Camera `(x, z)` it was built for (where the next rebuild distance is measured from).
    at: (f64, f64),
    tiles: Vec<FarTileGpu>,
    surface_done: bool,
    /// Frames the upload took so far.
    frames: u32,
}

/// One far clipmap tile on the GPU, with its world-space box.
struct FarTileGpu {
    terrain: GpuBuf,
    /// Baked horizon per terrain vertex (vertex buffer slot 1 of the far pipeline).
    horizon: wgpu::Buffer,
    water: Option<GpuBuf>,
    min: Vec3,
    max: Vec3,
}

/// GPU state of the atmosphere and the auto exposure, see [`SmoothRenderer::read_atmosphere`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtmosphereReadout {
    /// L2 spherical harmonics of the sky: nine RGB coefficients, convolved so that evaluating
    /// them along a normal gives the sky irradiance divided by pi.
    pub sky_sh: [[f32; 3]; 9],
    /// Colour of the sun at the camera (its transmittance through the atmosphere).
    pub sun_color: [f32; 3],
    /// Adapted exposure multiplier applied before tone mapping.
    pub exposure: f32,
    /// Trimmed mean luminance of the last frame the exposure was measured on.
    pub mean_luminance: f32,
}

/// Frame uniform, mirrors `Frame` in `smooth_terrain.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FrameUniform {
    view_proj: [[f32; 4]; 4],
    shadow_vp: [[[f32; 4]; 4]; CASCADES],
    cascade: [[f32; 4]; CASCADES],
    cam_pos: [f32; 4],
    sun: [f32; 4],
    cam_fwd: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    params: [f32; 4],
    misc: [u32; 4],
    /// x: animation time (s), y: rain, z: camera under water 0..1.
    extra: [f32; 4],
    /// x: number of point lights, y: far surface set drawn (see `far_surface::SURFACE_SETS`).
    lights_info: [u32; 4],
    /// Previous frame's unjittered view-projection for this frame's camera-relative positions.
    prev_view_proj: [[f32; 4]; 4],
    /// xy: projection jitter (NDC), zw: internal target size (px).
    jitter: [f32; 4],
    /// x: frame index (0 without TAA), y: animation time step (s).
    taa_info: [f32; 4],
    /// xyz: unit vector to the moon, w: visibility of the moon disk (0..1).
    moon: [f32; 4],
    /// x: stars (0..1), y: 1 when the key light (`sun`) is the moon, z: moonlit sky glow (0..1).
    night: [f32; 4],
    /// Per light: camera-relative position and radius, then colour times intensity and flicker.
    lights: [[f32; 4]; crate::lights::LIGHT_SLOTS],
}

/// One shadow cascade: its matrix (also what the CPU culls casters with) and uniform values.
#[derive(Clone, Copy)]
struct Cascade {
    view_proj: Mat4,
    texel_m: f32,
    depth_range_m: f32,
    /// World position of the centre of the slice the cascade covers.
    centre: DVec3,
}

/// What the last prepared frame draws.
#[derive(Default)]
struct FrameDraw {
    main: Vec<RegionPos>,
    shadow: [Vec<RegionPos>; CASCADES],
    water: Vec<RegionPos>,
    /// Far clipmap tiles (indices) drawn by the main pass, the last cascade and the water pass.
    far: Vec<usize>,
    far_shadow: Vec<usize>,
    far_water: Vec<usize>,
    /// Cascades re-rendered this frame (the others keep their cached depth map).
    render_cascade: [bool; CASCADES],
    /// Cascade 1: copy the static map over the live layer, and draw the dynamic casters on top.
    cascade1_plan: cascade_cache::OverlayPlan,
}

struct Targets {
    /// Internal (scene) resolution.
    size: (u32, u32),
    /// Output (surface) resolution.
    output: (u32, u32),
    depth_texture: wgpu::Texture,
    depth: wgpu::TextureView,
    /// Readable copy of the opaque depth, for the water pass.
    depth_copy: wgpu::Texture,
    /// Copy of the opaque HDR frame for the water pass (refraction, screen-space reflections).
    hdr_copy_texture: wgpu::Texture,
    hdr_copy: wgpu::TextureView,
    /// Linear HDR scene colour: the composite pass's output, everything after it works on this.
    _hdr_texture: wgpu::Texture,
    hdr: wgpu::TextureView,
    /// Direct light of the opaque pixels (and the finished sky), before the composite pass.
    _direct_texture: wgpu::Texture,
    direct: wgpu::TextureView,
    /// Ambient light of the opaque pixels, before the composite pass.
    _ambient_texture: wgpu::Texture,
    ambient: wgpu::TextureView,
    /// Octahedral world normals of the opaque pixels.
    _normal_texture: wgpu::Texture,
    normal: wgpu::TextureView,
    /// Half-resolution GTAO visibility.
    _ao_texture: wgpu::Texture,
    ao: wgpu::TextureView,
    /// Motion vectors of the opaque pixels.
    _velocity_texture: wgpu::Texture,
    velocity: wgpu::TextureView,
    /// Ping-pong output-resolution history (linear HDR plus view depth).
    _history_textures: [wgpu::Texture; 2],
    history: [wgpu::TextureView; 2],
    /// Tone mapped colour of the last resolve, input of the present pass.
    _display_texture: wgpu::Texture,
    display: wgpu::TextureView,
    /// Whether `history` and `display` were created with `STORAGE_BINDING` (for `cs_resolve`).
    fused_storage: bool,
}

/// Temporal state carried from frame to frame.
struct TemporalState {
    /// Frames drawn since the history was last reset.
    frame: u32,
    /// Camera, unjittered view-projection (camera-relative) and animation time of the last frame.
    prev: Option<(DVec3, Mat4, Vec3, f32)>,
    /// The history texture holds the previous frame.
    valid: bool,
    /// History index the last frame was resolved into (what the present pass reads).
    latest: usize,
    /// History index the last frame read.
    source: usize,
}

/// How the last frame was resolved into the target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResolveMode {
    /// `fs_resolve` into the history and display texture, `fs_present` into the target.
    TwoPass,
    /// `cs_resolve` into the display texture, `fs_blit` into the target.
    FusedBlit,
    /// `cs_resolve` straight into the storage target.
    FusedDirect(FusedTarget),
}

/// Per-frame environment of the scene shaders (`Env` in smooth_terrain.wgsl).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct EnvUniform {
    cloud_map: [f32; 4],
    cloud_drift: [f32; 4],
    hydro: [f32; 4],
    w_absorb: [f32; 4],
    w_scatter: [f32; 4],
    w_suspended: [f32; 4],
    /// Wind direction (x, z), speed (m/s), gust travel (m).
    wind: [f32; 4],
    /// Wind clock (s), its step (s), bend actor count.
    wind_clock: [f32; 4],
    /// Bend actors: camera-relative feet position and radius (m).
    bend: [[f32; 4]; crate::wind::MAX_BEND_ACTORS],
    /// Rain, snowfall, wetness, snow cover (0..1).
    weather: [f32; 4],
    /// Snow line (m), spring, autumn and winter weights.
    season: [f32; 4],
}

/// The environment resources of the frame bind group (bindings 21 to 23).
struct EnvViews<'a> {
    cloud_shadow: &'a wgpu::TextureView,
    env: &'a wgpu::Buffer,
    hydro: &'a wgpu::TextureView,
    /// Far ring 0 heights and the seam distance field (see [`crate::seam_field`]).
    seam: &'a wgpu::Buffer,
}

/// Water optics for the water shader: the first liquid in the registry that carries measured
/// optics (absorption rgb + backscatter ratio, scattering rgb, suspended absorption ratio rgb).
/// Without one the water is clear and non-absorbing.
fn water_optics(registry: &MaterialRegistry) -> [[f32; 4]; 3] {
    let Some(o) = registry.iter().find_map(|(_, m)| m.optics.as_ref()) else {
        return [[0.0; 4]; 3];
    };
    let [ar, ag, ab] = o.absorption_per_m;
    let [sr, sg, sb] = o.scattering_per_m;
    let [pr, pg, pb] = o.suspended_absorption_ratio;
    [
        [ar, ag, ab, o.backscatter_ratio],
        [sr, sg, sb, 0.0],
        [pr, pg, pb, 0.0],
    ]
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

const VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
    0 => Float32x3, 1 => Float32x3, 2 => Uint32, 3 => Unorm8x4, 4 => Unorm16x2
];

fn vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: size_of::<Vertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &VERTEX_ATTRIBUTES,
    }
}

const HORIZON_ATTRIBUTES: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![5 => Uint32x2];

/// The far clipmap's second vertex stream: 8 baked horizon bytes per vertex.
fn horizon_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: 8,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &HORIZON_ATTRIBUTES,
    }
}

fn storage_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// The smooth terrain renderer.
pub struct SmoothRenderer {
    device: wgpu::Device,
    format: wgpu::TextureFormat,
    /// The render target can be bound as a storage texture (see
    /// [`SmoothRenderer::set_storage_target`]).
    storage_target: bool,
    /// How the last frame was resolved.
    resolve_mode: ResolveMode,
    table: Arc<MaterialTable>,
    exclude_trees: bool,
    trees: TreeGpu,
    cover: CoverGpu,
    scatter: ScatterGpu,
    /// Scatter rules of `scatter.ron` with their surface materials resolved.
    scatter_rules: std::sync::Arc<Vec<cw_data::ResolvedScatterRule>>,
    /// Tree grid the understory predicates read (from [`SmoothRenderer::set_trees`]).
    scatter_canopy: Arc<ScatterCanopy>,
    /// Chunks whose scatter is re-collected because the trees around them changed.
    scatter_stale: std::collections::BTreeSet<ChunkPos>,
    /// How far beyond a crown a tree change can move scatter (largest wood distance plus clump
    /// radius of the rules), m.
    scatter_reach_m: f32,
    mesher: MesherKind,
    // Chunk cache: CPU meshes per chunk, GPU meshes per region.
    cpu: BTreeMap<ChunkPos, CpuChunk>,
    regions: BTreeMap<RegionPos, GpuRegion>,
    /// Regions whose merged GPU mesh is out of date.
    dirty_regions: BTreeSet<RegionPos>,
    /// Dirty regions whose terrain *geometry* changed (what the shadow cascades draw). A re-mesh
    /// that only moved water, materials or AO leaves the cached cascades valid.
    shadow_dirty_regions: BTreeMap<RegionPos, ShadowChange>,
    /// World boxes (min, max) of regions rebuilt since the cascades were last prepared.
    changed_boxes: Vec<(DVec3, DVec3, ShadowChange)>,
    /// Chunks with a terrain mesh.
    terrain_chunks: usize,
    /// Every chunk position the world has handed us that is loaded (meshed or empty).
    known: BTreeMap<ChunkPos, u8>,
    /// Chunks waiting to be meshed, nearest first.
    dirty: DirtyQueue,
    /// Copy of the loaded chunks the meshing jobs read (updated from the world's dirty chunks).
    mirror: ChunkMirror,
    /// The meshing threads (`None`: they could not start; jobs then run in place).
    mesh_worker: Option<MeshWorker>,
    /// Inputs shared by the meshing jobs (`None`: rebuilt before the next job).
    mesh_ctx: Option<Arc<MeshContext>>,
    /// Generation of the newest job of each chunk with a job in flight. A result of an older job
    /// of the chunk, or of a chunk forgotten since, is dropped.
    in_flight: BTreeMap<ChunkPos, u64>,
    /// Jobs sent to the workers whose results have not come back (dropped ones included).
    outstanding: usize,
    next_generation: u64,
    /// Chunks whose mesh is a coarse stand-in waiting for its full level of detail.
    coarse: BTreeSet<ChunkPos>,
    /// Chunks recorded as empty without a job (they surely mesh to nothing).
    skipped_uniform: u64,
    centre: ChunkPos,
    free_slots: Vec<u32>,
    next_slot: u32,
    offsets: Vec<[f32; 4]>,
    // Loaded-column mask for the far terrain.
    mask_cols: (u32, u32),
    /// Distance to the edge of the loaded area per chunk column around the streaming centre.
    seam_field: Option<SeamField>,
    /// The seam field must be rebuilt (the loaded columns or the centre changed).
    seam_dirty: bool,
    mask_words: Vec<u32>,
    column_counts: Vec<u16>,
    mask_dirty: bool,
    // Far clipmap: the plan data (kept for rebuilding), the camera it was built for, its tiles.
    far_data: Option<Arc<FarTerrainData>>,
    /// The generator surface ring 0 of the far clipmap follows.
    far_sampler: Option<Arc<dyn SurfaceSampler>>,
    /// Camera `(x, z)` the drawn clipmap was built for, and its centre.
    far_built_at: Option<(f64, f64)>,
    far_centre: Option<(f32, f32)>,
    /// The clipmap build thread (`None`: built in place, e.g. when the thread could not start).
    far_worker: Option<FarWorker>,
    /// Camera `(x, z)` of the build in flight on the worker.
    far_requested: Option<(f64, f64)>,
    far_incoming: Option<FarIncoming>,
    /// Far surface set the frames draw (the other one receives the next rebuild).
    far_set: u32,
    far_tiles: Vec<FarTileGpu>,
    far_triangles: u64,
    far_water_triangles: u64,
    /// The clipmap was rebuilt since the last frame (the far shadow caster changed).
    far_changed: bool,
    // Water meshes of chunks, dynamic boxes, water grid and point lights.
    water_bytes: u64,
    water: WaterGpu,
    smoke: crate::smoke::SmokeGpu,
    dynamic: DynamicGpu,
    /// Rigid bodies drawn as trees or from their voxels (ADR 0009).
    bodies: BodiesGpu,
    /// Placed micro-components and their point lights (R8 Stage 1).
    micro: crate::micro_devices::gpu::MicroDevicesGpu,
    /// Guides of the in-world sculpting workspace (R9 Stage 1).
    sculpt: crate::micro_devices::sculpt_overlay::SculptOverlayGpu,
    /// The table voxel bodies are meshed with: every solid, trees included.
    body_table: MaterialTable,
    /// Physical props and their intact states (proxy while intact, ADR 0009).
    props: PropTracker,
    /// Revision of `props` the scatter proxies were built for.
    props_revision: u64,
    /// Procedural quadruped animals.
    fauna: FaunaGpu,
    /// Ambient woodland particles (pollen, falling leaves, fireflies) and their draw.
    ambient: AmbientParticles,
    ambient_gpu: ParticlesGpu,
    /// Where the particles spawn, and the camera, scatter and tree revisions they were gathered
    /// for, with the frames since.
    ambient_anchors: AmbientAnchors,
    ambient_anchor_key: Option<(DVec3, u64, u64)>,
    ambient_anchor_age: u32,
    /// Crowns of the broadleaf trees (the falling leaves start under them).
    ambient_crowns: Vec<Crown>,
    /// The last prepared frame draws ambient particles.
    ambient_active: bool,
    /// Wind near the ground and the gust phase of the vegetation.
    wind: crate::wind::WindState,
    /// Rain, snow, wet surfaces and the season (smoothed from the application's input).
    weather: crate::weather::WeatherTracker,
    /// Rain streaks and snowflakes.
    precip: crate::precip::PrecipGpu,
    /// Bodies that push the vegetation aside (packed per frame around the camera).
    bend_actors: Vec<crate::wind::BendActor>,
    point_lights: Vec<PointLight>,
    /// Point lights the last prepared frame shades.
    point_lights_drawn: usize,
    /// The last prepared frame has water to draw (opaque depth is copied and the water drawn).
    water_active: bool,
    /// The last prepared frame draws smoke (opaque depth is copied and the smoke marched).
    smoke_active: bool,
    water_triangles_drawn: u64,
    // GPU objects.
    frame_buffer: wgpu::Buffer,
    offsets_buffer: wgpu::Buffer,
    mask_buffer: wgpu::Buffer,
    /// Far ring 0 heights per surface set and the seam distance field (see [`crate::seam_field`]).
    seam_buffer: wgpu::Buffer,
    cascade_buffers: [wgpu::Buffer; CASCADES],
    cascade_binds: [wgpu::BindGroup; CASCADES],
    /// What cascades 1 and 2 hold (cascade 0 is redrawn every frame).
    cascade_cache: [Option<CachedCascade>; CASCADES],
    /// A cascade must be redrawn although its slice did not move (terrain or far clipmap changed
    /// inside it) but staggering has not reached it yet.
    cascade_forced: [Option<ShadowChange>; CASCADES],
    /// Frames since each cascade was last re-rendered (saturating).
    cascade_age: [u32; CASCADES],
    /// Static-only depth map of cascade 1 (the cache); the live layer is a copy plus dynamic casters.
    cascade1_static_view: wgpu::TextureView,
    cascade1_static_tex: wgpu::Texture,
    /// Matrix of the dynamic-caster overlay pass (the matrix cascade 1 is sampled with).
    overlay_buffer: wgpu::Buffer,
    overlay_bind: wgpu::BindGroup,
    /// Dynamic casters the live layer of cascade 1 currently holds (signature), if any.
    layer1_dynamic: Option<u64>,
    skip_list: Vec<String>,
    /// Bumped whenever the trees change (their shadows are cached with the cascades).
    tree_revision: u64,
    shadow_texture: wgpu::Texture,
    shadow_array_view: wgpu::TextureView,
    shadow_layer_views: [wgpu::TextureView; CASCADES],
    shadow_sampler: wgpu::Sampler,
    frame_bgl: wgpu::BindGroupLayout,
    frame_bind: wgpu::BindGroup,
    offsets_bgl: wgpu::BindGroupLayout,
    offsets_bind: wgpu::BindGroup,
    shadow_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    /// The voxel terrain, one pipeline per [`GroundFx`] variant (by `GroundFx::index`): each frame
    /// draws the one with only the weather shading that can show.
    terrain_pipelines: Vec<wgpu::RenderPipeline>,
    far_pipeline: wgpu::RenderPipeline,
    gtao: GtaoPass,
    hdr_format: wgpu::TextureFormat,
    atmos: AtmosGpu,
    /// Volumetric cumulus clouds: cloudy sky dome, shadow map, quarter resolution march.
    clouds: CloudsGpu,
    /// Soil saturation and suspended sediment of the hydro window, for wet banks and turbidity.
    hydro_surface: HydroSurface,
    /// Per-frame environment of the scene shaders (`Env` in smooth_terrain.wgsl).
    env_buffer: wgpu::Buffer,
    /// Water optics from the material registry: absorption rgb + backscatter ratio, scattering
    /// rgb, suspended-sediment absorption ratio rgb (all 1/m or unitless).
    water_optics: [[f32; 4]; 3],
    /// The baked terrain pattern layers (kept alive for the frame bind group).
    terrain_tex: TerrainTextures,
    scan: ScanTextures,
    /// The GPU material table (`MaterialGpu` per material index).
    material_buffer: wgpu::Buffer,
    /// Baked per-ring surface textures of the far clipmap.
    far_surface: FarSurfaceGpu,
    exposure: ExposureGpu,
    /// Dual-Kawase bloom and radial sun shafts.
    post: PostPass,
    /// Wall clock of the last prepared frame (the exposure adapts in real time).
    last_frame_at: Option<Instant>,
    resolve: ResolvePass,
    temporal: TemporalState,
    targets: Targets,
    timer: Option<GpuTimer>,
    last_view: Option<(CameraView, RenderSettings)>,
    draw: FrameDraw,
    // Statistics.
    triangles: u64,
    mesh_bytes: u64,
    lod_counts: [usize; 4],
    drawn_chunks: usize,
    drawn_regions: usize,
    drawn_triangles: u64,
    drawn_far_tiles: usize,
    /// Camera of the last prepared frame (level of detail is chosen relative to it) and its
    /// view direction (meshing and region rebuilds favour what it looks at).
    last_camera_pos: Option<DVec3>,
    last_camera_forward: Option<DVec3>,
    /// Level-of-detail scan of the meshed chunks (started when the camera changes chunk column).
    lod_scan: LodScan,
    /// Wall time of one meshing job in ms (moving average; a job that would end past the sync
    /// budget is not started).
    job_wall_ms: f32,
    /// Time of rebuilding the dirty region buffers at the end of a sync in ms (moving average).
    flush_ms: f32,
    profile: SyncProfile,
    jobs: u64,
    job_ms_sum: f64,
    last_batch_ms: f32,
    last_sync: Duration,
}

impl SmoothRenderer {
    /// Creates the renderer for a surface of `format` and meshes everything `world` already
    /// holds (a streamed world starts empty and is meshed by [`SmoothRenderer::sync_world`]).
    /// `internal_size` is the scene resolution that is upscaled to `output_size`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        world: &mut VoxelWorld,
        registry: &MaterialRegistry,
        output_size: (u32, u32),
        internal_size: (u32, u32),
        mesher: MesherKind,
    ) -> Self {
        // Linear HDR scene colour: packed 11/11/10-bit floats where the device can render to
        // them, half floats otherwise.
        let hdr_format = if device
            .features()
            .contains(wgpu::Features::RG11B10UFLOAT_RENDERABLE)
        {
            wgpu::TextureFormat::Rg11b10Ufloat
        } else {
            wgpu::TextureFormat::Rgba16Float
        };
        let bounds = world.bounds();
        let size = bounds.size();
        let cols = (
            (size.x.max(1) as u32).div_ceil(CHUNK_SIZE as u32),
            (size.z.max(1) as u32).div_ceil(CHUNK_SIZE as u32),
        );
        let mask_words = vec![0u32; ((cols.0 * cols.1) as usize).div_ceil(32).max(1)];

        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let frame_buffer = buffer(
            "smooth frame",
            size_of::<FrameUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let offsets_buffer = buffer(
            "smooth chunk offsets",
            (INITIAL_SLOTS * 16) as u64,
            wgpu::BufferUsages::STORAGE,
        );
        let mask_buffer = buffer(
            "smooth loaded mask",
            (mask_words.len() * 4) as u64,
            wgpu::BufferUsages::STORAGE,
        );
        // Zero-filled: no far heights (n = 0) and no seam field (valid = 0) until uploaded.
        let seam_buffer = buffer(
            "smooth seam",
            (seam_field::buffer_words(SURFACE_SETS) * 4) as u64,
            wgpu::BufferUsages::STORAGE,
        );
        let cascade_buffers: [wgpu::Buffer; CASCADES] =
            std::array::from_fn(|_| buffer("smooth cascade", 64, wgpu::BufferUsages::UNIFORM));

        let shadow_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("smooth shadow cascades"),
            size: wgpu::Extent3d {
                width: SHADOW_SIZE,
                height: SHADOW_SIZE,
                depth_or_array_layers: CASCADES as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let cascade1_static = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("smooth cascade 1 static"),
            size: wgpu::Extent3d {
                width: SHADOW_SIZE,
                height: SHADOW_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let cascade1_static_view =
            cascade1_static.create_view(&wgpu::TextureViewDescriptor::default());
        let shadow_array_view = shadow_texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let shadow_layer_views: [wgpu::TextureView; CASCADES] = std::array::from_fn(|i| {
            shadow_texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: i as u32,
                array_layer_count: Some(1),
                ..Default::default()
            })
        });
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("smooth shadow sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let both = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth frame bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: both,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_entry(1, wgpu::ShaderStages::VERTEX),
                // The loaded-column mask is read by the far water's fragment shader as well.
                storage_entry(2, both),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                // Atmosphere: sky view, aerial perspective froxels, their sampler, sky SH.
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                storage_entry(8, wgpu::ShaderStages::FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Terrain materials: the GPU material table and the baked pattern layers.
                storage_entry(10, wgpu::ShaderStages::FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 11,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 12,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 13,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // Far clipmap surface: per-ring normal / canopy texture, material texture and the
                // ring windows (see far_surface.rs).
                wgpu::BindGroupLayoutEntry {
                    binding: 14,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 15,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 16,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // Photoscan sets (scan_tex.rs): albedo + height, normal XY, per-layer uniform and
                // roughness + AO (binding 20).
                wgpu::BindGroupLayoutEntry {
                    binding: 17,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 18,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 19,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 20,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                // Environment: cloud shadow map, the `Env` uniform, the hydro surface texture.
                wgpu::BindGroupLayoutEntry {
                    binding: 21,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 22,
                    // The vertex stage reads the wind and the bend actors.
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 23,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                storage_entry(24, wgpu::ShaderStages::VERTEX_FRAGMENT),
            ],
        });
        let offsets_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth offsets bgl"),
            entries: &[storage_entry(0, wgpu::ShaderStages::VERTEX)],
        });
        let cascade_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth cascade bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let cascade_binds: [wgpu::BindGroup; CASCADES] = std::array::from_fn(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("smooth cascade bind"),
                layout: &cascade_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cascade_buffers[i].as_entire_binding(),
                }],
            })
        });
        let overlay_buffer = buffer("smooth cascade overlay", 64, wgpu::BufferUsages::UNIFORM);
        let overlay_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smooth cascade overlay bind"),
            layout: &cascade_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: overlay_buffer.as_entire_binding(),
            }],
        });
        let atmos = AtmosGpu::new(device);
        let mut clouds = CloudsGpu::new(device, queue, hdr_format, &atmos);
        let hydro_surface = HydroSurface::new(device);
        let env_buffer = buffer(
            "smooth env",
            size_of::<EnvUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let water_optics = water_optics(registry);
        let exposure = ExposureGpu::new(device);
        let post = PostPass::new(device, hdr_format, &frame_bgl);
        let terrain_tex = TerrainTextures::bake(device, queue);
        let far_surface = FarSurfaceGpu::new(device);
        let texture_sets = TextureSetRegistry::load_bundled()
            .and_then(|sets| sets.validate(registry).map(|()| sets))
            .unwrap_or_else(|e| {
                tracing::warn!("texture sets unavailable, using procedural patterns: {e}");
                TextureSetRegistry::default()
            });
        let scan = ScanTextures::load(device, queue, &texture_sets);
        let material_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smooth material table"),
            size: (MATERIAL_SLOTS * size_of::<MaterialGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &material_buffer,
            0,
            bytemuck::cast_slice(&material_gpu_table(registry, &scan.layout)),
        );
        let frame_bind = Self::make_frame_bind(
            device,
            &frame_bgl,
            &frame_buffer,
            &offsets_buffer,
            &mask_buffer,
            &shadow_array_view,
            &shadow_sampler,
            &atmos,
            &terrain_tex,
            &material_buffer,
            &far_surface,
            &scan,
            &EnvViews {
                cloud_shadow: clouds.shadow_view(),
                env: &env_buffer,
                hydro: hydro_surface.view(),
                seam: &seam_buffer,
            },
        );
        let offsets_bind = Self::make_offsets_bind(device, &offsets_bgl, &offsets_buffer);

        let terrain_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth terrain"),
            source: wgpu::ShaderSource::Wgsl(terrain_wgsl(!scan.layout.is_empty()).into()),
        });
        let shadow_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth shadow"),
            source: wgpu::ShaderSource::Wgsl(SHADOW_WGSL.into()),
        });
        let main_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth main"),
            bind_group_layouts: &[Some(&frame_bgl)],
            immediate_size: 0,
        });
        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth shadow"),
            bind_group_layouts: &[Some(&cascade_bgl), Some(&offsets_bgl)],
            immediate_size: 0,
        });
        let multisample = wgpu::MultisampleState {
            count: SAMPLES,
            mask: !0,
            alpha_to_coverage_enabled: false,
        };
        let color_target = opaque_targets(hdr_format);
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth sky"),
            layout: Some(&main_layout),
            vertex: wgpu::VertexState {
                module: &terrain_module,
                entry_point: Some("vs_sky"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample,
            fragment: Some(wgpu::FragmentState {
                module: &terrain_module,
                entry_point: Some("fs_sky"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &color_target,
            }),
            multiview_mask: None,
            cache: None,
        });
        // The voxel terrain in one variant per subset of the weather shading (`GroundFx`).
        let make_terrain = |label: &str, constants: &[(&str, f64)]| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&main_layout),
                vertex: wgpu::VertexState {
                    module: &terrain_module,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[vertex_layout()],
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                // Reverse-Z with an infinite far plane.
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample,
                fragment: Some(wgpu::FragmentState {
                    module: &terrain_module,
                    entry_point: Some("fs_chunk"),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants,
                        ..Default::default()
                    },
                    targets: &color_target,
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let terrain_pipelines: Vec<wgpu::RenderPipeline> = (0..GroundFx::COUNT)
            .map(|i| make_terrain("smooth terrain", &GroundFx::from_index(i).constants()))
            .collect();
        let far_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth far terrain"),
            layout: Some(&main_layout),
            vertex: wgpu::VertexState {
                module: &terrain_module,
                entry_point: Some("vs_far"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[vertex_layout(), horizon_layout()],
            },
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample,
            fragment: Some(wgpu::FragmentState {
                module: &terrain_module,
                entry_point: Some("fs_far"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &color_target,
            }),
            multiview_mask: None,
            cache: None,
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth shadow"),
            layout: Some(&shadow_layout),
            vertex: wgpu::VertexState {
                module: &shadow_module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[vertex_layout()],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });

        let trees = TreeGpu::new(
            device,
            queue,
            hdr_format,
            DEPTH_FORMAT,
            SAMPLES,
            TERRAIN_WGSL,
            &frame_bgl,
            &cascade_bgl,
        );
        let cover = CoverGpu::new(
            device,
            hdr_format,
            DEPTH_FORMAT,
            SAMPLES,
            &crate::trees::main_wgsl(TERRAIN_WGSL),
            &frame_bgl,
        );
        let scatter = ScatterGpu::new(
            device,
            hdr_format,
            DEPTH_FORMAT,
            SAMPLES,
            &crate::trees::main_wgsl(TERRAIN_WGSL),
            &frame_bgl,
            &cascade_bgl,
            trees.leaf_layout(),
        );
        let scatter_rules = std::sync::Arc::new(
            cw_data::ScatterRegistry::load_bundled()
                .and_then(|r| r.resolve(registry))
                .unwrap_or_else(|e| {
                    tracing::warn!("landscape scatter disabled: {e}");
                    Vec::new()
                }),
        );
        let scatter_reach_m = scatter_rules
            .iter()
            .map(|r| r.rule.near_wood_m.unwrap_or(0.0) + r.rule.cluster_radius_m.unwrap_or(0.0))
            .fold(1.0f32, f32::max);
        let dynamic = DynamicGpu::new(
            device,
            hdr_format,
            DEPTH_FORMAT,
            SAMPLES,
            TERRAIN_WGSL,
            &frame_bgl,
            &cascade_bgl,
        );
        let bodies = BodiesGpu::new(
            device,
            hdr_format,
            DEPTH_FORMAT,
            SAMPLES,
            TERRAIN_WGSL,
            &frame_bgl,
            &cascade_bgl,
            trees.leaf_layout(),
        );
        let micro = crate::micro_devices::gpu::MicroDevicesGpu::new(
            device,
            hdr_format,
            DEPTH_FORMAT,
            SAMPLES,
            TERRAIN_WGSL,
            &frame_bgl,
            &cascade_bgl,
        );
        let sculpt = crate::micro_devices::sculpt_overlay::SculptOverlayGpu::new(
            device,
            hdr_format,
            VELOCITY_FORMAT,
            DEPTH_FORMAT,
            SAMPLES,
            TERRAIN_WGSL,
            &frame_bgl,
            exposure.state(),
        );
        let fauna = FaunaGpu::new(
            device,
            hdr_format,
            DEPTH_FORMAT,
            SAMPLES,
            TERRAIN_WGSL,
            &frame_bgl,
            &cascade_bgl,
        );
        let gtao = GtaoPass::new(device, hdr_format, TERRAIN_WGSL, &frame_bgl);
        let mut water = WaterGpu::new(device, hdr_format, DEPTH_FORMAT, SAMPLES, &frame_bgl);
        let mut smoke = crate::smoke::SmokeGpu::new(device, hdr_format, &frame_bgl);
        let ambient_gpu = ParticlesGpu::new(
            device,
            hdr_format,
            VELOCITY_FORMAT,
            DEPTH_FORMAT,
            SAMPLES,
            &frame_bgl,
        );
        let precip = crate::precip::PrecipGpu::new(
            device,
            hdr_format,
            VELOCITY_FORMAT,
            DEPTH_FORMAT,
            SAMPLES,
            &frame_bgl,
        );
        let timer = device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
            .then(|| GpuTimer::new(device, queue));
        let targets = Self::create_targets(device, hdr_format, internal_size, output_size, false);
        clouds.bind_targets(device, targets.size, &targets.depth);
        let mut resolve = ResolvePass::new(device, format);
        let mut exposure = exposure;
        let mut post = post;
        Self::bind_resolve(device, &mut resolve, &mut exposure, &mut post, &targets);
        let mut gtao = gtao;
        Self::bind_gtao(device, &mut gtao, &targets);
        let depth_view = targets
            .depth_copy
            .create_view(&wgpu::TextureViewDescriptor::default());
        let hdr_copy_view = targets.hdr_copy.clone();
        water.bind_depth(device, &depth_view, &hdr_copy_view);
        smoke.bind_depth(device, &depth_view);
        let mut renderer = Self {
            device: device.clone(),
            format,
            storage_target: false,
            resolve_mode: ResolveMode::TwoPass,
            table: Arc::new(MaterialTable::from_registry(registry)),
            exclude_trees: false,
            trees,
            cover,
            scatter,
            scatter_rules,
            scatter_canopy: Arc::new(ScatterCanopy::default()),
            scatter_stale: std::collections::BTreeSet::new(),
            scatter_reach_m,
            mesher,
            cpu: BTreeMap::new(),
            regions: BTreeMap::new(),
            dirty_regions: BTreeSet::new(),
            shadow_dirty_regions: BTreeMap::new(),
            changed_boxes: Vec::new(),
            terrain_chunks: 0,
            known: BTreeMap::new(),
            dirty: DirtyQueue::default(),
            mirror: ChunkMirror::new(world.bounds()),
            mesh_worker: MeshWorker::spawn(crate::mesh_worker::default_threads())
                .map_err(|e| tracing::warn!(%e, "no meshing threads; meshing in place"))
                .ok(),
            mesh_ctx: None,
            in_flight: BTreeMap::new(),
            outstanding: 0,
            next_generation: 0,
            coarse: BTreeSet::new(),
            skipped_uniform: 0,
            centre: ChunkPos::new(0, 0, 0),
            free_slots: Vec::new(),
            next_slot: 1,
            offsets: vec![[0.0; 4]; INITIAL_SLOTS],
            mask_cols: cols,
            seam_field: None,
            seam_dirty: true,
            mask_words,
            column_counts: vec![0; (cols.0 * cols.1) as usize],
            mask_dirty: false,
            smoke,
            far_data: None,
            far_sampler: None,
            far_built_at: None,
            far_centre: None,
            far_worker: None,
            far_requested: None,
            far_incoming: None,
            far_set: 0,
            far_tiles: Vec::new(),
            far_triangles: 0,
            far_water_triangles: 0,
            far_changed: false,
            water_bytes: 0,
            water,
            dynamic,
            bodies,
            micro,
            sculpt,
            body_table: MaterialTable::from_registry(registry),
            props: PropTracker::default(),
            props_revision: 0,
            fauna,
            ambient: AmbientParticles::default(),
            ambient_gpu,
            ambient_anchors: AmbientAnchors::default(),
            ambient_anchor_key: None,
            ambient_anchor_age: 0,
            ambient_crowns: Vec::new(),
            ambient_active: false,
            wind: crate::wind::WindState::default(),
            weather: crate::weather::WeatherTracker::default(),
            precip,
            bend_actors: Vec::new(),
            point_lights: Vec::new(),
            point_lights_drawn: 0,
            water_active: false,
            smoke_active: false,
            water_triangles_drawn: 0,
            frame_buffer,
            offsets_buffer,
            mask_buffer,
            seam_buffer,
            cascade_buffers,
            cascade_binds,
            cascade_cache: [None; CASCADES],
            cascade_forced: [None; CASCADES],
            cascade_age: [u32::MAX; CASCADES],
            cascade1_static_view,
            cascade1_static_tex: cascade1_static,
            overlay_buffer,
            overlay_bind,
            layer1_dynamic: None,
            skip_list: std::env::var("CW_SMOOTH_SKIP")
                .map(|v| v.split(',').map(str::to_owned).collect())
                .unwrap_or_default(),
            tree_revision: 0,
            shadow_texture,
            shadow_array_view,
            shadow_layer_views,
            shadow_sampler,
            frame_bgl,
            frame_bind,
            offsets_bgl,
            offsets_bind,
            shadow_pipeline,
            sky_pipeline,
            terrain_pipelines,
            far_pipeline,
            gtao,
            hdr_format,
            atmos,
            clouds,
            hydro_surface,
            env_buffer,
            water_optics,
            terrain_tex,
            scan,
            material_buffer,
            far_surface,
            exposure,
            post,
            last_frame_at: None,
            resolve,
            temporal: TemporalState {
                frame: 0,
                prev: None,
                valid: false,
                latest: 0,
                source: 0,
            },
            targets,
            timer,
            last_view: None,
            draw: FrameDraw::default(),
            triangles: 0,
            mesh_bytes: 0,
            lod_counts: [0; 4],
            drawn_chunks: 0,
            drawn_regions: 0,
            drawn_triangles: 0,
            drawn_far_tiles: 0,
            last_camera_pos: None,
            last_camera_forward: None,
            lod_scan: LodScan::default(),
            job_wall_ms: DEFAULT_JOB_MS,
            flush_ms: 0.0,
            profile: SyncProfile::default(),
            jobs: 0,
            job_ms_sum: 0.0,
            last_batch_ms: 0.0,
            last_sync: Duration::ZERO,
        };
        // Everything the world holds at creation (the lab scene) is meshed on the first sync.
        for pos in world.chunk_positions_sorted() {
            renderer.mirror.set(pos, world.slot(pos));
            if !renderer.is_trivial(world, pos) {
                renderer.dirty.insert(pos, DIRTY_DATA);
            }
        }
        let _ = world.take_dirty_chunks(usize::MAX);
        tracing::info!(
            ?mesher,
            timing = renderer.timer.is_some(),
            "smooth renderer ready"
        );
        renderer
    }

    #[allow(clippy::too_many_arguments)] // one resource per binding
    fn make_frame_bind(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        frame: &wgpu::Buffer,
        offsets: &wgpu::Buffer,
        mask: &wgpu::Buffer,
        shadow: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
        atmos: &AtmosGpu,
        terrain: &TerrainTextures,
        materials: &wgpu::Buffer,
        far_surface: &FarSurfaceGpu,
        scan: &ScanTextures,
        env: &EnvViews<'_>,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smooth frame bind"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: offsets.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: mask.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(shadow),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(atmos.sky_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(atmos.aerial()),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::Sampler(atmos.sampler()),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: atmos.sky_sh().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(atmos.sky_clear()),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: materials.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::TextureView(&terrain.pbr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: wgpu::BindingResource::TextureView(&terrain.norm_view),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: wgpu::BindingResource::Sampler(&terrain.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::TextureView(&far_surface.normal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: wgpu::BindingResource::TextureView(&far_surface.material_view),
                },
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: far_surface.rings.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 17,
                    resource: wgpu::BindingResource::TextureView(&scan.albedo_view),
                },
                wgpu::BindGroupEntry {
                    binding: 18,
                    resource: wgpu::BindingResource::TextureView(&scan.nrm_view),
                },
                wgpu::BindGroupEntry {
                    binding: 19,
                    resource: scan.sets_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 20,
                    resource: wgpu::BindingResource::TextureView(&scan.rao_view),
                },
                wgpu::BindGroupEntry {
                    binding: 21,
                    resource: wgpu::BindingResource::TextureView(env.cloud_shadow),
                },
                wgpu::BindGroupEntry {
                    binding: 22,
                    resource: env.env.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 23,
                    resource: wgpu::BindingResource::TextureView(env.hydro),
                },
                wgpu::BindGroupEntry {
                    binding: 24,
                    resource: env.seam.as_entire_binding(),
                },
            ],
        })
    }

    fn make_offsets_bind(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        offsets: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smooth offsets bind"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: offsets.as_entire_binding(),
            }],
        })
    }

    fn create_targets(
        device: &wgpu::Device,
        hdr_format: wgpu::TextureFormat,
        internal: (u32, u32),
        output: (u32, u32),
        fused_storage: bool,
    ) -> Targets {
        let size = (internal.0.max(1), internal.1.max(1));
        let output = (output.0.max(1), output.1.max(1));
        let extent = |s: (u32, u32)| wgpu::Extent3d {
            width: s.0,
            height: s.1,
            depth_or_array_layers: 1,
        };
        let texture = |label: &str,
                       s: (u32, u32),
                       format: wgpu::TextureFormat,
                       usage: wgpu::TextureUsages| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: extent(s),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let attach_sample =
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        // Only add STORAGE_BINDING to history/display when the fused compute resolve is enabled:
        // on Apple GPUs `MTLTextureUsageShaderWrite` disables lossless framebuffer compression.
        let attach_storage = if fused_storage {
            attach_sample | wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC
        } else {
            attach_sample | wgpu::TextureUsages::COPY_SRC
        };
        let depth_texture = texture(
            "smooth depth",
            size,
            DEPTH_FORMAT,
            attach_sample | wgpu::TextureUsages::COPY_SRC,
        );
        let depth = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_copy = texture(
            "smooth depth copy",
            size,
            DEPTH_FORMAT,
            wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let hdr_texture = texture(
            "smooth hdr",
            size,
            hdr_format,
            attach_sample | wgpu::TextureUsages::COPY_SRC,
        );
        let hdr = hdr_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let hdr_copy_texture = texture(
            "smooth hdr copy",
            size,
            hdr_format,
            wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let hdr_copy = hdr_copy_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let direct_texture = texture("smooth direct light", size, hdr_format, attach_sample);
        let direct = direct_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let ambient_texture = texture("smooth ambient light", size, hdr_format, attach_sample);
        let ambient = ambient_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let normal_texture = texture("smooth normals", size, NORMAL_FORMAT, attach_sample);
        let normal = normal_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let ao_texture = texture("smooth gtao", half_size(size), AO_FORMAT, attach_sample);
        let ao = ao_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let velocity_texture = texture("smooth velocity", size, VELOCITY_FORMAT, attach_sample);
        let velocity = velocity_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let history_textures: [wgpu::Texture; 2] = std::array::from_fn(|_| {
            texture("smooth history", output, HISTORY_FORMAT, attach_storage)
        });
        let history = std::array::from_fn(|i| {
            history_textures[i].create_view(&wgpu::TextureViewDescriptor::default())
        });
        let display_texture = texture("smooth display", output, DISPLAY_FORMAT, attach_storage);
        let display = display_texture.create_view(&wgpu::TextureViewDescriptor::default());
        Targets {
            size,
            output,
            depth_texture,
            depth,
            depth_copy,
            hdr_copy_texture,
            hdr_copy,
            _hdr_texture: hdr_texture,
            hdr,
            _direct_texture: direct_texture,
            direct,
            _ambient_texture: ambient_texture,
            ambient,
            _normal_texture: normal_texture,
            normal,
            _ao_texture: ao_texture,
            ao,
            _velocity_texture: velocity_texture,
            velocity,
            _history_textures: history_textures,
            history,
            _display_texture: display_texture,
            display,
            fused_storage,
        }
    }

    fn bind_gtao(device: &wgpu::Device, gtao: &mut GtaoPass, targets: &Targets) {
        gtao.bind(
            device,
            &GtaoInputs {
                depth: &targets.depth,
                normal: &targets.normal,
                direct: &targets.direct,
                ambient: &targets.ambient,
                ao: &targets.ao,
            },
        );
    }

    fn bind_resolve(
        device: &wgpu::Device,
        resolve: &mut ResolvePass,
        exposure: &mut ExposureGpu,
        post: &mut PostPass,
        targets: &Targets,
    ) {
        post.bind(
            device,
            targets.size,
            &targets.hdr,
            &targets.depth,
            exposure.state(),
        );
        if let (Some(bloom), Some(shafts)) = (post.bloom_view(), post.shafts_view()) {
            resolve.bind(
                device,
                &targets.hdr,
                &targets.velocity,
                &targets.depth,
                [&targets.history[0], &targets.history[1]],
                &targets.display,
                exposure.state(),
                bloom,
                shafts,
                targets.fused_storage,
            );
        }
        exposure.bind(device, &targets.hdr, targets.size);
    }

    /// Re-creates the render targets at the given sizes and rebinds everything that reads them.
    fn rebuild_targets(&mut self, device: &wgpu::Device, internal: (u32, u32), output: (u32, u32)) {
        self.targets = Self::create_targets(
            device,
            self.hdr_format,
            internal,
            output,
            self.targets.fused_storage,
        );
        Self::bind_resolve(
            device,
            &mut self.resolve,
            &mut self.exposure,
            &mut self.post,
            &self.targets,
        );
        Self::bind_gtao(device, &mut self.gtao, &self.targets);
        self.clouds
            .bind_targets(device, self.targets.size, &self.targets.depth);
        let view = self
            .targets
            .depth_copy
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.water.bind_depth(device, &view, &self.targets.hdr_copy);
        self.smoke.bind_depth(device, &view);
        self.temporal.valid = false;
    }

    // ---- configuration ----

    /// The active mesher.
    pub fn mesher(&self) -> MesherKind {
        self.mesher
    }

    /// Switches the mesher: drops every chunk mesh and queues all loaded chunks for re-meshing
    /// (done by the next sync), and restarts the meshing statistics.
    pub fn set_mesher(&mut self, kind: MesherKind) {
        if kind == self.mesher {
            return;
        }
        self.mesher = kind;
        self.mesh_ctx = None;
        self.drop_all_meshes();
        self.requeue_known();
        self.jobs = 0;
        self.job_ms_sum = 0.0;
        self.last_batch_ms = 0.0;
    }

    /// Whether grown wood, foliage and berry voxels are left out of the terrain meshes (the
    /// instanced trees of [`SmoothRenderer::set_trees`] draw them instead; what was laid by hand
    /// is meshed either way).
    pub fn exclude_trees(&self) -> bool {
        self.exclude_trees
    }

    /// Switches whether tree voxels are meshed as terrain. Drops every chunk mesh and queues all
    /// loaded chunks for re-meshing, like [`SmoothRenderer::set_mesher`].
    pub fn set_exclude_trees(&mut self, registry: &MaterialRegistry, exclude: bool) {
        if exclude == self.exclude_trees {
            return;
        }
        self.exclude_trees = exclude;
        self.table = Arc::new(MaterialTable::from_registry_opts(registry, exclude));
        self.precip.roof_mut().clear();
        self.mesh_ctx = None;
        self.drop_all_meshes();
        self.requeue_known();
    }

    /// The material table the renderer meshes with (colours for tree instances).
    pub fn material_table(&self) -> &MaterialTable {
        &self.table
    }

    /// Grows and meshes the botanical trees of every species of `plants` that has a morphology
    /// and resolvable materials (`cw_flora` skeletons, two seeded variations each).
    pub fn init_species(
        &mut self,
        queue: &wgpu::Queue,
        plants: &PlantRegistry,
        materials: &MaterialRegistry,
    ) {
        let species: Vec<crate::botanical::TreeSpecies> = plants
            .iter()
            .filter(|(_, s)| {
                s.morphology.is_some()
                    && materials.id_of(&s.foliage_material).is_some()
                    && s.trunk_material
                        .as_ref()
                        .is_none_or(|t| materials.id_of(t).is_some())
            })
            .filter_map(|(id, s)| crate::botanical::TreeSpecies::of(id, s))
            .collect();
        let tier = self.trees.tier();
        self.trees.init_species(&self.device, queue, species, tier);
        self.tree_revision += 1;
    }

    /// Switches between the game (Tier B) and hero (Tier C) botanical trees; rebuilds their meshes
    /// and the leaf texture.
    pub fn set_tree_tier(&mut self, queue: &wgpu::Queue, tier: crate::TreeDetailTier) {
        self.trees.set_tier(&self.device, queue, tier);
        self.tree_revision += 1;
    }

    /// The active botanical tree tier.
    pub fn tree_tier(&self) -> crate::TreeDetailTier {
        self.trees.tier()
    }

    /// Replaces the instanced trees. They are frustum culled and bucketed by distance every frame
    /// (level of detail 0 under 50 m, 1 under 140 m, 2 out to 900 m: octahedral impostors for species
    /// trees); levels 0 and 1 cast shadows, impostors into the last cascade.
    ///
    /// The understory scatter reads the trees too (shade, trunks): the chunks near trees that
    /// came, went or changed re-collect their scatter over the next syncs.
    pub fn set_trees(&mut self, trees: &[SmoothTreeInstance]) {
        self.trees.set_trees(trees);
        self.tree_revision += 1;
        self.ambient_crowns = trees
            .iter()
            .filter(|t| !t.conical && t.crown_radius_m > 0.0)
            .map(|t| {
                let a = Vec3::from(t.anchor_m);
                let start = t.crown_start_frac.clamp(0.0, 1.0);
                Crown {
                    centre_m: a + Vec3::Y * (t.height_m * (start + (1.0 - start) * 0.5)),
                    radius_m: t.crown_radius_m,
                    ground_y_m: a.y,
                }
            })
            .collect();
        let canopy = ScatterCanopy::from_trees(trees);
        let areas = canopy.changed_areas(&self.scatter_canopy, self.scatter_reach_m);
        let near = self
            .known
            .iter()
            .filter(|&(_, &lod)| lod <= SCATTER_MAX_LOD)
            .map(|(p, _)| *p);
        self.scatter_stale
            .extend(crate::scatter::chunks_in_areas(&areas, near));
        tracing::debug!(
            trees = trees.len(),
            changed_areas = areas.len(),
            stale_chunks = self.scatter_stale.len(),
            "scatter canopy updated"
        );
        self.scatter_canopy = Arc::new(canopy);
        self.mesh_ctx = None;
    }

    /// Re-collects the scatter of up to [`SCATTER_REFRESH_BATCH`] stale chunks (in parallel).
    fn refresh_scatter(&mut self, world: &VoxelWorld) {
        let batch: Vec<ChunkPos> = self
            .scatter_stale
            .iter()
            .take(SCATTER_REFRESH_BATCH)
            .copied()
            .collect();
        if batch.is_empty() {
            return;
        }
        let (table, rules, canopy) = (&*self.table, &*self.scatter_rules, &*self.scatter_canopy);
        let results: Vec<(ChunkPos, Vec<ScatterPoint>)> = batch
            .par_iter()
            .map(|&p| (p, collect_scatter(world, table, rules, canopy, p)))
            .collect();
        for (pos, points) in results {
            self.scatter_stale.remove(&pos);
            if self
                .known
                .get(&pos)
                .is_some_and(|&lod| lod <= SCATTER_MAX_LOD)
            {
                self.scatter.set_chunk(pos, points);
            }
        }
    }

    /// Replaces the dynamic boxes (animals, machines, debris) drawn this frame: one instanced
    /// draw, frustum culled, shaded like the terrain and cast into the two nearest shadow
    /// cascades. `_dt_s` is accepted for parity with the ray marcher (TAA motion; unused here).
    pub fn set_dynamic_boxes(&mut self, _device: &wgpu::Device, boxes: &[DynamicBox], _dt_s: f32) {
        self.dynamic.set_boxes(boxes);
    }

    /// Replaces the rigid bodies drawn this frame (ADR 0009): felled trees and logs with their
    /// species mesh, clip planes and end-grain caps; anything else meshed from its voxels and
    /// cached by the voxel signature, rebuilding at most [`crate::bodies::MESH_BUDGET_MS`] per
    /// call. Bodies that cannot be drawn yet are returned so the caller can draw a stand-in.
    pub fn set_bodies(&mut self, bodies: &[BodyInstance]) -> BodyFrame {
        let cam = self.last_camera_pos.unwrap_or(DVec3::ZERO);
        self.bodies.set_bodies(
            &self.device,
            bodies,
            &self.body_table,
            self.mesher,
            self.trees.botanical(),
            cam,
        )
    }

    /// Replaces the physical props near the camera (ADR 0009). An intact prop is drawn as its
    /// faceted proxy and its cells are left out of the chunk meshes; once its voxels change it
    /// is drawn from them. Chunks whose mask changes are meshed again.
    pub fn set_physical_props(&mut self, world: &VoxelWorld, props: &[PhysicalProxy]) {
        for pos in self.props.set(props, world, &self.body_table) {
            if self.known.contains_key(&pos) {
                self.dirty.insert(pos, DIRTY_DATA);
            }
        }
        self.sync_prop_proxies();
    }

    /// Whether the physical prop with this key is drawn as a proxy (`None`: not tracked).
    pub fn physical_prop_intact(&self, key: u64) -> Option<bool> {
        self.props.is_intact(key)
    }

    fn sync_prop_proxies(&mut self) {
        if self.props.revision != self.props_revision {
            self.props_revision = self.props.revision;
            self.scatter
                .set_physical(self.props.proxy_points(&self.body_table));
        }
    }

    /// Whether the voxel mesh of a body signature is cached (drawn without a stand-in).
    pub fn has_body_mesh(&self, signature: u64) -> bool {
        self.bodies.has_mesh(signature)
    }

    /// Replaces the animals drawn this frame as procedural quadrupeds. `species` holds the
    /// anatomy of every species (indexed by [`FaunaInstance::species`]); the meshes are rebuilt
    /// only when it changes. `dt_s` is the simulated time since the previous call (0 while
    /// paused): it advances the gaits and the idle motion. The nearest
    /// [`crate::fauna::gpu::MAX_FAUNA`] animals are posed, frustum culled, drawn into the
    /// G-buffer and cast into the two nearest shadow cascades.
    pub fn set_fauna(
        &mut self,
        species: &[cw_data::QuadrupedAnatomy],
        animals: &[FaunaInstance],
        dt_s: f32,
    ) {
        self.fauna.set(&self.device, species, animals, dt_s);
    }

    /// Binds (or unbinds with `None`) the hydro shallow-water grid. The simulation's GPU buffers
    /// are read directly by the water pass; nothing is copied.
    pub fn set_water_grid(&mut self, device: &wgpu::Device, grid: Option<WaterGrid>) {
        self.water.set_grid(device, grid);
    }

    /// Binds (or unbinds with `None`) the atmosphere window whose aerosols are drawn as smoke
    /// after the water. The simulation's GPU buffers are read directly; nothing is copied.
    pub fn set_smoke_grid(&mut self, device: &wgpu::Device, grid: Option<cw_render::SmokeGrid>) {
        self.smoke.set_grid(device, grid);
    }

    /// Sets the water animation state (ripple and foam time, rain).
    pub fn set_water_state(&mut self, state: WaterState) {
        self.water.set_state(state);
    }

    /// Sets the cloud weather: the coverage map around the camera, the wind and the layer
    /// bounds. A malformed map (wrong size, empty layer) is ignored.
    pub fn set_cloud_weather(&mut self, queue: &wgpu::Queue, weather: &CloudWeather) {
        self.clouds.set_weather(queue, weather);
    }

    /// The cloud layer data (loaded from `assets/data/clouds.ron`).
    pub fn cloud_data(&self) -> &cw_data::CloudsData {
        self.clouds.data()
    }

    /// Replaces the cloud layer data (the layer bounds and wind come with the weather).
    pub fn set_cloud_data(&mut self, data: cw_data::CloudsData) {
        self.clouds.set_data(data);
    }

    /// Sets the wind near the ground that sways grass, the understory and the trees (at least a
    /// light breeze is always kept, see [`crate::wind::MIN_BREEZE_M_S`]).
    pub fn set_surface_wind(&mut self, wind: crate::wind::SurfaceWind) {
        self.wind.set(wind);
    }

    /// Sets the weather and the season the next frame draws (see [`crate::weather`]): rain,
    /// snow, wet surfaces, snow cover, the snow line and the season of the foliage.
    pub fn set_weather(&mut self, input: crate::weather::WeatherInput) {
        self.weather.set(input);
    }

    /// The weather the last prepared frame drew.
    pub fn weather(&self) -> crate::weather::WeatherState {
        self.weather.state()
    }

    /// Sets the bodies that push the vegetation aside this frame (the player, animals); the
    /// nearest [`crate::wind::MAX_BEND_ACTORS`] to the camera are used.
    pub fn set_bend_actors(&mut self, actors: &[crate::wind::BendActor]) {
        self.bend_actors.clear();
        self.bend_actors.extend_from_slice(actors);
    }

    /// The intact understory items (shrubs, fern beds, saplings) within about `radius_m` of
    /// `centre` that animals may hide in or browse at, per their scatter rules. Cleared shrubs
    /// are not listed; the order is deterministic (by chunk, then placement).
    pub fn understory_cover(
        &self,
        centre: DVec3,
        radius_m: f64,
    ) -> Vec<crate::scatter::UnderstoryCover> {
        let mut out = Vec::new();
        self.scatter.understory_cover(centre, radius_m, &mut out);
        out
    }

    /// The nearest loose item, else the nearest berry bush or clearable shrub of the understory,
    /// along the ray from `origin` in the unit direction `dir`, within `max_m`. A loose item may
    /// lie a hand's breadth farther, half sunk in the ground that stops the ray.
    pub fn scatter_pick(
        &self,
        origin: DVec3,
        dir: Vec3,
        max_m: f32,
    ) -> Option<crate::scatter::ScatterHit> {
        self.scatter.pick(origin, dir, max_m)
    }

    /// What picking up a loose item of scatter rule `rule` ([`crate::scatter::ScatterHit::pickup`])
    /// gives.
    pub fn scatter_pickup(&self, rule: u16) -> Option<&cw_data::ResolvedPickup> {
        self.scatter_rules.get(usize::from(rule))?.pickup.as_ref()
    }

    /// Picks the fruit off a berry bush of the understory on `game_day`: its fruit is no longer
    /// drawn, the bush stays (until [`SmoothRenderer::regrow_understory_fruit`]). Returns whether
    /// anything changed.
    pub fn mark_fruit_harvested(&mut self, key: crate::scatter::ScatterKey, game_day: f64) -> bool {
        self.scatter.mark_fruit_harvested(key, game_day)
    }

    /// What the player did to the understory (to save it).
    pub fn understory_edits(&self) -> &crate::scatter::ScatterEdits {
        self.scatter.edits()
    }

    /// Replaces the understory edits (a loaded save): cleared shrubs disappear and picked bushes
    /// lose their fruit, also in chunks that are placed already.
    pub fn set_understory_edits(&mut self, edits: crate::scatter::ScatterEdits) {
        self.scatter.set_edits(edits);
    }

    /// Lets berry bushes picked `cooldown_days` or longer before `game_day` fruit again; returns
    /// how many did.
    pub fn regrow_understory_fruit(&mut self, game_day: f64, cooldown_days: f64) -> usize {
        self.scatter.regrow_fruit(game_day, cooldown_days)
    }

    /// Clears a shrub of the understory away (with its fruit). Returns whether anything changed.
    pub fn mark_shrub_cleared(&mut self, key: crate::scatter::ScatterKey) -> bool {
        self.scatter.mark_removed(key)
    }

    /// Takes a loose item away that was picked up. Returns whether it was still there.
    pub fn mark_picked_up(&mut self, key: crate::scatter::ScatterKey) -> bool {
        self.scatter.mark_removed(key)
    }

    /// Replaces the placed micro-components drawn this frame (R8 Stage 1): each mesh is
    /// uploaded once per key; every device that gives off light also becomes a point light (on
    /// top of [`SmoothRenderer::set_point_lights`]). An empty list costs nothing.
    pub fn set_micro_devices(&mut self, devices: &[crate::micro_devices::MicroDeviceInstance]) {
        self.micro.set_devices(&self.device, devices);
    }

    /// Replaces the smoke and steam plumes of machines drawn this frame (see [`crate::plumes`]);
    /// an empty list costs nothing.
    pub fn set_plumes(&mut self, plumes: &[crate::plumes::Plume]) {
        self.smoke.plumes.set(plumes);
    }

    /// Sets the guides of the sculpting workspace; `None` (no workspace open) costs nothing.
    pub fn set_sculpt_overlay(
        &mut self,
        overlay: Option<crate::micro_devices::sculpt_overlay::SculptOverlay>,
    ) {
        self.sculpt.set(overlay);
    }

    /// Sets the local point lights (lanterns, fires, hot machines, lamps). Each frame the nearest
    /// [`crate::lights::MAX_POINT_LIGHTS`] whose reach touches the view are shaded on every
    /// surface: terrain, trees, scatter, ground cover, water, animals, bodies and boxes.
    pub fn set_point_lights(&mut self, lights: &[PointLight]) {
        self.point_lights.clear();
        self.point_lights.extend_from_slice(lights);
    }

    /// Time the last sync took, in milliseconds.
    pub fn last_sync_ms(&self) -> f64 {
        self.last_sync.as_secs_f64() * 1000.0
    }

    /// Holes near the camera: chunks waiting to be meshed that have no mesh at all yet, within
    /// `radius_m` (horizontal) of the camera the level of detail is chosen for. `O(backlog)`;
    /// for benchmarks and the debug panel, not for every frame.
    pub fn near_holes(&self, radius_m: f64) -> usize {
        let cam = self.lod_camera();
        self.pending_positions()
            .filter(|&p| !self.known.contains_key(&p) && chunk_distance_m(p, cam) < radius_m)
            .count()
    }

    /// Every chunk waiting to be meshed: queued, or with a job in flight.
    fn pending_positions(&self) -> impl Iterator<Item = ChunkPos> + '_ {
        let in_flight = self.in_flight.keys().copied();
        self.dirty
            .positions()
            .chain(in_flight.filter(|&p| !self.dirty.contains(p)))
    }

    /// Statistics for the debug panel.
    pub fn stats(&self) -> SmoothStats {
        let tree = self.trees.stats();
        let cover = self.cover.stats();
        let scatter = self.scatter.stats();
        let fauna = self.fauna.stats();
        SmoothStats {
            mesher: self.mesher,
            total_chunks: self.terrain_chunks,
            drawn_chunks: self.drawn_chunks,
            total_regions: self.regions.len(),
            drawn_regions: self.drawn_regions,
            total_triangles: self.triangles,
            drawn_triangles: self.drawn_triangles,
            far_triangles: self.far_triangles,
            far_tiles: (self.far_tiles.len(), self.drawn_far_tiles),
            cascades_rendered: self.draw.render_cascade.iter().filter(|&&r| r).count(),
            lod_counts: self.lod_counts,
            pending_chunks: self.pending_positions().count(),
            in_flight_chunks: self.in_flight.len(),
            skipped_uniform: self.skipped_uniform,
            mesh_jobs: self.jobs,
            last_ms_per_chunk: self.last_batch_ms,
            avg_ms_per_chunk: if self.jobs == 0 {
                0.0
            } else {
                (self.job_ms_sum / self.jobs as f64) as f32
            },
            mesh_vram_bytes: self.mesh_bytes,
            msaa_samples: SAMPLES,
            tree_count: tree.total,
            trees_drawn: tree.drawn,
            tree_triangles: tree.triangles,
            tree_vram_bytes: tree.bytes,
            tree_tier: self.trees.tier(),
            cover_instances: cover.instances,
            cover_triangles: cover.triangles,
            cover_vram_bytes: cover.bytes,
            scatter_instances: scatter.instances,
            scatter_triangles: scatter.triangles,
            scatter_vram_bytes: scatter.bytes,
            water_chunks: self.cpu.values().filter(|c| !c.water.is_empty()).count(),
            water_triangles: self.water_triangles_drawn,
            hydro_patches: u64::from(self.water.patches()),
            dynamic_boxes: self.dynamic.total(),
            dynamic_drawn: self.dynamic.drawn(),
            bodies: self.bodies.total(),
            bodies_drawn: self.bodies.drawn(),
            body_meshes: self.bodies.cached_meshes(),
            micro_devices: self.micro.total(),
            micro_drawn: self.micro.drawn(),
            physical_props: self.props.counts().0,
            physical_intact: self.props.counts().1,
            fauna_animals: fauna.total,
            fauna_drawn: fauna.drawn,
            ambient_particles: self.ambient_gpu.len(),
            precip_particles: self.precip.len() as usize,
            fauna_triangles: fauna.triangles,
            point_lights: self.point_lights_drawn,
        }
    }

    /// Sets the internal render resolution (scene passes draw at this size, the resolve pass
    /// upscales it to the output size). Re-creates the render targets when it changed.
    pub fn resize(&mut self, device: &wgpu::Device, internal_size: (u32, u32)) {
        let size = (internal_size.0.max(1), internal_size.1.max(1));
        if size != self.targets.size {
            self.rebuild_targets(device, size, self.targets.output);
        }
    }

    /// Sets the size of the surface (re-creates the output-sized history when it changed).
    pub fn set_output_size(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        let size = (size.0.max(1), size.1.max(1));
        if size != self.targets.output {
            self.rebuild_targets(device, self.targets.size, size);
        }
    }

    /// Output size in pixels.
    pub fn output_dimensions(&self) -> (u32, u32) {
        self.targets.output
    }

    /// Internal (scene) resolution in pixels.
    pub fn internal_dimensions(&self) -> (u32, u32) {
        self.targets.size
    }

    /// Centre of the streaming window: nearer chunks are meshed first.
    pub fn set_window_centre(&mut self, centre: ChunkPos) {
        self.centre = centre;
    }

    /// The generator surface the finest far ring follows (cliff terraces and ledges, see
    /// [`crate::far_relief`]). Takes effect with the next [`Self::set_far_terrain`].
    pub fn set_far_surface_sampler(&mut self, sampler: Option<Arc<dyn SurfaceSampler>>) {
        self.far_sampler = sampler;
    }

    /// Keeps the plan height field and builds the far terrain and water clipmap from it around
    /// the camera. The clipmap is rebuilt as the camera moves.
    pub fn set_far_terrain(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &FarTerrainData,
    ) -> Result<(), SmoothError> {
        let (w, h) = data.cells;
        if w < 2 || h < 2 || data.height_m.len() != w * h || data.surface_material.len() != w * h {
            return Err(SmoothError::InvalidFarTerrain(
                "the height field needs at least 2 x 2 cells and matching maps".to_owned(),
            ));
        }
        let data = Arc::new(data.clone());
        // A new thread for new data: a build of the old data still in flight is never seen.
        self.far_worker = None;
        self.far_requested = None;
        self.far_incoming = None;
        self.far_worker = FarWorker::spawn()
            .map_err(|e| tracing::warn!("far clipmap thread did not start, building in place: {e}"))
            .ok();
        self.far_data = Some(Arc::clone(&data));
        // The first clipmap is built in place: it is there from the first frame on.
        let cam = self.lod_camera();
        let job = FarJob {
            centre_m: clipmap_centre(cam.x, cam.z),
            data,
            surface: self.far_sampler.clone(),
        };
        self.begin_far_upload(job.build(), (cam.x, cam.z));
        self.upload_far(device, queue, None);
        Ok(())
    }

    /// Keeps the far clipmap following the camera: takes a finished build from the worker,
    /// uploads part of it (swapping it in when complete) and requests the next one ahead of the
    /// camera. Without a worker the clipmap is rebuilt in place.
    fn update_far(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, cam: DVec3) {
        let Some(data) = self.far_data.clone() else {
            return;
        };
        if self.far_incoming.is_none()
            && let Some(worker) = &self.far_worker
        {
            match worker.try_recv() {
                FarPoll::Ready(map) => {
                    let at = self.far_requested.take().unwrap_or((cam.x, cam.z));
                    self.begin_far_upload(map, at);
                }
                FarPoll::Pending => {}
                FarPoll::Gone => {
                    tracing::warn!("far clipmap thread is gone, building in place");
                    self.far_worker = None;
                    self.far_requested = None;
                }
            }
        }
        if self.far_incoming.is_some() {
            self.upload_far(device, queue, Some(FAR_UPLOAD_BYTES_PER_FRAME));
        }
        if self.far_requested.is_some() || self.far_incoming.is_some() {
            return;
        }
        let Some(at) = self.next_far_position(cam) else {
            return;
        };
        let centre_m = clipmap_centre(at.0, at.1);
        if self.far_centre == Some(centre_m) {
            // The snapped centre did not move: the drawn clipmap is the one that would be built.
            self.far_built_at = Some(at);
            return;
        }
        let job = FarJob {
            centre_m,
            data,
            surface: self.far_sampler.clone(),
        };
        match &self.far_worker {
            Some(worker) => {
                worker.request(job);
                self.far_requested = Some(at);
            }
            None => {
                self.begin_far_upload(job.build(), at);
                self.upload_far(device, queue, None);
            }
        }
    }

    /// Where the next clipmap should be built for, once the camera is far enough from where the
    /// drawn one was: one rebuild distance past the build point in the direction of travel (with
    /// a worker, requested early), or the camera itself after a jump.
    fn next_far_position(&self, cam: DVec3) -> Option<(f64, f64)> {
        let Some(built) = self.far_built_at else {
            return Some((cam.x, cam.z));
        };
        let r = f64::from(REBUILD_DISTANCE_M);
        let (dx, dz) = (cam.x - built.0, cam.z - built.1);
        let d = (dx * dx + dz * dz).sqrt();
        let start = if self.far_worker.is_some() {
            FAR_PREFETCH_SHARE * r
        } else {
            r
        };
        if d <= start {
            return None;
        }
        if d > r {
            return Some((cam.x, cam.z));
        }
        Some((built.0 + dx / d * r, built.1 + dz / d * r))
    }

    fn begin_far_upload(&mut self, map: FarClipmap, at: (f64, f64)) {
        self.far_incoming = Some(FarIncoming {
            tiles: Vec::with_capacity(map.tiles.len()),
            map,
            at,
            surface_done: false,
            frames: 0,
        });
    }

    /// Uploads the incoming clipmap (at least one step, then up to `budget` bytes; all of it for
    /// `None`) and swaps it in when it is complete.
    fn upload_far(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, budget: Option<u64>) {
        let Some(mut inc) = self.far_incoming.take() else {
            return;
        };
        inc.frames += 1;
        let next_set = (self.far_set as usize + 1) % SURFACE_SETS;
        let mut used = 0u64;
        loop {
            if budget.is_some_and(|b| used >= b) {
                break;
            }
            if !inc.surface_done {
                used += self.far_surface.upload(queue, &inc.map.surface, next_set);
                let heights = seam_field::far_grid_words(&inc.map.heights);
                queue.write_buffer(
                    &self.seam_buffer,
                    (seam_field::far_grid_offset(next_set) * 4) as u64,
                    bytemuck::cast_slice(&heights),
                );
                used += (heights.len() * 4) as u64;
                inc.surface_done = true;
            } else if let Some(t) = inc.map.tiles.get(inc.tiles.len()) {
                let (tile, bytes) = Self::upload_far_tile(device, t);
                inc.tiles.push(tile);
                used += bytes;
            } else {
                break;
            }
        }
        if !inc.surface_done || inc.tiles.len() < inc.map.tiles.len() {
            self.far_incoming = Some(inc);
            return;
        }
        // Complete: tiles, surface set and the rebuild point switch together.
        self.far_triangles = inc.map.terrain_triangles() as u64;
        self.far_water_triangles = inc.map.water_triangles() as u64;
        self.far_tiles = inc.tiles;
        self.far_set = next_set as u32;
        self.far_built_at = Some(inc.at);
        self.far_centre = Some(inc.map.centre_m);
        self.far_changed = true;
        tracing::debug!(
            centre_m = ?inc.map.centre_m,
            upload_frames = inc.frames,
            "far clipmap swapped in"
        );
    }

    /// Uploads one clipmap tile; returns it with the bytes written.
    fn upload_far_tile(device: &wgpu::Device, t: &FarTile) -> (FarTileGpu, u64) {
        let (vertex, index) = Self::upload_mesh(device, &t.terrain, "smooth far");
        let terrain = GpuBuf {
            vertex,
            index,
            index_count: t.terrain.indices.len() as u32,
            bytes: Self::mesh_bytes(&t.terrain),
        };
        let water = (!t.water.is_empty()).then(|| {
            let (vertex, index) = Self::upload_water(device, &t.water, "smooth far water");
            GpuBuf {
                vertex,
                index,
                index_count: t.water.indices.len() as u32,
                bytes: Self::water_mesh_bytes(&t.water),
            }
        });
        let horizon = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smooth far horizon"),
            size: (t.horizon.len() * 8) as u64,
            usage: wgpu::BufferUsages::VERTEX,
            mapped_at_creation: true,
        });
        horizon
            .slice(..)
            .get_mapped_range_mut()
            .copy_from_slice(bytemuck::cast_slice(&t.horizon));
        horizon.unmap();
        let bytes = terrain.bytes + water.as_ref().map_or(0, |w| w.bytes) + horizon.size();
        let tile = FarTileGpu {
            terrain,
            horizon,
            water,
            min: t.min,
            max: t.max,
        };
        (tile, bytes)
    }

    fn mesh_bytes(mesh: &ChunkMesh) -> u64 {
        (mesh.vertices.len() * size_of::<Vertex>() + mesh.indices.len() * 4) as u64
    }

    fn water_mesh_bytes(mesh: &WaterMesh) -> u64 {
        (mesh.vertices.len() * size_of::<crate::mesher::WaterVertex>() + mesh.indices.len() * 4)
            as u64
    }

    fn upload_water(
        device: &wgpu::Device,
        mesh: &WaterMesh,
        label: &str,
    ) -> (wgpu::Buffer, wgpu::Buffer) {
        Self::upload_bytes(
            device,
            bytemuck::cast_slice(&mesh.vertices),
            bytemuck::cast_slice(&mesh.indices),
            label,
        )
    }

    fn upload_mesh(
        device: &wgpu::Device,
        mesh: &ChunkMesh,
        label: &str,
    ) -> (wgpu::Buffer, wgpu::Buffer) {
        Self::upload_bytes(
            device,
            bytemuck::cast_slice(&mesh.vertices),
            bytemuck::cast_slice(&mesh.indices),
            label,
        )
    }

    fn upload_bytes(
        device: &wgpu::Device,
        vertices: &[u8],
        indices: &[u8],
        label: &str,
    ) -> (wgpu::Buffer, wgpu::Buffer) {
        let make = |bytes: &[u8], usage| {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.len() as u64,
                usage,
                mapped_at_creation: true,
            });
            buffer
                .slice(..)
                .get_mapped_range_mut()
                .copy_from_slice(bytes);
            buffer.unmap();
            buffer
        };
        (
            make(vertices, wgpu::BufferUsages::VERTEX),
            make(indices, wgpu::BufferUsages::INDEX),
        )
    }

    // ---- meshing ----

    /// Collects what the world changed and meshes it all (nearest first).
    pub fn sync_world(&mut self, queue: &wgpu::Queue, world: &mut VoxelWorld) -> SyncStats {
        self.sync(queue, world, None)
    }

    /// Like [`SmoothRenderer::sync_world`] but stops after about `budget`; the rest stays queued.
    pub fn sync_world_budgeted(
        &mut self,
        queue: &wgpu::Queue,
        world: &mut VoxelWorld,
        budget: Duration,
    ) -> SyncStats {
        self.sync(queue, world, Some(budget))
    }

    fn sync(
        &mut self,
        queue: &wgpu::Queue,
        world: &mut VoxelWorld,
        budget: Option<Duration>,
    ) -> SyncStats {
        let started = Instant::now();
        self.profile.start_sync();
        let mut stats = SyncStats::default();
        let (absorb_started, mirror_ms) = (Instant::now(), self.profile.ms[0]);
        self.absorb_world_changes(world);
        // The mirror copies are counted on their own.
        self.profile.ms[1] -= self.profile.ms[0] - mirror_ms;
        self.profile.add(1, absorb_started);
        self.pump(started, budget, &mut stats);
        if budget.is_none_or(|b| started.elapsed() < b) {
            let t = Instant::now();
            self.refresh_scatter(world);
            self.profile.add(6, t);
        }
        self.finish_sync(queue, started, budget);
        stats
    }

    /// Advances the meshing on a frame without the world (a simulation tick holds it): takes the
    /// finished jobs, sends queued chunks to the workers (they read the renderer's copy of the
    /// chunks) and rebuilds region buffers, within about `budget`. Changes of the world wait for
    /// the next [`SmoothRenderer::sync_world_budgeted`].
    pub fn pump_meshing(&mut self, queue: &wgpu::Queue, budget: Duration) -> SyncStats {
        let started = Instant::now();
        self.profile.start_sync();
        let mut stats = SyncStats::default();
        self.pump(started, Some(budget), &mut stats);
        self.finish_sync(queue, started, Some(budget));
        stats
    }

    /// Copies what the world changed into the mirror and queues the chunks to mesh.
    fn absorb_world_changes(&mut self, world: &mut VoxelWorld) {
        let deltas = world.take_dirty_chunks(usize::MAX);
        if deltas.is_empty() {
            return;
        }
        let world: &VoxelWorld = world;
        let t = Instant::now();
        for delta in &deltas {
            self.mirror.set(delta.pos, world.slot(delta.pos));
            self.precip.roof_mut().invalidate(delta.pos);
        }
        self.profile.add(0, t);
        for delta in &deltas {
            self.mark_dirty(world, delta);
        }
        let changed: Vec<ChunkPos> = deltas.iter().map(|d| d.pos).collect();
        for pos in self.props.on_changed(&changed, world, &self.body_table) {
            if self.known.contains_key(&pos) {
                self.dirty.insert(pos, DIRTY_DATA);
            }
        }
        self.sync_prop_proxies();
    }

    /// The meshing part of a sync: one queue of new/edited chunks and camera-driven LOD changes,
    /// in priority order (the ground under the player's feet, then what the camera looks at, see
    /// [`crate::dirty_queue`]). Re-bucketing it after the camera moved or turned and the LOD scan
    /// are sliced so neither costs one frame O(backlog). With a budget, finished jobs are taken
    /// and new ones sent to the workers until [`MESH_BUDGET_SHARE`] of it is spent; without one,
    /// everything queued is meshed before returning.
    fn pump(&mut self, started: Instant, budget: Option<Duration>, stats: &mut SyncStats) {
        let queue_started = Instant::now();
        let over = |share: u32| budget.is_some_and(|b| started.elapsed() >= b / share);
        let cam = self.lod_camera();
        self.dirty.set_camera(cam, self.last_camera_forward);
        while self.dirty.rebucketing() && !over(REBUCKET_BUDGET_SHARE) {
            self.dirty.rebucket_some(REBUCKET_SLICE);
        }
        if !over(1) {
            self.scan_lod(cam, budget.is_some());
        }
        self.profile.outstanding += self.outstanding as u64;
        let t = self.profile.add(2, queue_started);
        match budget {
            Some(b) => {
                let until = started + b.mul_f32(MESH_BUDGET_SHARE);
                self.take_results(Some(until), stats);
                let t = self.profile.add(3, t);
                self.submit_jobs(cam, Some(until), stats);
                self.profile.add(4, t);
            }
            None => self.mesh_everything(cam, stats),
        }
    }

    /// Rebuilds the dirty region buffers in the rest of the budget and closes the sync.
    fn finish_sync(&mut self, queue: &wgpu::Queue, started: Instant, budget: Option<Duration>) {
        let flush_started = Instant::now();
        let regions = self.dirty_regions.len();
        self.flush_regions(budget.map(|b| started + b));
        self.flush_mask(queue);
        self.profile.regions += (regions - self.dirty_regions.len()) as u64;
        self.profile.add(5, flush_started);
        let flush_ms = flush_started.elapsed().as_secs_f32() * 1000.0;
        self.flush_ms = 0.8 * self.flush_ms + 0.2 * flush_ms;
        self.last_sync = started.elapsed();
        if let Some(budget) = budget {
            let backlog = self.dirty.len() + self.in_flight.len();
            self.profile
                .end_sync(self.last_sync, budget, backlog, self.dirty_regions.len());
        }
    }

    /// Unbudgeted: meshes every queued chunk and waits for every job in flight.
    fn mesh_everything(&mut self, cam: DVec3, stats: &mut SyncStats) {
        loop {
            self.take_results(None, stats);
            self.submit_jobs(cam, None, stats);
            if self.outstanding == 0 {
                if self.dirty.is_empty() {
                    return;
                }
                continue;
            }
            match self.mesh_worker.as_ref().and_then(MeshWorker::recv) {
                Some(r) => {
                    self.outstanding -= 1;
                    self.apply_result(r, stats);
                }
                None => self.lose_workers(),
            }
        }
    }

    /// The meshing threads are gone (they cannot panic, so this is the last resort): mesh in
    /// place from now on and queue again what was in flight.
    fn lose_workers(&mut self) {
        tracing::error!("the meshing threads are gone; meshing on the main thread");
        self.mesh_worker = None;
        self.outstanding = 0;
        for pos in std::mem::take(&mut self.in_flight).into_keys() {
            self.dirty.insert(pos, DIRTY_DATA);
        }
    }

    /// Applies the finished jobs that are waiting, until `until`.
    fn take_results(&mut self, until: Option<Instant>, stats: &mut SyncStats) {
        let (mut ms, mut n) = (0.0, 0u32);
        while let Some(r) = self.mesh_worker.as_ref().and_then(MeshWorker::try_recv) {
            self.outstanding -= 1;
            self.profile.taken += 1;
            ms += r.output.mesh_ms;
            n += 1;
            self.apply_result(r, stats);
            if until.is_some_and(|u| Instant::now() >= u) {
                break;
            }
        }
        if n > 0 {
            self.last_batch_ms = ms / n as f32;
        }
    }

    /// Jobs in flight that keep the workers busy for about [`WORK_AHEAD_MS`] (frames without the
    /// world or a long frame must not starve them).
    fn max_in_flight(&self) -> usize {
        let threads = self.mesh_worker.as_ref().map_or(1, MeshWorker::threads);
        let per_thread = (WORK_AHEAD_MS / self.job_wall_ms.max(0.05)) as usize;
        (threads * per_thread).clamp(threads * MIN_JOBS_PER_THREAD, MAX_IN_FLIGHT)
    }

    /// The shared inputs of the jobs (rebuilt after the table, mesher or trees changed).
    fn mesh_context(&mut self) -> Arc<MeshContext> {
        Arc::clone(self.mesh_ctx.get_or_insert_with(|| {
            Arc::new(MeshContext {
                table: Arc::clone(&self.table),
                kind: self.mesher,
                rules: Arc::clone(&self.scatter_rules),
                canopy: Arc::clone(&self.scatter_canopy),
            })
        }))
    }

    /// Pops queued chunks in priority order and sends them to the workers until enough work is in
    /// flight or `until` passed. A chunk that surely meshes to nothing is recorded empty on the
    /// spot; a chunk without any mesh near the camera is meshed coarse first while the backlog is
    /// long ([`COARSE_FIRST_BACKLOG`]), its full level of detail queued behind it.
    fn submit_jobs(&mut self, cam: DVec3, until: Option<Instant>, stats: &mut SyncStats) {
        let cap = self.max_in_flight();
        let view = self.mirror.view();
        let ctx = self.mesh_context();
        let mut popped = 0usize;
        while self.outstanding < cap {
            if popped.is_multiple_of(DEADLINE_CHECK_POPS)
                && until.is_some_and(|u| Instant::now() >= u)
            {
                break;
            }
            let Some((pos, flags)) = self.dirty.pop_nearest() else {
                break;
            };
            popped += 1;
            if self.mirror.slot(pos).is_none() {
                stats.chunks_examined += 1;
                self.forget_chunk(pos);
                continue;
            }
            // A coarse stand-in does not hold its level against the hysteresis.
            let stand_in = self.coarse.contains(&pos);
            let current = self.known.get(&pos).copied().filter(|_| !stand_in);
            let lod = target_lod(chunk_distance_m(pos, cam) as f32, current);
            // A LOD-only entry whose level no longer changes (the camera came back) is done.
            if flags & DIRTY_DATA == 0 && !stand_in && current.is_none_or(|c| c == lod) {
                continue;
            }
            let mask = self.props.mask_for(pos);
            if mask.is_none() && surely_empty(&self.mirror, &self.table, pos, lod) {
                stats.chunks_examined += 1;
                self.skipped_uniform += 1;
                self.profile.skipped += 1;
                self.in_flight.remove(&pos);
                self.apply_mesh(pos, lod, MeshOutput::default());
                continue;
            }
            let backlog = self.dirty.len() + self.in_flight.len();
            let coarse = until.is_some()
                && !self.known.contains_key(&pos)
                && lod < COARSE_LOD
                && backlog > COARSE_FIRST_BACKLOG;
            let job_lod = if coarse { COARSE_LOD } else { lod };
            let generation = self.next_generation;
            self.next_generation += 1;
            self.in_flight.insert(pos, generation);
            let job = MeshJob {
                pos,
                generation,
                lod: job_lod,
                cover: !coarse && job_lod <= 1,
                scatter: !coarse && job_lod <= SCATTER_MAX_LOD,
                coarse,
                mask,
                view: Arc::clone(&view),
                ctx: Arc::clone(&ctx),
            };
            match &self.mesh_worker {
                Some(worker) => {
                    worker.submit(job);
                    self.outstanding += 1;
                    self.profile.submitted += 1;
                }
                None => self.apply_result(job.into_result(), stats),
            }
        }
    }

    /// Stores a finished job unless it was superseded by a newer job of its chunk or the chunk
    /// was forgotten since. A coarse stand-in queues the chunk's full level of detail.
    fn apply_result(&mut self, r: MeshResult, stats: &mut SyncStats) {
        if self.in_flight.get(&r.pos) != Some(&r.generation) {
            return;
        }
        self.in_flight.remove(&r.pos);
        stats.chunks_examined += 1;
        self.jobs += 1;
        self.job_ms_sum += f64::from(r.output.mesh_ms);
        self.job_wall_ms = 0.9 * self.job_wall_ms + 0.1 * r.output.wall_ms;
        let (pos, coarse) = (r.pos, r.coarse);
        self.apply_mesh(pos, r.lod, r.output);
        if coarse {
            self.coarse.insert(pos);
            self.dirty.insert(pos, DIRTY_LOD);
        }
    }

    /// Replaces a chunk's meshes, ground cover and scatter.
    fn apply_mesh(&mut self, pos: ChunkPos, lod: u8, out: MeshOutput) {
        self.coarse.remove(&pos);
        self.cover.set_chunk(pos, out.cover);
        self.scatter.set_chunk(pos, out.scatter);
        self.scatter_stale.remove(&pos);
        self.known.insert(pos, lod);
        self.store_chunk(pos, out.terrain, out.water, lod);
    }

    /// Advances the level-of-detail scan: when the camera entered another chunk column, every
    /// meshed chunk is checked once, `1 / LOD_SCAN_FRAMES` of them per sync in chunk order (all at
    /// once when `sliced` is false), and those whose level changed are queued.
    fn scan_lod(&mut self, cam: DVec3, sliced: bool) {
        let chunk_m = f64::from(CHUNK_SIZE as f32 * VOXEL_SIZE_M);
        let cell = (
            (cam.x / chunk_m).floor() as i64,
            (cam.z / chunk_m).floor() as i64,
        );
        let scan = &mut self.lod_scan;
        if scan.cell != Some(cell) {
            scan.cell = Some(cell);
            scan.again = true;
        }
        if scan.cursor.is_none() && std::mem::take(&mut scan.again) {
            scan.cursor = self.known.keys().next().copied();
            scan.slice = if sliced {
                self.known.len().div_ceil(LOD_SCAN_FRAMES).max(1)
            } else {
                usize::MAX
            };
        }
        let Some(from) = scan.cursor else {
            return;
        };
        let mut next = None;
        for (checked, (&pos, &lod)) in self.known.range(from..).enumerate() {
            if checked == scan.slice {
                next = Some(pos);
                break;
            }
            if target_lod(chunk_distance_m(pos, cam) as f32, Some(lod)) != lod {
                self.dirty.insert(pos, DIRTY_LOD);
            }
        }
        scan.cursor = next;
    }

    /// Queues every loaded chunk for re-meshing.
    fn requeue_known(&mut self) {
        for &pos in self.known.keys() {
            self.dirty.insert(pos, DIRTY_DATA);
        }
    }

    /// Forgets a chunk that left the world or holds no surface: frees its meshes and ground
    /// cover and takes it out of the queue.
    fn forget_chunk(&mut self, pos: ChunkPos) {
        self.dirty.remove(pos);
        self.in_flight.remove(&pos);
        self.coarse.remove(&pos);
        self.scatter_stale.remove(&pos);
        if self.known.remove(&pos).is_some() {
            self.cover.set_chunk(pos, Vec::new());
            self.scatter.set_chunk(pos, Vec::new());
        }
        self.drop_chunk(pos);
    }

    /// Camera the level of detail is chosen for: the last rendered one, else the window centre.
    fn lod_camera(&self) -> DVec3 {
        self.last_camera_pos.unwrap_or_else(|| {
            let chunk_m = f64::from(CHUNK_SIZE as f32 * VOXEL_SIZE_M);
            (self.centre.0.as_dvec3() + DVec3::new(0.5, 0.5, 0.5)) * chunk_m
        })
    }

    /// Class of a chunk stored as one value: 0 gas, 1 solid, 2 liquid (`None` for mixed chunks).
    /// A surface (terrain or water) can only lie between chunks of different classes.
    fn uniform_class(&self, slot: &ChunkSlot) -> Option<u8> {
        match slot {
            ChunkSlot::Uniform(v) => {
                let e = self.table.entry(v.material().index());
                Some(if self.table.is_solid(*v) {
                    1
                } else if e.liquid {
                    2
                } else {
                    0
                })
            }
            ChunkSlot::Mixed(_) => None,
        }
    }

    /// Whether `pos` and `other` are both single-value chunks of the same solidity (no surface
    /// can lie between them).
    fn same_uniform(&self, world: &VoxelWorld, pos: ChunkPos, other: ChunkPos) -> bool {
        match (world.slot(pos), world.slot(other)) {
            (Some(a), Some(b)) => {
                self.uniform_class(a).is_some() && self.uniform_class(a) == self.uniform_class(b)
            }
            _ => false,
        }
    }

    /// A single-value chunk none of whose neighbours differs: it has no surface to mesh.
    fn is_trivial(&self, world: &VoxelWorld, pos: ChunkPos) -> bool {
        let Some(slot) = world.slot(pos) else {
            return false;
        };
        let Some(solid) = self.uniform_class(slot) else {
            return false;
        };
        (-1..=1).all(|dz| {
            (-1..=1).all(|dy| {
                (-1..=1).all(|dx| {
                    let n = ChunkPos(pos.0 + IVec3::new(dx, dy, dz));
                    world
                        .slot(n)
                        .is_none_or(|ns| self.uniform_class(ns) == Some(solid))
                })
            })
        })
    }

    /// Queues the chunk of a delta and the neighbours whose halo it changes. Chunks that cannot
    /// hold a surface (deep rock, open sky) are not queued.
    fn mark_dirty(&mut self, world: &VoxelWorld, delta: &ChunkDelta) {
        // An unloaded chunk (streamed out) is freed now: queued, it would sit at the far end of
        // the nearest-first queue forever and its meshes would leak.
        // Its neighbours keep the meshes they have (built with its halo): they are at the edge
        // of the loaded area and leave next.
        if world.slot(delta.pos).is_none() {
            self.forget_chunk(delta.pos);
            return;
        }
        if self.is_trivial(world, delta.pos) {
            self.forget_chunk(delta.pos);
        } else {
            self.dirty.insert(delta.pos, DIRTY_DATA);
        }
        let mut dirs = [[false; 3]; 3];
        for axis in &mut dirs {
            axis[1] = true;
        }
        if delta.structural {
            dirs = [[true; 3]; 3];
        } else {
            for i in 0..64u32 {
                if delta.bricks >> i & 1 == 0 {
                    continue;
                }
                let local = [i % 4, (i / 4) % 4, i / 16];
                for (axis, &l) in local.iter().enumerate() {
                    dirs[axis][0] |= l == 0;
                    dirs[axis][2] |= l == 3;
                }
            }
        }
        for dz in 0..3 {
            for dy in 0..3 {
                for dx in 0..3 {
                    if !(dirs[0][dx] && dirs[1][dy] && dirs[2][dz]) || (dx, dy, dz) == (1, 1, 1) {
                        continue;
                    }
                    let p = ChunkPos(
                        delta.pos.0 + IVec3::new(dx as i32 - 1, dy as i32 - 1, dz as i32 - 1),
                    );
                    if world.slot(p).is_some()
                        && !self.same_uniform(world, delta.pos, p)
                        && (self.known.contains_key(&p) || !self.is_trivial(world, p))
                    {
                        self.dirty.insert(p, DIRTY_DATA);
                    }
                }
            }
        }
    }

    fn column_index(&self, pos: ChunkPos) -> Option<usize> {
        let (x, z) = (pos.0.x, pos.0.z);
        (x >= 0 && z >= 0 && (x as u32) < self.mask_cols.0 && (z as u32) < self.mask_cols.1)
            .then(|| z as usize * self.mask_cols.0 as usize + x as usize)
    }

    fn bump_column(&mut self, pos: ChunkPos, add: bool) {
        let Some(c) = self.column_index(pos) else {
            return;
        };
        let count = &mut self.column_counts[c];
        *count = if add {
            count.saturating_add(1)
        } else {
            count.saturating_sub(1)
        };
        let (word, bit) = (c / 32, c % 32);
        let was = self.mask_words[word];
        if *count > 0 {
            self.mask_words[word] |= 1 << bit;
        } else {
            self.mask_words[word] &= !(1 << bit);
        }
        self.mask_dirty |= was != self.mask_words[word];
    }

    fn flush_mask(&mut self, queue: &wgpu::Queue) {
        if std::mem::take(&mut self.mask_dirty) {
            queue.write_buffer(&self.mask_buffer, 0, bytemuck::cast_slice(&self.mask_words));
            self.seam_dirty = true;
        }
        self.flush_seam(queue);
    }

    /// Whether chunk column `(x, z)` holds loaded chunks.
    fn column_loaded(&self, x: i32, z: i32) -> bool {
        self.column_index(ChunkPos::new(x, 0, z))
            .is_some_and(|c| self.mask_words[c / 32] & (1 << (c % 32)) != 0)
    }

    /// Rebuilds and uploads the seam distance field around the streaming centre when the loaded
    /// columns changed (or the centre moved a quarter of the window).
    fn flush_seam(&mut self, queue: &wgpu::Queue) {
        let centre = (self.centre.0.x, self.centre.0.z);
        let recentre = self.seam_field.as_ref().is_none_or(|f| {
            let half = (seam_field::FIELD_COLS / 2) as i32;
            let (cx, cz) = (f.origin.0 + half, f.origin.1 + half);
            (centre.0 - cx).abs().max((centre.1 - cz).abs()) > half / 2
        });
        if !std::mem::take(&mut self.seam_dirty) && !recentre {
            return;
        }
        let field = SeamField::build(centre, |x, z| self.column_loaded(x, z));
        queue.write_buffer(
            &self.seam_buffer,
            (seam_field::field_offset(SURFACE_SETS) * 4) as u64,
            bytemuck::cast_slice(&field.words()),
        );
        self.seam_field = Some(field);
    }

    /// Instance flag of a chunk region: `-1` where part of it lies within the morph band of the
    /// edge of the loaded area (`vs_main` then morphs its vertices towards the far terrain),
    /// `0` inside.
    fn region_seam_flag(&self, rp: RegionPos) -> f32 {
        let Some(field) = &self.seam_field else {
            return 0.0;
        };
        let near = field.min_over(rp.0 * REGION_CHUNKS, rp.2 * REGION_CHUNKS, REGION_CHUNKS)
            < SEAM_MORPH_BAND_M + CHUNK_SIZE as f32 * VOXEL_SIZE_M;
        if near { -1.0 } else { 0.0 }
    }

    /// Frees the terrain and water meshes of a chunk.
    fn drop_chunk(&mut self, pos: ChunkPos) {
        if let Some(old) = self.cpu.remove(&pos) {
            self.forget_stats(&old);
            self.dirty_regions.insert(region_of(pos));
            if !old.terrain.is_empty() {
                self.shadow_dirty_regions
                    .insert(region_of(pos), ShadowChange::Structural);
                self.bump_column(pos, false);
            }
            if !old.water.is_empty() {
                self.bump_column(pos, false);
            }
        }
    }

    /// Takes a chunk's meshes out of the statistics.
    fn forget_stats(&mut self, old: &CpuChunk) {
        if !old.terrain.is_empty() {
            self.terrain_chunks -= 1;
            self.triangles -= old.terrain.triangle_count() as u64;
            self.lod_counts[usize::from(old.lod)] -= 1;
        }
    }

    /// Drops every chunk mesh (terrain and water).
    fn drop_all_meshes(&mut self) {
        // Jobs in flight were made with the old settings: their results are dropped.
        self.in_flight.clear();
        self.coarse.clear();
        self.cover.clear();
        self.scatter.clear();
        let positions: Vec<ChunkPos> = self.cpu.keys().copied().collect();
        for pos in positions {
            self.drop_chunk(pos);
        }
    }

    /// Replaces the meshes of a chunk (empty meshes are not kept) and marks its region dirty.
    fn store_chunk(&mut self, pos: ChunkPos, terrain: ChunkMesh, water: WaterMesh, lod: u8) {
        // A re-mesh that reproduced the stored meshes changes nothing: no region re-merge, no
        // re-upload (the simulation re-meshes settled chunks all the time).
        if self
            .cpu
            .get(&pos)
            .is_some_and(|old| old.lod == lod && old.terrain == terrain && old.water == water)
        {
            return;
        }
        let region = region_of(pos);
        let previous = self.shadow_dirty_regions.get(&region).copied();
        let old_terrain_empty = self.cpu.get(&pos).is_none_or(|old| old.terrain.is_empty());
        let change = if old_terrain_empty && terrain.is_empty() {
            None
        } else if old_terrain_empty != terrain.is_empty() {
            Some(ShadowChange::Structural)
        } else if self
            .cpu
            .get(&pos)
            .is_some_and(|old| same_terrain_geometry(&old.terrain, &terrain))
        {
            None
        } else {
            Some(ShadowChange::Edit)
        };
        self.drop_chunk(pos);
        // `drop_chunk` flags a vanished chunk as structural; this call knows better.
        match previous {
            Some(p) => self.shadow_dirty_regions.insert(region, p),
            None => self.shadow_dirty_regions.remove(&region),
        };
        if let Some(c) = change {
            let e = self.shadow_dirty_regions.entry(region).or_insert(c);
            *e = (*e).max(c);
        }
        if terrain.is_empty() && water.is_empty() {
            return;
        }
        if !terrain.is_empty() {
            self.terrain_chunks += 1;
            self.triangles += terrain.triangle_count() as u64;
            self.lod_counts[usize::from(lod)] += 1;
            self.bump_column(pos, true);
        }
        if !water.is_empty() {
            self.bump_column(pos, true);
        }
        self.cpu.insert(
            pos,
            CpuChunk {
                terrain,
                water,
                lod,
            },
        );
        self.dirty_regions.insert(region_of(pos));
    }

    /// Re-merges the meshes of the dirty regions into one terrain and one water buffer each
    /// (chunk vertices translated into region-local metres), dropping regions that became empty.
    /// With a `deadline`, the regions go in priority order (near the camera, then what it looks
    /// at; [`priority_m`]) and the rest wait for the next sync once it passed (at least one region
    /// is rebuilt per call), so a burst of finished chunks never stalls a frame; without one,
    /// every dirty region is rebuilt.
    fn flush_regions(&mut self, deadline: Option<Instant>) {
        let mut order: Vec<RegionPos> = self.dirty_regions.iter().copied().collect();
        if deadline.is_some() {
            let (cam, forward) = (self.lod_camera(), self.last_camera_forward);
            let half = f64::from(REGION_M) * 0.5;
            let radius = half * 3f64.sqrt();
            let mut keyed: Vec<(f64, RegionPos)> = order
                .iter()
                .map(|&rp| {
                    let centre = region_origin(rp) + DVec3::splat(half);
                    (priority_m(centre, radius, cam, forward), rp)
                })
                .collect();
            keyed.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            order = keyed.into_iter().map(|(_, rp)| rp).collect();
        }
        // Serial on purpose: the mesh workers already hold the other cores, and a parallel merge
        // measured three times slower per region while they were busy.
        for (k, rp) in order.into_iter().enumerate() {
            if k > 0 && deadline.is_some_and(|d| Instant::now() >= d) {
                break;
            }
            let built = Self::build_region(&self.device, &self.cpu, rp);
            self.install_region(rp, built);
        }
        // A shadow change only counts for a region that is rebuilt.
        let dirty = &self.dirty_regions;
        self.shadow_dirty_regions.retain(|rp, _| dirty.contains(rp));
    }

    /// Merges the chunk meshes of a region and uploads them.
    fn build_region(
        device: &wgpu::Device,
        cpu: &BTreeMap<ChunkPos, CpuChunk>,
        rp: RegionPos,
    ) -> BuiltRegion {
        let (terrain, water, terrain_chunks) = merge_region(cpu, rp);
        let terrain = (!terrain.is_empty()).then(|| {
            let (vertex, index) = Self::upload_mesh(device, &terrain, "smooth region");
            GpuBuf {
                vertex,
                index,
                index_count: terrain.indices.len() as u32,
                bytes: Self::mesh_bytes(&terrain),
            }
        });
        let water = (!water.is_empty()).then(|| {
            let (vertex, index) = Self::upload_water(device, &water, "smooth region water");
            GpuBuf {
                vertex,
                index,
                index_count: water.indices.len() as u32,
                bytes: Self::water_mesh_bytes(&water),
            }
        });
        BuiltRegion {
            terrain,
            water,
            terrain_chunks,
        }
    }

    /// Replaces the GPU buffers of a rebuilt region (dropping a region that became empty).
    fn install_region(&mut self, rp: RegionPos, b: BuiltRegion) {
        self.dirty_regions.remove(&rp);
        let origin = region_origin(rp);
        if let Some(change) = self.shadow_dirty_regions.remove(&rp) {
            self.changed_boxes
                .push((origin, origin + DVec3::splat(f64::from(REGION_M)), change));
        }
        let old = self.regions.remove(&rp);
        let slot = old.as_ref().map(|r| r.slot);
        if let Some(old) = &old {
            self.mesh_bytes -= old.terrain.as_ref().map_or(0, |b| b.bytes);
            self.water_bytes -= old.water.as_ref().map_or(0, |b| b.bytes);
        }
        if b.terrain.is_none() && b.water.is_none() {
            if let Some(slot) = slot {
                self.free_slots.push(slot);
            }
            return;
        }
        let slot = slot.unwrap_or_else(|| {
            let s = self.free_slots.pop().unwrap_or_else(|| {
                let s = self.next_slot;
                self.next_slot += 1;
                s
            });
            self.ensure_slot_capacity(s as usize);
            s
        });
        self.mesh_bytes += b.terrain.as_ref().map_or(0, |b| b.bytes);
        self.water_bytes += b.water.as_ref().map_or(0, |b| b.bytes);
        self.regions.insert(
            rp,
            GpuRegion {
                terrain: b.terrain,
                water: b.water,
                slot,
                terrain_chunks: b.terrain_chunks,
            },
        );
    }

    fn ensure_slot_capacity(&mut self, slot: usize) {
        if slot < self.offsets.len() {
            return;
        }
        let capacity = (slot + 1).next_power_of_two();
        self.offsets.resize(capacity, [0.0; 4]);
        self.offsets_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smooth chunk offsets"),
            size: (capacity * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.frame_bind = Self::make_frame_bind(
            &self.device,
            &self.frame_bgl,
            &self.frame_buffer,
            &self.offsets_buffer,
            &self.mask_buffer,
            &self.shadow_array_view,
            &self.shadow_sampler,
            &self.atmos,
            &self.terrain_tex,
            &self.material_buffer,
            &self.far_surface,
            &self.scan,
            &EnvViews {
                cloud_shadow: self.clouds.shadow_view(),
                env: &self.env_buffer,
                hydro: self.hydro_surface.view(),
                seam: &self.seam_buffer,
            },
        );
        self.offsets_bind =
            Self::make_offsets_bind(&self.device, &self.offsets_bgl, &self.offsets_buffer);
    }

    // ---- frame ----

    /// Total GPU memory held in bytes (meshes, shadow maps, targets).
    pub fn gpu_bytes(&self) -> u64 {
        let pixels = u64::from(self.targets.size.0) * u64::from(self.targets.size.1);
        let out_pixels = u64::from(self.targets.output.0) * u64::from(self.targets.output.1);
        let shadow = u64::from(SHADOW_SIZE) * u64::from(SHADOW_SIZE) * 4 * CASCADES as u64;
        self.mesh_bytes
            + self.water_bytes
            + self
                .far_tiles
                .iter()
                .map(|t| t.terrain.bytes + t.water.as_ref().map_or(0, |w| w.bytes))
                .sum::<u64>()
            + self.dynamic.bytes()
            + self.bodies.bytes()
            + self.micro.bytes()
            + self.sculpt.bytes()
            + self.fauna.stats().bytes
            + self.ambient_gpu.bytes()
            + self.trees.stats().bytes
            + self.cover.stats().bytes
            + self.scatter.stats().bytes
            + shadow
            // Depth, depth copy, HDR colour (up to 8 bytes) and velocity at the internal size,
            // two half-float histories at the output size.
            + pixels * u64::from(SAMPLES) * 4
            + pixels * (4 + 8 + 4)
            // Direct and ambient light, octahedral normals and the half-resolution GTAO.
            + pixels * (8 + 8 + 4)
            + pixels / 4
            + out_pixels * 20
    }

    /// Latest completed GPU timings: `shadow_ms` the cascades redrawn that frame, `primary_ms` the
    /// opaque scene, `lighting_ms` water and smoke, `taa_ms` the upscale, tone map and sharpen,
    /// `total_ms` the whole frame.
    pub fn gpu_timings(&self) -> Option<GpuTimings> {
        self.timer.as_ref().and_then(GpuTimer::latest)
    }

    /// Drains GPU timings completed since the last call.
    pub fn drain_gpu_timings(&mut self) -> Vec<GpuTimings> {
        self.timer
            .as_mut()
            .map(GpuTimer::drain_fresh)
            .unwrap_or_default()
    }

    /// Waits for the GPU and drains all outstanding timings.
    pub fn flush_gpu_timings(&mut self, device: &wgpu::Device) -> Vec<GpuTimings> {
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        if let Some(timer) = self.timer.as_mut() {
            timer.after_submit(device);
        }
        self.drain_gpu_timings()
    }

    /// Call after the frame's command buffer was submitted.
    pub fn end_frame(&mut self, device: &wgpu::Device) {
        if let Some(timer) = self.timer.as_mut() {
            timer.after_submit(device);
        }
    }

    fn build_cascades(
        cam: DVec3,
        forward: Vec3,
        tan_y: f32,
        aspect: f32,
        sun: Vec3,
    ) -> [Cascade; CASCADES] {
        let lz = sun.as_dvec3().normalize_or(DVec3::Y);
        let mut lx = DVec3::Y.cross(lz);
        if lx.length_squared() < 1.0e-8 {
            lx = DVec3::X.cross(lz);
        }
        let lx = lx.normalize();
        let ly = lz.cross(lx);
        let q = f64::from(tan_y * tan_y * (1.0 + aspect * aspect));
        let mut starts = [NEAR_M, SPLITS_M[0], SPLITS_M[1]];
        std::array::from_fn(|i| {
            let (n, f) = (f64::from(starts[i]), f64::from(SPLITS_M[i]));
            starts[i] = n as f32;
            // Bounding sphere of the slice: stable under camera rotation, so no shimmering.
            let z = ((q + 1.0) * (f + n) * 0.5).min(f);
            let radius = ((q * f * f + (f - z) * (f - z)).sqrt() * 16.0).ceil() / 16.0;
            let texel = 2.0 * radius / f64::from(SHADOW_SIZE);
            let centre = cam + forward.as_dvec3() * z;
            let (cx, cy, cz) = (lx.dot(centre), ly.dot(centre), lz.dot(centre));
            // Snap the centre to whole texels in light space.
            let (sx, sy) = ((cx / texel).round() * texel, (cy / texel).round() * texel);
            let (ox, oy, oz) = (lx.dot(cam) - sx, ly.dot(cam) - sy, lz.dot(cam) - cz);
            let zmax = radius + f64::from(CASTER_REACH_M);
            let zr = zmax + radius;
            let m = Mat4::from_cols(
                Vec4::new(
                    (lx.x / radius) as f32,
                    (ly.x / radius) as f32,
                    (-lz.x / zr) as f32,
                    0.0,
                ),
                Vec4::new(
                    (lx.y / radius) as f32,
                    (ly.y / radius) as f32,
                    (-lz.y / zr) as f32,
                    0.0,
                ),
                Vec4::new(
                    (lx.z / radius) as f32,
                    (ly.z / radius) as f32,
                    (-lz.z / zr) as f32,
                    0.0,
                ),
                Vec4::new(
                    (ox / radius) as f32,
                    (oy / radius) as f32,
                    ((zmax - oz) / zr) as f32,
                    1.0,
                ),
            );
            Cascade {
                view_proj: m,
                texel_m: texel as f32,
                depth_range_m: zr as f32,
                centre,
            }
        })
    }

    /// Writes the frame uniforms and chooses what every pass draws.
    fn prepare(&mut self, queue: &wgpu::Queue, camera: &CameraView, settings: &RenderSettings) {
        let (w, h) = self.targets.size;
        let aspect = w as f32 / h as f32;
        let forward = camera.forward.normalize_or(Vec3::NEG_Z);
        let anim_time_s = self.water.state().time_s;
        let right = forward.cross(Vec3::Y).normalize_or(Vec3::X);
        let up = right.cross(forward);
        let tan_y = (settings.fov_y_deg.to_radians() * 0.5).tan();
        // The real sun lights the atmosphere; the key light (the sun, or the moon at night) casts
        // the shadows and is "the sun" of every scene shader.
        let true_sun = settings.sun_direction();
        let key = crate::celestial::key_light(true_sun, settings.sun_intensity);
        let sun = key.dir;
        let night = crate::celestial::night_sky(true_sun);
        let moon = crate::celestial::moon_direction(true_sun);
        // Right-handed view looking down -z, then a reverse-Z projection with an infinite far plane.
        let view = Mat4::from_cols(
            Vec4::new(right.x, up.x, -forward.x, 0.0),
            Vec4::new(right.y, up.y, -forward.y, 0.0),
            Vec4::new(right.z, up.z, -forward.z, 0.0),
            Vec4::W,
        );
        let focal = 1.0 / tan_y;
        let proj = Mat4::from_cols(
            Vec4::new(focal / aspect, 0.0, 0.0, 0.0),
            Vec4::new(0.0, focal, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, -1.0),
            Vec4::new(0.0, 0.0, NEAR_M, 0.0),
        );
        let view_proj_unjittered = proj * view;
        // Temporal upscaling: sub-pixel jitter of the projection and the matrix that carries a
        // camera-relative position of this frame into the previous frame's clip space.
        let cam_pos = camera.position_m;
        let reset = match self.temporal.prev {
            Some((prev_cam, _, prev_fwd, _)) => {
                !self.temporal.valid
                    || (cam_pos - prev_cam).length() > RESET_DISTANCE_M
                    || prev_fwd.dot(forward) < RESET_COS_ANGLE
            }
            None => true,
        };
        let taa = settings.taa;
        if reset {
            self.temporal.frame = 0;
        }
        let jitter_px = if taa {
            jitter_px(self.temporal.frame)
        } else {
            [0.0, 0.0]
        };
        let jitter_ndc = [jitter_px[0] * 2.0 / w as f32, jitter_px[1] * 2.0 / h as f32];
        let mut proj_jittered = proj;
        proj_jittered.z_axis.x = -jitter_ndc[0];
        proj_jittered.z_axis.y = -jitter_ndc[1];
        let view_proj = proj_jittered * view;
        // The clouds reproject directions only: the previous frame's unjittered rotation.
        let cloud_prev_view_proj = self
            .temporal
            .prev
            .map_or(view_proj_unjittered, |(_, prev_vp, _, _)| prev_vp);
        let (prev_view_proj, anim_dt_s) = match self.temporal.prev {
            Some((prev_cam, prev_vp, _, prev_time)) => (
                prev_vp * Mat4::from_translation((cam_pos - prev_cam).as_vec3()),
                (anim_time_s - prev_time).clamp(0.0, 0.25),
            ),
            None => (view_proj_unjittered, 0.0),
        };
        let history_weight = settings.taa_history_weight.clamp(0.0, 0.98);
        let resolve = ResolveUniform {
            sizes: [
                self.targets.output.0 as f32,
                self.targets.output.1 as f32,
                w as f32,
                h as f32,
            ],
            // Samples sit at the texel centres minus this offset (screen y points down).
            jitter_hist: [
                jitter_px[0],
                -jitter_px[1],
                if taa { history_weight } else { 0.0 },
                f32::from(u8::from(!reset && taa)),
            ],
            misc: [
                CAS_SHARPNESS,
                f32::from(u8::from(self.format.is_srgb())),
                NEAR_M,
                // The user exposure is relative to the default settings'; the debug views skip
                // the exposure altogether.
                if settings.view_mode == ViewMode::Lit {
                    settings.exposure / exposure::REFERENCE_USER_EXPOSURE
                } else {
                    0.0
                },
            ],
        };
        self.resolve.write(queue, &resolve);
        if settings.taa_fused && !self.targets.fused_storage && self.resolve.fused_supports(None) {
            let device = self.device.clone();
            let (internal, output) = (self.targets.size, self.targets.output);
            self.targets.fused_storage = true;
            self.rebuild_targets(&device, internal, output);
        }
        self.resolve_mode = self.pick_resolve_mode(settings.taa_fused);
        let now = Instant::now();
        let frame_dt_s = self
            .last_frame_at
            .map_or(0.0, |t| now.duration_since(t).as_secs_f32().min(0.25));
        self.last_frame_at = Some(now);
        self.exposure.write(
            queue,
            &ExposureUniform {
                size: [w as f32, h as f32, exposure::NIGHT_KEY, 0.0],
                key: [
                    exposure::KEY,
                    exposure::MIN_EXPOSURE,
                    exposure::MAX_EXPOSURE,
                    exposure::SCENE_REFERRED,
                ],
                adapt: [
                    frame_dt_s,
                    exposure::ADAPT_SPEED,
                    f32::from(u8::from(reset)),
                    exposure::BASE_EXPOSURE,
                ],
            },
        );
        self.temporal.source = self.temporal.latest;
        self.temporal.latest = 1 - self.temporal.source;
        self.temporal.valid = true;
        let frame_index = if taa {
            (self.temporal.frame % 64) as f32
        } else {
            0.0
        };
        self.temporal.frame = self.temporal.frame.wrapping_add(1);
        self.temporal.prev = Some((cam_pos, view_proj_unjittered, forward, anim_time_s));
        let live = Self::build_cascades(camera.position_m, forward, tan_y, aspect, sun);

        let cam = camera.position_m;
        let device = self.device.clone();
        self.update_far(&device, queue, cam);
        // Camera-relative region offsets (the f64 subtraction keeps far-away worlds jitter free).
        self.offsets[0] = [(-cam.x) as f32, (-cam.y) as f32, (-cam.z) as f32, 1.0];
        self.last_camera_pos = Some(cam);
        self.last_camera_forward = Some(camera.forward.normalize_or(Vec3::NEG_Z).as_dvec3());
        let mut rel: Vec<(RegionPos, Vec3)> = Vec::with_capacity(self.regions.len());
        for (rp, region) in &self.regions {
            let o = (region_origin(*rp) - cam).as_vec3();
            self.offsets[region.slot as usize] = [o.x, o.y, o.z, self.region_seam_flag(*rp)];
            rel.push((*rp, o));
        }
        queue.write_buffer(&self.offsets_buffer, 0, bytemuck::cast_slice(&self.offsets));

        let main_frustum = Frustum::from_view_proj(view_proj);
        let live_frustums = live.map(|c| Frustum::from_view_proj(c.view_proj));
        self.trees
            .prepare(&self.device, queue, cam, &main_frustum, &live_frustums);
        self.cover.prepare(&self.device, queue, cam);
        self.scatter.prepare(
            &self.device,
            queue,
            cam,
            view_proj_unjittered,
            &main_frustum,
        );
        self.dynamic.prepare(
            &self.device,
            queue,
            cam,
            &self.table,
            &main_frustum,
            &live_frustums[..dynamic::SHADOW_CASCADES],
        );
        self.bodies.prepare(
            &self.device,
            queue,
            cam,
            &main_frustum,
            &live_frustums[..crate::bodies::SHADOW_CASCADES],
            self.trees.botanical(),
        );
        self.micro.prepare(
            &self.device,
            queue,
            cam,
            &main_frustum,
            &live_frustums[..crate::micro_devices::SHADOW_CASCADES],
        );
        self.sculpt.prepare(&self.device, queue, cam);
        self.fauna.prepare(
            &self.device,
            queue,
            cam,
            &main_frustum,
            &live_frustums[..crate::fauna::gpu::SHADOW_CASCADES],
        );

        // Which cascades to re-render. Cascade 0 is cheap and always drawn; 1 and 2 keep their
        // depth maps while the sun, their slice, what they draw and the terrain inside stay put,
        // and at most one of them is redrawn per frame.
        let content = [0, self.tree_revision, self.tree_revision];
        let changed = std::mem::take(&mut self.changed_boxes);
        let far_changed = std::mem::take(&mut self.far_changed);
        let mut stale = [f32::INFINITY; CASCADES];
        for i in 1..CASCADES {
            let Some(cache) = &self.cascade_cache[i] else {
                continue;
            };
            stale[i] = cascade_cache::staleness(Some(cache), i, live[i].centre, sun, content[i]);
            // A re-meshed region (or, for the last cascade, a rebuilt far clipmap) inside the
            // cached slice makes the map out of date.
            let frustum = Frustum::from_view_proj(cache.view_proj);
            let margin = Vec3::splat(REGION_MARGIN_M);
            let region_change = changed
                .iter()
                .filter(|(lo, hi, _)| {
                    frustum.intersects_aabb(
                        (*lo - cache.cam).as_vec3() - margin,
                        (*hi - cache.cam).as_vec3() + margin,
                    )
                })
                .map(|&(_, _, change)| change)
                .max();
            let far_change = (far_changed && i == CASCADES - 1).then_some(ShadowChange::Structural);
            if let Some(c) = region_change.max(far_change) {
                let f = &mut self.cascade_forced[i];
                *f = Some(f.map_or(c, |old| old.max(c)));
            }
            if let Some(c) = self.cascade_forced[i]
                && cascade_cache::forced_refresh_due(i, self.cascade_age[i], c)
            {
                stale[i] = f32::INFINITY;
            }
        }
        let picked = cascade_cache::pick_staggered(cascade_cache::amortize_last(
            [stale[1], stale[2]],
            self.cascade_age[CASCADES - 1],
        ));
        let mut render_cascade = [true, picked[0], picked[1]];
        for (render, cache) in render_cascade.iter_mut().zip(&self.cascade_cache).skip(1) {
            // Never rendered: nothing to reuse.
            *render |= cache.is_none();
        }
        // Moving boxes and animals share the overlay of cascade 1.
        let plan = cascade_cache::plan_overlay(
            render_cascade[1],
            self.dynamic.shadow_count(1)
                + self.fauna.shadow_count(1)
                + self.bodies.shadow_count(1)
                + self.micro.shadow_count(1),
            (self.dynamic.shadow_signature(1)
                ^ self.fauna.shadow_signature(1).rotate_left(17)
                ^ self.bodies.shadow_signature(1).rotate_left(41)
                ^ self.micro.shadow_signature(1).rotate_left(53))
            .wrapping_add(self.fauna.shadow_count(1) as u64)
            .wrapping_add((self.bodies.shadow_count(1) as u64) << 20)
            .wrapping_add((self.micro.shadow_count(1) as u64) << 40),
            self.layer1_dynamic,
        );
        self.layer1_dynamic = plan.applied;
        let mut cascades = live;
        for i in 0..CASCADES {
            self.cascade_age[i] = if render_cascade[i] {
                0
            } else {
                self.cascade_age[i].saturating_add(1)
            };
            if render_cascade[i] {
                self.cascade_forced[i] = None;
                if i > 0 {
                    self.cascade_cache[i] = Some(CachedCascade {
                        view_proj: live[i].view_proj,
                        cam,
                        centre: live[i].centre,
                        sun,
                        texel_m: live[i].texel_m,
                        depth_range_m: live[i].depth_range_m,
                        content: content[i],
                    });
                }
                queue.write_buffer(
                    &self.cascade_buffers[i],
                    0,
                    bytemuck::cast_slice(&live[i].view_proj.to_cols_array()),
                );
            } else if let Some(c) = &self.cascade_cache[i] {
                // Sample the cached map with the matrix it was drawn with, shifted to the live
                // camera, so shadows never slide.
                cascades[i] = Cascade {
                    view_proj: cascade_cache::relative_to(c.view_proj, c.cam, cam),
                    texel_m: c.texel_m,
                    depth_range_m: c.depth_range_m,
                    centre: c.centre,
                };
            }
        }

        queue.write_buffer(
            &self.overlay_buffer,
            0,
            bytemuck::cast_slice(&cascades[1].view_proj.to_cols_array()),
        );

        // Cull every region box against the camera frustum and each re-rendered cascade's box.
        let mut draw = FrameDraw {
            render_cascade,
            cascade1_plan: plan,
            ..FrameDraw::default()
        };
        let (mut drawn_chunks, mut drawn_triangles) = (0usize, 0u64);
        let mut water_triangles = 0u64;
        let margin = Vec3::splat(REGION_MARGIN_M);
        for &(rp, o) in &rel {
            let (min, max) = (o - margin, o + Vec3::splat(REGION_M) + margin);
            let Some(region) = self.regions.get(&rp) else {
                continue;
            };
            if let Some(t) = &region.terrain {
                if main_frustum.intersects_aabb(min, max) {
                    draw.main.push(rp);
                    drawn_chunks += region.terrain_chunks as usize;
                    drawn_triangles += u64::from(t.index_count / 3);
                }
                for i in 0..CASCADES {
                    if render_cascade[i] && live_frustums[i].intersects_aabb(min, max) {
                        draw.shadow[i].push(rp);
                    }
                }
            }
            // Water surfaces: the main frustum only (water casts no shadow).
            if let Some(w) = &region.water
                && main_frustum.intersects_aabb(min, max)
            {
                draw.water.push(rp);
                water_triangles += u64::from(w.index_count / 3);
            }
        }
        // Far clipmap tiles.
        let far_margin = Vec3::splat(FAR_MARGIN_M);
        for (k, tile) in self.far_tiles.iter().enumerate() {
            let min = (DVec3::from(tile.min) - cam).as_vec3() - far_margin;
            let max = (DVec3::from(tile.max) - cam).as_vec3() + far_margin;
            if main_frustum.intersects_aabb(min, max) {
                draw.far.push(k);
                if let Some(w) = &tile.water {
                    draw.far_water.push(k);
                    water_triangles += u64::from(w.index_count / 3);
                }
            }
            if render_cascade[CASCADES - 1] && live_frustums[CASCADES - 1].intersects_aabb(min, max)
            {
                draw.far_shadow.push(k);
            }
        }
        self.drawn_far_tiles = draw.far.len();
        self.drawn_chunks = drawn_chunks;
        self.drawn_regions = draw.main.len();
        self.drawn_triangles = drawn_triangles;
        self.draw = draw;
        self.water.prepare(queue, cam);
        water_triangles += 2 * u64::from(self.water.patches());
        self.water_triangles_drawn = water_triangles;
        self.smoke_active = self.smoke.prepare(queue, cam, settings.smoke, |lo, hi| {
            main_frustum.intersects_aabb(lo, hi)
        });
        let wind = self.wind.wind_m_s();
        self.smoke_active |=
            (self.smoke.plumes).prepare(queue, cam, wind, settings.smoke, |lo, hi| {
                main_frustum.intersects_aabb(lo, hi)
            });
        self.water_active = !self.draw.water.is_empty()
            || !self.draw.far_water.is_empty()
            || (self.water.has_grid() && self.water.patches() > 0);

        let mut shadow_vp = [[[0.0f32; 4]; 4]; CASCADES];
        let mut cascade_info = [[0.0f32; 4]; CASCADES];
        for (i, c) in cascades.iter().enumerate() {
            shadow_vp[i] = c.view_proj.to_cols_array_2d();
            cascade_info[i] = [SPLITS_M[i], c.texel_m, c.depth_range_m, 0.0];
        }
        let view_mode = match settings.view_mode {
            ViewMode::Lit => 0,
            ViewMode::Albedo => 1,
            ViewMode::Normals => 2,
            ViewMode::AoOnly => 3,
            ViewMode::Steps => 4,
        };
        let lights = if self.micro.lights().is_empty() {
            crate::lights::pack(&self.point_lights, cam, Some(&main_frustum), anim_time_s)
        } else {
            let all: Vec<PointLight> = self
                .point_lights
                .iter()
                .chain(self.micro.lights())
                .copied()
                .collect();
            crate::lights::pack(&all, cam, Some(&main_frustum), anim_time_s)
        };
        self.point_lights_drawn = lights.count as usize;
        self.water
            .set_night_fx(lights.count > 0 || night.stars > 0.0 || night.moon_disk > 0.0);
        // 0..1 under the plan water surface (eases in over 25 cm so the surface crossing is soft).
        let underwater = self.far_data.as_ref().map_or(0.0, |d| {
            smoothstep(
                0.0,
                0.25,
                crate::far_mesh::plan_water_depth_m(d, cam.x, cam.z, cam.y),
            )
        });
        // The weather of this frame: rain deepens the haze and closes the cloud deck.
        let weather = self.weather.advance();
        let storm = weather.rain_intensity.max(0.8 * weather.snow_intensity);
        self.atmos.write(
            queue,
            &AtmosUniform {
                sun: [
                    true_sun.x,
                    true_sun.y,
                    true_sun.z,
                    std::f32::consts::PI * settings.sun_intensity,
                ],
                key: [key.tint.x, key.tint.y, key.tint.z, key.dir.y],
                cam: [
                    cam.x as f32,
                    cam.y as f32,
                    cam.z as f32,
                    altitude_km(cam.y as f32),
                ],
                cam_fwd: [forward.x, forward.y, forward.z, tan_y],
                cam_right: [right.x, right.y, right.z, aspect],
                cam_up: [up.x, up.y, up.z, 0.0],
                misc: [
                    self.water.state().time_s,
                    AERIAL_DISTANCE_SCALE
                        * (settings.fog_density_per_m * 700.0)
                        * (1.0 + STORM_HAZE * storm),
                    AERIAL_FAR_M,
                    night.moon_sky,
                ],
            },
        );
        let cloud_light =
            crate::celestial::cloud_light(true_sun, std::f32::consts::PI * settings.sun_intensity);
        self.clouds.prepare(
            queue,
            &CloudFrame {
                cam,
                forward,
                right,
                up,
                tan_y,
                aspect,
                altitude_km: altitude_km(cam.y as f32),
                sun: cloud_light.dir,
                sun_illuminance: cloud_light.intensity,
                sun_tint: cloud_light.tint,
                prev_view_proj: cloud_prev_view_proj,
                time_s: anim_time_s,
                reset,
                underwater,
                aerial_far_m: AERIAL_FAR_M,
                storm,
            },
        );
        let water_grid = self.water.grid().cloned();
        self.hydro_surface
            .prepare(&device, queue, water_grid.as_ref(), cam, anim_time_s);
        let shadow = self.clouds.shadow_params();
        let surface = self.hydro_surface.params();
        let [absorb, scatter, suspended] = self.water_optics;
        let (bend, bend_count) = crate::wind::pack_bend_actors(cam, &self.bend_actors);
        let wind = self.wind.advance(bend_count);
        self.prepare_ambient(
            queue,
            cam,
            true_sun,
            &wind,
            settings.view_mode == ViewMode::Lit,
        );
        self.precip.prepare(
            queue,
            &weather,
            Vec2::new(wind.wind[0], wind.wind[1]) * wind.wind[2],
            self.wind.time_s(),
            settings.view_mode == ViewMode::Lit,
        );
        self.precip
            .prepare_roof(queue, &self.mirror, &self.table, cam);
        let weather_u = weather.uniform();
        let env = EnvUniform {
            cloud_map: shadow.map,
            cloud_drift: shadow.drift,
            hydro: surface.hydro,
            w_absorb: absorb,
            w_scatter: [scatter[0], scatter[1], scatter[2], surface.texel_m],
            w_suspended: suspended,
            wind: wind.wind,
            wind_clock: wind.clock,
            bend,
            weather: weather_u.weather,
            season: weather_u.season,
        };
        queue.write_buffer(&self.env_buffer, 0, bytemuck::bytes_of(&env));
        let uniform = FrameUniform {
            view_proj: view_proj.to_cols_array_2d(),
            shadow_vp,
            cascade: cascade_info,
            cam_pos: [cam.x as f32, cam.y as f32, cam.z as f32, 0.0],
            sun: [sun.x, sun.y, sun.z, key.intensity],
            cam_fwd: [forward.x, forward.y, forward.z, tan_y],
            cam_right: [right.x, right.y, right.z, aspect],
            cam_up: [up.x, up.y, up.z, 0.0],
            params: [
                settings.exposure,
                settings.fog_density_per_m,
                settings.ambient,
                smoothstep(-0.15, 0.12, true_sun.y),
            ],
            misc: [
                view_mode,
                u32::from(self.format.is_srgb()),
                self.mask_cols.0,
                self.mask_cols.1,
            ],
            extra: [
                self.water.state().time_s,
                self.water.state().rain,
                underwater,
                0.0,
            ],
            lights_info: [lights.count, self.far_set, 0, 0],
            prev_view_proj: prev_view_proj.to_cols_array_2d(),
            jitter: [jitter_ndc[0], jitter_ndc[1], w as f32, h as f32],
            taa_info: [frame_index, anim_dt_s, 0.0, 0.0],
            moon: [moon.x, moon.y, moon.z, night.moon_disk],
            night: [
                night.stars,
                f32::from(u8::from(key.is_moon)),
                night.moon_sky,
                0.0,
            ],
            lights: lights.slots,
        };
        queue.write_buffer(&self.frame_buffer, 0, bytemuck::bytes_of(&uniform));
        self.last_view = Some((*camera, *settings));
    }

    /// Records the shadow cascades and the main pass into `encoder`, resolving into `target`
    /// (cleared and fully overwritten). `target` must have the format given at creation and the
    /// size given to [`SmoothRenderer::set_output_size`].
    pub fn render(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        camera: &CameraView,
        settings: &RenderSettings,
    ) {
        self.prepare(queue, camera, settings);
        self.encode(encoder, target, true);
        self.clouds.end_frame();
        let written = self.written_timestamps();
        if let Some(timer) = self.timer.as_mut() {
            timer.record_smooth(encoder, written);
        }
    }

    /// Bit mask of the timestamp query slots the last encoded frame wrote: cascades that were
    /// served from their cache and passes that did not run are absent.
    fn written_timestamps(&self) -> u32 {
        let both = |first: u32| 0b11u32 << first;
        let mut mask = both(smooth_slots::MAIN)
            | both(smooth_slots::RESOLVE)
            | both(smooth_slots::ATMOS)
            | both(smooth_slots::EXPOSURE)
            | both(smooth_slots::GTAO)
            | both(smooth_slots::COMPOSITE)
            | both(smooth_slots::CLOUDS);
        if !self.skip("clouds") {
            mask |= both(smooth_slots::CLOUD_COMPOSITE);
        }
        if self.hydro_surface.baking() {
            mask |= both(smooth_slots::HYDRO_SURFACE);
        }
        for i in 0..CASCADES {
            let overlay = i == 1 && self.draw.cascade1_plan.overlay;
            if (self.draw.render_cascade[i] || overlay) && !self.skip("cascades") {
                mask |= both(smooth_slots::cascade(i as u32));
            }
        }
        if self.water_active && !self.skip("water") {
            mask |= both(smooth_slots::WATER);
        }
        if self.smoke_active && !self.skip("smoke") {
            mask |= both(smooth_slots::SMOKE);
        }
        if self.ambient_active && !self.skip("ambient") {
            mask |= both(smooth_slots::AMBIENT);
        }
        if self.precip.active() && !self.skip("precip") {
            mask |= both(smooth_slots::PRECIP);
        }
        mask
    }

    /// Debug switch: `CW_SMOOTH_SKIP=far,water,...` leaves passes out to measure what they cost.
    fn skip(&self, name: &str) -> bool {
        self.skip_list.iter().any(|s| s == name)
    }

    fn encode(&self, encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView, timed: bool) {
        let stamps = |begin: Option<u32>, end: Option<u32>| {
            self.timer
                .as_ref()
                .filter(|_| timed)
                .map(|t| wgpu::RenderPassTimestampWrites {
                    query_set: &t.query_set,
                    beginning_of_pass_write_index: begin,
                    end_of_pass_write_index: end,
                })
        };
        let water_pass = self.water_active && !self.skip("water");
        let smoke_pass = self.smoke_active && !self.skip("smoke");
        let compute_stamps = |first: u32| {
            self.timer
                .as_ref()
                .filter(|_| timed)
                .map(|t| wgpu::ComputePassTimestampWrites {
                    query_set: &t.query_set,
                    beginning_of_pass_write_index: Some(first),
                    end_of_pass_write_index: Some(first + 1),
                })
        };
        for (i, layer_view) in self.shadow_layer_views.iter().enumerate() {
            // Cached cascades keep their depth map from the frame they were drawn in.
            if !self.draw.render_cascade[i] || self.skip("cascades") {
                continue;
            }
            // Cascade 1 draws its static casters into a cache that is copied to the live layer.
            let (view, overlay) = match i {
                1 => (&self.cascade1_static_view, self.draw.cascade1_plan.overlay),
                _ => (layer_view, false),
            };
            let (first, last) = (2 * i as u32, 2 * i as u32 + 1);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("smooth shadow cascade"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: stamps(Some(first), (!overlay).then_some(last)),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.shadow_pipeline);
            pass.set_bind_group(0, &self.cascade_binds[i], &[]);
            pass.set_bind_group(1, &self.offsets_bind, &[]);
            // The far terrain only casts from the last cascade (it lies 1 m under the voxels).
            if i == CASCADES - 1 {
                for &k in &self.draw.far_shadow {
                    let t = &self.far_tiles[k].terrain;
                    pass.set_vertex_buffer(0, t.vertex.slice(..));
                    pass.set_index_buffer(t.index.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..t.index_count, 0, 0..1);
                }
            }
            for rp in &self.draw.shadow[i] {
                if let Some(region) = self.regions.get(rp)
                    && let Some(t) = &region.terrain
                {
                    pass.set_vertex_buffer(0, t.vertex.slice(..));
                    pass.set_index_buffer(t.index.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..t.index_count, 0, region.slot..region.slot + 1);
                }
            }
            self.trees.draw_shadow(&mut pass, i, &self.cascade_binds[i]);
            if !self.skip("scatter") {
                self.scatter.draw_shadow(
                    &mut pass,
                    i,
                    &self.cascade_binds[i],
                    self.trees.leaf_group(),
                );
            }
            // Cascade 1's moving boxes go over a copy of this map instead (`encode_overlay`).
            if i != 1 {
                self.dynamic
                    .draw_shadow(&mut pass, i, &self.cascade_binds[i]);
                self.bodies.draw_shadow(
                    &mut pass,
                    i,
                    &self.cascade_binds[i],
                    self.trees.botanical(),
                );
                self.micro.draw_shadow(&mut pass, i, &self.cascade_binds[i]);
                if !self.skip("fauna") {
                    self.fauna.draw_shadow(&mut pass, i, &self.cascade_binds[i]);
                }
            }
        }
        // Cascade 1: the live layer is the cached static map plus this frame's moving boxes.
        let plan = self.draw.cascade1_plan;
        if plan.copy && !self.skip("cascades") {
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.cascade1_static_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self.shadow_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x: 0, y: 0, z: 1 },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: SHADOW_SIZE,
                    height: SHADOW_SIZE,
                    depth_or_array_layers: 1,
                },
            );
        }
        if plan.overlay && !self.skip("cascades") {
            // With a static redraw the pass timer began there and ends here.
            let begin = (!self.draw.render_cascade[1]).then_some(2);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("smooth shadow cascade 1 dynamic"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_layer_views[1],
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: stamps(begin, Some(3)),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.dynamic.draw_shadow(&mut pass, 1, &self.overlay_bind);
            self.bodies
                .draw_shadow(&mut pass, 1, &self.overlay_bind, self.trees.botanical());
            self.micro.draw_shadow(&mut pass, 1, &self.overlay_bind);
            if !self.skip("fauna") {
                self.fauna.draw_shadow(&mut pass, 1, &self.overlay_bind);
            }
        }
        let attachment = |view| wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        };
        // Sky view, aerial perspective and sky SH: every main-pass shader samples them.
        self.atmos
            .encode(encoder, compute_stamps(smooth_slots::ATMOS));
        // Soil wetness and turbidity of the hydro window (when due), then the clouds: cloudy sky
        // dome, shadow map, march + reconstruction, and the sky SH of the cloudy dome.
        self.hydro_surface
            .encode(encoder, compute_stamps(smooth_slots::HYDRO_SURFACE));
        self.clouds.encode(
            encoder,
            &self.atmos,
            self.skip("clouds"),
            compute_stamps(smooth_slots::CLOUDS),
        );
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("smooth main"),
            color_attachments: &[
                Some(attachment(&self.targets.direct)),
                Some(attachment(&self.targets.velocity)),
                Some(attachment(&self.targets.normal)),
                Some(attachment(&self.targets.ambient)),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.targets.depth,
                // The water, smoke and resolve passes read the opaque depth back.
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: stamps(Some(smooth_slots::MAIN), Some(smooth_slots::MAIN + 1)),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, &self.frame_bind, &[]);
        if !self.skip("sky") {
            pass.set_pipeline(&self.sky_pipeline);
            pass.draw(0..3, 0..1);
        }
        let top_y_m = self
            .draw
            .main
            .iter()
            .map(|rp| (rp.1 + 1) as f32 * REGION_M)
            .fold(f32::MIN, f32::max);
        let fx = self.weather.state().ground_fx(top_y_m);
        if let Some(p) = self.terrain_pipelines.get(fx.index()) {
            pass.set_pipeline(p);
        }
        // Voxel regions first: they hide most of the far terrain under them, which then fails
        // the depth test before it is shaded.
        if !self.skip("chunks") {
            for rp in &self.draw.main {
                if let Some(region) = self.regions.get(rp)
                    && let Some(t) = &region.terrain
                {
                    pass.set_vertex_buffer(0, t.vertex.slice(..));
                    pass.set_index_buffer(t.index.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..t.index_count, 0, region.slot..region.slot + 1);
                }
            }
        }
        if !self.skip("far") {
            pass.set_pipeline(&self.far_pipeline);
            for &k in &self.draw.far {
                let t = &self.far_tiles[k].terrain;
                pass.set_vertex_buffer(0, t.vertex.slice(..));
                pass.set_vertex_buffer(1, self.far_tiles[k].horizon.slice(..));
                pass.set_index_buffer(t.index.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..t.index_count, 0, 0..1);
            }
        }
        if !self.skip("trees") {
            self.trees.draw_main(&mut pass, &self.frame_bind);
        }
        if !self.skip("scatter") {
            self.scatter
                .draw(&mut pass, &self.frame_bind, self.trees.leaf_group());
        }
        if !self.skip("cover") {
            self.cover.draw(&mut pass, &self.frame_bind);
        }
        self.dynamic.draw_main(&mut pass, &self.frame_bind);
        self.bodies
            .draw_main(&mut pass, &self.frame_bind, self.trees.botanical());
        self.micro.draw_main(&mut pass, &self.frame_bind);
        if !self.skip("fauna") {
            self.fauna.draw_main(&mut pass, &self.frame_bind);
        }
        drop(pass);
        // Half-resolution GTAO of the ambient light, then the full-resolution composite: contact
        // shadows on the direct light, `direct + ambient`, aerial perspective.
        self.gtao.encode_gtao(
            encoder,
            &self.frame_bind,
            &self.targets.ao,
            !self.skip("gtao"),
            stamps(Some(smooth_slots::GTAO), Some(smooth_slots::GTAO + 1)),
        );
        self.gtao.encode_composite(
            encoder,
            &self.frame_bind,
            &self.targets.hdr,
            stamps(
                Some(smooth_slots::COMPOSITE),
                Some(smooth_slots::COMPOSITE + 1),
            ),
        );
        if !self.skip("clouds") {
            self.clouds.encode_composite(
                encoder,
                &self.targets.hdr,
                stamps(
                    Some(smooth_slots::CLOUD_COMPOSITE),
                    Some(smooth_slots::CLOUD_COMPOSITE + 1),
                ),
            );
        }
        if water_pass || smoke_pass {
            self.copy_depth(encoder);
        }
        if water_pass {
            self.copy_hdr(encoder);
        }
        let hdr = &self.targets.hdr;
        if water_pass {
            self.encode_water(
                encoder,
                hdr,
                stamps(Some(smooth_slots::WATER), Some(smooth_slots::WATER + 1)),
            );
        }
        if smoke_pass {
            self.encode_smoke(
                encoder,
                hdr,
                stamps(Some(smooth_slots::SMOKE), Some(smooth_slots::SMOKE + 1)),
            );
        }
        if self.ambient_active && !self.skip("ambient") {
            self.encode_ambient(
                encoder,
                hdr,
                stamps(Some(smooth_slots::AMBIENT), Some(smooth_slots::AMBIENT + 1)),
            );
        }
        if self.precip.active() && !self.skip("precip") {
            self.encode_precip(
                encoder,
                hdr,
                stamps(Some(smooth_slots::PRECIP), Some(smooth_slots::PRECIP + 1)),
            );
        }
        if self.sculpt.active() {
            let mut pass = self.begin_over_pass(encoder, "smooth sculpt overlay", hdr, None);
            self.sculpt.draw(&mut pass, &self.frame_bind);
        }
        // Bloom and sun shafts of the finished frame (the resolve pass adds them).
        if !self.skip("post") {
            self.post.encode(encoder, &self.frame_bind);
        }
        // Exposure from the finished HDR frame, then temporal upscale into the history, tone map
        // and sharpen into the target.
        self.exposure
            .encode(encoder, compute_stamps(smooth_slots::EXPOSURE));
        let (src, dst) = (self.temporal.source, self.temporal.latest);
        let fused_stamps = |end: bool| {
            self.timer
                .as_ref()
                .filter(|_| timed)
                .map(|t| wgpu::ComputePassTimestampWrites {
                    query_set: &t.query_set,
                    beginning_of_pass_write_index: Some(smooth_slots::RESOLVE),
                    end_of_pass_write_index: end.then_some(smooth_slots::RESOLVE + 1),
                })
        };
        let output = self.targets.output;
        match self.resolve_mode {
            ResolveMode::FusedDirect(kind) => self.resolve.encode_fused(
                &self.device,
                encoder,
                src,
                Some((kind, target)),
                output,
                fused_stamps(true),
            ),
            ResolveMode::FusedBlit => {
                self.resolve.encode_fused(
                    &self.device,
                    encoder,
                    src,
                    None,
                    output,
                    fused_stamps(false),
                );
                self.resolve.encode_blit(
                    encoder,
                    target,
                    stamps(None, Some(smooth_slots::RESOLVE + 1)),
                );
            }
            ResolveMode::TwoPass => {
                self.resolve.encode_resolve(
                    encoder,
                    src,
                    &self.targets.history[dst],
                    &self.targets.display,
                    stamps(Some(smooth_slots::RESOLVE), None),
                );
                self.resolve.encode_present(
                    encoder,
                    target,
                    stamps(None, Some(smooth_slots::RESOLVE + 1)),
                );
            }
        }
    }

    /// Declares whether the targets given to [`SmoothRenderer::render`] have
    /// `TextureUsages::STORAGE_BINDING`: then the fused resolve writes them directly (for an
    /// `Rgba8Unorm` target, or `Bgra8Unorm` with `Features::BGRA8UNORM_STORAGE`) instead of
    /// copying its output with one more pass.
    pub fn set_storage_target(&mut self, on: bool) {
        self.storage_target = on;
        if on && !self.targets.fused_storage && self.resolve.fused_supports(None) {
            let device = self.device.clone();
            let (internal, output) = (self.targets.size, self.targets.output);
            self.targets.fused_storage = true;
            self.rebuild_targets(&device, internal, output);
        }
    }

    fn pick_resolve_mode(&self, fused: bool) -> ResolveMode {
        let direct = self
            .storage_target
            .then(|| FusedTarget::for_format(&self.device, self.format))
            .flatten()
            .filter(|&t| self.resolve.fused_supports(Some(t)));
        match direct {
            _ if !fused || !self.resolve.fused_supports(None) => ResolveMode::TwoPass,
            Some(t) => ResolveMode::FusedDirect(t),
            None => ResolveMode::FusedBlit,
        }
    }

    /// Copies the opaque depth so the water and smoke shaders can read it.
    fn copy_depth(&self, encoder: &mut wgpu::CommandEncoder) {
        let (w, h) = self.targets.size;
        if !self.skip("depthcopy") {
            encoder.copy_texture_to_texture(
                self.targets.depth_texture.as_image_copy(),
                self.targets.depth_copy.as_image_copy(),
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    /// Copies the opaque HDR frame so the water shader can refract and reflect it.
    fn copy_hdr(&self, encoder: &mut wgpu::CommandEncoder) {
        let (w, h) = self.targets.size;
        encoder.copy_texture_to_texture(
            self.targets._hdr_texture.as_image_copy(),
            self.targets.hdr_copy_texture.as_image_copy(),
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Gathers the particle anchors when the camera moved or the scatter or trees changed (at
    /// most every [`AMBIENT_ANCHOR_FRAMES`] frames for those), advances the particles and
    /// uploads them.
    fn prepare_ambient(
        &mut self,
        queue: &wgpu::Queue,
        cam: DVec3,
        sun: Vec3,
        wind: &crate::wind::WindUniform,
        lit: bool,
    ) {
        self.ambient_anchor_age = self.ambient_anchor_age.saturating_add(1);
        let revisions = (self.scatter.revision(), self.tree_revision);
        let stale = self.ambient_anchor_key.is_none_or(|(c, sr, tr)| {
            c.distance(cam) > AMBIENT_ANCHOR_MOVE_M
                || ((sr, tr) != revisions && self.ambient_anchor_age >= AMBIENT_ANCHOR_FRAMES)
        });
        if stale {
            let reach =
                f64::from(crate::ambient_particles::VOLUME_RADIUS_M) + AMBIENT_ANCHOR_MOVE_M;
            let mut feet = Vec::new();
            self.scatter.ground_anchors(cam, reach, &mut feet);
            let crowns = self
                .ambient_crowns
                .iter()
                .filter(|c| {
                    let d = c.centre_m.as_dvec3() - cam;
                    d.x.hypot(d.z) <= reach
                })
                .copied()
                .collect();
            self.ambient_anchors =
                AmbientAnchors::new(feet.into_iter().map(|(p, _)| p).collect(), crowns);
            self.ambient_anchor_key = Some((cam, revisions.0, revisions.1));
            self.ambient_anchor_age = 0;
        }
        let conditions = AmbientConditions {
            time_s: self.wind.time_s(),
            camera_m: cam,
            wind_m_s: Vec2::new(wind.wind[0], wind.wind[1]) * wind.wind[2],
            sun_elevation_deg: sun.y.clamp(-1.0, 1.0).asin().to_degrees(),
        };
        let particles = self.ambient.update(&conditions, &self.ambient_anchors);
        // The flames of the point lights first (the buffer keeps the first particles).
        let mut drawn = crate::lights::flame_glows(&self.point_lights, cam);
        drawn.extend_from_slice(particles);
        self.ambient_gpu
            .upload(queue, if lit { &drawn } else { &[] });
        self.ambient_active = !self.ambient_gpu.is_empty();
    }

    /// The ambient particle pass: one instanced draw over the lit frame, depth tested against
    /// the opaque scene.
    fn encode_ambient(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let mut pass =
            self.begin_over_pass(encoder, "smooth ambient particles", target, timestamps);
        self.ambient_gpu.draw(&mut pass, &self.frame_bind);
    }

    /// Begins a pass that blends over the lit frame `target` with motion vectors, depth tested
    /// against the opaque scene (which the resolve pass still reads afterwards).
    fn begin_over_pass<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        label: &str,
        target: &wgpu::TextureView,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) -> wgpu::RenderPass<'e> {
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.velocity,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.targets.depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: timestamps,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    /// The precipitation pass: one instanced draw of rain streaks and snowflakes over the lit
    /// frame, depth tested against the opaque scene, writing motion vectors.
    fn encode_precip(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let mut pass = self.begin_over_pass(encoder, "smooth precipitation", target, timestamps);
        self.precip.draw(&mut pass, &self.frame_bind);
    }

    /// The smoke pass: marches the atmosphere window over the finished frame.
    fn encode_smoke(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("smooth smoke"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timestamps,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        self.smoke.draw(&mut pass, &self.frame_bind);
    }

    /// The transparent water pass: copies the opaque depth so the shader can measure the water
    /// column, then draws far water, chunk water and the hydro grid over the finished frame.
    fn encode_water(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("smooth water"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.targets.depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    // The resolve pass reads the opaque depth afterwards.
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: timestamps,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        self.water.begin_meshes(&mut pass, &self.frame_bind);
        // The far water is instance 0 of the offsets (camera relative, flag 1).
        for &k in &self.draw.far_water {
            if let Some(w) = &self.far_tiles[k].water {
                pass.set_vertex_buffer(0, w.vertex.slice(..));
                pass.set_index_buffer(w.index.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..w.index_count, 0, 0..1);
            }
        }
        for rp in &self.draw.water {
            if let Some(region) = self.regions.get(rp)
                && let Some(w) = &region.water
            {
                pass.set_vertex_buffer(0, w.vertex.slice(..));
                pass.set_index_buffer(w.index.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..w.index_count, 0, region.slot..region.slot + 1);
            }
        }
        if !self.skip("hydro") {
            self.water.draw_hydro(&mut pass, &self.frame_bind);
        }
    }

    /// Drops the temporal history and makes the auto exposure snap to the scene on the next
    /// frame (headless screenshots and teleports are exposed at once).
    pub fn reset_history(&mut self) {
        self.temporal.valid = false;
    }

    /// Blocking read-back of the atmosphere's GPU state (adapted exposure, sky spherical
    /// harmonics, sun colour), for tests and diagnostics.
    pub fn read_atmosphere(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> AtmosphereReadout {
        let bytes = SKY_SH_BYTES + 16;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smooth atmosphere readback"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("smooth atmosphere readback"),
        });
        encoder.copy_buffer_to_buffer(self.atmos.sky_sh(), 0, &staging, 0, SKY_SH_BYTES);
        encoder.copy_buffer_to_buffer(self.exposure.state(), 0, &staging, SKY_SH_BYTES, 16);
        queue.submit(Some(encoder.finish()));
        staging.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let data = staging.slice(..).get_mapped_range();
        let f: &[f32] = bytemuck::cast_slice(&data);
        let mut sky_sh = [[0.0f32; 3]; 9];
        for (i, c) in sky_sh.iter_mut().enumerate() {
            *c = [f[4 * i], f[4 * i + 1], f[4 * i + 2]];
        }
        AtmosphereReadout {
            sky_sh,
            sun_color: [f[36], f[37], f[38]],
            exposure: f[40],
            mean_luminance: f[41],
        }
    }

    /// Returns the last frame as tightly packed RGBA8 with sRGB encoding, exactly what the
    /// surface shows (the resolved history is run through the present pass again, or the fused
    /// resolve into the display texture). Blocking; for screenshots and tests. Returns
    /// `(width, height, pixels)`.
    pub fn read_lit_image_srgb8(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u32, u32, Vec<u8>) {
        let (w, h) = self.targets.output;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("smooth readback"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("smooth readback"),
        });
        // The last frame is already resolved in the history: only the display transform runs.
        // The fused resolve has no separate display transform: it runs again (same inputs, same
        // output) into the display texture, which is then read.
        let fused = self.resolve_mode != ResolveMode::TwoPass;
        if self.last_view.is_some() {
            if fused {
                let (src, output) = (self.temporal.source, self.targets.output);
                self.resolve
                    .encode_fused(device, &mut encoder, src, None, output, None);
            } else {
                self.resolve.encode_present(&mut encoder, &view, None);
            }
        }
        let source = if fused {
            &self.targets._display_texture
        } else {
            &texture
        };
        let padded = (w * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smooth readback"),
            size: u64::from(padded) * u64::from(h),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            source.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let data = buffer.slice(..).get_mapped_range();
        let bgra = !fused
            && matches!(
                self.format,
                wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
            );
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for row in data.chunks(padded as usize) {
            for px in row[..(w * 4) as usize].chunks_exact(4) {
                let (r, b) = if bgra { (px[2], px[0]) } else { (px[0], px[2]) };
                rgba.extend_from_slice(&[r, px[1], b, 255]);
            }
        }
        (w, h, rgba)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cloudless sky, so the lighting checks do not depend on where the cumulus fall.
    fn clear_sky(renderer: &mut SmoothRenderer, queue: &wgpu::Queue) {
        let weather = CloudWeather {
            coverage: vec![0; crate::clouds::WEATHER_SIZE * crate::clouds::WEATHER_SIZE],
            ..CloudWeather::uniform(renderer.cloud_data(), [0.0, 0.0], 64.0)
        };
        renderer.set_cloud_weather(queue, &weather);
    }

    fn tri_at(z: f32) -> ChunkMesh {
        let v = |x: f32, y: f32| crate::mesher::Vertex {
            pos: [x, y, z],
            ..Default::default()
        };
        ChunkMesh {
            vertices: vec![v(0.0, 0.0), v(1.0, 0.0), v(0.0, 1.0)],
            indices: vec![0, 1, 2],
        }
    }

    #[test]
    fn millimetre_jitter_does_not_invalidate_the_shadow_cascades() {
        assert!(same_terrain_geometry(&tri_at(0.0), &tri_at(0.003)));
        assert!(!same_terrain_geometry(&tri_at(0.0), &tri_at(0.1)));
        let mut flipped = tri_at(0.0);
        flipped.indices = vec![0, 2, 1];
        assert!(!same_terrain_geometry(&tri_at(0.0), &flipped));
        assert!(!same_terrain_geometry(&tri_at(0.0), &ChunkMesh::default()));
    }
    use crate::mesher::mesh_chunk_lod;
    use cw_core::coords::VoxelPos;
    use cw_core::ids::MaterialId;
    use cw_voxel::{Voxel, VoxelBounds};

    #[test]
    fn lod_follows_distance_with_hysteresis() {
        for (d, lod) in [
            (0.0, 0),
            (31.9, 0),
            (32.0, 1),
            (63.9, 1),
            (64.0, 2),
            (111.9, 2),
            (112.0, 3),
            (900.0, 3),
        ] {
            assert_eq!(target_lod(d, None), lod, "fresh chunk at {d} m");
        }
        // Already meshed chunks hold their level inside the +-6 m band around each threshold.
        assert_eq!(target_lod(37.0, Some(0)), 0);
        assert_eq!(target_lod(38.0, Some(0)), 1);
        assert_eq!(target_lod(27.0, Some(1)), 1);
        assert_eq!(target_lod(25.9, Some(1)), 0);
        assert_eq!(target_lod(117.0, Some(2)), 2);
        assert_eq!(target_lod(118.0, Some(2)), 3);
        assert_eq!(target_lod(107.0, Some(3)), 3);
        assert_eq!(target_lod(105.0, Some(3)), 2);
        // A big jump skips levels.
        assert_eq!(target_lod(300.0, Some(0)), 3);
        assert_eq!(target_lod(0.0, Some(3)), 0);
    }

    /// A one-triangle chunk mesh whose first vertex sits at `p` (chunk-local metres).
    fn tri(p: [f32; 3]) -> ChunkMesh {
        let v = |d: [f32; 3]| Vertex {
            pos: [p[0] + d[0], p[1] + d[1], p[2] + d[2]],
            ..Vertex::default()
        };
        ChunkMesh {
            vertices: vec![v([0.0; 3]), v([0.1, 0.0, 0.0]), v([0.0, 0.0, 0.1])],
            indices: vec![0, 2, 1],
        }
    }

    fn cpu_chunk(p: [f32; 3]) -> CpuChunk {
        CpuChunk {
            terrain: tri(p),
            water: WaterMesh::default(),
            lod: 0,
        }
    }

    #[test]
    fn chunks_map_to_regions_of_four_cubed_chunks() {
        assert_eq!(region_of(ChunkPos::new(0, 0, 0)), (0, 0, 0));
        assert_eq!(region_of(ChunkPos::new(3, 3, 3)), (0, 0, 0));
        assert_eq!(region_of(ChunkPos::new(4, 0, 7)), (1, 0, 1));
        assert_eq!(region_of(ChunkPos::new(-1, -4, -5)), (-1, -1, -2));
        assert!((REGION_M - 12.8).abs() < 1.0e-6);
    }

    #[test]
    fn a_region_merges_its_chunks_with_exact_positions_and_forgets_dropped_ones() {
        let mut cpu = BTreeMap::new();
        // Two chunks of region (1, 0, -1) and one of another region.
        cpu.insert(ChunkPos::new(4, 0, -4), cpu_chunk([0.5, 0.25, 0.75]));
        cpu.insert(ChunkPos::new(6, 2, -3), cpu_chunk([1.0, 2.0, 3.0]));
        cpu.insert(ChunkPos::new(0, 0, 0), cpu_chunk([9.0, 9.0, 9.0]));
        let (terrain, water, chunks) = merge_region(&cpu, (1, 0, -1));
        assert_eq!(chunks, 2);
        assert!(water.is_empty());
        assert!(terrain.is_valid());
        assert_eq!(terrain.triangle_count(), 2);
        assert_eq!(terrain.vertices.len(), 6);
        // Chunk (4, 0, -4) is the region's chunk (0, 0, 0); (6, 2, -3) is its chunk (2, 2, 1).
        assert_eq!(terrain.vertices[0].pos, [0.5, 0.25, 0.75]);
        let c = 3.2;
        let second = terrain.vertices[3].pos;
        for (got, want) in second.iter().zip([1.0 + 2.0 * c, 2.0 + 2.0 * c, 3.0 + c]) {
            assert!((got - want).abs() < 1.0e-5, "{second:?}");
        }
        // The second chunk's indices point into its own vertices.
        assert_eq!(&terrain.indices[3..], &[3, 5, 4]);
        // Dropping a chunk removes exactly its triangles.
        cpu.remove(&ChunkPos::new(6, 2, -3));
        let (terrain, _, chunks) = merge_region(&cpu, (1, 0, -1));
        assert_eq!((chunks, terrain.triangle_count()), (1, 1));
        cpu.remove(&ChunkPos::new(4, 0, -4));
        assert!(merge_region(&cpu, (1, 0, -1)).0.is_empty());
    }

    #[test]
    fn shaders_validate() {
        for (name, src) in [
            ("terrain", TERRAIN_WGSL),
            ("terrain bake", crate::terrain_tex::bake_wgsl()),
            ("shadow", SHADOW_WGSL),
            ("trees", crate::trees::main_wgsl(TERRAIN_WGSL).as_str()),
            (
                "impostors",
                crate::impostors::main_wgsl(&crate::trees::main_wgsl(TERRAIN_WGSL)).as_str(),
            ),
            ("impostors shadow", crate::impostors::shadow_wgsl().as_str()),
            ("water", crate::water::water_wgsl().as_str()),
            ("smoke", crate::smoke::smoke_wgsl().as_str()),
            (
                "scatter",
                crate::scatter::scatter_wgsl(&crate::trees::main_wgsl(TERRAIN_WGSL)).as_str(),
            ),
            ("scatter shadow", crate::scatter::shadow_wgsl()),
            (
                "cover",
                crate::ground_cover::cover_wgsl(&crate::trees::main_wgsl(TERRAIN_WGSL)).as_str(),
            ),
            ("dynamic", crate::dynamic::main_wgsl(TERRAIN_WGSL).as_str()),
            ("atmosphere", crate::atmos::ATMOS_WGSL),
            ("exposure", crate::exposure::EXPOSURE_WGSL),
            ("gtao", crate::gtao::gtao_wgsl(TERRAIN_WGSL).as_str()),
            ("post", crate::post::post_wgsl().as_str()),
            (
                "resolve",
                include_str!("../assets/shaders/smooth_resolve.wgsl"),
            ),
        ] {
            let module =
                naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {e}"));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        }
    }

    /// The impostor shadow shader reads the sun direction from row 2 of a cascade matrix.
    #[test]
    fn the_cascade_matrix_encodes_the_sun_direction() {
        let sun = Vec3::new(0.3, 0.8, -0.2).normalize();
        let cascades = SmoothRenderer::build_cascades(
            DVec3::new(100.0, 50.0, 100.0),
            Vec3::new(0.0, -0.2, 1.0).normalize(),
            0.6,
            1.7,
            sun,
        );
        for c in &cascades {
            let row2 = c.view_proj.row(2).truncate();
            let toward_sun = -row2.normalize();
            assert!(
                (toward_sun - sun).length() < 1.0e-5,
                "{toward_sun:?} {sun:?}"
            );
        }
    }

    /// Bakes the impostors of every bundled tree species and checks the atlas on the GPU.
    #[test]
    fn baked_impostors_have_coverage_and_unit_normals() {
        let Ok(gpu) = cw_gpu::HeadlessGpu::new_blocking(cw_gpu::GpuConfig::default()) else {
            eprintln!("no GPU adapter, skipping");
            return;
        };
        let materials = MaterialRegistry::load_bundled().expect("materials");
        let plants = PlantRegistry::load_bundled(&materials).expect("plants");
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(32, 32, 32),
        ));
        let mut renderer = SmoothRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            &mut world,
            &materials,
            (64, 64),
            (64, 64),
            MesherKind::DualContouring,
        );
        let started = std::time::Instant::now();
        renderer.init_species(&gpu.queue, &plants, &materials);
        let total_ms = started.elapsed().as_secs_f32() * 1000.0;
        let n = renderer
            .trees
            .species_count()
            .min(crate::impostors::RESIDENT_SPECIES);
        for slot in 0..n {
            assert!(renderer.trees.bake_impostor(&gpu.device, &gpu.queue, slot));
        }
        let imp = &renderer.trees.impostors;
        println!(
            "impostor bake {:.1} ms (last species), init_species total {total_ms:.0} ms",
            imp.bake_ms
        );
        let tile = crate::impostors::TILE_PX;
        let mut species_checked = 0;
        let mut min_covered = usize::MAX;
        for slot in 0..n {
            assert!(imp.has(slot));
            let layer = imp.layer_of(slot).expect("resident") as u32;
            let albedo = imp.read_layer(&gpu.device, &gpu.queue, 2 * layer);
            let normal = imp.read_layer(&gpu.device, &gpu.queue, 2 * layer + 1);
            let stride = crate::impostors::ATLAS_PX as usize * 4;
            for iy in 0..crate::impostors::TILES {
                for ix in 0..crate::impostors::TILES {
                    let dir = crate::impostors::tile_direction(ix, iy);
                    let (mut covered, mut leafy) = (0usize, 0usize);
                    for y in 0..tile {
                        for x in 0..tile {
                            let at =
                                (iy * tile + y) as usize * stride + (ix * tile + x) as usize * 4;
                            if albedo[at + 3] < 255 {
                                continue;
                            }
                            covered += 1;
                            leafy += usize::from(normal[at + 3] > 128);
                            // Octahedral decode: unit by construction, and facing the baked camera.
                            let e = |b: u8| f32::from(b) / 255.0 * 2.0 - 1.0;
                            let (ex, ey) = (e(normal[at]), e(normal[at + 1]));
                            let mut n = Vec3::new(ex, ey, 1.0 - ex.abs() - ey.abs());
                            if n.z < 0.0 {
                                let (sx, sy) = (
                                    if n.x >= 0.0 { 1.0 } else { -1.0 },
                                    if n.y >= 0.0 { 1.0 } else { -1.0 },
                                );
                                n = Vec3::new((1.0 - n.y.abs()) * sx, (1.0 - n.x.abs()) * sy, n.z);
                            }
                            let n = n.normalize();
                            assert!(n.is_finite() && (n.length() - 1.0).abs() < 1.0e-4);
                            assert!(n.dot(dir) > -0.25, "slot {slot} tile ({ix}, {iy}): {n:?}");
                        }
                    }
                    assert!(
                        covered > 100,
                        "slot {slot} tile ({ix}, {iy}) covers only {covered} texels"
                    );
                    assert!(leafy <= covered);
                    min_covered = min_covered.min(covered);
                }
            }
            species_checked += 1;
        }
        println!("{species_checked} species, least covered tile {min_covered} texels");
        assert!(species_checked >= 3, "{species_checked} species");
    }

    /// Renders a rock slab with a block on it and checks the picture (skipped without a GPU).
    /// A rock slab under air in 5 × 3 × 5 chunks, and a renderer that meshed it.
    fn slab_scene(
        gpu: &cw_gpu::HeadlessGpu,
        registry: &MaterialRegistry,
    ) -> (VoxelWorld, SmoothRenderer) {
        let rock = registry
            .iter()
            .find(|(_, m)| {
                matches!(m.phase, cw_data::Phase::Solid)
                    && m.detail.micro_shape == cw_data::MicroShape::None
            })
            .map(|(id, _)| id)
            .expect("a solid material");
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(160, 96, 160),
        ));
        for z in 0..5 {
            for y in 0..3 {
                for x in 0..5 {
                    world.mark_loaded_air(ChunkPos::new(x, y, z));
                }
            }
        }
        let v = Voxel::from_material(rock);
        world.fill_box(VoxelPos::new(0, 0, 0), VoxelPos::new(160, 40, 160), v);
        let mut renderer = SmoothRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            &mut world,
            registry,
            (64, 64),
            (64, 64),
            MesherKind::DualContouring,
        );
        renderer.sync_world(&gpu.queue, &mut world);
        (world, renderer)
    }

    /// A camera move past the prefetch distance builds the next clipmap on the worker and swaps it
    /// in whole (tiles, surface set and rebuild point together), centred ahead of the camera.
    #[test]
    fn the_far_clipmap_follows_the_camera_from_the_worker() {
        let Ok(gpu) = cw_gpu::HeadlessGpu::new_blocking(cw_gpu::GpuConfig::default()) else {
            eprintln!("no GPU adapter, skipping");
            return;
        };
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let (_world, mut renderer) = slab_scene(&gpu, &registry);
        let (w, h) = (256usize, 256usize);
        let data = FarTerrainData {
            cells: (w, h),
            cell_m: 4.0,
            height_m: (0..w * h).map(|k| 20.0 + 0.05 * (k % w) as f32).collect(),
            water_level_m: Vec::new(),
            surface_material: vec![1; w * h],
            ground_material: Vec::new(),
            water_material: 0,
            canopy_height_m: Vec::new(),
        };
        renderer.last_camera_pos = Some(DVec3::new(400.0, 50.0, 400.0));
        renderer
            .set_far_terrain(&gpu.device, &gpu.queue, &data)
            .expect("far terrain");
        assert!(renderer.far_worker.is_some() && !renderer.far_tiles.is_empty());
        let first_set = renderer.far_set;
        assert_eq!(renderer.far_centre, Some((416.0, 416.0)));
        // 30 m along +x: past the prefetch share, inside the rebuild distance.
        let cam = DVec3::new(430.0, 50.0, 400.0);
        let until = Instant::now() + Duration::from_secs(60);
        while renderer.far_set == first_set {
            assert!(Instant::now() < until, "the clipmap was never swapped in");
            renderer.update_far(&gpu.device, &gpu.queue, cam);
            std::thread::sleep(Duration::from_millis(1));
        }
        // Built one rebuild distance past the old build point: x 432 snaps to 448.
        assert_eq!(renderer.far_built_at, Some((432.0, 400.0)));
        assert_eq!(renderer.far_centre, Some((448.0, 416.0)));
        assert!(renderer.far_changed && renderer.far_requested.is_none());
    }

    /// Streamed-out chunks free their meshes on the next sync (they used to queue at the far
    /// end of the nearest-first queue and leak).
    #[test]
    fn unloaded_chunks_free_their_meshes() {
        let Ok(gpu) = cw_gpu::HeadlessGpu::new_blocking(cw_gpu::GpuConfig::default()) else {
            eprintln!("no GPU adapter, skipping");
            return;
        };
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let (mut world, mut renderer) = slab_scene(&gpu, &registry);
        let before = renderer.stats();
        assert!(before.total_chunks > 0, "{before:?}");
        // Unload a whole column (as the streamer does), far from the camera.
        renderer.last_camera_pos = Some(DVec3::ZERO);
        for y in 0..3 {
            world.remove_chunk(ChunkPos::new(4, y, 4));
        }
        renderer.sync_world_budgeted(&gpu.queue, &mut world, Duration::ZERO);
        for y in 0..3 {
            let p = ChunkPos::new(4, y, 4);
            assert!(!renderer.cpu.contains_key(&p) && !renderer.known.contains_key(&p));
            assert_eq!(renderer.dirty.flags(p), None);
        }
        renderer.sync_world(&gpu.queue, &mut world);
        let after = renderer.stats();
        assert!(after.total_chunks < before.total_chunks, "{after:?}");
        assert_eq!(after.pending_chunks, 0);
    }

    /// Rolling hills of the first plain solid over 8 x 3 x 8 chunks (surface 35 to 60 voxels).
    fn hills_world(registry: &MaterialRegistry) -> VoxelWorld {
        let rock = registry
            .iter()
            .find(|(_, m)| {
                matches!(m.phase, cw_data::Phase::Solid)
                    && m.detail.micro_shape == cw_data::MicroShape::None
            })
            .map(|(id, _)| id)
            .expect("a solid material");
        let n = CHUNK_SIZE;
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(8 * n, 3 * n, 8 * n),
        ));
        for p in 0..8 * 3 * 8 {
            world.mark_loaded_air(ChunkPos::new(p % 8, p / 8 % 3, p / 24));
        }
        let v = Voxel::from_material(rock);
        for x in 0..8 * n {
            for z in 0..8 * n {
                let h = 47.0 + 9.0 * (x as f32 * 0.05).sin() + 4.0 * (z as f32 * 0.09).cos();
                world.fill_box(
                    VoxelPos::new(x, 0, z),
                    VoxelPos::new(x + 1, h as i32, z + 1),
                    v,
                );
            }
        }
        world
    }

    fn hills_renderer(
        gpu: &cw_gpu::HeadlessGpu,
        registry: &MaterialRegistry,
        world: &mut VoxelWorld,
    ) -> SmoothRenderer {
        let mut r = SmoothRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            world,
            registry,
            (64, 64),
            (64, 64),
            MesherKind::SurfaceNets,
        );
        r.last_camera_pos = Some(DVec3::new(20.0, 8.0, 20.0));
        r.last_camera_forward = Some(DVec3::new(1.0, -0.2, 1.0).normalize());
        r
    }

    /// Budgeted syncs until nothing is queued, in flight or waiting for a region rebuild.
    fn settle_budgeted(gpu: &cw_gpu::HeadlessGpu, r: &mut SmoothRenderer, world: &mut VoxelWorld) {
        let until = Instant::now() + Duration::from_secs(120);
        loop {
            r.sync_world_budgeted(&gpu.queue, world, Duration::from_millis(2));
            if r.stats().pending_chunks == 0 && r.dirty_regions.is_empty() {
                return;
            }
            assert!(Instant::now() < until, "the meshing never settled");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// The meshes, levels, cover and scatter a renderer ended with.
    fn mesh_state(r: &SmoothRenderer) -> Vec<(ChunkPos, u8, usize, usize)> {
        r.cpu
            .iter()
            .map(|(&p, c)| (p, c.lod, c.terrain.vertices.len(), c.water.vertices.len()))
            .collect()
    }

    /// Meshing on the worker threads in many small budgeted syncs (coarse stand-ins first, the
    /// regions rebuilt a few at a time) ends exactly where one unbudgeted sync ends.
    #[test]
    fn budgeted_async_syncs_end_where_one_full_sync_does() {
        let Ok(gpu) = cw_gpu::HeadlessGpu::new_blocking(cw_gpu::GpuConfig::default()) else {
            eprintln!("no GPU adapter, skipping");
            return;
        };
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let mut wa = hills_world(&registry);
        let mut a = hills_renderer(&gpu, &registry, &mut wa);
        a.sync_world(&gpu.queue, &mut wa);
        assert!(a.coarse.is_empty() && a.in_flight.is_empty() && a.outstanding == 0);
        let mut wb = hills_world(&registry);
        let mut b = hills_renderer(&gpu, &registry, &mut wb);
        assert!(
            b.dirty.len() > COARSE_FIRST_BACKLOG,
            "a backlog: {}",
            b.dirty.len()
        );
        // The first budgeted syncs put coarse stand-ins near the camera.
        let mut saw_coarse = false;
        let until = Instant::now() + Duration::from_secs(60);
        while !saw_coarse {
            b.sync_world_budgeted(&gpu.queue, &mut wb, Duration::from_millis(2));
            saw_coarse = !b.coarse.is_empty();
            assert!(Instant::now() < until, "no coarse stand-in appeared");
        }
        assert!(b.coarse.iter().all(|p| b.known.get(p) == Some(&COARSE_LOD)));
        settle_budgeted(&gpu, &mut b, &mut wb);
        assert!(b.coarse.is_empty(), "every stand-in was upgraded");
        assert!(a.stats().skipped_uniform > 0, "the open sky is skipped");
        assert_eq!(a.known, b.known);
        assert_eq!(mesh_state(&a), mesh_state(&b));
        for (p, c) in &a.cpu {
            let o = &b.cpu[p];
            assert!(c.terrain == o.terrain && c.water == o.water, "{p:?}");
        }
        assert_eq!(
            a.regions.keys().collect::<Vec<_>>(),
            b.regions.keys().collect::<Vec<_>>()
        );
        let (sa, sb) = (a.stats(), b.stats());
        assert_eq!(sa.cover_instances, sb.cover_instances);
        assert_eq!(sa.scatter_instances, sb.scatter_instances);
        assert_eq!(sa.total_triangles, sb.total_triangles);
        assert_eq!(sa.lod_counts, sb.lod_counts);
    }

    /// A chunk edited while its job is in flight ends with the mesh of its last state; a chunk
    /// unloaded while its job is in flight leaves nothing behind.
    #[test]
    fn edits_and_unloads_while_meshing_are_not_lost() {
        let Ok(gpu) = cw_gpu::HeadlessGpu::new_blocking(cw_gpu::GpuConfig::default()) else {
            eprintln!("no GPU adapter, skipping");
            return;
        };
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let mut world = hills_world(&registry);
        let mut r = hills_renderer(&gpu, &registry, &mut world);
        r.sync_world(&gpu.queue, &mut world);
        let (edited, unloaded) = (ChunkPos::new(1, 1, 1), ChunkPos::new(6, 1, 6));
        assert!(r.cpu.contains_key(&edited) && r.cpu.contains_key(&unloaded));
        // Dig into both; a budgeted sync sends their jobs.
        for c in [edited, unloaded] {
            let o = c.0 * CHUNK_SIZE;
            world.fill_box(
                VoxelPos(o + IVec3::new(4, 0, 4)),
                VoxelPos(o + IVec3::new(20, 30, 20)),
                Voxel::AIR,
            );
        }
        r.sync_world_budgeted(&gpu.queue, &mut world, Duration::from_millis(50));
        assert!(r.in_flight.contains_key(&edited) && r.in_flight.contains_key(&unloaded));
        // Edit again and unload before the results are taken.
        let o = edited.0 * CHUNK_SIZE;
        let rock = world.get(VoxelPos(o));
        world.fill_box(
            VoxelPos(o + IVec3::new(8, 0, 8)),
            VoxelPos(o + IVec3::new(12, 31, 12)),
            rock,
        );
        world.remove_chunk(unloaded);
        r.sync_world(&gpu.queue, &mut world);
        assert!(r.in_flight.is_empty() && r.outstanding == 0);
        assert!(!r.cpu.contains_key(&unloaded) && !r.known.contains_key(&unloaded));
        let lod = r.known[&edited];
        let want = mesh_chunk_lod(&world, &r.table, edited, r.mesher, lod);
        assert!(r.cpu[&edited].terrain == want, "the mesh of the last edit");
    }

    /// A 200k-chunk backlog with the camera moving: the budgeted sync stays within its budget
    /// (re-bucketing and the LOD scan are sliced, the batches sized to what is left).
    #[test]
    fn a_huge_backlog_sync_keeps_its_budget() {
        let Ok(gpu) = cw_gpu::HeadlessGpu::new_blocking(cw_gpu::GpuConfig::default()) else {
            eprintln!("no GPU adapter, skipping");
            return;
        };
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let (mut world, mut renderer) = slab_scene(&gpu, &registry);
        // The camera stays beyond the last LOD threshold of the slab, so its chunks are re-meshed
        // once here and the LOD scan finds nothing to do while timing.
        let far = |frame: u32| Some(DVec3::new(-200.0 - f64::from(frame) * 20.0, 0.0, 0.0));
        renderer.last_camera_pos = far(0);
        renderer.sync_world(&gpu.queue, &mut world);
        // Positions outside the world: popped, they are forgotten (no meshing cost), so what is
        // measured is the queue overhead.
        for i in 0..200_000 {
            renderer
                .dirty
                .insert(ChunkPos::new(100 + i % 500, 0, 100 + i / 500), DIRTY_DATA);
        }
        let budget = Duration::from_millis(4);
        let mut took: Vec<Duration> = (1..10)
            .map(|frame| {
                renderer.last_camera_pos = far(frame);
                let t = Instant::now();
                renderer.sync_world_budgeted(&gpu.queue, &mut world, budget);
                t.elapsed()
            })
            .collect();
        assert!(
            !renderer.dirty.is_empty(),
            "the backlog should not drain this fast"
        );
        // The median: a single frame can be preempted when the test runs beside many others.
        took.sort();
        let median = took[took.len() / 2];
        assert!(median <= Duration::from_millis(5), "syncs {took:?}");
    }

    #[test]
    fn exposure_holds_steady_under_drifting_clouds() {
        let Ok(gpu) = cw_gpu::HeadlessGpu::new_blocking(cw_gpu::GpuConfig::default()) else {
            eprintln!("no GPU adapter, skipping");
            return;
        };
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let rock = registry
            .iter()
            .find(|(_, m)| matches!(m.phase, cw_data::Phase::Solid))
            .map(|(id, _)| id)
            .expect("a solid material");
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(160, 96, 160),
        ));
        for z in 0..5 {
            for y in 0..3 {
                for x in 0..5 {
                    world.mark_loaded_air(ChunkPos::new(x, y, z));
                }
            }
        }
        world.fill_box(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(160, 40, 160),
            Voxel::from_material(rock),
        );
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let size = (192, 108);
        let mut renderer = SmoothRenderer::new(
            &gpu.device,
            &gpu.queue,
            format,
            &mut world,
            &registry,
            size,
            size,
            MesherKind::SurfaceNets,
        );
        renderer.sync_world(&gpu.queue, &mut world);
        // A broken cumulus cover, half sky and half ground in view.
        let weather = CloudWeather {
            coverage: vec![
                crate::clouds::coverage_byte(0.5);
                crate::clouds::WEATHER_SIZE * crate::clouds::WEATHER_SIZE
            ],
            ..CloudWeather::uniform(renderer.cloud_data(), [8.0, 8.0], 32.0)
        };
        renderer.set_cloud_weather(&gpu.queue, &weather);
        let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test target"),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let camera = CameraView {
            position_m: DVec3::new(8.0, 6.0, 8.0),
            forward: Vec3::new(0.3, 0.25, 1.0).normalize(),
        };
        // 10 s of clouds at 30 frames per second; the exposure is read every 1/3 s once the
        // first second has settled it.
        let mut exposures = Vec::new();
        for frame in 0..300u32 {
            renderer.set_water_state(WaterState {
                time_s: frame as f32 / 30.0,
                rain: 0.0,
            });
            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            renderer.render(
                &gpu.queue,
                &mut encoder,
                &view,
                &camera,
                &RenderSettings::default(),
            );
            gpu.queue.submit(Some(encoder.finish()));
            renderer.end_frame(&gpu.device);
            if frame >= 30 && frame % 10 == 0 {
                exposures.push(renderer.read_atmosphere(&gpu.device, &gpu.queue).exposure);
            }
        }
        let n = exposures.len() as f32;
        let mean = exposures.iter().sum::<f32>() / n;
        let var = exposures.iter().map(|e| (e - mean).powi(2)).sum::<f32>() / n;
        let cv = var.sqrt() / mean;
        assert!(mean.is_finite() && mean > 0.0, "{exposures:?}");
        assert!(
            cv < 0.02,
            "exposure varies by {:.2} % over 10 s: {exposures:?}",
            cv * 100.0
        );
    }

    #[test]
    fn renders_a_world_offscreen() {
        let Ok(gpu) = cw_gpu::HeadlessGpu::new_blocking(cw_gpu::GpuConfig::default()) else {
            eprintln!("no GPU adapter, skipping");
            return;
        };
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let rock = registry
            .iter()
            .find(|(_, m)| {
                matches!(m.phase, cw_data::Phase::Solid)
                    && m.detail.micro_shape == cw_data::MicroShape::None
            })
            .map(|(id, _)| id)
            .expect("a solid material");
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(160, 96, 160),
        ));
        for z in 0..5 {
            for y in 0..3 {
                for x in 0..5 {
                    world.mark_loaded_air(ChunkPos::new(x, y, z));
                }
            }
        }
        let v = Voxel::from_material(rock);
        world.fill_box(VoxelPos::new(0, 0, 0), VoxelPos::new(160, 40, 160), v);
        world.fill_box(VoxelPos::new(70, 40, 70), VoxelPos::new(90, 60, 90), v);
        let _ = MaterialId(0);
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let size = (320, 200);
        let mut renderer = SmoothRenderer::new(
            &gpu.device,
            &gpu.queue,
            format,
            &mut world,
            &registry,
            size,
            size,
            MesherKind::DualContouring,
        );
        renderer.set_output_size(&gpu.device, size);
        renderer.sync_world(&gpu.queue, &mut world);
        clear_sky(&mut renderer, &gpu.queue);
        let stats = renderer.stats();
        assert!(
            stats.total_chunks > 0 && stats.total_triangles > 0,
            "{stats:?}"
        );
        let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test target"),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let camera = CameraView {
            position_m: DVec3::new(8.0, 9.0, 2.0),
            forward: Vec3::new(0.0, -0.3, 1.0).normalize(),
        };
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        renderer.render(
            &gpu.queue,
            &mut encoder,
            &view,
            &camera,
            &RenderSettings::default(),
        );
        gpu.queue.submit(Some(encoder.finish()));
        renderer.end_frame(&gpu.device);
        let (w, h, rgba) = renderer.read_lit_image_srgb8(&gpu.device, &gpu.queue);
        assert_eq!((w, h), size);
        let px = |x: u32, y: u32| {
            let i = ((y * w + x) * 4) as usize;
            [
                i32::from(rgba[i]),
                i32::from(rgba[i + 1]),
                i32::from(rgba[i + 2]),
            ]
        };
        let (sky, ground) = (px(w / 2, 4), px(w / 2, h - 4));
        // Blue sky or a bright (slightly blue) cloud, never warm or dark.
        assert!(
            sky[2] >= sky[0] && sky[2] > 120,
            "the sky is blue or cloud: {sky:?}"
        );
        assert!(ground[2] - ground[0] < 15, "rock is not blue: {ground:?}");
        assert!(
            ground.iter().sum::<i32>() > 30,
            "the ground is lit: {ground:?}"
        );
        // Midday atmosphere: finite sky spherical harmonics, a bluish sky and a warm sun.
        let noon = renderer.read_atmosphere(&gpu.device, &gpu.queue);
        assert!(
            noon.exposure.is_finite() && noon.exposure > 0.0,
            "adapted exposure {noon:?}"
        );
        assert!(
            noon.sky_sh.iter().flatten().all(|c| c.is_finite()),
            "{noon:?}"
        );
        let dc = noon.sky_sh[0];
        assert!(dc[2] > 0.0 && dc[2] > dc[0], "a blue sky: {dc:?}");
        let sun = noon.sun_color;
        assert!(sun[0] >= sun[2] && sun[0] > 0.3, "a warm sun: {sun:?}");

        // A low sun: its light turns orange and dims, the sky ambient follows.
        let render_with = |renderer: &mut SmoothRenderer, settings: &RenderSettings| {
            for _ in 0..3 {
                let mut encoder = gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                renderer.render(&gpu.queue, &mut encoder, &view, &camera, settings);
                gpu.queue.submit(Some(encoder.finish()));
                renderer.end_frame(&gpu.device);
            }
            renderer.read_atmosphere(&gpu.device, &gpu.queue)
        };
        let low = RenderSettings {
            sun_elevation_deg: 6.0,
            ..RenderSettings::default()
        };
        renderer.reset_history();
        let dusk = render_with(&mut renderer, &low);
        assert!(
            dusk.sky_sh.iter().flatten().all(|c| c.is_finite()),
            "{dusk:?}"
        );
        let ratio = |c: [f32; 3]| c[0] / c[2].max(1e-6);
        assert!(
            ratio(dusk.sun_color) > 2.0 * ratio(noon.sun_color),
            "a low sun is redder: {:?} vs {:?}",
            dusk.sun_color,
            noon.sun_color
        );
        assert!(dusk.sun_color[1] < noon.sun_color[1], "and dimmer");
        assert!(dusk.exposure.is_finite() && dusk.exposure > 0.0, "{dusk:?}");
    }

    /// Renders the slab at full and at 0.7 internal scale, with TAA on and off, over several
    /// frames, and checks the picture and the GPU timings (skipped without a GPU).
    #[test]
    fn upscales_with_and_without_taa_and_reports_timings() {
        let Ok(gpu) = cw_gpu::HeadlessGpu::new_blocking(cw_gpu::GpuConfig {
            optional_features: wgpu::Features::TIMESTAMP_QUERY
                | wgpu::Features::RG11B10UFLOAT_RENDERABLE,
            ..Default::default()
        }) else {
            eprintln!("no GPU adapter, skipping");
            return;
        };
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let rock = registry
            .iter()
            .find(|(_, m)| {
                matches!(m.phase, cw_data::Phase::Solid)
                    && m.detail.micro_shape == cw_data::MicroShape::None
            })
            .map(|(id, _)| id)
            .expect("a solid material");
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(160, 96, 160),
        ));
        for z in 0..5 {
            for y in 0..3 {
                for x in 0..5 {
                    world.mark_loaded_air(ChunkPos::new(x, y, z));
                }
            }
        }
        world.fill_box(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(160, 40, 160),
            Voxel::from_material(rock),
        );
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let output = (320, 200);
        let mut renderer = SmoothRenderer::new(
            &gpu.device,
            &gpu.queue,
            format,
            &mut world,
            &registry,
            output,
            output,
            MesherKind::SurfaceNets,
        );
        renderer.sync_world(&gpu.queue, &mut world);
        let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test target"),
            size: wgpu::Extent3d {
                width: output.0,
                height: output.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let camera = CameraView {
            position_m: DVec3::new(8.0, 9.0, 2.0),
            forward: Vec3::new(0.0, -0.3, 1.0).normalize(),
        };
        clear_sky(&mut renderer, &gpu.queue);
        let mut timings = Vec::new();
        for (scale, taa) in [(1.0, false), (1.0, true), (0.7, false), (0.7, true)] {
            let internal = (
                (output.0 as f32 * scale) as u32,
                (output.1 as f32 * scale) as u32,
            );
            renderer.resize(&gpu.device, internal);
            renderer.set_output_size(&gpu.device, output);
            assert_eq!(renderer.internal_dimensions(), internal);
            assert_eq!(renderer.output_dimensions(), output);
            let settings = RenderSettings {
                taa,
                ..RenderSettings::default()
            };
            for _ in 0..6 {
                let mut encoder = gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                renderer.render(&gpu.queue, &mut encoder, &view, &camera, &settings);
                gpu.queue.submit(Some(encoder.finish()));
                renderer.end_frame(&gpu.device);
            }
            timings.extend(renderer.flush_gpu_timings(&gpu.device));
            let (w, h, rgba) = renderer.read_lit_image_srgb8(&gpu.device, &gpu.queue);
            assert_eq!((w, h), output);
            let px = |x: u32, y: u32| {
                let i = ((y * w + x) * 4) as usize;
                [
                    i32::from(rgba[i]),
                    i32::from(rgba[i + 1]),
                    i32::from(rgba[i + 2]),
                ]
            };
            let (sky, ground) = (px(w / 2, 4), px(w / 2, h - 4));
            assert!(
                sky[2] >= sky[0] && sky[2] > 120,
                "scale {scale} taa {taa}: the sky is blue or cloud: {sky:?}"
            );
            assert!(
                ground.iter().sum::<i32>() > 30 && ground[2] - ground[0] < 15,
                "scale {scale} taa {taa}: the ground is lit rock: {ground:?}"
            );
        }
        if gpu
            .device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            assert!(!timings.is_empty(), "no GPU timings arrived");
            for t in &timings {
                assert!(t.primary_ms > 0.0 && t.taa_ms > 0.0, "{t:?}");
                assert!(t.total_ms >= t.primary_ms, "{t:?}");
                assert!(t.shadow_ms >= 0.0 && t.shadow_ms <= t.total_ms, "{t:?}");
            }
            // The first frame after a resize redraws every cascade.
            assert!(timings.iter().any(|t| t.shadow_ms > 0.0), "{timings:?}");
        }
    }

    /// Renders a rock slab with a pool, a box and a point light and checks that every Stage 3A
    /// feature changes the picture where it should (skipped without a GPU).
    #[test]
    fn renders_water_boxes_and_lights_offscreen() {
        let Ok(gpu) = cw_gpu::HeadlessGpu::new_blocking(cw_gpu::GpuConfig::default()) else {
            eprintln!("no GPU adapter, skipping");
            return;
        };
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let phase = |p: cw_data::Phase| {
            registry
                .iter()
                .find(|(_, m)| {
                    m.phase == p
                        && (p != cw_data::Phase::Solid
                            || m.detail.micro_shape == cw_data::MicroShape::None)
                })
                .map(|(id, _)| id)
                .expect("a material of the phase")
        };
        let (rock, water) = (phase(cw_data::Phase::Solid), phase(cw_data::Phase::Liquid));
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(160, 96, 160),
        ));
        for z in 0..5 {
            for y in 0..3 {
                for x in 0..5 {
                    world.mark_loaded_air(ChunkPos::new(x, y, z));
                }
            }
        }
        world.fill_box(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(160, 40, 160),
            Voxel::from_material(rock),
        );
        // A 5 m deep pool in the middle of the slab.
        world.fill_box(
            VoxelPos::new(40, 0, 40),
            VoxelPos::new(120, 40, 120),
            Voxel::from_material(water),
        );
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let size = (320, 200);
        let mut renderer = SmoothRenderer::new(
            &gpu.device,
            &gpu.queue,
            format,
            &mut world,
            &registry,
            size,
            size,
            MesherKind::SurfaceNets,
        );
        renderer.set_output_size(&gpu.device, size);
        renderer.sync_world(&gpu.queue, &mut world);
        assert!(renderer.stats().water_chunks > 0, "{:?}", renderer.stats());
        let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test target"),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let camera = CameraView {
            position_m: DVec3::new(8.0, 9.0, 2.0),
            forward: Vec3::new(0.0, -0.45, 1.0).normalize(),
        };
        let frame_at = |renderer: &mut SmoothRenderer, sun_elevation_deg: f32| {
            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            renderer.render(
                &gpu.queue,
                &mut encoder,
                &view,
                &camera,
                &RenderSettings {
                    sun_elevation_deg,
                    ..RenderSettings::default()
                },
            );
            gpu.queue.submit(Some(encoder.finish()));
            renderer.end_frame(&gpu.device);
            renderer.read_lit_image_srgb8(&gpu.device, &gpu.queue).2
        };
        let day_deg = RenderSettings::default().sun_elevation_deg;
        let frame = |renderer: &mut SmoothRenderer| frame_at(renderer, day_deg);
        let px = |rgba: &[u8], x: u32, y: u32| {
            let i = ((y * size.0 + x) * 4) as usize;
            [
                i32::from(rgba[i]),
                i32::from(rgba[i + 1]),
                i32::from(rgba[i + 2]),
            ]
        };
        let diff = |a: [i32; 3], b: [i32; 3]| (0..3).map(|k| (a[k] - b[k]).abs()).sum::<i32>();
        let base = frame(&mut renderer);
        let stats = renderer.stats();
        assert!(stats.water_triangles > 0, "{stats:?}");
        // The pool is water: bluer than the dry rock slab beside it, and not opaque rock.
        let pool = px(&base, size.0 / 2, size.1 - 40);
        assert!(pool[2] > pool[0], "water looks blue-ish: {pool:?}");

        // A box standing on the slab.
        renderer.set_dynamic_boxes(
            &gpu.device,
            &[DynamicBox::new(
                DVec3::new(8.0, 8.3, 8.0),
                Vec3::splat(0.6),
                cw_core::glam::Quat::IDENTITY,
                rock,
                7,
            )],
            0.016,
        );
        let boxed = frame(&mut renderer);
        let stats = renderer.stats();
        assert_eq!(
            (stats.dynamic_boxes, stats.dynamic_drawn),
            (1, 1),
            "{stats:?}"
        );
        let changed = (0..size.0)
            .flat_map(|x| (0..size.1).map(move |y| (x, y)))
            .filter(|&(x, y)| diff(px(&base, x, y), px(&boxed, x, y)) > 12)
            .count();
        assert!(changed > 50, "the box is visible: {changed} pixels changed");

        // A fire next to it lights the slab once the sun is down, and hardly shows by day.
        const NIGHT_DEG: f32 = -30.0;
        // The exposure settles first.
        const SETTLE_FRAMES: usize = 30;
        let mut brightened = |sun_deg: f32| {
            renderer.set_point_lights(&[]);
            let without =
                (0..SETTLE_FRAMES).fold(Vec::new(), |_, _| frame_at(&mut renderer, sun_deg));
            renderer.set_point_lights(&[PointLight {
                position_m: [8.0, 8.5, 6.0],
                radius_m: 6.0,
                color: [1.0, 0.45, 0.10],
                intensity: 4.0,
                flicker: 0.0,
            }]);
            let with = frame_at(&mut renderer, sun_deg);
            assert_eq!(renderer.stats().point_lights, 1);
            (0..size.0)
                .flat_map(|x| (0..size.1).map(move |y| (x, y)))
                .filter(|&(x, y)| {
                    let (a, b) = (px(&without, x, y), px(&with, x, y));
                    b[0] > a[0] + 10 && b[0] - a[0] > b[2] - a[2]
                })
                .count()
        };
        let (day, night) = (brightened(day_deg), brightened(NIGHT_DEG));
        assert!(night > 50, "the fire lights the ground: {night} pixels");
        assert!(day < night / 2, "{day} pixels by day, {night} by night");
    }

    /// The fused compute resolve (`cs_resolve`) and the two-pass fragment resolve (`fs_resolve` +
    /// `fs_present`) match within the S2.6 parity gate (mean |Δ| <= 0.5/255, max <= 8/255) across
    /// lit and debug views (skipped without a GPU).
    #[test]
    fn fused_and_two_pass_resolve_match() {
        let Ok(gpu) = cw_gpu::HeadlessGpu::new_blocking(cw_gpu::GpuConfig {
            optional_features: wgpu::Features::BGRA8UNORM_STORAGE | wgpu::Features::SHADER_F16,
            ..Default::default()
        }) else {
            eprintln!("no GPU adapter, skipping");
            return;
        };
        let registry = MaterialRegistry::load_bundled().expect("materials");
        let rock = registry
            .iter()
            .find(|(_, m)| {
                m.phase == cw_data::Phase::Solid
                    && m.detail.micro_shape == cw_data::MicroShape::None
            })
            .map(|(id, _)| id)
            .expect("solid rock");
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(96, 64, 96),
        ));
        for z in 0..3 {
            for y in 0..2 {
                for x in 0..3 {
                    world.mark_loaded_air(ChunkPos::new(x, y, z));
                }
            }
        }
        world.fill_box(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(96, 28, 96),
            Voxel::from_material(rock),
        );
        world.fill_box(
            VoxelPos::new(40, 28, 40),
            VoxelPos::new(72, 42, 72),
            Voxel::from_material(rock),
        );
        let out_size = (320, 200);
        let in_size = (224, 140);
        let camera = CameraView {
            position_m: DVec3::new(4.8, 5.2, 1.2),
            forward: Vec3::new(0.0, -0.22, 1.0).normalize(),
        };
        let mut render_seq = |fused: bool, view_mode: ViewMode| {
            let format = if fused {
                wgpu::TextureFormat::Rgba8Unorm
            } else {
                wgpu::TextureFormat::Rgba8UnormSrgb
            };
            let mut renderer = SmoothRenderer::new(
                &gpu.device,
                &gpu.queue,
                format,
                &mut world,
                &registry,
                out_size,
                in_size,
                MesherKind::SurfaceNets,
            );
            renderer.set_storage_target(fused);
            renderer.sync_world(&gpu.queue, &mut world);
            let usage = if fused {
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::STORAGE_BINDING
            } else {
                wgpu::TextureUsages::RENDER_ATTACHMENT
            };
            let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("parity target"),
                size: wgpu::Extent3d {
                    width: out_size.0,
                    height: out_size.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            });
            let view = target.create_view(&wgpu::TextureViewDescriptor::default());
            let settings = RenderSettings {
                taa: true,
                taa_fused: fused,
                view_mode,
                ..RenderSettings::default()
            };
            for _ in 0..8 {
                let mut encoder = gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                renderer.render(&gpu.queue, &mut encoder, &view, &camera, &settings);
                gpu.queue.submit(Some(encoder.finish()));
                renderer.end_frame(&gpu.device);
            }
            renderer.read_lit_image_srgb8(&gpu.device, &gpu.queue).2
        };
        for mode in [ViewMode::Lit, ViewMode::Albedo, ViewMode::Normals] {
            let a = render_seq(false, mode);
            let b = render_seq(true, mode);
            let (mut sum, mut max_d) = (0u64, 0u8);
            for (x, y) in a.iter().zip(&b) {
                let d = x.abs_diff(*y);
                sum += u64::from(d);
                max_d = max_d.max(d);
            }
            let mean = sum as f64 / a.len() as f64;
            assert!(
                mean <= 0.5 && max_d <= 8,
                "{mode:?}: fused vs two-pass mean={mean:.4}/255 max={max_d}/255"
            );
        }
    }
}
