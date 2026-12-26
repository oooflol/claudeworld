//! GPU side of the scatter: one instanced draw per mesh slot in the main pass, opaque casters
//! (rock, deadwood) and alpha-tested leafy casters (woody shrubs) in the two nearest cascades.

use super::edits::fruiting;
use super::{
    BOULDER_VARIANTS, CULL_DISTANCE_M, Cast, MESH_BERRY, MESH_BERRY_FRUIT, MESH_COUNT,
    ScatterEdits, ScatterKey, ScatterPoint, ScatterVertex, cast, motion, scatter_meshes,
};
use crate::frustum::Frustum;
use crate::trees::{Bucket, GpuMesh, draw_instanced, upload_mesh};
use cw_core::consts::{CHUNK_SIZE, VOXEL_SIZE_M};
use cw_core::coords::ChunkPos;
use cw_core::glam::{DVec3, Mat4, Quat, Vec3};
use std::collections::BTreeMap;

const SCATTER_WGSL: &str = include_str!("../../assets/shaders/smooth_scatter.wgsl");
const SHADOW_WGSL: &str = include_str!("../../assets/shaders/smooth_scatter_shadow.wgsl");

/// Solid items cast shadows into the near cascades only within this distance, m.
const SHADOW_DISTANCE_M: f32 = 90.0;
/// Leafy items (alpha-tested cards, many triangles) cast shadows only within this distance, m.
const LEAFY_SHADOW_DISTANCE_M: f32 = 45.0;
/// Boulders switch to their coarse mesh beyond this distance, m.
const LOD1_START_M: f32 = 40.0;
/// A ray passing this close to a loose item still points at it, m (a stick is thumb-thick).
const LOOSE_MARGIN_M: f32 = 0.06;
/// A loose item may lie this far behind where the voxels stop the ray, m: it rests on the
/// smoothed surface, which cuts the corners of the voxels.
const LOOSE_EMBED_M: f32 = 0.12;
/// Most instances drawn at once.
const MAX_INSTANCES: usize = 48_000;

// ---- GPU ----

/// Per-instance data: camera-relative position and scale, orientation, colour and roughness,
/// accent colour and card layer override (`-1`: the mesh's own), fade distance (m),
/// flexibility, whether it hangs (1) or stands (0), contact band height (m), and the season codes
/// of the leaf cards ([`crate::foliage_season::SeasonLook::codes`]).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ScatterInstGpu {
    pos_scale: [f32; 4],
    rot: [f32; 4],
    color_rough: [f32; 4],
    accent_style: [f32; 4],
    fade: [f32; 4],
    season: [f32; 2],
}

const VERTEX_ATTRS: [wgpu::VertexAttribute; 4] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Float32x4];
const INSTANCE_ATTRS: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![
    4 => Float32x4, 5 => Float32x4, 6 => Float32x4, 7 => Float32x4, 8 => Float32x4,
    9 => Float32x2
];

/// What the last prepared frame holds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ScatterStats {
    /// Instances drawn by the main pass.
    pub instances: usize,
    /// Triangles of those instances.
    pub triangles: u64,
    /// GPU bytes (meshes and instance buffers).
    pub bytes: u64,
}

/// A scatter item the player can act on, found by [`ScatterGpu::pick`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScatterHit {
    /// The item.
    pub key: ScatterKey,
    /// Foot of the item, world metres.
    pub pos_m: [f32; 3],
    /// Distance along the ray to the bounds of the item, m.
    pub distance_m: f32,
    /// A berry bush that still carries fruit.
    pub fruiting: bool,
    /// Rule of a loose item that can be picked up
    /// ([`crate::SmoothRenderer::scatter_pickup`] tells what it gives).
    pub pickup: Option<u16>,
}

/// An intact understory item animals can hide in or browse at, found by
/// [`ScatterGpu::understory_cover`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnderstoryCover {
    /// Foot of the item, world metres.
    pub pos_m: [f32; 3],
    /// Horizontal radius of its crown or bed, m.
    pub radius_m: f32,
    /// Animals may hide in it.
    pub cover: bool,
    /// Browsers may feed at it.
    pub browse: bool,
}

/// WGSL of the main pass: the terrain and tree helpers plus the scatter entry points.
pub(crate) fn scatter_wgsl(trees_main: &str) -> String {
    format!("{trees_main}\n{SCATTER_WGSL}")
}

/// WGSL of the shadow pass.
pub(crate) fn shadow_wgsl() -> &'static str {
    SHADOW_WGSL
}

/// The scatter renderer.
pub(crate) struct ScatterGpu {
    meshes: Vec<GpuMesh>,
    tri_counts: [u64; MESH_COUNT],
    main: [Bucket; MESH_COUNT],
    shadow: [Bucket; MESH_COUNT],
    main_pipeline: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::RenderPipeline,
    leafy_shadow_pipeline: wgpu::RenderPipeline,
    chunks: BTreeMap<ChunkPos, Vec<ScatterPoint>>,
    /// Berries picked and shrubs cleared, applied to every chunk as it arrives.
    edits: ScatterEdits,
    /// Bounding box of each mesh slot (nominal size), for picking.
    bounds: [(Vec3, Vec3); MESH_COUNT],
    /// Proxies of the intact physical props (ADR 0009).
    physical: Vec<ScatterPoint>,
    dirty: bool,
    /// Bumped whenever the placed items change (chunks arrive or go, edits apply).
    revision: u64,
    built_for: Option<(Mat4, DVec3)>,
    stats: ScatterStats,
}

impl ScatterGpu {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        samples: u32,
        trees_main_wgsl: &str,
        frame_bgl: &wgpu::BindGroupLayout,
        cascade_bgl: &wgpu::BindGroupLayout,
        leaf_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let layouts = [
            wgpu::VertexBufferLayout {
                array_stride: size_of::<ScatterVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &VERTEX_ATTRS,
            },
            wgpu::VertexBufferLayout {
                array_stride: size_of::<ScatterInstGpu>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &INSTANCE_ATTRS,
            },
        ];
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth scatter"),
            source: wgpu::ShaderSource::Wgsl(scatter_wgsl(trees_main_wgsl).into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth scatter"),
            bind_group_layouts: &[Some(frame_bgl), Some(leaf_bgl)],
            immediate_size: 0,
        });
        let color_target = crate::renderer::opaque_targets(format);
        let main_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth scatter"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_scatter"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &layouts,
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: samples,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_scatter"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &color_target,
            }),
            multiview_mask: None,
            cache: None,
        });
        let shadow_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth scatter shadow"),
            source: wgpu::ShaderSource::Wgsl(shadow_wgsl().into()),
        });
        let shadow_pipeline = build_shadow_pipeline(
            device,
            &shadow_module,
            depth_format,
            &layouts,
            &[Some(cascade_bgl)],
            false,
        );
        let leafy_shadow_pipeline = build_shadow_pipeline(
            device,
            &shadow_module,
            depth_format,
            &layouts,
            &[Some(cascade_bgl), Some(leaf_bgl)],
            true,
        );
        let built = scatter_meshes();
        let tri_counts = std::array::from_fn(|i| built[i].triangle_count() as u64);
        let bounds = std::array::from_fn(|i| built[i].bounds());
        let meshes = built
            .iter()
            .map(|m| {
                upload_mesh(
                    device,
                    bytemuck::cast_slice(&m.vertices),
                    bytemuck::cast_slice(&m.indices),
                    m.indices.len() as u32,
                    m.triangle_count() as u64,
                    (m.vertices.len() * size_of::<ScatterVertex>() + m.indices.len() * 4) as u64,
                )
            })
            .collect();
        Self {
            meshes,
            tri_counts,
            main: Default::default(),
            shadow: Default::default(),
            main_pipeline,
            shadow_pipeline,
            leafy_shadow_pipeline,
            chunks: BTreeMap::new(),
            edits: ScatterEdits::default(),
            bounds,
            physical: Vec::new(),
            dirty: false,
            revision: 0,
            built_for: None,
            stats: ScatterStats::default(),
        }
    }

    /// Sets the proxies of the intact physical props (ADR 0009), drawn like boulder items.
    pub(crate) fn set_physical(&mut self, points: Vec<ScatterPoint>) {
        if points != self.physical {
            self.physical = points;
            self.dirty = true;
        }
    }

    /// Sets the items of a chunk (empty removes it); picked and cleared items stay so.
    pub(crate) fn set_chunk(&mut self, pos: ChunkPos, mut points: Vec<ScatterPoint>) {
        self.revision += 1;
        self.edits.apply(pos, &mut points);
        if points.is_empty() {
            self.dirty |= self.chunks.remove(&pos).is_some();
        } else {
            self.chunks.insert(pos, points);
            self.dirty = true;
        }
    }

    /// What the ray from `origin` along the unit vector `dir` points at within `max_m` (see
    /// [`pick_item`]).
    pub(crate) fn pick(&self, origin: DVec3, dir: Vec3, max_m: f32) -> Option<ScatterHit> {
        pick_item(&self.chunks, &self.bounds, origin, dir, max_m)
    }

    /// Changes whenever the placed items change.
    pub(crate) fn revision(&self) -> u64 {
        self.revision
    }

    /// Calls `f` with every placed item whose chunk lies within `radius_m` of `centre`, in chunk
    /// order (deterministic).
    fn near(&self, centre: DVec3, radius_m: f64, mut f: impl FnMut(&ScatterPoint)) {
        let chunk_m = f64::from(CHUNK_SIZE as f32 * VOXEL_SIZE_M);
        for (pos, points) in &self.chunks {
            let lo = pos.0.as_dvec3() * chunk_m;
            let nearest = centre.clamp(lo, lo + DVec3::splat(chunk_m));
            if nearest.distance(centre) <= radius_m {
                points.iter().for_each(&mut f);
            }
        }
    }

    /// Appends the intact items within about `radius_m` of `centre` whose rule makes them animal
    /// cover or browse (cleared shrubs are gone from the chunks already).
    pub(crate) fn understory_cover(
        &self,
        centre: DVec3,
        radius_m: f64,
        out: &mut Vec<UnderstoryCover>,
    ) {
        self.near(centre, radius_m, |p| {
            if !(p.animal_cover || p.browse) {
                return;
            }
            let (lo, hi) = self.bounds[usize::from(p.mesh)];
            let half = 0.5 * (hi.x - lo.x).max(hi.z - lo.z) * p.scale;
            out.push(UnderstoryCover {
                pos_m: p.pos_m,
                radius_m: half,
                cover: p.animal_cover,
                browse: p.browse,
            });
        });
    }

    /// Appends the feet of the items within about `radius_m` of `centre` (where the ground is,
    /// and what grows there: the ambient particles hover over them), as world positions with
    /// the item's mesh slot. Hanging items have none.
    pub(crate) fn ground_anchors(&self, centre: DVec3, radius_m: f64, out: &mut Vec<(Vec3, u8)>) {
        self.near(centre, radius_m, |p| {
            if !motion(usize::from(p.mesh)).hangs {
                out.push((Vec3::from(p.pos_m), p.mesh));
            }
        });
    }

    /// Takes the fruit off a berry bush on `game_day`; the bush stays. Returns whether something
    /// changed.
    pub(crate) fn mark_fruit_harvested(&mut self, key: ScatterKey, game_day: f64) -> bool {
        self.edits.harvest(key, game_day);
        self.reapply(key.chunk)
    }

    /// The edits made so far.
    pub(crate) fn edits(&self) -> &ScatterEdits {
        &self.edits
    }

    /// Replaces the edits (a loaded save) and applies them to the chunks already placed.
    pub(crate) fn set_edits(&mut self, edits: ScatterEdits) {
        self.edits = edits;
        let chunks: Vec<ChunkPos> = self.chunks.keys().copied().collect();
        for c in chunks {
            self.reapply(c);
        }
    }

    /// Lets the bushes picked `cooldown_days` or longer before `game_day` fruit again (see
    /// [`ScatterEdits::regrow_fruit`]); the placed items of their chunks get their fruit back.
    /// Returns how many bushes regrew.
    pub(crate) fn regrow_fruit(&mut self, game_day: f64, cooldown_days: f64) -> usize {
        let regrown = self.edits.regrow_fruit(game_day, cooldown_days);
        let mut changed = false;
        for key in &regrown {
            let Some(points) = self.chunks.get_mut(&key.chunk) else {
                continue;
            };
            for p in points.iter_mut() {
                if usize::from(p.mesh) == super::MESH_BERRY
                    && !p.fruit
                    && ScatterKey::of(key.chunk, p) == *key
                {
                    p.fruit = true;
                    changed = true;
                }
            }
        }
        self.dirty |= changed;
        self.revision += u64::from(changed);
        regrown.len()
    }

    /// Removes a clearable shrub (and its fruit) or a loose item. Returns whether something changed.
    pub(crate) fn mark_removed(&mut self, key: ScatterKey) -> bool {
        self.edits.clear(key);
        self.reapply(key.chunk)
    }

    fn reapply(&mut self, chunk: ChunkPos) -> bool {
        let Some(points) = self.chunks.get_mut(&chunk) else {
            return false;
        };
        let changed = self.edits.apply(chunk, points);
        if points.is_empty() {
            self.chunks.remove(&chunk);
        }
        self.dirty |= changed;
        self.revision += u64::from(changed);
        changed
    }

    pub(crate) fn clear(&mut self) {
        if !self.chunks.is_empty() {
            self.chunks.clear();
            self.dirty = true;
            self.revision += 1;
        }
    }

    /// Gathers this frame's instances: distance culled, frustum culled per chunk (the shadow
    /// lists only by distance, so casters just outside the view still shadow it).
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cam: DVec3,
        view_proj: Mat4,
        frustum: &Frustum,
    ) {
        let unchanged = self
            .built_for
            .is_some_and(|(m, c)| m == view_proj && (c - cam).length_squared() < 1.0e-6);
        if !self.dirty && unchanged {
            return;
        }
        self.dirty = false;
        self.built_for = Some((view_proj, cam));
        let chunk_m = f64::from(CHUNK_SIZE as f32 * VOXEL_SIZE_M);
        // An item may stand a little beyond its chunk (a log is 4 m long).
        let reach = 5.0f32;
        let mut main: [Vec<ScatterInstGpu>; MESH_COUNT] = Default::default();
        let mut shadow: [Vec<ScatterInstGpu>; MESH_COUNT] = Default::default();
        let mut total = 0usize;
        let groups = self
            .chunks
            .iter()
            .map(|(pos, points)| (Some(*pos), points.as_slice()))
            .chain(std::iter::once((None, self.physical.as_slice())));
        for (pos, points) in groups {
            // A chunk is culled as a whole; physical proxies one by one.
            let mut visible = true;
            if let Some(pos) = pos {
                let lo = pos.0.as_dvec3() * chunk_m - cam;
                let hi = lo + DVec3::splat(chunk_m);
                let nearest = DVec3::new(
                    0.0f64.clamp(lo.x, hi.x),
                    0.0f64.clamp(lo.y, hi.y),
                    0.0f64.clamp(lo.z, hi.z),
                )
                .length() as f32;
                if nearest > CULL_DISTANCE_M + reach {
                    continue;
                }
                let (min, max) = (
                    lo.as_vec3() - Vec3::splat(reach),
                    hi.as_vec3() + Vec3::splat(reach),
                );
                visible = frustum.intersects_aabb(min, max);
            }
            for p in points {
                let rel = (DVec3::new(
                    f64::from(p.pos_m[0]),
                    f64::from(p.pos_m[1]),
                    f64::from(p.pos_m[2]),
                ) - cam)
                    .as_vec3();
                let d = rel.length();
                if d > p.fade_m {
                    continue;
                }
                let visible = visible
                    && (pos.is_some() || {
                        let r = Vec3::splat(p.scale * 1.2 + 0.2);
                        frustum.intersects_aabb(rel - r, rel + r)
                    });
                let kind = usize::from(p.mesh);
                let m = motion(kind);
                let inst = ScatterInstGpu {
                    pos_scale: [rel.x, rel.y, rel.z, p.scale],
                    rot: p.rot,
                    color_rough: [p.color[0], p.color[1], p.color[2], p.roughness],
                    accent_style: [
                        p.accent[0],
                        p.accent[1],
                        p.accent[2],
                        p.style.map_or(-1.0, f32::from),
                    ],
                    fade: [p.fade_m, m.flex, f32::from(u8::from(m.hangs)), m.contact_m],
                    season: p.season.codes(),
                };
                let boulder = kind < BOULDER_VARIANTS;
                // Boulders have a coarse twin that main and shadow draws use farther out.
                if visible && total < MAX_INSTANCES {
                    let slot = if boulder && d >= LOD1_START_M {
                        kind + BOULDER_VARIANTS
                    } else {
                        kind
                    };
                    main[slot].push(inst);
                    total += 1;
                    // A fruiting bush draws its fruit with the same transform.
                    if kind == MESH_BERRY && p.fruit {
                        main[MESH_BERRY_FRUIT].push(inst);
                    }
                }
                let shadow_slot = if boulder {
                    kind + BOULDER_VARIANTS
                } else {
                    kind
                };
                let shadow_reach = match cast(shadow_slot) {
                    Cast::None => 0.0,
                    Cast::Opaque => SHADOW_DISTANCE_M,
                    Cast::Leafy => LEAFY_SHADOW_DISTANCE_M,
                };
                if d <= shadow_reach {
                    shadow[shadow_slot].push(inst);
                }
            }
        }
        let mut stats = ScatterStats::default();
        for k in 0..MESH_COUNT {
            self.main[k].upload_bytes(
                device,
                queue,
                bytemuck::cast_slice(&main[k]),
                main[k].len(),
                size_of::<ScatterInstGpu>(),
            );
            self.shadow[k].upload_bytes(
                device,
                queue,
                bytemuck::cast_slice(&shadow[k]),
                shadow[k].len(),
                size_of::<ScatterInstGpu>(),
            );
            stats.instances += main[k].len();
            stats.triangles += main[k].len() as u64 * self.tri_counts[k];
        }
        stats.bytes = self.meshes.iter().map(|m| m.bytes).sum::<u64>()
            + self
                .main
                .iter()
                .chain(&self.shadow)
                .map(Bucket::bytes)
                .sum::<u64>();
        self.stats = stats;
    }

    pub(crate) fn stats(&self) -> ScatterStats {
        self.stats
    }

    /// Draws the items into the main pass (`leaf_group`: the bark and leaf textures).
    pub(crate) fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        frame_bind: &wgpu::BindGroup,
        leaf_group: &wgpu::BindGroup,
    ) {
        if self.stats.instances == 0 {
            return;
        }
        pass.set_pipeline(&self.main_pipeline);
        pass.set_bind_group(0, frame_bind, &[]);
        pass.set_bind_group(1, leaf_group, &[]);
        for (k, bucket) in self.main.iter().enumerate() {
            draw_instanced(pass, &self.meshes[k], bucket, 0..bucket.len);
        }
    }

    /// Draws the casters into one of the two nearest shadow cascades (`leaf_group`: the leaf
    /// textures for the alpha-tested shrubs).
    pub(crate) fn draw_shadow(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        cascade: usize,
        cascade_bind: &wgpu::BindGroup,
        leaf_group: &wgpu::BindGroup,
    ) {
        if cascade > 1 {
            return;
        }
        for (pipeline, kind) in [
            (&self.shadow_pipeline, Cast::Opaque),
            (&self.leafy_shadow_pipeline, Cast::Leafy),
        ] {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, cascade_bind, &[]);
            if kind == Cast::Leafy {
                pass.set_bind_group(1, leaf_group, &[]);
            }
            for (k, bucket) in self.shadow.iter().enumerate() {
                if bucket.len > 0 && cast(k) == kind {
                    draw_instanced(pass, &self.meshes[k], bucket, 0..bucket.len);
                }
            }
        }
    }
}

/// A depth-only pipeline of the scatter casters; `leafy` alpha-tests the leaf cards.
fn build_shadow_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    depth_format: wgpu::TextureFormat,
    layouts: &[wgpu::VertexBufferLayout<'_>],
    groups: &[Option<&wgpu::BindGroupLayout>],
    leafy: bool,
) -> wgpu::RenderPipeline {
    let label = if leafy {
        "smooth scatter leafy shadow"
    } else {
        "smooth scatter shadow"
    };
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: groups,
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(if leafy {
                "vs_scatter_shadow_leafy"
            } else {
                "vs_scatter_shadow"
            }),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: layouts,
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: depth_format,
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
        fragment: leafy.then_some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_scatter_shadow_leafy"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// The nearest loose item the ray from `origin` along the unit vector `dir` meets within `max_m`,
/// else the nearest berry bush or clearable shrub whose bounding sphere it enters. A loose item
/// is met by its own box, a shrub by a generous sphere, so the stone under a bush can be aimed at.
fn pick_item(
    chunks: &BTreeMap<ChunkPos, Vec<ScatterPoint>>,
    bounds: &[(Vec3, Vec3); MESH_COUNT],
    origin: DVec3,
    dir: Vec3,
    max_m: f32,
) -> Option<ScatterHit> {
    let chunk_m = f64::from(CHUNK_SIZE as f32 * VOXEL_SIZE_M);
    let reach = f64::from(max_m) + 5.0;
    let mut best: Option<ScatterHit> = None;
    for (pos, points) in chunks {
        let lo = pos.0.as_dvec3() * chunk_m;
        let nearest = origin.clamp(lo, lo + DVec3::splat(chunk_m));
        if nearest.distance(origin) > reach {
            continue;
        }
        for p in points.iter().filter(|p| p.removable()) {
            let (lo, hi) = bounds[usize::from(p.mesh)];
            let (lo, hi) = (lo * p.scale, hi * p.scale);
            let base = (Vec3::from(p.pos_m).as_dvec3() - origin).as_vec3();
            let loose = p.pickup.is_some();
            let (t, limit_m) = if loose {
                let to_item = Quat::from_array(p.rot).inverse();
                let margin = Vec3::splat(LOOSE_MARGIN_M);
                let from = to_item * -base;
                (
                    ray_box(from, to_item * dir, lo - margin, hi + margin),
                    max_m + LOOSE_EMBED_M,
                )
            } else {
                let radius = ((hi - lo) * 0.5).max_element() * 0.85;
                (ray_sphere(base + (lo + hi) * 0.5, radius, dir), max_m)
            };
            let Some(t) = t.filter(|t| *t <= limit_m) else {
                continue;
            };
            let better = best.is_none_or(|b| match (loose, b.pickup.is_some()) {
                (true, false) => true,
                (false, true) => false,
                _ => t < b.distance_m,
            });
            if better {
                best = Some(ScatterHit {
                    key: ScatterKey::of(*pos, p),
                    pos_m: p.pos_m,
                    distance_m: t,
                    fruiting: fruiting(p),
                    pickup: p.pickup,
                });
            }
        }
    }
    best
}

/// Distance along `dir` from `from` to the box `lo..hi` (0 inside it); `None` when it misses.
fn ray_box(from: Vec3, dir: Vec3, lo: Vec3, hi: Vec3) -> Option<f32> {
    let (mut enter, mut exit) = (0.0f32, f32::INFINITY);
    for a in 0..3 {
        if dir[a].abs() < 1.0e-9 {
            if from[a] < lo[a] || from[a] > hi[a] {
                return None;
            }
            continue;
        }
        let (t0, t1) = ((lo[a] - from[a]) / dir[a], (hi[a] - from[a]) / dir[a]);
        enter = enter.max(t0.min(t1));
        exit = exit.min(t0.max(t1));
    }
    (enter <= exit).then_some(enter)
}

/// Distance along the unit vector `dir` from the origin to where the ray enters the sphere at
/// `c` (or 0 when the origin is inside it); `None` when it misses or the sphere is behind.
fn ray_sphere(c: Vec3, radius: f32, dir: Vec3) -> Option<f32> {
    let b = c.dot(dir);
    let d2 = c.length_squared() - b * b;
    let r2 = radius * radius;
    if d2 > r2 {
        return None;
    }
    let t = b - (r2 - d2).sqrt();
    if c.length_squared() <= r2 {
        Some(0.0)
    } else if t >= 0.0 {
        Some(t)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rays_find_spheres_in_front_only() {
        let t = ray_sphere(Vec3::new(0.0, 0.0, -5.0), 1.0, Vec3::NEG_Z);
        assert!((t.unwrap_or(-1.0) - 4.0).abs() < 1.0e-5);
        assert_eq!(ray_sphere(Vec3::new(0.0, 0.0, 5.0), 1.0, Vec3::NEG_Z), None);
        assert_eq!(
            ray_sphere(Vec3::new(3.0, 0.0, -5.0), 1.0, Vec3::NEG_Z),
            None
        );
        assert_eq!(
            ray_sphere(Vec3::new(0.0, 0.5, 0.0), 1.0, Vec3::NEG_Z),
            Some(0.0)
        );
    }

    #[test]
    fn a_loose_item_is_picked_by_its_own_box_also_under_a_shrub() {
        use super::super::{MESH_BRACKEN, MESH_LOG};
        let built = scatter_meshes();
        let bounds = std::array::from_fn(|i| built[i].bounds());
        let at = |x: f32, mesh: usize, scale: f32, pickup| ScatterPoint {
            pos_m: [x, 0.0, 1.0],
            mesh: mesh as u8,
            pickup,
            ..ScatterPoint::rock([0.0; 3], scale, Quat::IDENTITY.to_array(), [0.1; 3], 0.9, 0)
        };
        // A stick from x = 1.0 to 1.8, turned to lie along -z from its foot, under a fern.
        let stick = ScatterPoint {
            rot: Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).to_array(),
            ..at(1.0, MESH_LOG, 0.2, Some(7))
        };
        let chunk = ChunkPos::new(0, 0, 0);
        let deadwood = at(2.5, MESH_LOG, 0.7, None);
        let points = vec![at(1.0, MESH_BRACKEN, 1.0, None), stick, deadwood];
        let mut chunks = BTreeMap::from([(chunk, points)]);
        let look = |chunks: &BTreeMap<_, _>, to: Vec3, max_m: f32| {
            let eye = Vec3::new(1.0, 1.65, 1.5);
            let dir = (to - eye).normalize();
            pick_item(chunks, &bounds, eye.as_dvec3(), dir, max_m)
        };
        let hit = look(&chunks, Vec3::new(1.0, 0.04, 0.5), 2.5).expect("the stick");
        assert_eq!(hit.pickup, Some(7));
        assert_eq!(hit.key, ScatterKey::of(chunk, &stick));
        assert!((1.5..2.1).contains(&hit.distance_m), "{hit:?}");
        // Out of reach, and beside it where the unturned stick would lie, is only the fern.
        for (to, max_m) in [
            (Vec3::new(1.0, 0.04, 0.5), 1.2),
            (Vec3::new(1.5, 0.04, 1.0), 2.5),
        ] {
            assert!(look(&chunks, to, max_m).is_none_or(|h| h.pickup.is_none()));
        }
        // Deadwood that no rule makes loose is nothing to pick.
        assert_eq!(look(&chunks, Vec3::new(3.6, 0.1, 1.0), 4.0), None);
        // Picked up, it is gone for the next look.
        let mut edits = ScatterEdits::default();
        edits.clear(hit.key);
        assert!(edits.apply(chunk, chunks.get_mut(&chunk).expect("chunk")));
        let next = look(&chunks, Vec3::new(1.0, 0.04, 0.5), 2.5);
        assert!(next.is_none_or(|h| h.pickup.is_none()));
    }

    #[test]
    fn the_scatter_shaders_validate() {
        let terrain = include_str!("../../assets/shaders/smooth_terrain.wgsl");
        for (name, src) in [
            ("scatter", scatter_wgsl(&crate::trees::main_wgsl(terrain))),
            ("scatter shadow", shadow_wgsl().to_string()),
        ] {
            let module =
                naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{name}: {e}"));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        }
    }

    #[test]
    fn instance_layout_matches_the_struct() {
        let last = INSTANCE_ATTRS[INSTANCE_ATTRS.len() - 1];
        assert_eq!(last.offset as usize + 8, size_of::<ScatterInstGpu>());
        assert_eq!(size_of::<ScatterInstGpu>(), 88);
    }

    #[test]
    fn the_shader_accent_threshold_matches_the_atlas() {
        let line = format!(
            "const SC_ACCENT_BR_MIN: f32 = {};",
            crate::foliage_tex::ACCENT_BR_MIN
        );
        assert!(SCATTER_WGSL.contains(&line), "{line}");
    }
}
