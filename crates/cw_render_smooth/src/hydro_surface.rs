//! Hydro surface texture (`smooth_hydro_surface.wgsl`): soil saturation and the light
//! scattering of the suspended sediment, baked from the hydro simulation's GPU buffers (read
//! only) over a window of [`SURFACE_TEXELS`] cells around the camera, four times a second. The
//! terrain darkens wet banks with it and the water turns turbid with it; without a hydro grid it
//! is not baked and both stay dry and clear.

use cw_core::glam::DVec3;
use cw_render::WaterGrid;

pub(crate) const HYDRO_SURFACE_WGSL: &str =
    include_str!("../assets/shaders/smooth_hydro_surface.wgsl");

/// Texels (hydro cells) per side of the window (about 205 m of 0.4 m cells, the drawn water).
pub(crate) const SURFACE_TEXELS: u32 = 1024;
/// The texture is rebaked this often (s of animation time) ...
const BAKE_PERIOD_S: f32 = 0.25;
/// ... or when the camera has moved this many cells from the window centre.
const RECENTRE_CELLS: i64 = 48;

/// Mirrors `Params` in `smooth_hydro_surface.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    grid: [u32; 4],
    window: [u32; 4],
    scatter: [[f32; 4]; 2],
}

/// Where the scene shaders find the texture (see `EnvUniform` in renderer.rs).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SurfaceParams {
    /// World (x, z) of the centre of texel (0, 0), 1 / extent (1/m), 1 when valid.
    pub hydro: [f32; 4],
    /// Texel (cell) size in metres.
    pub texel_m: f32,
}

struct Bound {
    /// Identity of the buffers the bind group holds.
    key: (wgpu::Buffer, wgpu::Buffer, Option<wgpu::Buffer>),
    bind: wgpu::BindGroup,
}

/// The hydro surface bake.
pub(crate) struct HydroSurface {
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    /// Stands in for the sediment buffer when erosion is off.
    dummy: wgpu::Buffer,
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    bound: Option<Bound>,
    /// Bake in the next encoded frame.
    bake: bool,
    last_bake: Option<(f32, i64, i64)>,
    surface: SurfaceParams,
}

impl HydroSurface {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth hydro surface"),
            source: wgpu::ShaderSource::Wgsl(HYDRO_SURFACE_WGSL.into()),
        });
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth hydro surface"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage(1),
                storage(2),
                storage(3),
                storage(4),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth hydro surface"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("smooth hydro surface"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("cs_hydro_surface"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("smooth hydro surface"),
            size: wgpu::Extent3d {
                width: SURFACE_TEXELS,
                height: SURFACE_TEXELS,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        Self {
            pipeline,
            bgl,
            params: buffer(
                "smooth hydro surface params",
                size_of::<Params>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            dummy: buffer(
                "smooth hydro surface dummy sediment",
                256,
                wgpu::BufferUsages::STORAGE,
            ),
            _texture: texture,
            view,
            bound: None,
            bake: false,
            last_bake: None,
            surface: SurfaceParams::default(),
        }
    }

    /// The texture (r saturation, g sediment scattering 1/m).
    pub(crate) fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// Where the scene shaders find the texture this frame (invalid without a grid).
    pub(crate) fn params(&self) -> SurfaceParams {
        self.surface
    }

    /// Follows the grid and the camera; decides whether to rebake this frame.
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        grid: Option<&WaterGrid>,
        cam: DVec3,
        time_s: f32,
    ) {
        self.bake = false;
        let Some((g, soil)) = grid.and_then(|g| g.soil.as_ref().map(|s| (g, s))) else {
            self.bound = None;
            self.last_bake = None;
            self.surface = SurfaceParams::default();
            return;
        };
        let sediment = g.sediment.as_ref();
        let key = (
            soil.water.clone(),
            soil.params.clone(),
            sediment.map(|s| s.buffer.clone()),
        );
        if self.bound.as_ref().is_none_or(|b| b.key != key) {
            let sed = sediment.map_or(&self.dummy, |s| &s.buffer);
            let entries = [
                (0, self.params.as_entire_binding()),
                (1, g.ground_depth.as_entire_binding()),
                (2, soil.water.as_entire_binding()),
                (3, soil.params.as_entire_binding()),
                (4, sed.as_entire_binding()),
                (5, wgpu::BindingResource::TextureView(&self.view)),
            ];
            let entries: Vec<_> = entries
                .into_iter()
                .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
                .collect();
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("smooth hydro surface"),
                layout: &self.bgl,
                entries: &entries,
            });
            self.bound = Some(Bound { key, bind });
            self.last_bake = None;
        }
        // Window of texels around the camera, inside the grid.
        let cs = g.cell_size_m;
        let side = i64::from(SURFACE_TEXELS.min(g.cells));
        let local = |c: f64, origin_cell: i32| (c / cs).floor() as i64 - i64::from(origin_cell);
        let first = |c: f64, origin_cell: i32| {
            (local(c, origin_cell) - side / 2).clamp(0, (i64::from(g.cells) - side).max(0))
        };
        let (i0, j0) = (first(cam.x, g.origin_cell.0), first(cam.z, g.origin_cell.1));
        let abs = (
            i0 + i64::from(g.origin_cell.0),
            j0 + i64::from(g.origin_cell.1),
        );
        let due = match self.last_bake {
            None => true,
            Some((t0, ai, aj)) => {
                time_s - t0 >= BAKE_PERIOD_S
                    || time_s < t0
                    || (ai - abs.0).abs() > RECENTRE_CELLS
                    || (aj - abs.1).abs() > RECENTRE_CELLS
            }
        };
        if !due {
            return;
        }
        let mut scatter = [[0.0f32; 4]; 2];
        if let Some(s) = sediment {
            for (c, k) in s.scatter_m_per_bu.iter().enumerate() {
                scatter[c / 4][c % 4] = *k;
            }
        }
        let params = Params {
            grid: [
                g.cells,
                g.origin_slot.0,
                g.origin_slot.1,
                sediment.map_or(0, |s| s.channels.min(8)),
            ],
            window: [
                i0 as u32,
                j0 as u32,
                SURFACE_TEXELS,
                u32::from(sediment.is_some()),
            ],
            scatter,
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        self.bake = true;
        self.last_bake = Some((time_s, abs.0, abs.1));
        self.surface = SurfaceParams {
            hydro: [
                ((abs.0 as f64 + 0.5) * cs) as f32,
                ((abs.1 as f64 + 0.5) * cs) as f32,
                (1.0 / (f64::from(SURFACE_TEXELS) * cs)) as f32,
                1.0,
            ],
            texel_m: cs as f32,
        };
    }

    /// Whether this frame bakes (and so writes its timestamps).
    pub(crate) fn baking(&self) -> bool {
        self.bake && self.bound.is_some()
    }

    /// Records the bake when it is due (a compute pass of its own).
    pub(crate) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let Some(b) = self.bound.as_ref().filter(|_| self.bake) else {
            return;
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("smooth hydro surface"),
            timestamp_writes: timestamps,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &b.bind, &[]);
        pass.dispatch_workgroups(SURFACE_TEXELS / 8, SURFACE_TEXELS / 8, 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_hydro_surface_shader_validates() {
        let module = naga::front::wgsl::parse_str(HYDRO_SURFACE_WGSL).expect("parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validate");
    }

    #[test]
    fn params_match_the_shader_layout() {
        assert_eq!(size_of::<Params>(), 64);
    }
}
