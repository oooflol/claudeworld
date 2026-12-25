//! Physical atmosphere of the smooth renderer (`smooth_atmos.wgsl`, after Hillaire 2020): the
//! transmittance and multiple scattering LUTs (built once), the per-frame clear sky view and
//! aerial perspective froxel LUTs, and the L2 spherical harmonics of the sky that light the
//! scene. The cloud pass (`clouds.rs`) writes the cloudy sky view between the two: it composites
//! the clouds over the clear sky view, then dispatches the spherical harmonics
//! ([`AtmosGpu::dispatch_sh`]).

use wgpu::util::DeviceExt as _;

pub(crate) const ATMOS_WGSL: &str = include_str!("../assets/shaders/smooth_atmos.wgsl");

/// Transmittance LUT size.
const TRANSMITTANCE_SIZE: (u32, u32) = (256, 64);
/// Multiple scattering LUT size.
const MULTI_SCATTER_SIZE: u32 = 32;
/// Sky view LUT size (azimuth x elevation).
pub(crate) const SKY_VIEW_SIZE: (u32, u32) = (192, 108);
/// Edge of the aerial perspective froxel volume.
pub(crate) const AERIAL_SIZE: u32 = 32;
/// Distance (m) covered by the aerial perspective froxels; mirrors `AP_FAR_M` in the shaders.
pub(crate) const AERIAL_FAR_M: f32 = 12_000.0;
/// Format of every atmosphere LUT.
const LUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Size of the sky spherical harmonics buffer: nine coefficients plus the sun colour (vec4 each).
pub(crate) const SKY_SH_BYTES: u64 = 10 * 16;

/// Per-frame atmosphere parameters, mirrors `Atmos` in `smooth_atmos.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct AtmosUniform {
    /// Unit vector to the sun, solar illuminance scale (pi times the sun intensity).
    pub sun: [f32; 4],
    /// Tint of the key light (white for the sun, silver-blue for the moon), height of the key
    /// light (y of its unit vector): the colour the scene's directional light arrives with.
    pub key: [f32; 4],
    /// Camera world position (m), altitude over the surface (km).
    pub cam: [f32; 4],
    /// Camera forward, tan(fov_y / 2).
    pub cam_fwd: [f32; 4],
    /// Camera right, aspect ratio.
    pub cam_right: [f32; 4],
    /// Camera up.
    pub cam_up: [f32; 4],
    /// Animation time (s), aerial perspective distance scale, aerial far distance (m), moonlit
    /// sky glow (0..1).
    pub misc: [f32; 4],
}

/// Camera altitude (km) over the surface used by the atmosphere: never below 2 m, so the
/// horizon dip and the ground density stay well defined; mirrors `sky_lut` in the shaders.
pub(crate) fn altitude_km(camera_y_m: f32) -> f32 {
    camera_y_m.max(2.0) * 0.001
}

fn storage_texture(binding: u32, dim: wgpu::TextureViewDimension) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: LUT_FORMAT,
            view_dimension: dim,
        },
        count: None,
    }
}

fn sampled_texture(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn uniform_entry() -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn sampler_entry() -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: 8,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

/// One compute pass of the atmosphere: its pipeline and the bind group of its inputs.
struct Stage {
    pipeline: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    /// Workgroups to dispatch.
    groups: (u32, u32, u32),
}

/// The atmosphere LUTs and the compute passes that fill them.
pub(crate) struct AtmosGpu {
    uniform: wgpu::Buffer,
    sampler: wgpu::Sampler,
    transmittance_view: wgpu::TextureView,
    sky_view: wgpu::TextureView,
    sky_clear: wgpu::TextureView,
    aerial: wgpu::TextureView,
    sky_sh: wgpu::Buffer,
    // Kept alive for the views and bind groups.
    _textures: Vec<wgpu::Texture>,
    transmittance: Stage,
    multi_scatter: Stage,
    sky_view_stage: Stage,
    aerial_stage: Stage,
    sh_stage: Stage,
    /// The constant LUTs have been recorded.
    static_built: std::sync::atomic::AtomicBool,
}

impl AtmosGpu {
    /// Creates the LUTs, buffers and compute pipelines.
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth atmosphere"),
            source: wgpu::ShaderSource::Wgsl(ATMOS_WGSL.into()),
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smooth atmosphere uniform"),
            size: size_of::<AtmosUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Azimuth wraps; everything else clamps.
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("smooth atmosphere sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let make_texture = |label: &str, w: u32, h: u32, d: u32| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: d,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: if d > 1 {
                    wgpu::TextureDimension::D3
                } else {
                    wgpu::TextureDimension::D2
                },
                format: LUT_FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let t_tex = make_texture(
            "smooth transmittance lut",
            TRANSMITTANCE_SIZE.0,
            TRANSMITTANCE_SIZE.1,
            1,
        );
        let ms_tex = make_texture(
            "smooth multi-scatter lut",
            MULTI_SCATTER_SIZE,
            MULTI_SCATTER_SIZE,
            1,
        );
        let sv_tex = make_texture("smooth sky view lut", SKY_VIEW_SIZE.0, SKY_VIEW_SIZE.1, 1);
        let sv_clear_tex = make_texture(
            "smooth clear sky view lut",
            SKY_VIEW_SIZE.0,
            SKY_VIEW_SIZE.1,
            1,
        );
        let ap_tex = make_texture(
            "smooth aerial perspective lut",
            AERIAL_SIZE,
            AERIAL_SIZE,
            AERIAL_SIZE,
        );
        let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor::default());
        let (t_view, ms_view, sv_view, ap_view, sv_clear_view) = (
            view(&t_tex),
            view(&ms_tex),
            view(&sv_tex),
            view(&ap_tex),
            view(&sv_clear_tex),
        );
        // Zeroed: black spherical harmonics and a black sun until the first frame is recorded.
        let sky_sh = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("smooth sky sh"),
            contents: &[0u8; SKY_SH_BYTES as usize],
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });

        let buffer_entry = wgpu::BindGroupLayoutEntry {
            binding: 9,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let d2 = wgpu::TextureViewDimension::D2;
        let make = |label: &str,
                    entry: &str,
                    layout: &[wgpu::BindGroupLayoutEntry],
                    resources: Vec<(u32, wgpu::BindingResource<'_>)>,
                    groups: (u32, u32, u32)| {
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: layout,
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            let entries: Vec<_> = resources
                .into_iter()
                .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
                .collect();
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &bgl,
                entries: &entries,
            });
            Stage {
                pipeline,
                bind,
                groups,
            }
        };
        let u = || (0, uniform.as_entire_binding());
        let s = || (8, wgpu::BindingResource::Sampler(&sampler));
        let transmittance = make(
            "smooth atmosphere transmittance",
            "cs_transmittance",
            &[uniform_entry(), storage_texture(1, d2)],
            vec![u(), tex(1, &t_view)],
            (TRANSMITTANCE_SIZE.0 / 8, TRANSMITTANCE_SIZE.1 / 8, 1),
        );
        let multi_scatter = make(
            "smooth atmosphere multi-scatter",
            "cs_multiscatter",
            &[
                uniform_entry(),
                sampled_texture(2),
                storage_texture(3, d2),
                sampler_entry(),
            ],
            vec![u(), tex(2, &t_view), tex(3, &ms_view), s()],
            (MULTI_SCATTER_SIZE / 8, MULTI_SCATTER_SIZE / 8, 1),
        );
        let sky_view_stage = make(
            "smooth atmosphere sky view",
            "cs_sky_view",
            &[
                uniform_entry(),
                sampled_texture(2),
                sampled_texture(4),
                sampler_entry(),
                storage_texture(10, d2),
            ],
            vec![
                u(),
                tex(2, &t_view),
                tex(4, &ms_view),
                s(),
                tex(10, &sv_clear_view),
            ],
            (SKY_VIEW_SIZE.0.div_ceil(8), SKY_VIEW_SIZE.1.div_ceil(8), 1),
        );
        let aerial_stage = make(
            "smooth atmosphere aerial perspective",
            "cs_aerial",
            &[
                uniform_entry(),
                sampled_texture(2),
                sampled_texture(4),
                storage_texture(7, wgpu::TextureViewDimension::D3),
                sampler_entry(),
            ],
            vec![
                u(),
                tex(2, &t_view),
                tex(4, &ms_view),
                tex(7, &ap_view),
                s(),
            ],
            (AERIAL_SIZE / 8, AERIAL_SIZE / 8, 1),
        );
        let sh_stage = make(
            "smooth atmosphere sky sh",
            "cs_sky_sh",
            &[
                uniform_entry(),
                sampled_texture(2),
                sampled_texture(6),
                sampler_entry(),
                buffer_entry,
            ],
            vec![
                u(),
                tex(2, &t_view),
                tex(6, &sv_view),
                s(),
                (9, sky_sh.as_entire_binding()),
            ],
            (1, 1, 1),
        );
        Self {
            uniform,
            sampler,
            transmittance_view: t_view,
            sky_view: sv_view,
            sky_clear: sv_clear_view,
            aerial: ap_view,
            sky_sh,
            _textures: vec![t_tex, ms_tex, sv_tex, sv_clear_tex, ap_tex],
            transmittance,
            multi_scatter,
            sky_view_stage,
            aerial_stage,
            sh_stage,
            static_built: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// The transmittance LUT (the cloud pass lights the clouds with it).
    pub(crate) fn transmittance(&self) -> &wgpu::TextureView {
        &self.transmittance_view
    }

    /// The cloudy sky view LUT (written by the cloud pass, sampled by the scene shaders: rgb sky
    /// radiance, a = share of the sun disk the clouds leave).
    pub(crate) fn sky_view(&self) -> &wgpu::TextureView {
        &self.sky_view
    }

    /// The sky view LUT without clouds (the sky pass draws it, the clouds go over it).
    pub(crate) fn sky_clear(&self) -> &wgpu::TextureView {
        &self.sky_clear
    }

    /// The aerial perspective froxel LUT (sampled by the scene shaders).
    pub(crate) fn aerial(&self) -> &wgpu::TextureView {
        &self.aerial
    }

    /// The sampler of both LUTs.
    pub(crate) fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }

    /// The sky spherical harmonics and sun colour buffer.
    pub(crate) fn sky_sh(&self) -> &wgpu::Buffer {
        &self.sky_sh
    }

    /// Uploads the per-frame parameters.
    pub(crate) fn write(&self, queue: &wgpu::Queue, uniform: &AtmosUniform) {
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(uniform));
    }

    /// Records the passes of this frame: the constant LUTs on the first call, then the clear sky
    /// view and the aerial perspective froxels. The sky spherical harmonics follow the cloud dome
    /// ([`AtmosGpu::dispatch_sh`]).
    pub(crate) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        if !self
            .static_built
            .swap(true, std::sync::atomic::Ordering::Relaxed)
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("smooth atmosphere luts"),
                timestamp_writes: None,
            });
            for stage in [&self.transmittance, &self.multi_scatter] {
                dispatch(&mut pass, stage);
            }
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("smooth atmosphere"),
            timestamp_writes: timestamps,
        });
        for stage in [&self.sky_view_stage, &self.aerial_stage] {
            dispatch(&mut pass, stage);
        }
    }

    /// Integrates the (cloudy) sky view into the sky spherical harmonics and measures the sun
    /// colour, inside the caller's compute pass.
    pub(crate) fn dispatch_sh(&self, pass: &mut wgpu::ComputePass<'_>) {
        dispatch(pass, &self.sh_stage);
    }
}

fn tex(binding: u32, view: &wgpu::TextureView) -> (u32, wgpu::BindingResource<'_>) {
    (binding, wgpu::BindingResource::TextureView(view))
}

fn dispatch(pass: &mut wgpu::ComputePass<'_>, stage: &Stage) {
    pass.set_pipeline(&stage.pipeline);
    pass.set_bind_group(0, &stage.bind, &[]);
    pass.dispatch_workgroups(stage.groups.0, stage.groups.1, stage.groups.2);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atmosphere_shader_validates() {
        let module = naga::front::wgsl::parse_str(ATMOS_WGSL).expect("parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validate");
    }

    #[test]
    fn altitude_never_drops_below_two_metres() {
        assert!((altitude_km(185.0) - 0.185).abs() < 1e-6);
        assert!((altitude_km(-30.0) - 0.002).abs() < 1e-6);
    }
}
