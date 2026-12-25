//! The GPU side of the placed micro-components: one mesh per grid key, an instance buffer, a
//! main-pass pipeline (G-buffer targets, lit like the terrain) and a depth-only shadow
//! pipeline for the nearest two cascades.

use super::{
    GLOW_SLOTS, MicroDeviceInstance, MicroDeviceVertex, MicroInstGpu, MicroPlan, device_lights,
    plan,
};
use crate::frustum::Frustum;
use crate::trees::{Bucket, GpuMesh, upload_mesh};
use cw_core::glam::DVec3;
use cw_render::PointLight;
use std::collections::BTreeMap;

const MICRO_WGSL: &str = include_str!("../../assets/shaders/smooth_micro.wgsl");
const MICRO_SHADOW_WGSL: &str = include_str!("../../assets/shaders/smooth_micro_shadow.wgsl");
/// Frames a mesh stays uploaded after its last device is gone.
const CACHE_FRAMES: u64 = 120;

const VERTEX_ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
    0 => Float32x3, 1 => Float32x3, 2 => Float32x4, 3 => Float32x2
];
const INSTANCE_ATTRS: [wgpu::VertexAttribute; 2 + GLOW_SLOTS] = wgpu::vertex_attr_array![
    4 => Float32x4, 5 => Float32x4, 6 => Float32x4, 7 => Float32x4, 8 => Float32x4,
    9 => Float32x4
];

/// WGSL of the main pass: the terrain shader's lighting plus the device entry points.
pub(crate) fn main_wgsl(terrain: &str) -> String {
    format!("{terrain}\n{MICRO_WGSL}")
}

/// WGSL of the shadow pass.
pub(crate) fn shadow_wgsl() -> &'static str {
    MICRO_SHADOW_WGSL
}

struct Cached {
    mesh: GpuMesh,
    used: u64,
}

/// The pass.
pub(crate) struct MicroDevicesGpu {
    devices: Vec<MicroDeviceInstance>,
    lights: Vec<PointLight>,
    cache: BTreeMap<u64, Cached>,
    frame: u64,
    instances: Bucket,
    plan: MicroPlan,
    main_pipeline: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::RenderPipeline,
}

impl MicroDevicesGpu {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        samples: u32,
        terrain_wgsl: &str,
        frame_bgl: &wgpu::BindGroupLayout,
        cascade_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let module = |label: &str, src: String| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };
        let main_module = module("smooth micro devices", main_wgsl(terrain_wgsl));
        let shadow_module = module("smooth micro devices shadow", shadow_wgsl().to_owned());
        let layout = |label: &str, bgl: &wgpu::BindGroupLayout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            })
        };
        let buffers = [
            wgpu::VertexBufferLayout {
                array_stride: size_of::<MicroDeviceVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &VERTEX_ATTRS,
            },
            wgpu::VertexBufferLayout {
                array_stride: size_of::<MicroInstGpu>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &INSTANCE_ATTRS,
            },
        ];
        let targets = crate::renderer::opaque_targets(format);
        let main_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth micro devices"),
            layout: Some(&layout("smooth micro devices", frame_bgl)),
            vertex: wgpu::VertexState {
                module: &main_module,
                entry_point: Some("vs_micro"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &buffers,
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
                module: &main_module,
                entry_point: Some("fs_micro"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &targets,
            }),
            multiview_mask: None,
            cache: None,
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth micro devices shadow"),
            layout: Some(&layout("smooth micro devices shadow", cascade_bgl)),
            vertex: wgpu::VertexState {
                module: &shadow_module,
                entry_point: Some("vs_micro_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &buffers,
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
            fragment: None,
            multiview_mask: None,
            cache: None,
        });
        Self {
            devices: Vec::new(),
            lights: Vec::new(),
            cache: BTreeMap::new(),
            frame: 0,
            instances: Bucket::default(),
            plan: MicroPlan::default(),
            main_pipeline,
            shadow_pipeline,
        }
    }

    /// Replaces the devices of the next frame, uploads the meshes not seen yet, drops those
    /// unused for a while and works out the devices' point lights.
    pub(crate) fn set_devices(&mut self, device: &wgpu::Device, devices: &[MicroDeviceInstance]) {
        self.frame += 1;
        self.devices.clear();
        self.devices.extend_from_slice(devices);
        self.lights = device_lights(devices);
        for d in devices {
            let frame = self.frame;
            let m = &d.mesh;
            self.cache
                .entry(m.key)
                .and_modify(|c| c.used = frame)
                .or_insert_with(|| Cached {
                    mesh: upload_mesh(
                        device,
                        bytemuck::cast_slice(&m.vertices),
                        bytemuck::cast_slice(&m.indices),
                        m.indices.len() as u32,
                        m.triangle_count() as u64,
                        (m.vertices.len() * size_of::<MicroDeviceVertex>() + m.indices.len() * 4)
                            as u64,
                    ),
                    used: frame,
                });
        }
        let frame = self.frame;
        self.cache
            .retain(|_, c| frame.saturating_sub(c.used) <= CACHE_FRAMES);
    }

    /// The point lights of the glowing devices.
    pub(crate) fn lights(&self) -> &[PointLight] {
        &self.lights
    }

    /// Culls the devices and uploads this frame's instances (nothing at all without devices).
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cam: DVec3,
        main: &Frustum,
        cascades: &[Frustum],
    ) {
        if self.devices.is_empty() {
            if !self.plan.is_empty() {
                self.plan = MicroPlan::default();
            }
            return;
        }
        self.plan = plan(&self.devices, cam, main, cascades);
        self.instances.upload_bytes(
            device,
            queue,
            bytemuck::cast_slice(&self.plan.instances),
            self.plan.instances.len(),
            size_of::<MicroInstGpu>(),
        );
    }

    /// Devices handed to the renderer.
    pub(crate) fn total(&self) -> usize {
        self.devices.len()
    }

    /// Devices the main pass draws.
    pub(crate) fn drawn(&self) -> usize {
        self.plan.main.len()
    }

    /// Devices shadow cascade `cascade` draws.
    pub(crate) fn shadow_count(&self, cascade: usize) -> usize {
        self.plan.shadow.get(cascade).map_or(0, Vec::len)
    }

    /// Hash of what shadow cascade `cascade` draws.
    pub(crate) fn shadow_signature(&self, cascade: usize) -> u64 {
        self.plan
            .shadow_signature
            .get(cascade)
            .copied()
            .unwrap_or(0)
    }

    /// GPU bytes of the meshes and the instance buffer.
    pub(crate) fn bytes(&self) -> u64 {
        self.cache.values().map(|c| c.mesh.bytes).sum::<u64>() + self.instances.bytes()
    }

    fn draw(&self, pass: &mut wgpu::RenderPass<'_>, list: &[(u64, u32)]) {
        let Some(instances) = &self.instances.buffer else {
            return;
        };
        for &(key, i) in list {
            if let Some(c) = self.cache.get(&key) {
                c.mesh.draw_with(pass, instances, i..i + 1);
            }
        }
    }

    /// Draws the visible devices into the G-buffer.
    pub(crate) fn draw_main(&self, pass: &mut wgpu::RenderPass<'_>, frame_bind: &wgpu::BindGroup) {
        if self.plan.main.is_empty() {
            return;
        }
        pass.set_pipeline(&self.main_pipeline);
        pass.set_bind_group(0, frame_bind, &[]);
        self.draw(pass, &self.plan.main);
    }

    /// Draws the devices of shadow cascade `cascade` (nothing for the far cascade).
    pub(crate) fn draw_shadow(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        cascade: usize,
        cascade_bind: &wgpu::BindGroup,
    ) {
        let Some(list) = self.plan.shadow.get(cascade).filter(|l| !l.is_empty()) else {
            return;
        };
        pass.set_pipeline(&self.shadow_pipeline);
        pass.set_bind_group(0, cascade_bind, &[]);
        self.draw(pass, list);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn micro_shaders_validate() {
        let terrain = include_str!("../../assets/shaders/smooth_terrain.wgsl");
        for (name, src) in [
            ("micro", main_wgsl(terrain)),
            ("micro shadow", shadow_wgsl().to_owned()),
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
}
