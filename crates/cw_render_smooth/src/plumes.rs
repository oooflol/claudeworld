//! Smoke and steam of machines (R10 Stage 1): each plume a leaning, widening cone of drifting
//! puffs marched in the fragment shader (`vs_plume`, `fs_plume` of `smooth_smoke.wgsl`) in the
//! box around it, lit like the smoke of the atmosphere window and stopped at the opaque depth.
//! Without plumes nothing is uploaded or drawn.

use bytemuck::{Pod, Zeroable};
use cw_core::glam::{DVec3, Vec2, Vec3};

/// Most plumes drawn at once (the nearest).
pub const MAX_PLUMES: usize = 16;
/// Vertices of the box around a plume.
const BOX_VERTICES: u32 = 36;
/// Speed the gas rises at, m/s (a warm plume of a few kilowatts).
const RISE_M_S: f32 = 1.1;
/// A plume leans over at most this far, as a share of its height.
const MAX_LEAN: f32 = 0.8;

/// One plume to draw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plume {
    /// Where it leaves the chimney, world metres.
    pub base_m: DVec3,
    /// Radius there, m.
    pub radius_m: f32,
    /// Height at which it is gone, m.
    pub height_m: f32,
    /// Extinction in its middle at the base, 1/m.
    pub density_per_m: f32,
    /// Share of light it scatters: near 1 for steam, small for soot.
    pub albedo: f32,
}

impl Plume {
    fn is_drawn(&self) -> bool {
        let sizes = [self.radius_m, self.height_m, self.density_per_m];
        sizes.iter().all(|v| v.is_finite() && *v > 1.0e-3) && self.base_m.is_finite()
    }
}

/// `struct Plume` of `smooth_smoke.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct PlumeGpu {
    /// Camera-relative foot (m), radius there (m).
    base: [f32; 4],
    /// Lean at the top (x, z) (m), height (m), extinction (1/m).
    shape: [f32; 4],
    /// Albedo, rise speed (m/s), seed, 0.
    look: [f32; 4],
}

/// The nearest plumes in view, farthest first so that they blend in order.
fn plan(
    plumes: &[Plume],
    cam: DVec3,
    wind_m_s: [f32; 2],
    visible: impl Fn(Vec3, Vec3) -> bool,
) -> Vec<PlumeGpu> {
    let mut near: Vec<(f64, PlumeGpu)> = plumes
        .iter()
        .filter(|p| p.is_drawn())
        .filter_map(|p| {
            let rel = (p.base_m - cam).as_vec3();
            let lean = (Vec2::from_array(wind_m_s) / RISE_M_S * 0.25).clamp_length_max(MAX_LEAN);
            let lean = lean * p.height_m;
            let wide =
                Vec3::new(1.0, 0.0, 1.0) * (p.radius_m + 0.3 * p.height_m + 0.3 * p.radius_m);
            let top = rel + Vec3::new(lean.x, p.height_m, lean.y);
            visible(rel.min(top) - wide, rel.max(top) + wide).then(|| {
                // The seed depends on the place, so that no two plumes puff in step.
                let seed = (p.base_m.x * 1.7 + p.base_m.z * 2.3).rem_euclid(64.0) as f32;
                let gpu = PlumeGpu {
                    base: rel.extend(p.radius_m).to_array(),
                    shape: [lean.x, lean.y, p.height_m, p.density_per_m],
                    look: [p.albedo.clamp(0.0, 1.0), RISE_M_S, seed, 0.0],
                };
                (p.base_m.distance_squared(cam), gpu)
            })
        })
        .collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    near.truncate(MAX_PLUMES);
    near.into_iter().rev().map(|(_, g)| g).collect()
}

/// Pipeline, uniform and list of the plumes.
pub(crate) struct PlumeGpuState {
    pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    bind: wgpu::BindGroup,
    plumes: Vec<Plume>,
    drawn: u32,
}

impl PlumeGpuState {
    /// The plume pipeline in the smoke shader `module`, drawing into `target`.
    pub(crate) fn new(
        device: &wgpu::Device,
        module: &wgpu::ShaderModule,
        target: wgpu::ColorTargetState,
        frame_bgl: &wgpu::BindGroupLayout,
        depth_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smooth plumes bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smooth plumes"),
            bind_group_layouts: &[Some(frame_bgl), Some(depth_bgl), Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth plumes"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some("vs_plume"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            // The far sides of the box, so that a plume around the camera is drawn, too.
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Front),
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some("fs_plume"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(target)],
            }),
            multiview_mask: None,
            cache: None,
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smooth plumes"),
            size: (size_of::<PlumeGpu>() * MAX_PLUMES) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smooth plumes"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 3,
                resource: uniform.as_entire_binding(),
            }],
        });
        Self {
            pipeline,
            uniform,
            bind,
            plumes: Vec::new(),
            drawn: 0,
        }
    }

    pub(crate) fn set(&mut self, plumes: &[Plume]) {
        self.plumes.clear();
        self.plumes.extend_from_slice(plumes);
    }

    /// Uploads the plumes in view; returns whether there are any.
    pub(crate) fn prepare(
        &mut self,
        queue: &wgpu::Queue,
        cam: DVec3,
        wind_m_s: [f32; 2],
        enabled: bool,
        visible: impl Fn(Vec3, Vec3) -> bool,
    ) -> bool {
        self.drawn = 0;
        if !enabled || self.plumes.is_empty() {
            return false;
        }
        let gpu = plan(&self.plumes, cam, wind_m_s, visible);
        if !gpu.is_empty() {
            queue.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&gpu));
        }
        self.drawn = gpu.len() as u32;
        self.drawn > 0
    }

    pub(crate) fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        frame: &wgpu::BindGroup,
        depth: &wgpu::BindGroup,
    ) {
        if self.drawn == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, frame, &[]);
        pass.set_bind_group(1, depth, &[]);
        pass.set_bind_group(2, &self.bind, &[]);
        pass.draw(0..BOX_VERTICES, 0..self.drawn);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(z: f64) -> Plume {
        Plume {
            base_m: DVec3::new(500.0, 20.0, z),
            radius_m: 0.1,
            height_m: 3.0,
            density_per_m: 2.0,
            albedo: 0.4,
        }
    }

    #[test]
    fn the_nearest_plumes_in_view_are_drawn_far_ones_first() {
        let cam = DVec3::new(500.0, 20.0, 0.0);
        let mut plumes: Vec<Plume> = (0..MAX_PLUMES + 4).map(|i| at(i as f64)).collect();
        plumes.push(Plume {
            density_per_m: 0.0,
            ..at(1.5)
        });
        plumes.push(Plume {
            height_m: f32::NAN,
            ..at(1.5)
        });
        let gpu = plan(&plumes, cam, [0.0; 2], |_, _| true);
        assert_eq!(gpu.len(), MAX_PLUMES);
        assert_eq!(gpu[0].base[2], MAX_PLUMES as f32 - 1.0);
        assert_eq!(gpu[MAX_PLUMES - 1].base, [0.0, 0.0, 0.0, 0.1]);
        assert!(plan(&plumes, cam, [0.0; 2], |_, _| false).is_empty());
    }

    #[test]
    fn the_wind_leans_a_plume_over_but_never_lays_it_down() {
        let lean = |wind| plan(&[at(0.0)], DVec3::ZERO, wind, |_, _| true)[0].shape;
        assert_eq!(lean([0.0, 0.0])[..2], [0.0, 0.0]);
        let breeze = lean([1.0, 0.0]);
        assert!(breeze[0] > 0.5 && breeze[1] == 0.0);
        let storm = lean([-40.0, 0.0]);
        assert!((storm[0] + MAX_LEAN * 3.0).abs() < 1e-4);
    }
}
