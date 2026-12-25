//! The guides of the in-world sculpting workspace (R9 Stage 1): the work surface with its
//! border and 4- and 8-cell lines, the highlighted voxel under the pointer and the terminals of
//! every port. Built on the CPU each frame as a few hundred quads and lines, drawn over the lit
//! frame and depth tested against it; the terminals also shine through what covers them.
//! Without an overlay nothing is built, uploaded or drawn.

use super::srgb_to_linear;
use crate::trees::Bucket;
use cw_core::glam::{DVec3, Quat, Vec3};
use std::collections::BTreeSet;

const SCULPT_WGSL: &str = include_str!("../../assets/shaders/smooth_sculpt.wgsl");
/// Edge of the workspace in cells.
const DIM: u8 = 32;
/// Display colour (sRGB) of the ports in port order: A red, B blue.
pub const PORT_COLORS_SRGB: [[u8; 3]; 2] = [[255, 48, 40], [40, 120, 255]];
const GUIDE_SRGB: [u8; 3] = [225, 238, 255];
const PLATE_SRGB: [u8; 3] = [16, 22, 30];
const CARVE_SRGB: [u8; 3] = [255, 60, 40];
const OUTLINE_SRGB: [u8; 3] = [255, 255, 255];
/// Height of the corner marks that show where the bounds rise, cells.
const CORNER_MARK_CELLS: f32 = 5.0;

/// A voxel position in the workspace.
pub type SculptCell = [u8; 3];

/// What the pointer would do to a voxel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SculptHighlight {
    /// A voxel of this colour would appear in the cell.
    Add(SculptCell, [u8; 3]),
    /// The voxel would be removed.
    Carve(SculptCell),
    /// The voxel would become (or stop being) a terminal of port `n`.
    Port(SculptCell, usize),
}

/// The workspace guides to draw this frame.
#[derive(Clone, Debug, PartialEq)]
pub struct SculptOverlay {
    /// Centre of the work surface, world metres.
    pub pos_m: DVec3,
    /// Rotation about +y, radians.
    pub yaw_rad: f32,
    /// World length of the 32-cell edge, m.
    pub scale_m: f32,
    /// The voxel under the pointer.
    pub highlight: Option<SculptHighlight>,
    /// Terminal cells of every port, in port order.
    pub terminals: Vec<Vec<SculptCell>>,
}

/// One quad (`width_px == 0`) or line of the pass (`SculptIn` of `smooth_sculpt.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Guide {
    origin: [f32; 3],
    width_px: f32,
    edge_u: [f32; 4],
    edge_v: [f32; 4],
    /// Linear colour and opacity.
    color: [f32; 4],
}

/// The guides of one frame, camera-relative.
#[derive(Clone, Debug, Default, PartialEq)]
struct Guides {
    /// Depth tested against the scene.
    tested: Vec<Guide>,
    /// Drawn over everything (terminals inside or under the component).
    through: Vec<Guide>,
}

/// Maps workspace cells to camera-relative metres.
struct Space {
    origin: Vec3,
    axes: [Vec3; 3],
    /// The eye in cells.
    eye: Vec3,
}

impl Space {
    fn new(o: &SculptOverlay, cam: DVec3) -> Self {
        let cell_m = o.scale_m / f32::from(DIM);
        let q = Quat::from_rotation_y(o.yaw_rad);
        let axes = [Vec3::X, Vec3::Y, Vec3::Z].map(|a| q * a * cell_m);
        let half = 0.5 * f32::from(DIM);
        let rel = (o.pos_m - cam).as_vec3();
        let eye = q.inverse() * -rel / cell_m + Vec3::new(half, 0.0, half);
        Self {
            origin: rel - (axes[0] + axes[2]) * half,
            axes,
            eye,
        }
    }

    fn dir(&self, v: Vec3) -> Vec3 {
        self.axes[0] * v.x + self.axes[1] * v.y + self.axes[2] * v.z
    }

    fn quad(&self, at: Vec3, u: Vec3, v: Vec3, srgb: [u8; 3], alpha: f32) -> Guide {
        let [r, g, b] = srgb.map(srgb_to_linear);
        Guide {
            origin: (self.origin + self.dir(at)).to_array(),
            width_px: 0.0,
            edge_u: self.dir(u).extend(0.0).to_array(),
            edge_v: self.dir(v).extend(0.0).to_array(),
            color: [r, g, b, alpha],
        }
    }

    fn line(&self, a: Vec3, b: Vec3, width_px: f32, srgb: [u8; 3], alpha: f32) -> Guide {
        Guide {
            width_px,
            ..self.quad(a, b - a, Vec3::ZERO, srgb, alpha)
        }
    }
}

/// Fill and outline of a set of cells.
#[derive(Clone, Copy)]
struct ShellStyle {
    fill: ([u8; 3], f32),
    outline: ([u8; 3], f32),
    width_px: f32,
}

/// The faces of `cells` that look at the eye, and the outline around them (no lines between
/// neighbouring cells of the set).
fn shell(space: &Space, cells: &BTreeSet<SculptCell>, style: ShellStyle, out: &mut Vec<Guide>) {
    let inside = |p: [i32; 3]| {
        p.iter().all(|v| (0..i32::from(DIM)).contains(v)) && cells.contains(&p.map(|v| v as u8))
    };
    for c in cells {
        let at = c.map(i32::from);
        for axis in 0..3 {
            for side in [0i32, 1] {
                let mut open = at;
                open[axis] += 2 * side - 1;
                let plane = (at[axis] + side) as f32;
                if inside(open) || (space.eye[axis] - plane) * (2 * side - 1) as f32 <= 0.0 {
                    continue;
                }
                let mut corner = Vec3::from_array(at.map(|v| v as f32));
                corner[axis] = plane;
                let tangents = [(axis + 1) % 3, (axis + 2) % 3];
                let [u, v] = tangents.map(|a| Vec3::AXES[a]);
                let (rgb, alpha) = style.fill;
                out.push(space.quad(corner, u, v, rgb, alpha));
                for (t, along, across) in [(tangents[0], v, u), (tangents[1], u, v)] {
                    for far in [0i32, 1] {
                        let mut next = at;
                        next[t] += 2 * far - 1;
                        if !inside(next) {
                            let a = corner + across * far as f32;
                            let (rgb, alpha) = style.outline;
                            out.push(space.line(a, a + along, style.width_px, rgb, alpha));
                        }
                    }
                }
            }
        }
    }
}

/// The work surface: a faint plate, its border, a line every 4 and 8 cells and the corners.
fn work_surface(space: &Space, out: &mut Vec<Guide>) {
    let n = f32::from(DIM);
    out.push(space.quad(Vec3::ZERO, Vec3::X * n, Vec3::Z * n, PLATE_SRGB, 0.22));
    for i in (0..=DIM).step_by(4) {
        let (k, edge) = (f32::from(i), i == 0 || i == DIM);
        let (width, alpha) = match i {
            _ if edge => (2.2, 0.85),
            _ if i % 8 == 0 => (1.4, 0.42),
            _ => (1.0, 0.2),
        };
        let mut push = |a, b| out.push(space.line(a, b, width, GUIDE_SRGB, alpha));
        push(Vec3::new(k, 0.0, 0.0), Vec3::new(k, 0.0, n));
        push(Vec3::new(0.0, 0.0, k), Vec3::new(n, 0.0, k));
    }
    for (x, z) in [(0.0, 0.0), (n, 0.0), (0.0, n), (n, n)] {
        let foot = Vec3::new(x, 0.0, z);
        let top = foot + Vec3::Y * CORNER_MARK_CELLS;
        out.push(space.line(foot, top, 1.6, GUIDE_SRGB, 0.6));
    }
}

fn port_color(port: usize) -> [u8; 3] {
    PORT_COLORS_SRGB[port % PORT_COLORS_SRGB.len()]
}

fn highlight(space: &Space, h: SculptHighlight, out: &mut Vec<Guide>) {
    let (cell, style) = match h {
        SculptHighlight::Add(c, rgb) => (
            c,
            ShellStyle {
                fill: (rgb, 0.7),
                outline: (OUTLINE_SRGB, 0.95),
                width_px: 2.0,
            },
        ),
        SculptHighlight::Carve(c) => (
            c,
            ShellStyle {
                fill: (CARVE_SRGB, 0.3),
                outline: (CARVE_SRGB, 1.0),
                width_px: 2.6,
            },
        ),
        SculptHighlight::Port(c, port) => (
            c,
            ShellStyle {
                fill: (port_color(port), 0.65),
                outline: (OUTLINE_SRGB, 0.95),
                width_px: 2.4,
            },
        ),
    };
    if cell[1] > 0 {
        // Where the voxel stands over the work surface.
        let foot = Vec3::new(f32::from(cell[0]), 0.0, f32::from(cell[2]));
        out.push(space.quad(foot, Vec3::X, Vec3::Z, style.fill.0, 0.35));
    }
    shell(space, &BTreeSet::from([cell]), style, out);
}

/// Everything to draw for `overlay` seen from `cam`; empty without one.
fn build(overlay: Option<&SculptOverlay>, cam: DVec3) -> Guides {
    let mut g = Guides::default();
    let Some(o) = overlay.filter(|o| o.scale_m.is_finite() && o.scale_m > 0.0) else {
        return g;
    };
    let space = Space::new(o, cam);
    work_surface(&space, &mut g.tested);
    for (port, cells) in o.terminals.iter().enumerate() {
        let cells: BTreeSet<SculptCell> = cells.iter().copied().collect();
        let rgb = port_color(port);
        let style = |fill, outline, width_px| ShellStyle {
            fill: (rgb, fill),
            outline: (rgb, outline),
            width_px,
        };
        shell(&space, &cells, style(0.55, 1.0, 2.0), &mut g.through);
        shell(&space, &cells, style(0.7, 1.0, 2.4), &mut g.tested);
    }
    if let Some(h) = o.highlight {
        highlight(&space, h, &mut g.tested);
    }
    g
}

/// WGSL of the pass.
fn overlay_wgsl(terrain: &str) -> String {
    format!("{terrain}\n{SCULPT_WGSL}")
}

/// The pass.
pub(crate) struct SculptOverlayGpu {
    overlay: Option<SculptOverlay>,
    guides: Bucket,
    /// Instances of the depth-tested draw; the rest shine through.
    tested: u32,
    exposure_bind: wgpu::BindGroup,
    tested_pipeline: wgpu::RenderPipeline,
    through_pipeline: wgpu::RenderPipeline,
}

impl SculptOverlayGpu {
    /// The pass drawing over a frame of `format` whose adapted exposure is in `exposure`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        velocity_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        samples: u32,
        terrain_wgsl: &str,
        frame_bgl: &wgpu::BindGroupLayout,
        exposure: &wgpu::Buffer,
    ) -> Self {
        let label = Some("smooth sculpt overlay");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label,
            source: wgpu::ShaderSource::Wgsl(overlay_wgsl(terrain_wgsl).into()),
        });
        let exposure_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label,
            bind_group_layouts: &[Some(frame_bgl), Some(&exposure_bgl)],
            immediate_size: 0,
        });
        let over = |src_factor| wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::OVER,
        };
        let pipeline = |depth_compare| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label,
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_sculpt"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[wgpu::VertexBufferLayout {
                        array_stride: size_of::<Guide>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Float32x4, 1 => Float32x4, 2 => Float32x4, 3 => Float32x4
                        ],
                    }],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleStrip,
                    ..wgpu::PrimitiveState::default()
                },
                // Reverse Z; the guides never hide anything.
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: depth_format,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(depth_compare),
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
                    entry_point: Some("fs_sculpt"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[
                        // Premultiplied colour; the motion vector is weighted by the opacity.
                        Some(wgpu::ColorTargetState {
                            format,
                            blend: Some(over(wgpu::BlendFactor::One)),
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: velocity_format,
                            blend: Some(over(wgpu::BlendFactor::SrcAlpha)),
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                    ],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        Self {
            overlay: None,
            guides: Bucket::default(),
            tested: 0,
            exposure_bind: device.create_bind_group(&wgpu::BindGroupDescriptor {
                label,
                layout: &exposure_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: exposure.as_entire_binding(),
                }],
            }),
            tested_pipeline: pipeline(wgpu::CompareFunction::Greater),
            through_pipeline: pipeline(wgpu::CompareFunction::Always),
        }
    }

    /// Replaces the overlay of the next frames.
    pub(crate) fn set(&mut self, overlay: Option<SculptOverlay>) {
        self.overlay = overlay;
    }

    /// Whether there is anything to draw.
    pub(crate) fn active(&self) -> bool {
        self.overlay.is_some()
    }

    /// Builds and uploads this frame's guides (nothing at all without an overlay).
    pub(crate) fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, cam: DVec3) {
        if !self.active() {
            return;
        }
        let mut g = build(self.overlay.as_ref(), cam);
        self.tested = g.tested.len() as u32;
        g.tested.append(&mut g.through);
        self.guides.upload_bytes(
            device,
            queue,
            bytemuck::cast_slice(&g.tested),
            g.tested.len(),
            size_of::<Guide>(),
        );
    }

    /// GPU bytes held.
    pub(crate) fn bytes(&self) -> u64 {
        self.guides.bytes()
    }

    /// Draws the guides into the lit frame.
    pub(crate) fn draw(&self, pass: &mut wgpu::RenderPass<'_>, frame_bind: &wgpu::BindGroup) {
        let Some(buffer) = self.guides.buffer.as_ref().filter(|_| self.active()) else {
            return;
        };
        pass.set_bind_group(0, frame_bind, &[]);
        pass.set_bind_group(1, &self.exposure_bind, &[]);
        pass.set_vertex_buffer(0, buffer.slice(..));
        pass.set_pipeline(&self.through_pipeline);
        pass.draw(0..4, self.tested..self.guides.len);
        pass.set_pipeline(&self.tested_pipeline);
        pass.draw(0..4, 0..self.tested);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn overlay(highlight: Option<SculptHighlight>) -> SculptOverlay {
        SculptOverlay {
            pos_m: DVec3::new(100.0, 12.0, -40.0),
            yaw_rad: 0.0,
            scale_m: 0.32,
            highlight,
            terminals: Vec::new(),
        }
    }

    /// In front (-z), to the right (+x) and above.
    const EYE: DVec3 = DVec3::new(100.6, 12.6, -41.0);

    #[test]
    fn the_overlay_shader_validates() {
        let src = overlay_wgsl(include_str!("../../assets/shaders/smooth_terrain.wgsl"));
        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{e}"));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
    }

    #[test]
    fn no_overlay_builds_nothing() {
        assert_eq!(build(None, EYE), Guides::default());
        let mut flat = overlay(None);
        flat.scale_m = 0.0;
        assert_eq!(build(Some(&flat), EYE), Guides::default());
    }

    #[test]
    fn a_ghost_voxel_shows_its_three_visible_faces_where_the_cell_is() {
        let bare = build(Some(&overlay(None)), EYE).tested.len();
        let ghost = SculptHighlight::Add([16, 0, 16], [184, 115, 51]);
        let g = build(Some(&overlay(Some(ghost))), EYE);
        assert!(g.through.is_empty());
        let added = &g.tested[bare..];
        let (faces, lines): (Vec<&Guide>, Vec<&Guide>) =
            added.iter().partition(|g| g.width_px == 0.0);
        assert_eq!((faces.len(), lines.len()), (3, 12));
        for f in faces {
            let p = EYE + Vec3::from_array(f.origin).as_dvec3();
            let d = p - DVec3::new(100.0, 12.0, -40.0);
            assert!(d.abs().max_element() <= 0.0101, "{d:?}");
            let edge_m = Vec3::from_slice(&f.edge_u[..3]).length();
            assert!((edge_m - 0.01).abs() < 1e-5);
        }
        // Over the work surface its footprint is drawn as well.
        let high = SculptHighlight::Carve([16, 9, 16]);
        let g = build(Some(&overlay(Some(high))), EYE);
        assert_eq!(g.tested.len() - bare, 16);
    }

    #[test]
    fn terminals_shine_through_as_one_outline_per_port() {
        let mut o = overlay(None);
        o.terminals = vec![vec![[2, 0, 15], [3, 0, 15]], vec![[28, 0, 15]]];
        let g = build(Some(&o), EYE);
        let red = PORT_COLORS_SRGB[0].map(srgb_to_linear);
        let of_a: Vec<&Guide> = g.through.iter().filter(|g| g.color[..3] == red).collect();
        // Two cells side by side: top 2, front 2, right end 1 face; no line between the cells.
        let faces = of_a.iter().filter(|g| g.width_px == 0.0).count();
        assert_eq!((faces, of_a.len() - faces), (5, 6 + 6 + 4));
        let blue = PORT_COLORS_SRGB[1].map(srgb_to_linear);
        assert!(g.through.iter().any(|g| g.color[..3] == blue));
    }
}
