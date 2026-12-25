// The guides of the in-world sculpting workspace (micro_devices/sculpt_overlay.rs), appended to
// smooth_terrain.wgsl for the frame uniform. One instanced draw of four-vertex strips over the
// lit HDR frame: flat quads (cell faces) and lines of constant screen width. Colours are display
// colours: divided by the adapted exposure they look the same by day and by night.

struct SculptExposure {
    v: vec4<f32>,
}
@group(1) @binding(0) var<storage, read> sculpt_exposure: SculptExposure;

// Line widths are given in pixels of a target this high.
const SCULPT_REFERENCE_H: f32 = 1080.0;
// Relative pull of the depth towards the eye (2 mm at 0.6 m), so guides lie on their faces.
const SCULPT_DEPTH_PULL: f32 = 1.004;
// Lines are cut at this view depth, m (the near plane).
const SCULPT_NEAR_M: f32 = 0.1;

struct SculptIn {
    // Camera-relative corner (m) and the line width (px; 0: a quad).
    @location(0) origin_width: vec4<f32>,
    // Edges: a line runs along the first, a quad spans both.
    @location(1) edge_u: vec4<f32>,
    @location(2) edge_v: vec4<f32>,
    @location(3) color: vec4<f32>,
}

struct SculptVs {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) color: vec4<f32>,
    // Signed distance from the line's middle and its half width, px (quads: 0 and 1).
    @location(1) @interpolate(linear) across: f32,
    @location(2) @interpolate(flat) half_px: f32,
    @location(3) prev_clip: vec4<f32>,
}

struct SculptOut {
    @location(0) color: vec4<f32>,
    @location(1) velocity: vec4<f32>,
}

@vertex
fn vs_sculpt(@builtin(vertex_index) vi: u32, s: SculptIn) -> SculptVs {
    let uv = vec2<f32>(f32(vi & 1u), f32(vi >> 1u));
    let origin = s.origin_width.xyz;
    let width = s.origin_width.w;
    var out: SculptVs;
    out.color = vec4<f32>(s.color.rgb / max(sculpt_exposure.v.x, 1e-6), s.color.a);
    out.across = 0.0;
    out.half_px = 1.0;
    var rel = origin + s.edge_u.xyz * uv.x + s.edge_v.xyz * uv.y;
    var clip = frame.view_proj * vec4<f32>(rel, 1.0);
    if (width > 0.0) {
        let end = origin + s.edge_u.xyz;
        var da = dot(origin, frame.cam_fwd.xyz);
        var db = dot(end, frame.cam_fwd.xyz);
        var ta = 0.0;
        var tb = 1.0;
        if (da < SCULPT_NEAR_M && db > SCULPT_NEAR_M) {
            ta = (SCULPT_NEAR_M - da) / (db - da);
        } else if (db < SCULPT_NEAR_M && da > SCULPT_NEAR_M) {
            tb = (SCULPT_NEAR_M - da) / (db - da);
        }
        let a = frame.view_proj * vec4<f32>(origin + s.edge_u.xyz * ta, 1.0);
        let b = frame.view_proj * vec4<f32>(origin + s.edge_u.xyz * tb, 1.0);
        rel = origin + s.edge_u.xyz * mix(ta, tb, uv.x);
        clip = select(a, b, uv.x > 0.5);
        let size = frame.jitter.zw;
        let along = (b.xy / b.w - a.xy / a.w) * size;
        let len = max(length(along), 1e-6);
        let side = vec2<f32>(-along.y, along.x) / len;
        // Half a pixel of soft edge on both sides.
        let half = max(0.5 * width * size.y / SCULPT_REFERENCE_H, 0.5);
        let reach = (uv.y * 2.0 - 1.0) * (half + 0.5);
        clip = vec4<f32>(clip.xy + side * reach * 2.0 / size * clip.w, clip.zw);
        out.across = reach;
        out.half_px = half;
    }
    clip.z *= SCULPT_DEPTH_PULL;
    out.pos = clip;
    // The workspace stands still.
    out.prev_clip = frame.prev_view_proj * vec4<f32>(rel, 1.0);
    return out;
}

@fragment
fn fs_sculpt(in: SculptVs) -> SculptOut {
    let a = in.color.a * clamp(in.half_px + 0.5 - abs(in.across), 0.0, 1.0);
    var out: SculptOut;
    out.color = vec4<f32>(in.color.rgb * a, a);
    out.velocity = vec4<f32>(motion_vector(in.pos, in.prev_clip), 0.0, a);
    return out;
}
