// Depth-only passes of the scatter casters in the two nearest cascades: solid ones (boulders,
// logs, snags) and leafy ones (woody shrubs, alpha-tested leaf cards). Same instance layout as
// smooth_scatter.wgsl; positions are camera relative.

struct ScCascade {
    view_proj: mat4x4<f32>,
}

@group(0) @binding(0) var<uniform> sc_cascade: ScCascade;
@group(1) @binding(0) var sc_leaf_tex: texture_2d_array<f32>;
@group(1) @binding(1) var sc_leaf_samp: sampler;

struct ScShadowIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) data: vec4<f32>,
    @location(4) ip: vec4<f32>,
    @location(5) iq: vec4<f32>,
    @location(6) ic: vec4<f32>,
    @location(7) ia: vec4<f32>,
    @location(8) ifade: vec4<f32>,
    @location(9) iseason: vec2<f32>,
}

fn sc_shadow_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn sc_shadow_clip(v: ScShadowIn) -> vec4<f32> {
    let dist = length(v.ip.xyz);
    let end = v.ifade.x;
    let fade = 1.0 - smoothstep(end - min(20.0, 0.3 * end), end, dist);
    let rel = v.ip.xyz + sc_shadow_rotate(v.iq, v.pos * (v.ip.w * fade));
    return sc_cascade.view_proj * vec4<f32>(rel, 1.0);
}

@vertex
fn vs_scatter_shadow(v: ScShadowIn) -> @builtin(position) vec4<f32> {
    return sc_shadow_clip(v);
}

struct ScLeafyShadowVs {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    // x = part, y = leaf-card layer
    @location(1) @interpolate(flat) part_style: vec2<f32>,
}

@vertex
fn vs_scatter_shadow_leafy(v: ScShadowIn) -> ScLeafyShadowVs {
    var out: ScLeafyShadowVs;
    out.pos = sc_shadow_clip(v);
    out.uv = v.uv;
    var style = v.data.z;
    if (v.data.x == 2.0 && v.ia.w >= 0.0) {
        style = v.ia.w;
    }
    out.part_style = vec2<f32>(v.data.x, style);
    return out;
}

// Leaf cards cast dappled shadows; the woody stems are solid.
@fragment
fn fs_scatter_shadow_leafy(in: ScLeafyShadowVs) {
    let t = textureSample(sc_leaf_tex, sc_leaf_samp, in.uv, i32(in.part_style.y));
    if (in.part_style.x == 2.0 && t.a < 0.5) {
        discard;
    }
}
