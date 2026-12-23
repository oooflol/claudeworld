// Depth-only pass of the scatter casters (boulders, logs, snags) in the two nearest cascades.
// Same instance layout as smooth_scatter.wgsl; positions are camera relative.

struct ScCascade {
    view_proj: mat4x4<f32>,
}

@group(0) @binding(0) var<uniform> sc_cascade: ScCascade;

struct ScShadowIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) data: vec4<f32>,
    @location(4) ip: vec4<f32>,
    @location(5) iq: vec4<f32>,
    @location(6) ic: vec4<f32>,
}

fn sc_shadow_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

@vertex
fn vs_scatter_shadow(v: ScShadowIn) -> @builtin(position) vec4<f32> {
    let dist = length(v.ip.xyz);
    let fade = 1.0 - smoothstep(100.0, 120.0, dist);
    let rel = v.ip.xyz + sc_shadow_rotate(v.iq, v.pos * (v.ip.w * fade));
    return sc_cascade.view_proj * vec4<f32>(rel, 1.0);
}
