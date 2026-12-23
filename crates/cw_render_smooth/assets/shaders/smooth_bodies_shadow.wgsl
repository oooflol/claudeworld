// Depth-only pass of one shadow cascade for the voxel bodies and the end-grain caps (same
// layouts as smooth_bodies.wgsl).

struct BodyCascade {
    view_proj: mat4x4<f32>,
}

@group(0) @binding(0) var<uniform> body_cascade: BodyCascade;

fn vbody_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

@vertex
fn vs_vbody_shadow(
    @location(0) pos: vec3<f32>,
    @location(4) pa: vec4<f32>,
    @location(5) pb: vec4<f32>,
) -> @builtin(position) vec4<f32> {
    return body_cascade.view_proj * vec4<f32>(pa.xyz + vbody_rotate(pb, pos), 1.0);
}

fn cap_frame(n: vec3<f32>) -> mat2x3<f32> {
    let a = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.7);
    let t1 = normalize(cross(n, a));
    return mat2x3<f32>(t1, cross(n, t1));
}

@vertex
fn vs_cap_shadow(
    @location(0) disc: vec2<f32>,
    @location(1) ca: vec4<f32>,
    @location(2) cb: vec4<f32>,
) -> @builtin(position) vec4<f32> {
    let f = cap_frame(cb.xyz);
    let rel = ca.xyz + (f[0] * disc.x + f[1] * disc.y) * ca.w;
    return body_cascade.view_proj * vec4<f32>(rel, 1.0);
}
