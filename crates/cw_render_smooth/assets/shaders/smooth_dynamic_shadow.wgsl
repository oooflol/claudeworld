// Depth-only pass of one shadow cascade for the dynamic boxes (same instance layout as
// smooth_dynamic.wgsl).

struct DynCascade {
    view_proj: mat4x4<f32>,
}

@group(0) @binding(0) var<uniform> dyn_cascade: DynCascade;

fn dyn_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

@vertex
fn vs_dyn_shadow(
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) centre: vec4<f32>,
    @location(3) half_ext: vec4<f32>,
    @location(4) rot: vec4<f32>,
) -> @builtin(position) vec4<f32> {
    let rel = centre.xyz + dyn_rotate(rot, pos * half_ext.xyz);
    return dyn_cascade.view_proj * vec4<f32>(rel, 1.0);
}
