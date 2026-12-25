// Depth-only pass of one shadow cascade for the placed micro-components (same layouts as
// smooth_micro.wgsl).

struct MicroCascade {
    view_proj: mat4x4<f32>,
}

@group(0) @binding(0) var<uniform> micro_cascade: MicroCascade;

fn micro_yaw(sc: vec2<f32>, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(sc.y * v.x + sc.x * v.z, v.y, -sc.x * v.x + sc.y * v.z);
}

@vertex
fn vs_micro_shadow(
    @location(0) pos: vec3<f32>,
    @location(4) ia: vec4<f32>,
    @location(5) ib: vec4<f32>,
) -> @builtin(position) vec4<f32> {
    return micro_cascade.view_proj * vec4<f32>(ia.xyz + micro_yaw(ib.xy, pos * ia.w), 1.0);
}
