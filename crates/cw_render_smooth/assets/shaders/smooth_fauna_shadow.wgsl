// Depth-only pass of the fauna in the two nearest shadow cascades (same vertex and instance
// layout and bone palettes as smooth_fauna.wgsl).

struct FaCascade {
    view_proj: mat4x4<f32>,
}

@group(0) @binding(0) var<uniform> fa_cascade: FaCascade;
@group(1) @binding(0) var<storage, read> fauna_bones: array<vec4<f32>>;

const FAUNA_BONES: u32 = 18u;

fn fauna_apply(bone: u32, p: vec4<f32>) -> vec3<f32> {
    let i = bone * 3u;
    return vec3<f32>(dot(fauna_bones[i], p), dot(fauna_bones[i + 1u], p), dot(fauna_bones[i + 2u], p));
}

@vertex
fn vs_fauna_shadow(
    @location(0) pos: vec3<f32>,
    @location(3) skin: u32,
    @location(4) slot: u32,
) -> @builtin(position) vec4<f32> {
    let base = slot * (2u * FAUNA_BONES);
    let p = vec4<f32>(pos, 1.0);
    let w = f32((skin >> 16u) & 255u) / 255.0;
    let rel = mix(fauna_apply(base + (skin & 255u), p), fauna_apply(base + ((skin >> 8u) & 255u), p), w);
    return fa_cascade.view_proj * vec4<f32>(rel, 1.0);
}
