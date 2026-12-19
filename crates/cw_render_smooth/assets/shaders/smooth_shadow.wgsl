// Depth-only pass of one shadow cascade. Positions are chunk-local; the per-chunk offset
// (camera relative, in metres) comes from the instance index. `w = 1` marks the far terrain,
// which is pushed down so it never shadows the voxel terrain it lies under.

struct Cascade {
    view_proj: mat4x4<f32>,
}

@group(0) @binding(0) var<uniform> cascade: Cascade;
@group(1) @binding(0) var<storage, read> offsets: array<vec4<f32>>;

const FAR_DIP_M: f32 = 1.0;

@vertex
fn vs_main(@location(0) pos: vec3<f32>, @builtin(instance_index) instance: u32) -> @builtin(position) vec4<f32> {
    let o = offsets[instance];
    var p = pos + o.xyz;
    if (o.w > 0.5) {
        p.y -= FAR_DIP_M;
    }
    return cascade.view_proj * vec4<f32>(p, 1.0);
}
