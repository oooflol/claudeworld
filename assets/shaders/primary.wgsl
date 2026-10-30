// Primary rays: one thread per internal-resolution pixel, writes the G-buffer.
//
//   gb_depth: hit distance in metres, or -1 for sky.
//   gb_voxel: xyz = volume-relative hit voxel, w = material | flags | (normal_code << 16). Hits on
//             the plan height field (FAR_FLAG) store the smooth normal as bit cast floats in xyz.
//   gb_steps: number of traversal steps (debug heat map).
//
// normal_code: 0 +x, 1 -x, 2 +y, 3 -y, 4 +z, 5 -z.

@group(1) @binding(0) var gb_depth: texture_storage_2d<r32float, write>;
@group(1) @binding(1) var gb_voxel: texture_storage_2d<rgba32sint, write>;
@group(1) @binding(2) var gb_steps: texture_storage_2d<r32uint, write>;

fn normal_code(n: vec3<i32>) -> u32 {
    if (n.x != 0) { return select(1u, 0u, n.x > 0); }
    if (n.y != 0) { return select(3u, 2u, n.y > 0); }
    return select(5u, 4u, n.z > 0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = frame.screen.xy;
    if (gid.x >= size.x || gid.y >= size.y) {
        return;
    }
    // Sub-pixel jitter (TAA); the lighting and resolve passes use the same offset.
    let ndc = vec2<f32>(
        (f32(gid.x) + 0.5 + frame.jitter.x) / f32(size.x) * 2.0 - 1.0,
        1.0 - (f32(gid.y) + 0.5 + frame.jitter.y) / f32(size.y) * 2.0,
    );
    let d = ray_dir(ndc);
    let h = trace(frame.camera_pos.xyz, d, 1.0e5, vec4<f32>(frame.lod.xy, 0.0, 256.0));
    let px = vec2<i32>(gid.xy);
    var depth_m = -1.0;
    var packed = vec4<i32>(0);
    if (h.hit) {
        depth_m = h.t * VOXEL_M;
        if ((h.material & FAR_FLAG) != 0u) {
            packed = vec4<i32>(
                bitcast<i32>(r_far_n.x), bitcast<i32>(r_far_n.y), bitcast<i32>(r_far_n.z),
                i32(h.material | (FAR_NORMAL_CODE << 16u)));
        } else {
            packed = vec4<i32>(h.voxel, i32(h.material | (normal_code(h.normal) << 16u)));
        }
    }
    textureStore(gb_depth, px, vec4<f32>(depth_m, 0.0, 0.0, 0.0));
    textureStore(gb_voxel, px, packed);
    textureStore(gb_steps, px, vec4<u32>(h.steps, 0u, 0u, 0u));
}
