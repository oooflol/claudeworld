// Far terrain: rays that found nothing in the voxel window continue over the plan height field
// out to the horizon. One thread per internal pixel; pixels the primary pass already hit return
// at once. The march (far_march in common.wgsl) walks a max-height mip chain of the plan (a 2D
// hierarchical DDA over the dual cells between four plan cell centres): where the ray passes
// above the maximum of a cell it skips the whole cell and tries a coarser level, otherwise it
// refines, and in a finest cell it intersects the bilinear height field exactly (hf_cell in
// common.wgsl).
//
//   gb_depth: read-write; written only for pixels the primary pass left as sky (-1).
//   gb_voxel: xyz = smooth normal (bit cast floats), w = material | FAR_FLAG | (6 << 16).

@group(1) @binding(0) var gb_depth: texture_storage_2d<r32float, read_write>;
@group(1) @binding(1) var gb_voxel: texture_storage_2d<rgba32sint, write>;

const FAR_MAX_DISTANCE_M: f32 = 8000.0;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = frame.screen.xy;
    if (gid.x >= size.x || gid.y >= size.y) {
        return;
    }
    let px = vec2<i32>(gid.xy);
    if (textureLoad(gb_depth, px).x >= 0.0) {
        return;
    }
    let ndc = vec2<f32>(
        (f32(gid.x) + 0.5 + frame.jitter.x) / f32(size.x) * 2.0 - 1.0,
        1.0 - (f32(gid.y) + 0.5 + frame.jitter.y) / f32(size.y) * 2.0,
    );
    let d = ray_dir(ndc);
    let o_w = frame.camera_pos.xyz * VOXEL_M + frame.far_origin.xyz;
    let t_start = window_exit(frame.camera_pos.xyz, d) * VOXEL_M;
    let t = far_march(o_w, d, t_start, FAR_MAX_DISTANCE_M);
    if (t < 0.0) {
        return;
    }
    let mat = far_surface(o_w + d * t, t);
    textureStore(gb_depth, px, vec4<f32>(t, 0.0, 0.0, 0.0));
    textureStore(gb_voxel, px, vec4<i32>(
        bitcast<i32>(r_far_n.x), bitcast<i32>(r_far_n.y), bitcast<i32>(r_far_n.z),
        i32(mat | FAR_FLAG | (FAR_NORMAL_CODE << 16u))));
}
