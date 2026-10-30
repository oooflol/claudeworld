// Far terrain: rays that found nothing in the voxel window continue over the plan height field
// out to the horizon. One thread per internal pixel; pixels the primary pass already hit return
// at once. The march walks a max-height mip chain of the plan (a 2D hierarchical DDA over the
// dual cells between four plan cell centres): where the ray passes above the maximum of a cell
// it skips the whole cell and tries a coarser level, otherwise it refines, and in a finest cell
// it intersects the bilinear height field exactly (see hf_segment in common.wgsl).
//
//   gb_depth: read-write; written only for pixels the primary pass left as sky (-1).
//   gb_voxel: xyz = smooth normal (bit cast floats), w = material | FAR_FLAG | (6 << 16).

@group(1) @binding(0) var gb_depth: texture_storage_2d<r32float, read_write>;
@group(1) @binding(1) var gb_voxel: texture_storage_2d<rgba32sint, write>;

const FAR_MAX_DISTANCE_M: f32 = 8000.0;
const FAR_MAX_ITERATIONS: i32 = 384;

// Distance (voxels) at which the ray leaves the window box, or 0 if it does not cross it.
fn window_exit(o: vec3<f32>, d: vec3<f32>) -> f32 {
    let inv = safe_inv(d);
    let vdims = vec3<f32>(frame.chunk_dims.xyz) * 32.0;
    let ta = (vec3<f32>(0.0) - o) * inv;
    let tb = (vdims - o) * inv;
    let tlo = min(ta, tb);
    let thi = max(ta, tb);
    let t_enter = max(max(tlo.x, tlo.y), max(tlo.z, 0.0));
    let t_exit = min(min(thi.x, thi.y), thi.z);
    if (t_enter >= t_exit) {
        return 0.0;
    }
    return t_exit;
}

// First hit of the ray (world metres, unit d) with the height field in [t0, t1], or -1.
fn far_march(o: vec3<f32>, d: vec3<f32>, t0: f32, t1: f32) -> f32 {
    let cs = frame.far_b.x;
    let gmax = frame.far_b.w;
    var t = t0;
    if (o.y + d.y * t > gmax) {
        if (d.y >= 0.0) {
            return -1.0;
        }
        t = max(t, (gmax - o.y) / d.y);
    }
    let inv = safe_inv(d);
    let fwd = vec2<f32>(select(0.0, 1.0, d.x > 0.0), select(0.0, 1.0, d.z > 0.0));
    let levels = i32(frame.far_a.z);
    let nodes = vec2<i32>(i32(frame.far_a.x), i32(frame.far_a.y));
    var lvl = min(3, levels - 1);
    for (var it = 0; it < FAR_MAX_ITERATIONS; it++) {
        if (t >= t1) {
            break;
        }
        let p = o + d * t;
        // Dual cell: node coordinate s = x / cs + 0.5, cell k = floor(s); level L covers 2^L cells.
        let k = vec2<i32>(floor(vec2<f32>(p.x, p.z) / cs + vec2<f32>(0.5)));
        let sh = u32(lvl);
        let kl = vec2<i32>(k.x >> sh, k.y >> sh);
        let size = f32(1u << sh);
        let sb = (vec2<f32>(kl) + fwd) * size;
        let xb = (sb - vec2<f32>(0.5)) * cs;
        let tn = (xb - vec2<f32>(o.x, o.z)) * vec2<f32>(inv.x, inv.z);
        var t_exit = min(tn.x, tn.y);
        if (t_exit <= t) {
            t_exit = t + 0.01;
        }
        t_exit = min(t_exit, t1);
        // Level dimensions: ceil((nodes + 1) / 2^L).
        let lw = ((nodes.x + 1) + (1 << sh) - 1) >> sh;
        let lh = ((nodes.y + 1) + (1 << sh) - 1) >> sh;
        let off = frame.far_levels[sh >> 2u][sh & 3u];
        let mx = far_max[off + u32(clamp(kl.y, 0, lh - 1) * lw + clamp(kl.x, 0, lw - 1))];
        let y_out = o.y + d.y * t_exit;
        if (min(p.y, y_out) > mx) {
            t = t_exit + 0.01;
            lvl = min(lvl + 1, levels - 1);
        } else if (lvl > 0) {
            lvl -= 1;
        } else {
            let th = hf_segment(o, d, t, t_exit);
            if (th >= 0.0) {
                return th;
            }
            t = t_exit + 0.01;
        }
    }
    return -1.0;
}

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
    let mat = far_surface(o_w + d * t);
    textureStore(gb_depth, px, vec4<f32>(t, 0.0, 0.0, 0.0));
    textureStore(gb_voxel, px, vec4<i32>(
        bitcast<i32>(r_far_n.x), bitcast<i32>(r_far_n.y), bitcast<i32>(r_far_n.z),
        i32(mat | FAR_FLAG | (FAR_NORMAL_CODE << 16u))));
}
