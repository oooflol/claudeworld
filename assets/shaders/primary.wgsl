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

// Checkerboard: results of the traced pixels of the tile (depth 1e30 = not traced / outside).
var<workgroup> wg_depth: array<f32, 64>;
var<workgroup> wg_vox: array<vec4<i32>, 64>;
var<workgroup> wg_steps: array<u32, 64>;

const NOT_TRACED: f32 = 1.0e30;

fn cb_eff(d: f32) -> f32 {
    return select(1.0e6, d, d >= 0.0);
}

fn cb_valid(i: u32) -> bool {
    return wg_depth[i] < 1.0e29;
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let size = frame.screen.xy;
    if (frame.jitter.w < 0.5) {
        // Every pixel is traced.
        if (gid.x >= size.x || gid.y >= size.y) {
            return;
        }
        let r = trace_pixel(gid.xy);
        let px = vec2<i32>(gid.xy);
        textureStore(gb_depth, px, vec4<f32>(r.depth, 0.0, 0.0, 0.0));
        textureStore(gb_voxel, px, r.packed);
        textureStore(gb_steps, px, vec4<u32>(r.steps, 0u, 0u, 0u));
        return;
    }
    // Checkerboard: a workgroup covers a 16 x 8 pixel tile but traces only half of it, packed
    // into consecutive threads (a thread masked off in a SIMD group would cost the same as a
    // working one). Thread (lx, ly) traces pixel 2 lx + ((ly + parity) & 1) of its row pair; the
    // parity flips every frame. The other pixel of the pair copies a neighbour.
    let li = lid.y * 8u + lid.x;
    let tr_off = (lid.y + (frame.screen.w & 1u)) & 1u;
    let base = vec2<u32>(wid.x * 16u, wid.y * 8u);
    let own = vec2<u32>(base.x + lid.x * 2u + tr_off, base.y + lid.y);
    let partner = vec2<u32>(base.x + lid.x * 2u + (1u - tr_off), base.y + lid.y);
    let own_inside = own.x < size.x && own.y < size.y;
    var r = PixelResult(NOT_TRACED, vec4<i32>(0), 0u);
    if (own_inside) {
        r = trace_pixel(own);
    }
    wg_depth[li] = r.depth;
    wg_vox[li] = r.packed;
    wg_steps[li] = r.steps;
    workgroupBarrier();
    if (own_inside) {
        let px = vec2<i32>(own);
        textureStore(gb_depth, px, vec4<f32>(r.depth, 0.0, 0.0, 0.0));
        textureStore(gb_voxel, px, r.packed);
        textureStore(gb_steps, px, vec4<u32>(r.steps, 0u, 0u, 0u));
    }
    if (partner.x >= size.x || partner.y >= size.y) {
        return;
    }
    // Neighbours of the partner pixel: the own pixel and the next pair's (left/right), and the
    // threads above and below (up/down).
    let hx = select(lid.x + 1u, lid.x - 1u, tr_off == 1u);
    let h_ok = (tr_off == 1u && lid.x > 0u) || (tr_off == 0u && lid.x < 7u);
    let h_a = li;
    let h_b = lid.y * 8u + hx;
    let hv = h_ok && cb_valid(h_a) && cb_valid(h_b);
    let vv = lid.y > 0u && lid.y < 7u && cb_valid(li - 8u) && cb_valid(li + 8u);
    var a = li;
    var b = li;
    var found = true;
    if (hv && vv) {
        let dh = abs(cb_eff(wg_depth[h_a]) - cb_eff(wg_depth[h_b]));
        let dv = abs(cb_eff(wg_depth[li - 8u]) - cb_eff(wg_depth[li + 8u]));
        if (dh <= dv) { a = h_a; b = h_b; } else { a = li - 8u; b = li + 8u; }
    } else if (hv) {
        a = h_a; b = h_b;
    } else if (vv) {
        a = li - 8u; b = li + 8u;
    } else if (cb_valid(h_a)) {
        a = h_a; b = a;
    } else if (h_ok && cb_valid(h_b)) {
        a = h_b; b = a;
    } else if (lid.y > 0u && cb_valid(li - 8u)) {
        a = li - 8u; b = a;
    } else if (lid.y < 7u && cb_valid(li + 8u)) {
        a = li + 8u; b = a;
    } else {
        found = false;
    }
    var depth_m = -1.0;
    var packed = vec4<i32>(0);
    var steps = 0u;
    if (found) {
        let pick = select(b, a, cb_eff(wg_depth[a]) <= cb_eff(wg_depth[b]));
        depth_m = wg_depth[pick];
        packed = wg_vox[pick];
        steps = wg_steps[pick];
    }
    let ppx = vec2<i32>(partner);
    textureStore(gb_depth, ppx, vec4<f32>(depth_m, 0.0, 0.0, 0.0));
    textureStore(gb_voxel, ppx, packed);
    textureStore(gb_steps, ppx, vec4<u32>(steps, 0u, 0u, 0u));
}

struct PixelResult {
    depth: f32,
    packed: vec4<i32>,
    steps: u32,
}

fn trace_pixel(gid: vec2<u32>) -> PixelResult {
    let size = frame.screen.xy;
    // Sub-pixel jitter (TAA); the lighting and resolve passes use the same offset.
    let ndc = vec2<f32>(
        (f32(gid.x) + 0.5 + frame.jitter.x) / f32(size.x) * 2.0 - 1.0,
        1.0 - (f32(gid.y) + 0.5 + frame.jitter.y) / f32(size.y) * 2.0,
    );
    let d = ray_dir(ndc);
    // Stable per-pixel threshold (interleaved gradient noise) for the dithered LOD switches.
    r_thr = fract(52.9829189 * fract(0.06711056 * f32(gid.x) + 0.00583715 * f32(gid.y)));
    r_micro = frame.far_origin.w > 0.5;
    let h = trace(frame.camera_pos.xyz, d, 1.0e5, vec4<f32>(frame.lod.xy, 0.0, 256.0), frame.lod_mid.xy);
    var depth_m = -1.0;
    var packed = vec4<i32>(0);
    if (h.hit) {
        depth_m = h.t * VOXEL_M;
        if ((h.material & FAR_FLAG) != 0u) {
            packed = vec4<i32>(
                bitcast<i32>(r_far_n.x), bitcast<i32>(r_far_n.y), bitcast<i32>(r_far_n.z),
                i32(h.material | (FAR_NORMAL_CODE << 16u)));
        } else {
            // Bits 24..27: fill code of a liquid voxel (smooth water surface in the lighting pass).
            packed = vec4<i32>(h.voxel, i32(h.material | (normal_code(h.normal) << 16u) | (h.fill << 24u) | (h.micro << 28u)));
        }
    }
    return PixelResult(depth_m, packed, h.steps);
}
