// Dynamic boxes: instanced oriented boxes (falling grains, rigid-body debris) rasterised into the
// primary-ray G-buffer after the ray march. Every box is a proxy quad (6 vertices, no vertex
// buffer) over its projected bounds (computed by dynamic_bounds.wgsl); the fragment shader
// intersects the exact (jittered) pixel ray with the oriented box, which gives the same hit distance and normal the ray marcher would produce, so lighting, shadows
// and TAA treat boxes like terrain.
//
//   target 0 (r32float):    hit distance in metres (same as gb_depth), terrain depth test below
//   target 1 (rgba32sint):  DYN_FLAG pixel, see common.wgsl (octahedral normal, albedo jitter)
//   target 2 (rgba16float): motion of the surface point since the previous frame in voxels
//                           (current minus previous world position), cleared to zero each frame
//   depth attachment:       ordering among boxes (logarithmic in the hit distance)
//
// The terrain depth comes from a copy of the G-buffer depth taken before this pass (a pass cannot
// read the attachment it writes). Boxes behind terrain are discarded; boxes do not cast shadows.

@group(1) @binding(0) var<storage, read> boxes: array<DynBox>;
@group(1) @binding(1) var terrain_depth: texture_2d<f32>;
// Screen bounds per instance, from dynamic_bounds.wgsl.
@group(1) @binding(2) var<storage, read> bounds: array<vec4<f32>>;

const JITTER_AMOUNT: f32 = 0.06;
// Hit distance (voxels) to [0, 1): monotonic and precise at both ends (log2(1e5) < 24).
const DEPTH_LOG_SCALE: f32 = 1.0 / 24.0;

// Rotates `v` about the unit `axis` by the angle with the given cosine and sine (Rodrigues).
fn rotate_about(axis: vec3<f32>, c: f32, s: f32, v: vec3<f32>) -> vec3<f32> {
    return v * c + cross(axis, v) * s + axis * dot(axis, v) * (1.0 - c);
}

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) inst: u32,
}

// One screen-aligned quad per box over its projected bounds (six vertices per instance instead of
// a 36-vertex cube: far fewer vertices and triangles for the many tiny boxes). The fragment
// shader does the exact ray-box test.
@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    let bb = bounds[ii];
    var out: VsOut;
    out.inst = ii;
    if (bb.x > bb.z) {
        // Not visible: a degenerate quad outside the screen.
        out.pos = vec4<f32>(2.0, 2.0, 0.5, 1.0);
        return out;
    }
    var quad = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u);
    let q = quad[vi];
    let ndc = vec2<f32>(select(bb.x, bb.z, (q & 1u) == 1u), select(bb.y, bb.w, (q >> 1u) == 1u));
    out.pos = vec4<f32>(ndc, 0.5, 1.0);
    return out;
}

struct FsOut {
    @location(0) depth: vec4<f32>,
    @location(1) voxel: vec4<i32>,
    @location(2) motion: vec4<f32>,
    @builtin(frag_depth) frag_depth: f32,
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>, @location(0) @interpolate(flat) inst: u32) -> FsOut {
    let px = vec2<i32>(frag.xy);
    let b = boxes[inst];
    let center = b.center_mat.xyz;
    let half_size = b.half_id.xyz;
    let d = pixel_ray(px);
    let o = frame.camera_pos.xyz;

    // Slab test in box space.
    let ol = quat_rotate_inv(b.rot, o - center);
    let dl = quat_rotate_inv(b.rot, d);
    let inv = safe_inv(dl);
    let t1 = (-half_size - ol) * inv;
    let t2 = (half_size - ol) * inv;
    let tmin = min(t1, t2);
    let tmax = max(t1, t2);
    let t_near = max(max(tmin.x, tmin.y), tmin.z);
    let t_far = min3(tmax);
    // Rays that start inside a box (the camera in debris) see nothing of it.
    if (t_near > t_far || t_near <= 0.0) {
        discard;
    }
    let t_m = t_near * VOXEL_M;
    let terrain = textureLoad(terrain_depth, px, 0).x;
    if (terrain >= 0.0 && t_m >= terrain) {
        discard;
    }

    // Entry face: the axis whose entry time is the latest.
    let ax = argmax3(tmin);
    var nl = vec3<f32>(0.0);
    let sign_l = select(1.0, -1.0, dl[ax] > 0.0);
    nl[ax] = sign_l;
    let n_world = quat_rotate(b.rot, nl);
    let face = ax * 2u + select(1u, 0u, sign_l > 0.0);

    // Albedo variation per voxel-sized cell of the box, stable under movement.
    let hit_l = ol + dl * t_near - nl * 0.01;
    let cell = vec3<i32>(floor(hit_l + half_size));
    let id = bitcast<u32>(b.half_id.w);
    let seed = vec3<i32>(i32(id & 0xFFFFu), i32(id >> 16u), 17);
    let jitter = 1.0 + (hash3(cell + seed) - 0.5) * 2.0 * JITTER_AMOUNT;

    // Motion: where was this surface point one frame ago?
    let hit_w = o + d * t_near;
    let rel = hit_w - center;
    let prev_w = (center - b.motion.xyz) + rotate_about(b.spin.xyz, b.spin.w, -b.motion.w, rel);

    let material = bitcast<u32>(b.center_mat.w);
    let packed_n = pack2x16snorm(oct_encode(n_world));
    var out: FsOut;
    out.depth = vec4<f32>(t_m, 0.0, 0.0, 0.0);
    out.voxel = vec4<i32>(
        bitcast<i32>(packed_n),
        bitcast<i32>(jitter),
        0,
        i32((material & MATERIAL_MASK) | DYN_FLAG | ((DYN_NORMAL_CODE_BASE + face) << 16u)));
    out.motion = vec4<f32>(hit_w - prev_w, 1.0);
    out.frag_depth = clamp(log2(1.0 + t_near) * DEPTH_LOG_SCALE, 0.0, 0.9999);
    return out;
}
