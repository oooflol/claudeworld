// Dynamic boxes: instanced oriented boxes (falling grains, rigid-body debris) rasterised into the
// primary-ray G-buffer after the ray march. Every box is a proxy cube (36 vertices, no vertex
// buffer); the fragment shader intersects the exact (jittered) pixel ray with the oriented box,
// which gives the same hit distance and normal the ray marcher would produce, so lighting, shadows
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

struct DynBox {
    // xyz: centre in voxels (volume-relative), w: bit cast material id.
    center_mat: vec4<f32>,
    // xyz: half extents in voxels, w: bit cast stable box id.
    half_id: vec4<f32>,
    // Orientation quaternion (x, y, z, w), local to world.
    rot: vec4<f32>,
    // xyz: centre displacement since the previous frame in voxels.
    motion: vec4<f32>,
    // xyz: rotation since the previous frame as an axis-angle vector (radians, world space).
    spin: vec4<f32>,
}

@group(1) @binding(0) var<storage, read> boxes: array<DynBox>;
@group(1) @binding(1) var terrain_depth: texture_2d<f32>;

// Slack added to the proxy cube so rounding never clips the silhouette; the fragment shader
// discards what the exact test rejects.
const PROXY_PAD: f32 = 1.01;
const JITTER_AMOUNT: f32 = 0.06;
// Hit distance (voxels) to [0, 1): monotonic and precise at both ends (log2(1e5) < 24).
const DEPTH_LOG_SCALE: f32 = 1.0 / 24.0;

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn quat_rotate_inv(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return quat_rotate(vec4<f32>(-q.xyz, q.w), v);
}

// Rotates `v` about the axis-angle vector `k` (Rodrigues).
fn rotate_axis_angle(k: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    let angle = length(k);
    if (angle < 1.0e-7) {
        return v;
    }
    let axis = k / angle;
    let c = cos(angle);
    return v * c + cross(axis, v) * sin(angle) + axis * dot(axis, v) * (1.0 - c);
}

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) inst: u32,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    let b = boxes[ii];
    // Cube corner of vertex `vi`: face = vi / 6 (axis = face >> 1, sign from bit 0), the six
    // vertices of a face are the two triangles of its quad.
    let face = vi / 6u;
    let k = vi % 6u;
    var quad = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u);
    let c = quad[k];
    let u = f32(c & 1u) * 2.0 - 1.0;
    let v = f32(c >> 1u) * 2.0 - 1.0;
    let axis = face >> 1u;
    let s = select(1.0, -1.0, (face & 1u) == 1u);
    var corner = vec3<f32>(u, v, s);
    if (axis == 0u) {
        corner = vec3<f32>(s, u, v);
    } else if (axis == 1u) {
        corner = vec3<f32>(v, s, u);
    }
    let local = corner * b.half_id.xyz * PROXY_PAD;
    let rel = b.center_mat.xyz + quat_rotate(b.rot, local) - frame.camera_pos.xyz;

    // Projection written from the columns of inv_view_proj (right * tan_x, up * tan_y, forward):
    // z = distance along forward, ndc = (dot(rel, col0) / |col0|^2, dot(rel, col1) / |col1|^2) / z.
    let c0 = frame.inv_view_proj[0].xyz;
    let c1 = frame.inv_view_proj[1].xyz;
    let fwd = frame.inv_view_proj[2].xyz;
    let z = dot(rel, fwd);
    var ndc = vec2<f32>(dot(rel, c0) / dot(c0, c0), dot(rel, c1) / dot(c1, c1)) / max(z, 1.0e-6);
    // The primary rays are jittered by `frame.jitter` pixels; shift the geometry the opposite way
    // so that the rasteriser's pixel centres see exactly the jittered rays.
    let size = vec2<f32>(frame.screen.xy);
    ndc += vec2<f32>(-frame.jitter.x, frame.jitter.y) * 2.0 / size;
    var out: VsOut;
    // Clip z is a constant half of w: the fragment shader writes the depth.
    out.pos = vec4<f32>(ndc * z, 0.5 * z, z);
    out.inst = ii;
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
    let prev_w = (center - b.motion.xyz) + rotate_axis_angle(-b.spin.xyz, rel);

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
