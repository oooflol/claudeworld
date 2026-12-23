// Rigid bodies drawn from their voxels (ADR 0009): Surface Nets meshes of the body voxels in
// body-local metres, posed per body, and the procedural end-grain caps of cut tree bodies.
// Appended to smooth_terrain.wgsl, so bodies are lit exactly like the terrain.

fn vbody_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

struct VBodyVs {
    @builtin(position) pos: vec4<f32>,
    @location(0) rel: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) rough: f32,
    @location(4) ao: f32,
    @location(5) prev_clip: vec4<f32>,
}

// Vertex: body-local position (m), normal, linear albedo and roughness, baked AO.
// Instance: `pa` = camera-relative pivot, `pb` = rotation, `pc` = previous pivot (relative to
// this frame's camera), `pd` = previous rotation.
@vertex
fn vs_vbody(
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) ao: f32,
    @location(4) pa: vec4<f32>,
    @location(5) pb: vec4<f32>,
    @location(6) pc: vec4<f32>,
    @location(7) pd: vec4<f32>,
) -> VBodyVs {
    let rel = pa.xyz + vbody_rotate(pb, pos);
    var out: VBodyVs;
    out.pos = frame.view_proj * vec4<f32>(rel, 1.0);
    out.rel = rel;
    out.normal = vbody_rotate(pb, normal);
    out.color = color.rgb;
    out.rough = color.a;
    out.ao = ao;
    out.prev_clip = frame.prev_view_proj * vec4<f32>(pc.xyz + vbody_rotate(pd, pos), 1.0);
    return out;
}

@fragment
fn fs_vbody(in: VBodyVs) -> Opaque {
    g_frag_xy = in.pos.xy;
    let n = normalize(in.normal);
    let vel = motion_vector(in.pos, in.prev_clip);
    let view = frame.misc.x;
    if (view == 2u) {
        return make_flat(n * 0.5 + 0.5, n, vel);
    }
    if (view == 1u) {
        return make_flat(in.color, n, vel);
    }
    return make_opaque(shade_surface(in.rel, n, n, in.color, in.rough, in.ao), n, vel);
}

// ---- End-grain caps ----

struct CapVs {
    @builtin(position) pos: vec4<f32>,
    @location(0) rel: vec3<f32>,
    @location(1) disc: vec2<f32>,
    @location(2) @interpolate(flat) normal: vec3<f32>,
    @location(3) @interpolate(flat) seed: u32,
    @location(4) @interpolate(flat) wood: vec4<f32>,
    @location(5) @interpolate(flat) bark: vec4<f32>,
    @location(6) @interpolate(flat) radius_m: f32,
    @location(7) prev_clip: vec4<f32>,
}

// Two unit vectors spanning the plane normal to `n`.
fn cap_frame(n: vec3<f32>) -> mat2x3<f32> {
    let a = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.7);
    let t1 = normalize(cross(n, a));
    return mat2x3<f32>(t1, cross(n, t1));
}

// Vertex: unit disc coordinates. Instance: `ca` = camera-relative centre and radius (m), `cb` =
// outward normal and seed (bits), `cc` = previous centre, `cd` = wood albedo and roughness,
// `ce` = bark albedo and the bark's share of the radius.
@vertex
fn vs_cap(
    @location(0) disc: vec2<f32>,
    @location(1) ca: vec4<f32>,
    @location(2) cb: vec4<f32>,
    @location(3) cc: vec4<f32>,
    @location(4) cd: vec4<f32>,
    @location(5) ce: vec4<f32>,
) -> CapVs {
    let f = cap_frame(cb.xyz);
    let off = (f[0] * disc.x + f[1] * disc.y) * ca.w;
    let rel = ca.xyz + off;
    var out: CapVs;
    out.pos = frame.view_proj * vec4<f32>(rel, 1.0);
    out.rel = rel;
    out.disc = disc;
    out.normal = cb.xyz;
    out.seed = bitcast<u32>(cb.w);
    out.wood = cd;
    out.bark = ce;
    out.radius_m = ca.w;
    out.prev_clip = frame.prev_view_proj * vec4<f32>(cc.xyz + off, 1.0);
    return out;
}

fn cap_hash(x: u32) -> f32 {
    var h = x * 0x9E3779B1u;
    h = (h ^ (h >> 15u)) * 0x85EBCA6Bu;
    h = (h ^ (h >> 13u)) * 0xC2B2AE35u;
    h = h ^ (h >> 16u);
    return f32(h & 0xFFFFFFu) / 16777216.0;
}

// Growth rings per metre of radius drawn on a cut (real oak lays down 1 to 5 mm a year; the
// drawn rings are coarser so they read at a few metres).
const CAP_RINGS_PER_M: f32 = 90.0;

@fragment
fn fs_cap(in: CapVs) -> Opaque {
    g_frag_xy = in.pos.xy;
    let r = length(in.disc);
    if (r > 1.0) {
        discard;
    }
    let s = f32(in.seed & 0xFFFFu) * 0.001;
    let ang = atan2(in.disc.y, in.disc.x);
    // Rings wobble a little around the pith (eccentric growth) and are a little irregular.
    let wobble = 0.035 * sin(ang * 3.0 + s) + 0.02 * sin(ang * 7.0 + s * 2.3);
    let rm = (r + wobble * r) * in.radius_m;
    let ring_f = fract(rm * CAP_RINGS_PER_M + 0.3 * sin(rm * 13.0 + s));
    let late = smoothstep(0.55, 0.75, ring_f) * (1.0 - smoothstep(0.8, 0.98, ring_f));
    let heart = 1.0 - smoothstep(0.45, 0.62, r);
    // Radial checks (drying cracks) and the pith.
    let check = smoothstep(0.985, 1.0, cos(ang * 5.0 + s)) * smoothstep(0.25, 0.9, r);
    let pith = 1.0 - smoothstep(0.0, 0.04, r);
    var albedo = in.wood.rgb * mix(1.0, 0.78, heart) * (1.0 - 0.28 * late);
    albedo = albedo * (1.0 - 0.5 * check) * (1.0 - 0.4 * pith);
    albedo = albedo * (0.94 + 0.12 * cap_hash(in.seed));
    if (r > 1.0 - in.bark.w) {
        albedo = in.bark.rgb;
    }
    let n = normalize(in.normal);
    let vel = motion_vector(in.pos, in.prev_clip);
    let view = frame.misc.x;
    if (view == 2u) {
        return make_flat(n * 0.5 + 0.5, n, vel);
    }
    if (view == 1u) {
        return make_flat(albedo, n, vel);
    }
    return make_opaque(shade_surface(in.rel, n, n, albedo, in.wood.a, 1.0), n, vel);
}
