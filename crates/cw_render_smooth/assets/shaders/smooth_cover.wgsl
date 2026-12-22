// Instanced ground cover (grass tufts, wildflowers, ferns). Appended to the terrain, deform and
// tree shaders, so it shares their lighting (sun, cascaded shadows, aerial perspective) through
// `tree_shade`. Plants sway with the animation time and shrink away between 38 m and 55 m.

struct CoverIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    // x = height fraction, y = part (0 blade or stem, 1 blossom)
    @location(2) data: vec2<f32>,
    // world position of the base, scale
    @location(3) ip: vec4<f32>,
    // linear colour, yaw
    @location(4) ic: vec4<f32>,
}

struct CoverVs {
    @builtin(position) pos: vec4<f32>,
    @location(0) rel: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) data: vec2<f32>,
    @location(3) color: vec3<f32>,
    @location(4) @interpolate(flat) id: u32,
    @location(5) prev_clip: vec4<f32>,
}

const COVER_FADE_START_M: f32 = 38.0;
const COVER_FADE_END_M: f32 = 55.0;

// Camera-relative position of a vertex at animation time `t`.
fn cover_place(v: CoverIn, t: f32) -> vec3<f32> {
    let base = v.ip.xyz - frame.cam_pos.xyz;
    let fade = 1.0 - smoothstep(COVER_FADE_START_M, COVER_FADE_END_M, length(base));
    let scale = v.ip.w * fade;
    var local = tree_rotate_y(v.pos * scale, v.ic.w);
    // Wind: a slow gust field plus a quicker flutter, growing with the square of the height.
    let h = v.data.x;
    let ph = dot(v.ip.xz, vec2<f32>(0.71, 0.43));
    let gust = sin(t * 1.7 + ph) * 0.6 + sin(t * 3.3 + ph * 1.9) * 0.4;
    let flutter = sin(t * 6.1 + ph * 3.1 + h * 2.0);
    let amp = 0.07 * scale * h * h;
    local.x += (gust + 0.25 * flutter) * amp;
    local.z += (gust * 0.5 - 0.2 * flutter) * amp;
    return base + local;
}

@vertex
fn vs_cover(v: CoverIn) -> CoverVs {
    let rel = cover_place(v, frame.extra.x);
    var out: CoverVs;
    out.pos = frame.view_proj * vec4<f32>(rel, 1.0);
    out.rel = rel;
    out.normal = tree_rotate_y(v.normal, v.ic.w);
    out.data = v.data;
    out.color = v.ic.xyz;
    out.id = bitcast<u32>(v.ip.x * 13.0 + v.ip.z * 7.0);
    // Exact sway motion: the same vertex one animation step ago, in this frame's camera space.
    out.prev_clip = frame.prev_view_proj * vec4<f32>(cover_place(v, frame.extra.x - frame.taa_info.y), 1.0);
    return out;
}

@fragment
fn fs_cover(in: CoverVs) -> Opaque {
    g_frag_xy = in.pos.xy;
    var n = normalize(in.normal);
    if (dot(n, in.rel) > 0.0) {
        n = -n;
    }
    // Lean the normal upwards so blades light like the ground they grow from.
    n = normalize(n + vec3<f32>(0.0, 0.9, 0.0));
    let h = in.data.x;
    var albedo = in.color * mix(0.55, 1.10, h);
    // Backlit tips: a little sun translucency when looking towards the sun.
    let back = pow(max(dot(normalize(in.rel), frame.sun.xyz), 0.0), 3.0);
    albedo += in.color * vec3<f32>(0.9, 0.8, 0.2) * (0.18 * back * h * h * step(0.0, frame.sun.y));
    if (in.data.y > 0.5) {
        // Blossom heads: a few bright hues picked per plant.
        let k = in.id % 4u;
        var petal = vec3<f32>(0.95, 0.92, 0.85);
        if (k == 1u) { petal = vec3<f32>(0.95, 0.75, 0.10); }
        if (k == 2u) { petal = vec3<f32>(0.62, 0.35, 0.80); }
        if (k == 3u) { petal = vec3<f32>(0.90, 0.30, 0.38); }
        albedo = mix(petal, in.color, 0.25);
    }
    return Opaque(tree_shade(in.rel, n, albedo, true, mix(0.6, 1.0, h)), motion_vector(in.pos, in.prev_clip));
}
