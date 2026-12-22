// Instanced ground cover (grass tufts, wildflowers, ferns). Appended to the terrain, deform and
// tree shaders, so it shares their lighting (sun, cascaded shadows, aerial perspective) through
// `tree_shade`. Plants sway with the animation time and shrink away between 38 m and 55 m.

struct CoverIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    // x = height fraction, y = part (0 blade or stem, 1 blossom card), z = position across the
    // blade (-1..1) or card u, w = card v
    @location(2) data: vec4<f32>,
    // world position of the base, scale
    @location(3) ip: vec4<f32>,
    // linear colour, yaw
    @location(4) ic: vec4<f32>,
}

struct CoverVs {
    @builtin(position) pos: vec4<f32>,
    @location(0) rel: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) data: vec4<f32>,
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

// Flower card coverage at card coordinates `c` in [-1, 1]^2: 5 to 8 radial petals (the count
// comes from the plant) around a round centre. Returns x = alpha, y = 0 petal .. 1 pollen centre.
fn flower_card(c: vec2<f32>, petals: f32) -> vec2<f32> {
    let r = length(c);
    let a = atan2(c.y, c.x);
    let lobe = 0.5 + 0.5 * cos(a * petals);
    // Petal outline: wide rounded lobes narrowing towards the centre.
    let edge = mix(0.50, 0.98, pow(lobe, 0.7));
    let alpha = 1.0 - smoothstep(edge - 0.03, edge, r);
    let centre = 1.0 - smoothstep(0.17, 0.22, r);
    return vec2<f32>(max(alpha, centre), centre);
}

@fragment
fn fs_cover(in: CoverVs) -> Opaque {
    g_frag_xy = in.pos.xy;
    let h = in.data.x;
    let seed = in.id;
    var n = normalize(in.normal);
    if (dot(n, in.rel) > 0.0) {
        n = -n;
    }
    var albedo: vec3<f32>;
    var tint = 1.0;
    if (in.data.y > 0.5) {
        // Blossom card: alpha-tested petals with a warm pollen centre.
        let petals = 5.0 + f32((seed >> 3u) % 4u);
        let fc = flower_card(vec2<f32>(in.data.z, in.data.w), petals);
        if (fc.x < 0.5 + 0.12 * (ign(in.pos.xy) - 0.5)) {
            discard;
        }
        let k = seed % 4u;
        var petal = vec3<f32>(0.95, 0.92, 0.85);
        if (k == 1u) { petal = vec3<f32>(0.95, 0.75, 0.10); }
        if (k == 2u) { petal = vec3<f32>(0.62, 0.35, 0.80); }
        if (k == 3u) { petal = vec3<f32>(0.90, 0.30, 0.38); }
        // Petals fade towards a paler base and carry faint veins; the centre is pollen yellow.
        let rr = length(vec2<f32>(in.data.z, in.data.w));
        let vein = 0.93 + 0.07 * cos(atan2(in.data.w, in.data.z) * petals * 3.0);
        petal = mix(petal * 1.1, petal * 0.8, smoothstep(0.2, 0.9, rr)) * vein;
        albedo = mix(petal, vec3<f32>(0.95, 0.62, 0.06), fc.y);
        n = normalize(n + vec3<f32>(0.0, 0.6, 0.0));
    } else {
        // Blades: the normal bends across the blade width so each catches a curved highlight.
        let side = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), n) + vec3<f32>(1.0e-4, 0.0, 0.0));
        n = normalize(n + side * (in.data.z * 0.55));
        n = normalize(n + vec3<f32>(0.0, 0.7, 0.0));
        // Dark at the root (the GTAO adds the contact shadow), bright at the tip.
        albedo = in.color * mix(0.25, 1.08, pow(h, 0.8));
        // Per-blade colour jitter: some dry golden tips, a few straw coloured dead blades.
        let j = tree_hash(seed * 7919u);
        let lum = dot(albedo, vec3<f32>(0.3, 0.6, 0.1));
        if (j < 0.08) {
            albedo = mix(albedo, vec3<f32>(0.62, 0.50, 0.14) * (lum * 2.4 + 0.02), smoothstep(0.45, 0.95, h) * 0.8);
        } else if (j < 0.11) {
            albedo = mix(albedo, vec3<f32>(0.50, 0.40, 0.17) * (lum * 2.2 + 0.03), 0.85);
        }
        tint = mix(0.6, 1.0, h);
    }
    return tree_out(in.rel, n, albedo, true, tint, motion_vector(in.pos, in.prev_clip));
}
