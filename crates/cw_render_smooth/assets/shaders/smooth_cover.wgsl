// Instanced ground cover (grass tufts, wildflowers, ferns). Appended to the terrain, deform and
// tree shaders, so it shares their lighting (sun, cascaded shadows, aerial perspective) through
// `tree_shade`. Plants lean with the travelling wind gusts and flutter, part around bend actors
// (player, animals); from 45 m only ~25 % stay (grown 1.3x into sparse clumps) and they shrink
// away by 80 m, where the terrain's grass-carpet shading takes over.

struct CoverIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    // x = height fraction, y = part (0 blade or stem, 1 blossom card, 2 cattail head), z = position
    // across the blade (-1..1) or card u, w = card v
    @location(2) data: vec4<f32>,
    // world position of the base, scale
    @location(3) ip: vec4<f32>,
    // linear colour, yaw
    @location(4) ic: vec4<f32>,
    // level of detail: rank, strip half width (m), width gain at the half and the quarter level
    @location(5) lod: vec4<f32>,
}

struct CoverVs {
    @builtin(position) pos: vec4<f32>,
    @location(0) rel: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) data: vec4<f32>,
    @location(3) color: vec3<f32>,
    @location(4) @interpolate(flat) id: u32,
    @location(5) prev_clip: vec4<f32>,
    // Snow lying at the plant's base, 0..1.
    @location(6) snow: f32,
}

// Keep in sync with ground_cover.rs.
const COVER_THIN_START_M: f32 = 45.0;
const COVER_THIN_FULL_M: f32 = 56.0;
const COVER_FADE_START_M: f32 = 66.0;
const COVER_FADE_END_M: f32 = 80.0;
const COVER_THIN_KEEP: f32 = 0.25;
const COVER_FAR_GROWTH: f32 = 1.3;
// Distance bands (m) over which a plant drops to half and to a quarter of its blades.
const COVER_LOD_HALF_M: vec2<f32> = vec2<f32>(8.0, 10.0);
const COVER_LOD_QUARTER_M: vec2<f32> = vec2<f32>(16.0, 18.0);
// Lean of a plant at full wind load, per unit of scale at the tip (falls off with the square of
// the height fraction).
const COVER_SWAY_M: f32 = 0.16;
// Ground cover translucency (thin blades and petals).
const COVER_TRANSLUCENCY: f32 = 0.8;

// Snow lying at the base of a plant (on flat ground).
fn cover_snow(v: CoverIn) -> f32 {
    if (!weather_on(v.ip.y)) {
        return 0.0;
    }
    return snow_amount(v.ip.xyz, 1.0);
}

// Camera-relative position of a vertex in the wind `w`, pushed by the bend actors by `push`
// (`bend_push` at the base, computed once per vertex). Deep snow buries the plant (it shrinks
// into the snow), and blossoms close out of season (autumn and winter).
fn cover_place(v: CoverIn, w: Wind, push: vec2<f32>, snow: f32) -> vec3<f32> {
    let base = v.ip.xyz - frame.cam_pos.xyz;
    let dist = length(base);
    // Deterministic thinning rank from the yaw (the CPU uses the same), scaled out smoothly as
    // the surviving share drops so no tuft pops.
    let rank = fract(v.ic.w * 17.31);
    let keep = mix(1.0, COVER_THIN_KEEP, smoothstep(COVER_THIN_START_M, COVER_THIN_FULL_M, dist));
    let thin = clamp((keep - rank) * 8.0, 0.0, 1.0);
    let grow = mix(1.0, COVER_FAR_GROWTH, smoothstep(COVER_THIN_START_M, COVER_THIN_FULL_M, dist));
    let fade = thin * grow * (1.0 - smoothstep(COVER_FADE_START_M, COVER_FADE_END_M, dist));
    let scale = v.ip.w * fade * (1.0 - 0.8 * smoothstep(0.4, 1.0, snow));
    // Level of detail: as the kept share of blades drops past a blade's rank it shrinks to the
    // base; the survivors widen across their width (the strip side is up x normal).
    let t_half = smoothstep(COVER_LOD_HALF_M.x, COVER_LOD_HALF_M.y, dist);
    let t_quarter = smoothstep(COVER_LOD_QUARTER_M.x, COVER_LOD_QUARTER_M.y, dist);
    let share = mix(mix(1.0, 0.5, t_half), 0.25, t_quarter);
    let blade = clamp((share - v.lod.x) * 8.0, 0.0, 1.0);
    let gain = mix(mix(1.0, v.lod.z, t_half), v.lod.w, t_quarter);
    let side = cross(vec3<f32>(0.0, 1.0, 0.0), v.normal);
    var p = (v.pos + side * (v.data.z * v.lod.y * (gain - 1.0))) * blade;
    if (v.data.y > 0.5 && v.data.y < 1.5) {
        p *= clamp(1.0 - env.season.w - 0.7 * env.season.z, 0.0, 1.0);
    }
    var local = tree_rotate_y(p * scale, v.ic.w);
    let foot_h = max(local.y, 0.0);
    // Wind: a lean with the travelling gusts plus a quicker flutter across the wind, growing with
    // the square of the height.
    let h = v.data.x;
    let ph = dot(v.ip.xz, vec2<f32>(0.71, 0.43));
    let gust = wind_gust(w, v.ip.xz);
    let flutter = sin(w.time_s * 6.1 + ph * 3.1 + h * 2.0) * (0.3 + 0.7 * gust) * min(wind_load(w) + 0.3, 1.5);
    let amp = COVER_SWAY_M * scale * h * h;
    let lean = wind_lean(w, v.ip.xz) * amp;
    let sway = w.dir * lean + vec2<f32>(-w.dir.y, w.dir.x) * (0.3 * flutter * amp);
    local += vec3<f32>(sway.x, -0.25 * lean * h, sway.y);
    // Parting around the player and the animals.
    local += bend_offset(push, foot_h, 1.0);
    return base + local;
}

@vertex
fn vs_cover(v: CoverIn) -> CoverVs {
    let push = bend_push(v.ip.xyz - frame.cam_pos.xyz);
    let snow = cover_snow(v);
    let rel = cover_place(v, frame_wind(0.0), push, snow);
    var out: CoverVs;
    out.pos = frame.view_proj * vec4<f32>(rel, 1.0);
    out.rel = rel;
    out.normal = tree_rotate_y(v.normal, v.ic.w);
    out.data = v.data;
    out.id = bitcast<u32>(v.ip.x * 13.0 + v.ip.z * 7.0);
    out.color = season_foliage(v.ic.xyz, SEASON_GRASS, tree_hash(out.id));
    out.snow = snow;
    // Exact sway motion: the same vertex one wind step ago, in this frame's camera space.
    out.prev_clip = frame.prev_view_proj * vec4<f32>(cover_place(v, frame_wind(wind_step_s()), push, snow), 1.0);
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
    if (in.data.y > 1.5) {
        // Cattail head: dark velvety brown, lighter where the pollen dusts the tip.
        albedo = vec3<f32>(0.10, 0.055, 0.03) * (0.8 + 0.4 * tree_hash(seed * 31u));
        n = normalize(n + vec3<f32>(0.0, 0.5, 0.0));
        tint = 0.7;
    } else if (in.data.y > 0.5) {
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
    // Snow dusts the plant, most at the tips that stick out of it.
    albedo = mix(albedo, SNOW_ALBEDO, in.snow * mix(0.35, 0.85, h));
    return tree_out(in.rel, n, albedo, true, COVER_TRANSLUCENCY, tint, motion_vector(in.pos, in.prev_clip));
}
