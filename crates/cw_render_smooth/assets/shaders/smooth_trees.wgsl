// Instanced smooth trees. Appended to smooth_terrain.wgsl (frame uniform, shadow map, sky, fog,
// AgX) and smooth_trees_deform.wgsl (per-instance deformation), so trees are lit exactly like
// the terrain: sun + hemisphere ambient + cascaded shadows (the composite pass adds aerial perspective), plus
// foliage wrap lighting, back-lit translucency and per-tree colour variation.

struct TreeVs {
    @builtin(position) pos: vec4<f32>,
    @location(0) rel: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) albedo: vec3<f32>,
    @location(3) tint: f32,
    @location(4) @interpolate(flat) part: f32,
    @location(5) prev_clip: vec4<f32>,
}

fn tree_hash(x: u32) -> f32 {
    var h = x * 0x9E3779B1u;
    h = (h ^ (h >> 15u)) * 0x85EBCA6Bu;
    h = (h ^ (h >> 13u)) * 0xC2B2AE35u;
    h = h ^ (h >> 16u);
    return f32(h & 0xFFFFFFu) / 16777216.0;
}

@vertex
fn vs_tree(v: TreeIn) -> TreeVs {
    let rel = tree_place(v);
    let seed = bitcast<u32>(v.id.w);
    let bright = 0.80 + 0.40 * tree_hash(seed);
    let hue = (tree_hash(seed ^ 0x68E31DA4u) - 0.5) * 0.22;
    let leaf = v.id.xyz * bright * vec3<f32>(1.0 + hue, 1.0, 1.0 - hue);
    let bark = v.ic.xyz * (0.85 + 0.3 * tree_hash(seed ^ 0x1B56C4E9u));
    var out: TreeVs;
    out.pos = frame.view_proj * vec4<f32>(rel, 1.0);
    out.rel = rel;
    out.normal = tree_normal(v);
    out.albedo = select(bark, leaf, v.shade.x >= 0.5);
    out.tint = v.shade.y;
    out.part = v.shade.x;
    // These trees do not sway, so only the camera moves them.
    out.prev_clip = frame.prev_view_proj * vec4<f32>(rel, 1.0);
    return out;
}

@group(1) @binding(0) var leaf_tex: texture_2d_array<f32>;
@group(1) @binding(1) var leaf_samp: sampler;
@group(1) @binding(2) var foliage_normal: texture_2d_array<f32>;
@group(1) @binding(3) var bark_albedo: texture_2d<f32>;
@group(1) @binding(4) var bark_normal: texture_2d<f32>;
@group(1) @binding(5) var bark_samp: sampler;

// Metres of branch per repeat of the bark texture along `v`.
const BARK_TILE_M: f32 = 0.9;

// Perturbs `n` by the tangent-space normal `nm` (+u, +v, out) with a screen-space cotangent
// frame (no tangent vertex attribute): `dp1`/`dp2` are the screen derivatives of the position
// and `duv1`/`duv2` those of the texture coordinates.
fn perturb_normal(n: vec3<f32>, dp1: vec3<f32>, dp2: vec3<f32>, duv1: vec2<f32>, duv2: vec2<f32>, nm: vec3<f32>) -> vec3<f32> {
    let dp2perp = cross(dp2, n);
    let dp1perp = cross(n, dp1);
    let t = dp2perp * duv1.x + dp1perp * duv2.x;
    let b = dp2perp * duv1.y + dp1perp * duv2.y;
    let invmax = inverseSqrt(max(max(dot(t, t), dot(b, b)), 1.0e-20));
    return normalize(t * invmax * nm.x + b * invmax * nm.y + n * nm.z);
}

// Shared lighting of every tree fragment: `n` faces the viewer, `tint` is the ambient shade.
fn tree_shade(rel: vec3<f32>, n: vec3<f32>, albedo: vec3<f32>, foliage: bool, tint: f32) -> Lit {
    let dist = length(rel);
    let d = rel / max(dist, 1.0e-4);
    let view = frame.misc.x;
    if (view == 2u) {
        return Lit(n * 0.5 + 0.5, vec3<f32>(0.0));
    }
    if (view == 1u) {
        return Lit(albedo, vec3<f32>(0.0));
    }

    let sun = frame.sun.xyz;
    let sun_i = frame.sun.w;
    let ndl = dot(n, sun);
    let wrap = select(0.0, 0.45, foliage);
    let diffuse = max((ndl + wrap) / (1.0 + wrap), 0.0);
    var vis = 0.0;
    if ((diffuse > 0.0 || foliage) && sun_i > 0.0) {
        // Look the shadow map up on the sun-facing side of the surface.
        let ns = select(-n, n, ndl >= 0.0);
        vis = sun_visibility(rel, ns, dot(rel, frame.cam_fwd.xyz), abs(ndl)) * cloud_sun_shadow(rel);
    }
    let sun_col = sun_color();
    let ambient = ambient_light(n);
    let shade = clamp(tint, 0.0, 1.2);
    var direct = albedo * (sun_col * (diffuse * sun_i * vis * mix(1.0, shade, 0.4)));

    if (foliage && sun_i > 0.0) {
        // Thin leaves: sunlight transmitted through to a viewer on the other side (albedo squared
        // gives the saturated yellow-green glow, strongest looking towards the sun) and a faint
        // waxy cuticle highlight.
        let cos_vs = max(dot(d, sun), 0.0);
        let trans = clamp((0.25 - ndl) / 1.25, 0.0, 1.0);
        let phase = 0.30 + 0.70 * pow(cos_vs, 3.0);
        direct += albedo * albedo * vec3<f32>(1.15, 1.2, 0.5) * sun_col * (trans * phase * 2.4 * sun_i * vis * shade);
        let hv = normalize(sun - d);
        let ndh = max(dot(n, hv), 0.0);
        direct += sun_col * (pow(ndh, 36.0) * 0.10 * max(ndl, 0.0) * sun_i * vis * shade);
    }

    // Local point lights (fires, furnaces); foliage wraps the light around its edges.
    let ambient_lit = albedo * ambient * shade + point_light_sum(rel, n, albedo, select(0.0, 0.35, foliage)) * shade;
    return Lit(direct, ambient_lit);
}

// The opaque outputs of a tree or cover fragment.
fn tree_out(rel: vec3<f32>, n: vec3<f32>, albedo: vec3<f32>, foliage: bool, tint: f32, vel: vec2<f32>) -> Opaque {
    let l = tree_shade(rel, n, albedo, foliage, tint);
    if (frame.misc.x != 0u) {
        return make_flat(l.direct, n, vel);
    }
    return make_opaque(l, n, vel);
}

@fragment
fn fs_tree(in: TreeVs, @builtin(front_facing) front: bool) -> Opaque {
    g_frag_xy = in.pos.xy;
    var n = normalize(in.normal);
    if (!front) {
        n = -n;
    }
    return tree_out(in.rel, n, in.albedo, in.part >= 0.5, in.tint, motion_vector(in.pos, in.prev_clip));
}

// ---- Botanical trees: species meshes with bark and alpha-tested leaf-sprig cards ----

struct BotVs {
    @builtin(position) pos: vec4<f32>,
    @location(0) rel: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) bark: vec3<f32>,
    @location(4) leaf: vec3<f32>,
    @location(5) @interpolate(flat) kind: vec2<f32>,
    @location(6) tint: f32,
    @location(7) prev_clip: vec4<f32>,
}

@vertex
fn vs_bot(v: BotIn) -> BotVs {
    let rel = bot_place(v, frame.extra.x);
    let seed = bitcast<u32>(v.id.w);
    let bright = 0.82 + 0.36 * tree_hash(seed);
    let hue = (tree_hash(seed ^ 0x68E31DA4u) - 0.5) * 0.22;
    var out: BotVs;
    out.pos = frame.view_proj * vec4<f32>(rel, 1.0);
    out.rel = rel;
    out.normal = tree_rotate_y(normalize(v.normal.xyz), v.ia.w);
    out.uv = v.uv;
    out.bark = v.ic.xyz * (0.85 + 0.3 * tree_hash(seed ^ 0x1B56C4E9u));
    out.leaf = v.id.xyz * bright * vec3<f32>(1.0 + hue, 1.0, 1.0 - hue);
    out.kind = vec2<f32>(v.extra.x, round(v.extra.y * 255.0));
    out.tint = v.extra.z * 1.25;
    // Exact wind motion: the same vertex one animation step ago, in this frame's camera space.
    let prev = bot_place(v, frame.extra.x - frame.taa_info.y);
    out.prev_clip = frame.prev_view_proj * vec4<f32>(prev, 1.0);
    return out;
}

@fragment
fn fs_bot(in: BotVs) -> Opaque {
    return bot_frag(in, false);
}

// The shading of a botanical fragment; `clipped` discards it (outside a felled tree's kept span).
fn bot_frag(in: BotVs, clipped: bool) -> Opaque {
    g_frag_xy = in.pos.xy;
    // Derivatives first: they need uniform control flow.
    let dp1 = dpdx(in.rel);
    let dp2 = dpdy(in.rel);
    let duv1 = dpdx(in.uv);
    let duv2 = dpdy(in.uv);
    let t = textureSample(leaf_tex, leaf_samp, in.uv, i32(in.kind.y));
    let is_leaf = in.kind.x > 0.5;
    // TAA-dithered alpha threshold: leaf edges resolve smoothly under the temporal upscaler.
    if (clipped || (is_leaf && t.a < 0.5 + 0.12 * (ign(in.pos.xy) - 0.5))) {
        discard;
    }
    let dist = length(in.rel);
    let n0 = normalize(in.normal);
    var n = n0;
    var albedo: vec3<f32>;
    if (is_leaf) {
        // Neutral texels take the foliage colour; brown twig texels take the bark colour.
        let woody = clamp((t.r - t.b - 0.05) * 8.0, 0.0, 1.0);
        albedo = mix(in.leaf * t.rgb, in.bark * (t.r * 3.0), woody);
        // Per-leaf tilt, midrib fold and veins, blended softly into the cohesive crown normal.
        let nm = textureSampleGrad(foliage_normal, leaf_samp, in.uv, i32(in.kind.y), duv1, duv2).xyz * 2.0 - 1.0;
        let detail = perturb_normal(n0, dp1, dp2, duv1, duv2, normalize(nm));
        let k = 0.4 * (1.0 - smoothstep(50.0, 110.0, dist));
        n = normalize(mix(n0, detail, k));
    } else {
        // Tileable bark: `u` repeats around the trunk, `v` is metres along the branch.
        let buv = vec2<f32>(in.uv.x, in.uv.y / BARK_TILE_M);
        let g1 = vec2<f32>(duv1.x, duv1.y / BARK_TILE_M);
        let g2 = vec2<f32>(duv2.x, duv2.y / BARK_TILE_M);
        let b = textureSampleGrad(bark_albedo, bark_samp, buv, g1, g2).rgb;
        let nm = textureSampleGrad(bark_normal, bark_samp, buv, g1, g2).xyz * 2.0 - 1.0;
        albedo = in.bark * (b * (1.0 / 0.85));
        let k = 1.0 - smoothstep(35.0, 80.0, dist);
        let detail = perturb_normal(n0, dp1, dp2, g1, g2, normalize(vec3<f32>(nm.xy * k, nm.z)));
        n = detail;
    }
    return tree_out(in.rel, n, albedo, is_leaf, in.tint, motion_vector(in.pos, in.prev_clip));
}

// ---- Felled-tree bodies (ADR 0009) ----

struct BotBodyVs {
    @builtin(position) pos: vec4<f32>,
    @location(0) rel: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) bark: vec3<f32>,
    @location(4) leaf: vec3<f32>,
    @location(5) @interpolate(flat) kind: vec2<f32>,
    @location(6) tint: f32,
    @location(7) prev_clip: vec4<f32>,
    @location(8) model_y: f32,
    @location(9) @interpolate(flat) keep: vec2<f32>,
}

@vertex
fn vs_bot_body(v: BotBodyIn) -> BotBodyVs {
    let local = bot_body_local(v);
    let rel = v.ba.xyz + body_rotate(v.bb, local);
    let seed = bitcast<u32>(v.bg.w);
    let bright = 0.82 + 0.36 * tree_hash(seed);
    let hue = (tree_hash(seed ^ 0x68E31DA4u) - 0.5) * 0.22;
    var out: BotBodyVs;
    out.pos = frame.view_proj * vec4<f32>(rel, 1.0);
    out.rel = rel;
    out.normal = body_rotate(v.bb, tree_rotate_y(normalize(v.normal.xyz), v.be.w));
    out.uv = v.uv;
    out.bark = v.bf.xyz * (0.85 + 0.3 * tree_hash(seed ^ 0x1B56C4E9u));
    out.leaf = v.bg.xyz * bright * vec3<f32>(1.0 + hue, 1.0, 1.0 - hue);
    out.kind = vec2<f32>(v.extra.x, round(v.extra.y * 255.0));
    out.tint = v.extra.z * 1.25;
    // The body's own motion: the same vertex at the previous pose.
    out.prev_clip = frame.prev_view_proj * vec4<f32>(v.bc.xyz + body_rotate(v.bd, local), 1.0);
    out.model_y = v.pos.y;
    out.keep = vec2<f32>(v.bc.w, v.bf.w);
    return out;
}

@fragment
fn fs_bot_body(in: BotBodyVs) -> Opaque {
    var b: BotVs;
    b.pos = in.pos;
    b.rel = in.rel;
    b.normal = in.normal;
    b.uv = in.uv;
    b.bark = in.bark;
    b.leaf = in.leaf;
    b.kind = in.kind;
    b.tint = in.tint;
    b.prev_clip = in.prev_clip;
    return bot_frag(b, in.model_y < in.keep.x || in.model_y > in.keep.y);
}
