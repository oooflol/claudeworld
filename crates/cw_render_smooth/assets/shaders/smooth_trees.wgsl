// Instanced smooth trees. Appended to smooth_terrain.wgsl (frame uniform, shadow map, sky, fog,
// AgX) and smooth_trees_deform.wgsl (per-instance deformation), so trees are lit exactly like
// the terrain: sun + hemisphere ambient + cascaded shadows (the composite pass adds aerial perspective), plus
// two-sided foliage lighting (wrap diffuse, sky and sun transmitted through thin leaves, a forward
// scattering glow towards the sun), contact darkening at the foot and per-tree colour variation.
// Also holds the wind and bend-actor helpers of every swaying plant (cover, scatter, trees).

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

// ---- Wind and bend actors (vertex stage) ----

// The wind of this frame (`env`), as it was `back_s` seconds earlier (previous vertex positions).
fn frame_wind(back_s: f32) -> Wind {
    return Wind(env.wind.xy, env.wind.z, env.wind.w - env.wind.z * back_s, env.wind_clock.x - back_s, frame.cam_pos.xz);
}

// Time step of the wind since the previous frame, s.
fn wind_step_s() -> f32 {
    return env.wind_clock.y;
}

// Beyond its radius a bend actor's push fades out over this margin, m.
const BEND_MARGIN_M: f32 = 0.45;
// Tilt of a fully flexible stem pushed at full strength, rad.
const BEND_MAX_TILT: f32 = 1.1;
// A stem bends over this height above its root; above it the plant moves as a whole, m.
const BEND_SPAN_M: f32 = 1.0;

// Push of the bend actors on a plant rooted at camera-relative `root`: direction away from them
// times strength (length 0..1). Only actors whose feet are near the root's height count.
fn bend_push(root: vec3<f32>) -> vec2<f32> {
    var push = vec2<f32>(0.0);
    let n = min(u32(env.wind_clock.z), MAX_BEND_ACTORS);
    for (var i = 0u; i < n; i++) {
        let a = env.bend[i];
        let d = root.xz - a.xz;
        let dy = root.y - a.y;
        let dist = length(d);
        let reach = a.w + BEND_MARGIN_M;
        if (dist < reach && dy > -1.0 && dy < 0.6) {
            let k = 1.0 - smoothstep(a.w * 0.3, reach, dist);
            push += d / max(dist, 1.0e-3) * k;
        }
    }
    return push / max(length(push), 1.0);
}

// Offset of a vertex `h_m` above the root of a plant of flexibility `flex` (0..1) under `push`:
// the stem tilts away about its root (it moves out and sinks a little).
fn bend_offset(push: vec2<f32>, h_m: f32, flex: f32) -> vec3<f32> {
    let s = length(push);
    if (s <= 1.0e-4 || flex <= 0.0) {
        return vec3<f32>(0.0);
    }
    let tilt = s * flex * BEND_MAX_TILT;
    let h = clamp(h_m, 0.0, BEND_SPAN_M);
    let out = push / s * (h * sin(tilt));
    return vec3<f32>(out.x, -h * (1.0 - cos(tilt)), out.y);
}

// ---- Lighting ----

// Colour of sunlight and skylight after passing through a leaf (relative to its albedo): thin
// leaves let through mostly green and yellow.
const LEAF_TRANSMIT_TINT: vec3<f32> = vec3<f32>(1.15, 1.25, 0.55);
// The foot of an item is darkened to this share of its light (contact occlusion).
const CONTACT_MIN: f32 = 0.55;
// Height of the contact band at the foot of a botanical tree, m.
const TREE_CONTACT_M: f32 = 0.7;

// Light share at height `h_m` above the foot of an item with a contact band `band_m` high.
fn contact_shade(h_m: f32, band_m: f32) -> f32 {
    if (band_m <= 0.0) {
        return 1.0;
    }
    return mix(CONTACT_MIN, 1.0, smoothstep(0.0, band_m, h_m));
}

// Ambient light through the back of a leaf card facing `n`: the hemisphere behind it, blended
// between the sky overhead and the light bounced off the ground (no directional sky detail; a
// second evaluation of the sky harmonics costs too much under heavy alpha-tested overdraw).
fn ambient_behind(n: vec3<f32>) -> vec3<f32> {
    let up = sky_irr_up();
    let sun_horizontal = sun_color() * (max(frame.sun.y, 0.0) * frame.sun.w);
    let ground_bounce = LOOK_GROUND_ALBEDO * (sun_horizontal + up);
    return mix(ground_bounce, up, 0.5 - 0.5 * n.y);
}

// Translucency of a leaf-card style layer (generated from foliage_tex.rs, clamped). Look it up
// per vertex: a dynamically indexed constant array is slow per fragment.
fn leaf_translucency(style: f32) -> f32 {
    return LEAF_TRANSLUCENCY[min(u32(max(style, 0.0)), LEAF_STYLE_COUNT - 1u)];
}

// Season class (`SEASON_*`) of a leaf-card style layer (generated from foliage_tex.rs); per vertex
// like `leaf_translucency`.
fn leaf_season(style: f32) -> u32 {
    return LEAF_SEASON[min(u32(max(style, 0.0)), LEAF_STYLE_COUNT - 1u)];
}

// Rain and snow on a plant or scatter surface at `wp` with smooth normal `n0`: wet faces darken
// and take a water film (`g_wet_gloss`, bark gets some on every face as rain runs down it), and
// snow settles on upward faces (`snow_k` scales it: crowns hold less than the ground). Returns the
// weathered albedo; `n` and `trans` (foliage translucency) are softened under the snow.
fn weather_plant(albedo: vec3<f32>, wp: vec3<f32>, n0: vec3<f32>, n: ptr<function, vec3<f32>>,
    trans: ptr<function, f32>, foliage: bool, bark: bool, snow_k: f32) -> vec3<f32> {
    if (!weather_on(wp.y)) {
        return albedo;
    }
    var a = albedo;
    var snow = snow_amount(wp, n0.y) * snow_k;
    if (foliage && snow > 0.0) {
        // Snow lies in clumps on foliage, never as a white sheet over a whole card.
        snow *= 0.7 * smoothstep(0.45, 0.75, vnoise3(wp * 7.0));
    }
    if (!foliage && env.weather.z > 0.0) {
        let up = smoothstep(0.25, 0.75, n0.y);
        let k = env.weather.z * select(up, mix(0.35, 1.0, up), bark) * (1.0 - snow);
        a *= mix(1.0, WET_DARKEN, k);
        g_wet_gloss = k;
    }
    if (snow > 0.0) {
        a = mix(a, SNOW_ALBEDO, snow);
        *n = normalize(mix(*n, n0, snow * 0.6));
        *trans = *trans * (1.0 - 0.6 * snow);
    }
    return a;
}

// Shared lighting of every tree fragment: `n` faces the viewer, `tint` is the ambient shade and
// `trans` the translucency of foliage (0 opaque .. 1 a thin leaf).
fn tree_shade(rel: vec3<f32>, n: vec3<f32>, albedo: vec3<f32>, foliage: bool, trans: f32, tint: f32) -> Lit {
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
    var ambient = ambient_light(n);
    if (foliage) {
        // A leaf is lit from both faces: the sky and ground behind the card shine through it.
        ambient += ambient_behind(n) * LEAF_TRANSMIT_TINT * (0.5 * trans);
    }
    let shade = clamp(tint, 0.0, 1.2);
    let sunlit = sun_col * (diffuse * sun_i * vis);
    var direct = albedo * (sunlit * mix(1.0, shade, 0.4));

    if (foliage && sun_i > 0.0) {
        // Sunlight transmitted through thin leaves to a viewer on the other side: a diffuse share
        // wherever the sun is behind the card, and a forward-scattering glow looking towards the
        // sun; plus a faint waxy cuticle highlight on the lit face.
        let back = max(-ndl, 0.0);
        let forward = pow(max(dot(d, sun), 0.0), 3.0);
        let through = trans * back * (0.45 + 1.1 * forward);
        direct += albedo * LEAF_TRANSMIT_TINT * sun_col * (through * sun_i * vis * shade);
        let hv = normalize(sun - d);
        let ndh = max(dot(n, hv), 0.0);
        direct += sun_col * (pow(ndh, 36.0) * 0.10 * max(ndl, 0.0) * sun_i * vis * shade);
    }

    // Local point lights (lanterns, fires, furnaces): foliage wraps the light around its edges and
    // glows warm where a lantern shines through the leaves from behind; bark, wood and stone take
    // a highlight that tightens as rain wets them.
    var pl: PointLit;
    if (foliage) {
        pl.diffuse = point_light_diffuse(rel, n, 0.35, 0.9 * trans);
        pl.spec = vec3<f32>(0.0);
    } else {
        pl = point_lights(rel, n, -d, mix(0.75, 0.2, g_wet_gloss));
        pl.spec *= 0.5;
    }
    let pl_k = daylight_scale(sunlit, 1.0);
    var ambient_lit = albedo * ambient * shade + (albedo * pl.diffuse + pl.spec) * (shade * pl_k);
    if (g_wet_gloss > 0.0) {
        // A water film: a tight sun highlight and the sky mirrored at grazing angles.
        let r = reflect(d, n);
        let fres = 0.04 + 0.96 * pow(1.0 - max(dot(n, -d), 0.0), 5.0);
        let lobe = 9.9 * pow(max(dot(r, sun), 0.0), 60.0);
        direct += sun_col * (lobe * fres * max(ndl, 0.0) * sun_i * vis * g_wet_gloss);
        ambient_lit += sky_lut(r).rgb * (frame.params.z * fres * 0.6 * g_wet_gloss * shade);
    }
    return Lit(direct, ambient_lit);
}

// The opaque outputs of a tree or cover fragment. Foliage is lit from the face the viewer sees,
// and that normal also goes to the G-buffer: the ambient occlusion reads a normal facing away
// from the camera as fully occluded, which turned back-lit leaf cards black.
fn tree_out(rel: vec3<f32>, n: vec3<f32>, albedo: vec3<f32>, foliage: bool, trans: f32, tint: f32, vel: vec2<f32>) -> Opaque {
    var nf = n;
    if (foliage && dot(nf, rel) > 0.0) {
        nf = -nf;
    }
    let l = tree_shade(rel, nf, albedo, foliage, trans, tint);
    if (frame.misc.x != 0u) {
        return make_flat(l.direct, nf, vel);
    }
    return make_opaque(l, nf, vel);
}

@fragment
fn fs_tree(in: TreeVs, @builtin(front_facing) front: bool) -> Opaque {
    g_frag_xy = in.pos.xy;
    var n = normalize(in.normal);
    if (!front) {
        n = -n;
    }
    return tree_out(in.rel, n, in.albedo, in.part >= 0.5, SIMPLE_LEAF_TRANSLUCENCY, in.tint, motion_vector(in.pos, in.prev_clip));
}

// Translucency of the crown shells of the simple trees and of the impostors.
const SIMPLE_LEAF_TRANSLUCENCY: f32 = 0.8;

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
    // Height above the tree's foot, m (contact darkening).
    @location(8) foot_h: f32,
    // Leaf translucency of the card style.
    @location(9) @interpolate(flat) trans: f32,
}

@vertex
fn vs_bot(v: BotIn) -> BotVs {
    let rel = bot_place(v, frame_wind(0.0));
    let seed = bitcast<u32>(v.id.w);
    let bright = 0.82 + 0.36 * tree_hash(seed);
    let hue = (tree_hash(seed ^ 0x68E31DA4u) - 0.5) * 0.22;
    var out: BotVs;
    out.pos = frame.view_proj * vec4<f32>(rel, 1.0);
    out.rel = rel;
    out.normal = tree_rotate_y(normalize(v.normal.xyz), v.ia.w);
    out.uv = v.uv;
    out.bark = v.ic.xyz * (0.85 + 0.3 * tree_hash(seed ^ 0x1B56C4E9u));
    out.kind = vec2<f32>(v.extra.x, round(v.extra.y * 255.0));
    out.leaf = season_foliage(v.id.xyz * bright * vec3<f32>(1.0 + hue, 1.0, 1.0 - hue),
        leaf_season(out.kind.y), tree_hash(seed ^ 0x2C1B3C6Du));
    out.tint = v.extra.z * 1.25;
    out.foot_h = v.pos.y * v.ib.x;
    out.trans = leaf_translucency(out.kind.y);
    // Exact wind motion: the same vertex one wind step ago, in this frame's camera space.
    let prev = bot_place(v, frame_wind(wind_step_s()));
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
    albedo *= contact_shade(in.foot_h, TREE_CONTACT_M);
    var trans = in.trans;
    albedo = weather_plant(albedo, frame.cam_pos.xyz + in.rel, n0, &n, &trans, is_leaf, !is_leaf,
        select(1.0, 0.85, is_leaf));
    return tree_out(in.rel, n, albedo, is_leaf, trans, in.tint, motion_vector(in.pos, in.prev_clip));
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
    out.kind = vec2<f32>(v.extra.x, round(v.extra.y * 255.0));
    out.leaf = season_foliage(v.bg.xyz * bright * vec3<f32>(1.0 + hue, 1.0, 1.0 - hue),
        leaf_season(out.kind.y), tree_hash(seed ^ 0x2C1B3C6Du));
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
    // A felled tree lies on its side: no contact band.
    b.foot_h = 1.0e3;
    b.trans = leaf_translucency(in.kind.y);
    return bot_frag(b, in.model_y < in.keep.x || in.model_y > in.keep.y);
}
