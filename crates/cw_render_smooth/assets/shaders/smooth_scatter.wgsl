// Landscape scatter (boulders, logs, snags, shrubs and the understory). Appended to the terrain,
// deform and tree shaders, so it is lit like everything else through `tree_out` (sun, cascaded
// shadows, sky SH). Instances carry a camera-relative position (rebuilt on the CPU whenever the
// camera moves), a scale, an orientation quaternion, tint and accent colours, an optional
// leaf-card layer and their own fade distance. Parts: 0 rock (procedural strata, grain, lichen and
// a noise bump in world space), 1 bark (tileable bark textures), 2 leaf card (alpha tested sprig;
// fruit and floret texels take the accent colour), 3 broken wood end, 4 soft organic surface
// (moss, fungi) in the tint or the accent colour. Items shrink away over the last 20 m (at most
// 30 %) before their fade distance.

struct ScIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    // x = part, y = ambient factor, z = leaf style layer
    @location(3) data: vec4<f32>,
    // camera-relative base position, scale
    @location(4) ip: vec4<f32>,
    // orientation quaternion (x, y, z, w)
    @location(5) iq: vec4<f32>,
    // linear tint, roughness
    @location(6) ic: vec4<f32>,
    // linear accent colour, leaf-card layer override (< 0: the mesh's own)
    @location(7) ia: vec4<f32>,
    // x = fade distance, m
    @location(8) ifade: vec4<f32>,
}

struct ScVs {
    @builtin(position) pos: vec4<f32>,
    @location(0) rel: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) kind: vec3<f32>,
    @location(4) ambient: f32,
    @location(5) color: vec3<f32>,
    @location(6) prev_clip: vec4<f32>,
    @location(7) accent: vec3<f32>,
    // accent share of a soft part
    @location(8) aux: f32,
}

// Accent (fruit, flower) texels of the leaf atlas have b - r above this (`ACCENT_BR_MIN`).
const SC_ACCENT_BR_MIN: f32 = 0.08;
const SC_BARK_COLOR: vec3<f32> = vec3<f32>(0.30, 0.21, 0.13);
// Shade of the twig bark colour on living stem tubes (the texture brings its own contrast).
const SC_STEM_SHADE: f32 = 0.45;

fn sc_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn sc_place(v: ScIn, sway_t: f32) -> vec3<f32> {
    let dist = length(v.ip.xyz);
    let end = v.ifade.x;
    let fade = 1.0 - smoothstep(end - min(20.0, 0.3 * end), end, dist);
    let scale = v.ip.w * fade;
    var local = v.pos * scale;
    // Shrub leaf cards sway a little, growing with height above the base.
    if (v.data.x == 2.0) {
        let ph = dot(v.ip.xz, vec2<f32>(0.71, 0.43));
        let gust = sin(sway_t * 1.7 + ph) * 0.6 + sin(sway_t * 3.3 + ph * 1.9) * 0.4;
        local.x += gust * 0.035 * scale * v.pos.y;
        local.z += gust * 0.02 * scale * v.pos.y;
    }
    return v.ip.xyz + sc_rotate(v.iq, local);
}

@vertex
fn vs_scatter(v: ScIn) -> ScVs {
    let rel = sc_place(v, frame.extra.x);
    var out: ScVs;
    out.pos = frame.view_proj * vec4<f32>(rel, 1.0);
    out.rel = rel;
    out.normal = sc_rotate(v.iq, v.normal);
    out.uv = v.uv;
    var style = v.data.z;
    if (v.data.x == 2.0 && v.ia.w >= 0.0) {
        style = v.ia.w;
    }
    out.kind = vec3<f32>(v.data.x, style, v.ic.w);
    out.ambient = v.data.y;
    out.color = v.ic.xyz;
    out.accent = v.ia.xyz;
    out.aux = v.data.w;
    out.prev_clip = frame.prev_view_proj * vec4<f32>(sc_place(v, frame.extra.x - frame.taa_info.y), 1.0);
    return out;
}

@fragment
fn fs_scatter(in: ScVs, @builtin(front_facing) front: bool) -> Opaque {
    g_frag_xy = in.pos.xy;
    // Derivatives first: they need uniform control flow.
    let dp1 = dpdx(in.rel);
    let dp2 = dpdy(in.rel);
    let duv1 = dpdx(in.uv);
    let duv2 = dpdy(in.uv);
    let part = in.kind.x;
    let dist = length(in.rel);
    var n0 = normalize(in.normal);
    // Solid parts face their winding; leaf cards keep their crown-outward normal from either
    // side (as the botanical trees do), since a card's winding does not follow that normal.
    if (!front && (part < 1.5 || part > 2.5)) {
        n0 = -n0;
    }
    var n = n0;
    var albedo = in.color;
    var foliage = false;
    var ambient = in.ambient;
    let wp = frame.cam_pos.xyz + in.rel;
    if (part < 0.5) {
        // Rock: horizontal strata, two octaves of grain, lichen on upward faces, noise bump.
        let strata = vnoise3(vec3<f32>(wp.x * 1.3, wp.y * 7.0, wp.z * 1.3));
        let grain = vnoise3(wp * 9.0) * 0.6 + vnoise3(wp * 23.0) * 0.4;
        let lichen = smoothstep(0.60, 0.78, vnoise3(wp * 3.1 + vec3<f32>(7.0, 0.0, 3.0))) * smoothstep(0.35, 0.85, n0.y);
        albedo = in.color * (0.70 + 0.55 * grain) * (0.88 + 0.24 * strata);
        albedo = mix(albedo, vec3<f32>(0.20, 0.26, 0.10) * (0.8 + 0.5 * grain), 0.55 * lichen);
        let e = 0.025;
        let q = wp * 13.0;
        let bump = vec3<f32>(
            vnoise3(q + vec3<f32>(e, 0.0, 0.0)) - vnoise3(q - vec3<f32>(e, 0.0, 0.0)),
            vnoise3(q + vec3<f32>(0.0, e, 0.0)) - vnoise3(q - vec3<f32>(0.0, e, 0.0)),
            vnoise3(q + vec3<f32>(0.0, 0.0, e)) - vnoise3(q - vec3<f32>(0.0, 0.0, e))) * (1.0 / (2.0 * e));
        let k = 0.012 * (1.0 - smoothstep(18.0, 60.0, dist));
        n = normalize(n0 - k * (bump - n0 * dot(bump, n0)));
    } else if (part < 1.5) {
        // Bark: tileable albedo and normal, `v` in metres along the trunk.
        let buv = vec2<f32>(in.uv.x, in.uv.y / BARK_TILE_M);
        let g1 = vec2<f32>(duv1.x, duv1.y / BARK_TILE_M);
        let g2 = vec2<f32>(duv2.x, duv2.y / BARK_TILE_M);
        let b = textureSampleGrad(bark_albedo, bark_samp, buv, g1, g2).rgb;
        let nm = textureSampleGrad(bark_normal, bark_samp, buv, g1, g2).xyz * 2.0 - 1.0;
        // Living stems (aux = 1) take the twig bark colour, deadwood the rule's tint.
        albedo = mix(in.color, SC_BARK_COLOR * SC_STEM_SHADE, in.aux) * (b * (1.0 / 0.85));
        let k = 1.0 - smoothstep(35.0, 80.0, dist);
        n = perturb_normal(n0, dp1, dp2, g1, g2, normalize(vec3<f32>(nm.xy * k, nm.z)));
        ambient = 1.0;
    } else if (part < 2.5) {
        // Leaf card: alpha-tested sprig, twig texels take the bark colour.
        let t = textureSample(leaf_tex, leaf_samp, in.uv, i32(in.kind.y));
        if (t.a < 0.5 + 0.12 * (ign(in.pos.xy) - 0.5)) {
            discard;
        }
        let woody = clamp((t.r - t.b - 0.05) * 8.0, 0.0, 1.0);
        let fruity = clamp((t.b - t.r - SC_ACCENT_BR_MIN) * 8.0, 0.0, 1.0);
        albedo = mix(in.color * t.rgb * 1.15, SC_BARK_COLOR * (t.r * 3.0), woody);
        albedo = mix(albedo, in.accent * (t.b * 1.6), fruity);
        let nm = textureSampleGrad(foliage_normal, leaf_samp, in.uv, i32(in.kind.y), duv1, duv2).xyz * 2.0 - 1.0;
        let detail = perturb_normal(n0, dp1, dp2, duv1, duv2, normalize(nm));
        n = normalize(mix(n0, detail, 0.4 * (1.0 - smoothstep(50.0, 110.0, dist))));
        foliage = true;
    } else if (part < 3.5) {
        // Broken end: pale wood with growth rings, darker splinters towards the rim.
        let r = length(in.uv - vec2<f32>(0.5));
        let rings = 0.82 + 0.18 * sin(r * 70.0 + vnoise3(wp * 20.0) * 3.0);
        albedo = mix(vec3<f32>(0.46, 0.34, 0.20), in.color * 1.6, smoothstep(0.1, 0.5, r)) * rings;
        ambient = 0.9;
    } else {
        // Soft surface: fine velvety grain (moss fronds, fungus flesh) and a gentle noise bump.
        let fine = vnoise3(wp * 61.0) * 0.55 + vnoise3(wp * 17.0) * 0.45;
        albedo = mix(in.color, in.accent, in.aux) * (0.72 + 0.56 * fine);
        let e = 0.02;
        let q = wp * 37.0;
        let bump = vec3<f32>(
            vnoise3(q + vec3<f32>(e, 0.0, 0.0)) - vnoise3(q - vec3<f32>(e, 0.0, 0.0)),
            vnoise3(q + vec3<f32>(0.0, e, 0.0)) - vnoise3(q - vec3<f32>(0.0, e, 0.0)),
            vnoise3(q + vec3<f32>(0.0, 0.0, e)) - vnoise3(q - vec3<f32>(0.0, 0.0, e))) * (1.0 / (2.0 * e));
        let k = 0.006 * (1.0 - smoothstep(8.0, 30.0, dist)) * (1.0 - in.aux);
        n = normalize(n0 - k * (bump - n0 * dot(bump, n0)));
    }
    return tree_out(in.rel, n, albedo, foliage, ambient, motion_vector(in.pos, in.prev_clip));
}
