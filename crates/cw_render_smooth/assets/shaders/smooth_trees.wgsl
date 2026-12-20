// Instanced smooth trees. Appended to smooth_terrain.wgsl (frame uniform, shadow map, sky, fog,
// ACES) and smooth_trees_deform.wgsl (per-instance deformation), so trees are lit exactly like
// the terrain: sun + hemisphere ambient + cascaded shadows + aerial perspective + ACES, plus
// foliage wrap lighting, back-lit translucency and per-tree colour variation.

struct TreeVs {
    @builtin(position) pos: vec4<f32>,
    @location(0) rel: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) albedo: vec3<f32>,
    @location(3) tint: f32,
    @location(4) @interpolate(flat) part: f32,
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
    return out;
}

@fragment
fn fs_tree(in: TreeVs, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let dist = length(in.rel);
    let d = in.rel / max(dist, 1.0e-4);
    var n = normalize(in.normal);
    if (!front) {
        n = -n;
    }
    let foliage = in.part >= 0.5;
    let albedo = in.albedo;
    let view = frame.misc.x;
    if (view == 2u) {
        return finish((n * 0.5 + 0.5) / frame.params.x);
    }
    if (view == 1u) {
        return finish(albedo / frame.params.x);
    }

    let sun = frame.sun.xyz;
    let sun_i = frame.sun.w;
    let ndl = dot(n, sun);
    let wrap = select(0.0, 0.45, foliage);
    let diffuse = max((ndl + wrap) / (1.0 + wrap), 0.0);
    var vis = 0.0;
    if (diffuse > 0.0 && sun_i > 0.0) {
        // Look the shadow map up on the sun-facing side of the surface.
        let ns = select(-n, n, ndl >= 0.0);
        vis = sun_visibility(in.rel, ns, dot(in.rel, frame.cam_fwd.xyz), abs(ndl));
    }
    let sunset = (1.0 - smoothstep(0.02, 0.36, sun.y)) * smoothstep(-0.05, 0.05, sun.y);
    let sky_irr = mix(LOOK_SKY_IRR, vec3<f32>(0.50, 0.42, 0.52), sunset * 0.55) * frame.params.z * night_scale();
    let sun_col = mix(LOOK_SUN_COLOR, vec3<f32>(1.0, 0.60, 0.30), sunset * 0.72);
    let sun_horizontal = sun_col * (sun.y * sun_i);
    let ground_bounce = LOOK_GROUND_ALBEDO * (sun_horizontal + sky_irr);
    let ambient = mix(ground_bounce, sky_irr, 0.5 + 0.5 * n.y);
    let shade = clamp(in.tint, 0.0, 1.2);
    var col = albedo * (sun_col * (diffuse * sun_i * vis * mix(1.0, shade, 0.4)) + ambient * shade);

    // Back-lit canopy: sunlight scattered through the leaves towards a viewer looking at the sun.
    if (foliage) {
        let toward_sun = pow(max(dot(d, sun), 0.0), 4.0);
        let through = toward_sun * max(-ndl, 0.0) * 0.9;
        col += albedo * vec3<f32>(1.0, 1.1, 0.5) * sun_col * (through * sun_i * vis * shade);
    }

    // Local point lights (fires, furnaces); foliage wraps the light around its edges.
    col += point_light_sum(in.rel, n, albedo, select(0.0, 0.35, foliage)) * shade;

    // Aerial perspective, as for the terrain.
    let cam_y = frame.cam_pos.y;
    let avg_y = cam_y + 0.5 * d.y * dist;
    let height_density = mix(0.65, 1.35, exp(-max(avg_y, 0.0) * 0.0045));
    let fog = 1.0 - exp(-dist * frame.params.y * 1.25 * height_density);
    let sd = max(dot(d, sun), 0.0);
    let mie = pow(sd, 6.0) * (0.20 + 0.45 * sunset) * night_scale();
    let fog_col = sky_base(d) * vec3<f32>(0.93, 0.98, 1.08) + sun_col * (mie * 0.65);
    col = mix(col, fog_col, fog);
    return finish(col);
}
