// Octahedral tree impostors, main pass. Appended to smooth_terrain.wgsl, smooth_trees_deform.wgsl,
// smooth_trees.wgsl and smooth_impostor_common.wgsl: one instanced draw of 2-triangle
// camera-facing quads for every distant tree, shaded through the same `tree_shade` as the meshes
// (sky SH, sun transmittance, cascaded shadows, back-lit foliage glow).

struct ImpIn {
    // camera-relative anchor, yaw
    @location(4) ia: vec4<f32>,
    // height, autumn code, blossom code, unused
    @location(5) ib: vec4<f32>,
    // trunk colour, species slot
    @location(6) ic: vec4<f32>,
    // foliage colour, seed bits
    @location(7) id: vec4<f32>,
}

struct ImpVs {
    @builtin(position) pos: vec4<f32>,
    @location(0) rel: vec3<f32>,
    @location(1) q: vec3<f32>,
    @location(2) @interpolate(flat) view_local: vec3<f32>,
    // yaw, species slot
    @location(3) @interpolate(flat) misc: vec2<f32>,
    @location(4) @interpolate(flat) leaf: vec3<f32>,
    @location(5) @interpolate(flat) bark: vec3<f32>,
    @location(6) prev_clip: vec4<f32>,
}

@vertex
fn vs_impostor(v: ImpIn, @builtin(vertex_index) vid: u32) -> ImpVs {
    let p = imp_place(v.ia, v.ib.x, v.ic.w, vid, vec3<f32>(0.0), true);
    let seed = bitcast<u32>(v.id.w);
    let bright = 0.82 + 0.36 * tree_hash(seed);
    let hue = (tree_hash(seed ^ 0x68E31DA4u) - 0.5) * 0.22;
    var out: ImpVs;
    out.pos = frame.view_proj * vec4<f32>(p.rel, 1.0);
    out.rel = p.rel;
    out.q = p.q;
    out.view_local = p.view_local;
    out.misc = vec2<f32>(v.ia.w, p.slot);
    // The season class of the species rides in its info entry (impostors.rs).
    let season = u32(imp_species[2u * u32(p.slot + 0.5) + 1u].y + 0.5);
    out.leaf = plant_foliage(v.id.xyz * bright * vec3<f32>(1.0 + hue, 1.0, 1.0 - hue), season, v.ib.y,
        tree_hash(seed ^ 0x2C1B3C6Du));
    // The flowers are far below a pixel: they lighten the crown by the share they cover.
    let blossom = plant_blossom(v.ib.z);
    out.leaf = mix(out.leaf, blossom.rgb, 0.14 * blossom.a);
    out.bark = v.ic.xyz * (0.85 + 0.3 * tree_hash(seed ^ 0x1B56C4E9u));
    out.prev_clip = frame.prev_view_proj * vec4<f32>(p.rel, 1.0);
    return out;
}

@fragment
fn fs_impostor(in: ImpVs) -> Opaque {
    g_frag_xy = in.pos.xy;
    let s = imp_sample(in.misc.y, in.view_local, in.q);
    // TAA-dithered coverage threshold: the silhouette resolves smoothly under the upscaler.
    if (s.alpha < 0.5 + 0.12 * (ign(in.pos.xy) - 0.5)) {
        discard;
    }
    var n = tree_rotate_y(s.normal, in.misc.x);
    let to_eye = -normalize(in.rel);
    if (dot(n, to_eye) < 0.0) {
        n = -n;
    }
    var albedo = s.rgb * mix(in.bark, in.leaf, s.leaf);
    // Snow on the upper crown (the baked normal faces out of the crown).
    var trans = SIMPLE_LEAF_TRANSLUCENCY;
    albedo = weather_plant(albedo, frame.cam_pos.xyz + in.rel, n, &n, &trans, true, false, 0.85);
    return tree_out(in.rel, n, albedo, s.leaf > 0.5, trans, s.tint * 1.25, motion_vector(in.pos, in.prev_clip));
}
