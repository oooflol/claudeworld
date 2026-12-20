// Dynamic boxes (animals, machines, debris): one instanced unit cube with crisp per-face
// normals. Appended to smooth_terrain.wgsl, so boxes are lit exactly like the terrain: sun +
// hemisphere ambient + cascaded shadows + point lights + aerial perspective + ACES.

struct DynVs {
    @builtin(position) pos: vec4<f32>,
    @location(0) rel: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) rough: f32,
}

fn dyn_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

// Instance: `centre` = camera-relative centre (m) and roughness, `half_ext` = half extents (m),
// `rot` = orientation quaternion (x, y, z, w), `color` = linear albedo.
@vertex
fn vs_dyn(
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) centre: vec4<f32>,
    @location(3) half_ext: vec4<f32>,
    @location(4) rot: vec4<f32>,
    @location(5) color: vec4<f32>,
) -> DynVs {
    let rel = centre.xyz + dyn_rotate(rot, pos * half_ext.xyz);
    var out: DynVs;
    out.pos = frame.view_proj * vec4<f32>(rel, 1.0);
    out.rel = rel;
    out.normal = dyn_rotate(rot, normal);
    out.color = color.rgb;
    out.rough = centre.w;
    return out;
}

@fragment
fn fs_dyn(in: DynVs) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);
    let view = frame.misc.x;
    if (view == 2u) {
        return finish((n * 0.5 + 0.5) / frame.params.x);
    }
    if (view == 1u) {
        return finish(in.color / frame.params.x);
    }
    return finish(shade_surface(in.rel, n, n, in.color, in.rough, 1.0));
}
