// Depth-only pass of the impostors for a shadow cascade (smooth_trees_deform.wgsl and
// smooth_impostor_common.wgsl are prepended). The quad faces the sun, so the baked tile of the
// sun's direction is exactly the silhouette the shadow map needs.

struct ImpCascade {
    view_proj: mat4x4<f32>,
}

@group(0) @binding(0) var<uniform> imp_cascade: ImpCascade;

struct ImpShadowIn {
    @location(4) ia: vec4<f32>,
    @location(5) ib: vec4<f32>,
    @location(6) ic: vec4<f32>,
    @location(7) id: vec4<f32>,
}

struct ImpShadowVs {
    @builtin(position) pos: vec4<f32>,
    @location(0) q: vec3<f32>,
    @location(1) @interpolate(flat) view_local: vec3<f32>,
    @location(2) @interpolate(flat) slot: f32,
}

@vertex
fn vs_impostor_shadow(v: ImpShadowIn, @builtin(vertex_index) vid: u32) -> ImpShadowVs {
    // The cascade's depth runs away from the sun: row 2 of the matrix is -sun / range.
    let m = imp_cascade.view_proj;
    let sun = -normalize(vec3<f32>(m[0][2], m[1][2], m[2][2]));
    let p = imp_place(v.ia, v.ib.x, v.ic.w, vid, sun, false);
    var out: ImpShadowVs;
    out.pos = m * vec4<f32>(p.rel, 1.0);
    out.q = p.q;
    out.view_local = p.view_local;
    out.slot = p.slot;
    return out;
}

@fragment
fn fs_impostor_shadow(in: ImpShadowVs) {
    let s = imp_sample(in.slot, in.view_local, in.q);
    if (s.alpha < 0.5) {
        discard;
    }
}
