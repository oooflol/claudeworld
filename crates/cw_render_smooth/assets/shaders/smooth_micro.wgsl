// Placed micro-components (micro_devices.rs): the baked faces of a compiled 32^3 component in
// grid units, scaled, turned about +y and moved to the device. Appended to smooth_terrain.wgsl,
// so a device is lit exactly like the terrain; metals add a tinted reflection and hot
// materials their incandescent radiance.

// Rotation about +y by the yaw whose sine and cosine are `sc` (glam's `Quat::from_rotation_y`).
fn micro_yaw(sc: vec2<f32>, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(sc.y * v.x + sc.x * v.z, v.y, -sc.x * v.x + sc.y * v.z);
}

struct MicroVs {
    @builtin(position) pos: vec4<f32>,
    @location(0) rel: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) @interpolate(flat) metal: f32,
    @location(4) @interpolate(flat) emission: vec3<f32>,
    @location(5) prev_clip: vec4<f32>,
}

// Share of a metal's colour its reflection takes over a dielectric's (the F0 of a metal is its
// albedo, 0.5 to 0.95, against 0.04: kept a little below that ratio so the highlight stays in
// range).
const MICRO_METAL_SPEC: f32 = 10.0;

// Vertex: grid-unit position, normal, linear albedo and roughness, metallic and glow slot.
// Instance: `ia` = camera-relative position and scale (m per grid unit), `ib` = sine and cosine
// of the yaw, `g0..g3` = emitted radiance of the glow slots.
@vertex
fn vs_micro(
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) metal_slot: vec2<f32>,
    @location(4) ia: vec4<f32>,
    @location(5) ib: vec4<f32>,
    @location(6) g0: vec4<f32>,
    @location(7) g1: vec4<f32>,
    @location(8) g2: vec4<f32>,
    @location(9) g3: vec4<f32>,
) -> MicroVs {
    let rel = ia.xyz + micro_yaw(ib.xy, pos * ia.w);
    var out: MicroVs;
    out.pos = frame.view_proj * vec4<f32>(rel, 1.0);
    out.rel = rel;
    out.normal = micro_yaw(ib.xy, normal);
    out.color = color;
    out.metal = metal_slot.x;
    let slot = u32(metal_slot.y + 0.5);
    var e = vec3<f32>(0.0);
    if (slot == 0u) {
        e = g0.rgb;
    } else if (slot == 1u) {
        e = g1.rgb;
    } else if (slot == 2u) {
        e = g2.rgb;
    } else if (slot == 3u) {
        e = g3.rgb;
    }
    out.emission = e;
    // Devices stand still: last frame's position is this one under last frame's camera.
    out.prev_clip = frame.prev_view_proj * vec4<f32>(rel, 1.0);
    return out;
}

@fragment
fn fs_micro(in: MicroVs) -> Opaque {
    g_frag_xy = in.pos.xy;
    let n = normalize(in.normal);
    let vel = motion_vector(in.pos, in.prev_clip);
    let view = frame.misc.x;
    if (view == 2u) {
        return make_flat(n * 0.5 + 0.5, n, vel);
    }
    if (view == 1u) {
        return make_flat(in.color.rgb + in.emission, n, vel);
    }
    let albedo = in.color.rgb;
    let rough = in.color.a;
    let metal = in.metal;
    var l = shade_surface(in.rel, n, n, albedo * (1.0 - 0.5 * metal), rough, 1.0);
    if (metal > 0.0) {
        // The highlights alone (no albedo), tinted by the metal; plus the sky it mirrors.
        let s = shade_surface(in.rel, n, n, vec3<f32>(0.0), rough, 1.0);
        let tint = albedo * (MICRO_METAL_SPEC * metal);
        l.direct += s.direct * tint;
        l.ambient += s.ambient * tint;
        let r = reflect(normalize(in.rel), n);
        l.ambient += albedo * ambient_light(r) * (1.0 * metal * (1.0 - 0.5 * rough));
    }
    l.direct += in.emission;
    return make_opaque(l, n, vel);
}
