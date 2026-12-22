// Smooth water: one transparent pass after the opaque terrain, far terrain, trees and boxes, for
// three geometry sources that share one fragment shader:
//   kind 0: chunk water meshes (liquid voxel tops), vertices chunk-local, offset by the slot,
//   kind 1: the far water mesh (plan water levels), absolute vertices (slot 0),
//   kind 2: the hydro shallow-water grid, vertex-pulled straight from the simulation's GPU
//           buffers (water_grid.wgsl, group 2): one quad per patch between four cell centres.
// Appended to smooth_terrain.wgsl and water_grid.wgsl (frame uniform, sky, shadows, ACES, hydro
// grid access).
//
// Look (the ray marcher's "look B" water): Beer-Lambert absorption over the real path to the
// opaque bed (read from a copy of the depth buffer), in-scattered body colour, Schlick Fresnel
// sky reflection with a crisp sun glint, multi-scale ripples advected by the flow, foam on thin
// water and fast flow, cascaded shadows and aerial perspective. The result is premultiplied:
// framebuffer = water + framebuffer * alpha_complement, with alpha = 1 - transmittance.

@group(1) @binding(0) var depth_copy: texture_depth_2d;

struct WaterDraw {
    // Hydro patches drawn: first i, first j, patches per row, rows.
    win: vec4<i32>,
    // World (x, z) minimum and maximum of the area the hydro water covers (the far water is not
    // drawn there). Minimum above maximum when no grid is bound.
    rect: vec4<f32>,
}

@group(1) @binding(1) var<uniform> wd: WaterDraw;

const NEAR_M: f32 = 0.1;
// Absorption of liquid water in 1/m for red, green and blue (Pope and Fry 1997, raised towards
// the blue for dissolved organic matter and silt, Kirk 1994).
const W_ABSORB: vec3<f32> = vec3<f32>(0.48, 0.22, 0.18);
// Reflectance of the water body (light scattered back out of the volume) per channel.
const W_BODY: vec3<f32> = vec3<f32>(0.020, 0.075, 0.085);
const W_SILT_ABSORB: vec3<f32> = vec3<f32>(0.60, 1.00, 1.80);
const W_SILT_BODY: vec3<f32> = vec3<f32>(0.11, 0.080, 0.045);
const W_F0: f32 = 0.02;
const W_FOAM_ALBEDO: vec3<f32> = vec3<f32>(0.85, 0.87, 0.90);
// Longest path (m) followed through water; deeper water is opaque for all practical purposes.
const W_MAX_PATH_M: f32 = 8.0;
const W_RIPPLE_NEAR_M: f32 = 30.0;
const W_RIPPLE_FAR_M: f32 = 220.0;
const W_RIPPLE_DETAIL_M: f32 = 60.0;
const W_WIND_DRIFT: vec2<f32> = vec2<f32>(0.10, 0.06);
// Width of the shore foam band; shallow streams of 15 to 20 cm stay clear water.
const W_SHORE_FOAM_M: f32 = 0.05;

// ---- procedural ripples and foam (value noise advected by the flow, two cross-faded phases) ----

fn wv_hash(p: vec2<i32>) -> f32 {
    var x = bitcast<u32>(p.x) * 0x8da6b343u ^ bitcast<u32>(p.y) * 0xd8163841u;
    x = (x ^ (x >> 16u)) * 0x7feb352du;
    x = (x ^ (x >> 15u)) * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return f32(x) * (1.0 / 4294967295.0);
}

fn wv_noise(p: vec2<f32>) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(wv_hash(i), wv_hash(i + vec2<i32>(1, 0)), u.x),
        mix(wv_hash(i + vec2<i32>(0, 1)), wv_hash(i + vec2<i32>(1, 1)), u.x),
        u.y);
}

fn wv_noise_d(p: vec2<f32>) -> vec3<f32> {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let du = 6.0 * f * (1.0 - f);
    let a = wv_hash(i);
    let b = wv_hash(i + vec2<i32>(1, 0));
    let c = wv_hash(i + vec2<i32>(0, 1));
    let d = wv_hash(i + vec2<i32>(1, 1));
    let v = mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
    return vec3<f32>(v, mix(b - a, d - c, u.y) * du.x, mix(c - a, d - b, u.x) * du.y);
}

const WV_FLOW_PERIOD_S: f32 = 3.0;

fn wv_ripple_slope(p: vec2<f32>, v: vec2<f32>, t: f32, freq: f32) -> vec2<f32> {
    var acc = vec2<f32>(0.0);
    for (var k = 0; k < 2; k++) {
        let ph = fract(t / WV_FLOW_PERIOD_S + 0.5 * f32(k));
        let wgt = 1.0 - abs(1.0 - 2.0 * ph);
        let q = (p - v * ((ph - 0.5) * WV_FLOW_PERIOD_S)) * freq;
        let n0 = wv_noise_d(q);
        let n1 = wv_noise_d(q * 2.7 + vec2<f32>(3.1, 7.7));
        acc += wgt * (n0.yz * 0.65 + n1.yz * (0.35 * 2.7));
    }
    return acc * freq;
}

fn wv_foam_pattern(p: vec2<f32>, v: vec2<f32>, t: f32) -> f32 {
    var acc = 0.0;
    for (var k = 0; k < 2; k++) {
        let ph = fract(t / WV_FLOW_PERIOD_S + 0.5 * f32(k));
        let wgt = 1.0 - abs(1.0 - 2.0 * ph);
        let q = (p - v * ((ph - 0.5) * WV_FLOW_PERIOD_S)) * 3.0;
        acc += wgt * (wv_noise(q) * 0.55 + wv_noise(q * 2.3 + vec2<f32>(9.2, 1.7)) * 0.3
            + wv_noise(q * 5.1 + vec2<f32>(4.4, 8.8)) * 0.15);
    }
    return acc;
}

// ---- vertex stage ----

struct WaterVs {
    @builtin(position) pos: vec4<f32>,
    @location(0) rel: vec3<f32>,
    // Water depth (m) of the hydro grid at this point; large for the other sources.
    @location(1) depth_h: f32,
    // Flow velocity (m/s), constant over a hydro patch.
    @location(2) vel: vec2<f32>,
    @location(3) @interpolate(flat) kind: f32,
}

@vertex
fn vs_water_mesh(@location(0) pos: vec3<f32>, @builtin(instance_index) instance: u32) -> WaterVs {
    let o = offsets[instance];
    let rel = pos + o.xyz;
    var out: WaterVs;
    out.pos = frame.view_proj * vec4<f32>(rel, 1.0);
    out.rel = rel;
    out.depth_h = 1000.0;
    out.vel = vec2<f32>(0.0);
    out.kind = o.w;
    return out;
}

const W_CORNERS: array<vec2<f32>, 6> = array<vec2<f32>, 6>(
    vec2<f32>(0.0, 0.0), vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 1.0),
    vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(1.0, 0.0),
);

// Flow velocity of the patch (i, j) from the discharges through the faces that cross it.
fn patch_velocity(i: i32, j: i32, depth: f32) -> vec2<f32> {
    let f00 = w_flux[w_slot(i, j)];
    let f01 = w_flux[w_slot(i, j + 1)];
    let f10 = w_flux[w_slot(i + 1, j)];
    let q = vec2<f32>(
        0.5 * (bitcast<f32>(f00.x) + bitcast<f32>(f01.x)),
        0.5 * (bitcast<f32>(f00.y) + bitcast<f32>(f10.y)));
    let v = q / max(depth, 0.03);
    let s = length(v);
    return v * (min(s, 8.0) / max(s, 1.0e-6));
}

@vertex
fn vs_water_hydro(@builtin(vertex_index) vi: u32, @builtin(instance_index) instance: u32) -> WaterVs {
    let nw = wd.win.z;
    let i = wd.win.x + i32(instance) % nw;
    let j = wd.win.y + i32(instance) / nw;
    let q = w_quad(i, j);
    var out: WaterVs;
    out.kind = 2.0;
    out.vel = vec2<f32>(0.0);
    out.depth_h = 0.0;
    out.rel = vec3<f32>(0.0);
    // Dry patch: a degenerate triangle outside the clip volume.
    let deepest = max(max(q.a.y, q.b.y), max(q.c.y, q.d.y));
    if (deepest <= W_DEPTH_MIN_M) {
        out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }
    var corners = W_CORNERS;
    let f = corners[vi];
    let ld = w_quad_eval(q, f);
    let cs = wp.geom.x;
    let xz = wp.origin.xz + (vec2<f32>(f32(i), f32(j)) + f + vec2<f32>(0.5)) * cs;
    let rel = vec3<f32>(xz.x - frame.cam_pos.x, ld.x - frame.cam_pos.y, xz.y - frame.cam_pos.z);
    out.pos = frame.view_proj * vec4<f32>(rel, 1.0);
    out.rel = rel;
    out.depth_h = ld.y;
    out.vel = patch_velocity(i, j, 0.25 * (q.a.y + q.b.y + q.c.y + q.d.y));
    return out;
}

// ---- fragment stage ----

@fragment
fn fs_water(in: WaterVs) -> @location(0) vec4<f32> {
    g_frag_xy = in.pos.xy;
    let abs_xz = frame.cam_pos.xz + in.rel.xz;
    if (in.kind > 0.5 && in.kind < 1.5 && column_loaded(abs_xz)) {
        // Far water yields to the voxel water of loaded columns.
        discard;
    }
    if (in.kind < 1.5 && all(abs_xz >= wd.rect.xy) && all(abs_xz <= wd.rect.zw)) {
        // Mesh water (chunk and far) yields to the hydro grid only where the grid really has
        // water: outside the simulated area its cells are dry and the meshes must show, or the
        // river would end in a dry strip. One owner per pixel, so water never blends twice.
        let local = abs_xz - wp.origin.xz;
        if (w_bilinear(local.x, local.y).y > W_DEPTH_MIN_M) {
            discard;
        }
    }
    let hydro = in.kind > 1.5;
    if (hydro && in.depth_h < W_DEPTH_MIN_M) {
        discard;
    }
    let view = frame.misc.x;
    let t = frame.extra.x;
    let rain = frame.extra.y;
    let dist = length(in.rel);
    let d = in.rel / max(dist, 1.0e-4);

    // Path to the opaque bed behind the surface, from the copy of the depth buffer.
    var raw_path = W_MAX_PATH_M;
    let od = textureLoad(depth_copy, vec2<i32>(in.pos.xy), 0);
    if (od > 0.0) {
        let bed_view = NEAR_M / od;
        let t_bed = bed_view / max(dot(d, frame.cam_fwd.xyz), 1.0e-3);
        raw_path = max(t_bed - dist, 0.0);
    }
    let path = min(raw_path, W_MAX_PATH_M);
    // Water thickness under the surface point: exact for the hydro grid, else the vertical
    // distance to the bed point the view ray ends on.
    let depth_m = select(raw_path * abs(d.y), in.depth_h, hydro);

    // Ripples: normal perturbation advected by the flow (still water drifts with the wind).
    let speed = length(in.vel);
    let fade = 1.0 - smoothstep(W_RIPPLE_NEAR_M, W_RIPPLE_FAR_M, dist);
    let drift = in.vel + W_WIND_DRIFT * (1.0 - smoothstep(0.0, 0.5, speed));
    let amp = 0.012 + 0.04 * clamp(speed / 3.0, 0.0, 1.0) + 0.03 * rain;
    var slope = vec2<f32>(0.0);
    if (fade > 0.0) {
        slope = wv_ripple_slope(abs_xz, drift, t, 2.5) * amp;
        if (dist < W_RIPPLE_DETAIL_M) {
            slope += wv_ripple_slope(abs_xz + vec2<f32>(5.3, 1.9), drift * 1.3, t, 7.0)
                * (amp * 0.35 * (1.0 - dist / W_RIPPLE_DETAIL_M));
        }
    }
    let n = normalize(vec3<f32>(-slope.x * fade, 1.0, -slope.y * fade));
    if (view == 2u) {
        return vec4<f32>(finish((n * 0.5 + 0.5) / frame.params.x).rgb, 1.0);
    }
    if (view != 0u) {
        return vec4<f32>(0.0);
    }

    // Foam: the thin wet edge, fast shallow flow and breaking fast flow.
    let h_flow = select(max(depth_m, 0.05), max(in.depth_h, 0.05), hydro);
    let froude = speed / sqrt(9.81 * h_flow);
    let a_flow = smoothstep(0.8, 1.5, froude) * smoothstep(1.5, 3.0, speed);
    let a_shallow = smoothstep(0.30, 0.05, h_flow) * smoothstep(1.5, 3.5, speed) * 0.6;
    let a_shore = (1.0 - smoothstep(0.02, W_SHORE_FOAM_M, depth_m)) * 0.30;
    let amount = clamp(max(max(a_flow, a_shallow), a_shore), 0.0, 1.0);
    var foam = 0.0;
    if (amount > 0.01) {
        let thr = mix(0.72, 0.38, amount);
        foam = amount * smoothstep(thr, thr + 0.12, wv_foam_pattern(abs_xz, drift, t));
    }

    let sun = frame.sun.xyz;
    let sun_i = frame.sun.w;
    var vis = 0.0;
    if (sun.y > 0.0) {
        vis = sun_visibility(in.rel, vec3<f32>(0.0, 1.0, 0.0), dot(in.rel, frame.cam_fwd.xyz), sun.y);
    }
    let sunset = (1.0 - smoothstep(0.02, 0.36, sun.y)) * smoothstep(-0.05, 0.05, sun.y);
    let sun_c = mix(LOOK_SUN_COLOR, vec3<f32>(1.0, 0.62, 0.30), sunset * 0.72);
    let sky_irr = mix(LOOK_SKY_IRR, vec3<f32>(0.50, 0.42, 0.52), sunset * 0.55) * frame.params.z * night_scale();
    let turb = select(0.0, smoothstep(1.0, 3.0, speed), hydro);

    // Body: light scattered back out of the water column.
    let trans = exp(-(W_ABSORB + W_SILT_ABSORB * turb) * path);
    let down_light = sun_c * (max(sun.y, 0.0) * sun_i * vis) + sky_irr;
    let body = mix(W_BODY, W_SILT_BODY, turb) * down_light * (vec3<f32>(1.0) - trans);

    // Schlick Fresnel sky reflection and the crisp sun glint.
    let cosv = clamp(dot(-d, n), 0.0, 1.0);
    let fres = W_F0 + (1.0 - W_F0) * pow(1.0 - cosv, 5.0);
    var r = reflect(d, n);
    r.y = max(r.y, 0.02);
    r = normalize(r);
    let sd = max(dot(r, sun), 0.0);
    let glint_gate = clamp(sun_i, 0.0, 1.0);
    // The full sky (clouds, sun disk and halo) reflects; only a sharp sparkle of the rippled
    // sun is added on top, shadowed like the surface.
    let refl = sky(r) + sun_c * (vis * glint_gate) * (pow(sd, 800.0) * 4.0);

    var lit = body * (1.0 - fres) + refl * fres;
    // Transmittance as one number: the framebuffer behind the water keeps this share of itself.
    let trans_s = dot(trans, vec3<f32>(0.4, 0.4, 0.2));
    var alpha = 1.0 - trans_s * (1.0 - fres);
    // The wet rim thins out to nothing instead of ending in a hard edge.
    let edge = smoothstep(0.0, 0.03, select(raw_path, min(raw_path, in.depth_h * 4.0), hydro));
    if (foam > 0.0) {
        let foam_lit = W_FOAM_ALBEDO * (sun_c * (max(n.y * sun.y, 0.0) * sun_i * vis) + sky_irr);
        let k = foam * 0.9;
        lit = mix(lit, foam_lit, k);
        alpha = mix(alpha, 1.0, k);
    }
    lit *= edge;
    alpha *= edge;

    // Aerial perspective: the water takes the fog colour with distance; the bed behind is
    // fogged already.
    let cam_y = frame.cam_pos.y;
    let avg_y = cam_y + 0.5 * d.y * dist;
    let height_density = mix(0.65, 1.35, exp(-max(avg_y, 0.0) * 0.0045));
    let fog = 1.0 - exp(-dist * frame.params.y * 1.25 * height_density);
    let mie = pow(max(dot(d, sun), 0.0), 6.0) * (0.20 + 0.45 * sunset) * night_scale();
    let fog_col = sky_base(d) * vec3<f32>(0.93, 0.98, 1.08) + sun_c * (mie * 0.65);
    lit = mix(lit, fog_col * alpha, fog);
    lit = apply_underwater(lit, in.rel);
    return vec4<f32>(finish(lit).rgb, alpha);
}
