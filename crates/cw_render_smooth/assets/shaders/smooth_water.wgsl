// Smooth water: one transparent pass after the opaque terrain, far terrain, trees and boxes, for
// three geometry sources that share one fragment shader:
//   kind 0: chunk water meshes (liquid voxel tops), vertices chunk-local, offset by the slot,
//   kind 1: the far water mesh (plan water levels), absolute vertices (slot 0),
//   kind 2: the hydro shallow-water grid, vertex-pulled straight from the simulation's GPU
//           buffers (water_grid.wgsl, group 2): one quad per patch between four cell centres.
// Appended to smooth_terrain.wgsl and water_grid.wgsl (frame uniform, sky, shadows, ACES, hydro
// grid access).
//
// Look: the optics of the water material (cw_data `optics`: absorption and scattering per metre,
// in `env`) with Beer-Lambert extinction of the refracted bed over the real view path through the
// water (read from a copy of the depth buffer) and over the depth the sunlight came down, the
// light the water body scatters back (Gordon's R = 0.33 b_b / (a + b_b)), turbidity from the
// suspended sediment the hydro simulates (the hydro surface texture: scattering of the
// sediment, its absorption a share of that), Schlick Fresnel sky reflection with a crisp sun
// glint, multi-scale ripples advected by the flow, gusty "cat's paw" patches on still water, foam
// streaks drawn out along the flow, foam on thin water and fast flow, cascaded shadows, cloud
// shadows and aerial perspective. Reads the simulation's buffers only. The result is
// premultiplied: framebuffer = water + framebuffer * alpha_complement, with alpha =
// 1 - transmittance.

@group(1) @binding(0) var depth_copy: texture_depth_2d;

struct WaterDraw {
    // Hydro patches drawn: first i, first j, patches per row, rows.
    win: vec4<i32>,
    // World (x, z) minimum and maximum of the area the hydro water covers (the far water is not
    // drawn there). Minimum above maximum when no grid is bound.
    rect: vec4<f32>,
}

@group(1) @binding(1) var<uniform> wd: WaterDraw;
// Copy of the finished opaque HDR frame (before the water): the refracted bed and the screen-space
// reflections are read from it.
@group(1) @binding(2) var hdr_copy: texture_2d<f32>;
@group(1) @binding(3) var hdr_samp: sampler;

const NEAR_M: f32 = 0.1;
// Ratio of the irradiance reflectance of a deep water body to b_b / (a + b_b) (Gordon et al.
// 1975; Morel and Prieur 1977).
const W_GORDON_F: f32 = 0.33;
// Backscattered share of the scattering of mineral sediment (Babin et al. 2003: 0.01 to 0.03).
const W_SED_BACKSCATTER: f32 = 0.02;
// Mean cosine of the downwelling light under the surface (the diffuse attenuation is
// (a + b_b) / mu_d; Kirk 1994).
const W_MU_DOWN: f32 = 0.8;
const W_F0: f32 = 0.02;
const W_FOAM_ALBEDO: vec3<f32> = vec3<f32>(0.85, 0.87, 0.90);
// Longest path (m) followed through water; deeper water is opaque for all practical purposes.
const W_MAX_PATH_M: f32 = 8.0;
const W_RIPPLE_NEAR_M: f32 = 30.0;
const W_RIPPLE_FAR_M: f32 = 220.0;
const W_RIPPLE_DETAIL_M: f32 = 60.0;
const W_WIND_DRIFT: vec2<f32> = vec2<f32>(0.10, 0.06);
// Drift of the gust patches ("cat's paws") over still water, m/s: gusts of a 3 m/s breeze.
const W_GUST_DRIFT: vec2<f32> = vec2<f32>(2.2, 1.1);
// Foam streaks are drawn out along the flow above this speed (m/s) and fade beyond 140 m.
const W_STREAK_SPEED: f32 = 0.35;
// Width of the shore foam band; shallow streams of 15 to 20 cm stay clear water.
const W_SHORE_FOAM_M: f32 = 0.05;
// Water thinner than this (m) is a wet film: no Fresnel sheen, no body, it fades to the ground.
const W_THIN_FILM_M: f32 = 0.03;
const SSR_STEPS: i32 = 20;
const SSR_START_M: f32 = 0.6;
const SSR_MAX_M: f32 = 250.0;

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

// Raindrop rings: one drop per cell of `cell_m` per period, at a random point of the cell's middle
// (so its ring never leaves the cell and one cell lookup is enough), expanding and fading; a cell
// only rings in a period with probability `rain`. Returns the surface slope (d height / d x, z).
const W_RAIN_PERIOD_S: f32 = 0.85;
// Ring profile: radius reached at the end of a period (share of the cell), ring sharpness (1 /
// share of the cell) and peak slope.
const W_RAIN_RING_R: f32 = 0.25;
const W_RAIN_RING_K: f32 = 20.0;
const W_RAIN_RING_SLOPE: f32 = 0.7;
// Rings fade out between these distances (m), before they shrink below a pixel.
const W_RAIN_FADE_M: vec2<f32> = vec2<f32>(9.0, 24.0);

fn wv_rain_ring(p: vec2<f32>, t: f32, cell_m: f32, seed: i32, rain: f32) -> vec2<f32> {
    let q = p / cell_m;
    let c = floor(q);
    let ci = vec2<i32>(c);
    let h = wv_hash(ci + vec2<i32>(seed, 3 * seed));
    let cycle = t / W_RAIN_PERIOD_S + h;
    let n = floor(cycle);
    let age = cycle - n;
    // A new drop position and a new chance to fall every period.
    let k = ci * 7 + vec2<i32>(i32(n) * 13, seed);
    if (wv_hash(k + vec2<i32>(91, 17)) > rain) {
        return vec2<f32>(0.0);
    }
    let centre = c + 0.25 + 0.5 * vec2<f32>(wv_hash(k), wv_hash(k + vec2<i32>(5, 11)));
    let off = q - centre;
    let d = length(off);
    let x = (d - age * W_RAIN_RING_R) * W_RAIN_RING_K;
    // Derivative of a Gaussian bump: the ring's leading and trailing slopes, fading as it spreads.
    let fade = (1.0 - age) * (1.0 - age);
    let s = -2.0 * x * exp(-x * x) * fade * W_RAIN_RING_SLOPE;
    return off / max(d, 1.0e-4) * s;
}

// Three offset layers of raindrop rings at `p`, scaled by the rain intensity.
fn wv_rain_slope(p: vec2<f32>, t: f32, rain: f32) -> vec2<f32> {
    return wv_rain_ring(p, t, 0.55, 1, rain)
        + wv_rain_ring(p + vec2<f32>(0.21, 0.37), t + 0.31, 0.43, 2, rain)
        + wv_rain_ring(p + vec2<f32>(0.47, 0.13), t + 0.62, 0.71, 3, rain) * 0.8;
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

// Foam lines drawn out along the flow: the foam pattern in a frame aligned with the velocity,
// stretched along it in proportion to the speed.
fn wv_streak_pattern(p: vec2<f32>, v: vec2<f32>, t: f32) -> f32 {
    let speed = max(length(v), 1.0e-3);
    let along = v / speed;
    let side = vec2<f32>(-along.y, along.x);
    let stretch = 1.0 + 2.2 * min(speed, 4.0);
    let q = vec2<f32>(dot(p, along) / stretch, dot(p, side) * 1.7);
    return wv_foam_pattern(q, vec2<f32>(speed / stretch, 0.0), t);
}

// Gust patches over still water (0 calm .. 1 gusty), drifting with the breeze.
fn wv_gust(p: vec2<f32>, t: f32) -> f32 {
    let g = wv_noise((p - W_GUST_DRIFT * t) * (1.0 / 24.0)) * 0.65
        + wv_noise((p - W_GUST_DRIFT * (t * 1.3)) * (1.0 / 8.0) + vec2<f32>(5.1, 2.7)) * 0.35;
    return smoothstep(0.46, 0.72, g);
}

// ---- screen-space reflections (water only) ----

// Marches `dir` from the camera-relative point `rel` through the opaque depth copy. Returns the
// reflected scene radiance in rgb and the hit weight (edge faded) in a.
fn water_ssr(rel: vec3<f32>, dir: vec3<f32>, size: vec2<f32>, jitter: f32, origin_depth: f32) -> vec4<f32> {
    let growth = pow(SSR_MAX_M / SSR_START_M, 1.0 / f32(SSR_STEPS));
    var t_prev = 0.0;
    var t = SSR_START_M * pow(growth, jitter);
    for (var i = 0; i < SSR_STEPS; i++) {
        let p = rel + dir * t;
        let clip = frame.view_proj * vec4<f32>(p, 1.0);
        if (clip.w <= 0.05) {
            break;
        }
        let uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
        if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) {
            break;
        }
        let sd = textureLoad(depth_copy, vec2<i32>(uv * size), 0);
        if (sd > 0.0) {
            let scene_m = NEAR_M / sd;
            let ray_m = dot(p, frame.cam_fwd.xyz);
            let behind = ray_m - scene_m;
            // Adaptive thickness: thicker far away, where one pixel spans more metres.
            let thick = 0.35 + 0.08 * t;
            // Hits closer to the camera than the water point itself are foreground occluders.
            if (behind > 0.0 && behind < thick && scene_m > origin_depth - 0.5) {
                // Refine between the last miss and this hit.
                var lo = t_prev;
                var hi = t;
                for (var k = 0; k < 4; k++) {
                    let mid = 0.5 * (lo + hi);
                    let pm = rel + dir * mid;
                    let cm = frame.view_proj * vec4<f32>(pm, 1.0);
                    let um = vec2<f32>(cm.x / cm.w * 0.5 + 0.5, 0.5 - cm.y / cm.w * 0.5);
                    let dm = textureLoad(depth_copy, vec2<i32>(clamp(um, vec2<f32>(0.0), vec2<f32>(0.999)) * size), 0);
                    if (dm > 0.0 && dot(pm, frame.cam_fwd.xyz) > NEAR_M / dm) {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                let ph = rel + dir * hi;
                let ch = frame.view_proj * vec4<f32>(ph, 1.0);
                let uvh = clamp(vec2<f32>(ch.x / ch.w * 0.5 + 0.5, 0.5 - ch.y / ch.w * 0.5), vec2<f32>(0.0), vec2<f32>(1.0));
                let e = min(min(uvh.x, 1.0 - uvh.x), min(uvh.y, 1.0 - uvh.y));
                let edge_fade = smoothstep(0.0, 0.12, e) * (1.0 - smoothstep(0.6, 1.0, t / SSR_MAX_M));
                let col = textureSampleLevel(hdr_copy, hdr_samp, uvh, 0.0).rgb;
                return vec4<f32>(min(col, vec3<f32>(64.0)), edge_fade);
            }
        }
        t_prev = t;
        t *= growth;
    }
    return vec4<f32>(0.0);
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
    // The hydro's rain or the weather's (weather.rs), whichever is heavier.
    let rain = max(frame.extra.y, env.weather.x);
    let dist = length(in.rel);
    let d = in.rel / max(dist, 1.0e-4);

    // Path to the opaque bed behind the surface, from the copy of the depth buffer.
    var raw_path = W_MAX_PATH_M;
    let tex_size = vec2<f32>(textureDimensions(depth_copy));
    let uv0 = in.pos.xy / tex_size;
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
    let calm = 1.0 - smoothstep(0.05, 0.35, speed);
    let drift = in.vel + W_WIND_DRIFT * (1.0 - smoothstep(0.0, 0.5, speed));
    // Cat's paws: gusts roughen patches of still water and leave glassy lanes between them.
    let gust = wv_gust(abs_xz, t) * calm * (1.0 - smoothstep(120.0, 600.0, dist));
    let amp = (0.012 + 0.04 * clamp(speed / 3.0, 0.0, 1.0) + 0.03 * rain) * mix(1.0, mix(0.4, 2.2, gust), calm);
    var slope = vec2<f32>(0.0);
    if (fade > 0.0) {
        slope = wv_ripple_slope(abs_xz, drift, t, 2.5) * amp;
        if (dist < W_RIPPLE_DETAIL_M) {
            slope += wv_ripple_slope(abs_xz + vec2<f32>(5.3, 1.9), drift * 1.3, t, 7.0)
                * (amp * 0.35 * (1.0 - dist / W_RIPPLE_DETAIL_M));
        }
    }
    // Raindrop rings near the camera.
    let rain_fade = env.weather.x * (1.0 - smoothstep(W_RAIN_FADE_M.x, W_RAIN_FADE_M.y, dist));
    if (rain_fade > 0.0) {
        slope += wv_rain_slope(abs_xz, t, env.weather.x) * rain_fade;
    }
    let n = normalize(vec3<f32>(-slope.x * fade, 1.0, -slope.y * fade));
    if (view == 2u) {
        return vec4<f32>(finish(n * 0.5 + 0.5).rgb, 1.0);
    }
    if (view != 0u) {
        return vec4<f32>(0.0);
    }

    // Foam: the thin wet edge, fast shallow flow and breaking fast flow.
    let h_flow = select(max(depth_m, 0.05), max(in.depth_h, 0.05), hydro);
    let froude = speed / sqrt(9.81 * h_flow);
    let a_flow = smoothstep(0.8, 1.5, froude) * smoothstep(1.5, 3.0, speed);
    let a_shallow = smoothstep(0.30, 0.05, h_flow) * smoothstep(1.5, 3.5, speed) * 0.6;
    let a_shore = (1.0 - smoothstep(0.02, W_SHORE_FOAM_M, depth_m)) * 0.30
        * (1.0 - smoothstep(50.0, 180.0, dist));
    let amount = clamp(max(max(a_flow, a_shallow), a_shore), 0.0, 1.0);
    var foam = 0.0;
    if (amount > 0.01) {
        let thr = mix(0.72, 0.38, amount);
        foam = amount * smoothstep(thr, thr + 0.12, wv_foam_pattern(abs_xz, drift, t));
    }
    // Streaks: thin lines of foam and bubbles combed out along the current.
    let a_streak = smoothstep(W_STREAK_SPEED, 1.4, speed) * 0.5 * (1.0 - smoothstep(50.0, 140.0, dist));
    if (a_streak > 0.01) {
        let sp = wv_streak_pattern(abs_xz, in.vel, t);
        foam = max(foam, a_streak * smoothstep(0.66, 0.80, sp));
    }

    let sun = frame.sun.xyz;
    let sun_i = frame.sun.w;
    var vis = 0.0;
    if (sun.y > 0.0) {
        vis = sun_visibility(in.rel, vec3<f32>(0.0, 1.0, 0.0), dot(in.rel, frame.cam_fwd.xyz), sun.y)
            * cloud_sun_shadow(in.rel);
    }
    let sun_c = sun_color();
    let sky_irr = sky_irr_up();
    let sunlit = sun_c * (max(sun.y, 0.0) * sun_i * vis);
    // Local point lights: warm light scattered back out of the water body and off the foam, and
    // their glints mirrored in the ripples.
    var pl: PointLit;
    pl.diffuse = vec3<f32>(0.0);
    pl.spec = vec3<f32>(0.0);
    if (NIGHT_FX) {
        pl = point_lights(in.rel, n, -d, 0.12);
        let pl_k = daylight_scale(sunlit, 1.0);
        pl.diffuse *= pl_k;
        pl.spec *= pl_k;
    }

    // Inherent optics: the clear water of the material data plus the suspended sediment the
    // hydro carries in this column (scattering, and absorption a share of it).
    let sed_b = hydro_at(abs_xz).y;
    let a = env.w_absorb.rgb + env.w_suspended.rgb * sed_b;
    let b = env.w_scatter.rgb + vec3<f32>(sed_b);
    let bb = env.w_scatter.rgb * env.w_absorb.w + vec3<f32>(sed_b * W_SED_BACKSCATTER);
    // Beer-Lambert: the image of the bed loses a + b per metre of view path, and the light that
    // lit it lost (a + b_b) / mu_d per metre of depth on the way down.
    let k_down = (a + bb) * (1.0 / W_MU_DOWN);
    let trans = exp(-(a + b) * path - k_down * min(depth_m, W_MAX_PATH_M));
    // Body: light scattered back out of the column (Gordon), filling in what the bed loses.
    let down_light = sunlit + sky_irr + pl.diffuse;
    let body = W_GORDON_F * bb / (a + bb) * down_light * (vec3<f32>(1.0) - trans);

    // Wet film: where the column is thinner than a few centimetres the water has no sheen of its
    // own, so riverbanks never show blue sky paint.
    let thin = smoothstep(0.0, W_THIN_FILM_M, depth_m);

    // Schlick Fresnel reflection: screen-space scene reflection falling back to the sky.
    let cosv = clamp(dot(-d, n), 0.0, 1.0);
    let fres = (W_F0 + (1.0 - W_F0) * pow(1.0 - cosv, 5.0)) * thin;
    var r = reflect(d, n);
    r.y = max(r.y, 0.02);
    r = normalize(r);
    let sd = max(dot(r, sun), 0.0);
    let glint_gate = clamp(sun_i, 0.0, 1.0);
    let sun_glint = sun_c * (vis * glint_gate);
    // Sparkling glitter: a crisp lobe on a high-frequency ripple normal; the lobe broadens with
    // distance where the ripples are sub-pixel (Toksvig: variance widens the lobe).
    var glitter = 0.0;
    if (dist < W_RIPPLE_FAR_M && sun.y > 0.0) {
        let hs = wv_ripple_slope(abs_xz + vec2<f32>(11.7, 4.1), drift * 1.7, t, 16.0)
            * (0.020 + 0.5 * amp) * fade;
        let nh = normalize(vec3<f32>(-hs.x, 1.0, -hs.y));
        var rh = reflect(d, nh);
        rh.y = max(rh.y, 0.0);
        let variance = dot(hs, hs) * 0.5 + dist * 2.0e-5;
        let power = 6000.0 / (1.0 + 6000.0 * variance);
        let norm = (power + 2.0) * 0.15915494;
        glitter = pow(max(dot(normalize(rh), sun), 0.0), power) * norm * 0.05;
    }
    let sky_refl = sky(r) + sun_glint * (pow(sd, 800.0) * 4.0 + glitter);
    var refl = sky_refl;
    if (fres > 0.002 && dist < 800.0) {
        let ssr = water_ssr(in.rel, r, tex_size, ign(in.pos.xy), dot(in.rel, frame.cam_fwd.xyz));
        refl = mix(sky_refl, ssr.rgb + sun_glint * glitter, ssr.a);
    }
    // A gust-roughened patch mirrors a blurred, darker sky than the glassy water beside it.
    refl *= 1.0 - 0.2 * gust;

    // Refracted bed: the hdr copy behind the surface, nudged by the ripple normal while the sample
    // stays underwater (a closer opaque pixel there would smear the bank over the water).
    var uv_r = uv0;
    let uv_try = uv0 + n.xz * (min(depth_m, 1.0) * 0.035);
    if (all(uv_try > vec2<f32>(0.0)) && all(uv_try < vec2<f32>(1.0))) {
        let rd = textureLoad(depth_copy, vec2<i32>(uv_try * tex_size), 0);
        if (rd <= in.pos.z) {
            uv_r = uv_try;
        }
    }
    let bed = textureSampleLevel(hdr_copy, hdr_samp, uv_r, 0.0).rgb;

    var own = body * (1.0 - fres) + refl * fres + pl.spec * thin;
    var through = bed * trans * (1.0 - fres);
    // Transmittance as one number: how much of the haze in front belongs to the water.
    let trans_s = dot(trans, vec3<f32>(0.4, 0.4, 0.2));
    var a_own = 1.0 - trans_s * (1.0 - fres);
    // The wet rim thins out to nothing instead of ending in a hard edge.
    let edge = smoothstep(0.0, 0.03, select(raw_path, min(raw_path, in.depth_h * 4.0), hydro)) * thin;
    if (foam > 0.0) {
        let foam_lit = W_FOAM_ALBEDO * (sun_c * (max(n.y * sun.y, 0.0) * sun_i * vis) + sky_irr + pl.diffuse);
        let k = foam * 0.9;
        own = mix(own, foam_lit, k);
        through *= 1.0 - k;
        a_own = mix(a_own, 1.0, k);
    }

    // Aerial perspective: the water takes the haze with distance; the bed behind is hazed
    // already (the copy holds the composited frame).
    let ap = aerial(in.rel);
    let lit = (own * ap.a + ap.rgb * a_own + through) * edge;
    return vec4<f32>(finish(apply_underwater(lit, in.rel)).rgb, edge);
}
