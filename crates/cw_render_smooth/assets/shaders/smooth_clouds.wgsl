// Volumetric cumulus of the smooth renderer (clouds.rs), after Schneider and Vos 2015 ("The
// real-time volumetric cloudscapes of Horizon Zero Dawn") and Hillaire 2016 ("Physically based
// sky, atmosphere and cloud rendering in Frostbite"):
//
//   cs_noise_shape   128^3  Perlin-Worley (r) and three Worley octaves (gba), tileable (once)
//   cs_noise_detail   32^3  three Worley octaves (rgb) for the erosion of the edges (once)
//   cs_dome          the clear sky view LUT with the clouds composited (sky view parameterisation):
//                    what the water reflects and the sky spherical harmonics integrate
//   cs_shadow        512^2 top-down transmittance of the layer along the sun (every 0.5 s)
//   cs_march         one pixel of every 2 x 2 block of the quarter resolution target per frame
//                    (checkerboard over four frames): <= 48 steps through the layer, 6 towards
//                    the sun, dual-lobe Henyey-Greenstein, Beer-powder, early out at T < 0.02,
//                    aerial perspective from the froxel LUT at the cloud's mean distance
//   cs_reconstruct   the quarter resolution history: fresh samples where they were marched, the
//                    previous frame reprojected (the clouds are at infinity: rotation only) elsewhere
//   fs_composite     full resolution: history upsampled over the finished opaque frame, skipped
//                    where the surface is nearer than the cloud
//
// Lengths are metres in world space (y up). The layer density is the coverage of the weather map
// (the climate's cloud cover; climatology outside it) carved by the noise. Radiance is in scene
// units: `sun.w` is the solar illuminance (pi times the sun intensity), as in smooth_atmos.wgsl.

struct Clouds {
    // xyz = camera world position (m), w = checkerboard frame (0..3)
    cam: vec4<f32>,
    // xyz = forward, w = tan(fov_y / 2)
    cam_fwd: vec4<f32>,
    // xyz = right, w = aspect
    cam_right: vec4<f32>,
    // xyz = up, w = camera altitude over the surface (km) of the atmosphere LUTs
    cam_up: vec4<f32>,
    // xyz = unit vector to the sun, w = solar illuminance (pi times the sun intensity)
    sun: vec4<f32>,
    // Previous frame's unjittered view-projection (directions: w = 0 drops the translation).
    prev_view_proj: mat4x4<f32>,
    // base (m), top (m), extinction (1/m), ambient scale
    layer: vec4<f32>,
    // forward g, backward g, forward weight, powder
    phase: vec4<f32>,
    // 1 / shape period (1/m), 1 / detail period (1/m), wind offset x, z (m, wrapped)
    noise: vec4<f32>,
    // weather map: minimum corner x, z (m), 1 / extent (1/m), climatology coverage
    weather: vec4<f32>,
    // shadow map: minimum corner x, z (m), 1 / extent (1/m), texel size (m)
    shadow: vec4<f32>,
    // quarter resolution target width, height, march target width, height (px)
    sizes: vec4<f32>,
    // x = history valid (0/1), y = aerial perspective far (m), z = camera under water 0..1,
    // w = steps of the primary march
    misc: vec4<f32>,
    // x = storm coverage floor (rain closes the deck), y = grey share of the sky light, zw unused
    storm: vec4<f32>,
    // rgb = tint of the light (white for the sun; after sunset the moon lights the layer, from
    // `sun.xyz`, silver-blue)
    tint: vec4<f32>,
}

@group(0) @binding(0) var<uniform> cl: Clouds;
@group(0) @binding(1) var shape_out: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(2) var detail_out: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(3) var shape_tex: texture_3d<f32>;
@group(0) @binding(4) var detail_tex: texture_3d<f32>;
@group(0) @binding(5) var weather_tex: texture_2d<f32>;
@group(0) @binding(6) var samp_repeat: sampler;
@group(0) @binding(7) var samp_clamp: sampler;
@group(0) @binding(8) var trans_lut: texture_2d<f32>;
@group(0) @binding(9) var sky_clear: texture_2d<f32>;
@group(0) @binding(10) var aerial_lut: texture_3d<f32>;
@group(0) @binding(11) var dome_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(12) var march_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(13) var march_dist_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(14) var march_in: texture_2d<f32>;
@group(0) @binding(15) var march_dist_in: texture_2d<f32>;
@group(0) @binding(16) var hist_in: texture_2d<f32>;
@group(0) @binding(17) var hist_dist_in: texture_2d<f32>;
@group(0) @binding(18) var hist_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(19) var hist_dist_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(20) var shadow_out: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(21) var scene_depth: texture_depth_2d;

const PI: f32 = 3.14159265;
const TAU: f32 = 6.2831853;
// Planet and atmosphere radius (km), keep in sync with smooth_atmos.wgsl.
const RG: f32 = 6360.0;
const RT: f32 = 6460.0;
const T_SIZE: vec2<f32> = vec2<f32>(256.0, 64.0);
const SV_SIZE: vec2<f32> = vec2<f32>(192.0, 108.0);
const AP_SIZE: f32 = 32.0;
// Average ground albedo under the clouds (lights their undersides).
const GROUND_ALBEDO: vec3<f32> = vec3<f32>(0.22, 0.20, 0.16);
// Longest distance (m) the layer is marched along a ray, and where the clouds have faded into
// the haze of the horizon.
const MAX_SLAB_M: f32 = 9000.0;
const FADE_FROM_M: f32 = 26000.0;
const FADE_TO_M: f32 = 52000.0;
const NEAR_M: f32 = 0.1;
const SHADOW_SIZE: f32 = 512.0;
// 5th and 95th percentiles of the eroded shape noise (measured on the bake).
const BASE_LO: f32 = 0.33;
// Weight of a fresh march in the reconstructed history.
const HISTORY_BLEND: f32 = 0.25;
const BASE_HI: f32 = 0.91;
// Multiple scattering octaves (Wrenninge et al. 2013): each octave scatters `MS_SCATTER` as
// much, sees `MS_EXTINCTION` of the optical depth and `MS_ECCENTRICITY` of the phase anisotropy.
const MS_OCTAVES: i32 = 3;
const MS_SCATTER: f32 = 0.5;
const MS_EXTINCTION: f32 = 0.5;
const MS_ECCENTRICITY: f32 = 0.5;

// ---- hashing and tileable noise (bake only) ----

fn hash_u(x: u32) -> u32 {
    var h = x * 0x9e3779b9u;
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    return h ^ (h >> 16u);
}

fn hash3u(p: vec3<u32>, seed: u32) -> u32 {
    return hash_u(p.x ^ hash_u(p.y ^ hash_u(p.z ^ seed)));
}

fn hash3f(p: vec3<u32>, seed: u32) -> vec3<f32> {
    let h = hash3u(p, seed);
    return vec3<f32>(
        f32(h & 1023u),
        f32((h >> 10u) & 1023u),
        f32((h >> 20u) & 1023u)) * (1.0 / 1023.0);
}

fn wrap3(c: vec3<i32>, period: i32) -> vec3<u32> {
    return vec3<u32>(((c % period) + period) % period);
}

// Tileable Worley noise: 1 - distance to the nearest feature point (one per cell), `period`
// cells over the unit cube.
fn worley(p: vec3<f32>, period: i32, seed: u32) -> f32 {
    let q = p * f32(period);
    let cell = vec3<i32>(floor(q));
    let f = q - floor(q);
    var best = 1.0e9;
    for (var z = -1; z <= 1; z++) {
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                let o = vec3<i32>(x, y, z);
                let pt = vec3<f32>(o) + hash3f(wrap3(cell + o, period), seed);
                let d = pt - f;
                best = min(best, dot(d, d));
            }
        }
    }
    return clamp(1.0 - sqrt(best), 0.0, 1.0);
}

// Tileable gradient (Perlin) noise in [-1, 1], `period` cells over the unit cube.
fn grad_at(c: vec3<i32>, period: i32, seed: u32, d: vec3<f32>) -> f32 {
    let g = hash3f(wrap3(c, period), seed) * 2.0 - 1.0;
    return dot(normalize(g + vec3<f32>(1.0e-4)), d);
}

fn perlin(p: vec3<f32>, period: i32, seed: u32) -> f32 {
    let q = p * f32(period);
    let c = vec3<i32>(floor(q));
    let f = q - floor(q);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let n000 = grad_at(c, period, seed, f);
    let n100 = grad_at(c + vec3<i32>(1, 0, 0), period, seed, f - vec3<f32>(1.0, 0.0, 0.0));
    let n010 = grad_at(c + vec3<i32>(0, 1, 0), period, seed, f - vec3<f32>(0.0, 1.0, 0.0));
    let n110 = grad_at(c + vec3<i32>(1, 1, 0), period, seed, f - vec3<f32>(1.0, 1.0, 0.0));
    let n001 = grad_at(c + vec3<i32>(0, 0, 1), period, seed, f - vec3<f32>(0.0, 0.0, 1.0));
    let n101 = grad_at(c + vec3<i32>(1, 0, 1), period, seed, f - vec3<f32>(1.0, 0.0, 1.0));
    let n011 = grad_at(c + vec3<i32>(0, 1, 1), period, seed, f - vec3<f32>(0.0, 1.0, 1.0));
    let n111 = grad_at(c + vec3<i32>(1, 1, 1), period, seed, f - vec3<f32>(1.0, 1.0, 1.0));
    return mix(mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
        mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y), u.z);
}

fn remap(v: f32, lo: f32, hi: f32, new_lo: f32, new_hi: f32) -> f32 {
    return new_lo + (v - lo) * (new_hi - new_lo) / max(hi - lo, 1.0e-5);
}

fn worley_fbm(p: vec3<f32>, period: i32, seed: u32) -> f32 {
    return worley(p, period, seed) * 0.625
        + worley(p, period * 2, seed + 1u) * 0.25
        + worley(p, period * 4, seed + 2u) * 0.125;
}

@compute @workgroup_size(4, 4, 4)
fn cs_noise_shape(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = 128u;
    if (any(id >= vec3<u32>(size))) {
        return;
    }
    let p = (vec3<f32>(id) + 0.5) / f32(size);
    // Perlin fbm (4 octaves), dilated by the low Worley octaves: billowy cauliflower blobs.
    var pf = 0.0;
    var amp = 0.5;
    var period = 4;
    for (var i = 0; i < 4; i++) {
        pf += amp * perlin(p, period, 11u + u32(i));
        amp *= 0.5;
        period *= 2;
    }
    // The fbm sum stays within about +-0.1 of zero: stretch it to fill 0..1, then dilate it
    // lightly with the inverted low Worley octaves.
    pf = clamp(pf * 2.0 + 0.5, 0.0, 1.0);
    let w0 = worley_fbm(p, 4, 101u);
    let pw = clamp(remap(pf, (w0 - 1.0) * 0.3, 1.0, 0.0, 1.0), 0.0, 1.0);
    let g = worley_fbm(p, 8, 201u);
    let b = worley_fbm(p, 16, 301u);
    let a = worley_fbm(p, 32, 401u);
    textureStore(shape_out, vec3<i32>(id), vec4<f32>(pw, g, b, a));
}

@compute @workgroup_size(4, 4, 4)
fn cs_noise_detail(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = 32u;
    if (any(id >= vec3<u32>(size))) {
        return;
    }
    let p = (vec3<f32>(id) + 0.5) / f32(size);
    textureStore(detail_out, vec3<i32>(id), vec4<f32>(
        worley_fbm(p, 2, 501u), worley_fbm(p, 4, 601u), worley_fbm(p, 8, 701u), 1.0));
}

// ---- atmosphere (copies of smooth_atmos.wgsl) ----

fn ray_sphere_far(r: f32, mu: f32, rad: f32) -> f32 {
    let disc = r * r * (mu * mu - 1.0) + rad * rad;
    if (disc < 0.0) {
        return -1.0;
    }
    return -r * mu + sqrt(disc);
}

fn horizon_cos(h_km: f32) -> f32 {
    return -sqrt(h_km * (2.0 * RG + h_km)) / (RG + h_km);
}

fn t_uv(r: f32, mu: f32) -> vec2<f32> {
    let hh = sqrt(RT * RT - RG * RG);
    let rho = sqrt(max(r * r - RG * RG, 0.0));
    let d = max(ray_sphere_far(r, mu, RT), 0.0);
    let dmin = RT - r;
    let dmax = rho + hh;
    let x_mu = (d - dmin) / max(dmax - dmin, 1.0e-4);
    return vec2<f32>(clamp(x_mu, 0.0, 1.0), clamp(rho / hh, 0.0, 1.0));
}

// Sunlight reaching altitude `h_km` with the sun at cosine `mu` to the local up.
fn sun_transmittance(h_km: f32, mu: f32) -> vec3<f32> {
    if (mu < horizon_cos(h_km)) {
        return vec3<f32>(0.0);
    }
    let uv = t_uv(RG + h_km, mu) * ((T_SIZE - 1.0) / T_SIZE) + 0.5 / T_SIZE;
    return textureSampleLevel(trans_lut, samp_clamp, uv, 0.0).rgb;
}

fn horizon_zenith(h_km: f32) -> f32 {
    return acos(clamp(horizon_cos(h_km), -1.0, 1.0));
}

fn sv_dir(uv: vec2<f32>, zh: f32) -> vec3<f32> {
    let phi = uv.x * TAU;
    var zeta = 0.0;
    if (uv.y < 0.5) {
        let s = (0.5 - uv.y) * 2.0;
        zeta = zh * (1.0 - s * s);
    } else {
        let s = (uv.y - 0.5) * 2.0;
        zeta = zh + (PI - zh) * s * s;
    }
    let sz = sin(zeta);
    return vec3<f32>(sz * sin(phi), cos(zeta), sz * cos(phi));
}

fn sky_uv(dir: vec3<f32>) -> vec2<f32> {
    let zh = horizon_zenith(cl.cam_up.w);
    let zeta = acos(clamp(dir.y, -1.0, 1.0));
    var v = 0.0;
    if (zeta < zh) {
        v = 0.5 - 0.5 * sqrt(max(1.0 - zeta / zh, 0.0));
    } else {
        v = 0.5 + 0.5 * sqrt(max((zeta - zh) / (PI - zh), 0.0));
    }
    let u = fract(atan2(dir.x, dir.z) * 0.15915494 + 1.0);
    return vec2<f32>(u, clamp(v, 0.004, 0.996));
}

fn clear_sky(dir: vec3<f32>) -> vec3<f32> {
    return textureSampleLevel(sky_clear, samp_clamp, sky_uv(dir), 0.0).rgb;
}

// Aerial perspective froxel at distance `dist_m` along the camera-relative direction `dir`
// (rgb in-scattering, a transmittance), clamped to the far end of the froxels.
fn aerial_at(dir: vec3<f32>, dist_m: f32) -> vec4<f32> {
    let vz = max(dot(dir, cl.cam_fwd.xyz), 0.05);
    let tan_y = cl.cam_fwd.w;
    let x = dot(dir, cl.cam_right.xyz) / (vz * tan_y * cl.cam_right.w);
    let y = dot(dir, cl.cam_up.xyz) / (vz * tan_y);
    let uv = clamp(vec2<f32>(0.5 + 0.5 * x, 0.5 - 0.5 * y), vec2<f32>(0.0156), vec2<f32>(0.9844));
    let w = sqrt(min(dist_m / cl.misc.y, 1.0));
    let tz = max(w - 0.015625, 0.015625);
    let ap = textureSampleLevel(aerial_lut, samp_clamp, vec3<f32>(uv, tz), 0.0);
    return mix(vec4<f32>(0.0, 0.0, 0.0, 1.0), ap, min(w * 32.0, 1.0));
}

// ---- the cloud layer ----

fn coverage_at(xz: vec2<f32>) -> f32 {
    let uv = (xz - cl.weather.xy) * cl.weather.z;
    let edge = min(min(uv.x, uv.y), min(1.0 - uv.x, 1.0 - uv.y));
    if (edge <= 0.0) {
        return max(cl.weather.w, cl.storm.x);
    }
    let c = textureSampleLevel(weather_tex, samp_clamp, uv, 0.0).r;
    return max(mix(cl.weather.w, c, smoothstep(0.0, 0.06, edge)), cl.storm.x);
}

// Height of the layer at coverage `cov`: denser cover builds taller cumulus.
fn top_fraction(cov: f32) -> f32 {
    return mix(0.35, 1.0, clamp(cov * 1.25, 0.0, 1.0));
}

// Extinction (1/m) at world position `p`; `h` is the height fraction in the layer. `detail`
// erodes the edges with the small Worley noise (the march does; light and shadow rays don't).
fn density(p: vec3<f32>, h: f32, detail: bool) -> f32 {
    if (h <= 0.0 || h >= 1.0) {
        return 0.0;
    }
    let cov = coverage_at(p.xz);
    if (cov <= 0.01) {
        return 0.0;
    }
    // Rounded bases, tapering tops.
    let tf = top_fraction(cov);
    let grad = smoothstep(0.0, 0.07, h) * (1.0 - smoothstep(tf * 0.55, tf, h));
    if (grad <= 0.0) {
        return 0.0;
    }
    let wind = vec3<f32>(cl.noise.z, 0.0, cl.noise.w);
    // The rising tops lean downwind.
    let q = (p + wind + vec3<f32>(h * h * 400.0, 0.0, 0.0)) * cl.noise.x;
    let n = textureSampleLevel(shape_tex, samp_repeat, vec3<f32>(q.x, q.y * 1.6, q.z), 0.0);
    let wfbm = n.g * 0.625 + n.b * 0.25 + n.a * 0.125;
    // Erode with the higher Worley octaves, then spread the result (5th to 95th percentile of
    // the baked noise) over 0..1 so the covered share of the sky follows `cov`.
    let eroded = remap(n.r, (wfbm - 1.0) * 0.3, 1.0, 0.0, 1.0);
    let base = clamp(remap(eroded, BASE_LO, BASE_HI, 0.0, 1.0), 0.0, 1.0);
    var d = remap(base * grad, 1.0 - cov, 1.0, 0.0, 1.0);
    if (d <= 0.0) {
        return 0.0;
    }
    if (detail) {
        let qd = (p + wind * 1.4) * cl.noise.y;
        let dn = textureSampleLevel(detail_tex, samp_repeat, qd, 0.0);
        let dfbm = dn.r * 0.625 + dn.g * 0.25 + dn.b * 0.125;
        // Wispy undersides, billowy tops.
        let m = mix(dfbm, 1.0 - dfbm, clamp(h * 4.0, 0.0, 1.0));
        d = remap(d, m * 0.4, 1.0, 0.0, 1.0);
        if (d <= 0.0) {
            return 0.0;
        }
    }
    return d * cl.layer.z;
}

fn hg(cos_t: f32, g: f32) -> f32 {
    let k = 1.0 + g * g - 2.0 * g * cos_t;
    return (1.0 - g * g) / (4.0 * PI * k * sqrt(k));
}

// The dual-lobe phase with both eccentricities scaled by `k`.
fn phase_scaled(cos_t: f32, k: f32) -> f32 {
    return mix(hg(cos_t, cl.phase.y * k), hg(cos_t, cl.phase.x * k), cl.phase.z);
}

// Sunlight scattered towards the viewer at a point with optical depth `od` towards the sun:
// the single scattering plus the multiple scattering octaves.
fn sun_scatter(cos_t: f32, od: f32) -> f32 {
    var sum = 0.0;
    var a = 1.0;
    var b = 1.0;
    var c = 1.0;
    for (var o = 0; o < MS_OCTAVES; o++) {
        sum += b * phase_scaled(cos_t, c) * exp(-od * a);
        a *= MS_EXTINCTION;
        b *= MS_SCATTER;
        c *= MS_ECCENTRICITY;
    }
    return sum;
}

// Distances (m) along `dir` from the camera where the ray enters and leaves the layer; empty
// (x >= y) when it misses.
fn slab(dir: vec3<f32>) -> vec2<f32> {
    let y0 = cl.cam.y;
    let base = cl.layer.x;
    let top = cl.layer.y;
    var t0 = 0.0;
    var t1 = 0.0;
    if (y0 < base) {
        if (dir.y <= 1.0e-3) {
            return vec2<f32>(1.0, 0.0);
        }
        t0 = (base - y0) / dir.y;
        t1 = (top - y0) / dir.y;
    } else if (y0 > top) {
        if (dir.y >= -1.0e-3) {
            return vec2<f32>(1.0, 0.0);
        }
        t0 = (top - y0) / dir.y;
        t1 = (base - y0) / dir.y;
    } else {
        t1 = select((base - y0) / min(dir.y, -1.0e-3), (top - y0) / max(dir.y, 1.0e-3), dir.y >= 0.0);
    }
    t1 = min(t1, t0 + MAX_SLAB_M);
    if (t0 > FADE_TO_M) {
        return vec2<f32>(1.0, 0.0);
    }
    return vec2<f32>(t0, t1);
}

struct Lighting {
    // Sun illuminance at the layer (colour times `sun.w`).
    sun: vec3<f32>,
    // Ambient radiance from above (sky) and from below (ground).
    sky: vec3<f32>,
    ground: vec3<f32>,
}

fn lighting() -> Lighting {
    let sun = cl.sun.xyz;
    let mid_km = 0.5 * (cl.layer.x + cl.layer.y) * 0.001;
    var lt: Lighting;
    let t_sun = sun_transmittance(mid_km, sun.y);
    lt.sun = t_sun * cl.tint.rgb * cl.sun.w;
    // Mean radiance of the clear sky: the zenith and two rings at 30 and 10 degrees.
    var sky = clear_sky(vec3<f32>(0.0, 1.0, 0.0)) * 0.4;
    for (var k = 0; k < 4; k++) {
        let a = f32(k) * (TAU / 4.0) + 0.4;
        sky += clear_sky(vec3<f32>(0.866 * sin(a), 0.5, 0.866 * cos(a))) * 0.1;
        sky += clear_sky(vec3<f32>(0.985 * sin(a), 0.174, 0.985 * cos(a))) * 0.05;
    }
    // Under a storm deck multiple scattering greys the sky light inside the cloud.
    sky = mix(sky, vec3<f32>(dot(sky, vec3<f32>(0.2126, 0.7152, 0.0722))), cl.storm.y);
    lt.sky = sky * cl.layer.w;
    // Light the sunlit ground reflects up: albedo / pi times its irradiance.
    let t_ground = sun_transmittance(max(cl.cam_up.w, 0.002), sun.y);
    lt.ground = GROUND_ALBEDO * (t_ground * cl.tint.rgb * (max(sun.y, 0.0) * cl.sun.w / PI) + sky) * cl.layer.w * 0.5;
    return lt;
}

// Optical depth from `p` towards the sun through the layer (6 growing steps, no detail noise).
fn sun_depth(p: vec3<f32>) -> f32 {
    let sun = cl.sun.xyz;
    let thick = cl.layer.y - cl.layer.x;
    var od = 0.0;
    var t = 0.0;
    var step = 0.035 * thick;
    for (var i = 0; i < 6; i++) {
        let s = p + sun * (t + 0.5 * step);
        let h = (s.y - cl.layer.x) / thick;
        if (h >= 1.0 || h <= 0.0) {
            break;
        }
        od += density(s, h, false) * step;
        t += step;
        step *= 1.8;
    }
    return od;
}

struct MarchOut {
    // In-scattered radiance (rgb) and transmittance (a) of the layer along the ray.
    col: vec4<f32>,
    // Transmittance-weighted mean distance (m) of the cloud; 0 where there is none.
    dist: f32,
}

// Marches the layer along `dir` (unit, world) with `steps` steps and `light_steps` towards the
// sun; `jitter` in [0, 1) offsets the samples. Ambient light is attenuated by the height.
fn march(dir: vec3<f32>, steps: i32, jitter: f32, lt: Lighting) -> MarchOut {
    var out: MarchOut;
    out.col = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    out.dist = 0.0;
    let span = slab(dir);
    if (span.x >= span.y) {
        return out;
    }
    let thick = cl.layer.y - cl.layer.x;
    let cos_vs = dot(dir, cl.sun.xyz);
    // Powder only darkens edges seen with the sun behind the viewer.
    let powder_w = clamp(cl.phase.w * 0.25, 0.0, 1.0) * (0.5 - 0.5 * cos_vs);
    let dt = (span.y - span.x) / f32(steps);
    var t = span.x + dt * jitter;
    var trans = 1.0;
    var lum = vec3<f32>(0.0);
    var dist_w = 0.0;
    var dist_sum = 0.0;
    var i = 0;
    loop {
        if (i >= steps || t > span.y) {
            break;
        }
        let p = cl.cam.xyz + dir * t;
        let h = (p.y - cl.layer.x) / thick;
        let sigma = density(p, h, true);
        if (sigma > 0.0) {
            let od_sun = sun_depth(p);
            // Beer-Lambert along the light ray with the multiple scattering octaves.
            let scatter = sun_scatter(cos_vs, od_sun);
            let powder = mix(1.0, 1.0 - exp(-2.0 * od_sun - sigma * 60.0), powder_w);
            let amb = mix(lt.ground, lt.sky, clamp(h * 1.3, 0.0, 1.0))
                * mix(0.55, 1.0, clamp(h, 0.0, 1.0));
            let src = lt.sun * (scatter * powder) + amb;
            let step_t = exp(-sigma * dt);
            let a = trans * (1.0 - step_t);
            lum += src * a;
            dist_sum += t * a;
            dist_w += a;
            trans *= step_t;
            if (trans < 0.02) {
                // Opaque enough: the last 2 % would see about the same light. Treat the cloud as
                // opaque so the sun disk behind it never leaks through.
                lum /= 1.0 - trans;
                trans = 0.0;
                break;
            }
        }
        t += dt;
        i++;
    }
    if (dist_w <= 0.0) {
        return out;
    }
    let dist = dist_sum / dist_w;
    // Fade into the horizon haze, then aerial perspective at the cloud's distance.
    let fade = 1.0 - smoothstep(FADE_FROM_M, FADE_TO_M, dist);
    let ap = aerial_at(dir, dist);
    let opacity = (1.0 - trans) * fade;
    out.col = vec4<f32>((lum * fade) * ap.a + ap.rgb * opacity, 1.0 - opacity);
    out.dist = dist;
    return out;
}

// Interleaved gradient noise (Jimenez 2014), the per-pixel march offset.
fn ign(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// World direction of the pixel at `ndc` (unjittered).
fn ray_dir(ndc: vec2<f32>) -> vec3<f32> {
    let tan_y = cl.cam_fwd.w;
    return normalize(cl.cam_fwd.xyz
        + cl.cam_right.xyz * (ndc.x * tan_y * cl.cam_right.w)
        + cl.cam_up.xyz * (ndc.y * tan_y));
}

// Pixel of block `b` of the quarter resolution target marched in checkerboard frame `k`.
fn checker(k: u32) -> vec2<u32> {
    // Bayer order: (0, 0), (1, 1), (1, 0), (0, 1).
    let o = array<vec2<u32>, 4>(vec2<u32>(0u, 0u), vec2<u32>(1u, 1u), vec2<u32>(1u, 0u), vec2<u32>(0u, 1u));
    return o[k & 3u];
}

fn quarter_ndc(px: vec2<f32>) -> vec2<f32> {
    return vec2<f32>((px.x + 0.5) / cl.sizes.x * 2.0 - 1.0, 1.0 - (px.y + 0.5) / cl.sizes.y * 2.0);
}

// ---- passes ----

@compute @workgroup_size(8, 8, 1)
fn cs_dome(@builtin(global_invocation_id) id: vec3<u32>) {
    if (f32(id.x) >= SV_SIZE.x || f32(id.y) >= SV_SIZE.y) {
        return;
    }
    let uv = (vec2<f32>(id.xy) + 0.5) / SV_SIZE;
    let dir = sv_dir(uv, horizon_zenith(cl.cam_up.w));
    let clear = textureSampleLevel(sky_clear, samp_clamp, uv, 0.0).rgb;
    var col = clear;
    var vis = 1.0;
    if (dir.y > 0.0) {
        let m = march(dir, 24, 0.5, lighting());
        col = clear * m.col.a + m.col.rgb;
        vis = m.col.a;
    }
    textureStore(dome_out, vec2<i32>(id.xy), vec4<f32>(min(col, vec3<f32>(60000.0)), vis));
}

@compute @workgroup_size(8, 8, 1)
fn cs_shadow(@builtin(global_invocation_id) id: vec3<u32>) {
    if (f32(id.x) >= SHADOW_SIZE || f32(id.y) >= SHADOW_SIZE) {
        return;
    }
    let sun = cl.sun.xyz;
    let xz = cl.shadow.xy + (vec2<f32>(id.xy) + 0.5) * cl.shadow.w;
    let thick = cl.layer.y - cl.layer.x;
    // From the cloud base towards the sun, through the whole layer (8 steps, no detail).
    let mu = max(sun.y, 0.08);
    let len = min(thick / mu, 9000.0);
    let n = 8;
    let dt = len / f32(n);
    var od = 0.0;
    for (var i = 0; i < n; i++) {
        let p = vec3<f32>(xz.x, cl.layer.x, xz.y) + sun * ((f32(i) + 0.5) * dt);
        let h = (p.y - cl.layer.x) / thick;
        od += density(p, h, false) * dt;
    }
    // Light diffused through the cloud keeps some of the shadow lit (multiple scattering).
    let t = max(exp(-od), exp(-od * 0.25) * 0.3);
    textureStore(shadow_out, vec2<i32>(id.xy), vec4<f32>(t, 0.0, 0.0, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_march(@builtin(global_invocation_id) id: vec3<u32>) {
    if (f32(id.x) >= cl.sizes.z || f32(id.y) >= cl.sizes.w) {
        return;
    }
    let k = u32(cl.cam.w);
    let px = id.xy * 2u + checker(k);
    let dir = ray_dir(quarter_ndc(vec2<f32>(px)));
    var m: MarchOut;
    m.col = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    m.dist = 0.0;
    if (cl.misc.z < 0.999) {
        let jitter = fract(ign(vec2<f32>(px)) + f32(k) * 0.618034);
        m = march(dir, i32(cl.misc.w), jitter, lighting());
    }
    textureStore(march_out, vec2<i32>(id.xy), m.col);
    textureStore(march_dist_out, vec2<i32>(id.xy), vec4<f32>(m.dist, 0.0, 0.0, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_reconstruct(@builtin(global_invocation_id) id: vec3<u32>) {
    if (f32(id.x) >= cl.sizes.x || f32(id.y) >= cl.sizes.y) {
        return;
    }
    let k = u32(cl.cam.w);
    let block = vec2<i32>(id.xy / 2u);
    let fresh = all((id.xy & vec2<u32>(1u)) == checker(k));
    let cur = textureLoad(march_in, block, 0);
    let cur_d = textureLoad(march_dist_in, block, 0).r;
    var col = cur;
    var dist = cur_d;
    if (cl.misc.x > 0.5) {
        // Where this direction was last frame (the sky is at infinity: rotation only).
        let dir = ray_dir(quarter_ndc(vec2<f32>(id.xy)));
        let prev = cl.prev_view_proj * vec4<f32>(dir, 0.0);
        if (prev.w > 1.0e-4) {
            let uv = vec2<f32>(prev.x / prev.w * 0.5 + 0.5, 0.5 - prev.y / prev.w * 0.5);
            if (all(uv > vec2<f32>(0.0)) && all(uv < vec2<f32>(1.0))) {
                let h = textureSampleLevel(hist_in, samp_clamp, uv, 0.0);
                let hd = textureSampleLevel(hist_dist_in, samp_clamp, uv, 0.0).r;
                if (fresh) {
                    // Exponential history over the jittered marches (a fresh sample every fourth
                    // frame): about 16 frames of memory, so the march jitter averages out.
                    col = mix(h, cur, HISTORY_BLEND);
                    dist = mix(hd, cur_d, HISTORY_BLEND);
                } else {
                    col = h;
                    dist = hd;
                }
            }
        }
    }
    textureStore(hist_out, vec2<i32>(id.xy), col);
    textureStore(hist_dist_out, vec2<i32>(id.xy), vec4<f32>(dist, 0.0, 0.0, 1.0));
}

// ---- composite (full resolution, blended over the opaque frame) ----

struct CompositeOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
}

@vertex
fn vs_composite(@builtin(vertex_index) i: u32) -> CompositeOut {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    let ndc = p * 2.0 - 1.0;
    return CompositeOut(vec4<f32>(ndc, 0.0, 1.0), ndc);
}

// Premultiplied: framebuffer = rgb + framebuffer * a.
@fragment
fn fs_composite(in: CompositeOut) -> @location(0) vec4<f32> {
    let size = vec2<f32>(textureDimensions(scene_depth));
    let uv = in.pos.xy / size;
    let c = textureSampleLevel(hist_in, samp_clamp, uv, 0.0);
    if (c.a >= 0.999) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let front = textureSampleLevel(hist_dist_in, samp_clamp, uv, 0.0).r;
    let d = textureLoad(scene_depth, vec2<i32>(in.pos.xy), 0);
    var vis = 1.0;
    if (d > 0.0) {
        let dir = ray_dir(in.ndc);
        let scene_m = (NEAR_M / d) / max(dot(dir, cl.cam_fwd.xyz), 1.0e-3);
        vis = smoothstep(0.85, 1.0, scene_m / max(front, 1.0));
    }
    vis *= 1.0 - cl.misc.z;
    return vec4<f32>(c.rgb * vis, 1.0 - (1.0 - c.a) * vis);
}
