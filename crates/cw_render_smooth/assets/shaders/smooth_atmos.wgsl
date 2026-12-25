// Physically based atmosphere of the smooth renderer after Hillaire 2020 ("A Scalable and
// Production Ready Sky and Atmosphere Rendering Technique"), as five small compute passes:
//
//   cs_transmittance  256 x 64   optical depth to the top of the atmosphere (built once)
//   cs_multiscatter   32 x 32    isotropic multiple scattering approximation (built once)
//   cs_sky_view       192 x 108  clear sky dome radiance around the camera (the volumetric clouds
//                                of smooth_clouds.wgsl composite it into the cloudy sky view)
//   cs_aerial         32^3       camera frustum froxels: in-scattering (rgb) and mean
//                                transmittance (a) out to AP_FAR_M, for aerial perspective
//   cs_sky_sh         1 group    integrates the cloudy sky view into L2 spherical harmonics
//                                (ambient light) and measures the colour of the sun at the camera
//
// Lengths are kilometres in here (planet scale), radiance is per unit solar illuminance and
// is scaled by `atmos.sun.w` (pi times the sun intensity of the scene) when stored, so the
// textures hold scene radiance: a white diffuse surface in full sun shows the sun intensity.
// The group-0 bindings are shared; every pass binds only what it uses.

struct Atmos {
    // xyz = unit vector to the sun, w = solar illuminance scale (pi * sun intensity)
    sun: vec4<f32>,
    // rgb = tint of the key light (white for the sun, silver-blue for the moon), w = height of
    // the key light (y of its unit vector): what the measured "sun" colour of the scene uses
    key: vec4<f32>,
    // xyz = camera world position (m), w = camera altitude over the surface (km)
    cam: vec4<f32>,
    cam_fwd: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    // x = animation time (s), y = aerial perspective distance scale, z = aerial far (m),
    // w = moonlit sky glow (0..1)
    misc: vec4<f32>,
}

struct SkySh {
    // L2 coefficients, already convolved with the cosine lobe and divided by pi: evaluating them
    // along a normal gives the irradiance / pi (what an albedo multiplies).
    c: array<vec4<f32>, 9>,
    // rgb = colour (transmittance) of the sun at the camera
    sun: vec4<f32>,
}

@group(0) @binding(0) var<uniform> atmos: Atmos;
@group(0) @binding(1) var t_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var t_in: texture_2d<f32>;
@group(0) @binding(3) var ms_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var ms_in: texture_2d<f32>;
@group(0) @binding(6) var sv_in: texture_2d<f32>;
@group(0) @binding(7) var ap_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(8) var samp: sampler;
@group(0) @binding(9) var<storage, read_write> sh_out: SkySh;
// The sky view without clouds (smooth_clouds.wgsl composites the clouds into the sky view).
@group(0) @binding(10) var sv_clear_out: texture_storage_2d<rgba16float, write>;

const PI: f32 = 3.14159265;
const TAU: f32 = 6.2831853;
// Planet and atmosphere radius (km).
const RG: f32 = 6360.0;
const RT: f32 = 6460.0;
// Rayleigh scattering (1/km), Mie scattering and extinction (1/km), ozone absorption (1/km).
const R_SCAT: vec3<f32> = vec3<f32>(5.802e-3, 13.558e-3, 33.1e-3);
const M_SCAT: f32 = 3.996e-3;
const M_EXT: f32 = 4.44e-3;
const O_ABS: vec3<f32> = vec3<f32>(0.650e-3, 1.881e-3, 0.085e-3);
const MIE_G: f32 = 0.8;
// Average albedo of the ground seen from space-ish below the horizon.
const GROUND_ALBEDO: vec3<f32> = vec3<f32>(0.22, 0.20, 0.16);
// Faint night sky glow in scene units (airglow and starlight), brighter towards the horizon.
const NIGHT_GLOW: vec3<f32> = vec3<f32>(0.0030, 0.0045, 0.0095);
// Moonlight scattered by the air at full moon (a deep indigo, scene units), added on top.
const MOON_GLOW: vec3<f32> = vec3<f32>(0.0026, 0.0052, 0.0140);

const T_SIZE: vec2<f32> = vec2<f32>(256.0, 64.0);
const MS_SIZE: f32 = 32.0;
const SV_SIZE: vec2<f32> = vec2<f32>(192.0, 108.0);
const AP_SIZE: f32 = 32.0;

// ---- medium ----

struct Medium {
    scat_r: vec3<f32>,
    scat_m: f32,
    ext: vec3<f32>,
}

fn medium_at(h_km: f32) -> Medium {
    let h = max(h_km, 0.0);
    let dr = exp(-h * (1.0 / 8.0));
    let dm = exp(-h * (1.0 / 1.2));
    let dozone = clamp(select(2.6666667 - h * (1.0 / 15.0), h * (1.0 / 15.0) - 0.6666667, h < 25.0), 0.0, 1.0);
    var m: Medium;
    m.scat_r = R_SCAT * dr;
    m.scat_m = M_SCAT * dm;
    m.ext = m.scat_r + vec3<f32>(M_EXT * dm) + O_ABS * dozone;
    return m;
}

fn rayleigh_phase(c: f32) -> f32 {
    return 3.0 / (16.0 * PI) * (1.0 + c * c);
}

fn mie_phase(c: f32) -> f32 {
    let g = MIE_G;
    let k = 1.0 + g * g - 2.0 * g * c;
    return (1.0 - g * g) / (4.0 * PI * k * sqrt(k));
}

// Distance (km) along a ray from radius `r` with cosine `mu` (to the local up) to the sphere of
// radius `rad`, the far hit; negative when it misses.
fn ray_sphere_far(r: f32, mu: f32, rad: f32) -> f32 {
    let disc = r * r * (mu * mu - 1.0) + rad * rad;
    if (disc < 0.0) {
        return -1.0;
    }
    return -r * mu + sqrt(disc);
}

// Cosine (to the local up) of the direction of the horizon seen from altitude `h_km`.
fn horizon_cos(h_km: f32) -> f32 {
    return -sqrt(h_km * (2.0 * RG + h_km)) / (RG + h_km);
}

// ---- transmittance LUT ----

fn t_uv(r: f32, mu: f32) -> vec2<f32> {
    let hh = sqrt(RT * RT - RG * RG);
    let rho = sqrt(max(r * r - RG * RG, 0.0));
    let d = max(ray_sphere_far(r, mu, RT), 0.0);
    let dmin = RT - r;
    let dmax = rho + hh;
    let x_mu = (d - dmin) / max(dmax - dmin, 1.0e-4);
    return vec2<f32>(clamp(x_mu, 0.0, 1.0), clamp(rho / hh, 0.0, 1.0));
}

fn t_params(uv: vec2<f32>) -> vec2<f32> {
    let hh = sqrt(RT * RT - RG * RG);
    let rho = hh * uv.y;
    let r = sqrt(rho * rho + RG * RG);
    let dmin = RT - r;
    let dmax = rho + hh;
    let d = dmin + uv.x * (dmax - dmin);
    var mu = 1.0;
    if (d > 0.0) {
        mu = clamp((hh * hh - rho * rho - d * d) / (2.0 * r * d), -1.0, 1.0);
    }
    return vec2<f32>(r, mu);
}

fn transmittance_to_top(r: f32, mu: f32) -> vec3<f32> {
    // Half-texel remap so the edges of the LUT are hit exactly.
    let uv = t_uv(r, mu) * ((T_SIZE - 1.0) / T_SIZE) + 0.5 / T_SIZE;
    return textureSampleLevel(t_in, samp, uv, 0.0).rgb;
}

@compute @workgroup_size(8, 8, 1)
fn cs_transmittance(@builtin(global_invocation_id) id: vec3<u32>) {
    if (f32(id.x) >= T_SIZE.x || f32(id.y) >= T_SIZE.y) {
        return;
    }
    let uv = (vec2<f32>(id.xy)) / (T_SIZE - 1.0);
    let rm = t_params(uv);
    let r = rm.x;
    let mu = rm.y;
    let len = max(ray_sphere_far(r, mu, RT), 0.0);
    var depth = vec3<f32>(0.0);
    let n = 40;
    let dt = len / f32(n);
    for (var i = 0; i < n; i++) {
        let t = (f32(i) + 0.5) * dt;
        let rr = sqrt(r * r + t * t + 2.0 * r * mu * t);
        depth += medium_at(rr - RG).ext * dt;
    }
    textureStore(t_out, vec2<i32>(id.xy), vec4<f32>(exp(-depth), 1.0));
}

// Sunlight reaching altitude `h_km` (above the surface) when the sun's cosine to the local up is
// `mu`: transmittance through the atmosphere, zero in the shadow of the planet.
fn sun_transmittance(h_km: f32, mu: f32) -> vec3<f32> {
    if (mu < horizon_cos(h_km)) {
        return vec3<f32>(0.0);
    }
    return transmittance_to_top(RG + h_km, mu);
}

// ---- multiple scattering LUT ----

fn ms_uv(h_km: f32, mu_sun: f32) -> vec2<f32> {
    let uv = vec2<f32>(mu_sun * 0.5 + 0.5, clamp(h_km / (RT - RG), 0.0, 1.0));
    return uv * ((MS_SIZE - 1.0) / MS_SIZE) + 0.5 / MS_SIZE;
}

@compute @workgroup_size(8, 8, 1)
fn cs_multiscatter(@builtin(global_invocation_id) id: vec3<u32>) {
    if (f32(id.x) >= MS_SIZE || f32(id.y) >= MS_SIZE) {
        return;
    }
    let uv = vec2<f32>(id.xy) / (MS_SIZE - 1.0);
    let mu_sun = uv.x * 2.0 - 1.0;
    let h = max(uv.y * (RT - RG), 0.0005);
    let sun = vec3<f32>(sqrt(max(1.0 - mu_sun * mu_sun, 0.0)), mu_sun, 0.0);
    let r0 = RG + h;
    let origin = vec3<f32>(0.0, r0, 0.0);
    let horizon = horizon_cos(h);

    var lum = vec3<f32>(0.0);
    var f_ms = vec3<f32>(0.0);
    for (var k = 0; k < 64; k++) {
        let a = (f32(k % 8) + 0.5) / 8.0;
        let b = (f32(k / 8) + 0.5) / 8.0;
        let cz = 1.0 - 2.0 * b;
        let sz = sqrt(max(1.0 - cz * cz, 0.0));
        let dir = vec3<f32>(sz * cos(TAU * a), cz, sz * sin(TAU * a));
        // Distance to the ground or to the top of the atmosphere.
        let hits_ground = dir.y < horizon;
        var t_max = max(ray_sphere_far(r0, dir.y, RT), 0.0);
        if (hits_ground) {
            let disc = r0 * r0 * (dir.y * dir.y - 1.0) + RG * RG;
            t_max = max(-r0 * dir.y - sqrt(max(disc, 0.0)), 0.0);
        }
        let n = 20;
        let dt_s = t_max / f32(n);
        var l = vec3<f32>(0.0);
        var f = vec3<f32>(0.0);
        var thr = vec3<f32>(1.0);
        for (var i = 0; i < n; i++) {
            let t = (f32(i) + 0.5) * dt_s;
            let p = origin + dir * t;
            let rr = length(p);
            let m = medium_at(rr - RG);
            let scat = m.scat_r + vec3<f32>(m.scat_m);
            let step_t = exp(-m.ext * dt_s);
            let mu_s = dot(p / rr, sun);
            let sun_t = sun_transmittance(rr - RG, mu_s);
            let s = sun_t * scat * (1.0 / (4.0 * PI));
            let int_s = (vec3<f32>(1.0) - step_t) / max(m.ext, vec3<f32>(1.0e-9));
            l += thr * s * int_s;
            f += thr * scat * int_s;
            thr *= step_t;
        }
        if (hits_ground) {
            let p = origin + dir * t_max;
            let up = normalize(p);
            let sun_t = sun_transmittance(0.0, dot(up, sun));
            l += thr * sun_t * max(dot(up, sun), 0.0) * (GROUND_ALBEDO / PI);
        }
        lum += l;
        f_ms += f;
    }
    lum *= 1.0 / 64.0;
    f_ms *= 1.0 / 64.0;
    let psi = lum / (vec3<f32>(1.0) - f_ms);
    textureStore(ms_out, vec2<i32>(id.xy), vec4<f32>(psi, 1.0));
}

// ---- ray marching ----

struct Acc {
    l: vec3<f32>,
    t: vec3<f32>,
}

// One ray marching step of length `dt` (km) around `pos` (km, planet centred): adds its
// in-scattered light (single scattering from the sun plus the multiple scattering LUT) and
// attenuates the throughput. Radiance per unit solar illuminance.
fn scatter_step(acc: Acc, pos: vec3<f32>, dt: f32, sun: vec3<f32>, cos_vs: f32) -> Acc {
    var p = pos;
    var rr = length(p);
    if (rr < RG + 0.0005) {
        // A ray below the ground (scaled aerial distances) keeps the surface density.
        p = p * ((RG + 0.0005) / rr);
        rr = RG + 0.0005;
    }
    let h = rr - RG;
    let m = medium_at(h);
    let mu_s = dot(p / rr, sun);
    let sun_t = sun_transmittance(h, mu_s);
    let ms = textureSampleLevel(ms_in, samp, ms_uv(h, mu_s), 0.0).rgb;
    let scat = m.scat_r + vec3<f32>(m.scat_m);
    let s = sun_t * (m.scat_r * rayleigh_phase(cos_vs) + vec3<f32>(m.scat_m * mie_phase(cos_vs))) + ms * scat;
    let step_t = exp(-m.ext * dt);
    let int_s = (s - s * step_t) / max(m.ext, vec3<f32>(1.0e-9));
    var out: Acc;
    out.l = acc.l + acc.t * int_s;
    out.t = acc.t * step_t;
    return out;
}

// ---- sky view LUT ----

fn horizon_zenith(h_km: f32) -> f32 {
    return acos(clamp(horizon_cos(h_km), -1.0, 1.0));
}

// Direction of a sky view texel coordinate: azimuth round the world (0 = +z, 90 degrees = +x),
// a non-linear elevation that spends its rows near the horizon.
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

@compute @workgroup_size(8, 8, 1)
fn cs_sky_view(@builtin(global_invocation_id) id: vec3<u32>) {
    if (f32(id.x) >= SV_SIZE.x || f32(id.y) >= SV_SIZE.y) {
        return;
    }
    let h0 = atmos.cam.w;
    let zh = horizon_zenith(h0);
    let uv = (vec2<f32>(id.xy) + 0.5) / SV_SIZE;
    let dir = sv_dir(uv, zh);
    let sun = atmos.sun.xyz;
    let origin = vec3<f32>(0.0, RG + h0, 0.0);
    let r0 = RG + h0;
    let cos_vs = dot(dir, sun);

    // Where the ray ends: on the ground or at the top of the atmosphere.
    let hits_ground = dir.y < horizon_cos(h0);
    var t_max = max(ray_sphere_far(r0, dir.y, RT), 0.0);
    if (hits_ground) {
        let disc = r0 * r0 * (dir.y * dir.y - 1.0) + RG * RG;
        t_max = max(-r0 * dir.y - sqrt(max(disc, 0.0)), 0.0);
    }
    var acc: Acc;
    acc.l = vec3<f32>(0.0);
    acc.t = vec3<f32>(1.0);
    let n = 24;
    var t_prev = 0.0;
    for (var i = 0; i < n; i++) {
        // Steps grow quadratically: dense sampling where the air is dense.
        let f = f32(i + 1) / f32(n);
        let t_next = t_max * f * f;
        let dt = t_next - t_prev;
        acc = scatter_step(acc, origin + dir * (0.5 * (t_prev + t_next)), dt, sun, cos_vs);
        t_prev = t_next;
    }
    var l = acc.l;
    if (hits_ground) {
        let p = origin + dir * t_max;
        let up = normalize(p);
        let sun_t = sun_transmittance(0.0, dot(up, sun));
        l += acc.t * sun_t * max(dot(up, sun), 0.0) * (GROUND_ALBEDO / PI);
    }
    var col = l * atmos.sun.w + night_glow(dir);

    textureStore(sv_clear_out, vec2<i32>(id.xy), vec4<f32>(min(col, vec3<f32>(60000.0)), 1.0));
}

// Night sky glow along `dir` (airglow and starlight, plus the moonlit air: the same Rayleigh blue
// as the day sky), a little brighter towards the horizon. The sky view adds it whole; the aerial
// perspective adds the share the air in front of a surface scatters.
fn night_glow(dir: vec3<f32>) -> vec3<f32> {
    let horizon = 1.0 - abs(dir.y);
    return NIGHT_GLOW * (0.6 + 0.4 * horizon) + MOON_GLOW * (atmos.misc.w * (0.7 + 0.3 * horizon));
}

// ---- aerial perspective froxels ----

@compute @workgroup_size(8, 8, 1)
fn cs_aerial(@builtin(global_invocation_id) id: vec3<u32>) {
    if (f32(id.x) >= AP_SIZE || f32(id.y) >= AP_SIZE) {
        return;
    }
    let ndc = vec2<f32>((f32(id.x) + 0.5) / AP_SIZE * 2.0 - 1.0, 1.0 - (f32(id.y) + 0.5) / AP_SIZE * 2.0);
    let tan_y = atmos.cam_fwd.w;
    let dir = normalize(atmos.cam_fwd.xyz
        + atmos.cam_right.xyz * (ndc.x * tan_y * atmos.cam_right.w)
        + atmos.cam_up.xyz * (ndc.y * tan_y));
    let sun = atmos.sun.xyz;
    let origin = vec3<f32>(0.0, RG + atmos.cam.w, 0.0);
    let cos_vs = dot(dir, sun);
    // World metres to marched kilometres.
    let scale = atmos.misc.y * 0.001;
    let far_m = atmos.misc.z;
    let glow = night_glow(dir);

    var acc: Acc;
    acc.l = vec3<f32>(0.0);
    acc.t = vec3<f32>(1.0);
    var d_prev = 0.0;
    for (var z = 0; z < 32; z++) {
        let w = f32(z + 1) / AP_SIZE;
        let d_next = far_m * w * w;
        // Two sub-steps per slice.
        let mid = 0.5 * (d_prev + d_next);
        acc = scatter_step(acc, origin + dir * ((0.5 * (d_prev + mid)) * scale), (mid - d_prev) * scale, sun, cos_vs);
        acc = scatter_step(acc, origin + dir * ((0.5 * (mid + d_next)) * scale), (d_next - mid) * scale, sun, cos_vs);
        d_prev = d_next;
        let t_avg = dot(acc.t, vec3<f32>(1.0 / 3.0));
        // The night glow fills in what the air dims, so distant hills and clouds fade into the night
        // sky instead of into black.
        let night = glow * (vec3<f32>(1.0) - acc.t);
        textureStore(ap_out, vec3<i32>(i32(id.x), i32(id.y), z), vec4<f32>(acc.l * atmos.sun.w + night, t_avg));
    }
}

// ---- sky spherical harmonics ----

// The sky view is integrated in blocks of 4 x 4 texels (each read with four bilinear taps that
// cover it exactly): the sky light is smooth, 1296 blocks are plenty and a single workgroup stays
// cheap.
const SH_BLOCKS: vec2<u32> = vec2<u32>(48u, 13u);

// Cosine of the zenith angle at sky view row coordinate `v` (0 = zenith .. 0.5 = horizon).
fn sv_cos_zeta(v: f32, zh: f32) -> f32 {
    let s = (0.5 - v) * 2.0;
    return cos(zh * (1.0 - s * s));
}

var<workgroup> sh_part: array<vec3<f32>, 576>;

@compute @workgroup_size(64, 1, 1)
fn cs_sky_sh(@builtin(local_invocation_index) tid: u32) {
    let h0 = atmos.cam.w;
    let zh = horizon_zenith(h0);
    var acc: array<vec3<f32>, 9>;
    for (var k = 0; k < 9; k++) {
        acc[k] = vec3<f32>(0.0);
    }
    let blocks = SH_BLOCKS.x * SH_BLOCKS.y;
    let texel = 1.0 / SV_SIZE;
    for (var i = tid; i < blocks; i += 64u) {
        let bx = i % SH_BLOCKS.x;
        let by = i / SH_BLOCKS.x;
        let uv = (vec2<f32>(f32(bx), f32(by)) + 0.5) * 4.0 * texel;
        let dir = sv_dir(uv, zh);
        if (dir.y <= 0.0) {
            continue;
        }
        // Solid angle of the block: exact in elevation, linear in azimuth.
        let v0 = f32(by) * 4.0 * texel.y;
        let d_omega = abs(sv_cos_zeta(v0, zh) - sv_cos_zeta(v0 + 4.0 * texel.y, zh)) * (TAU / f32(SH_BLOCKS.x));
        let o = texel * 1.0;
        let c = 0.25 * (textureSampleLevel(sv_in, samp, uv + vec2<f32>(-o.x, -o.y), 0.0).rgb
            + textureSampleLevel(sv_in, samp, uv + vec2<f32>(o.x, -o.y), 0.0).rgb
            + textureSampleLevel(sv_in, samp, uv + vec2<f32>(-o.x, o.y), 0.0).rgb
            + textureSampleLevel(sv_in, samp, uv + vec2<f32>(o.x, o.y), 0.0).rgb);
        let l = min(c, vec3<f32>(60.0)) * d_omega;
        acc[0] += l * 0.282095;
        acc[1] += l * (0.488603 * dir.y);
        acc[2] += l * (0.488603 * dir.z);
        acc[3] += l * (0.488603 * dir.x);
        acc[4] += l * (1.092548 * dir.x * dir.y);
        acc[5] += l * (1.092548 * dir.y * dir.z);
        acc[6] += l * (0.315392 * (3.0 * dir.z * dir.z - 1.0));
        acc[7] += l * (1.092548 * dir.x * dir.z);
        acc[8] += l * (0.546274 * (dir.x * dir.x - dir.y * dir.y));
    }
    for (var k = 0; k < 9; k++) {
        sh_part[tid * 9u + u32(k)] = acc[k];
    }
    workgroupBarrier();
    if (tid < 9u) {
        var sum = vec3<f32>(0.0);
        for (var j = 0u; j < 64u; j++) {
            sum += sh_part[j * 9u + tid];
        }
        // Cosine lobe convolution (A_l / pi): 1, 2/3, 1/4.
        let band = select(select(0.25, 0.6666667, tid < 4u), 1.0, tid == 0u);
        sh_out.c[tid] = vec4<f32>(sum * band, 0.0);
    }
    if (tid == 9u) {
        // The colour of the key light at the camera: the sun's, or the moon's after sunset.
        sh_out.sun = vec4<f32>(sun_transmittance(h0, atmos.key.w) * atmos.key.rgb, 1.0);
    }
}
