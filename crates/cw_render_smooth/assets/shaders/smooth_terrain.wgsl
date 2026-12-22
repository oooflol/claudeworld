// Smooth terrain: sky background, the chunk meshes and the far mesh, lit like the ray marcher's
// "look B" (sun + hemisphere ambient + ground bounce + GGX + aerial perspective), with cascaded
// shadow maps and a subtle procedural micro-grain. Every scene shader writes linear, exposed HDR
// colour; tone mapping and the sRGB encode happen once in smooth_resolve.wgsl. The opaque passes
// also write a screen-space motion vector for the temporal upscaler.

struct Frame {
    view_proj: mat4x4<f32>,
    shadow_vp: array<mat4x4<f32>, 3>,
    // Per cascade: x = far edge of the slice (m of view depth), y = world size of a shadow texel
    // (m), z = depth range of the cascade (m).
    cascade: array<vec4<f32>, 3>,
    cam_pos: vec4<f32>,
    // xyz = unit vector to the sun, w = sun intensity (already faded at the horizon).
    sun: vec4<f32>,
    // xyz = forward, w = tan(fov_y / 2)
    cam_fwd: vec4<f32>,
    // xyz = right, w = aspect
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    // exposure, fog density (1/m), ambient multiplier, daylight (1 day .. 0 night)
    params: vec4<f32>,
    // view mode, 1 when the target is sRGB (hardware encodes), loaded-mask columns x and z
    misc: vec4<u32>,
    // x = animation time (s), y = rain 0..1, z = camera under water 0..1
    extra: vec4<f32>,
    // x = number of point lights
    lights_info: vec4<u32>,
    // Previous frame's unjittered view-projection applied to this frame's camera-relative
    // positions (it includes the camera translation between the two frames).
    prev_view_proj: mat4x4<f32>,
    // xy = projection jitter (NDC), zw = size of the internal render target (px)
    jitter: vec4<f32>,
    // x = frame index (0 with TAA off), y = animation time step since the previous frame (s)
    taa_info: vec4<f32>,
    // Per light i: [2i] = camera-relative position (m) and radius (m), [2i + 1] = linear colour
    // times intensity and flicker amplitude.
    lights: array<vec4<f32>, 128>,
}

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> offsets: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> loaded_mask: array<u32>;
@group(0) @binding(3) var shadow_map: texture_depth_2d_array;
@group(0) @binding(4) var shadow_sampler: sampler_comparison;

const SUN_COLOR: vec3<f32> = vec3<f32>(1.0, 0.93, 0.80);
const SKY_HORIZON: vec3<f32> = vec3<f32>(0.62, 0.76, 0.93);
const SKY_ZENITH: vec3<f32> = vec3<f32>(0.10, 0.26, 0.64);
const SKY_DISPLAY_SCALE: f32 = 0.62;
const NIGHT_FLOOR: f32 = 0.1;
const LOOK_SUN_COLOR: vec3<f32> = vec3<f32>(1.0, 0.93, 0.82);
const LOOK_SKY_IRR: vec3<f32> = vec3<f32>(0.34, 0.57, 0.97);
const LOOK_GROUND_ALBEDO: vec3<f32> = vec3<f32>(0.32, 0.23, 0.14);
const CHUNK_M: f32 = 3.2;
// Far terrain over a loaded column is pushed down by this much (no z-fighting with the voxels).
const FAR_DIP_M: f32 = 0.45;
const SHADOW_TEXELS: f32 = 2048.0;

// Pixel position of the fragment being shaded (set by every fragment entry point), for the
// screen-space shadow filter rotation.
var<private> g_frag_xy: vec2<f32>;

// Colour and screen-space motion of an opaque fragment.
struct Opaque {
    @location(0) color: vec4<f32>,
    // Current minus previous NDC position, both unjittered.
    @location(1) velocity: vec2<f32>,
}

// Motion vector of the fragment at `frag` (framebuffer position) whose surface point was at
// `prev_clip` (clip space of the previous frame) one frame ago.
fn motion_vector(frag: vec4<f32>, prev_clip: vec4<f32>) -> vec2<f32> {
    let size = frame.jitter.zw;
    let ndc = vec2<f32>(frag.x / size.x * 2.0 - 1.0, 1.0 - frag.y / size.y * 2.0) - frame.jitter.xy;
    return ndc - prev_clip.xy / prev_clip.w;
}

fn night_scale() -> f32 {
    return mix(NIGHT_FLOOR, 1.0, frame.params.w);
}

// Henyey-Greenstein phase function (g = 0.65, normalised so the forward peak is about 1).
fn hg_phase(cos_t: f32) -> f32 {
    let g = 0.65;
    let denom = 1.0 + g * g - 2.0 * g * cos_t;
    return (1.0 - g * g) / (12.566 * denom * sqrt(denom));
}

// Sky without clouds or sun disk (also the fog colour of aerial perspective and the water
// reflection): Rayleigh-style zenith blue and horizon haze, warm sunset band around the sun's
// azimuth, Mie forward-scatter halo, dim blue twilight after sunset.
fn sky_base(dir: vec3<f32>) -> vec3<f32> {
    let up = clamp(dir.y, 0.0, 1.0);
    let sun = frame.sun.xyz;
    let sunset = (1.0 - smoothstep(0.08, 0.40, sun.y)) * smoothstep(-0.08, 0.04, sun.y);
    let sd = dot(dir, sun);
    let horizon_band = pow(1.0 - up, 3.0);
    let zenith = mix(SKY_ZENITH, vec3<f32>(0.14, 0.22, 0.44), sunset * 0.65);
    let horizon = mix(SKY_HORIZON, vec3<f32>(0.92, 0.50, 0.30), sunset * 0.85);
    var col = mix(horizon, zenith, pow(up, 0.5));
    // Mie forward scatter: a warm halo that widens and reddens as the sun gets low.
    let mie = hg_phase(sd) * (0.10 + 0.40 * sunset) * (0.35 + 0.65 * horizon_band);
    col += vec3<f32>(1.3, 0.62, 0.26) * mie;
    // Golden-hour glow hugging the horizon towards the sun.
    let glow = pow(max(sd, 0.0), 2.5) * exp(-up * 5.0) * sunset;
    col += vec3<f32>(1.0, 0.42, 0.16) * (glow * 1.8);
    // Dusk afterglow: the sun is just below the horizon.
    let dusk = smoothstep(-0.25, -0.03, sun.y) * (1.0 - smoothstep(-0.03, 0.05, sun.y));
    col += vec3<f32>(0.55, 0.22, 0.20) * (dusk * pow(max(sd, 0.0), 2.0) * exp(-up * 6.0) * 0.5);
    col = mix(col, horizon * 0.45, clamp(-dir.y * 3.0, 0.0, 1.0));
    return col * (SKY_DISPLAY_SCALE * night_scale());
}

// Altitude (m above sea level) of the flat cloud layer and its wind drift (m/s).
const CLOUD_ALT_M: f32 = 1800.0;
const CLOUD_WIND: vec2<f32> = vec2<f32>(7.0, 3.0);

fn cloud_fbm(p: vec2<f32>, z: f32, octaves: i32) -> f32 {
    var amp = 0.5;
    var freq = 1.0;
    var sum = 0.0;
    var norm = 0.0;
    for (var i = 0; i < octaves; i++) {
        sum += amp * vnoise3(vec3<f32>(p * freq, z * freq + f32(i) * 1.7));
        norm += amp;
        amp *= 0.5;
        freq *= 2.03;
    }
    return sum / norm;
}

// Procedural cloud layer seen along `dir`: rgb colour and coverage alpha. Sun lit warm tops,
// sky tinted undersides, fading into the horizon haze so there is never a hard cut-off.
fn clouds(dir: vec3<f32>) -> vec4<f32> {
    let h = CLOUD_ALT_M - frame.cam_pos.y;
    if (dir.y <= 0.02 || h <= 0.0) {
        return vec4<f32>(0.0);
    }
    let sun = frame.sun.xyz;
    let t_s = frame.extra.x;
    let hit = frame.cam_pos.xz + dir.xz * (h / dir.y) + CLOUD_WIND * t_s;
    let uv = hit / 2600.0;
    let z = t_s * 0.004;
    let n = cloud_fbm(uv, z, 4);
    let d = smoothstep(0.50, 0.68, n);
    if (d <= 0.001) {
        return vec4<f32>(0.0);
    }
    // One cheap tap towards the sun: thicker cloud there shades this point.
    let toward = sun.xz / max(sun.y, 0.25) * 0.05;
    let d_sun = smoothstep(0.50, 0.68, cloud_fbm(uv + toward, z, 2));
    let lit = clamp(1.0 - 0.85 * d_sun + 0.35 * (1.0 - d), 0.0, 1.0);
    let sunset = (1.0 - smoothstep(0.08, 0.40, sun.y)) * smoothstep(-0.08, 0.04, sun.y);
    let sun_c = mix(LOOK_SUN_COLOR, vec3<f32>(1.0, 0.34, 0.12), sunset);
    let sun_amt = frame.sun.w * (1.0 / 3.2);
    let under = sky_base(vec3<f32>(0.0, 1.0, 0.0)) * vec3<f32>(0.80, 0.85, 0.95) + vec3<f32>(0.03, 0.035, 0.05) * night_scale();
    // Silver lining: thin edges forward-scatter the sun.
    let sd = max(dot(dir, sun), 0.0);
    let silver = pow(sd, 6.0) * (1.0 - d) * 1.2;
    let top = sun_c * (sun_amt * (0.55 + 0.75 * lit + silver * lit)) + under * 0.45;
    var col = mix(under, top, lit);
    col += sun_c * (pow(sd, 3.0) * 1.1 * sunset * (0.3 + 0.7 * lit) * min(sun_amt, 1.0));
    let haze = smoothstep(0.02, 0.22, dir.y);
    col = mix(sky_base(dir), col, haze);
    return vec4<f32>(col, d * haze);
}

// Faint stars on the night sky.
fn stars(dir: vec3<f32>) -> vec3<f32> {
    let night = 1.0 - smoothstep(-0.12, 0.0, frame.sun.y);
    if (night <= 0.0 || dir.y <= 0.0) {
        return vec3<f32>(0.0);
    }
    let cell = dir * 160.0;
    let h = hash3(vec3<i32>(floor(cell)));
    if (h < 0.9965) {
        return vec3<f32>(0.0);
    }
    let local = fract(cell) - 0.5;
    let spot = smoothstep(0.35, 0.0, length(local));
    let tint = mix(vec3<f32>(0.8, 0.9, 1.2), vec3<f32>(1.2, 1.0, 0.8), fract(h * 977.0));
    return tint * (spot * night * 0.9 * smoothstep(0.0, 0.1, dir.y) * (h - 0.9965) * 285.0);
}

fn sky(dir: vec3<f32>) -> vec3<f32> {
    let sd = max(dot(dir, frame.sun.xyz), 0.0);
    let sunset = (1.0 - smoothstep(0.08, 0.40, frame.sun.y)) * smoothstep(-0.08, 0.04, frame.sun.y);
    let sun_tint = mix(SUN_COLOR, vec3<f32>(1.0, 0.33, 0.08), sunset * 0.95);
    var col = sky_base(dir);
    let cl = clouds(dir);
    // Sun: crisp disk with a soft limb, plus the near halo; dimmed behind clouds.
    var sun_light = sun_tint * (pow(sd, 300.0) * 0.5 + pow(sd, 12.0) * 0.12);
    if (frame.sun.w > 0.0) {
        sun_light += sun_tint * (smoothstep(0.99975, 0.99992, sd) * 6.0);
    }
    col += sun_light * (1.0 - cl.a);
    col += stars(dir) * (1.0 - cl.a);
    return mix(col, cl.rgb, cl.a);
}

// ---- underwater ----

// Absorption (1/m) of the water the camera is in, red, green, blue.
const UW_ABSORB: vec3<f32> = vec3<f32>(0.34, 0.10, 0.07);

// Deep teal light scattered back towards the camera from the water body.
fn uw_scatter() -> vec3<f32> {
    let sun = frame.sun.xyz;
    let light = (0.25 + 0.75 * clamp(sun.y * 1.4, 0.0, 1.0)) * night_scale();
    return vec3<f32>(0.020, 0.150, 0.185) * light;
}

// Beer-Lambert fog and a faint caustic shimmer when the camera is under water (`extra.z` > 0).
// `rel` is the camera relative position of the shaded point; a big distance suits the sky.
fn apply_underwater(col: vec3<f32>, rel: vec3<f32>) -> vec3<f32> {
    let uw = frame.extra.z;
    if (uw <= 0.0) {
        return col;
    }
    let dist = length(rel);
    var c = col;
    let near = 1.0 - smoothstep(6.0, 40.0, dist);
    if (near > 0.0 && frame.sun.y > 0.0) {
        let wp = frame.cam_pos.xyz + rel;
        let tt = frame.extra.x;
        let a = vnoise3(vec3<f32>(wp.x * 0.9, wp.z * 0.9, tt * 0.35));
        let b = vnoise3(vec3<f32>(wp.x * 1.7 + 11.0, wp.z * 1.7, tt * 0.5 + 5.0));
        let ridge = 1.0 - abs(a + b - 1.0);
        c *= 1.0 + 0.9 * pow(ridge, 8.0) * near * min(frame.sun.w * 0.3, 1.0);
    }
    let trans = exp(-UW_ABSORB * dist);
    let uw_col = c * trans + uw_scatter() * (vec3<f32>(1.0) - trans);
    return mix(col, uw_col, uw);
}

// Linear HDR output of every scene pass: the exposure (with a balanced midday pull-down: high
// sun is pulled down a little, golden hour and dusk stay at full) is applied here, the tone
// mapping happens in the resolve pass. Clamped to what the R11G11B10 target can hold.
fn finish(linear_col: vec3<f32>) -> vec4<f32> {
    let exposure = frame.params.x * mix(1.0, 0.80, smoothstep(0.30, 0.55, frame.sun.y));
    return vec4<f32>(clamp(linear_col * exposure, vec3<f32>(0.0), vec3<f32>(60000.0)), 1.0);
}

// ---- sky pass ----

struct SkyOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
}

@vertex
fn vs_sky(@builtin(vertex_index) i: u32) -> SkyOut {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    let ndc = p * 2.0 - 1.0;
    return SkyOut(vec4<f32>(ndc, 0.0, 1.0), ndc);
}

@fragment
fn fs_sky(in: SkyOut) -> Opaque {
    g_frag_xy = in.pos.xy;
    // The unjittered view direction of this sample.
    let ndc = in.ndc - frame.jitter.xy;
    let tan_y = frame.cam_fwd.w;
    let dir = normalize(frame.cam_fwd.xyz
        + frame.cam_right.xyz * (ndc.x * tan_y * frame.cam_right.w)
        + frame.cam_up.xyz * (ndc.y * tan_y));
    // The sky is at infinity: only the camera rotation moves it.
    let prev = frame.prev_view_proj * vec4<f32>(dir, 0.0);
    let vel = ndc - prev.xy / prev.w;
    if (frame.misc.x != 0u) {
        return Opaque(finish(vec3<f32>(0.02) / frame.params.x), vel);
    }
    return Opaque(finish(apply_underwater(sky(dir), dir * 400.0)), vel);
}

// ---- noise ----

fn hash3(p: vec3<i32>) -> f32 {
    var x = bitcast<u32>(p.x) * 0x8da6b343u ^ bitcast<u32>(p.y) * 0xd8163841u ^ bitcast<u32>(p.z) * 0xcb1ab31fu;
    x = (x ^ (x >> 16u)) * 0x7feb352du;
    x = (x ^ (x >> 15u)) * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return f32(x) * (1.0 / 4294967295.0);
}

fn vnoise3(x: vec3<f32>) -> f32 {
    let i = floor(x);
    let f = x - i;
    let u = f * f * (3.0 - 2.0 * f);
    let b = vec3<i32>(i);
    let c000 = hash3(b);
    let c100 = hash3(b + vec3<i32>(1, 0, 0));
    let c010 = hash3(b + vec3<i32>(0, 1, 0));
    let c110 = hash3(b + vec3<i32>(1, 1, 0));
    let c001 = hash3(b + vec3<i32>(0, 0, 1));
    let c101 = hash3(b + vec3<i32>(1, 0, 1));
    let c011 = hash3(b + vec3<i32>(0, 1, 1));
    let c111 = hash3(b + vec3<i32>(1, 1, 1));
    return mix(mix(mix(c000, c100, u.x), mix(c010, c110, u.x), u.y),
        mix(mix(c001, c101, u.x), mix(c011, c111, u.x), u.y), u.z);
}

// Smooth low-frequency colour variation (6 m and 18 m wavelengths).
fn macro_variation(wp: vec3<f32>) -> vec3<f32> {
    let n1 = vnoise3(wp / 6.0);
    let n2 = vnoise3(wp / 18.0 + vec3<f32>(17.3, 5.1, 9.7));
    let m = (n1 * 0.55 + n2 * 0.45 - 0.5) * 2.0;
    let h = (n2 - 0.5) * 2.0;
    return (1.0 + 0.08 * clamp(m * 1.6, -1.0, 1.0)) * vec3<f32>(1.0 + 0.035 * h, 1.0, 1.0 - 0.035 * h);
}

// Micro-grain: two octaves of value noise (about 6 cm and 2.5 cm), centred on zero.
fn grain(wp: vec3<f32>) -> f32 {
    return vnoise3(wp * 17.0) * 0.6 + vnoise3(wp * 41.0 + vec3<f32>(3.1, 7.7, 1.3)) * 0.4 - 0.5;
}

// Rock crag field: a ridged 3 m octave (crease lines) plus a finer 12 cm octave, in [0, 1].
fn crag(wp: vec3<f32>) -> f32 {
    let r = 1.0 - abs(vnoise3(wp * 3.1) * 2.0 - 1.0);
    return r * 0.65 + vnoise3(wp * 8.3 + vec3<f32>(2.7, 9.1, 4.4)) * 0.35;
}

// ---- terrain pass ----

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) rel: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) rough: f32,
    @location(4) far_flag: f32,
    @location(5) ao: f32,
    @location(6) prev_clip: vec4<f32>,
}

fn column_loaded(abs_xz: vec2<f32>) -> bool {
    let c = vec2<i32>(floor(abs_xz / CHUNK_M));
    let dims = vec2<i32>(i32(frame.misc.z), i32(frame.misc.w));
    if (any(c < vec2<i32>(0)) || any(c >= dims)) {
        return false;
    }
    let bit = u32(c.y * dims.x + c.x);
    return ((loaded_mask[bit >> 5u] >> (bit & 31u)) & 1u) != 0u;
}

@vertex
fn vs_main(
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) rough: f32,
    @location(4) ao: f32,
    @builtin(instance_index) instance: u32,
) -> VsOut {
    let o = offsets[instance];
    var rel = pos + o.xyz;
    if (o.w > 0.5 && column_loaded(pos.xz)) {
        rel.y -= FAR_DIP_M;
    }
    var out: VsOut;
    out.pos = frame.view_proj * vec4<f32>(rel, 1.0);
    out.rel = rel;
    out.normal = normal;
    out.color = color;
    out.rough = rough;
    out.far_flag = o.w;
    out.ao = ao;
    out.prev_clip = frame.prev_view_proj * vec4<f32>(rel, 1.0);
    return out;
}


// Interleaved gradient noise (Jimenez 2014), shifted every frame so the temporal upscaler
// integrates it into a smooth penumbra.
fn ign(pixel: vec2<f32>) -> f32 {
    let p = pixel + vec2<f32>(5.588238 * frame.taa_info.x);
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// 6-tap Vogel-disk PCF (radius ~1.75 shadow texels), rotated per pixel and frame.
fn shadow_pcf(uv: vec2<f32>, ci: i32, depth_ref: f32) -> f32 {
    let texel = 1.0 / SHADOW_TEXELS;
    let rot = ign(g_frag_xy) * 6.2831853;
    let cs = cos(rot);
    let sn = sin(rot);
    var lit = 0.0;
    for (var i = 0; i < 6; i++) {
        let r = sqrt((f32(i) + 0.5) / 6.0) * 1.75 * texel;
        let a = f32(i) * 2.3999632;
        let o = vec2<f32>(cos(a), sin(a)) * r;
        let ro = vec2<f32>(o.x * cs - o.y * sn, o.x * sn + o.y * cs);
        lit += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + ro, ci, depth_ref);
    }
    return lit * (1.0 / 6.0);
}

// Fraction of sun light reaching `rel` (camera-relative metres) on a surface with normal `n`.
fn sun_visibility(rel: vec3<f32>, n: vec3<f32>, view_depth: f32, ndl: f32) -> f32 {
    var ci = 0;
    if (view_depth > frame.cascade[0].x) { ci = 1; }
    if (view_depth > frame.cascade[1].x) { ci = 2; }
    if (view_depth > frame.cascade[2].x) { return 1.0; }
    let info = frame.cascade[ci];
    let offset_m = info.y * (1.5 + 2.5 * (1.0 - clamp(ndl, 0.0, 1.0)));
    let c = frame.shadow_vp[ci] * vec4<f32>(rel + n * offset_m, 1.0);
    let uv = vec2<f32>(c.x * 0.5 + 0.5, 0.5 - c.y * 0.5);
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || c.z > 1.0) {
        return 1.0;
    }
    let depth_ref = c.z - 0.5 * info.y / info.z;
    var vis = shadow_pcf(uv, ci, depth_ref);
    // Cross-fade into the next cascade over the last 15% of cascades 0 and 1.
    if (ci < 2) {
        let far = info.x;
        var near = 0.0;
        if (ci > 0) { near = frame.cascade[ci - 1].x; }
        let start = far - 0.15 * (far - near);
        let w = smoothstep(start, far, view_depth);
        if (w > 0.0) {
            let info2 = frame.cascade[ci + 1];
            let off2 = info2.y * (1.5 + 2.5 * (1.0 - clamp(ndl, 0.0, 1.0)));
            let c2 = frame.shadow_vp[ci + 1] * vec4<f32>(rel + n * off2, 1.0);
            let uv2 = vec2<f32>(c2.x * 0.5 + 0.5, 0.5 - c2.y * 0.5);
            var vis2 = 1.0;
            if (all(uv2 >= vec2<f32>(0.0)) && all(uv2 <= vec2<f32>(1.0)) && c2.z <= 1.0) {
                vis2 = shadow_pcf(uv2, ci + 1, c2.z - 0.5 * info2.y / info2.z);
            }
            vis = mix(vis, vis2, w);
        }
    }
    return vis;
}

// Sum of the local point lights (fires, hot furnaces) on a surface point `rel` (camera-relative
// metres) with unit normal `n`. Smooth falloff to zero at the light's radius times an inverse
// square law, with a lively flicker; `wrap` softens the terminator (foliage).
fn point_light_sum(rel: vec3<f32>, n: vec3<f32>, albedo: vec3<f32>, wrap: f32) -> vec3<f32> {
    var acc = vec3<f32>(0.0);
    let count = min(frame.lights_info.x, 64u);
    let t = frame.extra.x;
    for (var li = 0u; li < count; li++) {
        let pr = frame.lights[2u * li];
        let ci = frame.lights[2u * li + 1u];
        let to_l = pr.xyz - rel;
        let dist = length(to_l);
        if (dist < pr.w) {
            let ldir = to_l / max(dist, 1.0e-3);
            let falloff = clamp(1.0 - dist / pr.w, 0.0, 1.0);
            let att = (falloff * falloff) / (1.0 + 0.35 * dist * dist);
            let flk = 1.0 + ci.w * 0.14 * sin(t * 11.0 + f32(li) * 3.7) * sin(t * 19.3 + f32(li) * 1.9);
            let diff = max((dot(n, ldir) + wrap) / (1.0 + wrap), 0.0);
            acc += albedo * ci.rgb * (att * diff * flk);
        }
    }
    return acc;
}

// Lit colour of an opaque surface point: sun + cascaded shadows, hemisphere ambient, ground
// bounce, GGX highlight, point lights and aerial perspective. `ng` is the geometric normal for
// the shadow offset.
// `ao` (1 = open) scales the ambient light and the specular in cavities.
fn shade_surface(rel: vec3<f32>, n: vec3<f32>, ng: vec3<f32>, albedo: vec3<f32>, rough: f32, ao: f32) -> vec3<f32> {
    let dist = length(rel);
    let d = rel / max(dist, 1.0e-4);
    let sun = frame.sun.xyz;
    let sun_i = frame.sun.w;
    let ndl = dot(n, sun);
    var vis = 0.0;
    if (ndl > 0.0) {
        vis = sun_visibility(rel, ng, dot(rel, frame.cam_fwd.xyz), ndl);
    }
    let sunset = (1.0 - smoothstep(0.02, 0.36, sun.y)) * smoothstep(-0.05, 0.05, sun.y);
    let sky_irr = mix(LOOK_SKY_IRR, vec3<f32>(0.50, 0.42, 0.52), sunset * 0.55) * frame.params.z * night_scale();
    let sun_col = mix(LOOK_SUN_COLOR, vec3<f32>(1.0, 0.60, 0.30), sunset * 0.72);
    let sun_horizontal = sun_col * (sun.y * sun_i);
    let ground_bounce = LOOK_GROUND_ALBEDO * (sun_horizontal + sky_irr);
    let ambient = mix(ground_bounce, sky_irr, 0.5 + 0.5 * n.y);
    var col = albedo * (sun_col * (max(ndl, 0.0) * sun_i * vis) + ambient * ao);

    // GGX specular + Fresnel rim, roughness from the material data.
    let a2 = pow(rough, 4.0);
    let vdir = -d;
    let hv = normalize(sun + vdir);
    let ndh = max(dot(n, hv), 0.0);
    let ndv = max(dot(n, vdir), 1.0e-3);
    let dd = ndh * ndh * (a2 - 1.0) + 1.0;
    let D = a2 / (3.14159 * dd * dd);
    let fres_h = 0.04 + 0.96 * pow(1.0 - max(dot(hv, vdir), 0.0), 5.0);
    let spec = min(D * fres_h * 0.25, 4.0) * max(ndl, 0.0) * sun_i * vis * mix(0.4, 1.0, ao);
    // Fresnel rim: only smooth surfaces catch it, and it takes the surface colour, so dark matte
    // soil never gets a blue-grey grazing sheen.
    let rim = pow(1.0 - ndv, 5.0) * 0.30 * (1.0 - rough) * (1.0 - rough);
    col += sun_col * spec + sky_irr * albedo * rim * max(n.y * 0.5 + 0.5, 0.0) * ao;
    col += point_light_sum(rel, n, albedo, 0.0);

    // Aerial perspective: height-attenuated optical depth plus sun-aligned Mie forward scatter.
    let cam_y = frame.cam_pos.y;
    let avg_y = cam_y + 0.5 * d.y * dist;
    let height_density = mix(0.65, 1.35, exp(-max(avg_y, 0.0) * 0.0045));
    let fog = 1.0 - exp(-dist * frame.params.y * 1.25 * height_density);
    let sd = max(dot(d, sun), 0.0);
    let mie = pow(sd, 6.0) * (0.20 + 0.45 * sunset) * night_scale();
    let fog_tint = mix(vec3<f32>(0.93, 0.98, 1.08), vec3<f32>(0.85, 0.94, 1.10), smoothstep(0.3, 0.7, sun.y));
    let fog_col = sky_base(d) * fog_tint + sun_col * (mie * 0.65);
    return apply_underwater(mix(col, fog_col, fog), rel);
}

@fragment
fn fs_main(in: VsOut) -> Opaque {
    g_frag_xy = in.pos.xy;
    let wp = frame.cam_pos.xyz + in.rel;
    if (in.far_flag > 0.5 && column_loaded(wp.xz)) {
        // Far terrain yields to loaded voxel columns so carved riverbanks, caves and dug holes
        // never show the coarse far-terrain mesh poking through.
        discard;
    }
    let dist = length(in.rel);
    let d = in.rel / max(dist, 1.0e-4);
    var n = normalize(in.normal);
    var albedo = in.color * macro_variation(wp);
    var rough = in.rough;
    // Distance-faded 3D detail: strata and fracture micro-normals on cliffs, grain on ground.
    let detail = 1.0 - smoothstep(40.0, 180.0, dist);
    let steep = smoothstep(0.10, 0.48, 1.0 - abs(n.y));
    let gentle = 1.0 - steep;
    if (detail > 0.0) {
        if (steep > 0.0) {
            // Sedimentary layers: world height warped by low-frequency noise so they undulate.
            let warp = (vnoise3(wp * vec3<f32>(0.04, 0.08, 0.04)) - 0.5) * 14.0
                + (vnoise3(wp * 0.23 + vec3<f32>(5.2, 1.7, 8.3)) - 0.5) * 1.6;
            let ly = wp.y + warp;
            let band = sin(ly * 4.2) * 0.6 + sin(ly * 11.0 + 1.3) * 0.4;
            let layer = hash3(vec3<i32>(0, i32(floor(ly * 1.6)), 3)) - 0.5;
            let tint = vec3<f32>(1.0 + 0.07 * layer, 1.0 + 0.01 * layer, 1.0 - 0.08 * layer);
            let k = steep * detail;
            albedo *= mix(vec3<f32>(1.0), tint * (1.0 + 0.20 * band), k);
            // Fracture micro-normal from the gradient of two noise octaves (ridged: creases).
            let c0 = crag(wp);
            let e = 0.03;
            let grad = vec3<f32>(crag(wp + vec3<f32>(e, 0.0, 0.0)) - c0,
                crag(wp + vec3<f32>(0.0, e, 0.0)) - c0,
                crag(wp + vec3<f32>(0.0, 0.0, e)) - c0) / e;
            n = normalize(n - (grad - n * dot(grad, n)) * (0.20 * k));
            rough = clamp(rough + (0.5 - c0) * 0.25 * k - band * 0.03 * k, 0.05, 1.0);
        }
        if (gentle > 0.0) {
            // Soil / grass / sand grain: a mid octave everywhere, fine octaves close up.
            let mid = vnoise3(wp * 2.3 + vec3<f32>(11.0, 2.0, 4.0)) - 0.5;
            albedo *= 1.0 + mid * 0.08 * gentle * detail;
            let near = 1.0 - smoothstep(12.0, 45.0, dist);
            if (near > 0.0 && in.far_flag < 0.5) {
                let g = grain(wp);
                let w = gentle * near;
                albedo *= 1.0 + g * 0.12 * w;
                rough = clamp(rough + g * 0.12 * w, 0.05, 1.0);
                let e = 0.02;
                let gx = grain(wp + vec3<f32>(e, 0.0, 0.0)) - g;
                let gy = grain(wp + vec3<f32>(0.0, e, 0.0)) - g;
                let gz = grain(wp + vec3<f32>(0.0, 0.0, e)) - g;
                let gr = vec3<f32>(gx, gy, gz) / e;
                n = normalize(n - (gr - n * dot(gr, n)) * (0.012 * w));
            }
        }
    }
    let vel = motion_vector(in.pos, in.prev_clip);
    let view = frame.misc.x;
    if (view == 2u) {
        return Opaque(finish((n * 0.5 + 0.5) / frame.params.x), vel);
    }
    if (view == 1u) {
        return Opaque(finish(albedo / frame.params.x), vel);
    }

    return Opaque(finish(shade_surface(in.rel, n, normalize(in.normal), albedo, rough, in.ao)), vel);
}
