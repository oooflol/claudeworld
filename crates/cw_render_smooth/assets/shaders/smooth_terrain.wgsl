// Smooth terrain: sky background, the chunk meshes and the far mesh, lit by the physical
// atmosphere of smooth_atmos.wgsl (sun colour from the transmittance LUT, L2 spherical harmonic
// sky ambient, ground bounce, aerial perspective froxels) plus GGX and cascaded shadow maps.
// The ground is shaded from up to four material ids per vertex: each material samples one of the
// six baked procedural pattern layers (smooth_terrain_bake.wgsl) and the materials are blended by
// height, so soil and turf settle into the hollows of rock instead of fading into it. Every scene shader writes linear HDR scene radiance; the
// auto exposure, tone mapping and the sRGB encode happen once in smooth_resolve.wgsl. The opaque
// passes write four targets: the direct light (sun, specular), the screen-space motion vector for
// the temporal upscaler, the octahedral world normal and the ambient light (sky, bounce, point
// lights). smooth_gtao.wgsl then occludes the ambient light with a half-resolution GTAO, the
// direct light with screen-space contact shadows, and applies the aerial perspective once.

struct Frame {
    view_proj: mat4x4<f32>,
    shadow_vp: array<mat4x4<f32>, 3>,
    // Per cascade: x = far edge of the slice (m of view depth), y = world size of a shadow texel
    // (m), z = depth range of the cascade (m).
    cascade: array<vec4<f32>, 3>,
    cam_pos: vec4<f32>,
    // The key light: xyz = unit vector to the sun, or to the moon after sunset (celestial.rs),
    // w = its intensity (crossing zero at the hand-over, so the shadows never jump).
    sun: vec4<f32>,
    // xyz = forward, w = tan(fov_y / 2)
    cam_fwd: vec4<f32>,
    // xyz = right, w = aspect
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    // exposure (applied by the resolve pass), aerial perspective density scale, ambient
    // multiplier, daylight (1 day .. 0 night)
    params: vec4<f32>,
    // view mode, 1 when the target is sRGB (hardware encodes), loaded-mask columns x and z
    misc: vec4<u32>,
    // x = animation time (s), y = rain 0..1, z = camera under water 0..1
    extra: vec4<f32>,
    // x = number of point lights, y = far surface set drawn (0 or 1: layers and `far_rings` of
    // that set)
    lights_info: vec4<u32>,
    // Previous frame's unjittered view-projection applied to this frame's camera-relative
    // positions (it includes the camera translation between the two frames).
    prev_view_proj: mat4x4<f32>,
    // xy = projection jitter (NDC), zw = size of the internal render target (px)
    jitter: vec4<f32>,
    // x = frame index (0 with TAA off), y = animation time step since the previous frame (s)
    taa_info: vec4<f32>,
    // xyz = unit vector to the moon, w = visibility of the moon disk (0..1)
    moon: vec4<f32>,
    // x = stars and Milky Way (0..1), y = 1 when the key light `sun` is the moon (celestial.rs),
    // z = moonlit sky glow (0..1)
    night: vec4<f32>,
    // Per light i (the nearest that reach the view, lights.rs): [2i] = camera-relative position
    // (m) and radius (m), [2i + 1] = linear colour times intensity times this frame's flicker,
    // and 1 / radius^2 (1/m^2).
    lights: array<vec4<f32>, 64>,
}

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> offsets: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> loaded_mask: array<u32>;
@group(0) @binding(3) var shadow_map: texture_depth_2d_array;
@group(0) @binding(4) var shadow_sampler: sampler_comparison;
// Atmosphere (smooth_atmos.wgsl): sky dome around the camera (rgb radiance, a = sun disk
// visibility behind the clouds), aerial perspective froxels (rgb in-scattering, a mean
// transmittance) and the sky spherical harmonics plus the sun colour.
@group(0) @binding(5) var sky_view: texture_2d<f32>;
@group(0) @binding(6) var aerial_lut: texture_3d<f32>;
@group(0) @binding(7) var atmos_sampler: sampler;

struct SkySh {
    c: array<vec4<f32>, 9>,
    sun: vec4<f32>,
}
@group(0) @binding(8) var<storage, read> sky_sh: SkySh;
// The sky view LUT without clouds, under the per-pixel clouds of the sky pass.
@group(0) @binding(9) var sky_clear: texture_2d<f32>;

// The GPU material table (index = vertex material id; mirrors `MaterialGpu` in terrain_tex.rs),
// the baked pattern layers (terrain_pbr: r height, g albedo modulation, b cavity, a roughness
// modulation; terrain_norm: tangent normal) and their repeating sampler.
struct Mat {
    albedo: vec3<f32>,
    roughness: f32,
    pattern_layer: u32,
    scale_m: f32,
    contrast: f32,
    is_grass: u32,
    // Linear material albedo / mean albedo of its scan set (side projections and top projection).
    scan_tint: vec3<f32>,
    scan_layer: u32,
    scan_top_tint: vec3<f32>,
    scan_top_layer: u32,
    // Porosity (wet soil darkens by up to 45 % of it).
    porosity: f32,
}
@group(0) @binding(10) var<storage, read> materials: array<Mat>;
@group(0) @binding(11) var terrain_pbr: texture_2d_array<f32>;
@group(0) @binding(12) var terrain_norm: texture_2d_array<f32>;
@group(0) @binding(13) var terrain_sampler: sampler;
// Far clipmap surface baked per ring on the CPU (far_surface.rs): r,g = world normal x and z,
// b = forest canopy density, a = share of the second material; the material texture holds the two strongest
// material ids and the weight of the second. `far_rings[r]`: xy = world position of the lower
// corner of ring r's texture, z = 1 / size (m), w = texel size (m); all zero until baked. Two sets
// (double buffered, see far_surface.rs): set s holds layers and windows 4 s .. 4 s + 3.
@group(0) @binding(14) var far_normal_tex: texture_2d_array<f32>;
@group(0) @binding(15) var far_material_tex: texture_2d_array<u32>;
@group(0) @binding(16) var<uniform> far_rings: array<vec4<f32>, 8>;
// Photoscan sets (scan_tex.rs; BC3 / BC5 / BC5 where the device has BC): albedo (sRGB) + height,
// normal xy, per layer (1 / tile_m, hex rotation range in radians, 0, 0), and roughness + AO.
@group(0) @binding(17) var scan_albedo_h: texture_2d_array<f32>;
@group(0) @binding(18) var scan_nrm: texture_2d_array<f32>;
@group(0) @binding(19) var<uniform> scan_sets: array<vec4<f32>, 8>;
@group(0) @binding(20) var scan_rao: texture_2d_array<f32>;
// Volumetric clouds (clouds.rs): top-down transmittance of the layer along the sun (r).
@group(0) @binding(21) var cloud_shadow: texture_2d<f32>;

// Environment of the frame (mirrors `EnvUniform` in renderer.rs).
struct Env {
    // Cloud shadow map: world (x, z) of its minimum corner, 1 / extent (1/m), cloud base (m).
    cloud_map: vec4<f32>,
    // Drift (x, z) of the clouds since the map was baked (m), mean transmittance outside the map,
    // 1 when the map is valid.
    cloud_drift: vec4<f32>,
    // Hydro surface texture: world (x, z) of the centre of texel (0, 0), 1 / extent (1/m), 1 when
    // valid.
    hydro: vec4<f32>,
    // Water optics (cw_data): absorption (1/m) rgb, backscattered share of the scattering.
    w_absorb: vec4<f32>,
    // Scattering (1/m) of the clear water rgb, texel size of the hydro surface texture (m).
    w_scatter: vec4<f32>,
    // Absorption of suspended sediment relative to its scattering rgb.
    w_suspended: vec4<f32>,
    // Wind near the ground (wind.rs): unit direction (x, z) it blows towards, speed (m/s), the
    // distance the gust pattern has travelled (m, wrapped at WIND_GUST_PERIOD_M).
    wind: vec4<f32>,
    // Wind clock (s, wrapped), its step since the previous frame (s), number of bend actors.
    wind_clock: vec4<f32>,
    // Bend actors (player, animals): camera-relative feet position (m) and radius (m).
    bend: array<vec4<f32>, MAX_BEND_ACTORS>,
    // Weather (weather.rs): rain intensity, snowfall intensity, surface wetness, snow cover (0..1).
    weather: vec4<f32>,
    // Snow line (world height, m), spring, autumn and winter weights (summer is the rest: all
    // zero through the summer, which is the unchanged look).
    season: vec4<f32>,
}
// Keep in sync with wind.rs.
const MAX_BEND_ACTORS: u32 = 16u;
@group(0) @binding(22) var<uniform> env: Env;
// Hydro surface (renderer.rs `HydroSurface`): r = soil saturation 0..1, g = scattering (1/m) of
// the suspended sediment of the water column, over the drawn hydro window.
@group(0) @binding(23) var hydro_surface: texture_2d<f32>;
// Seam between the voxel terrain and the far clipmap (seam_field.rs): per far surface set the
// final ring 0 vertex heights (header origin x, origin z, step, n; then n * n heights), then the
// signed distance (m) from each chunk column centre to the edge of the loaded area (header first
// column x, z, columns per side, valid; positive inside).
@group(0) @binding(24) var<storage, read> seam: array<f32>;

const NO_SCAN: u32 = 0xffffffffu;
// Patched to `false` by the renderer when no photoscan set loaded: the scan code then never reaches
// the GPU compiler (it costs registers even where no material uses it).
const SCAN_ENABLED: bool = true;

const LOOK_GROUND_ALBEDO: vec3<f32> = vec3<f32>(0.32, 0.23, 0.14);
// Planet radius (km) and the far end (m) of the aerial perspective froxels: keep in sync with
// smooth_atmos.wgsl and atmos.rs.
const PLANET_KM: f32 = 6360.0;
const AP_FAR_M: f32 = 12000.0;
const NIGHT_FLOOR: f32 = 0.1;
const CHUNK_M: f32 = 3.2;
// Far terrain over the loaded columns is pushed down by this much (no z-fighting with the voxels).
const FAR_DIP_M: f32 = 0.45;
// Words of one far height set and the start of the seam field (keep in sync with seam_field.rs).
const FAR_GRID_WORDS: u32 = 37253u;
const SEAM_FIELD_BASE: u32 = 74506u;
// The seam field saturates at this distance (m; seam_field.rs `FIELD_CLAMP_M`).
const SEAM_CLAMP_M: f32 = 32.0;
// The outer ring of the loaded voxel terrain morphs towards the far heights over this band (m;
// keep in sync with renderer.rs).
const SEAM_MORPH_BAND_M: f32 = 20.0;
// Vertices this far (m) above or below the far surface morph fully / not at all, so only the
// ground surface follows the far terrain (a riser of up to 16 m stays inside the first value's
// reach of the filtered far surface).
const SEAM_MORPH_REACH_M: vec2<f32> = vec2<f32>(9.0, 16.0);
// The far terrain stays opaque this far into the loaded area (m), then dissolves by the second.
const SEAM_KEEP_M: vec2<f32> = vec2<f32>(3.0, 12.0);
const SHADOW_TEXELS: f32 = 2048.0;
// Material slots lighter than this share of the pixel are not evaluated (the pattern samples are
// the cost of a terrain pixel; a few percent of a second material is invisible).
const MIN_SLOT_W: f32 = 0.08;
// Edge of the far ring textures, texels (keep in sync with far_surface.rs).
const FAR_TEXELS: f32 = 256.0;
// Forest canopy shading fades in between these distances (m): the tree impostors fade out at 900.
const CANOPY_FADE_M: vec2<f32> = vec2<f32>(450.0, 900.0);
// The far terrain's own hill-scale shading (re-tiled pattern, macro cavity and roughness) fades in
// between these distances (m): nothing of it at the edge of the loaded voxels (up to about 200 m
// out), so far and voxel ground meet with the same tone.
const FAR_MACRO_M: vec2<f32> = vec2<f32>(200.0, 450.0);
// The far terrain uses the photoscan sets of the voxel terrain out to the first distance (m) and
// the procedural pattern layers from the second on (cross-faded in between).
const FAR_SCAN_M: vec2<f32> = vec2<f32>(200.0, 340.0);

// Pixel position of the fragment being shaded (set by every fragment entry point), for the
// screen-space shadow filter rotation.
var<private> g_frag_xy: vec2<f32>;
// Share of the sun the far terrain's own horizon leaves visible at the fragment being shaded
// (1 where there is no baked horizon): replaces the shadow cascades beyond the last one.
var<private> g_far_vis: f32 = 1.0;
// Wet gloss of the fragment being shaded by `tree_shade` (0 dry): wet bark, rock and wood catch a
// sun highlight and reflect the sky. Set by the scatter and tree fragments before `tree_out`.
var<private> g_wet_gloss: f32 = 0.0;
// Pipeline constants that compile parts of the weather shading out: the water film of wet ground,
// lying snow and the seasonal foliage tint. The voxel terrain draws the variant with only what can
// show this frame (weather.rs `GroundFx`), so code that cannot take effect costs it nothing; every
// other pipeline keeps all of it.
override WET_FX: bool = true;
override SNOW_FX: bool = true;
override SEASON_FX: bool = true;
// Pipeline constant that compiles the night shading out of the water pass (renderer.rs picks the
// variant per frame): the point lights and the stars and moon in `sky`. Every other pipeline
// keeps it.
override NIGHT_FX: bool = true;

// What an opaque fragment writes.
struct Opaque {
    // Direct light (sun diffuse and specular) before aerial perspective; the whole colour of the
    // sky and of the debug views.
    @location(0) color: vec4<f32>,
    // Current minus previous NDC position, both unjittered.
    @location(1) velocity: vec2<f32>,
    // Octahedral world normal.
    @location(2) normal: vec2<f32>,
    // Ambient light (sky, ground bounce, point lights) before aerial perspective.
    @location(3) ambient: vec4<f32>,
}

// Light of a surface point before occlusion and aerial perspective.
struct Lit {
    direct: vec3<f32>,
    ambient: vec3<f32>,
}

// Octahedral encoding of a unit vector into [-1, 1]^2.
fn oct_encode(n: vec3<f32>) -> vec2<f32> {
    var p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if (n.z < 0.0) {
        p = (1.0 - abs(p.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), p >= vec2<f32>(0.0));
    }
    return p;
}

fn oct_decode(e: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) {
        let t = (1.0 - abs(n.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), n.xy >= vec2<f32>(0.0));
        n = vec3<f32>(t.x, t.y, n.z);
    }
    return normalize(n);
}

fn make_opaque(l: Lit, n: vec3<f32>, vel: vec2<f32>) -> Opaque {
    return Opaque(finish(l.direct), vel, oct_encode(n),
        vec4<f32>(clamp(l.ambient, vec3<f32>(0.0), vec3<f32>(60000.0)), 1.0));
}

// A pixel that skips the ambient and contact shadow composite (sky, debug views).
fn make_flat(col: vec3<f32>, n: vec3<f32>, vel: vec2<f32>) -> Opaque {
    return Opaque(finish(col), vel, oct_encode(n), vec4<f32>(0.0, 0.0, 0.0, 1.0));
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

// Colour of the sun at the camera: its transmittance through the atmosphere (white above the
// air, orange-gold when low, black in the planet's shadow).
fn sun_color() -> vec3<f32> {
    return sky_sh.sun.xyz;
}

// Irradiance / pi of the sky towards the normal `n` (what an albedo multiplies), from the L2
// spherical harmonics of the sky view.
fn eval_sky_sh(n: vec3<f32>) -> vec3<f32> {
    var r = sky_sh.c[0].rgb * 0.282095;
    r += sky_sh.c[1].rgb * (0.488603 * n.y) + sky_sh.c[2].rgb * (0.488603 * n.z) + sky_sh.c[3].rgb * (0.488603 * n.x);
    r += sky_sh.c[4].rgb * (1.092548 * n.x * n.y) + sky_sh.c[5].rgb * (1.092548 * n.y * n.z);
    r += sky_sh.c[6].rgb * (0.315392 * (3.0 * n.z * n.z - 1.0));
    r += sky_sh.c[7].rgb * (1.092548 * n.x * n.z) + sky_sh.c[8].rgb * (0.546274 * (n.x * n.x - n.y * n.y));
    return max(r, vec3<f32>(0.0));
}

// Clear and cloudy sky light straight overhead.
fn sky_irr_up() -> vec3<f32> {
    return eval_sky_sh(vec3<f32>(0.0, 1.0, 0.0)) * frame.params.z;
}

// Light arriving from everywhere but the sun at a surface with normal `n`: the sky from above,
// blended with the light the sunlit ground bounces back from below.
fn ambient_light(n: vec3<f32>) -> vec3<f32> {
    let sky = eval_sky_sh(n) * frame.params.z;
    let sun_horizontal = sun_color() * (max(frame.sun.y, 0.0) * frame.sun.w);
    let ground_bounce = LOOK_GROUND_ALBEDO * (sun_horizontal + sky_irr_up());
    return mix(ground_bounce, sky, 0.5 + 0.5 * n.y);
}

// Radiance of the sky dome along `dir` from the sky view LUT (rgb) and the share of the sun disk
// the clouds leave visible (a). Keep the parameterisation in sync with `sv_dir` in
// smooth_atmos.wgsl.
fn sky_uv(dir: vec3<f32>) -> vec2<f32> {
    let h_km = max(frame.cam_pos.y, 2.0) * 0.001;
    let cos_h = -sqrt(h_km * (2.0 * PLANET_KM + h_km)) / (PLANET_KM + h_km);
    let zh = acos(clamp(cos_h, -1.0, 1.0));
    let zeta = acos(clamp(dir.y, -1.0, 1.0));
    var v = 0.0;
    if (zeta < zh) {
        v = 0.5 - 0.5 * sqrt(max(1.0 - zeta / zh, 0.0));
    } else {
        v = 0.5 + 0.5 * sqrt(max((zeta - zh) / (3.14159265 - zh), 0.0));
    }
    let u = fract(atan2(dir.x, dir.z) * 0.15915494 + 1.0);
    // Keep clear of the pole rows.
    return vec2<f32>(u, clamp(v, 0.004, 0.996));
}

fn sky_lut(dir: vec3<f32>) -> vec4<f32> {
    return textureSampleLevel(sky_view, atmos_sampler, sky_uv(dir), 0.0);
}

// ---- volumetric clouds and the hydro surface ----

// Share of the sun the volumetric clouds leave at `rel` (camera relative): the point is
// projected along the sun onto the cloud base and looks up the top-down transmittance map
// (baked at 2 Hz, shifted by the drift of the clouds since). Outside the map the mean
// transmittance of the climatological cover applies. Fades out when the sun is low so sunsets
// stay warm.
fn cloud_sun_shadow(rel: vec3<f32>) -> f32 {
    let sun = frame.sun.xyz;
    let fade = smoothstep(0.04, 0.16, sun.y);
    if (fade <= 0.0 || env.cloud_drift.w < 0.5) {
        return 1.0;
    }
    let wp = frame.cam_pos.xyz + rel;
    let up = env.cloud_map.w - wp.y;
    if (up <= 0.0) {
        return 1.0;
    }
    let p = wp.xz + sun.xz * (up / sun.y) + env.cloud_drift.xy;
    let uv = (p - env.cloud_map.xy) * env.cloud_map.z;
    let edge = min(min(uv.x, uv.y), min(1.0 - uv.x, 1.0 - uv.y));
    var t = env.cloud_drift.z;
    if (edge > 0.0) {
        let s = textureSampleLevel(cloud_shadow, atmos_sampler, uv, 0.0).r;
        t = mix(t, s, smoothstep(0.0, 0.08, edge));
    }
    return mix(1.0, t, fade);
}

// Hydro surface at world (x, z): r = soil saturation, g = sediment scattering (1/m); zero
// outside the hydro window.
fn hydro_at(xz: vec2<f32>) -> vec2<f32> {
    if (env.hydro.w < 0.5) {
        return vec2<f32>(0.0);
    }
    let uv = (xz - env.hydro.xy) * env.hydro.z + 0.5 * env.hydro.z * env.w_scatter.w;
    let edge = min(min(uv.x, uv.y), min(1.0 - uv.x, 1.0 - uv.y));
    if (edge <= 0.0) {
        return vec2<f32>(0.0);
    }
    // Fades out over the outer 5 % of the window, so its border never shows as a line.
    return textureSampleLevel(hydro_surface, atmos_sampler, uv, 0.0).rg * smoothstep(0.0, 0.05, edge);
}

// The sky pass's sky: the clear sky LUT, the sun disk and the stars (the volumetric clouds are
// composited over the finished frame and dim them). Water reflections and the ambient SH use
// the cloudy `sky`.
fn sky_crisp(dir: vec3<f32>) -> vec3<f32> {
    var col = textureSampleLevel(sky_clear, atmos_sampler, sky_uv(dir), 0.0).rgb;
    col += sun_color() * sun_disk(dir);
    col += stars(dir) + moon_disk(dir);
    return col;
}

// The sun disk along `dir` (as bright as the sun, clipped far above white); none while the key
// light is the moon.
fn sun_disk(dir: vec3<f32>) -> f32 {
    if (frame.sun.w <= 0.0 || frame.night.y > 0.5) {
        return 0.0;
    }
    return smoothstep(0.99975, 0.99992, dot(dir, frame.sun.xyz)) * 400.0 * frame.sun.w;
}

// Aerial perspective towards the camera-relative point `rel`: rgb = light scattered into the
// view ray on the way, a = how much of the surface colour survives.
fn aerial(rel: vec3<f32>) -> vec4<f32> {
    let dist = max(length(rel), 1.0e-3);
    let vz = max(dot(rel, frame.cam_fwd.xyz), 0.05 * dist);
    let tan_y = frame.cam_fwd.w;
    let x = dot(rel, frame.cam_right.xyz) / (vz * tan_y * frame.cam_right.w);
    let y = dot(rel, frame.cam_up.xyz) / (vz * tan_y);
    let uv = clamp(vec2<f32>(0.5 + 0.5 * x, 0.5 - 0.5 * y), vec2<f32>(0.0156), vec2<f32>(0.9844));
    // Slice i holds the scattering out to AP_FAR_M * ((i + 1) / 32)^2; before the first slice it
    // fades in from nothing.
    let w = sqrt(min(dist / AP_FAR_M, 1.0));
    let tz = max(w - 0.015625, 0.015625);
    let ap = textureSampleLevel(aerial_lut, atmos_sampler, vec3<f32>(uv, tz), 0.0);
    return mix(vec4<f32>(0.0, 0.0, 0.0, 1.0), ap, min(w * 32.0, 1.0));
}

fn apply_aerial(col: vec3<f32>, rel: vec3<f32>) -> vec3<f32> {
    let ap = aerial(rel);
    return col * ap.a + ap.rgb;
}

// ---- night sky ----

// Pole of the Milky Way's great circle (a fixed tilt, so the band arcs across the sky).
const GALAXY_POLE: vec3<f32> = vec3<f32>(0.36, 0.52, -0.775);
// Peak radiance of the Milky Way band (scene units).
const GALAXY_GLOW: vec3<f32> = vec3<f32>(0.0055, 0.0060, 0.0078);
// Stylised moon: angular radius (rad, about twice the real one so the maria read), radiance of
// its bright highlands (scene units) and the cool colour of the disk and its halo.
const MOON_RADIUS_RAD: f32 = 0.011;
const MOON_RADIANCE: f32 = 0.24;
const MOON_COLOUR: vec3<f32> = vec3<f32>(0.86, 0.91, 1.0);
const MOON_HALO: vec3<f32> = vec3<f32>(0.010, 0.014, 0.024);

// One layer of hashed pinpoint stars: `scale` cells per radian on the celestial sphere, a star in
// a share `density` of them, about one pixel (`px` rad) wide. Many faint stars, a few bright
// ones, blue-white to warm gold.
fn star_layer(dir: vec3<f32>, scale: f32, density: f32, gain: f32, px: f32) -> vec3<f32> {
    let cell = dir * scale;
    let id = vec3<i32>(floor(cell));
    let h = hash3(id);
    if (h >= density) {
        return vec3<f32>(0.0);
    }
    let u = h / density;
    let h2 = hash3(id + vec3<i32>(17, 31, 47));
    let h3 = hash3(id + vec3<i32>(-23, 5, 61));
    let centre = vec3<f32>(0.25) + 0.5 * vec3<f32>(h2, h3, fract(h2 * 7.13 + h3 * 3.7));
    // Angular offset of the star from the view direction, across the sky.
    let off = (fract(cell) - centre) / scale;
    let along = dot(off, dir);
    let d2 = max(dot(off, off) - along * along, 0.0);
    let spot = exp(-1.4 * d2 / (px * px));
    let bright = gain * (0.06 + pow(1.0 - u, 8.0));
    let tint = mix(vec3<f32>(0.72, 0.84, 1.18), vec3<f32>(1.22, 0.96, 0.68), fract(h2 * 31.7 + h3));
    return tint * (bright * spot);
}

// The stars and the faint Milky Way after sunset, thinned by the haze towards the horizon.
fn stars(dir: vec3<f32>) -> vec3<f32> {
    let night = frame.night.x;
    if (night <= 0.0 || dir.y <= 0.0) {
        return vec3<f32>(0.0);
    }
    // Angular size of a pixel of the internal target.
    let px = 2.0 * frame.cam_fwd.w / frame.jitter.w;
    let b = dot(dir, GALAXY_POLE);
    let band = exp(-b * b * 30.0);
    var col = star_layer(dir, 110.0, 0.035, 0.55, px);
    col += star_layer(dir, 230.0, 0.03 + 0.07 * band, 0.12, px);
    if (band > 0.02) {
        let n = vnoise3(dir * 7.0) * 0.6 + vnoise3(dir * 17.0 + 5.0) * 0.4;
        let lane = smoothstep(0.5, 0.75, vnoise3(dir * 11.0 + 13.0)) * exp(-b * b * 300.0);
        col += GALAXY_GLOW * (band * (0.35 + 0.9 * n) * (1.0 - 0.7 * lane));
    }
    return col * (night * smoothstep(0.0, 0.15, dir.y));
}

// The moon along `dir`: a crisp disk with darker maria and soft limb darkening, and a cool halo
// around it; sinks into the horizon haze.
fn moon_disk(dir: vec3<f32>) -> vec3<f32> {
    let vis = frame.moon.w;
    if (vis <= 0.0 || dir.y <= -0.02) {
        return vec3<f32>(0.0);
    }
    let m = frame.moon.xyz;
    let c = dot(dir, m);
    let cc = max(c, 0.0);
    let c8 = cc * cc * cc * cc * cc * cc * cc * cc;
    let halo = MOON_HALO * (0.25 * c8 * c8 * c8 + 2.0 * pow(cc, 2000.0));
    var disk = vec3<f32>(0.0);
    let s = sqrt(max(1.0 - c * c, 0.0)) / MOON_RADIUS_RAD;
    if (c > 0.0 && s < 1.1) {
        let t = normalize(select(cross(m, vec3<f32>(0.0, 1.0, 0.0)), vec3<f32>(1.0, 0.0, 0.0), abs(m.y) > 0.999));
        let bt = cross(t, m);
        let p = vec2<f32>(dot(dir, t), dot(dir, bt)) / MOON_RADIUS_RAD;
        let r = length(p);
        let edge = 1.0 - smoothstep(0.93, 1.0, r);
        let mu = sqrt(max(1.0 - r * r, 0.0));
        let mare = smoothstep(0.42, 0.68, vnoise2(p * 1.6 + vec2<f32>(3.1, 7.4)) * 0.65 + vnoise2(p * 3.4 + vec2<f32>(11.0, 2.0)) * 0.35);
        let grain = 0.88 + 0.24 * vnoise2(p * 11.0 + vec2<f32>(5.0, 9.0));
        disk = MOON_COLOUR * (MOON_RADIANCE * mix(1.0, 0.42, mare) * grain * (0.7 + 0.3 * mu) * edge);
    }
    return (disk + halo) * (vis * smoothstep(-0.02, 0.05, dir.y));
}

// The whole sky along `dir`: sky view LUT (atmosphere and clouds), the crisp sun disk and, after
// sunset, the stars; also what the water reflects.
fn sky(dir: vec3<f32>) -> vec3<f32> {
    let lut = sky_lut(dir);
    var col = lut.rgb;
    // Sun disk with a soft limb, as bright as the sun (clipped far above white), the stars and
    // the moon, all dimmed by the clouds.
    var lights = sun_color() * sun_disk(dir);
    if (NIGHT_FX) {
        lights += stars(dir) + moon_disk(dir);
    }
    return col + lights * lut.a;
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

// Linear HDR output of every scene pass, unexposed: the auto exposure and the tone mapping happen
// in the resolve pass. Clamped to what the R11G11B10 target can hold.
fn finish(linear_col: vec3<f32>) -> vec4<f32> {
    return vec4<f32>(clamp(linear_col, vec3<f32>(0.0), vec3<f32>(60000.0)), 1.0);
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
        return make_flat(vec3<f32>(0.02), vec3<f32>(0.0, 1.0, 0.0), vel);
    }
    var col = sky_crisp(dir);
    // A storm greys the sky behind the clouds, most towards the horizon where the cloud march
    // does not reach (weather.rs).
    let storm = max(env.weather.x, 0.8 * env.weather.y);
    if (storm > 0.0) {
        let k = storm * mix(0.8, 0.5, smoothstep(0.0, 0.6, dir.y));
        col = mix(col, vec3<f32>(luma(col) * 0.8), k);
    }
    return make_flat(apply_underwater(col, dir * 400.0), vec3<f32>(0.0, 1.0, 0.0), vel);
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

fn vnoise2(x: vec2<f32>) -> f32 {
    let i = floor(x);
    let f = x - i;
    let u = f * f * (3.0 - 2.0 * f);
    let b = vec2<i32>(i);
    let c00 = hash3(vec3<i32>(b, 7));
    let c10 = hash3(vec3<i32>(b + vec2<i32>(1, 0), 7));
    let c01 = hash3(vec3<i32>(b + vec2<i32>(0, 1), 7));
    let c11 = hash3(vec3<i32>(b + vec2<i32>(1, 1), 7));
    return mix(mix(c00, c10, u.x), mix(c01, c11, u.x), u.y);
}

// Distance-stable low-frequency colour breakup (60 m and 250 m wavelengths): two cheap lookups
// that keep far hills and cliffs from reading as flat pastel bands.
fn macro_variation(wp: vec3<f32>) -> vec3<f32> {
    let n1 = vnoise2(wp.xz / 60.0 + vec2<f32>(wp.y * 0.004, 0.0));
    let n2 = vnoise2(wp.xz / 250.0 + vec2<f32>(17.3, 5.1));
    let m = (n1 * 0.6 + n2 * 0.4 - 0.5) * 2.0;
    let h = (n2 - 0.5) * 2.0;
    return (1.0 + 0.12 * clamp(m * 1.5, -1.0, 1.0)) * vec3<f32>(1.0 + 0.05 * h, 1.0, 1.0 - 0.05 * h);
}

// Weights of the three planar projections (x: faces along x, uv = zy; y: from above, uv = xz;
// z: faces along z, uv = xy) for a surface normal `n`. Gentle slopes use the top-down projection
// alone; steeper faces blend all three.
fn projection_weights(n: vec3<f32>) -> vec3<f32> {
    var t = pow(abs(n), vec3<f32>(4.0));
    t = t / max(t.x + t.y + t.z, 1.0e-4);
    t = mix(vec3<f32>(0.0, 1.0, 0.0), t, smoothstep(0.12, 0.28, 1.0 - abs(n.y)));
    t = select(t, vec3<f32>(0.0), t < vec3<f32>(0.03));
    return t / max(t.x + t.y + t.z, 1.0e-4);
}

// Pattern layer sampled on the top projection (horizontal bedding makes no sense from above).
fn top_layer(layer: u32) -> u32 {
    return select(layer, 1u, layer == 3u);
}

// Height, albedo modulation, cavity and roughness modulation of a pattern layer at `wp`, blended
// over the active projections. `dx`, `dy` are the screen derivatives of the world position, so
// the lookups stay valid inside non-uniform control flow.
fn tri_pbr(layer: u32, inv_scale: f32, wp: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, tw: vec3<f32>) -> vec4<f32> {
    var r = vec4<f32>(0.0);
    if (tw.y > 0.0) {
        r += tw.y * textureSampleGrad(terrain_pbr, terrain_sampler, wp.xz * inv_scale, top_layer(layer),
            dx.xz * inv_scale, dy.xz * inv_scale);
    }
    if (tw.x > 0.0) {
        r += tw.x * textureSampleGrad(terrain_pbr, terrain_sampler, wp.zy * inv_scale, layer,
            dx.zy * inv_scale, dy.zy * inv_scale);
    }
    if (tw.z > 0.0) {
        r += tw.z * textureSampleGrad(terrain_pbr, terrain_sampler, wp.xy * inv_scale, layer,
            dx.xy * inv_scale, dy.xy * inv_scale);
    }
    return r;
}

// World-space tilt of the normal from the baked tangent normals of a layer (to be added to the
// surface normal and projected onto its tangent plane).
fn tri_normal_delta(layer: u32, inv_scale: f32, wp: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, tw: vec3<f32>) -> vec3<f32> {
    var d = vec3<f32>(0.0);
    if (tw.y > 0.0) {
        let t = textureSampleGrad(terrain_norm, terrain_sampler, wp.xz * inv_scale, top_layer(layer),
            dx.xz * inv_scale, dy.xz * inv_scale).xy * 2.0 - 1.0;
        d += tw.y * vec3<f32>(t.x, 0.0, t.y);
    }
    if (tw.x > 0.0) {
        let t = textureSampleGrad(terrain_norm, terrain_sampler, wp.zy * inv_scale, layer,
            dx.zy * inv_scale, dy.zy * inv_scale).xy * 2.0 - 1.0;
        d += tw.x * vec3<f32>(0.0, t.y, t.x);
    }
    if (tw.z > 0.0) {
        let t = textureSampleGrad(terrain_norm, terrain_sampler, wp.xy * inv_scale, layer,
            dx.xy * inv_scale, dy.xy * inv_scale).xy * 2.0 - 1.0;
        d += tw.z * vec3<f32>(t.x, t.y, 0.0);
    }
    return d;
}

// ---- photoscan sets (1-tap triplanar; keeps register pressure low on Apple GPUs) ----
// (A biplanar variant, the two dominant projections only, measured 0.2 to 0.4 ms slower on Apple
// GPUs in S2.7 although it never adds a fetch: keep the triplanar loop.)

// Photoscan albedo+height (1 fetch per active projection) for the first height-blend pass.
fn tri_scan_ah(m: Mat, wp: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, tw: vec3<f32>) -> vec4<f32> {
    var rgb = vec3<f32>(0.0);
    var h = 0.0;
    for (var p = 0u; p < 3u; p++) {
        let w = select(select(tw.z, tw.x, p == 1u), tw.y, p == 0u);
        if (w <= 0.0) {
            continue;
        }
        let top = p == 0u;
        let layer = select(m.scan_layer, m.scan_top_layer, top);
        let k = scan_sets[layer].x;
        let uv = select(select(wp.xy, wp.zy, p == 1u), wp.xz, top);
        let du = select(select(dx.xy, dx.zy, p == 1u), dx.xz, top);
        let dv = select(select(dy.xy, dy.zy, p == 1u), dy.xz, top);
        let ah = textureSampleGrad(scan_albedo_h, terrain_sampler, uv * k, layer, du * k, dv * k);
        rgb += w * ah.rgb * select(m.scan_tint, m.scan_top_tint, top);
        h += w * ah.a;
    }
    return vec4<f32>(rgb, h);
}

struct ScanNr {
    tilt: vec3<f32>,
    rough: f32,
    ao: f32,
}

// Photoscan normal+rough+ao (only for surviving height-blend slots within detail range).
fn tri_scan_nr(m: Mat, wp: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, tw: vec3<f32>) -> ScanNr {
    var o: ScanNr;
    for (var p = 0u; p < 3u; p++) {
        let w = select(select(tw.z, tw.x, p == 1u), tw.y, p == 0u);
        if (w <= 0.0) {
            continue;
        }
        let top = p == 0u;
        let layer = select(m.scan_layer, m.scan_top_layer, top);
        let k = scan_sets[layer].x;
        let uv = select(select(wp.xy, wp.zy, p == 1u), wp.xz, top);
        let du = select(select(dx.xy, dx.zy, p == 1u), dx.xz, top);
        let dv = select(select(dy.xy, dy.zy, p == 1u), dy.xz, top);
        let nr = textureSampleGrad(scan_nrm, terrain_sampler, uv * k, layer, du * k, dv * k).xy;
        let rao = textureSampleGrad(scan_rao, terrain_sampler, uv * k, layer, du * k, dv * k).xy;
        let tx = nr.x * 2.0 - 1.0;
        let ty = 1.0 - nr.y * 2.0;
        o.rough += w * rao.x;
        o.ao += w * rao.y;
        o.tilt += w * select(select(vec3<f32>(tx, ty, 0.0), vec3<f32>(0.0, ty, tx), p == 1u),
            vec3<f32>(tx, 0.0, ty), top);
    }
    return o;
}

// ---- terrain pass ----

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) rel: vec3<f32>,
    @location(1) normal: vec3<f32>,
    // Material ids of the four slots (bytes) of the provoking vertex, and their weights.
    @location(2) @interpolate(flat) mat_ids: u32,
    @location(3) mat_w: vec4<f32>,
    @location(4) far_flag: f32,
    @location(5) ao: f32,
    @location(6) prev_clip: vec4<f32>,
    // Sine of the far terrain's horizon towards the sun (0..1), -2 where it is not baked.
    @location(7) horizon: f32,
    // Far terrain: 1 = opaque, 0 = fully hidden by the voxel terrain over the loaded columns,
    // dithered in between (the seam band, see `place_vertex`). Voxel chunks: the baked sky
    // visibility (sky_vis.rs: 1 under the open sky, about 0 deep in a cave). One varying serves
    // both, so the chunk pass interpolates no extra value.
    @location(8) keep_sky: f32,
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

// Signed horizontal distance (m) from `abs_xz` to the edge of the loaded voxel area: positive
// inside, bilinear between the chunk column centres of the seam field. Outside the field it is
// the clamp value with the sign of the column's own loaded bit.
fn seam_dist(abs_xz: vec2<f32>) -> f32 {
    let fallback = select(-SEAM_CLAMP_M, SEAM_CLAMP_M, column_loaded(abs_xz));
    let b = SEAM_FIELD_BASE;
    if (seam[b + 3u] < 0.5) {
        return fallback;
    }
    let n = seam[b + 2u];
    let c = abs_xz / CHUNK_M - 0.5 - vec2<f32>(seam[b], seam[b + 1u]);
    if (any(c < vec2<f32>(0.0)) || any(c > vec2<f32>(n - 1.0))) {
        return fallback;
    }
    let ni = u32(n);
    let i = min(vec2<u32>(floor(c)), vec2<u32>(ni - 2u));
    let f = c - vec2<f32>(i);
    let k = b + 4u + i.y * ni + i.x;
    let top = mix(seam[k], seam[k + 1u], f.x);
    let bottom = mix(seam[k + ni], seam[k + ni + 1u], f.x);
    return mix(top, bottom, f.y);
}

// Height (m) of the drawn far clipmap's ring 0 at `abs_xz` (bilinear between its vertices; the
// mesh splits the cells into two triangles, so the two agree exactly on the cell edges), or a
// large negative value where there is none.
fn far_height(abs_xz: vec2<f32>) -> f32 {
    let b = frame.lights_info.y * FAR_GRID_WORDS;
    let n = seam[b + 3u];
    if (n < 2.0) {
        return -1.0e9;
    }
    let c = (abs_xz - vec2<f32>(seam[b], seam[b + 1u])) / seam[b + 2u];
    if (any(c < vec2<f32>(0.0)) || any(c > vec2<f32>(n - 1.0))) {
        return -1.0e9;
    }
    let ni = u32(n);
    let i = min(vec2<u32>(floor(c)), vec2<u32>(ni - 2u));
    let f = c - vec2<f32>(i);
    let k = b + 4u + i.y * ni + i.x;
    let top = mix(seam[k], seam[k + 1u], f.x);
    let bottom = mix(seam[k + ni], seam[k + ni + 1u], f.x);
    return mix(top, bottom, f.y);
}

// Vertical offset (m) that tapers the outer ring of the loaded voxel terrain into the far
// terrain: at the edge of the loaded area the ground surface lies on the far surface, and the
// pull fades to exactly 0 `SEAM_MORPH_BAND_M` inside it (caves, overhangs and banks further in are
// never touched). Vertices far above or below the far surface stay (`SEAM_MORPH_REACH_M`); the
// pull falls off monotonically with that distance, so the column never folds over.
fn seam_morph(wp: vec3<f32>) -> f32 {
    let s = seam_dist(wp.xz);
    if (s >= SEAM_MORPH_BAND_M) {
        return 0.0;
    }
    let f = far_height(wp.xz);
    if (f < -1.0e8) {
        return 0.0;
    }
    let e = 1.0 - smoothstep(0.0, SEAM_MORPH_BAND_M, s);
    let k = e * (1.0 - smoothstep(SEAM_MORPH_REACH_M.x, SEAM_MORPH_REACH_M.y, abs(wp.y - f)));
    return k * (f - wp.y);
}

fn place_vertex(
    pos: vec3<f32>,
    normal: vec3<f32>,
    mat_ids: u32,
    mat_w: vec4<f32>,
    ao_sky: vec2<f32>,
    instance: u32,
) -> VsOut {
    let o = offsets[instance];
    var rel = pos + o.xyz;
    var keep = ao_sky.y;
    if (o.w > 0.5) {
        // Far terrain (absolute positions) sinks under the voxels at the edge of the loaded area
        // and dissolves out further in.
        let s = seam_dist(pos.xz);
        rel.y -= FAR_DIP_M * smoothstep(-1.0, 1.0, s);
        keep = 1.0 - smoothstep(SEAM_KEEP_M.x, SEAM_KEEP_M.y, s);
    } else if (o.w < -0.5) {
        // A chunk region in the outer ring of the loaded area: taper into the far terrain.
        rel.y += seam_morph(rel + frame.cam_pos.xyz);
    }
    var out: VsOut;
    out.pos = frame.view_proj * vec4<f32>(rel, 1.0);
    out.rel = rel;
    out.normal = normal;
    out.mat_ids = mat_ids;
    out.mat_w = mat_w;
    out.far_flag = o.w;
    out.ao = ao_sky.x;
    out.prev_clip = frame.prev_view_proj * vec4<f32>(rel, 1.0);
    out.horizon = -2.0;
    out.keep_sky = keep;
    return out;
}

@vertex
fn vs_main(
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) mat_ids: u32,
    @location(3) mat_w: vec4<f32>,
    @location(4) ao_sky: vec2<f32>,
    @builtin(instance_index) instance: u32,
) -> VsOut {
    return place_vertex(pos, normal, mat_ids, mat_w, ao_sky, instance);
}

// Far clipmap vertex: like `vs_main`, plus the baked horizon (sine of the elevation of the
// terrain at 8 azimuths, a byte each in two words) interpolated to the sun's azimuth.
@vertex
fn vs_far(
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) mat_ids: u32,
    @location(3) mat_w: vec4<f32>,
    @location(4) ao_sky: vec2<f32>,
    @location(5) horizon: vec2<u32>,
    @builtin(instance_index) instance: u32,
) -> VsOut {
    var out = place_vertex(pos, normal, mat_ids, mat_w, ao_sky, instance);
    let az = fract(atan2(frame.sun.z, frame.sun.x) * 0.15915494 + 1.0) * 8.0;
    let i0 = u32(floor(az)) & 7u;
    let i1 = (i0 + 1u) & 7u;
    let f = az - floor(az);
    let b0 = f32((horizon[i0 >> 2u] >> ((i0 & 3u) * 8u)) & 255u);
    let b1 = f32((horizon[i1 >> 2u] >> ((i1 & 3u) * 8u)) & 255u);
    out.horizon = mix(b0, b1, f) * (1.0 / 255.0);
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

// Fraction of sun light reaching `rel` (camera-relative metres) on a surface with normal `n`:
// the shadow cascades, handing over to the far terrain's baked horizon between 350 m and the
// end of the last cascade (and to full light for everything that has no horizon).
fn sun_visibility(rel: vec3<f32>, n: vec3<f32>, view_depth: f32, ndl: f32) -> f32 {
    let far_w = smoothstep(frame.cascade[2].x - 100.0, frame.cascade[2].x, view_depth);
    if (far_w >= 1.0) {
        return g_far_vis;
    }
    return mix(cascade_visibility(rel, n, view_depth, ndl), g_far_vis, far_w);
}

fn cascade_visibility(rel: vec3<f32>, n: vec3<f32>, view_depth: f32, ndl: f32) -> f32 {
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

// ---- local point lights (lights.rs) ----

// Most lights in the frame uniform and the distance (m^2) under the inverse square that keeps a
// light finite at its source; keep in sync with lights.rs.
const MAX_POINT_LIGHTS: u32 = 32u;
const POINT_LIGHT_CORE_M2: f32 = 0.25;

// Windowed inverse square of a light at squared distance `d2` with 1 / radius^2 `inv_r2`: exactly
// zero at the radius with no visible edge (lights.rs `attenuation`, from the squared distance so
// no square root is needed).
fn point_attenuation(d2: f32, inv_r2: f32) -> f32 {
    let x2 = d2 * inv_r2;
    let w = max(1.0 - x2 * x2, 0.0);
    return w * w / (d2 + POINT_LIGHT_CORE_M2);
}

// Irradiance / pi of the point lights on a surface point `rel` (camera-relative metres) with unit
// normal `n` (what an albedo multiplies): wrapped diffuse (`wrap` softens the terminator of
// foliage) plus the share through a thin leaf lit from behind (`trans`). The cheap path of every
// matte and alpha-tested surface (grass, leaves, animals); the loop never runs while no light is
// set. The flicker is baked into the colour on the CPU.
fn point_light_diffuse(rel: vec3<f32>, n: vec3<f32>, wrap: f32, trans: f32) -> vec3<f32> {
    var acc = vec3<f32>(0.0);
    let count = min(frame.lights_info.x, MAX_POINT_LIGHTS);
    for (var li = 0u; li < count; li++) {
        let pr = frame.lights[2u * li];
        let ci = frame.lights[2u * li + 1u];
        let to_l = pr.xyz - rel;
        let d2 = dot(to_l, to_l);
        if (d2 * ci.w < 1.0) {
            let ndl = dot(n, to_l) * inverseSqrt(max(d2, 1.0e-6));
            let diff = max((ndl + wrap) / (1.0 + wrap), 0.0) + trans * max(-ndl, 0.0);
            acc += ci.rgb * (point_attenuation(d2, ci.w) * diff);
        }
    }
    return acc;
}

// Daylight (luminance of its irradiance / pi: the direct sun, and the open sky times
// DAYLIGHT_SKY, so a slope in its own shade counts as day) from which the point lights fade, and at
// which they are down to their daylight share.
const DAYLIGHT_FROM: f32 = 0.15;
const DAYLIGHT_FULL: f32 = 1.2;
const DAYLIGHT_SHARE: f32 = 0.08;
const DAYLIGHT_SKY: f32 = 3.0;

// Share of the point lights that shows on a surface under the direct sunlight `sunlit` that sees
// the share `sky` of the sky: the eye adapted to the day hardly sees a fire's light. All of it at
// night and underground. Mirrors `lights::daylight_scale`.
fn daylight_scale(sunlit: vec3<f32>, sky: f32) -> f32 {
    let day = (sunlit + DAYLIGHT_SKY * sky_irr_up()) * sky;
    let lum = dot(day, vec3<f32>(0.2126, 0.7152, 0.0722));
    return mix(1.0, DAYLIGHT_SHARE, smoothstep(DAYLIGHT_FROM, DAYLIGHT_FULL, lum));
}

// Light of the local point lights on a surface point.
struct PointLit {
    // Irradiance / pi (what an albedo multiplies).
    diffuse: vec3<f32>,
    // GGX highlight (scene radiance, no albedo).
    spec: vec3<f32>,
}

// The point lights with a GGX highlight of roughness `rough` seen from the unit direction `v`
// (towards the camera): wet stone and rock walls catch the lantern, dry soil barely. For the
// terrain, water and wood or stone; leaves and grass take `point_light_diffuse`.
fn point_lights(rel: vec3<f32>, n: vec3<f32>, v: vec3<f32>, rough: f32) -> PointLit {
    var out: PointLit;
    out.diffuse = vec3<f32>(0.0);
    out.spec = vec3<f32>(0.0);
    let count = min(frame.lights_info.x, MAX_POINT_LIGHTS);
    let a2 = max(rough * rough * rough * rough, 0.002);
    for (var li = 0u; li < count; li++) {
        let pr = frame.lights[2u * li];
        let ci = frame.lights[2u * li + 1u];
        let to_l = pr.xyz - rel;
        let d2 = dot(to_l, to_l);
        if (d2 * ci.w < 1.0) {
            let l = to_l * inverseSqrt(max(d2, 1.0e-6));
            let ndl = dot(n, l);
            if (ndl > 0.0) {
                let e = ci.rgb * (point_attenuation(d2, ci.w) * ndl);
                out.diffuse += e;
                let hv = l + v;
                let h = hv * inverseSqrt(max(dot(hv, hv), 1.0e-6));
                let ndh = max(dot(n, h), 0.0);
                let dd = ndh * ndh * (a2 - 1.0) + 1.0;
                let f1 = 1.0 - max(dot(h, v), 0.0);
                let f2 = f1 * f1;
                let fres = 0.04 + 0.96 * f2 * f2 * f1;
                out.spec += e * min(a2 / (3.14159 * dd * dd) * fres * 0.25, 4.0);
            }
        }
    }
    return out;
}



// Light of an opaque surface point: the direct part (sun + cascaded shadows, GGX highlight) and
// the ambient part (hemisphere sky, ground bounce, rim, point lights); the composite pass
// occludes them separately and applies the aerial perspective. `ng` is the geometric normal for
// the shadow offset. `ao` (1 = open) scales the ambient light and the specular in cavities.
fn shade_surface(rel: vec3<f32>, n: vec3<f32>, ng: vec3<f32>, albedo: vec3<f32>, rough: f32, ao: f32) -> Lit {
    return shade_surface_sky(rel, n, ng, albedo, rough, ao, 1.0);
}

// Share of the sky and ground-bounce light that still reaches a surface with sky visibility
// `sky` (1 open, 0 deep in a cave): a little stays, so cave walls remain faintly legible once the
// eye has adapted.
fn sky_ambient_scale(sky: f32) -> f32 {
    return mix(0.03, 1.0, sky);
}

// `shade_surface` with the baked sky visibility of the terrain: it dims the sky and ground-bounce
// ambient (and the rim) of caves and deep overhangs. The point lights (lanterns, lamps, furnaces)
// are not touched, so they light a dark cave fully; only daylight on the surface dims them.
fn shade_surface_sky(rel: vec3<f32>, n: vec3<f32>, ng: vec3<f32>, albedo: vec3<f32>, rough: f32, ao: f32, sky: f32) -> Lit {
    let dist = length(rel);
    let d = rel / max(dist, 1.0e-4);
    let sun = frame.sun.xyz;
    let sun_i = frame.sun.w;
    let ndl = dot(n, sun);
    var vis = 0.0;
    if (ndl > 0.0) {
        vis = sun_visibility(rel, ng, dot(rel, frame.cam_fwd.xyz), ndl) * cloud_sun_shadow(rel);
    }
    let sun_col = sun_color();
    let sky_k = sky_ambient_scale(sky);
    let ambient = ambient_light(n) * sky_k;
    let sunlit = sun_col * (max(ndl, 0.0) * sun_i * vis);
    let direct_diffuse = albedo * sunlit;

    // GGX specular + Fresnel rim, roughness from the material data.
    // Toksvig-style specular AA: widen the lobe where the normal varies within a pixel.
    let dndx = dpdx(n);
    let dndy = dpdy(n);
    let variance = min(dot(dndx, dndx) + dot(dndy, dndy), 0.5);
    let rough_aa = sqrt(clamp(rough * rough + variance * 0.65, 0.0025, 1.0));
    let a2 = pow(rough_aa, 4.0);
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
    let pl = point_lights(rel, n, vdir, rough_aa);
    let pl_k = daylight_scale(sunlit, sky);
    var l: Lit;
    l.direct = direct_diffuse + sun_col * spec;
    l.ambient = albedo * ambient * ao + sky_irr_up() * albedo * rim * max(n.y * 0.5 + 0.5, 0.0) * ao * sky_k
        + (albedo * pl.diffuse + pl.spec * mix(0.4, 1.0, ao)) * pl_k;
    return l;
}

// Near voxel chunks: no `discard` anywhere in this entry point, so Apple GPUs keep early-Z /
// hidden-surface removal for the (huge) near-chunk triangle load.
@fragment
fn fs_chunk(in: VsOut) -> Opaque {
    return shade_chunk(in);
}

// Far clipmap: dissolves into the voxel terrain over the seam band inside the loaded columns
// (dithered by `keep_sky`, interleaved gradient noise) so carved riverbanks, caves and dug holes
// never show the coarse far mesh poking through, and no hard rectangle marks the chunk border.
// Columns that are not loaded always show the far terrain. The normal, the material pair and the
// forest canopy come from the baked ring textures instead of the coarse vertices.
@fragment
fn fs_far(in: VsOut) -> Opaque {
    let abs_xz = (frame.cam_pos.xyz + in.rel).xz;
    if (column_loaded(abs_xz) && in.keep_sky <= ign(in.pos.xy)) {
        discard;
    }
    let s = far_surface(in, abs_xz);
    return shade_ground(in, s.n, s.mat_ids, s.mat_w, s.canopy);
}

// What the baked far ring textures say about a point of the far terrain.
struct FarSurf {
    n: vec3<f32>,
    // Forest canopy density 0..1.
    canopy: f32,
    mat_ids: u32,
    mat_w: vec4<f32>,
}

// Texture coordinate of `xz` in ring `ring`'s texture.
fn far_ring_uv(ring: u32, xz: vec2<f32>) -> vec2<f32> {
    let r = far_layer(ring);
    return (xz - far_rings[r].xy) * far_rings[r].z;
}

// Texture layer and `far_rings` index of ring `ring` in the far surface set drawn.
fn far_layer(ring: u32) -> u32 {
    return frame.lights_info.y * 4u + ring;
}

// Normal x/z, canopy and material share of ring `ring` at texture coordinate `uv`.
fn far_ring_sample(ring: u32, uv: vec2<f32>) -> vec4<f32> {
    let h = 0.5 / FAR_TEXELS;
    return textureSampleLevel(far_normal_tex, atmos_sampler, clamp(uv, vec2<f32>(h), vec2<f32>(1.0 - h)), far_layer(ring), 0.0);
}

// Adds the two materials of far material texel `m` (ids x, y; share z/255 of the second) with
// bilinear weight `bw` to the four id/weight slots.
fn far_add(ids: ptr<function, vec4<u32>>, ws: ptr<function, vec4<f32>>, id: u32, w: f32) {
    if (w <= 0.0) {
        return;
    }
    let live = (*ws) > vec4<f32>(0.0);
    let hit = live & ((*ids) == vec4<u32>(id));
    if (any(hit)) {
        *ws += select(vec4<f32>(0.0), vec4<f32>(w), hit);
        return;
    }
    // First free slot (a slot is free while its weight is 0).
    if (!live.x) { (*ws).x = w; (*ids).x = id; return; }
    if (!live.y) { (*ws).y = w; (*ids).y = id; return; }
    if (!live.z) { (*ws).z = w; (*ids).z = id; return; }
    if (!live.w) { (*ws).w = w; (*ids).w = id; }
}

fn far_acc(ids: ptr<function, vec4<u32>>, ws: ptr<function, vec4<f32>>, m: vec4<u32>, bw: f32) {
    let share = f32(m.z) * (1.0 / 255.0);
    far_add(ids, ws, m.x, bw * (1.0 - share));
    far_add(ids, ws, m.y, bw * share);
}

// Orders slots `a` < `b` by id (swapping their weights along).
fn far_cswap(ids: ptr<function, vec4<u32>>, ws: ptr<function, vec4<f32>>, a: u32, b: u32) {
    let ia = (*ids)[a];
    let ib = (*ids)[b];
    if (ib < ia) {
        let wa = (*ws)[a];
        (*ids)[a] = ib;
        (*ids)[b] = ia;
        (*ws)[a] = (*ws)[b];
        (*ws)[b] = wa;
    }
}

// The baked surface at `xz`: the finest ring whose texture holds the point (two texels in from its
// border), cross-faded to the next coarser ring over its outer 14 texels. Falls back to the
// vertex data of `in` where nothing is baked.
fn far_surface(in: VsOut, xz: vec2<f32>) -> FarSurf {
    var s: FarSurf;
    s.n = normalize(in.normal);
    s.canopy = 0.0;
    s.mat_ids = in.mat_ids;
    s.mat_w = in.mat_w;
    if (far_rings[far_layer(3u)].z <= 0.0) {
        return s;
    }
    var ring = 3u;
    var inner = 1.0;
    for (var r = 0u; r < 3u; r++) {
        let uv = far_ring_uv(r, xz);
        let texels = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)) * FAR_TEXELS;
        if (texels > 2.0) {
            ring = r;
            inner = clamp((texels - 2.0) / 14.0, 0.0, 1.0);
            break;
        }
    }
    let uv = far_ring_uv(ring, xz);
    var t = far_ring_sample(ring, uv);
    if (inner < 1.0) {
        t = mix(far_ring_sample(ring + 1u, far_ring_uv(ring + 1u, xz)), t, inner);
    }
    let nxz = t.xy * 2.0 - 1.0;
    s.n = normalize(vec3<f32>(nxz.x, sqrt(max(1.0 - dot(nxz, nxz), 1.0e-3)), nxz.y));
    s.canopy = t.z;
    // Material ids are not filterable, so gather the 2x2 texels around the point and accumulate their
    // bilinear weights per id (each texel holds a pair with the share of the second): material borders
    // follow the sub-texel position instead of stair-stepping with the 2 to 16 m texels. Four scalar
    // slots, no dynamic indexing; an id beyond the fourth distinct one is dropped.
    let fp = uv * FAR_TEXELS - 0.5;
    let i0 = vec2<i32>(floor(fp));
    let fr = fp - floor(fp);
    let hi = vec2<i32>(i32(FAR_TEXELS) - 1);
    let m00 = textureLoad(far_material_tex, clamp(i0, vec2<i32>(0), hi), far_layer(ring), 0);
    let m10 = textureLoad(far_material_tex, clamp(i0 + vec2<i32>(1, 0), vec2<i32>(0), hi), far_layer(ring), 0);
    let m01 = textureLoad(far_material_tex, clamp(i0 + vec2<i32>(0, 1), vec2<i32>(0), hi), far_layer(ring), 0);
    let m11 = textureLoad(far_material_tex, clamp(i0 + vec2<i32>(1, 1), vec2<i32>(0), hi), far_layer(ring), 0);
    var ids = vec4<u32>(255u);
    var ws = vec4<f32>(0.0);
    far_acc(&ids, &ws, m00, (1.0 - fr.x) * (1.0 - fr.y));
    far_acc(&ids, &ws, m10, fr.x * (1.0 - fr.y));
    far_acc(&ids, &ws, m01, (1.0 - fr.x) * fr.y);
    far_acc(&ids, &ws, m11, fr.x * fr.y);
    // Ascending ids (sorting network of 5 compare-swaps; free slots carry id 255), then free slots
    // repeat the first id.
    far_cswap(&ids, &ws, 0u, 1u);
    far_cswap(&ids, &ws, 2u, 3u);
    far_cswap(&ids, &ws, 0u, 2u);
    far_cswap(&ids, &ws, 1u, 3u);
    far_cswap(&ids, &ws, 1u, 2u);
    ids = select(vec4<u32>(ids.x), ids, ws > vec4<f32>(0.0));
    s.mat_ids = ids.x | (ids.y << 8u) | (ids.z << 16u) | (ids.w << 24u);
    s.mat_w = ws;
    return s;
}

// Hill-scale re-tiling of one pattern layer for ground beyond the reach of its own tile: the layer
// at 8 and 64 times its scale (13 to 26 m and 100 to 200 m wavelengths), blended by
// log2(distance) from the 8x octave at 160 m to the 64x octave at about 900 m. Top-down
// projection only (one sample per octave): at hill scale the stretch on steep faces is invisible.
fn far_retile(layer: u32, scale_m: f32, wp: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, dist: f32) -> vec4<f32> {
    // Cross-fade only in the middle of the range: one sample almost everywhere.
    let t = smoothstep(0.35, 0.65, clamp(log2(max(dist, 1.0) / 160.0) / 2.5, 0.0, 1.0));
    let l = top_layer(layer);
    var p = vec4<f32>(0.0);
    if (t < 1.0) {
        let k = 1.0 / (scale_m * 8.0);
        p = (1.0 - t) * textureSampleGrad(terrain_pbr, terrain_sampler, wp.xz * k, l, dx.xz * k, dy.xz * k);
    }
    if (t > 0.0) {
        let k = 1.0 / (scale_m * 64.0);
        p += t * textureSampleGrad(terrain_pbr, terrain_sampler, wp.xz * k, l, dx.xz * k, dy.xz * k);
    }
    return p;
}

// Forest canopy on the far terrain, where the tree impostors fade out: darker, rougher, with a
// soft lumpy bump of the crowns. `canopy` is the baked density, `fade` the distance fade-in.
fn far_canopy(canopy: f32, fade: f32, wp: vec3<f32>, albedo: ptr<function, vec3<f32>>,
    rough: ptr<function, f32>, n: ptr<function, vec3<f32>>) {
    let k = canopy * fade;
    let q = wp.xz;
    let crowns = vnoise2(q / 14.0) * 0.6 + vnoise2(q / 5.5) * 0.4;
    let bump = vec2<f32>(vnoise2((q + vec2<f32>(3.1, 0.0)) / 14.0) - vnoise2((q - vec2<f32>(3.1, 0.0)) / 14.0),
        vnoise2((q + vec2<f32>(0.0, 3.1)) / 14.0) - vnoise2((q - vec2<f32>(0.0, 3.1)) / 14.0));
    *albedo = *albedo * mix(1.0, 0.62 + 0.7 * crowns, 0.8 * k);
    *rough = mix(*rough, 0.92, 0.7 * k);
    let tilt = vec3<f32>(bump.x, 0.0, bump.y) * (0.5 * k);
    *n = normalize(*n + tilt);
}

// Shared terrain shading body of `fs_chunk` and `fs_far`: `n_in` is the smooth surface normal,
// `mat_ids` / `mat_w` the (up to four) materials and their weights, `canopy` the baked forest
// density (far terrain only).
// Wet banks: soil the hydro holds saturated darkens (water fills the pores and less light
// leaves them: up to 45 % of the porosity) and turns glossy (roughness towards 0.25).
fn wet_ground(albedo: vec3<f32>, rough: ptr<function, f32>, wp: vec3<f32>, porosity: f32) -> vec3<f32> {
    let wet = hydro_at(wp.xz).x;
    if (wet <= 0.0) {
        return albedo;
    }
    *rough = mix(*rough, min(*rough, 0.25), wet);
    return albedo * (1.0 - 0.45 * wet * porosity);
}

// ---- Weather and season (weather.rs; `env.weather`, `env.season`) ----

// Fresh snow: bright, cool white and matte.
const SNOW_ALBEDO: vec3<f32> = vec3<f32>(0.86, 0.90, 0.96);
const SNOW_ROUGHNESS: f32 = 0.75;
// A soaked porous surface keeps this share of its albedo (water fills the pores) and this share
// of its roughness (a water film smooths it).
const WET_DARKEN: f32 = 0.62;
const WET_ROUGHNESS: f32 = 0.38;
// Roughness of standing water in puddles, and the least roughness of a wet surface elsewhere (a
// smoother film would mirror the facets of the terrain mesh).
const PUDDLE_ROUGHNESS: f32 = 0.1;
const WET_MIN_ROUGHNESS: f32 = 0.34;
// The alpine snow fades in over this band around the snow line (m below, m above).
const SNOW_LINE_BAND_M: vec2<f32> = vec2<f32>(12.0, 18.0);

// Whether the weather can change a fragment at world height `y` (wet, snow cover, or near the
// snow line). False all through a dry summer, so the clear look costs one branch.
fn weather_on(y: f32) -> bool {
    return (WET_FX && env.weather.z > 0.0)
        || (SNOW_FX && (env.weather.w > 0.0 || y > env.season.x - SNOW_LINE_BAND_M.x));
}

// Snow lying on a surface at `wp` whose normal points `ny` up: the global cover and the alpine
// snow above the snow line, settling on flats and gentle slopes only (steep faces stay bare rock)
// and broken by world-space noise, so a thin cover gathers in drifts and hollows first.
fn snow_amount(wp: vec3<f32>, ny: f32) -> f32 {
    if (!SNOW_FX) {
        return 0.0;
    }
    let alpine = smoothstep(env.season.x - SNOW_LINE_BAND_M.x, env.season.x + SNOW_LINE_BAND_M.y, wp.y);
    let s = max(env.weather.w, alpine) * smoothstep(0.55, 0.85, ny);
    if (s <= 0.0) {
        return 0.0;
    }
    let drift = vnoise2(wp.xz * 0.35) * 0.65 + vnoise2(wp.xz * 1.7 + vec2<f32>(11.0, 3.0)) * 0.35;
    return smoothstep(0.25, 0.6, s + (drift - 0.5) * 0.6 * (1.0 - s * s)) * min(s * 4.0, 1.0);
}

// A surface after the weather: albedo, roughness and normal, how strongly it mirrors the sky like
// a water film (`film`, the wet share times the smoothness of the film) and the snow on it.
struct Weathered {
    albedo: vec3<f32>,
    rough: f32,
    n: vec3<f32>,
    film: f32,
    snow: f32,
}

// Rain and snow on the ground (`ng` the smooth geometric normal, `grass` the share of turf):
// upward faces darken and turn glossy while wet (turf less, its blades stay matte), nearly flat
// ground holds level puddles in steady rain, and snow settles on top. `sky` is the baked sky
// visibility: cave floors and deep overhangs stay dry and free of snow.
fn weather_ground(albedo: vec3<f32>, rough: f32, n: vec3<f32>, ng: vec3<f32>, wp: vec3<f32>, grass: f32, sky: f32) -> Weathered {
    var w = Weathered(albedo, rough, n, 0.0, 0.0);
    if (!weather_on(wp.y)) {
        return w;
    }
    let exposed = smoothstep(0.35, 0.75, sky);
    let snow = snow_amount(wp, ng.y) * exposed;
    let wet = select(0.0, env.weather.z, WET_FX) * exposed;
    if (wet > 0.0) {
        var k = wet * smoothstep(0.25, 0.75, ng.y) * (1.0 - snow);
        // Rough porous surfaces darken the most, smooth ones (already dark and glossy) less.
        let porous = mix(0.45, 1.0, smoothstep(0.3, 0.8, rough));
        w.albedo *= mix(1.0, WET_DARKEN, k * porous);
        k *= 1.0 - 0.7 * grass;
        w.rough = mix(rough, max(rough * WET_ROUGHNESS, min(rough, WET_MIN_ROUGHNESS)), k);
        if (wet > 0.5 && ng.y > 0.96) {
            let p = smoothstep(0.68, 0.78, vnoise2(wp.xz * 0.33 + vec2<f32>(5.0, 9.0)))
                * smoothstep(0.96, 0.99, ng.y) * smoothstep(0.5, 0.85, wet) * (1.0 - snow);
            w.rough = mix(w.rough, PUDDLE_ROUGHNESS, p);
            w.albedo *= mix(1.0, 0.8, p);
            w.n = normalize(mix(w.n, vec3<f32>(0.0, 1.0, 0.0), p));
            k = max(k, p);
        }
        w.film = k * pow(1.0 - w.rough, 4.0);
    }
    if (snow > 0.0) {
        let grain = vnoise2(wp.xz * 3.1);
        w.albedo = mix(w.albedo, SNOW_ALBEDO * (0.93 + 0.07 * grain), snow);
        w.rough = mix(w.rough, SNOW_ROUGHNESS, snow);
        // Snow buries the small relief of the ground under it.
        w.n = normalize(mix(w.n, ng, snow * 0.75));
        w.snow = snow;
    }
    return w;
}

// Sky light a water film mirrors at a surface with geometric normal `ng` (Fresnel), `film` the
// wet share times the film's smoothness (`Weathered.film`); add it to the ambient light. Returns
// a value rather than writing through a `Lit` pointer, so `Lit` stays in registers on Metal.
fn weather_film(film: f32, ng: vec3<f32>, rel: vec3<f32>) -> vec3<f32> {
    if (film <= 0.0) {
        return vec3<f32>(0.0);
    }
    let d = normalize(rel);
    // The film levels out the small facets of gentle ground: it mirrors a flatter normal.
    let nf = normalize(mix(ng, vec3<f32>(0.0, 1.0, 0.0), 0.6 * smoothstep(0.6, 0.9, ng.y)));
    let ndv = max(dot(nf, -d), 0.0);
    let fres = min(0.02 + 0.98 * pow(1.0 - ndv, 5.0), 0.45);
    var r = reflect(d, nf);
    r = normalize(vec3<f32>(r.x, max(r.y, 0.03), r.z));
    return eval_sky_sh(r) * (frame.params.z * fres * film);
}

// Sparkle of sunlit snow near the camera: the factor the direct light gains (0 off snow and
// beyond 14 m), from a sparse world-space grid of crystals facing the sun.
fn snow_glint(snow: f32, ng: vec3<f32>, rel: vec3<f32>) -> f32 {
    let dist = length(rel);
    let fade = 1.0 - smoothstep(6.0, 14.0, dist);
    if (snow <= 0.0 || fade <= 0.0) {
        return 0.0;
    }
    let cell = vec3<i32>(floor((frame.cam_pos.xyz + rel) * 28.0));
    let facing = smoothstep(0.75, 1.0, dot(reflect(rel / max(dist, 1.0e-4), ng), frame.sun.xyz));
    return 3.0 * step(0.993, hash3(cell)) * facing * fade * snow;
}

// Cool blue tint of the shade on snow (`snow` the cover share): multiplies the ambient light.
fn snow_shade_tint(snow: f32) -> vec3<f32> {
    return mix(vec3<f32>(1.0), vec3<f32>(0.94, 0.98, 1.06), snow);
}

// ---- Seasonal foliage (weather.rs `season_weights`, foliage_tex.rs `style_season`) ----

// Season classes of a foliage style: evergreen needles never change colour.
const SEASON_EVERGREEN: u32 = 0u;
const SEASON_LEAF: u32 = 1u;
const SEASON_FERN: u32 = 2u;
const SEASON_GRASS: u32 = 3u;

// Linear luminance.
fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// The hue `tgt` at the brightness of `c` times `gain`.
fn hue_like(tgt: vec3<f32>, c: vec3<f32>, gain: f32) -> vec3<f32> {
    return tgt * (luma(c) * gain / max(luma(tgt), 1.0e-4));
}

// Foliage colour `c` of season class `kind` in the current season; `h` (0..1) is a per-plant
// hash that picks the autumn colour (gold, amber or russet) and staggers the turning. Returns `c`
// unchanged in summer and for evergreens.
fn season_foliage(c: vec3<f32>, kind: u32, h: f32) -> vec3<f32> {
    let spring = env.season.y;
    let autumn = env.season.z;
    let winter = env.season.w;
    if (!SEASON_FX || kind == SEASON_EVERGREEN || spring + autumn + winter <= 0.0) {
        return c;
    }
    // Spring: fresh, brighter yellow-green flush.
    var fresh = hue_like(vec3<f32>(0.40, 0.62, 0.12), c, 1.25);
    // Autumn: a tapestry per plant; ferns turn copper, grass golden olive.
    var turned: vec3<f32>;
    var dormant: vec3<f32>;
    var turn_k = 1.0;
    if (kind == SEASON_FERN) {
        turned = hue_like(vec3<f32>(0.55, 0.22, 0.07), c, 1.35);
        dormant = hue_like(vec3<f32>(0.36, 0.20, 0.10), c, 1.0);
    } else if (kind == SEASON_GRASS) {
        turned = mix(c, hue_like(vec3<f32>(0.50, 0.42, 0.14), c, 1.15), 0.7);
        dormant = hue_like(vec3<f32>(0.42, 0.36, 0.20), c, 1.1);
        fresh = mix(c, fresh, 0.6);
    } else {
        let gold = vec3<f32>(0.70, 0.48, 0.05);
        let amber = vec3<f32>(0.66, 0.28, 0.04);
        let russet = vec3<f32>(0.48, 0.13, 0.04);
        let pick = fract(h * 7.31);
        turned = select(select(russet, amber, pick < 0.72), gold, pick < 0.40);
        turned = hue_like(turned, c, 1.6);
        dormant = hue_like(vec3<f32>(0.32, 0.24, 0.12), c, 0.9);
        // Some trees turn late and keep a green tinge.
        turn_k = mix(0.55, 1.0, smoothstep(0.1, 0.35, h));
    }
    let summer = max(1.0 - spring - autumn - winter, 0.0);
    return c * summer + fresh * spring + mix(c, turned, turn_k) * autumn + dormant * winter;
}

fn shade_ground(in: VsOut, n_in: vec3<f32>, mat_ids: u32, mat_w: vec4<f32>, canopy: f32) -> Opaque {
    g_frag_xy = in.pos.xy;
    if (in.horizon > -1.0) {
        g_far_vis = smoothstep(in.horizon - 0.04, in.horizon + 0.04, frame.sun.y);
    }
    let wp = frame.cam_pos.xyz + in.rel;
    let dist = length(in.rel);
    let d = in.rel / max(dist, 1.0e-4);
    let n_geom = n_in;
    var n = n_geom;
    // Projections and weathering follow the smooth mesh normal: the baked erosion detail of the far
    // normal would push gentle ground into the (three times dearer) triplanar blend.
    let n_mesh = normalize(in.normal);
    let slope = 1.0 - abs(n_mesh.y);
    let steep = smoothstep(0.10, 0.48, slope);
    // The micro normals and streaks fade with distance (the mips do the same smoothly). The
    // pattern's albedo and height do not: they stay, and past 40 m the hill-scale octaves of
    // `far_retile` take over from the tile scale.
    let df = 1.0 - smoothstep(60.0, 220.0, dist);
    let far_mix = smoothstep(FAR_MACRO_M.x, FAR_MACRO_M.y, dist);
    // Share of the photoscan look for materials that have a scan set (1 on the voxel terrain).
    let scan_w = select(1.0, 1.0 - smoothstep(FAR_SCAN_M.x, FAR_SCAN_M.y, dist), in.far_flag > 0.5);
    let dwx = dpdx(in.rel);
    let dwy = dpdy(in.rel);
    let tw = projection_weights(n_mesh);

    // Up to four materials: sample each one's pattern, then blend by height.
    var w4 = mat_w;
    w4 = w4 / max(w4.x + w4.y + w4.z + w4.w, 1.0e-4);
    // Dominant slot (the only one that is hex-tiled and, on the far terrain, re-tiled at hill scale).
    var dom = 0u;
    for (var i = 1u; i < 4u; i++) {
        if (w4[i] > w4[dom]) {
            dom = i;
        }
    }
    // Hill-scale pattern of the dominant material (shared by all slots).
    var macro_p = vec4<f32>(0.5, 0.5, 1.0, 0.5);
    if (far_mix > 0.0 && in.far_flag > 0.5) {
        let md = materials[(mat_ids >> (8u * dom)) & 255u];
        macro_p = far_retile(md.pattern_layer, md.scale_m, wp, dwx, dwy, dist);
    }
    // Per slot: the photoscan sample (albedo, height) and the pattern sample, each taken only where
    // its share `sw` / `1 - sw` is non-zero.
    var pat: array<vec4<f32>, 4>;
    var scan: array<vec4<f32>, 4>;
    var sws = vec4<f32>(0.0);
    var hs = vec4<f32>(0.0);
    var max_h = 0.0;
    for (var i = 0u; i < 4u; i++) {
        if (w4[i] < MIN_SLOT_W) {
            continue;
        }
        let m = materials[(mat_ids >> (8u * i)) & 255u];
        let sw = select(0.0, scan_w, SCAN_ENABLED && m.scan_layer != NO_SCAN);
        sws[i] = sw;
        var h_val = 0.5;
        if (sw > 0.0) {
            let ah = tri_scan_ah(m, wp, dwx, dwy, tw);
            scan[i] = ah;
            h_val = ah.a;
        }
        if (sw < 1.0) {
            let p = tri_pbr(m.pattern_layer, 1.0 / m.scale_m, wp, dwx, dwy, tw);
            pat[i] = p;
            h_val = mix(p.x, h_val, sw);
        }
        // The hill-scale height pushes neighbouring slots in opposite directions: material borders
        // break up into patches instead of following the coarse vertices. Steep bedded faces keep
        // their straight contacts (bands), so the push fades out with the slope.
        let side = select(-1.0, 1.0, ((mat_ids >> (8u * i)) & 1u) == 0u);
        hs[i] = w4[i] * max(0.25 + h_val + side * (macro_p.x - 0.5) * 0.9 * far_mix * (1.0 - steep), 0.02);
        max_h = max(max_h, hs[i]);
    }
    // Height-blend sharpness: crisp near the camera, soft on the coarse far clipmap triangles
    // (8 to 16 m) where sharp boundaries would read as zebra stripes.
    let blend_sharp = mix(0.18, 0.55, max(smoothstep(70.0, 160.0, dist), far_mix));
    var hw = vec4<f32>(0.0);
    for (var i = 0u; i < 4u; i++) {
        if (w4[i] >= MIN_SLOT_W) {
            hw[i] = max(hs[i] - (max_h - blend_sharp), 0.001);
        }
    }
    var albedo = vec3<f32>(0.0);
    var rough = 0.0;
    var tilt = vec3<f32>(0.0);
    var hsum = 0.0;
    var grass_w = 0.0;
    var porosity = 0.0;
    for (var i = 0u; i < 4u; i++) {
        if (hw[i] < 0.02) {
            continue;
        }
        let m = materials[(mat_ids >> (8u * i)) & 255u];
        porosity += hw[i] * m.porosity;
        let sw = sws[i];
        let macro_cavity = mix(1.0, mix(0.7, 1.0, macro_p.z), far_mix);
        if (sw > 0.0) {
            // The voxel terrain's photoscan shading (`shade_chunk`), as far as it reaches.
            var scan_ao = 1.0;
            var scan_r = m.roughness;
            if (df > 0.01) {
                let nr = tri_scan_nr(m, wp, dwx, dwy, tw);
                scan_ao = mix(1.0, nr.ao, df);
                scan_r = mix(m.roughness, nr.rough, df);
                tilt += (hw[i] * df * sw) * nr.tilt;
            }
            let cavity = mix(0.45, 1.0, scan_ao) * macro_cavity;
            albedo += (hw[i] * sw) * scan[i].rgb * cavity;
            rough += (hw[i] * sw) * clamp(scan_r, 0.05, 1.0);
        }
        if (sw < 1.0) {
            let p = pat[i];
            let pw = hw[i] * (1.0 - sw);
            let cavity = mix(0.45, 1.0, p.z) * macro_cavity;
            let contrast = 0.9 + 2.5 * m.contrast;
            let shade = (1.0 + (p.y - 0.5) * contrast) * (1.0 + (macro_p.y - 0.5) * contrast * 0.9 * far_mix);
            albedo += pw * m.albedo * (shade * cavity);
            rough += pw * clamp(m.roughness + (p.w - 0.5) * 0.5 + (macro_p.w - 0.5) * 0.3 * far_mix, 0.05, 1.0);
            if (df > 0.01) {
                tilt += (pw * df * clamp(0.6 + 2.5 * m.contrast, 0.6, 1.4))
                    * tri_normal_delta(m.pattern_layer, 1.0 / m.scale_m, wp, dwx, dwy, tw);
            }
        }
        hsum += hw[i];
        grass_w += hw[i] * f32(m.is_grass);
    }
    grass_w = grass_w / max(hsum, 1.0e-4);
    albedo = albedo / max(hsum, 1.0e-4);
    rough = rough / max(hsum, 1.0e-4);
    tilt = tilt / max(hsum, 1.0e-4);
    n = normalize(n + (tilt - n * dot(tilt, n)));
    albedo = wet_ground(albedo, &rough, wp, porosity / max(hsum, 1.0e-4));

    // Weathering: darker crevices, water-staining streaks down steep faces, and the distance
    // stable macro breakup.
    albedo *= mix(0.80, 1.0, smoothstep(0.35, 1.0, in.ao));
    if (steep > 0.0 && df > 0.0) {
        // The stain coordinate is warped and the stain gated sparsely (about 30 % of the face, in
        // irregular patches), so no regular comb of streaks runs down a wall.
        let su = vec2<f32>((wp.x + wp.z) * 0.35 + 1.7 * vnoise2(wp.xz / 5.0), wp.y * 0.045);
        let sdx = vec2<f32>((dwx.x + dwx.z) * 0.35, dwx.y * 0.045);
        let sdy = vec2<f32>((dwy.x + dwy.z) * 0.35, dwy.y * 0.045);
        let streak = textureSampleGrad(terrain_pbr, terrain_sampler, su, 4u, sdx, sdy);
        let stain_gate = smoothstep(0.45, 0.75, vnoise2(wp.xz / 7.0 + 3.7));
        albedo *= 1.0 - 0.30 * steep * df * stain_gate * clamp((streak.y - 0.35) * 2.2, 0.0, 1.0);
        rough = clamp(rough - 0.06 * steep * df * stain_gate * streak.y, 0.05, 1.0);
    }
    albedo *= macro_variation(wp);
    // Grass carpet: past the instanced tufts (cross-fading over 30 to 60 m) the turf itself gets a
    // blade/root colour blend, directional streaks, density darkening and a grazing sheen.
    let carpet = grass_w * smoothstep(30.0, 60.0, dist) * (1.0 - steep);
    let ndv_c = clamp(dot(n, -d), 0.0, 1.0);
    if (carpet > 0.0) {
        let tuv = wp.xz * 0.55;
        let turf = textureSampleGrad(terrain_pbr, terrain_sampler, tuv, 5u, dwx.xz * 0.55, dwy.xz * 0.55);
        let streak = turf.y - 0.5;
        let blade_root = mix(vec3<f32>(0.62, 0.78, 0.40), vec3<f32>(0.78, 0.74, 0.46), smoothstep(0.35, 0.75, turf.x));
        albedo = mix(albedo, albedo * blade_root * 1.12, 0.40 * carpet);
        albedo *= 1.0 + streak * 0.55 * carpet * (0.4 + 0.6 * ndv_c);
        albedo *= 1.0 - 0.28 * carpet * pow(1.0 - ndv_c, 2.0) - 0.14 * carpet * (1.0 - turf.z);
        rough = mix(rough, max(rough, 0.82), 0.6 * carpet);
    }
    // Far terrain: the forest canopy where the impostors have faded.
    let canopy_fade = smoothstep(CANOPY_FADE_M.x, CANOPY_FADE_M.y, dist);
    if (canopy > 0.02 && canopy_fade > 0.0) {
        far_canopy(canopy, canopy_fade, wp, &albedo, &rough, &n);
    }
    // The turf follows the season like the grass tufts on it.
    if (grass_w > 0.0) {
        albedo = mix(albedo, season_foliage(albedo, SEASON_GRASS, 0.5), grass_w);
    }
    // The far terrain has no caves: it is all under the open sky.
    let wx = weather_ground(albedo, rough, n, n_geom, wp, grass_w, 1.0);
    albedo = wx.albedo;
    rough = wx.rough;
    n = wx.n;
    let vel = motion_vector(in.pos, in.prev_clip);
    let view = frame.misc.x;
    if (view == 2u) {
        return make_flat(n * 0.5 + 0.5, n, vel);
    }
    if (view == 1u) {
        return make_flat(albedo, n, vel);
    }

    // The smooth geometric normal feeds the GTAO: the grain and crag micro-normals would only add noise.
    var lit = shade_surface(in.rel, n, n_geom, albedo, rough, in.ao);
    // Ashikhmin/Charlie-style grazing sheen of the grass carpet, lit by the sky.
    lit.ambient += albedo * sky_irr_up() * (pow(1.0 - ndv_c, 3.0) * 0.18 * carpet * in.ao);
    lit.ambient = lit.ambient * snow_shade_tint(wx.snow) + weather_film(wx.film, n_geom, in.rel) * in.ao;
    lit.direct *= 1.0 + snow_glint(wx.snow, n_geom, in.rel);
    return make_opaque(lit, n_geom, vel);
}

// Lean near-chunk twin of `shade_ground` (`far_flag == 0`, no baked horizon, no canopy): with the
// default `macro_p` every `far_mix` term of the shared body cancels, so this is the same image
// without the far re-tiling, canopy and far-flag branches (fewer live registers on Metal).
fn shade_chunk(in: VsOut) -> Opaque {
    g_frag_xy = in.pos.xy;
    let wp = frame.cam_pos.xyz + in.rel;
    let dist = length(in.rel);
    let d = in.rel / max(dist, 1.0e-4);
    let n_geom = normalize(in.normal);
    var n = n_geom;
    let slope = 1.0 - abs(n_geom.y);
    let steep = smoothstep(0.10, 0.48, slope);
    let df = 1.0 - smoothstep(60.0, 220.0, dist);
    let dwx = dpdx(in.rel);
    let dwy = dpdy(in.rel);
    let tw = projection_weights(n_geom);

    var w4 = in.mat_w;
    w4 = w4 / max(w4.x + w4.y + w4.z + w4.w, 1.0e-4);
    var pat: array<vec4<f32>, 4>;
    var hs = vec4<f32>(0.0);
    var max_h = 0.0;
    for (var i = 0u; i < 4u; i++) {
        if (w4[i] < MIN_SLOT_W) {
            continue;
        }
        let m = materials[(in.mat_ids >> (8u * i)) & 255u];
        var h_val = 0.5;
        if (SCAN_ENABLED && m.scan_layer != NO_SCAN) {
            let ah = tri_scan_ah(m, wp, dwx, dwy, tw);
            pat[i] = ah;
            h_val = ah.a;
        } else {
            let p = tri_pbr(m.pattern_layer, 1.0 / m.scale_m, wp, dwx, dwy, tw);
            pat[i] = p;
            h_val = p.x;
        }
        hs[i] = w4[i] * max(0.25 + h_val, 0.02);
        max_h = max(max_h, hs[i]);
    }
    let blend_sharp = mix(0.18, 0.55, smoothstep(70.0, 160.0, dist));
    var hw = vec4<f32>(0.0);
    for (var i = 0u; i < 4u; i++) {
        if (w4[i] >= MIN_SLOT_W) {
            hw[i] = max(hs[i] - (max_h - blend_sharp), 0.001);
        }
    }
    var albedo = vec3<f32>(0.0);
    var rough = 0.0;
    var tilt = vec3<f32>(0.0);
    var hsum = 0.0;
    var grass_w = 0.0;
    var porosity = 0.0;
    for (var i = 0u; i < 4u; i++) {
        if (hw[i] < 0.02) {
            continue;
        }
        let m = materials[(in.mat_ids >> (8u * i)) & 255u];
        let p = pat[i];
        porosity += hw[i] * m.porosity;
        if (SCAN_ENABLED && m.scan_layer != NO_SCAN) {
            var scan_ao = 1.0;
            var scan_r = m.roughness;
            if (df > 0.01) {
                let nr = tri_scan_nr(m, wp, dwx, dwy, tw);
                scan_ao = mix(1.0, nr.ao, df);
                scan_r = mix(m.roughness, nr.rough, df);
                tilt += (hw[i] * df) * nr.tilt;
            }
            albedo += hw[i] * p.rgb * mix(0.45, 1.0, scan_ao);
            rough += hw[i] * clamp(scan_r, 0.05, 1.0);
        } else {
            let cavity = mix(0.45, 1.0, p.z);
            let contrast = 0.9 + 2.5 * m.contrast;
            let shade = 1.0 + (p.y - 0.5) * contrast;
            albedo += hw[i] * m.albedo * (shade * cavity);
            rough += hw[i] * clamp(m.roughness + (p.w - 0.5) * 0.5, 0.05, 1.0);
            if (df > 0.01) {
                tilt += (hw[i] * df * clamp(0.6 + 2.5 * m.contrast, 0.6, 1.4))
                    * tri_normal_delta(m.pattern_layer, 1.0 / m.scale_m, wp, dwx, dwy, tw);
            }
        }
        hsum += hw[i];
        grass_w += hw[i] * f32(m.is_grass);
    }
    grass_w = grass_w / max(hsum, 1.0e-4);
    albedo = albedo / max(hsum, 1.0e-4);
    rough = rough / max(hsum, 1.0e-4);
    tilt = tilt / max(hsum, 1.0e-4);
    n = normalize(n + (tilt - n * dot(tilt, n)));
    albedo = wet_ground(albedo, &rough, wp, porosity / max(hsum, 1.0e-4));

    albedo *= mix(0.80, 1.0, smoothstep(0.35, 1.0, in.ao));
    if (steep > 0.0 && df > 0.0) {
        let su = vec2<f32>((wp.x + wp.z) * 0.35 + 1.7 * vnoise2(wp.xz / 5.0), wp.y * 0.045);
        let sdx = vec2<f32>((dwx.x + dwx.z) * 0.35, dwx.y * 0.045);
        let sdy = vec2<f32>((dwy.x + dwy.z) * 0.35, dwy.y * 0.045);
        let streak = textureSampleGrad(terrain_pbr, terrain_sampler, su, 4u, sdx, sdy);
        let stain_gate = smoothstep(0.45, 0.75, vnoise2(wp.xz / 7.0 + 3.7));
        albedo *= 1.0 - 0.30 * steep * df * stain_gate * clamp((streak.y - 0.35) * 2.2, 0.0, 1.0);
        rough = clamp(rough - 0.06 * steep * df * stain_gate * streak.y, 0.05, 1.0);
    }
    albedo *= macro_variation(wp);
    let carpet = grass_w * smoothstep(30.0, 60.0, dist) * (1.0 - steep);
    let ndv_c = clamp(dot(n, -d), 0.0, 1.0);
    if (carpet > 0.0) {
        let tuv = wp.xz * 0.55;
        let turf = textureSampleGrad(terrain_pbr, terrain_sampler, tuv, 5u, dwx.xz * 0.55, dwy.xz * 0.55);
        let streak = turf.y - 0.5;
        let blade_root = mix(vec3<f32>(0.62, 0.78, 0.40), vec3<f32>(0.78, 0.74, 0.46), smoothstep(0.35, 0.75, turf.x));
        albedo = mix(albedo, albedo * blade_root * 1.12, 0.40 * carpet);
        albedo *= 1.0 + streak * 0.55 * carpet * (0.4 + 0.6 * ndv_c);
        albedo *= 1.0 - 0.28 * carpet * pow(1.0 - ndv_c, 2.0) - 0.14 * carpet * (1.0 - turf.z);
        rough = mix(rough, max(rough, 0.82), 0.6 * carpet);
    }
    // The turf follows the season like the grass tufts on it.
    if (grass_w > 0.0) {
        albedo = mix(albedo, season_foliage(albedo, SEASON_GRASS, 0.5), grass_w);
    }
    let wx = weather_ground(albedo, rough, n, n_geom, wp, grass_w, in.keep_sky);
    albedo = wx.albedo;
    rough = wx.rough;
    n = wx.n;
    let vel = motion_vector(in.pos, in.prev_clip);
    let view = frame.misc.x;
    if (view == 2u) {
        return make_flat(n * 0.5 + 0.5, n, vel);
    }
    if (view == 1u) {
        return make_flat(albedo, n, vel);
    }
    var lit = shade_surface_sky(in.rel, n, n_geom, albedo, rough, in.ao, in.keep_sky);
    lit.ambient += albedo * sky_irr_up() * (pow(1.0 - ndv_c, 3.0) * 0.18 * carpet * in.ao * sky_ambient_scale(in.keep_sky));
    lit.ambient = lit.ambient * snow_shade_tint(wx.snow) + weather_film(wx.film, n_geom, in.rel) * in.ao;
    lit.direct *= 1.0 + snow_glint(wx.snow, n_geom, in.rel);
    return make_opaque(lit, n_geom, vel);
}
