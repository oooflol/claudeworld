// Rain streaks and falling snowflakes (precip.rs), appended to smooth_terrain.wgsl for the frame
// uniform, the sun, sky and shadow helpers. One instanced draw of four-vertex strips over the lit
// HDR frame, depth tested against the opaque scene, premultiplied alpha, with motion vectors so
// the temporal upscaler keeps the streaks and flakes crisp. No instance buffer: every particle is
// a hash of its instance index, falling through one of three nested boxes around the camera
// (rain 12, 24 and 48 m, snow half that) that repeat in space, so the camera never leaves the
// precipitation.
//   instances [0, PRECIP_RAIN_MAX)                         rain: thin wind-slanted streaks
//   instances [PRECIP_RAIN_MAX, + PRECIP_SNOW_MAX)         snow: soft round fluttering flakes
// The CPU draws the range [PRECIP_RAIN_MAX - rain count, PRECIP_RAIN_MAX + snow count), so a
// particle keeps its index (and place) while the intensity changes.

struct Precip {
    // Horizontal drift of the air (x, z, m, wrapped at PRECIP_WRAP_M) and its step since the
    // previous frame (x, z, m).
    drift: vec4<f32>,
    // Clock (s, wrapped at PRECIP_CLOCK_WRAP_S), its step since the previous frame (s), rain and
    // snow intensity (0..1).
    clock: vec4<f32>,
}
@group(1) @binding(0) var<uniform> precip: Precip;
// World height (m) of the highest solid voxel per texel of world (x, z), wrapping (roof.rs).
@group(1) @binding(1) var roof_height: texture_2d<f32>;

// Keep in sync with precip.rs.
const PRECIP_RAIN_MAX: u32 = 1200u;
const PRECIP_SNOW_MAX: u32 = 1000u;
const PRECIP_BOX_M: f32 = 12.0;
// Keep in sync with roof.rs (a power of two).
const ROOF_TEXELS: i32 = 128;
const ROOF_TEXEL_M: f32 = 0.4;
// Terminal fall speed of a raindrop (2 to 3 mm) and of a snowflake, m/s.
const RAIN_FALL_M_S: f32 = 8.5;
const SNOW_FALL_M_S: f32 = 1.1;
// A streak is the path a drop covers in this time (motion blur of the eye), s.
const RAIN_STREAK_S: f32 = 0.045;
const RAIN_WIDTH_M: f32 = 0.004;
const SNOW_RADIUS_M: f32 = 0.02;
// Snowflakes flutter on a curl of this radius (m) and angular rate (rad/s).
const SNOW_CURL_M: f32 = 0.22;
const SNOW_CURL_RATE: f32 = 1.7;
// Smallest drawn half width, pixels.
const PRECIP_MIN_HALF_PX: f32 = 0.6;

struct PrecipVs {
    @builtin(position) pos: vec4<f32>,
    // Quad coordinates in [-1, 1]: x across the streak, y along it.
    @location(0) uv: vec2<f32>,
    @location(1) rel: vec3<f32>,
    // Opacity after widening to the smallest drawn size and the fade at the box edges.
    @location(2) @interpolate(flat) alpha: f32,
    // 0 rain, 1 snow.
    @location(3) @interpolate(flat) kind: f32,
    @location(4) prev_clip: vec4<f32>,
}

struct PrecipOut {
    @location(0) color: vec4<f32>,
    @location(1) velocity: vec4<f32>,
}

fn pc_hash(i: u32, k: u32) -> f32 {
    var h = (i * 0x9E3779B1u) ^ (k * 0x85EBCA6Bu);
    h = (h ^ (h >> 15u)) * 0x2C1B3C6Du;
    h = (h ^ (h >> 12u)) * 0x297A2D39u;
    h = h ^ (h >> 15u);
    return f32(h & 0xFFFFFFu) / 16777216.0;
}

// `p` wrapped into the box of edge `box` centred on the origin.
fn pc_wrap(p: vec3<f32>, box: f32) -> vec3<f32> {
    return p - box * floor(p / box + 0.5);
}

// Whether the camera-relative point `rel` lies under a roof, a cave ceiling or in the ground.
fn pc_covered(rel: vec3<f32>) -> bool {
    let p = frame.cam_pos.xyz + rel;
    let t = vec2<i32>(floor(p.xz / ROOF_TEXEL_M)) & vec2<i32>(ROOF_TEXELS - 1);
    return p.y < textureLoad(roof_height, t, 0).x;
}

// Sideways flutter of snowflake `i` at time `t`, m.
fn pc_curl(i: u32, t: f32) -> vec3<f32> {
    let ph = pc_hash(i, 7u) * 6.2831853;
    let rate = SNOW_CURL_RATE * (0.7 + 0.6 * pc_hash(i, 8u));
    let a = t * rate + ph;
    return vec3<f32>(cos(a), 0.0, sin(a * 0.73)) * SNOW_CURL_M;
}

@vertex
fn vs_precip(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> PrecipVs {
    let corner = vec2<f32>(f32(vi & 1u) * 2.0 - 1.0, f32(vi >> 1u) * 2.0 - 1.0);
    let snow = ii >= PRECIP_RAIN_MAX;
    let i = select(ii, ii - PRECIP_RAIN_MAX, snow);
    let t = precip.clock.x;
    let dt = precip.clock.y;
    // Nested boxes: half of the particles in the smallest, a quarter in each of the others, so
    // the density is highest near the eye; slow snow fills boxes half as large (6 to 24 m).
    let box = select(PRECIP_BOX_M, 0.5 * PRECIP_BOX_M, snow) * f32(1u << select(0u, (i % 4u) - 1u, i % 4u >= 2u));
    let seed = vec3<f32>(pc_hash(i, 1u + 9u * u32(snow)), pc_hash(i, 2u), pc_hash(i, 3u)) * box;
    let fall = select(RAIN_FALL_M_S, SNOW_FALL_M_S, snow) * (0.8 + 0.4 * pc_hash(i, 4u));
    let drift = vec3<f32>(precip.drift.x, 0.0, precip.drift.y);
    var curl = vec3<f32>(0.0);
    var curl_prev = vec3<f32>(0.0);
    if (snow) {
        curl = pc_curl(i, t);
        curl_prev = pc_curl(i, t - dt);
    }
    let centre = pc_wrap(seed + drift + curl - vec3<f32>(0.0, fall * t, 0.0) - frame.cam_pos.xyz, box);
    // The same particle one frame ago, in this frame's camera space (no wrap in between).
    let moved = vec3<f32>(precip.drift.z, -fall * dt, precip.drift.w) + (curl - curl_prev);
    let vel = vec3<f32>(precip.drift.z, 0.0, precip.drift.w) / max(dt, 1.0e-3) - vec3<f32>(0.0, fall, 0.0);
    // Fade at the box walls (horizontal and vertical) so wrapping particles never pop.
    let edge = 0.5 * box - max(max(abs(centre.x), abs(centre.z)), abs(centre.y));
    var alpha = smoothstep(0.0, 0.2 * box, edge) * (1.0 - frame.extra.z);
    let depth = max(dot(centre, frame.cam_fwd.xyz), 0.05);
    let px_m = 2.0 * depth * frame.cam_fwd.w / max(frame.jitter.w, 1.0);
    let min_half = PRECIP_MIN_HALF_PX * px_m;
    // The lower end of a streak, so that none pokes through a thin roof.
    let low = select(centre + 0.5 * RAIN_STREAK_S * vel, centre, snow);
    if (pc_covered(low)) {
        // Outside the clip volume: the whole strip is dropped.
        var none: PrecipVs;
        none.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return none;
    }
    var world: vec3<f32>;
    if (snow) {
        // A camera-facing disc.
        var half = SNOW_RADIUS_M * (0.6 + 0.8 * pc_hash(i, 5u));
        if (half < min_half) {
            alpha *= (half * half) / (min_half * min_half);
            half = min_half;
        }
        world = centre + (frame.cam_right.xyz * corner.x + frame.cam_up.xyz * corner.y) * half;
    } else {
        // A streak along the drop's velocity, as wide as a drop and turned to face the camera.
        let len_vec = vel * RAIN_STREAK_S;
        let axis = normalize(len_vec);
        let to_cam = -normalize(centre);
        var side = cross(axis, to_cam);
        side = side / max(length(side), 1.0e-4);
        var half_w = RAIN_WIDTH_M * (0.7 + 0.6 * pc_hash(i, 6u));
        if (half_w < min_half) {
            alpha *= half_w / min_half;
            half_w = min_half;
        }
        world = centre + side * (corner.x * half_w) + len_vec * (0.5 * corner.y);
    }
    var out: PrecipVs;
    out.pos = frame.view_proj * vec4<f32>(world, 1.0);
    out.uv = corner;
    out.rel = world;
    out.alpha = alpha;
    out.kind = select(0.0, 1.0, snow);
    out.prev_clip = frame.prev_view_proj * vec4<f32>(world - moved, 1.0);
    return out;
}

// Sunlight reaching a falling particle at `rel` through the cascades and the clouds.
fn precip_sun(rel: vec3<f32>) -> vec3<f32> {
    if (frame.sun.w <= 0.0) {
        return vec3<f32>(0.0);
    }
    let vis = sun_visibility(rel, frame.sun.xyz, dot(rel, frame.cam_fwd.xyz), 1.0) * cloud_sun_shadow(rel);
    return sun_color() * (frame.sun.w * vis);
}

@fragment
fn fs_precip(in: PrecipVs) -> PrecipOut {
    g_frag_xy = in.pos.xy;
    var o: PrecipOut;
    let view = normalize(in.rel);
    if (in.kind < 0.5) {
        // Rain: a thin water streak, brightest along its axis, tapering at both ends. Water
        // mostly passes the light on: the sky behind and around it, a forward glint of the sun.
        let across = 1.0 - in.uv.x * in.uv.x;
        let along = 1.0 - pow(abs(in.uv.y), 4.0);
        let cover = across * along * in.alpha * (0.16 + 0.30 * precip.clock.z);
        if (cover <= 0.001) {
            discard;
        }
        let glint = 0.15 + 1.6 * hg_phase(dot(view, frame.sun.xyz));
        let light = sky_irr_up() * 0.9 + precip_sun(in.rel) * (0.08 * glint);
        o.color = vec4<f32>(light * cover, cover * 0.35);
        o.velocity = vec4<f32>(motion_vector(in.pos, in.prev_clip), 0.0, clamp(cover * 4.0, 0.0, 1.0));
        return o;
    }
    // Snow: a soft white disc lit by the sun (scattering mostly forward) and the sky.
    let r2 = dot(in.uv, in.uv);
    if (r2 >= 1.0) {
        discard;
    }
    let cover = (1.0 - smoothstep(0.35, 1.0, r2)) * in.alpha * (0.75 + 0.25 * precip.clock.w);
    let phase = 0.35 + 0.6 * hg_phase(dot(view, frame.sun.xyz));
    let light = SNOW_ALBEDO * (precip_sun(in.rel) * phase + 1.3 * sky_irr_up());
    o.color = vec4<f32>(light * cover, cover);
    o.velocity = vec4<f32>(motion_vector(in.pos, in.prev_clip), 0.0, clamp(cover * 2.0, 0.0, 1.0));
    return o;
}
