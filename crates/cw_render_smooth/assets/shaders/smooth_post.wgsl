// Post effects between the finished HDR frame and the resolve pass: a Dual-Kawase bloom and
// screen-space radial sun shafts (god rays). Appended to smooth_terrain.wgsl (frame uniform, sun
// colour, interleaved gradient noise).
//
//   fs_bloom_pre    5-tap downsample of the HDR frame to half resolution with a soft knee
//                   threshold on the exposed colour: only the sun disk, bright glints and fires
//   fs_bloom_down   Dual-Kawase downsample (five taps), three more times
//   fs_bloom_up     Dual-Kawase upsample (eight taps) plus the mip of the same size, four times
//   fs_shaft_mask   quarter resolution: unoccluded sky near the projected sun, tinted by the sun
//                   colour (the physical transmittance), black where terrain or trees block it
//   fs_shaft_blur   24 taps from the pixel towards the sun, jittered, exponentially decaying
// The resolve pass adds `bloom * 0.045` (exposed) and `shafts * 0.35` (before exposure).

struct PostU {
    // xy = 1 / size of the source texture, z = bloom threshold (exposed linear), w = knee.
    a: vec4<f32>,
    // xy = size of this target (px), zw = size of the depth buffer (px).
    b: vec4<f32>,
}

struct PostExposure {
    v: vec4<f32>,
}

@group(1) @binding(0) var<uniform> pu: PostU;
@group(1) @binding(1) var post_src: texture_2d<f32>;
@group(1) @binding(2) var post_add: texture_2d<f32>;
@group(1) @binding(3) var post_samp: sampler;
@group(1) @binding(4) var<storage, read> post_exposure: PostExposure;
@group(1) @binding(5) var post_depth: texture_depth_2d;

@vertex
fn vs_post(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

fn post_uv(frag: vec4<f32>) -> vec2<f32> {
    return frag.xy / pu.b.xy;
}

fn tap(uv: vec2<f32>) -> vec3<f32> {
    return textureSampleLevel(post_src, post_samp, uv, 0.0).rgb;
}

// Dual-Kawase downsample: the centre (weight 4) and four diagonal bilinear taps, / 8.
fn kawase_down(uv: vec2<f32>) -> vec3<f32> {
    let h = pu.a.xy * 0.5;
    var c = tap(uv) * 4.0;
    c += tap(uv + vec2<f32>(-h.x, -h.y));
    c += tap(uv + vec2<f32>(h.x, -h.y));
    c += tap(uv + vec2<f32>(-h.x, h.y));
    c += tap(uv + vec2<f32>(h.x, h.y));
    return c * 0.125;
}

@fragment
fn fs_bloom_pre(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    // The source is the full-size HDR frame: one texel is two target texels.
    let c = kawase_down(post_uv(frag)) * post_exposure.v.x;
    let br = max(max(c.r, c.g), c.b);
    let thr = pu.a.z;
    let knee = pu.a.w;
    var soft = clamp(br - thr + knee, 0.0, 2.0 * knee);
    soft = soft * soft / (4.0 * knee + 1.0e-4);
    let w = max(soft, br - thr) / max(br, 1.0e-4);
    return vec4<f32>(min(c * max(w, 0.0), vec3<f32>(60000.0)), 1.0);
}

@fragment
fn fs_bloom_down(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(kawase_down(post_uv(frag)), 1.0);
}

@fragment
fn fs_bloom_up(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = post_uv(frag);
    // pu.a.xy is the texel of the (smaller) source.
    let h = pu.a.xy * 0.5;
    var c = tap(uv + vec2<f32>(-2.0 * h.x, 0.0));
    c += tap(uv + vec2<f32>(-h.x, h.y)) * 2.0;
    c += tap(uv + vec2<f32>(0.0, 2.0 * h.y));
    c += tap(uv + vec2<f32>(h.x, h.y)) * 2.0;
    c += tap(uv + vec2<f32>(2.0 * h.x, 0.0));
    c += tap(uv + vec2<f32>(h.x, -h.y)) * 2.0;
    c += tap(uv + vec2<f32>(0.0, -2.0 * h.y));
    c += tap(uv + vec2<f32>(-h.x, -h.y)) * 2.0;
    let up = c * (1.0 / 12.0);
    let same = textureSampleLevel(post_add, post_samp, uv, 0.0).rgb;
    return vec4<f32>(up * 0.6 + same, 1.0);
}

// ---- sun shafts ----

struct SunScreen {
    // xy = uv of the sun on screen, z = 1 when the shafts apply (sun up and in front).
    uv: vec2<f32>,
    on: f32,
}

fn sun_screen() -> SunScreen {
    let sun = frame.sun.xyz;
    var s: SunScreen;
    s.uv = vec2<f32>(0.5);
    s.on = 0.0;
    if (sun.y > -0.02 && dot(frame.cam_fwd.xyz, sun) > 0.0) {
        let clip = frame.view_proj * vec4<f32>(sun * 1000.0, 1.0);
        if (clip.w > 1.0e-3) {
            s.uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
            s.on = 1.0;
        }
    }
    return s;
}

@fragment
fn fs_shaft_mask(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let ss = sun_screen();
    if (ss.on < 0.5) {
        return vec4<f32>(0.0);
    }
    let uv = post_uv(frag);
    let sky_here = textureLoad(post_depth, vec2<i32>(uv * pu.b.zw), 0) <= 0.0;
    if (!sky_here) {
        return vec4<f32>(0.0);
    }
    let aspect = frame.cam_right.w;
    let dist = length((uv - ss.uv) * vec2<f32>(aspect, 1.0));
    let w = exp(-dist * 6.0);
    // Physical sun colour (white high, orange low); scaled to sky radiance by the sun intensity.
    let col = sun_color() * (w * frame.sun.w * 0.5);
    return vec4<f32>(min(col, vec3<f32>(60.0)), 1.0);
}

@fragment
fn fs_shaft_blur(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let ss = sun_screen();
    if (ss.on < 0.5) {
        return vec4<f32>(0.0);
    }
    let uv = post_uv(frag);
    let jitter = ign(frag.xy * 4.0);
    let to_sun = ss.uv - uv;
    var acc = vec3<f32>(0.0);
    var decay = 1.0;
    var norm = 0.0;
    for (var i = 0; i < 24; i++) {
        let f = (f32(i) + jitter) / 24.0;
        let p = clamp(uv + to_sun * f * 0.9, vec2<f32>(0.0), vec2<f32>(1.0));
        acc += tap(p) * decay;
        norm += decay;
        decay *= 0.94;
    }
    // Shafts fade near the horizon sun and out when it is far off screen.
    let off = max(abs(ss.uv.x - 0.5), abs(ss.uv.y - 0.5));
    let gate = 1.0 - smoothstep(0.8, 1.6, off);
    return vec4<f32>(acc / max(norm, 1.0e-3) * gate, 1.0);
}
