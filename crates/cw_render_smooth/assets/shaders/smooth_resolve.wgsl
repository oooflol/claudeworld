// Temporal upscaler and display transform of the smooth renderer, two fullscreen passes at the
// output resolution:
//
//   fs_resolve  gathers the five internal texels of a cross around each output pixel with a
//               Gaussian kernel centred on the jittered sample positions, reprojects the previous
//               output (five-tap Catmull-Rom) with the motion vector of the closest texel, clamps
//               it to the neighbourhood in YCoCg (mean +- variance of the cross), drops it where
//               the depth changed (disocclusion) and blends. Writes linear HDR plus the view depth
//               (alpha) to the history texture. With TAA off the history weight is 0: a plain
//               upscale. It also writes the exposed, AgX tone mapped, sRGB encoded colour to the
//               display texture. The exposure comes from the auto exposure pass.
//   fs_present  AMD contrast adaptive sharpening of the display texture (and, for an sRGB
//               surface, the decode back to linear), into the swapchain.

struct Resolve {
    // xy = output size (px), zw = internal size (px)
    sizes: vec4<f32>,
    // xy = offset of this frame's samples from the texel centres (px, y down),
    // z = history weight, w = 1 when the history is valid
    jitter_hist: vec4<f32>,
    // x = sharpness 0..1, y = 1 when the target is sRGB (hardware encode), z = near plane (m),
    // w = user exposure multiplier, 0 for the debug views (shown unexposed)
    misc: vec4<f32>,
}

struct ExposureState {
    // x = adapted exposure from the auto exposure pass
    v: vec4<f32>,
}

@group(0) @binding(0) var<uniform> r: Resolve;
@group(0) @binding(1) var hdr: texture_2d<f32>;
@group(0) @binding(2) var velocity: texture_2d<f32>;
@group(0) @binding(3) var depth: texture_depth_2d;
@group(0) @binding(4) var history: texture_2d<f32>;
@group(0) @binding(5) var history_samp: sampler;
@group(0) @binding(6) var resolved: texture_2d<f32>;
@group(0) @binding(7) var<storage, read> exposure_state: ExposureState;
// Dual-Kawase bloom (exposed linear, half internal size) and radial sun shafts (linear, quarter
// size) from smooth_post.wgsl.
@group(0) @binding(8) var bloom_tex: texture_2d<f32>;
@group(0) @binding(9) var shafts_tex: texture_2d<f32>;

const BLOOM_STRENGTH: f32 = 0.045;
const SHAFT_STRENGTH: f32 = 0.35;

// Depth stored for the sky (m).
const SKY_DEPTH_M: f32 = 60000.0;
const CLAMP_GAMMA: f32 = 1.25;

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Luma-weighted tone compression: bright texels cannot dominate a blend (no fireflies).
fn compress(c: vec3<f32>) -> vec3<f32> {
    return c / (1.0 + luma(c));
}

fn decompress(c: vec3<f32>) -> vec3<f32> {
    return c / max(1.0 - luma(c), 1.0e-4);
}

fn to_ycocg(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        0.25 * c.r + 0.5 * c.g + 0.25 * c.b,
        0.5 * c.r - 0.5 * c.b,
        -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}

fn from_ycocg(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

fn load_hdr(p: vec2<i32>) -> vec3<f32> {
    let q = clamp(p, vec2<i32>(0), vec2<i32>(r.sizes.zw) - 1);
    return max(textureLoad(hdr, q, 0).rgb, vec3<f32>(0.0));
}

fn history_tap(uv: vec2<f32>) -> vec3<f32> {
    return textureSampleLevel(history, history_samp, uv, 0.0).rgb;
}

// Catmull-Rom filtered history in five bilinear taps.
fn history_bicubic(uv: vec2<f32>) -> vec3<f32> {
    let size = r.sizes.xy;
    let pos = uv * size;
    let centre = floor(pos - 0.5) + 0.5;
    let f = pos - centre;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let t0 = (centre - 1.0) / size;
    let t3 = (centre + 2.0) / size;
    let t12 = (centre + w2 / w12) / size;
    let c = history_tap(vec2<f32>(t12.x, t0.y)) * (w12.x * w0.y)
        + history_tap(vec2<f32>(t0.x, t12.y)) * (w0.x * w12.y)
        + history_tap(vec2<f32>(t12.x, t12.y)) * (w12.x * w12.y)
        + history_tap(vec2<f32>(t3.x, t12.y)) * (w3.x * w12.y)
        + history_tap(vec2<f32>(t12.x, t3.y)) * (w12.x * w3.y);
    let wsum = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return max(c / wsum, vec3<f32>(0.0));
}

struct ResolveOut {
    // Linear HDR colour and view depth: the next frame's history.
    @location(0) history: vec4<f32>,
    // Tone mapped, perceptually encoded colour for the present pass.
    @location(1) display: vec4<f32>,
}

@fragment
fn fs_resolve(@builtin(position) frag: vec4<f32>) -> ResolveOut {
    let uv = frag.xy / r.sizes.xy;
    let p = uv * r.sizes.zw;
    let jit = r.jitter_hist.xy;
    // The internal texel whose jittered sample lies nearest to this output pixel.
    let base = vec2<i32>(floor(p + jit));
    let max_px = vec2<i32>(r.sizes.zw) - 1;

    var acc = vec3<f32>(0.0);
    var wsum = 0.0;
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    var nearest = base;
    var nearest_d = -1.0;
    // The cross of five texels: centre, left, right, up, down. The diagonals of a 3 x 3 gather
    // carry almost no weight in the kernel but cost four more loads per pixel.
    for (var k = 0; k < 5; k++) {
        var off = vec2<i32>(0);
        if (k == 1) { off = vec2<i32>(-1, 0); }
        if (k == 2) { off = vec2<i32>(1, 0); }
        if (k == 3) { off = vec2<i32>(0, -1); }
        if (k == 4) { off = vec2<i32>(0, 1); }
        let i = base + off;
        let c = compress(load_hdr(i));
        let s = vec2<f32>(i) + 0.5 - jit - p;
        // Compact polynomial stand-in for a Gaussian (zero at 1.5 texels).
        let q = max(1.0 - dot(s, s) * (1.0 / 2.25), 0.0);
        let w = q * q;
        acc += c * w;
        wsum += w;
        let y = to_ycocg(c);
        m1 += y;
        m2 += y * y;
        // Closest depth over the cross decides velocity and rejection.
        let ic = clamp(i, vec2<i32>(0), max_px);
        let d = textureLoad(depth, ic, 0);
        if (d > nearest_d) {
            nearest_d = d;
            nearest = ic;
        }
    }
    let cur = acc / wsum;
    let view_depth = select(r.misc.z / nearest_d, SKY_DEPTH_M, nearest_d <= 0.0);
    let stored_depth = min(view_depth, SKY_DEPTH_M);

    var result = cur;
    var weight = r.jitter_hist.z;
    if (r.jitter_hist.w > 0.5 && weight > 0.0) {
        let vel = textureLoad(velocity, nearest, 0).xy;
        let prev_uv = uv - vec2<f32>(vel.x * 0.5, -vel.y * 0.5);
        if (all(prev_uv > vec2<f32>(0.0)) && all(prev_uv < vec2<f32>(1.0))) {
            let h_depth = textureLoad(history, vec2<i32>(prev_uv * r.sizes.xy), 0).a;
            let rel = abs(h_depth - stored_depth) / max(stored_depth, 0.5);
            // Disocclusion: the surface now here was not at the reprojected place before.
            weight *= 1.0 - smoothstep(0.04, 0.16, rel);
            let mean = m1 * 0.2;
            let sigma = sqrt(max(m2 * 0.2 - mean * mean, vec3<f32>(0.0)));
            let lo = mean - CLAMP_GAMMA * sigma;
            let hi = mean + CLAMP_GAMMA * sigma;
            let h = clamp(to_ycocg(compress(history_bicubic(prev_uv))), lo, hi);
            result = mix(cur, from_ycocg(h), weight);
        }
    }
    let col = clamp(decompress(result), vec3<f32>(0.0), vec3<f32>(60000.0));
    // Debug views (misc.w = 0) bypass the auto exposure.
    let exposure = select(1.0, exposure_state.v.x * r.misc.w, r.misc.w > 0.0);
    // Bloom and sun shafts join the display path only (never the history), right before AgX.
    // The debug views (exposure multiplier 0) stay clean.
    let fx = select(0.0, 1.0, r.misc.w > 0.0);
    let bloom = textureSampleLevel(bloom_tex, history_samp, uv, 0.0).rgb;
    let shafts = textureSampleLevel(shafts_tex, history_samp, uv, 0.0).rgb;
    let lit = (col + shafts * (SHAFT_STRENGTH * fx)) * exposure + bloom * (BLOOM_STRENGTH * fx);
    return ResolveOut(vec4<f32>(col, stored_depth), vec4<f32>(srgb_encode(agx(lit)), 1.0));
}

// ---- display transform ----

// AgX filmic tone mapper (inset matrix, log2 encoding, 6th-order sigmoid, outset matrix, punchy
// contrast). Rolls highlights off smoothly instead of clipping bright chalk and sand to white.
fn agx_sigmoid(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

fn agx(x: vec3<f32>) -> vec3<f32> {
    let inset = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104));
    let outset = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116));
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    var v = inset * max(x, vec3<f32>(1.0e-10));
    v = clamp((log2(v) - min_ev) / (max_ev - min_ev), vec3<f32>(0.0), vec3<f32>(1.0));
    v = agx_sigmoid(v);
    // Punchy look: slight saturation boost (the contrast power is folded into the final pow).
    let l = luma(v);
    v = l + (v - l) * 1.12;
    v = outset * v;
    // The sigmoid output is display-encoded (~gamma 2.2); one pow linearises it and applies the
    // punchy contrast (exponent 1.08 on top).
    return clamp(pow(max(v, vec3<f32>(0.0)), vec3<f32>(2.376)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn srgb_encode(c: vec3<f32>) -> vec3<f32> {
    return select(1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3<f32>(0.0031308));
}

fn srgb_decode(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

// Tone-mapped, sRGB-encoded (perceptual) colour of a texel.
fn display_tap(p: vec2<i32>) -> vec3<f32> {
    let q = clamp(p, vec2<i32>(0), vec2<i32>(r.sizes.xy) - 1);
    return textureLoad(resolved, q, 0).rgb;
}

@fragment
fn fs_present(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(frag.xy);
    let e = display_tap(p);
    let b = display_tap(p + vec2<i32>(0, -1));
    let d = display_tap(p + vec2<i32>(-1, 0));
    let f = display_tap(p + vec2<i32>(1, 0));
    let h = display_tap(p + vec2<i32>(0, 1));
    // AMD FidelityFX CAS (cross): the sharpening amount follows the headroom of the local
    // contrast, so flat areas and already harsh edges are left alone.
    let mn = min(min(min(d, e), min(f, b)), h);
    let mx = max(max(max(d, e), max(f, b)), h);
    let amp = sqrt(clamp(min(mn, vec3<f32>(1.0) - mx) / max(mx, vec3<f32>(1.0e-4)), vec3<f32>(0.0), vec3<f32>(1.0)));
    let peak = -1.0 / mix(8.0, 5.0, r.misc.x);
    let w = amp * peak;
    var c = clamp((b * w + d * w + f * w + h * w + e) / (1.0 + 4.0 * w), vec3<f32>(0.0), vec3<f32>(1.0));
    if (r.misc.y > 0.5) {
        c = srgb_decode(c);
    }
    return vec4<f32>(c, 1.0);
}
