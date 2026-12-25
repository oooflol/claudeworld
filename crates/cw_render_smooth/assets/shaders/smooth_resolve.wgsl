// Temporal upscaler and display transform of the smooth renderer:
//
//   fs_resolve  gathers the five internal texels of a cross around each output pixel with a
//               Gaussian kernel centred on the jittered sample positions, reprojects the previous
//               output (five-tap Catmull-Rom) with the motion vector of the closest texel, clamps
//               it to the neighbourhood in YCoCg (mean +- variance of the cross), drops it where
//               the depth changed (disocclusion) and blends. Writes linear HDR plus the view depth
//               (alpha) to the history texture and tone-mapped sRGB to the display texture.
//   fs_present  AMD contrast adaptive sharpening of the display texture into the swapchain.
//   cs_resolve  both in one compute pass; fs_blit copies its output when the target cannot be
//               written as a storage texture.

// Precision aliases: replaced with `enable f16;` + `f16` aliases when `Features::SHADER_F16` is
// present (see `resolve::with_half_types`), keeping this file valid standalone WGSL.
alias hf = f32;
alias hvec2 = vec2<f32>;
alias hvec3 = vec3<f32>;
alias hvec4 = vec4<f32>;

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
    // x = adapted exposure from the auto exposure pass, y = mean scene luminance it adapted to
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

// Night vision (Purkinje shift): the eye adapted to a dark scene (mean luminance of the auto
// exposure below the first value, fully below the second) sees dim pixels with its rods,
// desaturated towards blue; pixels brighter than the second pixel luminance (lamp light) keep
// their cone colour. Scene radiance in both.
const SCOTOPIC_ADAPT: vec2<f32> = vec2<f32>(0.10, 0.02);
const SCOTOPIC_PIXEL: vec2<f32> = vec2<f32>(0.004, 0.08);
const SCOTOPIC_TINT: vec3<f32> = vec3<f32>(0.62, 0.76, 1.08);
const SCOTOPIC_MAX: f32 = 0.8;

fn purkinje(c: vec3<f32>) -> vec3<f32> {
    let adapt = 1.0 - smoothstep(SCOTOPIC_ADAPT.y, SCOTOPIC_ADAPT.x, exposure_state.v.y);
    if (adapt <= 0.0) {
        return c;
    }
    let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    let w = adapt * SCOTOPIC_MAX * (1.0 - smoothstep(SCOTOPIC_PIXEL.x, SCOTOPIC_PIXEL.y, lum));
    // Rods peak near 507 nm: blue-green weighs more than in the photopic luminance.
    let rod = dot(c, vec3<f32>(0.05, 0.60, 0.35));
    return mix(c, SCOTOPIC_TINT * rod, w);
}

const BLOOM_STRENGTH: f32 = 0.045;
const SHAFT_STRENGTH: f32 = 0.35;

// Depth stored for the sky (m).
const SKY_DEPTH_M: f32 = 60000.0;
const CLAMP_GAMMA: hf = hf(1.25);

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

fn luma_h(c: hvec3) -> hf {
    return dot(c, hvec3(hf(0.2126), hf(0.7152), hf(0.0722)));
}

// Luma-weighted tone compression: bright texels cannot dominate a blend (no fireflies).
fn compress_h(c: hvec3) -> hvec3 {
    return c / (hf(1.0) + luma_h(c));
}

fn decompress_h(c: hvec3) -> vec3<f32> {
    let cf = vec3<f32>(c);
    let l = dot(cf, vec3<f32>(0.2126, 0.7152, 0.0722));
    return cf / max(1.0 - l, 1.0e-4);
}

fn to_ycocg_h(c: hvec3) -> hvec3 {
    return hvec3(
        hf(0.25) * c.r + hf(0.5) * c.g + hf(0.25) * c.b,
        hf(0.5) * c.r - hf(0.5) * c.b,
        hf(-0.25) * c.r + hf(0.5) * c.g - hf(0.25) * c.b);
}

fn from_ycocg_h(c: hvec3) -> hvec3 {
    return hvec3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

fn history_tap(uv: vec2<f32>) -> hvec3 {
    return hvec3(textureSampleLevel(history, history_samp, uv, 0.0).rgb);
}

// Catmull-Rom filtered history in five bilinear taps (UVs in f32, colour accumulation in hf).
fn history_bicubic(uv: vec2<f32>) -> hvec3 {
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
    let a0 = hf(w12.x * w0.y);
    let a1 = hf(w0.x * w12.y);
    let a2 = hf(w12.x * w12.y);
    let a3 = hf(w3.x * w12.y);
    let a4 = hf(w12.x * w3.y);
    let c = history_tap(vec2<f32>(t12.x, t0.y)) * a0
        + history_tap(vec2<f32>(t0.x, t12.y)) * a1
        + history_tap(vec2<f32>(t12.x, t12.y)) * a2
        + history_tap(vec2<f32>(t3.x, t12.y)) * a3
        + history_tap(vec2<f32>(t12.x, t3.y)) * a4;
    let wsum = a0 + a1 + a2 + a3 + a4;
    return max(c / wsum, hvec3(hf(0.0)));
}

struct ResolveOut {
    // Linear HDR colour and view depth: the next frame's history.
    @location(0) history: vec4<f32>,
    // Tone mapped, perceptually encoded colour for the present pass.
    @location(1) display: vec4<f32>,
}

// Accumulates one tap of the 5-tap internal cross into the running YCoCg moments.
fn accum_hdr(
    base: vec2<i32>,
    off_i: vec2<i32>,
    max_px: vec2<i32>,
    d2: f32,
    acc: ptr<function, hvec3>,
    wsum: ptr<function, hf>,
    m1: ptr<function, hvec3>,
    m2: ptr<function, hvec3>,
) {
    let ic = clamp(base + off_i, vec2<i32>(0), max_px);
    let c = compress_h(hvec3(max(textureLoad(hdr, ic, 0).rgb, vec3<f32>(0.0))));
    let q = hf(max(1.0 - d2 * (1.0 / 2.25), 0.0));
    let w = q * q;
    let y = to_ycocg_h(c);
    *acc += y * w;
    *wsum += w;
    *m1 += y;
    *m2 += y * y;
}

// Closest reversed-Z depth in the 2 x 2 internal quad around `p + jit` in one textureGather.
fn nearest_depth_quad(dp: vec2<f32>, max_px: vec2<i32>) -> vec3<f32> {
    let dg = textureGather(depth, history_samp, dp / r.sizes.zw);
    let g0 = vec2<i32>(floor(dp - 0.5));
    var d = dg.w;
    var off = vec2<i32>(0, 0);
    if (dg.z > d) { d = dg.z; off = vec2<i32>(1, 0); }
    if (dg.y > d) { d = dg.y; off = vec2<i32>(1, 1); }
    if (dg.x > d) { d = dg.x; off = vec2<i32>(0, 1); }
    let ic = clamp(g0 + off, vec2<i32>(0), max_px);
    return vec3<f32>(f32(ic.x), f32(ic.y), d);
}

fn resolve_pixel(frag: vec2<f32>) -> ResolveOut {
    let uv = frag / r.sizes.xy;
    let p = uv * r.sizes.zw;
    let jit = r.jitter_hist.xy;
    let dp = p + jit;
    let base = vec2<i32>(floor(dp));
    let max_px = vec2<i32>(r.sizes.zw) - 1;
    let o0 = vec2<f32>(base) + 0.5 - dp;
    let d0 = dot(o0, o0);

    var acc = hvec3(hf(0.0));
    var wsum = hf(0.0);
    var m1 = hvec3(hf(0.0));
    var m2 = hvec3(hf(0.0));
    accum_hdr(base, vec2<i32>(0, 0), max_px, d0, &acc, &wsum, &m1, &m2);
    accum_hdr(base, vec2<i32>(-1, 0), max_px, d0 - 2.0 * o0.x + 1.0, &acc, &wsum, &m1, &m2);
    accum_hdr(base, vec2<i32>(1, 0), max_px, d0 + 2.0 * o0.x + 1.0, &acc, &wsum, &m1, &m2);
    accum_hdr(base, vec2<i32>(0, -1), max_px, d0 - 2.0 * o0.y + 1.0, &acc, &wsum, &m1, &m2);
    accum_hdr(base, vec2<i32>(0, 1), max_px, d0 + 2.0 * o0.y + 1.0, &acc, &wsum, &m1, &m2);

    let nd = nearest_depth_quad(dp, max_px);
    let nearest = vec2<i32>(i32(nd.x), i32(nd.y));
    let nearest_d = nd.z;

    let cur_y = acc / wsum;
    let view_depth = select(r.misc.z / nearest_d, SKY_DEPTH_M, nearest_d <= 0.0);
    let stored_depth = min(view_depth, SKY_DEPTH_M);

    var result_y = cur_y;
    var weight = r.jitter_hist.z;
    if (r.jitter_hist.w > 0.5 && weight > 0.0) {
        let vel = textureLoad(velocity, nearest, 0).xy;
        let prev_uv = uv - vec2<f32>(vel.x * 0.5, -vel.y * 0.5);
        if (all(prev_uv > vec2<f32>(0.0)) && all(prev_uv < vec2<f32>(1.0))) {
            let h_depth = textureLoad(history, vec2<i32>(prev_uv * r.sizes.xy), 0).a;
            let rel = abs(h_depth - stored_depth) / max(stored_depth, 0.5);
            weight *= 1.0 - smoothstep(0.04, 0.16, rel);
            let mean = m1 * hf(0.2);
            let sigma = sqrt(max(m2 * hf(0.2) - mean * mean, hvec3(hf(0.0))));
            let lo = mean - CLAMP_GAMMA * sigma;
            let hi = mean + CLAMP_GAMMA * sigma;
            let h = clamp(to_ycocg_h(compress_h(history_bicubic(prev_uv))), lo, hi);
            result_y = mix(cur_y, h, hf(weight));
        }
    }
    let col = clamp(decompress_h(from_ycocg_h(result_y)), vec3<f32>(0.0), vec3<f32>(60000.0));
    let exposure = select(1.0, exposure_state.v.x * r.misc.w, r.misc.w > 0.0);
    let fx = select(0.0, 1.0, r.misc.w > 0.0);
    let bloom = textureSampleLevel(bloom_tex, history_samp, uv, 0.0).rgb;
    let shafts = textureSampleLevel(shafts_tex, history_samp, uv, 0.0).rgb;
    let seen = select(col, purkinje(col), r.misc.w > 0.0);
    let lit = (seen + shafts * (SHAFT_STRENGTH * fx)) * exposure + bloom * (BLOOM_STRENGTH * fx);
    return ResolveOut(vec4<f32>(col, stored_depth), vec4<f32>(agx_srgb(lit), 1.0));
}

@fragment
fn fs_resolve(@builtin(position) frag: vec4<f32>) -> ResolveOut {
    return resolve_pixel(frag.xy);
}

// ---- display transform ----

// AgX filmic tone mapper (inset matrix, log2 encoding, 6th-order sigmoid, outset matrix, punchy
// contrast) fused with sRGB encode (exact identity above the linear toe v = 0.088433).
fn agx_sigmoid(x: hvec3) -> hvec3 {
    let x2 = x * x;
    let x4 = x2 * x2;
    return hf(15.5) * x4 * x2 - hf(40.14) * x4 * x + hf(31.96) * x4
        - hf(6.868) * x2 * x + hf(0.4298) * x2 + hf(0.1191) * x - hf(0.00232);
}

fn agx_srgb(x: vec3<f32>) -> vec3<f32> {
    let inset = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104));
    let outset = mat3x3<hf>(
        hvec3(hf(1.196879), hf(-0.052897), hf(-0.052972)),
        hvec3(hf(-0.098021), hf(1.151903), hf(-0.098043)),
        hvec3(hf(-0.099030), hf(-0.098961), hf(1.151074)));
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    let lv = inset * max(x, vec3<f32>(1.0e-10));
    var v = hvec3(clamp((log2(lv) - min_ev) / (max_ev - min_ev), vec3<f32>(0.0), vec3<f32>(1.0)));
    v = agx_sigmoid(v);
    let l = luma_h(v);
    v = l + (v - l) * hf(1.12);
    let vf = clamp(vec3<f32>(outset * v), vec3<f32>(0.0), vec3<f32>(1.0));
    let is_lo = vf <= vec3<f32>(0.088433);
    let exp_v = select(vec3<f32>(0.99), vec3<f32>(2.376), is_lo);
    let mul_v = select(vec3<f32>(1.055), vec3<f32>(12.92), is_lo);
    let add_v = select(vec3<f32>(-0.055), vec3<f32>(0.0), is_lo);
    return clamp(mul_v * pow(max(vf, vec3<f32>(1.0e-7)), exp_v) + add_v, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn srgb_decode(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

// Tone-mapped, sRGB-encoded (perceptual) colour of a texel.
fn display_tap(p: vec2<i32>) -> hvec3 {
    let q = clamp(p, vec2<i32>(0), vec2<i32>(r.sizes.xy) - 1);
    return hvec3(textureLoad(resolved, q, 0).rgb);
}

// AMD FidelityFX CAS (cross) of the centre `e` and its neighbours.
fn cas(e: hvec3, b: hvec3, d: hvec3, f: hvec3, h: hvec3) -> vec3<f32> {
    let mn = min(min(min(d, e), min(f, b)), h);
    let mx = max(max(max(d, e), max(f, b)), h);
    let amp = sqrt(clamp(min(mn, hvec3(hf(1.0)) - mx) / max(mx, hvec3(hf(1.0e-4))), hvec3(hf(0.0)), hvec3(hf(1.0))));
    let peak = hf(-1.0 / mix(8.0, 5.0, r.misc.x));
    let w = amp * peak;
    return vec3<f32>(clamp((b * w + d * w + f * w + h * w + e) / (hf(1.0) + hf(4.0) * w), hvec3(hf(0.0)), hvec3(hf(1.0))));
}

@fragment
fn fs_present(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(frag.xy);
    let hi = vec2<i32>(r.sizes.xy) - 1;
    let e = hvec3(textureLoad(resolved, min(p, hi), 0).rgb);
    let b = hvec3(textureLoad(resolved, clamp(p + vec2<i32>(0, -1), vec2<i32>(0), hi), 0).rgb);
    let d = hvec3(textureLoad(resolved, clamp(p + vec2<i32>(-1, 0), vec2<i32>(0), hi), 0).rgb);
    let f = hvec3(textureLoad(resolved, clamp(p + vec2<i32>(1, 0), vec2<i32>(0), hi), 0).rgb);
    let h = hvec3(textureLoad(resolved, clamp(p + vec2<i32>(0, 1), vec2<i32>(0), hi), 0).rgb);
    var c = cas(e, b, d, f, h);
    if (r.misc.y > 0.5) {
        c = srgb_decode(c);
    }
    return vec4<f32>(c, 1.0);
}

// 1-tap copy of the fused output (already sharpened) into a target that is not storage capable.
@fragment
fn fs_blit(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    var c = vec3<f32>(display_tap(vec2<i32>(frag.xy)));
    if (r.misc.y > 0.5) {
        c = srgb_decode(c);
    }
    return vec4<f32>(c, 1.0);
}

// ---- fused compute resolve + CAS ----

const GROUP: i32 = 16;
const OUT_TILE: i32 = 14;

@group(0) @binding(10) var history_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(0) var final_out: texture_storage_2d<rgba8unorm, write>;

// Packed sRGB display colour for the 16 x 16 apron: 1024 B per workgroup.
var<workgroup> lds_disp: array<u32, 256>;

fn apron_disp(x: i32, y: i32) -> hvec3 {
    return hvec3(unpack4x8unorm(lds_disp[y * GROUP + x]).rgb);
}

@compute @workgroup_size(16, 16)
fn cs_resolve(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let out_max = vec2<i32>(r.sizes.xy) - 1;
    let origin = vec2<i32>(wg.xy) * OUT_TILE - 1;
    let s = vec2<i32>(lid.xy);
    let px = origin + s;
    let q = clamp(px, vec2<i32>(0), out_max);
    let res = resolve_pixel(vec2<f32>(q) + 0.5);
    lds_disp[s.y * GROUP + s.x] = pack4x8unorm(res.display);
    let inner = lid.x >= 1u && lid.x <= u32(OUT_TILE)
        && lid.y >= 1u && lid.y <= u32(OUT_TILE)
        && all(px <= out_max);
    if (inner) {
        textureStore(history_out, q, res.history);
    }
    workgroupBarrier();

    if (!inner) {
        return;
    }
    let c = cas(
        apron_disp(s.x, s.y),
        apron_disp(s.x, s.y - 1),
        apron_disp(s.x - 1, s.y),
        apron_disp(s.x + 1, s.y),
        apron_disp(s.x, s.y + 1));
    textureStore(final_out, q, vec4<f32>(c, 1.0));
}
