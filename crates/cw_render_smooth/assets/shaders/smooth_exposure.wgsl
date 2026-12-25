// Auto exposure of the smooth renderer in two compute passes over the linear HDR scene colour:
//
//   cs_histogram  bins log2(luminance) of every 4th pixel (both axes) into 64 bins over
//                 [MIN_LOG_LUM, MAX_LOG_LUM]; black pixels are skipped, the centre of the screen
//                 weighs more than its edges
//   cs_adapt      one thread: trimmed mean of the histogram (the dimmest and brightest 5 % are
//                 dropped, so a sun disk or a black corner cannot decide), maps it to a key
//                 exposure, clamps it and eases the stored exposure towards it; clears the bins
//
// The exposure lives in a one-float storage buffer that smooth_resolve.wgsl multiplies in just
// before the tone mapper.

struct Params {
    // x, y = size of the HDR target (px), z = key of a night scene
    size: vec4<f32>,
    // x = key (mid grey), y = min exposure, z = max exposure, w = share of the scene-referred
    // exposure (the rest stays at the base exposure)
    key: vec4<f32>,
    // x = time step (s), y = adaptation speed (1/s), z = 1 to snap, w = base exposure
    adapt: vec4<f32>,
}

struct State {
    // x = adapted exposure, y = mean luminance of the last frame, zw = unused
    v: vec4<f32>,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var hdr: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> bins: array<atomic<u32>, 64>;
@group(0) @binding(3) var<storage, read_write> state: State;

const MIN_LOG_LUM: f32 = -6.0;
const MAX_LOG_LUM: f32 = 6.0;
const BINS: u32 = 64u;
const TRIM: f32 = 0.05;
// Mean scene luminance below which a scene is exposed with the night key, and above which with
// the day key (log-space blend in between): a night stays darker than mid grey, as it looks.
const NIGHT_KEY_LUM: vec2<f32> = vec2<f32>(0.008, 0.12);

var<workgroup> local_bins: array<atomic<u32>, 64>;

@compute @workgroup_size(16, 16, 1)
fn cs_histogram(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    if (li < BINS) {
        atomicStore(&local_bins[li], 0u);
    }
    workgroupBarrier();
    let px = id.xy * 4u;
    if (f32(px.x) < p.size.x && f32(px.y) < p.size.y) {
        let c = max(textureLoad(hdr, vec2<i32>(px), 0).rgb, vec3<f32>(0.0));
        let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
        if (lum > 1.0e-5) {
            let t = clamp((log2(lum) - MIN_LOG_LUM) / (MAX_LOG_LUM - MIN_LOG_LUM), 0.0, 1.0);
            let bin = min(u32(t * f32(BINS)), BINS - 1u);
            let uv = (vec2<f32>(px) + 0.5) / p.size.xy;
            let edge = smoothstep(0.25, 1.0, length(uv - 0.5) * 2.0);
            let weight = u32(round(4.0 - 3.0 * edge));
            atomicAdd(&local_bins[bin], weight);
        }
    }
    workgroupBarrier();
    if (li < BINS) {
        let n = atomicLoad(&local_bins[li]);
        if (n > 0u) {
            atomicAdd(&bins[li], n);
        }
    }
}

@compute @workgroup_size(1, 1, 1)
fn cs_adapt() {
    var counts: array<f32, 64>;
    var total = 0.0;
    for (var i = 0u; i < BINS; i++) {
        let n = f32(atomicLoad(&bins[i]));
        counts[i] = n;
        total += n;
        atomicStore(&bins[i], 0u);
    }
    var exposure = state.v.x;
    if (total > 16.0) {
        // Trimmed mean of log2 luminance: skip the first and last TRIM share of the pixels.
        let lo = total * TRIM;
        let hi = total * (1.0 - TRIM);
        var before = 0.0;
        var sum = 0.0;
        var kept = 0.0;
        for (var i = 0u; i < BINS; i++) {
            let n = counts[i];
            let take = max(min(before + n, hi) - max(before, lo), 0.0);
            let centre = MIN_LOG_LUM + (f32(i) + 0.5) / f32(BINS) * (MAX_LOG_LUM - MIN_LOG_LUM);
            sum += take * centre;
            kept += take;
            before += n;
        }
        let log_mean = sum / max(kept, 1.0);
        let mean_lum = exp2(log_mean);
        let day = smoothstep(log2(NIGHT_KEY_LUM.x), log2(NIGHT_KEY_LUM.y), log_mean);
        let scene = mix(p.size.z, p.key.x, day) / mean_lum;
        // Part scene referred, part the base exposure: dusk stays dark, night stays readable.
        let target_ev = mix(log2(p.adapt.w), log2(scene), p.key.w);
        let target_exposure = clamp(exp2(target_ev), p.key.y, p.key.z);
        if (p.adapt.z > 0.5 || state.v.x <= 0.0) {
            exposure = target_exposure;
        } else {
            // Ease in log space so brightening and darkening feel alike.
            let k = 1.0 - exp(-p.adapt.x * p.adapt.y);
            exposure = exp2(mix(log2(exposure), log2(target_exposure), k));
        }
        state.v.y = mean_lum;
    } else if (state.v.x <= 0.0) {
        exposure = p.adapt.w;
    }
    state.v.x = exposure;
}
