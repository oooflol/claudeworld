// Temporal upscaling / anti-aliasing resolve and present, as ONE fullscreen render pass over the
// OUTPUT resolution (a render pass writes Apple GPU tile memory far faster than a compute pass
// writes a storage texture at 3200x1800).
//
// The current frame is rendered at internal resolution with a Halton sub-pixel jitter. For each
// output pixel we
//   1. reconstruct the current colour from the 3x3 internal samples around it with a bell-shaped
//      weight (the jitter offset is taken into account),
//   2. reproject the pixel into the previous frame using its world position (hit distance of the
//      nearest-depth sample) and the previous camera,
//   3. reject the history on disocclusion (stored history depth disagrees) and clamp it to the
//      YCoCg mean +- gamma * sigma box of the 3x3 neighbourhood (removes ghosting),
//   4. blend, and write the result both to the new history (location 0, alpha = hit distance in
//      metres, -1 for sky) and to the swapchain (location 1; sRGB encoding is done by hardware).

// rgb = lit colour, a = hit distance in metres (-1 for sky), written by the lighting pass.
@group(1) @binding(0) var cur_color: texture_2d<f32>;
@group(1) @binding(1) var history_in: texture_2d<f32>;
@group(1) @binding(2) var history_sampler: sampler;
// Dynamic box motion (xyz: displacement of the surface point since the previous frame, in
// voxels); valid only when frame.lod_mid.z is 1, zero where no box was drawn.
@group(1) @binding(3) var box_motion: texture_2d<f32>;

const VARIANCE_GAMMA: f32 = 1.5;
const SKY_DEPTH: f32 = 1.0e6;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var out: VsOut;
    out.pos = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    return out;
}

struct FsOut {
    @location(0) history: vec4<f32>,
    @location(1) display: vec4<f32>,
}

fn rgb_to_ycocg(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        0.25 * c.x + 0.5 * c.y + 0.25 * c.z,
        0.5 * c.x - 0.5 * c.z,
        -0.25 * c.x + 0.5 * c.y - 0.25 * c.z,
    );
}

fn ycocg_to_rgb(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let osize_f = vec2<f32>(frame.out_screen.xy);
    let isize = vec2<i32>(frame.screen.xy);
    let uv = in.pos.xy / osize_f;
    // Continuous internal-pixel coordinate of this output pixel centre (jitter removed).
    let f = uv * vec2<f32>(isize) - 0.5 - frame.jitter.xy;
    let c = vec2<i32>(round(f));

    // Current colour: one hardware bilinear fetch at the jitter-corrected position (a tent
    // reconstruction filter). Neighbourhood statistics: the centre and its four neighbours.
    let isize_f = vec2<f32>(isize);
    let cur = rgb_to_ycocg(
        textureSampleLevel(cur_color, history_sampler, (f + 0.5) / isize_f, 0.0).rgb);
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    var best_depth = SKY_DEPTH;
    var best_px = clamp(c, vec2<i32>(0), isize - vec2<i32>(1));
    for (var k = 0; k < 5; k++) {
        var o = vec2<i32>(0);
        if (k == 1) { o = vec2<i32>(-1, 0); }
        if (k == 2) { o = vec2<i32>(1, 0); }
        if (k == 3) { o = vec2<i32>(0, -1); }
        if (k == 4) { o = vec2<i32>(0, 1); }
        let tp = clamp(c + o, vec2<i32>(0), isize - vec2<i32>(1));
        let texel = textureLoad(cur_color, tp, 0);
        let y = rgb_to_ycocg(texel.rgb);
        m1 += y;
        m2 += y * y;
        if (texel.a >= 0.0 && texel.a < best_depth) {
            best_depth = texel.a;
            best_px = tp;
        }
    }
    let mean = m1 / 5.0;
    let sigma = sqrt(max(m2 / 5.0 - mean * mean, vec3<f32>(0.0)));
    let box_min = mean - VARIANCE_GAMMA * sigma;
    let box_max = mean + VARIANCE_GAMMA * sigma;
    let is_sky = best_depth >= SKY_DEPTH;

    var out_y = cur;
    if (frame.jitter.z > 0.0) {
        // Reproject into the previous frame using the exact unjittered ray through this output
        // pixel (so a stationary camera maps back to `puv == uv` instead of oscillating with the
        // Halton jitter and quantized `best_px`).
        let ndc_cur = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
        let dir = ray_dir(ndc_cur);
        var rel = dir * 1.0e4;
        if (!is_sky) {
            let world = frame.camera_pos.xyz + dir * (best_depth / VOXEL_M);
            var prev_world = world;
            if (frame.lod_mid.z > 0.5) {
                prev_world -= textureLoad(box_motion, best_px, 0).xyz;
            }
            rel = prev_world - frame.prev_camera_pos.xyz;
        }
        let clip = frame.prev_view_proj * vec4<f32>(rel, 1.0);
        let ndc = clip.xy / clip.w;
        let puv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (clip.w > 0.0 && all(puv >= vec2<f32>(0.0)) && all(puv < vec2<f32>(1.0))) {
            let hist = textureSampleLevel(history_in, history_sampler, puv, 0.0);
            // Depths of the four history texels around the reprojected position (gather of
            // the alpha channel): the history is usable if one of them matches.
            let hd = textureGather(3, history_in, history_sampler, puv);
            var ok = false;
            if (is_sky) {
                ok = any(hd < vec4<f32>(0.0));
            } else {
                let expect_m = length(rel) * VOXEL_M;
                let tol = 0.04 * expect_m + 0.1;
                ok = any((abs(hd - vec4<f32>(expect_m)) < vec4<f32>(tol)) & (hd >= vec4<f32>(0.0)));
            }
            if (ok) {
                let h = clamp(rgb_to_ycocg(hist.rgb), box_min, box_max);
                out_y = mix(h, cur, 1.0 - frame.jitter.z);
            }
        }
    }
    let rgb = max(ycocg_to_rgb(out_y), vec3<f32>(0.0));
    var out: FsOut;
    out.history = vec4<f32>(rgb, select(best_depth, -1.0, is_sky));
    out.display = vec4<f32>(rgb, 1.0);
    return out;
}
