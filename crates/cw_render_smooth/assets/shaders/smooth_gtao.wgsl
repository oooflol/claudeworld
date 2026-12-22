// Screen-space grounding, appended to smooth_terrain.wgsl (frame uniform, aerial perspective,
// octahedral normals, IGN). Two fullscreen passes read what the opaque pass wrote:
//   fs_gtao       half resolution ground-truth ambient occlusion (Jimenez et al. 2016): two
//                 rotated slices of six steps per direction, rotated every frame so the temporal
//                 upscaler integrates the noise. Writes the visibility to an R8 target.
//   fs_composite  full resolution: depth and normal aware upsample of the half-resolution GTAO,
//                 a short screen-space contact shadow march towards the sun, then
//                 `direct * contact + ambient * gtao` followed by the aerial perspective (and the
//                 under-water fog), once for every opaque surface. Sky pixels and the debug views
//                 pass through untouched.
// The occlusion therefore darkens the ambient light only (never the direct sun) and the contact
// shadow the sun only (never the sky light).

@group(1) @binding(0) var depth_tex: texture_depth_2d;
@group(1) @binding(1) var normal_tex: texture_2d<f32>;
@group(1) @binding(2) var direct_tex: texture_2d<f32>;
@group(1) @binding(3) var ambient_tex: texture_2d<f32>;
@group(1) @binding(4) var ao_tex: texture_2d<f32>;

// Near plane of the camera: keep in sync with `NEAR_M` in renderer.rs.
const GTAO_NEAR_M: f32 = 0.1;
const GTAO_SLICES: i32 = 2;
const GTAO_STEPS: i32 = 6;
const GTAO_PI: f32 = 3.14159265;
// Pixels further than this show no occlusion at all.
const GTAO_FADE_START_M: f32 = 120.0;
const GTAO_FADE_END_M: f32 = 220.0;
const CONTACT_LENGTH_M: f32 = 0.45;
const CONTACT_STEPS: i32 = 12;
const CONTACT_FADE_START_M: f32 = 40.0;
const CONTACT_FADE_END_M: f32 = 60.0;

// View space of the camera: x right, y up, z forward (metres).
fn to_view(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(v, frame.cam_right.xyz), dot(v, frame.cam_up.xyz), dot(v, frame.cam_fwd.xyz));
}

// View space position of the surface seen at framebuffer position `px` (pixel centre) with view
// depth `z`. The target is rendered with a jittered projection, so the sample's true direction is
// the pixel's minus the jitter.
fn view_pos(px: vec2<f32>, z: f32) -> vec3<f32> {
    let size = frame.jitter.zw;
    let ndc = vec2<f32>(px.x / size.x * 2.0 - 1.0, 1.0 - px.y / size.y * 2.0) - frame.jitter.xy;
    let tan_y = frame.cam_fwd.w;
    return vec3<f32>(ndc.x * tan_y * frame.cam_right.w * z, ndc.y * tan_y * z, z);
}

// Framebuffer position of the view space point `q` (z > 0).
fn project_view(q: vec3<f32>) -> vec2<f32> {
    let size = frame.jitter.zw;
    let tan_y = frame.cam_fwd.w;
    let ndc = vec2<f32>(q.x / (q.z * tan_y * frame.cam_right.w), q.y / (q.z * tan_y)) + frame.jitter.xy;
    return vec2<f32>((ndc.x * 0.5 + 0.5) * size.x, (0.5 - ndc.y * 0.5) * size.y);
}

// View depth (m) of the opaque surface at integer pixel `ic`; 1e9 on the sky.
fn view_z_at(ic: vec2<i32>) -> f32 {
    let d = textureLoad(depth_tex, ic, 0);
    return select(1.0e9, GTAO_NEAR_M / d, d > 0.0);
}

fn gtao_radius_m(z: f32) -> f32 {
    return mix(1.5, 6.0, smoothstep(4.0, 50.0, z));
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

// Visibility (1 = open) of the half resolution pixel at `pos`, measured at its top left full
// resolution pixel.
@fragment
fn fs_gtao(@builtin(position) pos: vec4<f32>) -> @location(0) f32 {
    g_frag_xy = pos.xy;
    let size = vec2<i32>(frame.jitter.zw);
    let ic = min(vec2<i32>(pos.xy) * 2, size - 1);
    let z0 = view_z_at(ic);
    if (z0 > GTAO_FADE_END_M) {
        return 1.0;
    }
    let p = view_pos(vec2<f32>(ic) + 0.5, z0);
    let v = normalize(-p);
    let n = to_view(oct_decode(textureLoad(normal_tex, ic, 0).xy));
    let radius = gtao_radius_m(z0);
    let focal_px = frame.jitter.w * 0.5 / frame.cam_fwd.w;
    let r_px = min(radius * focal_px / z0, 96.0);
    if (r_px < 2.0) {
        return 1.0;
    }
    let n_dir = ign(pos.xy);
    let n_step = ign(pos.xy + vec2<f32>(37.0, 91.0));
    let falloff_range = 0.615 * radius;
    let falloff_mul = -1.0 / falloff_range;
    let falloff_add = radius * (1.0 - 0.615) / falloff_range + 1.0;

    var vis = 0.0;
    for (var slice = 0; slice < GTAO_SLICES; slice++) {
        let phi = (f32(slice) + n_dir) * (GTAO_PI / f32(GTAO_SLICES));
        let omega = vec2<f32>(cos(phi), -sin(phi));
        let dir3 = vec3<f32>(cos(phi), sin(phi), 0.0);
        let ortho = dir3 - dot(dir3, v) * v;
        let axis = normalize(cross(ortho, v));
        let proj_n = n - axis * dot(n, axis);
        let proj_len = max(length(proj_n), 1.0e-4);
        let cos_n = clamp(dot(proj_n, v) / proj_len, -1.0, 1.0);
        let sign_n = select(-1.0, 1.0, dot(ortho, proj_n) >= 0.0);
        let ang_n = sign_n * acos(cos_n);
        let low0 = cos(ang_n + 1.5707963);
        let low1 = cos(ang_n - 1.5707963);
        var hc0 = low0;
        var hc1 = low1;
        for (var k = 0; k < GTAO_STEPS; k++) {
            let s = (f32(k) + n_step) / f32(GTAO_STEPS);
            let off = omega * (s * s * r_px + 1.0);
            let ic0 = ic + vec2<i32>(round(off));
            let ic1 = ic - vec2<i32>(round(off));
            if (all(ic0 >= vec2<i32>(0)) && all(ic0 < size)) {
                let z = view_z_at(ic0);
                if (z < 1.0e8) {
                    let dv = view_pos(vec2<f32>(ic0) + 0.5, z) - p;
                    let dist = length(dv);
                    let w = clamp(dist * falloff_mul + falloff_add, 0.0, 1.0);
                    hc0 = max(hc0, mix(low0, dot(dv / max(dist, 1.0e-4), v), w));
                }
            }
            if (all(ic1 >= vec2<i32>(0)) && all(ic1 < size)) {
                let z = view_z_at(ic1);
                if (z < 1.0e8) {
                    let dv = view_pos(vec2<f32>(ic1) + 0.5, z) - p;
                    let dist = length(dv);
                    let w = clamp(dist * falloff_mul + falloff_add, 0.0, 1.0);
                    hc1 = max(hc1, mix(low1, dot(dv / max(dist, 1.0e-4), v), w));
                }
            }
        }
        var h0 = -acos(clamp(hc1, -1.0, 1.0));
        var h1 = acos(clamp(hc0, -1.0, 1.0));
        h0 = ang_n + clamp(h0 - ang_n, -1.5707963, 1.5707963);
        h1 = ang_n + clamp(h1 - ang_n, -1.5707963, 1.5707963);
        let sn = sin(ang_n);
        let arc0 = (cos_n + 2.0 * h0 * sn - cos(2.0 * h0 - ang_n)) * 0.25;
        let arc1 = (cos_n + 2.0 * h1 * sn - cos(2.0 * h1 - ang_n)) * 0.25;
        vis += proj_len * (arc0 + arc1);
    }
    vis = clamp(vis / f32(GTAO_SLICES), 0.0, 1.0);
    // A little extra contrast, and no occlusion in the distance where the screen-space radius is
    // only a few pixels.
    return mix(pow(vis, 1.4), 1.0, smoothstep(GTAO_FADE_START_M, GTAO_FADE_END_M, z0));
}

// Depth and normal aware bilinear upsample of the half resolution visibility to full resolution
// pixel `ic` (view depth `z`, world normal `n`).
fn upsample_ao(ic: vec2<i32>, z: f32, n: vec3<f32>) -> f32 {
    let size = vec2<i32>(frame.jitter.zw);
    let half_size = vec2<i32>(textureDimensions(ao_tex));
    let hp = (vec2<f32>(ic) + 0.5) * 0.5 - 0.5;
    let base = floor(hp);
    let f = hp - base;
    var sum = 0.0;
    var wsum = 0.0;
    for (var j = 0; j < 2; j++) {
        for (var i = 0; i < 2; i++) {
            let hc = clamp(vec2<i32>(base) + vec2<i32>(i, j), vec2<i32>(0), half_size - 1);
            let fc = min(hc * 2, size - 1);
            let zt = view_z_at(fc);
            let nt = oct_decode(textureLoad(normal_tex, fc, 0).xy);
            let bw = select(1.0 - f.x, f.x, i == 1) * select(1.0 - f.y, f.y, j == 1);
            let wz = exp(-abs(zt - z) / (0.04 * z + 0.05));
            let wn = pow(max(dot(nt, n), 0.0), 8.0);
            let w = bw * (wz * wn + 1.0e-3);
            sum += textureLoad(ao_tex, hc, 0).x * w;
            wsum += w;
        }
    }
    return sum / max(wsum, 1.0e-6);
}

// Share of the sun that reaches the surface point `p` (view space, normal `nv`) past the
// geometry in the depth buffer within the next 45 cm towards the sun.
fn contact_vis(p: vec3<f32>, nv: vec3<f32>, z: f32, px: vec2<f32>) -> f32 {
    let sun_v = to_view(frame.sun.xyz);
    if (frame.sun.y <= 0.0 || frame.sun.w <= 0.0 || dot(nv, sun_v) <= 0.02 || z >= CONTACT_FADE_END_M) {
        return 1.0;
    }
    let size = vec2<i32>(frame.jitter.zw);
    let jit = ign(px);
    let thick = mix(0.08, 0.18, clamp(z / CONTACT_FADE_END_M, 0.0, 1.0));
    let bias = 0.015 + 0.004 * z;
    // Lift the start off the surface along its normal so the plane never shadows itself.
    let start = p + nv * (0.01 + 0.003 * z);
    var occ = 0.0;
    for (var k = 0; k < CONTACT_STEPS; k++) {
        let t = (f32(k) + jit) / f32(CONTACT_STEPS);
        let q = start + sun_v * (t * CONTACT_LENGTH_M);
        if (q.z <= GTAO_NEAR_M) {
            break;
        }
        let sp = vec2<i32>(project_view(q));
        if (any(sp < vec2<i32>(0)) || any(sp >= size)) {
            break;
        }
        let diff = q.z - view_z_at(sp);
        if (diff > bias && diff < thick) {
            occ = max(occ, 1.0 - 0.5 * t);
        }
    }
    let fade = 1.0 - smoothstep(CONTACT_FADE_START_M, CONTACT_FADE_END_M, z);
    return 1.0 - 0.9 * occ * fade;
}

@fragment
fn fs_composite(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    g_frag_xy = pos.xy;
    let ic = vec2<i32>(pos.xy);
    let direct = textureLoad(direct_tex, ic, 0).rgb;
    let z = view_z_at(ic);
    if (z > 1.0e8 || frame.misc.x != 0u) {
        return finish(direct);
    }
    let ambient = textureLoad(ambient_tex, ic, 0).rgb;
    let n = oct_decode(textureLoad(normal_tex, ic, 0).xy);
    let p = view_pos(pos.xy, z);
    let rel = frame.cam_right.xyz * p.x + frame.cam_up.xyz * p.y + frame.cam_fwd.xyz * p.z;
    let ao = upsample_ao(ic, z, n);
    let contact = contact_vis(p, to_view(n), z, pos.xy);
    let col = direct * contact + ambient * ao;
    return finish(apply_underwater(apply_aerial(col, rel), rel));
}
