// Lighting: reads the G-buffer, shades each pixel and writes tonemapped LINEAR colour to an
// intermediate texture. The present pass copies it to the sRGB swapchain, whose hardware
// encoding performs the linear -> sRGB conversion, so everything here stays linear.

@group(1) @binding(0) var gb_depth: texture_2d<f32>;
@group(1) @binding(1) var gb_voxel: texture_2d<i32>;
@group(1) @binding(2) var gb_steps: texture_2d<u32>;
@group(1) @binding(3) var out_color: texture_storage_2d<rgba16float, write>;

const VIEW_LIT: u32 = 0u;
const VIEW_ALBEDO: u32 = 1u;
const VIEW_NORMALS: u32 = 2u;
const VIEW_AO: u32 = 3u;
const VIEW_STEPS: u32 = 4u;

const SUN_COLOR: vec3<f32> = vec3<f32>(1.0, 0.93, 0.80);
const SKY_HORIZON: vec3<f32> = vec3<f32>(0.62, 0.76, 0.93);
const SKY_ZENITH: vec3<f32> = vec3<f32>(0.10, 0.26, 0.64);
const AMBIENT_SKY: vec3<f32> = vec3<f32>(0.30, 0.43, 0.65);
const AMBIENT_GROUND: vec3<f32> = vec3<f32>(0.22, 0.19, 0.16);
const SHADOW_BIAS_VOXELS: f32 = 0.02;
const SHADOW_MAX_VOXELS: f32 = 3000.0;
const JITTER: f32 = 0.06;

fn sky_base(dir: vec3<f32>) -> vec3<f32> {
    let up = clamp(dir.y, 0.0, 1.0);
    var col = mix(SKY_HORIZON, SKY_ZENITH, pow(up, 0.5));
    col = mix(col, SKY_HORIZON * 0.45, clamp(-dir.y * 3.0, 0.0, 1.0));
    return col;
}

fn sky(dir: vec3<f32>) -> vec3<f32> {
    let sd = max(dot(dir, frame.sun_dir.xyz), 0.0);
    var col = sky_base(dir);
    col += SUN_COLOR * (pow(sd, 300.0) * 0.5 + pow(sd, 12.0) * 0.12);
    if (sd > 0.99985) {
        col = SUN_COLOR * 40.0;
    }
    return col;
}

fn aces(x: vec3<f32>) -> vec3<f32> {
    // Narkowicz fitted ACES filmic curve.
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn corner_ao(s1: bool, s2: bool, c: bool) -> f32 {
    if (s1 && s2) {
        return 0.0;
    }
    return 3.0 - f32(s1) - f32(s2) - f32(c);
}

// "Smooth lighting" ambient occlusion of one voxel face, 0 (fully occluded) .. 1. Samples the 8
// voxels around the face in the layer in front of it and interpolates the four corner values
// bilinearly by the hit position on the face.
fn face_ao(v: vec3<i32>, n: vec3<i32>, p: vec3<f32>) -> f32 {
    let rel = p - vec3<f32>(v);
    var t1 = vec3<i32>(1, 0, 0);
    var t2 = vec3<i32>(0, 1, 0);
    var uv = rel.xy;
    if (n.x != 0) {
        t1 = vec3<i32>(0, 1, 0);
        t2 = vec3<i32>(0, 0, 1);
        uv = rel.yz;
    } else if (n.y != 0) {
        t1 = vec3<i32>(0, 0, 1);
        t2 = vec3<i32>(1, 0, 0);
        uv = rel.zx;
    }
    uv = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let b = v + n;
    let sm0 = voxel_solid(b - t1);
    let sp0 = voxel_solid(b + t1);
    let s0m = voxel_solid(b - t2);
    let s0p = voxel_solid(b + t2);
    let smm = voxel_solid(b - t1 - t2);
    let spm = voxel_solid(b + t1 - t2);
    let smp = voxel_solid(b - t1 + t2);
    let spp = voxel_solid(b + t1 + t2);
    let c00 = corner_ao(sm0, s0m, smm);
    let c10 = corner_ao(sp0, s0m, spm);
    let c01 = corner_ao(sm0, s0p, smp);
    let c11 = corner_ao(sp0, s0p, spp);
    return mix(mix(c00, c10, uv.x), mix(c01, c11, uv.x), uv.y) / 3.0;
}

fn heat(t: f32) -> vec3<f32> {
    // Blue -> cyan -> green -> yellow -> red.
    let x = clamp(t, 0.0, 1.0);
    return clamp(vec3<f32>(
        1.5 - abs(4.0 * x - 3.0),
        1.5 - abs(4.0 * x - 2.0),
        1.5 - abs(4.0 * x - 1.0),
    ), vec3<f32>(0.0), vec3<f32>(1.0));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = frame.screen.xy;
    if (gid.x >= size.x || gid.y >= size.y) {
        return;
    }
    let px = vec2<i32>(gid.xy);
    let view = frame.screen.z;
    let exposure = frame.params.x;
    let ndc = vec2<f32>(
        (f32(gid.x) + 0.5) / f32(size.x) * 2.0 - 1.0,
        1.0 - (f32(gid.y) + 0.5) / f32(size.y) * 2.0,
    );
    let d = ray_dir(ndc);
    let depth_m = textureLoad(gb_depth, px, 0).x;

    if (view == VIEW_STEPS) {
        let steps = f32(textureLoad(gb_steps, px, 0).x);
        textureStore(out_color, px, vec4<f32>(heat(steps / 160.0), 1.0));
        return;
    }
    if (depth_m < 0.0) {
        var sky_col = aces(sky(d) * exposure);
        if (view != VIEW_LIT && view != VIEW_ALBEDO) {
            sky_col = vec3<f32>(0.02);
        }
        textureStore(out_color, px, vec4<f32>(sky_col, 1.0));
        return;
    }

    let g = textureLoad(gb_voxel, px, 0);
    let v = g.xyz;
    let mat = u32(g.w) & MATERIAL_MASK;
    // Coarse (LOD) hit: `v` is the brick's minimum corner and the face spans 8 voxels.
    let is_lod = (u32(g.w) & LOD_HIT_FLAG) != 0u;
    let extent = select(1.0, 8.0, is_lod);
    let ncode = u32(g.w) >> 16u;
    var n = vec3<i32>(0);
    if (ncode == 0u) { n.x = 1; } else if (ncode == 1u) { n.x = -1; }
    else if (ncode == 2u) { n.y = 1; } else if (ncode == 3u) { n.y = -1; }
    else if (ncode == 4u) { n.z = 1; } else { n.z = -1; }
    let nf = vec3<f32>(n);

    if (view == VIEW_NORMALS) {
        textureStore(out_color, px, vec4<f32>(nf * 0.5 + 0.5, 1.0));
        return;
    }

    // Hit point in voxel units, snapped onto the face plane and clamped into the face so the
    // (large-coordinate) float error of camera + d * t cannot leave the voxel.
    let t_vox = depth_m / VOXEL_M;
    let lo = vec3<f32>(v);
    var p = clamp(frame.camera_pos.xyz + d * t_vox, lo + vec3<f32>(0.001), lo + vec3<f32>(extent - 0.001));
    if (n.x != 0) { p.x = f32(v.x) + extent * f32(max(n.x, 0)); }
    else if (n.y != 0) { p.y = f32(v.y) + extent * f32(max(n.y, 0)); }
    else { p.z = f32(v.z) + extent * f32(max(n.z, 0)); }

    var ao_f = 0.85;
    if (!is_lod) {
        ao_f = face_ao(v, n, p);
    }
    if (view == VIEW_AO) {
        textureStore(out_color, px, vec4<f32>(vec3<f32>(ao_f), 1.0));
        return;
    }

    let m = materials[mat];
    let abs_voxel = v + frame.origin_brick.xyz * 8;
    let jitter = 1.0 + (hash3(abs_voxel) - 0.5) * 2.0 * JITTER;
    let albedo = m.albedo_flags.rgb * jitter;
    if (view == VIEW_ALBEDO) {
        textureStore(out_color, px, vec4<f32>(albedo, 1.0));
        return;
    }

    // Sun with a hard shadow ray started just outside the face.
    let sun = frame.sun_dir.xyz;
    let ndl = dot(nf, sun);
    var sun_light = 0.0;
    if (ndl > 0.0) {
        let sh = trace(p + nf * SHADOW_BIAS_VOXELS, sun, SHADOW_MAX_VOXELS, frame.lod.zw);
        if (!sh.hit) {
            sun_light = ndl * frame.sun_dir.w;
        }
    }
    let ao = mix(1.0 - frame.params.z, 1.0, ao_f);
    let ambient = mix(AMBIENT_GROUND, AMBIENT_SKY, 0.5 + 0.5 * nf.y) * frame.params.w * ao;
    var col = albedo * (SUN_COLOR * sun_light + ambient);

    // Water: a cheap Fresnel reflection of the sky.
    if (m.albedo_flags.w > 0.5) {
        let fres = 0.04 + 0.96 * pow(1.0 - max(dot(-d, nf), 0.0), 5.0);
        col = mix(col, sky(reflect(d, nf)), fres);
    }

    let fog = 1.0 - exp(-t_vox * frame.params.y);
    col = mix(col, sky_base(d), fog);
    textureStore(out_color, px, vec4<f32>(aces(col * exposure), 1.0));
}
