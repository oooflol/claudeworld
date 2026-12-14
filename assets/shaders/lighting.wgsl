// Lighting: reads the G-buffer, shades each pixel and writes tonemapped LINEAR colour to an
// intermediate texture. The present pass copies it to the sRGB swapchain, whose hardware
// encoding performs the linear -> sRGB conversion, so everything here stays linear.

@group(1) @binding(0) var gb_depth: texture_2d<f32>;
@group(1) @binding(1) var gb_voxel: texture_2d<i32>;
@group(1) @binding(2) var gb_steps: texture_2d<u32>;
@group(1) @binding(3) var out_color: texture_storage_2d<rgba16float, write>;
struct PointLight {
    pos_radius: vec4<f32>,
    color_intensity: vec4<f32>,
}

struct LightBlock {
    count: vec4<u32>,
    lights: array<PointLight, 64>,
}

@group(1) @binding(4) var shadow_tex: texture_2d<f32>;
@group(1) @binding(5) var<uniform> point_lights: LightBlock;

const VIEW_LIT: u32 = 0u;
const VIEW_ALBEDO: u32 = 1u;
const VIEW_NORMALS: u32 = 2u;
const VIEW_AO: u32 = 3u;
const VIEW_STEPS: u32 = 4u;

const SHADOW_BIAS_VOXELS: f32 = 0.02;
const FAR_SHADOW_BIAS_VOXELS: f32 = 4.0;
// Dynamic boxes can sit in the air at arbitrary orientations; a slightly larger bias keeps the
// shadow ray clear of terrain voxels the box touches.
const DYN_SHADOW_BIAS_VOXELS: f32 = 0.05;
// Ambient occlusion of a dynamic box (no voxel face to sample): the mean value of a flat face.
const DYN_AO: f32 = 0.85;
const SHADOW_MAX_VOXELS: f32 = 3000.0;
const SHADOW_LOD_MIN_T_VOXELS: f32 = 32.0;
const SHADOW_LOD_SOLID_VOXELS: f32 = 448.0;
const JITTER: f32 = 0.06;
const AO_MAX_VOXELS: f32 = 300.0;

// ---- Look prototype (frame.chunk_dims.w: 0 baseline, 1 option A, 2 option B) ----
const LOOK_SUN_COLOR: vec3<f32> = vec3<f32>(1.0, 0.93, 0.82);
const LOOK_SKY_IRR: vec3<f32> = vec3<f32>(0.38, 0.58, 0.92);
const LOOK_GROUND_ALBEDO: vec3<f32> = vec3<f32>(0.32, 0.23, 0.14);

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

// Smooth low-frequency colour variation (6 m and 18 m wavelengths): +-8 % value, slight warm/cool shift.
fn macro_variation(wp_m: vec3<f32>) -> vec3<f32> {
    let n1 = vnoise3(wp_m / 6.0);
    let n2 = vnoise3(wp_m / 18.0 + vec3<f32>(17.3, 5.1, 9.7));
    let m = (n1 * 0.55 + n2 * 0.45 - 0.5) * 2.0;
    let h = (n2 - 0.5) * 2.0;
    return (1.0 + 0.08 * clamp(m * 1.6, -1.0, 1.0)) * vec3<f32>(1.0 + 0.035 * h, 1.0, 1.0 - 0.035 * h);
}

// Option B: crisp 4 x 4 micro-texels (2.5 cm) per voxel face. Returns a multiplicative albedo
// factor. Pattern, contrast and roughness come from the material's `detail` data
// (x: pattern, y: contrast).
fn micro_texels(abs_voxel: vec3<i32>, rel: vec3<f32>, n: vec3<i32>, mat: u32, detail: vec4<f32>, t_m: f32) -> f32 {
    let pattern = u32(detail.x + 0.5);
    let fade = 1.0 - smoothstep(8.0, 22.0, t_m);
    if (fade <= 0.0 || pattern == 0u) {
        return 1.0;
    }
    var uv = rel.xy;
    var axis = 2;
    if (n.x != 0) {
        uv = rel.yz;
        axis = 0;
    } else if (n.y != 0) {
        uv = rel.zx;
        axis = 1;
    }
    uv = clamp(uv, vec2<f32>(0.0), vec2<f32>(0.9999));
    var cell = vec2<i32>(floor(uv * 4.0));
    if (pattern == 4u) {
        // Streaks: elongated along the cell's first axis.
        cell.x = cell.x / 2;
    }
    let key = vec3<i32>(abs_voxel.x * 4 + cell.x, abs_voxel.y * 4 + cell.y, abs_voxel.z * 4 + axis * 1031);
    let h1 = hash3(key);
    let h2 = hash3(key + vec3<i32>(7919, 104729, 1299709));
    let k = detail.y / 0.12;
    var v = 0.0;
    if (pattern == 2u || pattern == 4u) {
        // Soft: speckles with occasional dark specks.
        v = (h1 - 0.5) * 0.20;
        if (h2 > 0.93) {
            v -= 0.10;
        }
    } else {
        // Hard: two-tone grain and bright flecks.
        v = (h2 - 0.5) * 0.08;
        if (h1 < 0.16) {
            v += 0.15;
        } else if (h1 > 0.86) {
            v -= 0.14;
        }
    }
    v *= k;
    // Discrete horizontal strata on vertical faces.
    if (pattern == 3u && n.y == 0) {
        let band = floor(rel.y * 4.0);
        v += (hash3(vec3<i32>(abs_voxel.y * 4 + i32(band), 5, i32(mat))) - 0.5) * 0.14 * k;
    }
    // Micro-bevel between neighbouring cells at close range.
    let f = fract(uv * 4.0);
    let lit = step(f.x, 0.14) + step(f.y, 0.14);
    let dark = step(0.86, f.x) + step(0.86, f.y);
    v += (lit - dark) * 0.035 * k * (1.0 - smoothstep(5.0, 10.0, t_m));
    return 1.0 + v * fade;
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

// A burning voxel (palette fill code BURNING_FILL_CODE, from the voxel `state` bit of the fire)
// glows: an orange to yellow emission that flickers in time and along the height of the flame.
// The radiance is HDR (the exposure and tone curve of the pass apply), strong enough to stand
// out against the sunlit day and to read at night.
const FIRE_RADIANCE: f32 = 1.2;
// The unlit part of a burning voxel is charred: its lit colour is scaled by this.
const FIRE_CHAR: f32 = 0.15;

fn fire_emission(voxel: vec3<i32>, time_s: f32) -> vec3<f32> {
    let h = hash3(voxel);
    let h2 = hash3(voxel + vec3<i32>(17, 5, 29));
    // Phases travel upwards (the flame licks up) and differ from voxel to voxel.
    let rise = 0.7 * f32(voxel.y);
    let f1 = 0.5 + 0.5 * sin(time_s * (9.0 + 6.0 * h) - rise + 6.2831 * h2);
    let f2 = 0.5 + 0.5 * sin(time_s * (23.0 + 11.0 * h2) - 1.3 * rise + 40.0 * h);
    let flicker = 0.55 + 0.30 * f1 + 0.15 * f2;
    let heat = clamp(0.25 + 0.7 * f1 * f2 + 0.2 * (h - 0.5), 0.0, 1.0);
    let colour = mix(vec3<f32>(1.0, 0.16, 0.02), vec3<f32>(1.0, 0.50, 0.10), heat);
    return colour * (FIRE_RADIANCE * flicker);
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

// Brick-level occupancy (0..1) and dominant surface albedo at window-relative brick `b`.
// Liquid bricks do not occlude skylight.
fn brick_occ_albedo(b: vec3<i32>) -> vec4<f32> {
    let ge = grid_entry(b);
    if (ge == 0u) {
        return vec4<f32>(0.0);
    }
    if ((ge & SOLID_FLAG) != 0u) {
        let mat = ge & MATERIAL_MASK;
        let m = materials[mat];
        if (m.albedo_flags.w > 0.5) {
            return vec4<f32>(0.0);
        }
        return vec4<f32>(m.albedo_flags.rgb, 1.0);
    }
    let desc = pool[(ge - 1u) * SLOT_WORDS + DESC_OFFSET];
    if ((desc & DESC_LIQUID_FLAG) != 0u) {
        return vec4<f32>(0.0);
    }
    let occ = f32(desc & DESC_SOLID_MASK) * (1.0 / 512.0);
    let mat = (desc >> DESC_SURFACE_SHIFT) & MATERIAL_MASK;
    return vec4<f32>(materials[mat].albedo_flags.rgb, occ);
}

// Coarse brick-level sky visibility (w: 0..1) and local bounce colour (xyz) from 5 brick probes
// (3 overhead steps up to ~7 m for caves/overhangs/canopies + 2 tilted hemisphere probes for
// side occlusion and coloured bounce). Deterministic and noise-free; neighbouring pixels share
// bricks in L2.
fn coarse_sky_gi(p_vox: vec3<f32>, nf: vec3<f32>) -> vec4<f32> {
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(nf.y) > 0.9);
    let t1 = normalize(cross(up, nf));
    let d0 = normalize(vec3<f32>(0.0, 1.0, 0.0) + nf * 0.25);
    let d1 = normalize(nf * 0.65 + vec3<f32>(0.0, 0.35, 0.0) + t1 * 0.65);
    let d2 = normalize(nf * 0.65 + vec3<f32>(0.0, 0.35, 0.0) - t1 * 0.65);

    let origin_b = (p_vox + nf * 4.8) * 0.125;
    var bounce = vec3<f32>(0.0);

    // Overhead cone (weight 0.5): 3 exponential steps catch caves, overhangs, and high canopies.
    var tr0 = 1.0;
    let s0 = brick_occ_albedo(vec3<i32>(floor(origin_b + d0 * 1.2)));
    let h0 = min(s0.w * 0.90, 1.0);
    bounce += s0.rgb * (h0 * 0.22);
    tr0 *= (1.0 - h0);
    let s1 = brick_occ_albedo(vec3<i32>(floor(origin_b + d0 * 3.2)));
    let h1 = min(s1.w * 0.75, 1.0);
    bounce += s1.rgb * (tr0 * h1 * 0.16);
    tr0 *= (1.0 - h1);
    let s2 = brick_occ_albedo(vec3<i32>(floor(origin_b + d0 * 8.5)));
    tr0 *= (1.0 - min(s2.w * 0.60, 0.90));

    // Two opposing tilted hemisphere probes (weight 0.25 each): side occlusion & bounce.
    let a1 = brick_occ_albedo(vec3<i32>(floor(origin_b + d1 * 2.0)));
    let a2 = brick_occ_albedo(vec3<i32>(floor(origin_b + d2 * 2.0)));
    let tr1 = 1.0 - min(a1.w * 0.80, 1.0);
    let tr2 = 1.0 - min(a2.w * 0.80, 1.0);
    bounce += (a1.rgb * a1.w + a2.rgb * a2.w) * 0.14;

    let sky_v = tr0 * 0.50 + (tr1 + tr2) * 0.25;
    return vec4<f32>(bounce * 0.5, sky_v);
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

// Sun visibility (0 / 1) of the pixel's surface point, read from the shadow texture. With a
// half-resolution shadow texture the four nearest texels are blended with weights that require
// the same face and a similar depth; if none qualifies a shadow ray is traced here.
fn sun_visibility(px: vec2<i32>, depth_m: f32, ncode: u32, shadow_origin: vec3<f32>) -> f32 {
    let shift = frame.out_screen.z;
    if (shift == 0u) {
        return textureLoad(shadow_tex, px, 0).x;
    }
    let sdim = vec2<i32>((frame.screen.xy + vec2<u32>((1u << shift) - 1u)) >> vec2<u32>(shift));
    // Texel (i, j) was traced at pixel (2i + ox, 2j + oy), so pixel `px` sits at
    // (px - (ox, oy)) * 0.5 in half-res texel coordinates.
    let k = select(0u, frame.screen.w & 3u, frame.jitter.z > 0.0);
    let off = vec2<f32>(f32(k & 1u), f32(k >> 1u));
    let q = (vec2<f32>(px) - off) * 0.5;
    let base = vec2<i32>(floor(q));
    let fr = q - vec2<f32>(base);
    let tol = 0.03 * depth_m + 0.05;
    var acc = 0.0;
    var wsum = 0.0;
    for (var k = 0; k < 4; k++) {
        let o = vec2<i32>(k & 1, k >> 1);
        let tc = clamp(base + o, vec2<i32>(0), sdim - vec2<i32>(1));
        let s = textureLoad(shadow_tex, tc, 0);
        let wb = select(1.0 - fr.x, fr.x, o.x == 1) * select(1.0 - fr.y, fr.y, o.y == 1);
        if (u32(s.z) == ncode && abs(s.y - depth_m) < tol) {
            acc += wb * s.x;
            wsum += wb;
        }
    }
    if (wsum > 0.05) {
        return acc / wsum;
    }
    r_thr = -1.0;
    let sh = trace(shadow_origin, frame.sun_dir.xyz, SHADOW_MAX_VOXELS,
        vec4<f32>(frame.lod.zw, SHADOW_LOD_MIN_T_VOXELS, SHADOW_LOD_SOLID_VOXELS),
        vec2<f32>(1.0e30, 1.0));
    return select(1.0, 0.0, sh.hit || far_shadow_hit(shadow_origin, frame.sun_dir.xyz));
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
    let d = pixel_ray(px);
    let depth_m = textureLoad(gb_depth, px, 0).x;

    if (view == VIEW_STEPS) {
        let steps = f32(textureLoad(gb_steps, px, 0).x);
        textureStore(out_color, px, vec4<f32>(heat(steps / 160.0),depth_m));
        return;
    }
    if (depth_m < 0.0) {
        var sky_col = aces(sky(d) * exposure);
        if (view != VIEW_LIT && view != VIEW_ALBEDO) {
            sky_col = vec3<f32>(0.02);
        }
        textureStore(out_color, px, vec4<f32>(sky_col,depth_m));
        return;
    }

    let g = textureLoad(gb_voxel, px, 0);
    let is_far = gb_is_far(g.w);
    let is_dyn = gb_is_dyn(g.w);
    let t_vox = depth_m / VOXEL_M;
    var v = g.xyz;
    let mat = u32(g.w) & MATERIAL_MASK;
    // Coarse (LOD) hit: `v` is the brick's minimum corner and the face spans 8 voxels.
    let extent = gb_extent(g.w);
    let is_lod = extent > 1.5;
    let ncode = (u32(g.w) >> 16u) & 0xFFu;
    let micro_code = (u32(g.w) >> 28u) & 3u;
    var n = decode_normal(ncode);
    var nf = vec3<f32>(n);
    var p = frame.camera_pos.xyz + d * t_vox;
    var shadow_bias = SHADOW_BIAS_VOXELS;
    var shadow_lift = 0.0;
    var smooth_w = 0.0;
    let look = frame.chunk_dims.w;
    if (is_far) {
        // Plan height field hit: smooth normal, the hit voxel is just the cell the point is in.
        nf = gb_far_normal(g);
        n = vec3<i32>(0, 1, 0);
        v = vec3<i32>(floor(p));
        shadow_bias = FAR_SHADOW_BIAS_VOXELS;
    } else if (is_dyn) {
        // Dynamic box: continuous normal from the G-buffer, exact hit point from the ray.
        nf = gb_dyn_normal(g);
        v = vec3<i32>(0);
        shadow_bias = DYN_SHADOW_BIAS_VOXELS;
    } else if (micro_code > 0u) {
        // 1 cm micro-voxel hit: the point lies inside the voxel, the face normal is the exact one.
        p = clamp(p, vec3<f32>(v) + vec3<f32>(0.001), vec3<f32>(v) + vec3<f32>(0.999));
    } else {
        p = surface_point(v, n, d, t_vox, extent);
        nf = lod_shading_normal(nf, extent);
        let sm = terrain_smooth_normal(p, n);
        if (sm.w > 0.0) {
            nf = sm.xyz;
            shadow_lift = SMOOTH_LIFT_VOXELS * sm.w;
            smooth_w = sm.w;
        }
    }

    if (view == VIEW_NORMALS) {
        textureStore(out_color, px, vec4<f32>(nf * 0.5 + 0.5,depth_m));
        return;
    }

    // Beyond AO_MAX_VOXELS a voxel is under two pixels wide and its AO is just noise; use the
    // mean value of a flat surface there (saves eight brick lookups per pixel).
    var ao_f = DYN_AO;
    if (!is_lod && !is_far && !is_dyn && micro_code == 0u && t_vox < AO_MAX_VOXELS) {
        ao_f = face_ao(v, n, p);
        if (look >= 1u) {
            // Gentle terrain steps: lift the AO floor so slopes do not show zebra contours.
            ao_f = mix(ao_f, 0.35 + 0.65 * ao_f, smooth_w);
        }
    }
    let m = materials[mat];
    let micro_shape = u32(m.detail.w + 0.5);
    var micro_cell = vec3<i32>(0);
    var micro_rel_y = 0.0;
    if (micro_code > 0u) {
        // Soft ambient on 1 cm geometry; grass darkens towards the roots for depth.
        micro_rel_y = clamp(p.y - f32(v.y), 0.0, 1.0);
        micro_cell = clamp(vec3<i32>(floor((p - vec3<f32>(v) - nf * 0.01) * 8.0)), vec3<i32>(0), vec3<i32>(7));
        ao_f = 0.85;
        if (micro_shape == MICRO_GRASS) {
            ao_f *= mix(0.6, 1.0, micro_rel_y);
        }
    } else if (micro_shape == MICRO_GRASS || micro_shape == MICRO_FLOWER || micro_shape == MICRO_FROND) {
        // Beyond micro-voxel range, herbaceous cover renders as a solid block; apply the mean
        // blade/gap ambient darkening so it doesn't pop brighter at the mid-LOD transition.
        ao_f *= 0.80;
    }
    var sky_vis = 1.0;
    var gi_bounce = vec3<f32>(0.0);
    if (look >= 1u && !is_far && depth_m < 95.0) {
        let gi = coarse_sky_gi(p, nf);
        let fade = 1.0 - smoothstep(65.0, 95.0, depth_m);
        sky_vis = mix(1.0, mix(0.10, 1.0, gi.w), fade);
        gi_bounce = gi.rgb * fade;
    }
    if (view == VIEW_AO) {
        textureStore(out_color, px, vec4<f32>(vec3<f32>(ao_f * sky_vis),depth_m));
        return;
    }

    let abs_voxel = v + frame.origin_brick.xyz * 8;
    var jitter = 1.0 + (hash3(abs_voxel) - 0.5) * 2.0 * JITTER;
    if (is_dyn) {
        jitter = gb_dyn_jitter(g);
    }
    var albedo = m.albedo_flags.rgb * jitter;
    if (look >= 1u && !is_dyn) {
        let wp_m = (p + vec3<f32>(frame.origin_brick.xyz * 8)) * VOXEL_M;
        albedo = m.albedo_flags.rgb * macro_variation(wp_m);
        if (micro_code > 0u) {
            albedo = micro_albedo(micro_shape, micro_code, albedo, abs_voxel, micro_cell, micro_rel_y);
        } else if (look >= 2u && !is_far && !is_lod && m.albedo_flags.w < 0.5) {
            albedo *= micro_texels(abs_voxel, p - vec3<f32>(v), n, mat, m.detail, depth_m);
        }
    }
    if (is_far && mat != frame.far_a.w) {
        albedo = far_albedo(p * VOXEL_M + frame.far_origin.xyz);
    } else if (is_lod && !is_dyn && frame.far_a.x > 0u && nf.y > 0.5 && m.albedo_flags.w < 0.5
        && micro_shape != MICRO_LEAVES && micro_shape != MICRO_NEEDLES) {
        // Softly blend coarse 0.8 m terrain bricks toward the smooth B-spline far albedo so
        // patchy grass/soil doesn't checkerboard before the far-terrain handoff.
        let blend = 0.50 * smoothstep(64.0, 120.0, depth_m);
        if (blend > 0.001) {
            albedo = mix(albedo, far_albedo(p * VOXEL_M + frame.far_origin.xyz), blend);
        }
    }
    if (view == VIEW_ALBEDO) {
        textureStore(out_color, px, vec4<f32>(albedo,depth_m));
        return;
    }

    // Sun: hard shadow from the shadow pass (or a ray of our own where the half-resolution
    // texels do not match this pixel's surface).
    let sun = frame.sun_dir.xyz;
    let ndl = dot(nf, sun);
    var vis = 0.0;
    if (ndl > 0.0) {
        var s_origin = p + select(nf, vec3<f32>(n), shadow_lift > 0.0) * shadow_bias + vec3<f32>(0.0, shadow_lift, 0.0);
        if (micro_code > 0u) {
            s_origin = micro_shadow_origin(p, v, sun);
        }
        vis = sun_visibility(px, depth_m, ncode, s_origin);
    }
    let sun_light = max(ndl, 0.0) * frame.sun_dir.w * vis;
    let ao = mix(1.0 - frame.params.z, 1.0, ao_f);
    // Hemisphere ambient: sky from above, a bounce off the (sunlit) ground from below.
    var sky_irr = SKY_IRRADIANCE_UP * frame.params.w * night_scale();
    var sun_col = SUN_COLOR;
    var gnd_alb = GROUND_ALBEDO;
    let sunset = (1.0 - smoothstep(0.02, 0.36, sun.y)) * smoothstep(-0.05, 0.05, sun.y);
    if (look >= 1u) {
        sky_irr = mix(LOOK_SKY_IRR, vec3<f32>(0.50, 0.42, 0.52), sunset * 0.55) * frame.params.w * night_scale();
        sun_col = mix(LOOK_SUN_COLOR, vec3<f32>(1.0, 0.60, 0.30), sunset * 0.72);
        gnd_alb = LOOK_GROUND_ALBEDO;
    }
    let sun_horizontal = sun_col * (sun.y * frame.sun_dir.w);
    let ground_bounce = gnd_alb * (sun_horizontal + sky_irr);
    let local_bounce = gi_bounce * (sun_horizontal * 0.65 + sky_irr * 0.35);
    let ambient = (mix(ground_bounce, sky_irr, 0.5 + 0.5 * nf.y) * sky_vis + local_bounce) * ao;
    var col = albedo * (sun_col * sun_light + ambient);
    let is_foliage = micro_shape == MICRO_LEAVES || micro_shape == MICRO_GRASS
        || micro_shape == MICRO_FLOWER || micro_shape == MICRO_NEEDLES
        || micro_shape == MICRO_FROND;
    if (look >= 1u && !is_dyn && frame.sun_dir.w > 0.0 && is_foliage) {
        // Subsurface scattering / backlit translucency through thin foliage and grass blades.
        let back = pow(max(dot(d, sun), 0.0), 4.0) * 0.55 + 0.14 * max(-ndl, 0.0);
        let sss_tint = albedo * vec3<f32>(1.25, 1.35, 0.65);
        let sss_vis = mix(0.30 * sky_vis, 1.0, vis);
        col += sss_tint * sun_col * (frame.sun_dir.w * back * sss_vis);
    }
    if (!is_far && point_lights.count.x > 0u) {
        let time_s = wp.geom.z;
        let lcount = min(point_lights.count.x, 64u);
        for (var li = 0u; li < lcount; li++) {
            let pl = point_lights.lights[li];
            let to_l = pl.pos_radius.xyz - p;
            let dist_v = length(to_l);
            if (dist_v < pl.pos_radius.w) {
                let ldir = to_l / max(dist_v, 1.0e-3);
                let dist_m = dist_v * VOXEL_M;
                let falloff = clamp(1.0 - dist_v / pl.pos_radius.w, 0.0, 1.0);
                let att = (falloff * falloff) / (1.0 + 0.35 * dist_m * dist_m);
                let flk = 1.0 + pl.color_intensity.w * 0.14
                    * sin(time_s * 11.0 + f32(li) * 3.7)
                    * sin(time_s * 19.3 + f32(li) * 1.9);
                let nd = dot(nf, ldir);
                let diff = select(max(nd, 0.0), max((nd + 0.35) / 1.35, 0.0), is_foliage);
                col += albedo * pl.color_intensity.rgb * (att * diff * flk);
            }
        }
    }
    if (look >= 1u && !is_dyn) {
        // GGX specular + Fresnel rim; roughness from the material data.
        let rough = m.detail.z;
        let a2 = pow(rough, 4.0);
        let vdir = -d;
        let hv = normalize(sun + vdir);
        let ndh = max(dot(nf, hv), 0.0);
        let ndv = max(dot(nf, vdir), 1.0e-3);
        let dd = ndh * ndh * (a2 - 1.0) + 1.0;
        let D = a2 / (3.14159 * dd * dd);
        let fres_h = 0.04 + 0.96 * pow(1.0 - max(dot(hv, vdir), 0.0), 5.0);
        let spec = min(D * fres_h * 0.25, 4.0) * max(ndl, 0.0) * frame.sun_dir.w * vis;
        let rim = pow(1.0 - ndv, 5.0) * 0.30 * (1.0 - rough * 0.5);
        col += sun_col * spec + sky_irr * rim * ao * max(nf.y * 0.5 + 0.5, 0.0);
    }
    var out_depth = depth_m;
    var fog_t = t_vox;

    if (view == VIEW_LIT) {
        let is_liquid = !is_dyn && m.albedo_flags.w > 0.5;
        if (is_liquid && !is_far) {
            // Voxel water: a smooth plane at the fill level of the hit voxel, the bed found by
            // marching through the liquid voxels below.
            let code = (u32(g.w) >> 24u) & 15u;
            let fill = select((f32(code) * 16.0 + 8.0) / 256.0, 1.0, code == 0u);
            var t_s = t_vox;
            // A standing surface is level. The side face of a water voxel that stands higher than
            // its neighbour (the voxel staircase of a sloping or flushed flood surface) would be
            // lit as a vertical mirror at grazing incidence, i.e. white.
            var n_s = vec3<f32>(0.0, 1.0, 0.0);
            if (d.y < -1.0e-4) {
                let y_pl = f32(v.y) + fill * extent;
                let t_pl = (y_pl - frame.camera_pos.y) / d.y;
                let pp = frame.camera_pos.xyz + d * t_pl;
                let inside = all(vec2<i32>(floor(pp.xz)) >= v.xz)
                    && all(vec2<i32>(floor(pp.xz)) < v.xz + vec2<i32>(i32(extent)));
                if (t_pl >= t_vox - 0.002 && inside) {
                    t_s = t_pl;
                }
            }
            let p_s = frame.camera_pos.xyz + d * t_s;
            let pw = p_s.xz * VOXEL_M + frame.far_origin.xz;
            let look = water_surface(n_s, pw, vec2<f32>(0.0), 100.0, t_s * VOXEL_M);
            let b = liquid_bottom(p_s, d);
            let path_m = b.t * VOXEL_M;
            var bed = vec3<f32>(0.0);
            if (b.found) {
                let p_b = p_s + d * b.t;
                // The stepped bed shows through shallow water as concentric bands: smooth it.
                let nb = terrain_smooth_normal(p_b, b.normal).xyz;
                let ndl_b = max(dot(nb, sun), 0.0);
                let t_sun = exp(-W_ABSORB * ((p_b.y - p_s.y) * VOXEL_M / max(sun.y, 0.25)));
                let alb_b = materials[b.material].albedo_flags.rgb
                    * (1.0 + (hash3(b.voxel + frame.origin_brick.xyz * 8) - 0.5) * 2.0 * JITTER);
                let amb_b = mix(ground_bounce, sky_irr, 0.5 + 0.5 * nb.y) * mix(1.0 - frame.params.z, 1.0, 0.8);
                bed = alb_b * (SUN_COLOR * (ndl_b * frame.sun_dir.w * vis) * t_sun + amb_b);
            }
            col = water_compose(d, look.n, path_m, bed, vis, look.foam, 0.0);
            fog_t = t_s;
        } else if (is_liquid) {
            // Far (plan) water: flat, no voxels below; the bed is a mean colour at the plan depth.
            let pw = p.xz * VOXEL_M + frame.far_origin.xz;
            let hw = far_hw(pw.x, pw.y);
            let depth_w = max(hw.y - hw.x, 0.05);
            let path_m = min(depth_w / max(-d.y, 0.1), W_MAX_PATH_M);
            let look = water_surface(vec3<f32>(0.0, 1.0, 0.0), pw, vec2<f32>(0.0), 100.0, t_vox * VOXEL_M);
            let t_sun = exp(-W_ABSORB * (depth_w / max(sun.y, 0.25)));
            let bed = W_BED_ALBEDO * (SUN_COLOR * (max(sun.y, 0.0) * frame.sun_dir.w * vis) * t_sun + sky_irr);
            col = water_compose(d, look.n, path_m, bed, vis, look.foam, 0.0);
        } else if (wp.info.w == 1u) {
            // Hydro grid water between the camera and the opaque surface.
            let o_h = wp.cam.xyz;
            let submerged = w_blocks[w_cam_offset()] > 0.5;
            var ts = -1.0;
            if (!submerged) {
                ts = w_march(o_h, d, depth_m);
            }
            if (ts >= 0.0) {
                let hp = o_h + d * ts;
                let pa = w_patch_at(hp.x, hp.z);
                let wl = w_quad_eval(pa.q, pa.f);
                let sl = w_quad_slope(pa.q, pa.f);
                let vel = w_velocity(hp.x, hp.z, wl.y);
                let pw = vec2<f32>(hp.x + wp.origin.x, hp.z + wp.origin.z);
                let look = water_surface(normalize(vec3<f32>(-sl.x, 1.0, -sl.y)), pw, vel, wl.y, ts);
                let t_sun = exp(-W_ABSORB * (wl.y / max(sun.y, 0.25)));
                let bed = albedo * (SUN_COLOR * sun_light * t_sun + ambient);
                col = water_compose(d, look.n, depth_m - ts, bed, vis, look.foam, water_turbidity(length(vel)));
                out_depth = ts;
                fog_t = ts / VOXEL_M;
            }
        }
    }

    if (view == VIEW_LIT && !is_dyn && !is_far && m.albedo_flags.w < 0.5
        && ((u32(g.w) >> 24u) & 15u) == BURNING_FILL_CODE) {
        col = col * FIRE_CHAR + fire_emission(abs_voxel, wp.geom.z);
    }

    var fog = 1.0 - exp(-fog_t * frame.params.y);
    var fog_col = sky_base(d);
    if (look >= 1u) {
        // Aerial perspective: gentle height-attenuated optical depth (valleys hold slightly more
        // mist than high ridges) plus sun-aligned Mie forward scattering.
        let cam_y_m = (frame.camera_pos.y + f32(frame.origin_brick.y * 8)) * VOXEL_M;
        let hit_y_m = cam_y_m + d.y * fog_t * VOXEL_M;
        let avg_y_m = 0.5 * (cam_y_m + hit_y_m);
        let height_density = mix(0.65, 1.35, exp(-max(avg_y_m, 0.0) * 0.0045));
        fog = 1.0 - exp(-fog_t * frame.params.y * 1.25 * height_density);
        let sd = max(dot(d, sun), 0.0);
        let mie_fog = pow(sd, 6.0) * (0.20 + 0.45 * sunset) * night_scale();
        fog_col = fog_col * vec3<f32>(0.93, 0.98, 1.08) + sun_col * (mie_fog * 0.65);
    }
    col = mix(col, fog_col, fog);
    textureStore(out_color, px, vec4<f32>(aces(col * exposure),out_depth));
}
