// Lighting: reads the G-buffer, shades each pixel and writes tonemapped LINEAR colour to an
// intermediate texture. The present pass copies it to the sRGB swapchain, whose hardware
// encoding performs the linear -> sRGB conversion, so everything here stays linear.

@group(1) @binding(0) var gb_depth: texture_2d<f32>;
@group(1) @binding(1) var gb_voxel: texture_2d<i32>;
@group(1) @binding(2) var gb_steps: texture_2d<u32>;
@group(1) @binding(3) var out_color: texture_storage_2d<rgba16float, write>;
@group(1) @binding(4) var shadow_tex: texture_2d<f32>;

const VIEW_LIT: u32 = 0u;
const VIEW_ALBEDO: u32 = 1u;
const VIEW_NORMALS: u32 = 2u;
const VIEW_AO: u32 = 3u;
const VIEW_STEPS: u32 = 4u;

const SUN_COLOR: vec3<f32> = vec3<f32>(1.0, 0.93, 0.80);
const SKY_HORIZON: vec3<f32> = vec3<f32>(0.62, 0.76, 0.93);
const SKY_ZENITH: vec3<f32> = vec3<f32>(0.10, 0.26, 0.64);
// Irradiance (as radiance of a white Lambertian surface) from the whole sky onto an upward
// facing surface: the cosine-weighted mean of the sky gradient above. A surface facing sideways
// sees half of it; the other half of its hemisphere sees the ground.
const SKY_IRRADIANCE_UP: vec3<f32> = vec3<f32>(0.45, 0.60, 0.85);
// Mean albedo of the terrain seen as a bounce light source below the horizon.
const GROUND_ALBEDO: vec3<f32> = vec3<f32>(0.22, 0.19, 0.15);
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

// The sky dome is displayed at this fraction of its radiance. The default exposure is raised so
// that dim terrain albedo and ambient-only faces clear the toe of the tone curve; this keeps the
// visible sky from washing out. (Ambient light uses SKY_IRRADIANCE_UP, unscaled.)
const SKY_DISPLAY_SCALE: f32 = 0.62;

fn sky_base(dir: vec3<f32>) -> vec3<f32> {
    let up = clamp(dir.y, 0.0, 1.0);
    var col = mix(SKY_HORIZON, SKY_ZENITH, pow(up, 0.5));
    col = mix(col, SKY_HORIZON * 0.45, clamp(-dir.y * 3.0, 0.0, 1.0));
    return col * SKY_DISPLAY_SCALE;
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

// Sun visibility (0 / 1) of the pixel's surface point, read from the shadow texture. With a
// half-resolution shadow texture the four nearest texels are blended with weights that require
// the same face and a similar depth; if none qualifies a shadow ray is traced here.
fn sun_visibility(px: vec2<i32>, depth_m: f32, ncode: u32, shadow_origin: vec3<f32>) -> f32 {
    let shift = frame.out_screen.z;
    if (shift == 0u) {
        return textureLoad(shadow_tex, px, 0).x;
    }
    let sdim = vec2<i32>((frame.screen.xy + vec2<u32>((1u << shift) - 1u)) >> vec2<u32>(shift));
    // Texel (i, j) was traced at pixel (2i + ox, 2j + oy); its bilinear footprint centre is at
    // pixel coordinate 2i + 0.5 + (ox, oy)-averaged = 2i + 1 in the pixel grid (cell centres).
    let q = (vec2<f32>(px) + 0.5) * 0.5 - 0.5;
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
    var n = decode_normal(ncode);
    var nf = vec3<f32>(n);
    var p = frame.camera_pos.xyz + d * t_vox;
    var shadow_bias = SHADOW_BIAS_VOXELS;
    var shadow_lift = 0.0;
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
    } else {
        p = surface_point(v, n, d, t_vox, extent);
        nf = lod_shading_normal(nf, extent);
        let sm = terrain_smooth_normal(p, n);
        if (sm.w > 0.0) {
            nf = sm.xyz;
            shadow_lift = SMOOTH_LIFT_VOXELS * sm.w;
        }
    }

    if (view == VIEW_NORMALS) {
        textureStore(out_color, px, vec4<f32>(nf * 0.5 + 0.5,depth_m));
        return;
    }

    // Beyond AO_MAX_VOXELS a voxel is under two pixels wide and its AO is just noise; use the
    // mean value of a flat surface there (saves eight brick lookups per pixel).
    var ao_f = DYN_AO;
    if (!is_lod && !is_far && !is_dyn && t_vox < AO_MAX_VOXELS) {
        ao_f = face_ao(v, n, p);
    }
    if (view == VIEW_AO) {
        textureStore(out_color, px, vec4<f32>(vec3<f32>(ao_f),depth_m));
        return;
    }

    let m = materials[mat];
    let abs_voxel = v + frame.origin_brick.xyz * 8;
    var jitter = 1.0 + (hash3(abs_voxel) - 0.5) * 2.0 * JITTER;
    if (is_dyn) {
        jitter = gb_dyn_jitter(g);
    }
    var albedo = m.albedo_flags.rgb * jitter;
    if (is_far && mat != frame.far_a.w) {
        albedo = far_albedo(p * VOXEL_M + frame.far_origin.xyz);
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
        vis = sun_visibility(px, depth_m, ncode,
            p + select(nf, vec3<f32>(n), shadow_lift > 0.0) * shadow_bias + vec3<f32>(0.0, shadow_lift, 0.0));
    }
    let sun_light = max(ndl, 0.0) * frame.sun_dir.w * vis;
    let ao = mix(1.0 - frame.params.z, 1.0, ao_f);
    // Hemisphere ambient: sky from above, a bounce off the (sunlit) ground from below.
    let sky_irr = SKY_IRRADIANCE_UP * frame.params.w;
    let sun_horizontal = SUN_COLOR * (sun.y * frame.sun_dir.w);
    let ground_bounce = GROUND_ALBEDO * (sun_horizontal + sky_irr);
    let ambient = mix(ground_bounce, sky_irr, 0.5 + 0.5 * nf.y) * ao;
    var col = albedo * (SUN_COLOR * sun_light + ambient);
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
                let wl = w_bilinear(hp.x, hp.z);
                let sl = w_level_slope(hp.x, hp.z);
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

    let fog = 1.0 - exp(-fog_t * frame.params.y);
    col = mix(col, sky_base(d), fog);
    textureStore(out_color, px, vec4<f32>(aces(col * exposure),out_depth));
}
