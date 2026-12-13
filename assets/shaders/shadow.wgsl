// Sun visibility pass. One thread per shadow texel; the shadow texture is either as large as the
// internal image or (frame.out_screen.z = 1) half its size in each dimension, in which case each
// texel traces for ONE of its four pixels, rotating every frame (TAA integrates the rest).
//
//   out_shadow: x = 1 lit / 0 shadowed, y = depth of the traced pixel (m, -1 sky),
//               z = its normal code. The lighting pass upsamples with depth/normal weights.

@group(1) @binding(0) var gb_depth: texture_2d<f32>;
@group(1) @binding(1) var gb_voxel: texture_2d<i32>;
@group(1) @binding(2) var out_shadow: texture_storage_2d<rgba16float, write>;

const SHADOW_BIAS_VOXELS: f32 = 0.02;
const FAR_SHADOW_BIAS_VOXELS: f32 = 4.0;
const DYN_SHADOW_BIAS_VOXELS: f32 = 0.05;
const SHADOW_MAX_VOXELS: f32 = 3000.0;
// Shadow rays stay at full detail for their first 3.2 m.
const SHADOW_LOD_MIN_T_VOXELS: f32 = 32.0;
// A coarse brick blocks shadow rays only if it is at least 7/8 solid: a half-full brick turned
// into a full cube would cast false shadows over the surface next to it.
const SHADOW_LOD_SOLID_VOXELS: f32 = 448.0;

// Shadow rays have no mid LOD and dither per brick.
const NO_MID: vec2<f32> = vec2<f32>(1.0e30, 1.0);

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let shift = frame.out_screen.z;
    let ssize = (frame.screen.xy + vec2<u32>((1u << shift) - 1u)) >> vec2<u32>(shift);
    if (gid.x >= ssize.x || gid.y >= ssize.y) {
        return;
    }
    var px = vec2<i32>(gid.xy) << vec2<u32>(shift);
    if (shift > 0u && frame.jitter.z > 0.0) {
        let k = frame.screen.w & 3u;
        px += vec2<i32>(i32(k & 1u), i32(k >> 1u));
    }
    px = min(px, vec2<i32>(frame.screen.xy) - vec2<i32>(1));
    let out_px = vec2<i32>(gid.xy);

    let depth_m = textureLoad(gb_depth, px, 0).x;
    if (depth_m < 0.0) {
        textureStore(out_shadow, out_px, vec4<f32>(1.0, -1.0, 0.0, 0.0));
        return;
    }
    let g = textureLoad(gb_voxel, px, 0);
    let ncode = (u32(g.w) >> 16u) & 0xFFu;
    let sun = frame.sun_dir.xyz;
    var vis = 0.0;
    r_thr = -1.0;
    let d = pixel_ray(px);
    if (gb_is_far(g.w)) {
        // Height field hit: smooth normal, no voxel to snap to; start the ray clear of the
        // surface so it does not hit the same height field.
        let nf = gb_far_normal(g);
        if (dot(nf, sun) > 0.0) {
            let p = frame.camera_pos.xyz + d * (depth_m / VOXEL_M);
            let po = p + nf * FAR_SHADOW_BIAS_VOXELS;
            let sh = trace(po, sun, SHADOW_MAX_VOXELS, vec4<f32>(frame.lod.zw, SHADOW_LOD_MIN_T_VOXELS, SHADOW_LOD_SOLID_VOXELS), NO_MID);
            vis = select(1.0, 0.0, sh.hit || far_shadow_hit(po, sun));
        }
    } else if (gb_is_dyn(g.w)) {
        // Dynamic box: continuous normal; terrain shadows it (boxes do not cast shadows).
        let nf = gb_dyn_normal(g);
        if (dot(nf, sun) > 0.0) {
            let p = frame.camera_pos.xyz + d * (depth_m / VOXEL_M);
            let po = p + nf * DYN_SHADOW_BIAS_VOXELS;
            let sh = trace(po, sun, SHADOW_MAX_VOXELS, vec4<f32>(frame.lod.zw, SHADOW_LOD_MIN_T_VOXELS, SHADOW_LOD_SOLID_VOXELS), NO_MID);
            vis = select(1.0, 0.0, sh.hit || far_shadow_hit(po, sun));
        }
    } else {
        let n = decode_normal(ncode);
        let extent = gb_extent(g.w);
        if (((u32(g.w) >> 28u) & 3u) > 0u) {
            // 1 cm micro-voxel hit: face normal, the ray starts where it leaves the voxel.
            let pm = clamp(frame.camera_pos.xyz + d * (depth_m / VOXEL_M), vec3<f32>(g.xyz) + vec3<f32>(0.001), vec3<f32>(g.xyz) + vec3<f32>(0.999));
            if (dot(vec3<f32>(n), sun) > 0.0) {
                let po = micro_shadow_origin(pm, g.xyz, sun);
                let sh = trace(po, sun, SHADOW_MAX_VOXELS, vec4<f32>(frame.lod.zw, SHADOW_LOD_MIN_T_VOXELS, SHADOW_LOD_SOLID_VOXELS), NO_MID);
                vis = select(1.0, 0.0, sh.hit || far_shadow_hit(po, sun));
            }
            textureStore(out_shadow, out_px, vec4<f32>(vis, depth_m, f32(ncode), 0.0));
            return;
        }
        let p = surface_point(g.xyz, n, d, depth_m / VOXEL_M, extent);
        let sm = terrain_smooth_normal(p, n);
        var nf = lod_shading_normal(vec3<f32>(n), extent);
        if (sm.w > 0.0) {
            nf = sm.xyz;
        }
        if (dot(nf, sun) > 0.0) {
            // Smoothed faces start the ray above the voxel micro-relief (see lighting.wgsl).
            let po = p + vec3<f32>(n) * SHADOW_BIAS_VOXELS + vec3<f32>(0.0, SMOOTH_LIFT_VOXELS * sm.w, 0.0);
            let sh = trace(po, sun, SHADOW_MAX_VOXELS, vec4<f32>(frame.lod.zw, SHADOW_LOD_MIN_T_VOXELS, SHADOW_LOD_SOLID_VOXELS), NO_MID);
            vis = select(1.0, 0.0, sh.hit || far_shadow_hit(po, sun));
        }
    }
    textureStore(out_shadow, out_px, vec4<f32>(vis, depth_m, f32(ncode), 0.0));
}
