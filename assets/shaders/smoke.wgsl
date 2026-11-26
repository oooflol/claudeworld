// Smoke march (task D of M5): the sun visibility of the occupied blocks, and the volume march at
// reduced resolution (one thread per 2 x 2 internal pixels). The march reads the extinction of
// the aerosols of the atmosphere window from `dens` (see smoke_common.wgsl), skips the empty
// blocks of 4 x 4 x 4 cells with a DDA over `occ`, and integrates the occupied ones with a
// trilinear sample every `optics.z` cells. The result is the in-scattered radiance (HDR, before
// exposure) and the transmittance, composited over the lit image by smoke_composite.wgsl.
//
// In overlay modes (`sp.dims.w` > 0) `dens` holds a debug field normalised to 0..1 instead: it
// is drawn as a translucent colour ramp that the sun does not light.

@group(1) @binding(0) var gb_depth: texture_2d<f32>;
@group(1) @binding(1) var out_smoke: texture_storage_2d<rgba16float, write>;
@group(1) @binding(2) var out_depth: texture_storage_2d<r32float, write>;

@group(2) @binding(1) var<storage, read> sm_dens: array<f32>;
@group(2) @binding(2) var<storage, read_write> sm_bl: array<f32>;
@group(2) @binding(3) var<storage, read> sm_occ: array<vec2<f32>>;
// Bounding box of the occupied blocks, see smoke_grid.wgsl.
@group(2) @binding(4) var<storage, read> sm_bbox: array<u32>;
const BBOX_BIG: u32 = 1024u;

const SM_SHADOW_MAX_VOXELS: f32 = 3000.0;
const SM_SHADOW_LOD_MIN_T_VOXELS: f32 = 32.0;
const SM_SHADOW_LOD_SOLID_VOXELS: f32 = 448.0;
const SM_NO_MID: vec2<f32> = vec2<f32>(1.0e30, 1.0);
const SM_MAX_BLOCK_STEPS: u32 = 192u;
const SM_MAX_SAMPLES: u32 = 96u;
const SM_SAMPLES_PER_BLOCK: u32 = 24u;
// Beyond this transmittance loss the rest of the ray is dark anyway.
const SM_MIN_TRANSMITTANCE: f32 = 0.01;
// Henyey-Greenstein asymmetry of fresh soot aggregates (forward scattering).
const SM_HG_G: f32 = 0.45;
// Overlay: extinction (1/m) of a cell at the top of the ramp, and the radiance of its colour.
const SM_OVERLAY_SIGMA_PER_M: f32 = 0.35;
const SM_OVERLAY_RADIANCE: f32 = 1.3;
// Sample points of the sun rays of a block, in cells from its minimum corner (a tetrahedron).
const SM_SUN_POINTS: array<vec3<f32>, 4> = array<vec3<f32>, 4>(
    vec3<f32>(1.0, 1.0, 1.0),
    vec3<f32>(3.0, 3.0, 1.0),
    vec3<f32>(3.0, 1.0, 3.0),
    vec3<f32>(1.0, 3.0, 3.0),
);

fn sm_sun_free(p_vox: vec3<f32>) -> f32 {
    let sun = frame.sun_dir.xyz;
    r_thr = -1.0;
    let sh = trace(
        p_vox, sun, SM_SHADOW_MAX_VOXELS,
        vec4<f32>(frame.lod.zw, SM_SHADOW_LOD_MIN_T_VOXELS, SM_SHADOW_LOD_SOLID_VOXELS),
        SM_NO_MID);
    return select(1.0, 0.0, sh.hit || far_shadow_hit(p_vox, sun));
}

// Sun visibility of the occupied blocks of this frame's sweep phase (the blocks the sweep just
// refreshed): four rays from the block to the sun, the share that is free.
@compute @workgroup_size(64)
fn light(@builtin(global_invocation_id) gid: vec3<u32>) {
    let block = gid.x * sp.sweep.x + sp.oslot.w;
    if (block >= sp.blocks.w) {
        return;
    }
    if (!(sm_bl[block * 2u] > 0.0)) {
        return;
    }
    var vis = 0.0;
    if (frame.sun_dir.y > -0.02) {
        let nb = vec3<i32>(sp.blocks.xyz);
        let nbx = sp.blocks.x;
        let nby = sp.blocks.y;
        let b = vec3<i32>(i32(block % nbx), i32((block / nbx) % nby), i32(block / (nbx * nby)));
        let lb = (b - vec3<i32>(sp.oslot.xyz >> vec3<u32>(2u)) + nb) % nb;
        let cell_vox = sp.optics.y / VOXEL_M;
        for (var k = 0u; k < 4u; k++) {
            let cells = vec3<f32>(lb * 4) + SM_SUN_POINTS[k];
            vis += sm_sun_free(cells * cell_vox + sp.offset.xyz);
        }
        vis *= 0.25;
    }
    sm_bl[block * 2u + 1u] = vis;
}

fn sm_local_dens(c: vec3<i32>) -> f32 {
    if (any(c < vec3<i32>(0)) || any(vec3<u32>(max(c, vec3<i32>(0))) >= sp.dims.xyz)) {
        return 0.0;
    }
    return sm_dens[sm_slot_of_local(vec3<u32>(c))];
}

// Trilinear value of `dens` at a local position in cells (cell centres at +0.5).
fn sm_dens_at(p: vec3<f32>) -> f32 {
    let q = p - vec3<f32>(0.5);
    let f = floor(q);
    let w = q - f;
    let i = vec3<i32>(f);
    let x00 = mix(sm_local_dens(i), sm_local_dens(i + vec3<i32>(1, 0, 0)), w.x);
    let x10 = mix(sm_local_dens(i + vec3<i32>(0, 1, 0)), sm_local_dens(i + vec3<i32>(1, 1, 0)), w.x);
    let x01 = mix(sm_local_dens(i + vec3<i32>(0, 0, 1)), sm_local_dens(i + vec3<i32>(1, 0, 1)), w.x);
    let x11 = mix(sm_local_dens(i + vec3<i32>(0, 1, 1)), sm_local_dens(i + vec3<i32>(1, 1, 1)), w.x);
    return mix(mix(x00, x10, w.y), mix(x01, x11, w.y), w.z);
}

fn sm_ramp(t: f32) -> vec3<f32> {
    let x = clamp(t, 0.0, 1.0);
    return vec3<f32>(
        clamp(1.5 - abs(4.0 * x - 3.0), 0.0, 1.0),
        clamp(1.5 - abs(4.0 * x - 2.0), 0.0, 1.0),
        clamp(1.5 - abs(4.0 * x - 1.0), 0.0, 1.0),
    );
}

@compute @workgroup_size(8, 8, 1)
fn march(@builtin(global_invocation_id) gid: vec3<u32>) {
    let qsize = (frame.screen.xy + vec2<u32>(1u)) / vec2<u32>(2u);
    if (gid.x >= qsize.x || gid.y >= qsize.y) {
        return;
    }
    let base = vec2<i32>(gid.xy) * 2;
    let last = vec2<i32>(frame.screen.xy) - vec2<i32>(1);
    // The march ends at the nearest surface of the 2 x 2 pixels it stands for.
    var depth_m = 1.0e30;
    for (var k = 0; k < 4; k++) {
        let p = min(base + vec2<i32>(k & 1, k >> 1), last);
        let z = textureLoad(gb_depth, p, 0).x;
        if (z >= 0.0) {
            depth_m = min(depth_m, z);
        }
    }
    let store_depth = min(depth_m, 1.0e6);
    let size = vec2<f32>(frame.screen.xy);
    let ndc = vec2<f32>(
        (f32(base.x) + 1.0 + frame.jitter.x) / size.x * 2.0 - 1.0,
        1.0 - (f32(base.y) + 1.0 + frame.jitter.y) / size.y * 2.0,
    );
    let d = ray_dir(ndc);
    let cell_m = sp.optics.y;
    let to_cells = VOXEL_M / cell_m;
    let o = (frame.camera_pos.xyz - sp.offset.xyz) * to_cells;
    let t_max = depth_m / VOXEL_M * to_cells;
    let inv = safe_inv(d);
    // The march only needs the box of the occupied blocks, not the whole window.
    let box_lo = vec3<f32>(vec3<u32>(BBOX_BIG) - vec3<u32>(sm_bbox[0], sm_bbox[1], sm_bbox[2])) * 4.0;
    let box_hi = min(vec3<f32>(vec3<u32>(sm_bbox[3], sm_bbox[4], sm_bbox[5])) * 4.0, vec3<f32>(sp.dims.xyz));
    let ta = (box_lo - o) * inv;
    let tb = (box_hi - o) * inv;
    let tlo = min(ta, tb);
    let thi = max(ta, tb);
    let t0 = max(max(tlo.x, tlo.y), max(tlo.z, 0.0));
    let t1 = min(min(thi.x, thi.y), min(thi.z, t_max));
    var radiance = vec3<f32>(0.0);
    var trans = 1.0;
    if (sm_bbox[3] != 0u && t0 < t1) {
        let overlay = sp.dims.w != 0u;
        let step_cells = sp.optics.z;
        let step_m = step_cells * cell_m;
        let sun = frame.sun_dir.xyz;
        let g2 = SM_HG_G * SM_HG_G;
        let hg = (1.0 - g2) / pow(1.0 + g2 - 2.0 * SM_HG_G * dot(d, sun), 1.5);
        // A volume element scatters a quarter of the sun's radiance that a white surface facing
        // it would (the phase function is normalised to 1 for isotropic scattering).
        let sun_scatter = SUN_COLOR * (frame.sun_dir.w * 0.25 * hg);
        let sky_irr = SKY_IRRADIANCE_UP * frame.params.w * night_scale();
        let ground = GROUND_ALBEDO * (SUN_COLOR * (max(sun.y, 0.0) * frame.sun_dir.w) + sky_irr);
        let ambient = 0.5 * (sky_irr + ground);
        let omega = sp.optics.x;
        // Per-pixel and per-frame offset of the sample lattice (the temporal resolve averages it).
        let ign = fract(52.9829189 * fract(0.06711056 * f32(gid.x) + 0.00583715 * f32(gid.y))
            + 0.61803399 * f32(frame.screen.w & 255u));
        var next_s = t0 + ign * step_cells;
        let nbl = vec3<i32>(sp.blocks.xyz);
        var bc = clamp(vec3<i32>(floor((o + d * t0) * 0.25)), vec3<i32>(0), nbl - vec3<i32>(1));
        let stp = select(vec3<i32>(1), vec3<i32>(-1), d < vec3<f32>(0.0));
        let fwd = stp > vec3<i32>(0);
        var t_in = t0;
        var count = 0u;
        for (var i = 0u; i < SM_MAX_BLOCK_STEPS; i++) {
            let rb = vec3<f32>(bc + select(vec3<i32>(0), vec3<i32>(1), fwd)) * 4.0;
            let tn = (rb - o) * inv;
            let t_out = min(min3(tn), t1);
            let oc = sm_occ[sm_block_index(sm_block_of_local(vec3<u32>(bc)))];
            if (oc.x > 0.0) {
                if (next_s < t_in) {
                    next_s += ceil((t_in - next_s) / step_cells) * step_cells;
                }
                for (var k = 0u; k < SM_SAMPLES_PER_BLOCK; k++) {
                    if (next_s >= t_out || count >= SM_MAX_SAMPLES) {
                        break;
                    }
                    let p = o + d * next_s;
                    next_s += step_cells;
                    let s = sm_dens_at(p);
                    if (s <= 1.0e-5) {
                        continue;
                    }
                    count++;
                    if (overlay) {
                        let sigma = SM_OVERLAY_SIGMA_PER_M * smoothstep(0.0, 0.3, s);
                        let a = 1.0 - exp(-sigma * step_m);
                        radiance += trans * a * (sm_ramp(s) * SM_OVERLAY_RADIANCE);
                        trans *= 1.0 - a;
                    } else {
                        let a = 1.0 - exp(-s * step_m);
                        // Optical depth towards the sun through the smoke itself (three taps).
                        let tau_sun = cell_m * (
                            2.0 * sm_local_dens(vec3<i32>(floor(p + sun * 1.0)))
                            + 2.5 * sm_local_dens(vec3<i32>(floor(p + sun * 3.0)))
                            + 3.5 * sm_local_dens(vec3<i32>(floor(p + sun * 6.0))));
                        let lit = sun_scatter * (oc.y * exp(-tau_sun));
                        radiance += trans * a * omega * (lit + ambient);
                        trans *= 1.0 - a;
                    }
                    if (trans < SM_MIN_TRANSMITTANCE) {
                        break;
                    }
                }
                if (trans < SM_MIN_TRANSMITTANCE || count >= SM_MAX_SAMPLES) {
                    trans = select(trans, 0.0, trans < SM_MIN_TRANSMITTANCE);
                    break;
                }
            }
            if (t_out >= t1) {
                break;
            }
            t_in = t_out;
            let axis = argmin3(tn);
            if (axis == 0u) { bc.x += stp.x; } else if (axis == 1u) { bc.y += stp.y; } else { bc.z += stp.z; }
            if (any(bc < vec3<i32>(0)) || any(bc >= nbl)) {
                break;
            }
        }
    }
    textureStore(out_smoke, vec2<i32>(gid.xy), vec4<f32>(radiance, trans));
    textureStore(out_depth, vec2<i32>(gid.xy), vec4<f32>(store_depth, 0.0, 0.0, 0.0));
}
