// Water shading for the lighting pass (concatenated after lighting.wgsl, so it can use the sky
// and sun constants there): Beer-Lambert absorption over the path through the water, in-scattered
// body colour, Fresnel sky reflection, sun glints, flow ripples and foam, and the march through
// liquid voxels to the bed for water that is still voxels (caves, outside the hydro window).
//
// Units: absorption coefficients in 1/m of path length; positions as in lighting.wgsl (voxels,
// window space) unless a name says metres.

// Absorption of liquid water in 1/m for red, green and blue (pure water 0.35 / 0.05 / 0.01 at
// 650 / 550 / 450 nm, Pope and Fry 1997; raised towards the blue for dissolved organic matter and
// silt of natural rivers, Kirk 1994).
const W_ABSORB: vec3<f32> = vec3<f32>(0.48, 0.22, 0.18);
// Reflectance of the water body (light scattered back out of the volume) per colour channel.
const W_BODY: vec3<f32> = vec3<f32>(0.012, 0.048, 0.056);
// Reflectance of water at normal incidence ((n - 1)^2 / (n + 1)^2 for n = 1.33).
const W_F0: f32 = 0.02;
const W_FOAM_ALBEDO: vec3<f32> = vec3<f32>(0.85, 0.87, 0.90);
// Foam of fast flow fades in between these Froude numbers; shallow fast flow is capped so that a
// flood over a rough bed does not turn the whole river white.
const W_FOAM_FROUDE0: f32 = 0.8;
const W_FOAM_FROUDE1: f32 = 1.5;
const W_FOAM_SHALLOW_MAX: f32 = 0.6;
// Suspended silt (see `water_turbidity`): extra absorption (1/m) and body reflectance of fully
// turbid water. Flood water of loamy catchments carries 0.5 to 5 g/l and looks tan to brown
// (Kirk 1994; silt absorbs blue most).
const W_SILT_ABSORB: vec3<f32> = vec3<f32>(0.60, 1.00, 1.80);
const W_SILT_BODY: vec3<f32> = vec3<f32>(0.11, 0.080, 0.045);
// Mean albedo of a river or lake bed seen through far water (no voxels there).
const W_BED_ALBEDO: vec3<f32> = vec3<f32>(0.12, 0.10, 0.07);
// Longest path (m) followed through water; deeper water is opaque for all practical purposes.
const W_MAX_PATH_M: f32 = 8.0;
// Ripples fade out between these distances (m).
const W_RIPPLE_NEAR_M: f32 = 30.0;
const W_RIPPLE_FAR_M: f32 = 220.0;
// The fine ripple octave fades out by this distance (m).
const W_RIPPLE_DETAIL_M: f32 = 60.0;
// Drift of the ripples of still water (m/s).
const W_WIND_DRIFT: vec2<f32> = vec2<f32>(0.10, 0.06);

struct WaterLook {
    n: vec3<f32>,
    foam: f32,
}

// Shading normal and foam amount of a water surface point. `pw`: world (x, z) in metres, `vel`:
// flow velocity (m/s), `h`: water depth (m, a large value for deep still water), `dist_m`: distance
// from the camera.
fn water_surface(n_geo: vec3<f32>, pw: vec2<f32>, vel: vec2<f32>, h: f32, dist_m: f32) -> WaterLook {
    let t = wp.geom.z;
    let rain = wp.geom.w;
    let speed = length(vel);
    let fade = 1.0 - smoothstep(W_RIPPLE_NEAR_M, W_RIPPLE_FAR_M, dist_m);
    let drift = vel + W_WIND_DRIFT * (1.0 - smoothstep(0.0, 0.5, speed));
    let amp = 0.012 + 0.04 * clamp(speed / 3.0, 0.0, 1.0) + 0.03 * rain;
    var slope = vec2<f32>(0.0);
    if (fade > 0.0) {
        slope = w_ripple_slope(pw, drift, t, 2.5) * amp;
        if (dist_m < W_RIPPLE_DETAIL_M) {
            slope += w_ripple_slope(pw + vec2<f32>(5.3, 1.9), drift * 1.3, t, 7.0)
                * (amp * 0.35 * (1.0 - dist_m / W_RIPPLE_DETAIL_M));
        }
    }
    var out: WaterLook;
    out.n = normalize(n_geo + vec3<f32>(-slope.x, 0.0, -slope.y) * fade);
    out.foam = 0.0;
    // Foam: fast flow, shallow fast flow (breaking over the bed) and the thin wet edge.
    // Breaking needs a Froude number near 1 (a flood at 3 to 5 m/s in 2 m of water is
    // sub-critical and stays smooth); the speed gate keeps slow shallow trickles clear.
    let froude = speed / sqrt(9.81 * max(h, 0.05));
    let a_flow = smoothstep(W_FOAM_FROUDE0, W_FOAM_FROUDE1, froude) * smoothstep(1.5, 3.0, speed);
    let a_shallow = smoothstep(0.30, 0.05, h) * smoothstep(1.5, 3.5, speed) * W_FOAM_SHALLOW_MAX;
    // The wet rim of a body of water. Rain films (a millimetre or two over all the ground) are
    // thinner than the rim band and get none, else the whole terrain is speckled white in rain.
    let a_edge = smoothstep(0.02, 0.008, h) * smoothstep(0.003, 0.006, h) * 0.25;
    let amount = clamp(max(max(a_flow, a_shallow), a_edge), 0.0, 1.0);
    if (amount > 0.01) {
        let thr = mix(0.72, 0.38, amount);
        out.foam = amount * smoothstep(thr, thr + 0.12, w_foam_pattern(pw, drift, t));
    }
    return out;
}

// Turbidity 0..1 of hydro grid water from its speed. The renderer has no suspended sediment
// concentration (the sediment channels stay inside cw_sim_hydro), so this uses the fact that the
// carrying capacity of a flow grows steeply with speed (Meyer-Peter and Muller: ~ u^3): water
// slower than 1 m/s is clear, a flood above 3 m/s is fully turbid.
fn water_turbidity(speed: f32) -> f32 {
    return smoothstep(1.0, 3.0, speed);
}

// Final colour of a water pixel. `bottom_lit`: the lit colour of what lies under the surface
// (before absorption), `path_m`: length of the view path through the water, `vis`: sun
// visibility of the surface, `turb`: turbidity 0..1.
fn water_compose(d: vec3<f32>, n: vec3<f32>, path_m: f32, bottom_lit: vec3<f32>, vis: f32, foam: f32, turb: f32) -> vec3<f32> {
    let sun = frame.sun_dir.xyz;
    let sunset = (1.0 - smoothstep(0.02, 0.36, sun.y)) * smoothstep(-0.05, 0.05, sun.y);
    let sun_c = mix(SUN_COLOR, vec3<f32>(1.0, 0.62, 0.30), sunset * 0.70);
    let trans = exp(-(W_ABSORB + W_SILT_ABSORB * turb) * min(path_m, W_MAX_PATH_M));
    let sky_irr = SKY_IRRADIANCE_UP * frame.params.w * night_scale();
    let down_light = sun_c * (max(sun.y, 0.0) * frame.sun_dir.w * vis) + sky_irr;
    // Subtle sunlit caustics shimmer on shallow clear beds (modulated by the surface ripple normal).
    let shallow = (1.0 - smoothstep(0.3, 2.5, path_m)) * (1.0 - turb) * vis;
    let caustic = 1.0 + shallow * clamp((length(n.xz) * 14.0 - 0.15) * 0.45, 0.0, 0.35);
    var col = bottom_lit * caustic * trans + mix(W_BODY, W_SILT_BODY, turb) * down_light * (vec3<f32>(1.0) - trans);
    let cosv = clamp(dot(-d, n), 0.0, 1.0);
    let fres = W_F0 + (1.0 - W_F0) * pow(1.0 - cosv, 5.0);
    var r = reflect(d, n);
    r.y = max(r.y, 0.02);
    r = normalize(r);
    let sd = max(dot(r, sun), 0.0);
    let refl = sky_base(r)
        + sun_c * vis * (pow(sd, 800.0) * 8.0 + pow(sd, 80.0) * 0.5 + pow(sd, 12.0) * 0.12);
    col = mix(col, refl, fres);
    if (foam > 0.0) {
        let foam_lit = W_FOAM_ALBEDO * (sun_c * (max(dot(n, sun), 0.0) * frame.sun_dir.w * vis) + sky_irr);
        col = mix(col, foam_lit, foam * 0.9);
    }
    return col;
}

struct Bottom {
    found: bool,
    // Distance from the start in voxels (to the bed, or to where the water ends or the cap).
    t: f32,
    voxel: vec3<i32>,
    normal: vec3<i32>,
    material: u32,
}

// Marches from `o` (voxels, inside liquid) along the unit ray `d` through liquid voxels to the
// first solid non-liquid voxel. Uniform liquid bricks are crossed in one step.
fn liquid_bottom(o: vec3<f32>, d: vec3<f32>) -> Bottom {
    var res = Bottom(false, W_MAX_PATH_M / VOXEL_M, vec3<i32>(0), vec3<i32>(0, 1, 0), 0u);
    let inv = safe_inv(d);
    let stp = select(vec3<i32>(1), vec3<i32>(-1), d < vec3<f32>(0.0));
    let fwd = stp > vec3<i32>(0);
    var t = 0.003;
    var axis = 1u;
    var v = vec3<i32>(floor(o + d * t));
    for (var i = 0u; i < 192u; i++) {
        if (t >= res.t) {
            break;
        }
        let ent = grid_entry(v >> vec3<u32>(3u));
        var whole_brick = false;
        if ((ent & SOLID_FLAG) != 0u) {
            let m = ent & MATERIAL_MASK;
            if (materials[m].albedo_flags.w < 0.5) {
                res.found = true;
                res.material = m;
                res.voxel = v;
                res.normal = -axis_unit(axis) * step_vec(stp, axis);
                res.t = t;
                return res;
            }
            whole_brick = true;
        } else if (ent == 0u) {
            res.t = t;
            return res;
        } else {
            let base = (ent - 1u) * SLOT_WORDS;
            let local = v & vec3<i32>(7);
            if (!voxel_bit(base, local)) {
                res.t = t;
                return res;
            }
            let m = voxel_material_at(base, local);
            if (materials[m].albedo_flags.w < 0.5) {
                res.found = true;
                res.material = m;
                res.voxel = v;
                res.normal = -axis_unit(axis) * step_vec(stp, axis);
                res.t = t;
                return res;
            }
        }
        var lo = v;
        var size = 1;
        if (whole_brick) {
            lo = (v >> vec3<u32>(3u)) * 8;
            size = 8;
        }
        let tn = (vec3<f32>(lo + select(vec3<i32>(0), vec3<i32>(size), fwd)) - o) * inv;
        axis = argmin3(tn);
        t = max(t, min3(tn));
        var nv = clamp(vec3<i32>(floor(o + d * t)), lo, lo + vec3<i32>(size - 1));
        let out_c = select(-1, size, fwd[axis]);
        if (axis == 0u) { nv.x = lo.x + out_c; } else if (axis == 1u) { nv.y = lo.y + out_c; } else { nv.z = lo.z + out_c; }
        v = nv;
    }
    return res;
}
