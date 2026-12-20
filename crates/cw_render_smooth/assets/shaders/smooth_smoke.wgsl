// Smooth smoke: a transparent pass after the water. One fullscreen triangle; every pixel whose
// view ray crosses the atmosphere window marches through it and reads the simulation's GPU
// buffers directly (amounts per species and gas voxel counts), no CPU read-back. The march stops
// at the opaque depth (copy of the main depth buffer). Appended to smooth_terrain.wgsl (frame
// uniform, sky, ACES).
//
// Extinction (1/m) of a cell = sum over species of amount (umol) times its cross-section (m2 per
// umol, zero for gases) divided by the gas volume of the cell. Lit by the sun with a one-tap
// self-shadow and a Henyey-Greenstein phase, sky ambient and the warm point lights (campfires,
// furnaces) so a plume glows at its base.

struct SmokeView {
    // nx, ny, nz, mask of the gas voxel count in the first statics word.
    dims: vec4<u32>,
    // Slot origin x, y, z (toroidal addressing), 0.
    oslot: vec4<u32>,
    // Camera-relative position (m) of the minimum corner of local cell (0, 0, 0), cell size (m).
    origin_cell: vec4<f32>,
    // x: volume of a voxel (m3), y: single scattering albedo, z: extinction multiplier, w: 0.
    optics: vec4<f32>,
    // Extinction cross-section per umol of the species slots 0..4 and 4..8.
    coef: array<vec4<f32>, 2>,
}

@group(1) @binding(0) var depth_copy: texture_depth_2d;
@group(2) @binding(0) var<uniform> sk: SmokeView;
@group(2) @binding(1) var<storage, read> sk_moles: array<vec4<u32>>;
@group(2) @binding(2) var<storage, read> sk_stat: array<vec2<u32>>;

const SK_MAX_STEPS: i32 = 96;
const SK_NEAR_M: f32 = 0.1;

fn sk_cell(c: vec3<i32>) -> f32 {
    let d = vec3<i32>(sk.dims.xyz);
    if (any(c < vec3<i32>(0)) || any(c >= d)) {
        return 0.0;
    }
    var g = vec3<u32>(c) + sk.oslot.xyz;
    g = select(g, g - sk.dims.xyz, g >= sk.dims.xyz);
    let slot = (g.z * sk.dims.y + g.y) * sk.dims.x + g.x;
    let vox = sk_stat[slot].x & sk.dims.w;
    if (vox == 0u) {
        return 0.0;
    }
    let n0 = vec4<f32>(sk_moles[slot * 2u]);
    let n1 = vec4<f32>(sk_moles[slot * 2u + 1u]);
    let section_m2 = dot(n0, sk.coef[0]) + dot(n1, sk.coef[1]);
    let v = section_m2 / (f32(vox) * sk.optics.x);
    return select(0.0, min(v, 50.0), v > 0.0);
}

// Extinction (1/m) at the cell-space point `p` (cell centres at half integers), trilinear.
fn sk_density(p: vec3<f32>) -> f32 {
    let q = p - vec3<f32>(0.5);
    let i = vec3<i32>(floor(q));
    let f = q - floor(q);
    let c000 = sk_cell(i);
    let c100 = sk_cell(i + vec3<i32>(1, 0, 0));
    let c010 = sk_cell(i + vec3<i32>(0, 1, 0));
    let c110 = sk_cell(i + vec3<i32>(1, 1, 0));
    let c001 = sk_cell(i + vec3<i32>(0, 0, 1));
    let c101 = sk_cell(i + vec3<i32>(1, 0, 1));
    let c011 = sk_cell(i + vec3<i32>(0, 1, 1));
    let c111 = sk_cell(i + vec3<i32>(1, 1, 1));
    return mix(mix(mix(c000, c100, f.x), mix(c010, c110, f.x), f.y),
        mix(mix(c001, c101, f.x), mix(c011, c111, f.x), f.y), f.z);
}

struct SkyOutS {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
}

@vertex
fn vs_smoke(@builtin(vertex_index) i: u32) -> SkyOutS {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    let ndc = p * 2.0 - 1.0;
    return SkyOutS(vec4<f32>(ndc, 0.0, 1.0), ndc);
}

fn sk_hash(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(12.9898, 78.233))) * 43758.5453);
}

@fragment
fn fs_smoke(in: SkyOutS) -> @location(0) vec4<f32> {
    if (frame.misc.x != 0u) {
        discard;
    }
    let tan_y = frame.cam_fwd.w;
    let d = normalize(frame.cam_fwd.xyz
        + frame.cam_right.xyz * (in.ndc.x * tan_y * frame.cam_right.w)
        + frame.cam_up.xyz * (in.ndc.y * tan_y));
    let cell_m = sk.origin_cell.w;
    let lo = sk.origin_cell.xyz;
    let hi = lo + vec3<f32>(sk.dims.xyz) * cell_m;
    // Ray (from the camera at the origin) against the window box.
    let inv = 1.0 / select(d, vec3<f32>(1.0e-6), abs(d) < vec3<f32>(1.0e-6));
    let ta = lo * inv;
    let tb = hi * inv;
    let tmin = max(max(min(ta.x, tb.x), min(ta.y, tb.y)), max(min(ta.z, tb.z), 0.0));
    var tmax = min(min(max(ta.x, tb.x), max(ta.y, tb.y)), max(ta.z, tb.z));
    // Stop at the opaque scene.
    let od = textureLoad(depth_copy, vec2<i32>(in.pos.xy), 0);
    if (od > 0.0) {
        tmax = min(tmax, (SK_NEAR_M / od) / max(dot(d, frame.cam_fwd.xyz), 1.0e-3));
    }
    if (tmax <= tmin) {
        discard;
    }
    let steps = clamp(i32(ceil((tmax - tmin) / (0.5 * cell_m))), 1, SK_MAX_STEPS);
    let dt = (tmax - tmin) / f32(steps);
    let jitter = sk_hash(in.pos.xy);

    let sun = frame.sun.xyz;
    let sun_i = frame.sun.w;
    let sunset = (1.0 - smoothstep(0.02, 0.36, sun.y)) * smoothstep(-0.05, 0.05, sun.y);
    let sun_col = mix(LOOK_SUN_COLOR, vec3<f32>(1.0, 0.60, 0.30), sunset * 0.72);
    let sky_irr = mix(LOOK_SKY_IRR, vec3<f32>(0.50, 0.42, 0.52), sunset * 0.55) * frame.params.z * night_scale();
    let phase = 0.35 + 1.6 * hg_phase(dot(d, sun));
    let albedo = vec3<f32>(0.42, 0.41, 0.40) * sk.optics.y + vec3<f32>(0.08) * (1.0 - sk.optics.y);
    let nlights = min(frame.lights_info.x, 8u);

    var trans = 1.0;
    var acc = vec3<f32>(0.0);
    var t_first = -1.0;
    for (var i = 0; i < steps; i++) {
        let t = tmin + (f32(i) + jitter) * dt;
        let rel = d * t;
        let pc = (rel - lo) / cell_m;
        var dens = sk_density(pc) * sk.optics.z;
        if (dens <= 1.0e-4) {
            continue;
        }
        // Turbulent wisps: noise rising with the plume breaks up the smooth simulation field.
        let wp = frame.cam_pos.xyz + rel;
        let wisp = vnoise3(wp * 0.9 - vec3<f32>(0.0, frame.extra.x * 1.2, 0.0)) * 0.65
            + vnoise3(wp * 2.3 + vec3<f32>(4.0, -frame.extra.x * 2.0, 1.0)) * 0.35;
        dens *= clamp(0.25 + 1.5 * wisp, 0.0, 1.6);
        if (t_first < 0.0) {
            t_first = t;
        }
        let ext = dens * dt;
        let step_t = exp(-ext);
        // Sun with a one-tap self-shadow towards it (cells, nearest tap through the trilinear).
        var sun_vis = 0.0;
        if (sun.y > -0.02) {
            let ds = sk_density(pc + sun * (3.0 / cell_m)) * sk.optics.z;
            sun_vis = exp(-ds * 3.0 * 1.5);
        }
        var light = sun_col * (sun_i * sun_vis * phase * 0.5) + sky_irr * (0.65 + 0.35 * d.y);
        // Warm glow of nearby fires.
        for (var li = 0u; li < nlights; li++) {
            let pr = frame.lights[2u * li];
            let ci = frame.lights[2u * li + 1u];
            let dist = length(pr.xyz - rel);
            if (dist < pr.w) {
                let fall = clamp(1.0 - dist / pr.w, 0.0, 1.0);
                light += ci.rgb * (fall * fall / (1.0 + 0.5 * dist * dist)) * 1.6;
            }
        }
        let scatter = albedo * light;
        // Energy-conserving integration over the step.
        acc += trans * scatter * (1.0 - step_t);
        trans *= step_t;
        if (trans < 0.02) {
            break;
        }
    }
    if (t_first < 0.0) {
        discard;
    }
    let alpha = 1.0 - trans;
    // Aerial perspective, as for the terrain.
    let fog = 1.0 - exp(-t_first * frame.params.y * 1.25);
    let fog_col = sky_base(d) * vec3<f32>(0.93, 0.98, 1.08);
    let lit = mix(acc, fog_col * alpha, fog);
    return vec4<f32>(finish(lit).rgb, alpha);
}
