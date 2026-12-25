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
    let sun_col = sun_color();
    let sky_irr = sky_irr_up();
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
    // Aerial perspective, as for the terrain (the plume is premultiplied by its alpha).
    let ap = aerial(d * t_first);
    let lit = acc * ap.a + ap.rgb * alpha;
    return vec4<f32>(finish(lit).rgb, alpha);
}

// ---- Smoke and steam of machines (plumes.rs) ----
// A cone that widens as it rises and leans with the wind, filled with drifting puffs. The box
// around it is drawn (its far sides) and the ray marched between the box and the opaque scene.

struct Plume {
    // Camera-relative foot (m), radius there (m).
    base: vec4<f32>,
    // Lean at the top (x, z) (m), height (m), extinction in the middle at the foot (1/m).
    shape: vec4<f32>,
    // Albedo, rise speed (m/s), seed, 0.
    look: vec4<f32>,
}

@group(2) @binding(3) var<uniform> pl: array<Plume, 16>;

const PL_STEPS: i32 = 28;
// The radius grows by this share of the height; the box also holds the soft edge and the sway.
const PL_SPREAD: f32 = 0.17;
const PL_BOX: f32 = 0.3;

struct PlumeVs {
    @builtin(position) pos: vec4<f32>,
    @location(0) rel: vec3<f32>,
    @location(1) @interpolate(flat) id: u32,
}

fn pl_lo(p: Plume) -> vec3<f32> {
    let wide = 1.3 * p.base.w + PL_BOX * p.shape.z;
    let lean = min(vec2<f32>(0.0), p.shape.xy);
    return p.base.xyz + vec3<f32>(lean.x - wide, 0.0, lean.y - wide);
}

fn pl_hi(p: Plume) -> vec3<f32> {
    let wide = 1.3 * p.base.w + PL_BOX * p.shape.z;
    let lean = max(vec2<f32>(0.0), p.shape.xy);
    return p.base.xyz + vec3<f32>(lean.x + wide, p.shape.z, lean.y + wide);
}

@vertex
fn vs_plume(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> PlumeVs {
    // Two triangles per face, counter-clockwise from outside.
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0));
    let face = i / 6u;
    let q = quad[i % 6u];
    let axis = face / 2u;
    var c = vec3<f32>(0.0);
    if (face % 2u == 0u) {
        c = vec3<f32>(1.0, q.x, q.y);
    } else {
        c = vec3<f32>(0.0, q.y, q.x);
    }
    // Cyclic, so the winding stays.
    if (axis == 1u) {
        c = c.zxy;
    } else if (axis == 2u) {
        c = c.yzx;
    }
    let rel = mix(pl_lo(pl[k]), pl_hi(pl[k]), c);
    return PlumeVs(frame.view_proj * vec4<f32>(rel, 1.0), rel, k);
}

// Extinction (1/m) of plume `p` at the camera-relative point `rel`.
fn pl_density(p: Plume, rel: vec3<f32>) -> f32 {
    let h = (rel.y - p.base.y) / p.shape.z;
    if (h <= 0.0 || h >= 1.0) {
        return 0.0;
    }
    let time = frame.extra.x;
    let up = rel.y - p.base.y - time * p.look.y;
    // The column snakes a little more the higher it is.
    let sway = vec2<f32>(sin(up * 1.9 + p.look.z), cos(up * 1.6 + 1.7 * p.look.z)) * 0.07 * h * p.shape.z;
    let mid = p.base.xz + p.shape.xy * pow(h, 1.5) + sway;
    let r = p.base.w + PL_SPREAD * p.shape.z * h;
    let q = length(rel.xz - mid) / r;
    if (q >= 1.3) {
        return 0.0;
    }
    // Puffs: noise in the frame that rises with the gas, coarser where the plume is wide. The
    // folds near the middle drift faster than the edge, which curls them.
    let curl = up + 0.35 * r * q * q;
    let at = vec3<f32>(rel.x - mid.x, curl, rel.z - mid.y) + vec3<f32>(p.look.z);
    let coarse = mix(vnoise3(at * 4.2), vnoise3(at * 1.9 + 7.0), smoothstep(0.1, 0.7, h));
    let puff = coarse * 0.58 + vnoise3(at * 8.7) * 0.28 + vnoise3(at * 19.0) * 0.14;
    let body = smoothstep(0.42, 0.78, puff + 0.42 * (1.0 - q * q) - 0.1 - 0.12 * h);
    let thin = p.base.w / r;
    return p.shape.w * body * exp(-1.1 * q * q) * pow(thin, 0.8) * (1.0 - h) * smoothstep(0.0, 0.03, h);
}

@fragment
fn fs_plume(in: PlumeVs) -> @location(0) vec4<f32> {
    if (frame.misc.x != 0u) {
        discard;
    }
    let p = pl[in.id];
    let d = normalize(in.rel);
    let lo = pl_lo(p);
    let hi = pl_hi(p);
    let inv = 1.0 / select(d, vec3<f32>(1.0e-6), abs(d) < vec3<f32>(1.0e-6));
    let ta = lo * inv;
    let tb = hi * inv;
    let tmin = max(max(min(ta.x, tb.x), min(ta.y, tb.y)), max(min(ta.z, tb.z), 0.0));
    var tmax = min(min(max(ta.x, tb.x), max(ta.y, tb.y)), max(ta.z, tb.z));
    let od = textureLoad(depth_copy, vec2<i32>(in.pos.xy), 0);
    if (od > 0.0) {
        tmax = min(tmax, (SK_NEAR_M / od) / max(dot(d, frame.cam_fwd.xyz), 1.0e-3));
    }
    if (tmax <= tmin) {
        discard;
    }
    let dt = (tmax - tmin) / f32(PL_STEPS);
    let jitter = sk_hash(in.pos.xy + vec2<f32>(frame.taa_info.x % 61.0, 0.0));
    let sun = frame.sun.xyz;
    let phase = 0.35 + 1.6 * hg_phase(dot(d, sun));
    let sun_light = sun_color() * (frame.sun.w * phase * 0.5);
    let sky = sky_irr_up() * (0.65 + 0.35 * d.y);
    let nlights = min(frame.lights_info.x, 8u);
    var trans = 1.0;
    var acc = vec3<f32>(0.0);
    for (var i = 0; i < PL_STEPS; i++) {
        let rel = d * (tmin + (f32(i) + jitter) * dt);
        let dens = pl_density(p, rel);
        if (dens <= 1.0e-3) {
            continue;
        }
        var light = sky;
        if (sun.y > -0.02) {
            light += sun_light * exp(-0.5 * pl_density(p, rel + sun * 0.35));
        }
        for (var li = 0u; li < nlights; li++) {
            let pr = frame.lights[2u * li];
            let dist = length(pr.xyz - rel);
            if (dist < pr.w) {
                let fall = 1.0 - dist / pr.w;
                light += frame.lights[2u * li + 1u].rgb * (fall * fall / (1.0 + 2.0 * dist * dist)) * 0.5;
            }
        }
        let step_t = exp(-dens * dt);
        acc += trans * p.look.x * light * (1.0 - step_t);
        trans *= step_t;
        if (trans < 0.02) {
            break;
        }
    }
    let alpha = 1.0 - trans;
    if (alpha < 1.0e-3) {
        discard;
    }
    let ap = aerial(d * tmin);
    return vec4<f32>(finish(acc * ap.a + ap.rgb * alpha).rgb, alpha);
}
