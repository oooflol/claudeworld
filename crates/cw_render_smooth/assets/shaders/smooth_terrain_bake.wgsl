// One-shot bake of the six tileable procedural terrain material layers (512 x 512) used by
// smooth_terrain.wgsl, plus the mip chain.
//
//   bake_layers : writes terrain_pbr (r = height, g = fine albedo modulation, b = micro cavity,
//                 a = roughness modulation) and terrain_norm (tangent-space normal from the height
//                 gradient, n * 0.5 + 0.5) of mip 0 for all layers.
//   downsample  : box-filters mip k into mip k + 1 (normals are renormalised).
//
// Layer index = the pattern of the material: 0 none (mineral micro-grain), 1 grain (fractured
// stone), 2 speckle (soil and sand), 3 banded (sedimentary bedding), 4 streak (organic fibres),
// 5 grass (turf and thatch). Every function is periodic with the texture, so the layers tile.

@group(0) @binding(0) var pbr_dst: texture_storage_2d_array<rgba8unorm, write>;
@group(0) @binding(1) var norm_dst: texture_storage_2d_array<rgba8unorm, write>;
@group(0) @binding(2) var pbr_src: texture_2d_array<f32>;
@group(0) @binding(3) var norm_src: texture_2d_array<f32>;

struct Params {
    // x = edge of the destination level (texels)
    size: vec4<u32>,
}
@group(0) @binding(4) var<uniform> params: Params;

const TAU: f32 = 6.2831853;
// Slope scale of the baked normals (height difference per texel to normal tilt).
const NORMAL_STRENGTH: f32 = 14.0;

fn hash_u(p: vec2<i32>, seed: u32) -> u32 {
    var x = bitcast<u32>(p.x) * 0x8da6b343u ^ bitcast<u32>(p.y) * 0xd8163841u ^ (seed * 0x9e3779b9u + 0x7f4a7c15u);
    x = (x ^ (x >> 16u)) * 0x7feb352du;
    x = (x ^ (x >> 15u)) * 0x846ca68bu;
    return x ^ (x >> 16u);
}

fn hash1(p: vec2<i32>, seed: u32) -> f32 {
    return f32(hash_u(p, seed)) * (1.0 / 4294967295.0);
}

fn hash2(p: vec2<i32>, seed: u32) -> vec2<f32> {
    let h = hash_u(p, seed);
    return vec2<f32>(f32(h & 0xffffu), f32(h >> 16u)) * (1.0 / 65535.0);
}

// Lattice coordinate wrapped into [0, per).
fn wrap(i: i32, per: i32) -> i32 {
    return ((i % per) + per) % per;
}

// Periodic value noise: `p` in lattice units, `per` lattice cells per tile on each axis.
fn vn(p: vec2<f32>, per: vec2<i32>, seed: u32) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let b = vec2<i32>(i);
    let x0 = wrap(b.x, per.x);
    let x1 = wrap(b.x + 1, per.x);
    let y0 = wrap(b.y, per.y);
    let y1 = wrap(b.y + 1, per.y);
    let a = hash1(vec2<i32>(x0, y0), seed);
    let bb = hash1(vec2<i32>(x1, y0), seed);
    let c = hash1(vec2<i32>(x0, y1), seed);
    let d = hash1(vec2<i32>(x1, y1), seed);
    return mix(mix(a, bb, u.x), mix(c, d, u.x), u.y);
}

// Periodic fractal noise: base frequency `freq` (cells per tile, per axis), `oct` octaves.
fn fbm(uv: vec2<f32>, freq: vec2<i32>, oct: i32, seed: u32) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var norm = 0.0;
    var fr = freq;
    for (var o = 0; o < oct; o++) {
        sum += amp * vn(uv * vec2<f32>(fr), fr, seed + u32(o) * 31u);
        norm += amp;
        amp *= 0.5;
        fr = fr * 2;
    }
    return sum / norm;
}

// Periodic Worley noise on a `per` x `per` cell grid: x = distance to the nearest feature point,
// y = to the second nearest (both in cell units), z = random id of the nearest cell.
fn worley(uv: vec2<f32>, per: vec2<i32>, seed: u32) -> vec3<f32> {
    let p = uv * vec2<f32>(per);
    let ip = vec2<i32>(floor(p));
    let fp = p - floor(p);
    var f1 = 8.0;
    var f2 = 8.0;
    var id = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let c = ip + vec2<i32>(dx, dy);
            let w = vec2<i32>(wrap(c.x, per.x), wrap(c.y, per.y));
            let pt = vec2<f32>(f32(dx), f32(dy)) + 0.15 + 0.7 * hash2(w, seed) - fp;
            let d = length(pt);
            if (d < f1) {
                f2 = f1;
                f1 = d;
                id = hash1(w, seed + 7u);
            } else if (d < f2) {
                f2 = d;
            }
        }
    }
    return vec3<f32>(f1, f2, id);
}

// Each layer returns (height, albedo modulation, cavity, roughness modulation), all in [0, 1].

// 0: subtle mineral micro-grain.
fn layer_none(uv: vec2<f32>) -> vec4<f32> {
    let h = fbm(uv, vec2<i32>(12), 5, 1u);
    let g = vn(uv * 256.0, vec2<i32>(256), 2u);
    let a = clamp(0.5 + (h - 0.5) * 0.9 + (g - 0.5) * 0.35, 0.0, 1.0);
    let cav = 1.0 - smoothstep(0.30, 0.50, h);
    return vec4<f32>(clamp(h * 0.85 + g * 0.15, 0.0, 1.0), a, 1.0 - cav * 0.6, 0.5 + (g - 0.5) * 0.7);
}

// 1: natural fractured rock and riverbed stone: Voronoi plates whose coordinates are domain
// warped (2-octave FBM) so the cells are irregular and jagged, plus multi-scale ridged fracture
// lines and smoothly varying crack darkness, with crystal speckles.
fn layer_grain(uv: vec2<f32>) -> vec4<f32> {
    let wx = fbm(uv, vec2<i32>(4), 2, 61u) - 0.5;
    let wy = fbm(uv + vec2<f32>(0.31, 0.17), vec2<i32>(4), 2, 63u) - 0.5;
    let wuv = uv + vec2<f32>(wx, wy) * 0.30;
    let w = worley(wuv, vec2<i32>(5), 11u);
    let edge = w.y - w.x;
    // Ridged fracture noise at two scales: thin jagged lines crossing the plates.
    let r1 = 1.0 - abs(2.0 * fbm(wuv, vec2<i32>(11), 3, 67u) - 1.0);
    let r2 = 1.0 - abs(2.0 * fbm(wuv, vec2<i32>(29), 2, 69u) - 1.0);
    let ridge = max(0.9 * smoothstep(0.92, 0.985, r1), 0.7 * smoothstep(0.93, 0.99, r2));
    let wide = fbm(uv, vec2<i32>(3), 3, 71u);
    let crack_w = mix(0.04, 0.11, wide);
    let crack = max(1.0 - smoothstep(0.0, crack_w, edge), ridge);
    let plate = smoothstep(0.0, 0.20, edge) * (1.0 - 0.6 * ridge);
    let tilt = hash1(vec2<i32>(i32(w.z * 997.0), 5), 3u);
    let fine = fbm(uv, vec2<i32>(40), 4, 5u);
    let h = clamp(plate * (0.50 + 0.30 * w.z + 0.15 * tilt) + (fine - 0.5) * 0.30 + (wide - 0.5) * 0.18 + 0.12, 0.0, 1.0);
    let sp = vn(uv * 192.0, vec2<i32>(192), 9u);
    let crystal = step(0.90, sp) * 0.6 - step(sp, 0.07) * 0.4;
    let a = clamp(0.30 + 0.45 * w.z + (fine - 0.5) * 0.35 + (wide - 0.5) * 0.25 + crystal - crack * (0.20 + 0.25 * wide), 0.0, 1.0);
    let cav = clamp(1.0 - crack * 0.85 - (1.0 - fine) * 0.15, 0.0, 1.0);
    let r = clamp(0.42 + crack * 0.45 + (fine - 0.5) * 0.35 - crystal * 0.5, 0.0, 1.0);
    return vec4<f32>(h, a, cav, r);
}

// 2: soil, sand, loam, gravel: clods, pebbles, dark organic cavities, fine ripples.
fn layer_speckle(uv: vec2<f32>) -> vec4<f32> {
    let clod = worley(uv, vec2<i32>(9), 21u);
    let dome = 1.0 - smoothstep(0.0, 0.75, clod.x);
    let clumps = dome * dome;
    let peb = worley(uv, vec2<i32>(26), 23u);
    let is_peb = step(0.78, peb.z);
    let pebble = is_peb * (1.0 - smoothstep(0.08, 0.30, peb.x));
    let low = fbm(uv, vec2<i32>(5), 4, 25u);
    let sand = fbm(uv, vec2<i32>(64), 3, 27u);
    let ripple = 0.5 + 0.5 * sin(TAU * (22.0 * uv.y + 2.5 * low));
    let h = clamp(0.50 * clumps + 0.18 * sand + 0.38 * pebble + 0.07 * ripple + 0.08 * low, 0.0, 1.0);
    let hollow = smoothstep(0.55, 0.9, clod.x) * smoothstep(0.55, 0.30, low + 0.2 * sand);
    let a = clamp(0.58 + (low - 0.5) * 0.5 + (sand - 0.5) * 0.35 + pebble * (peb.z - 0.5) * 0.9 - hollow * 0.45, 0.0, 1.0);
    let cav = clamp(1.0 - hollow * 0.85 - (1.0 - clumps) * 0.25, 0.0, 1.0);
    let r = clamp(0.62 + (sand - 0.5) * 0.4 - pebble * 0.35 - hollow * 0.15, 0.0, 1.0);
    return vec4<f32>(h, a, cav, r);
}

// 3: sedimentary rock: horizontal bedding planes (rows of v), eroded fissures, dark crevices.
fn layer_banded(uv: vec2<f32>) -> vec4<f32> {
    let warp = (fbm(uv, vec2<i32>(3, 2), 4, 31u) - 0.5) * 1.6;
    let bed = uv.y * 11.0 + warp;
    let idx = wrap(i32(floor(bed)), 11);
    let fr = fract(bed);
    let hard = hash1(vec2<i32>(idx, 1), 33u);
    let tone = hash1(vec2<i32>(idx, 2), 35u);
    // The harder beds stand out; the soft ones recess; thin dark seams at the bedding planes.
    let seam = (1.0 - smoothstep(0.0, 0.10, fr)) + smoothstep(0.92, 1.0, fr);
    let face = smoothstep(0.0, 0.5, fr) * (1.0 - smoothstep(0.5, 1.0, fr)) * 2.0;
    let fis = worley(uv, vec2<i32>(6, 3), 37u);
    let fissure = (1.0 - smoothstep(0.0, 0.09, fis.y - fis.x)) * smoothstep(0.35, 0.8, hard);
    let fine = fbm(uv, vec2<i32>(48, 24), 4, 39u);
    let h = clamp(0.28 + 0.38 * hard * (0.4 + 0.6 * face) + 0.2 * fine - seam * 0.22 - fissure * 0.35, 0.0, 1.0);
    let a = clamp(0.25 + 0.5 * tone + (fine - 0.5) * 0.4 - seam * 0.28 - fissure * 0.25, 0.0, 1.0);
    let cav = clamp(1.0 - seam * 0.75 - fissure * 0.9, 0.0, 1.0);
    let r = clamp(0.45 + 0.35 * (1.0 - hard) + (fine - 0.5) * 0.3 + seam * 0.15, 0.0, 1.0);
    return vec4<f32>(h, a, cav, r);
}

// 4: organic litter, peat, wood: elongated fibres and matted twigs.
fn layer_streak(uv: vec2<f32>) -> vec4<f32> {
    let f1 = fbm(uv, vec2<i32>(10, 72), 3, 41u);
    let f2 = fbm(uv + vec2<f32>(0.37, 0.11), vec2<i32>(72, 14), 3, 43u);
    let sel = smoothstep(0.35, 0.65, fbm(uv, vec2<i32>(4), 3, 45u));
    let fibre = mix(f1, f2, sel);
    // Thin twigs: ridges of the low-frequency stretched noise.
    let tw = 1.0 - smoothstep(0.0, 0.05, abs(vn(uv * vec2<f32>(6.0, 44.0), vec2<i32>(6, 44), 47u) - 0.5));
    let twig = tw * step(0.55, vn(uv * 9.0, vec2<i32>(9), 49u));
    let h = clamp(0.20 + 0.55 * fibre + 0.30 * twig, 0.0, 1.0);
    let a = clamp(0.45 + (fibre - 0.5) * 0.9 - (1.0 - fibre) * 0.15 + twig * 0.2, 0.0, 1.0);
    let cav = clamp(0.35 + fibre * 0.75, 0.0, 1.0);
    let r = clamp(0.65 + (0.5 - fibre) * 0.4, 0.0, 1.0);
    return vec4<f32>(h, a, cav, r);
}

// 5: turf and thatch under the instanced grass: dense directional blades, moss, dark root gaps.
fn layer_grass(uv: vec2<f32>) -> vec4<f32> {
    let sel = smoothstep(0.30, 0.70, fbm(uv, vec2<i32>(11), 3, 51u));
    let a1 = fbm(uv, vec2<i32>(64, 32), 3, 53u);
    let a2 = fbm(uv, vec2<i32>(32, 64), 3, 55u);
    let blades = mix(a1, a2, sel);
    let moss = fbm(uv, vec2<i32>(20), 4, 57u);
    let gaps = smoothstep(0.62, 0.30, blades * 0.7 + moss * 0.3);
    let h = clamp(0.25 + 0.55 * blades + 0.2 * moss, 0.0, 1.0);
    let a = clamp(0.5 + (blades - 0.5) * 0.45 + (moss - 0.5) * 0.4 - gaps * 0.3, 0.0, 1.0);
    let cav = clamp(1.0 - gaps * 0.8, 0.0, 1.0);
    let r = clamp(0.55 + (0.5 - blades) * 0.3 + gaps * 0.2, 0.0, 1.0);
    return vec4<f32>(h, a, cav, r);
}

fn eval_layer(layer: u32, uv: vec2<f32>) -> vec4<f32> {
    switch (layer) {
        case 1u: { return layer_grain(uv); }
        case 2u: { return layer_speckle(uv); }
        case 3u: { return layer_banded(uv); }
        case 4u: { return layer_streak(uv); }
        case 5u: { return layer_grass(uv); }
        default: { return layer_none(uv); }
    }
}

@compute @workgroup_size(8, 8, 1)
fn bake_layers(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = params.size.x;
    if (id.x >= size || id.y >= size) {
        return;
    }
    let inv = 1.0 / f32(size);
    let uv = (vec2<f32>(id.xy) + 0.5) * inv;
    let v = eval_layer(id.z, uv);
    // Heights of the four neighbours (periodic by construction) for the normal.
    let hl = eval_layer(id.z, uv - vec2<f32>(inv, 0.0)).x;
    let hr = eval_layer(id.z, uv + vec2<f32>(inv, 0.0)).x;
    let hd = eval_layer(id.z, uv - vec2<f32>(0.0, inv)).x;
    let hu = eval_layer(id.z, uv + vec2<f32>(0.0, inv)).x;
    let n = normalize(vec3<f32>(-(hr - hl) * 0.5 * NORMAL_STRENGTH, -(hu - hd) * 0.5 * NORMAL_STRENGTH, 1.0));
    textureStore(pbr_dst, vec2<i32>(id.xy), i32(id.z), v);
    textureStore(norm_dst, vec2<i32>(id.xy), i32(id.z), vec4<f32>(n * 0.5 + 0.5, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn downsample(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = params.size.x;
    if (id.x >= size || id.y >= size) {
        return;
    }
    let base = vec2<i32>(id.xy) * 2;
    let layer = i32(id.z);
    var pbr = vec4<f32>(0.0);
    var nrm = vec3<f32>(0.0);
    for (var k = 0; k < 4; k++) {
        let q = base + vec2<i32>(k & 1, k >> 1);
        pbr += textureLoad(pbr_src, q, layer, 0);
        nrm += textureLoad(norm_src, q, layer, 0).xyz * 2.0 - 1.0;
    }
    // Averaged tilts shrink with the lost detail; renormalising keeps the length unit.
    let n = normalize(vec3<f32>(nrm.xy, max(nrm.z, 1.0e-3)));
    textureStore(pbr_dst, vec2<i32>(id.xy), layer, pbr * 0.25);
    textureStore(norm_dst, vec2<i32>(id.xy), layer, vec4<f32>(n * 0.5 + 0.5, 1.0));
}
