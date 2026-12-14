// Render-only micro-voxels for plants. A plant voxel (material detail.w = shape) is an 8 x 8 x 8
// sub-grid (1.25 cm) read from a small template table (cw_render::micro, 4 KB: 8 variants per
// shape) that its position picks once, with one of four rotations about y. Nothing is stored per
// voxel. Joined to common.wgsl (see cw_render::shaders), so every pass that has the voxel
// traversal has these functions too. The sub-voxel march is `trace_micro` (common.wgsl); the
// lighting pass recomputes the colour of a hit from the code kept in the G-buffer.
//
// Codes: 0 empty, 1 primary (blade, leaf, petal, berry), 2 accent (stem, leaf of a bush).

// Primary rays use micro-voxels in front of this distance (voxels = 18 m).
const MICRO_MAX_T: f32 = 180.0;
const MICRO_GRASS: u32 = 1u;
const MICRO_LEAVES: u32 = 2u;
const MICRO_FLOWER: u32 = 3u;
const MICRO_BERRIES: u32 = 4u;
const MICRO_NEEDLES: u32 = 5u;
const MICRO_FROND: u32 = 6u;

fn mh(x: u32) -> u32 {
    var h = x;
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    return h ^ (h >> 16u);
}

fn micro_seed(v: vec3<i32>) -> u32 {
    return mh(bitcast<u32>(v.x) * 0x8da6b343u ^ bitcast<u32>(v.y) * 0xd8163841u ^ bitcast<u32>(v.z) * 0xcb1ab31fu);
}

// Code of sub-cell `c` of the template at word offset `tpl`, rotated by `rot` quarter turns.
fn micro_lookup(tpl: u32, c: vec3<i32>, rot: u32) -> u32 {
    var q = c;
    if (rot == 1u) { q = vec3<i32>(7 - c.z, c.y, c.x); }
    else if (rot == 2u) { q = vec3<i32>(7 - c.x, c.y, 7 - c.z); }
    else if (rot == 3u) { q = vec3<i32>(c.z, c.y, 7 - c.x); }
    let i = u32(q.x + 8 * q.y + 64 * q.z);
    return (micro_tpl[tpl + (i >> 4u)] >> ((i & 15u) * 2u)) & 3u;
}

// Hash of an 1.25 cm cell of the world in [0, 1), for colour variation.
fn micro_cell_hash(v: vec3<i32>, c: vec3<i32>) -> f32 {
    return f32(micro_seed(v * 8 + c + vec3<i32>(977, 31, 7)) & 0xFFFFu) * (1.0 / 65536.0);
}

// Albedo (linear) of a micro-voxel hit. `base` is the material's albedo, `rel_y` the height in
// the voxel (0..1) and `c` the sub-cell.
fn micro_albedo(shape: u32, code: u32, base: vec3<f32>, v: vec3<i32>, c: vec3<i32>, rel_y: f32) -> vec3<f32> {
    let jit = 0.85 + 0.30 * micro_cell_hash(v, c);
    if (shape == MICRO_GRASS) {
        return base * jit * mix(0.55, 1.1, rel_y);
    }
    if (shape == MICRO_FLOWER) {
        if (code == 2u) {
            return vec3<f32>(0.045, 0.16, 0.025) * jit;
        }
        // Petals: warm yellow, soft white, pale violet or pink, one colour per voxel.
        let k = f32(micro_seed(v + vec3<i32>(31, 7, 5)) & 0xFFFFu) * (1.0 / 65536.0);
        var petal = vec3<f32>(0.72, 0.49, 0.05);
        if (k >= 0.5 && k < 0.75) {
            petal = vec3<f32>(0.80, 0.77, 0.66);
        } else if (k >= 0.75 && k < 0.9) {
            petal = vec3<f32>(0.40, 0.22, 0.72);
        } else if (k >= 0.9) {
            petal = vec3<f32>(0.72, 0.30, 0.48);
        }
        return petal * (0.92 + 0.16 * jit);
    }
    if (shape == MICRO_BERRIES) {
        if (code == 2u) {
            return vec3<f32>(0.022, 0.11, 0.028) * jit;
        }
        return base * (0.8 + 0.4 * jit);
    }
    if (shape == MICRO_NEEDLES) {
        if (code == 2u) {
            // Woody brown twig core inside conifer needle tufts.
            return vec3<f32>(0.16, 0.09, 0.05) * jit;
        }
        return base * jit;
    }
    if (shape == MICRO_FROND) {
        return base * jit * select(1.05, 0.65, code == 2u);
    }
    return base * jit * select(1.0, 1.3, code == 2u);
}

// Start of a sun ray from a micro-voxel surface point: where it leaves the (solid for the
// traversal) voxel, so the plant does not shadow itself.
fn micro_shadow_origin(p: vec3<f32>, v: vec3<i32>, sun: vec3<f32>) -> vec3<f32> {
    let lo = vec3<f32>(v);
    let t = (select(lo, lo + vec3<f32>(1.0), sun > vec3<f32>(0.0)) - p) * safe_inv(sun);
    return p + sun * (max(min3(t), 0.0) + 0.02);
}
