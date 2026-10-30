// Shared by the primary and lighting passes: bindings, voxel lookups and the hierarchical DDA.
//
// Units: all positions are in VOXELS relative to the volume origin (the minimum corner of the
// brick grid), so they stay small and f32-exact for worlds up to a few thousand voxels. The
// generated header (see cw_render::shaders) defines SLOT_WORDS, SOLID_FLAG, MATERIAL_MASK etc.
//
// Hierarchy: chunk (32 voxels, occupancy count) -> brick (8 voxels, grid pointer) -> voxel
// (512-bit mask in a pool slot). Every level uses the same recipe: take the entry point of the
// parent cell, clamp the child cell index into the parent's range, compute the next-boundary
// times ANALYTICALLY from the ray origin (never accumulated), and step along the axis with the
// smallest time. Clamping makes float noise at cell borders harmless, and the shared analytic
// boundary times mean parent and child agree exactly on where a cell ends (no cracks/leaks).

struct Frame {
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    origin_brick: vec4<i32>,
    brick_dims: vec4<u32>,
    chunk_dims: vec4<u32>,
    screen: vec4<u32>,
    params: vec4<f32>,
}

struct MaterialGpu {
    albedo_flags: vec4<f32>,
}

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> brick_grid: array<u32>;
@group(0) @binding(2) var<storage, read> chunk_occ: array<u32>;
@group(0) @binding(3) var<storage, read> pool: array<u32>;
@group(0) @binding(4) var<storage, read> materials: array<MaterialGpu>;

const VOXEL_M: f32 = 0.1;
const MAX_STEPS_PER_LEVEL: u32 = 512u;

struct Hit {
    hit: bool,
    // Distance along the (unit) ray in voxels.
    t: f32,
    // Hit voxel, volume-relative.
    voxel: vec3<i32>,
    // Outward face normal (exactly one non-zero component).
    normal: vec3<i32>,
    material: u32,
    // Number of cell visits over all levels (debug heat map).
    steps: u32,
}

fn grid_index(b: vec3<i32>) -> u32 {
    let d = vec3<i32>(frame.brick_dims.xyz);
    return u32(b.x + d.x * (b.y + d.y * b.z));
}

// Grid entry of a volume-relative brick coordinate; 0 outside the volume.
fn grid_entry(b: vec3<i32>) -> u32 {
    let d = vec3<i32>(frame.brick_dims.xyz);
    if (any(b < vec3<i32>(0)) || any(b >= d)) {
        return 0u;
    }
    return brick_grid[grid_index(b)];
}

fn voxel_bit(slot_base: u32, local: vec3<i32>) -> bool {
    let idx = u32(local.x + 8 * local.y + 64 * local.z);
    return ((pool[slot_base + (idx >> 5u)] >> (idx & 31u)) & 1u) != 0u;
}

fn voxel_material_at(slot_base: u32, local: vec3<i32>) -> u32 {
    let idx = u32(local.x + 8 * local.y + 64 * local.z);
    return (pool[slot_base + 16u + (idx >> 1u)] >> ((idx & 1u) * 16u)) & 0xFFFFu;
}

// Is the volume-relative voxel solid? (False outside the volume.)
fn voxel_solid(v: vec3<i32>) -> bool {
    let e = grid_entry(v >> vec3<u32>(3u));
    if (e == 0u) {
        return false;
    }
    if ((e & SOLID_FLAG) != 0u) {
        return true;
    }
    return voxel_bit((e - 1u) * SLOT_WORDS, v & vec3<i32>(7));
}

fn voxel_material(v: vec3<i32>) -> u32 {
    let e = grid_entry(v >> vec3<u32>(3u));
    if (e == 0u) {
        return 0u;
    }
    if ((e & SOLID_FLAG) != 0u) {
        return e & MATERIAL_MASK;
    }
    return voxel_material_at((e - 1u) * SLOT_WORDS, v & vec3<i32>(7));
}

fn safe_inv(d: vec3<f32>) -> vec3<f32> {
    // Components that are (almost) zero get a huge finite inverse so boundary times become
    // huge instead of NaN.
    let big = select(vec3<f32>(1.0e20), vec3<f32>(-1.0e20), d < vec3<f32>(0.0));
    return select(1.0 / d, big, abs(d) < vec3<f32>(1.0e-20));
}

fn min3(v: vec3<f32>) -> f32 {
    return min(min(v.x, v.y), v.z);
}

// Axis (0..2) with the smallest component; ties prefer x, then y.
fn argmin3(v: vec3<f32>) -> u32 {
    if (v.x <= v.y && v.x <= v.z) {
        return 0u;
    }
    if (v.y <= v.z) {
        return 1u;
    }
    return 2u;
}

fn argmax3(v: vec3<f32>) -> u32 {
    if (v.x >= v.y && v.x >= v.z) {
        return 0u;
    }
    if (v.y >= v.z) {
        return 1u;
    }
    return 2u;
}

fn axis_unit(axis: u32) -> vec3<i32> {
    return vec3<i32>(i32(axis == 0u), i32(axis == 1u), i32(axis == 2u));
}

fn step_vec(step: vec3<i32>, axis: u32) -> i32 {
    if (axis == 0u) { return step.x; }
    if (axis == 1u) { return step.y; }
    return step.z;
}

// Walks the 512 voxels of one data brick. Returns a hit if any solid voxel is entered before
// t_out (the brick exit time). `t_in` is where the ray enters the brick, `axis_in` the axis of
// the face it entered through.
fn trace_brick(
    o: vec3<f32>, inv: vec3<f32>, step: vec3<i32>, bc: vec3<i32>, slot_base: u32,
    t_in: f32, t_out: f32, axis_in: u32, d: vec3<f32>, h_in: Hit,
) -> Hit {
    var h = h_in;
    let vmin = bc * 8;
    let vmax = vmin + vec3<i32>(7);
    var vc = clamp(vec3<i32>(floor(o + d * t_in)), vmin, vmax);
    var t_cur = t_in;
    var axis = axis_in;
    let fwd = step > vec3<i32>(0);
    for (var i = 0u; i < 32u; i++) {
        h.steps += 1u;
        let local = vc - vmin;
        if (voxel_bit(slot_base, local)) {
            h.hit = true;
            h.t = t_cur;
            h.voxel = vc;
            h.normal = -axis_unit(axis) * step_vec(step, axis);
            h.material = voxel_material_at(slot_base, local);
            return h;
        }
        let vb = vec3<f32>(vc + select(vec3<i32>(0), vec3<i32>(1), fwd));
        let tn = (vb - o) * inv;
        let ax = argmin3(tn);
        let t_next = min3(tn);
        if (t_next >= t_out) {
            break;
        }
        axis = ax;
        t_cur = max(t_cur, t_next);
        if (ax == 0u) { vc.x += step.x; } else if (ax == 1u) { vc.y += step.y; } else { vc.z += step.z; }
        if (any(vc < vmin) || any(vc > vmax)) {
            break;
        }
    }
    return h;
}

// Walks the bricks of one occupied chunk between t_in and t_end.
fn trace_chunk(
    o: vec3<f32>, d: vec3<f32>, inv: vec3<f32>, step: vec3<i32>, cc: vec3<i32>,
    t_in: f32, t_end: f32, axis_in: u32, h_in: Hit,
) -> Hit {
    var h = h_in;
    let bdims = vec3<i32>(frame.brick_dims.xyz);
    let bmin = cc * 4;
    let bmax = min(bmin + vec3<i32>(3), bdims - vec3<i32>(1));
    var bc = clamp(vec3<i32>(floor((o + d * t_in) * 0.125)), bmin, bmax);
    var t_cur = t_in;
    var axis = axis_in;
    let fwd = step > vec3<i32>(0);
    for (var i = 0u; i < 16u; i++) {
        h.steps += 1u;
        let bb = vec3<f32>(bc + select(vec3<i32>(0), vec3<i32>(1), fwd)) * 8.0;
        let tn = (bb - o) * inv;
        let t_out = min3(tn);
        let e = brick_grid[grid_index(bc)];
        if (e != 0u) {
            if ((e & SOLID_FLAG) != 0u) {
                let lo = bc * 8;
                h.hit = true;
                h.t = t_cur;
                h.voxel = clamp(vec3<i32>(floor(o + d * t_cur)), lo, lo + vec3<i32>(7));
                h.normal = -axis_unit(axis) * step_vec(step, axis);
                h.material = e & MATERIAL_MASK;
                return h;
            }
            h = trace_brick(o, inv, step, bc, (e - 1u) * SLOT_WORDS, t_cur, min(t_out, t_end), axis, d, h);
            if (h.hit) {
                return h;
            }
        }
        if (t_out >= t_end) {
            break;
        }
        axis = argmin3(tn);
        t_cur = max(t_cur, t_out);
        if (axis == 0u) { bc.x += step.x; } else if (axis == 1u) { bc.y += step.y; } else { bc.z += step.z; }
        if (any(bc < bmin) || any(bc > bmax)) {
            break;
        }
    }
    return h;
}

// Closest hit along the unit ray o + d*t, 0 <= t <= t_max (voxels).
fn trace(o: vec3<f32>, d: vec3<f32>, t_max: f32) -> Hit {
    var h: Hit;
    h.hit = false;
    h.t = t_max;
    h.steps = 0u;
    h.material = 0u;
    h.voxel = vec3<i32>(0);
    h.normal = vec3<i32>(0, 1, 0);

    let inv = safe_inv(d);
    let step = select(vec3<i32>(1), vec3<i32>(-1), d < vec3<f32>(0.0));
    let bdims = vec3<i32>(frame.brick_dims.xyz);
    let cdims = vec3<i32>(frame.chunk_dims.xyz);
    let vdims = vec3<f32>(bdims) * 8.0;

    // Clip against the volume box.
    let ta = (vec3<f32>(0.0) - o) * inv;
    let tb = (vdims - o) * inv;
    let tlo = min(ta, tb);
    let thi = max(ta, tb);
    let t_enter = max(max(tlo.x, tlo.y), max(tlo.z, 0.0));
    let t_exit = min(min(thi.x, thi.y), min(thi.z, t_max));
    if (t_enter >= t_exit) {
        return h;
    }
    // Axis of the face the ray enters the volume through (or the dominant axis when the ray
    // starts inside; only matters if the start voxel itself is solid).
    var axis = argmax3(tlo);
    if (t_enter <= 0.0) {
        axis = argmax3(abs(d));
    }

    var cc = clamp(vec3<i32>(floor((o + d * t_enter) * (1.0 / 32.0))), vec3<i32>(0), cdims - vec3<i32>(1));
    var t_cur = t_enter;
    let fwd = step > vec3<i32>(0);
    for (var i = 0u; i < MAX_STEPS_PER_LEVEL; i++) {
        h.steps += 1u;
        let cb = vec3<f32>(cc + select(vec3<i32>(0), vec3<i32>(1), fwd)) * 32.0;
        let tn = (cb - o) * inv;
        let t_out = min3(tn);
        let ci = u32(cc.x + cdims.x * (cc.y + cdims.y * cc.z));
        if (chunk_occ[ci] != 0u) {
            h = trace_chunk(o, d, inv, step, cc, t_cur, min(t_out, t_exit), axis, h);
            if (h.hit) {
                return h;
            }
        }
        if (t_out >= t_exit) {
            break;
        }
        axis = argmin3(tn);
        t_cur = max(t_cur, t_out);
        if (axis == 0u) { cc.x += step.x; } else if (axis == 1u) { cc.y += step.y; } else { cc.z += step.z; }
        if (any(cc < vec3<i32>(0)) || any(cc >= cdims)) {
            break;
        }
    }
    return h;
}

// World-space ray direction (unit) of an NDC position.
fn ray_dir(ndc: vec2<f32>) -> vec3<f32> {
    let p = frame.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    return normalize(p.xyz / p.w);
}
