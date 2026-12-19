// Shared by the primary and lighting passes: bindings, voxel lookups and the hierarchical DDA.
//
// Units: all positions are in VOXELS relative to the volume origin (the minimum corner of the
// brick grid), so they stay small and f32-exact for worlds up to a few thousand voxels. The
// generated header (see cw_render::shaders) defines SLOT_WORDS, SOLID_FLAG, MATERIAL_MASK etc.
//
// Hierarchy: region (128 voxels) -> chunk (32 voxels, grid entry) -> brick (8 voxels, pointer in the
// chunk's block) -> voxel (512-bit mask in a pool slot). The chunk and region grids are TOROIDAL:
// the slot of a window-relative chunk is (rel + origin mod dims) mod dims, so the window scrolls
// without moving data. Chunks that are not loaded (CHUNK_UNLOADED_FLAG) are drawn from the plan's
// height field; rays that leave the window continue in the far terrain pass (far.wgsl). Every level uses the same recipe: take the entry point of the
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
    // x: primary LOD start (voxels), y: primary LOD fade width, z: shadow LOD start, w: shadow fade.
    lod: vec4<f32>,
    // xy: sub-pixel jitter of the primary rays in internal pixels, z: TAA history weight, w: unused.
    jitter: vec4<f32>,
    // Maps a camera-relative position (voxels) of the PREVIOUS frame to clip space.
    prev_view_proj: mat4x4<f32>,
    prev_camera_pos: vec4<f32>,
    // xy: output (TAA / history) size in pixels, z: shadow downscale shift, w: unused.
    out_screen: vec4<u32>,
    // xyz: window origin chunk modulo window dims (toroidal slot offset), w: bit 0 = far terrain present.
    win_wrap: vec4<u32>,
    // x, y: far terrain nodes (width, height), z: mip level count, w: water material.
    far_a: vec4<u32>,
    // x: plan cell size (m), y, z: world size (m), w: highest terrain/water point (m).
    far_b: vec4<f32>,
    // xyz: window origin in world metres.
    far_origin: vec4<f32>,
    // Offsets of the far max-height mip levels (levels 0..3 in [0], 4..7 in [1]).
    far_levels: array<vec4<u32>, 2>,
    // x: mid LOD start (voxels from the camera), y: its fade width, z: 1 if the dynamic box pass
    // ran this frame (box motion target valid), w: unused.
    lod_mid: vec4<f32>,
}

struct MaterialGpu {
    albedo_flags: vec4<f32>,
    // x: detail pattern (0 none, 1 grain, 2 speckle, 3 banded, 4 streak). y: contrast. z: roughness.
    detail: vec4<f32>,
}

@group(0) @binding(0) var<uniform> frame: Frame;
// Brick blocks: per mixed chunk BLOCK_WORDS words: 64-bit brick occupancy mask, then 64 brick entries.
@group(0) @binding(1) var<storage, read> block_pool: array<u32>;
// Chunk grid, one entry per chunk (toroidal): 0 air, CHUNK_UNLOADED_FLAG, CHUNK_UNIFORM_FLAG | material,
// or block index + 1.
@group(0) @binding(2) var<storage, read> chunk_grid: array<u32>;
@group(0) @binding(3) var<storage, read> pool: array<u32>;
@group(0) @binding(4) var<storage, read> materials: array<MaterialGpu>;
@group(0) @binding(5) var<storage, read> region_occ: array<u32>;
@group(0) @binding(6) var<storage, read> dense_pool: array<u32>;
// Far terrain: per plan cell (height, water surface, surface material), and the max-height mip chain.
@group(0) @binding(7) var<storage, read> far_cells: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> far_max: array<f32>;
// Micro-voxel templates (cw_render::micro): 32 shapes x variants of 8 x 8 x 8 cells, 2 bits each.
@group(0) @binding(9) var<storage, read> micro_tpl: array<u32>;

// Set on the material of a primary hit that came from a coarse (LOD) brick.
const LOD_HIT_FLAG: u32 = 0x8000u;
// Set on the material of a primary hit on a mid-LOD cell (2x2x2 voxels).
const MID_HIT_FLAG: u32 = 0x2000u;
// Set on the material of a hit on the plan height field (far terrain or an unloaded chunk). The
// G-buffer then holds the smooth normal (bit cast floats) instead of the hit voxel.
const FAR_FLAG: u32 = 0x4000u;
const FAR_NORMAL_CODE: u32 = 6u;
// Set on the material of a G-buffer pixel written by the dynamic box pass (dynamic.wgsl). The
// G-buffer then holds: x = octahedral normal (pack2x16snorm), y = bit cast albedo jitter factor,
// z = 0. The normal code is DYN_NORMAL_CODE_BASE + the hit face of the box (0..5), so the
// shadow upsample only blends texels of the same face.
const DYN_FLAG: u32 = 0x1000u;
const DYN_NORMAL_CODE_BASE: u32 = 8u;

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
    // Fill code of a liquid voxel hit (0 full, 1..14 partial; see FILL_SHIFT in layout.rs).
    fill: u32,
    // Number of cell visits over all levels (debug heat map).
    steps: u32,
    // Micro-voxel code of the hit (0 = an ordinary voxel face, 1 or 2: see micro_voxels.wgsl).
    micro: u32,
}

// Toroidal slot: window-relative coordinate + origin offset, wrapped once (rel < dims, off < dims).
fn wrap3(rel: vec3<i32>, off: vec3<u32>, dims: vec3<u32>) -> vec3<u32> {
    let p = vec3<u32>(rel) + off;
    return select(p, p - dims, p >= dims);
}

// Chunk grid slot of a window-relative chunk (x, then z, then y fastest: see WindowLayout).
fn chunk_slot(cc: vec3<i32>) -> u32 {
    let d = frame.chunk_dims.xyz;
    let p = wrap3(cc, frame.win_wrap.xyz, d);
    return (p.x * d.z + p.z) * d.y + p.y;
}

// Region slot of a window-relative region (4x4x4 chunks).
fn region_slot(rc: vec3<i32>) -> u32 {
    let d = frame.chunk_dims.xyz >> vec3<u32>(2u);
    let p = wrap3(rc, frame.win_wrap.xyz >> vec3<u32>(2u), d);
    return (p.x * d.z + p.z) * d.y + p.y;
}

// Chunk grid entry of a window-relative chunk; 0 outside the window.
fn chunk_entry_at(cc: vec3<i32>) -> u32 {
    let d = vec3<i32>(frame.chunk_dims.xyz);
    if (any(cc < vec3<i32>(0)) || any(cc >= d)) {
        return 0u;
    }
    return chunk_grid[chunk_slot(cc)];
}

// Brick entry of a window-relative brick: 0 empty (also for air and unloaded chunks),
// SOLID_FLAG | material for a uniform solid brick (or chunk), else pool slot + 1.
fn grid_entry(b: vec3<i32>) -> u32 {
    let ce = chunk_entry_at(b >> vec3<u32>(2u));
    if (ce == 0u || (ce & CHUNK_UNLOADED_FLAG) != 0u) {
        return 0u;
    }
    if ((ce & CHUNK_UNIFORM_FLAG) != 0u) {
        return SOLID_FLAG | (ce & MATERIAL_MASK);
    }
    let l = b & vec3<i32>(3);
    return block_pool[(ce - 1u) * BLOCK_WORDS + 2u + u32(l.x + 4 * l.y + 16 * l.z)];
}

fn voxel_bit(slot_base: u32, local: vec3<i32>) -> bool {
    let idx = u32(local.x + 8 * local.y + 64 * local.z);
    return ((pool[slot_base + (idx >> 5u)] >> (idx & 31u)) & 1u) != 0u;
}

// Material of a voxel of a pool slot: through the 16-entry palette, or from the dense record
// for the rare bricks with more materials than that.
fn voxel_palette_at(slot_base: u32, local: vec3<i32>) -> u32 {
    let idx = u32(local.x + 8 * local.y + 64 * local.z);
    let desc = pool[slot_base + DESC_OFFSET];
    if ((desc & DESC_DENSE_FLAG) != 0u) {
        let di = pool[slot_base + PALETTE_OFFSET];
        return (dense_pool[di * DENSE_WORDS + (idx >> 1u)] >> ((idx & 1u) * 16u)) & 0xFFFFu;
    }
    let k = (pool[slot_base + INDEX_OFFSET + (idx >> 3u)] >> ((idx & 7u) * 4u)) & 15u;
    return (pool[slot_base + PALETTE_OFFSET + (k >> 1u)] >> ((k & 1u) * 16u)) & 0xFFFFu;
}

fn hash3(p: vec3<i32>) -> f32 {
    var x = bitcast<u32>(p.x) * 0x8da6b343u ^ bitcast<u32>(p.y) * 0xd8163841u ^ bitcast<u32>(p.z) * 0xcb1ab31fu;
    x = (x ^ (x >> 16u)) * 0x7feb352du;
    x = (x ^ (x >> 15u)) * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return f32(x) * (1.0 / 4294967295.0);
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

// Material id of a voxel of a pool slot (palette entry without the liquid fill code).
fn voxel_material_at(slot_base: u32, local: vec3<i32>) -> u32 {
    return voxel_palette_at(slot_base, local) & MATERIAL_MASK;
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
    let m = min3(v);
    return select(select(2u, 1u, v.y == m), 0u, v.x == m);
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

fn step_vec(stp: vec3<i32>, axis: u32) -> i32 {
    if (axis == 0u) { return stp.x; }
    if (axis == 1u) { return stp.y; }
    return stp.z;
}

// Ray state shared by the traversal functions (module-scope private variables: cheaper than
// passing and returning the whole state by value through every level on Apple GPUs).
var<private> r_o: vec3<f32>;
var<private> r_d: vec3<f32>;
var<private> r_inv: vec3<f32>;
var<private> r_stp: vec3<i32>;
var<private> r_hit: Hit;
// Distance LOD of the current ray: x = start (voxels from the camera), y = fade width,
// z = minimum ray distance before coarse bricks are used (keeps shadow rays exact near the
// receiver, where a coarse neighbour brick would cause false self-shadowing),
// w = solid voxel count (of 512) from which a coarse brick counts as solid.
var<private> r_lod: vec4<f32>;
// Mid LOD of the current ray: x = start (voxels from the camera, huge = off), y = fade width.
var<private> r_mid: vec2<f32>;
// Stable per-pixel dither threshold in [0, 1) of the current primary ray; negative = dither per
// brick (shadow rays).
var<private> r_thr: f32;
// Smooth normal of the last height field hit (placeholder chunks).
var<private> r_far_n: vec3<f32>;
// Primary rays only: draw plant voxels as 1 cm micro-voxels (see micro_voxels.wgsl).
var<private> r_micro: bool;

fn set_hit(t: f32, voxel: vec3<i32>, axis: u32, material: u32) {
    r_hit.hit = true;
    r_hit.t = t;
    r_hit.voxel = voxel;
    r_hit.normal = -axis_unit(axis) * step_vec(r_stp, axis);
    r_hit.material = material;
    r_hit.fill = 0u;
}

// Time at which the ray leaves voxel `vc`.
fn v_out_of(vc: vec3<i32>, fwd: vec3<bool>) -> f32 {
    return min3((vec3<f32>(vc + select(vec3<i32>(0), vec3<i32>(1), fwd)) - r_o) * r_inv);
}

// Marches the 8 x 8 x 8 sub-grid of the plant voxel `vc` from t_in to t_vexit (voxel exit). The
// voxel's position picks a template and a rotation once; each step is one table read. A hit
// sets r_hit with the exact distance and sub-voxel face; a miss lets the caller go on.
fn trace_micro(shape: u32, vc: vec3<i32>, mat: u32, t_in: f32, t_vexit: f32, axis_in: u32) -> bool {
    let o_l = r_o - vec3<f32>(vc);
    let seed = micro_seed(vc + frame.origin_brick.xyz * 8);
    let tpl = ((shape - 1u) * 8u + (seed & 7u)) * 32u;
    let rot = (seed >> 3u) & 3u;
    let fwd = r_stp > vec3<i32>(0);
    var sc = clamp(vec3<i32>(floor((o_l + r_d * t_in) * 8.0)), vec3<i32>(0), vec3<i32>(7));
    var t_cur = t_in;
    var axis = axis_in;
    for (var i = 0u; i < 24u; i++) {
        let code = micro_lookup(tpl, sc, rot);
        if (code > 0u) {
            set_hit(t_cur, vc, axis, mat);
            r_hit.micro = code;
            r_hit.steps += i + 1u;
            return true;
        }
        let tn = (vec3<f32>(sc + select(vec3<i32>(0), vec3<i32>(1), fwd)) * 0.125 - o_l) * r_inv;
        let t_next = min3(tn);
        if (t_next >= t_vexit) {
            break;
        }
        axis = argmin3(tn);
        t_cur = max(t_cur, t_next);
        if (axis == 0u) { sc.x += r_stp.x; } else if (axis == 1u) { sc.y += r_stp.y; } else { sc.z += r_stp.z; }
        if (any(sc < vec3<i32>(0)) || any(sc > vec3<i32>(7))) {
            break;
        }
    }
    r_hit.steps += 24u;
    return false;
}

// Walks the 512 voxels of one data brick. Sets r_hit and returns true if any solid voxel is
// entered before t_out (the brick exit time). `t_in` is where the ray enters the brick,
// `axis_in` the axis of the face it entered through.
fn trace_brick(bc: vec3<i32>, slot_base: u32, t_in: f32, t_out: f32, axis_in: u32) -> bool {
    let vmin = bc * 8;
    let vmax = vmin + vec3<i32>(7);
    var vc = clamp(vec3<i32>(floor(r_o + r_d * t_in)), vmin, vmax);
    var t_cur = t_in;
    var axis = axis_in;
    var n = 0u;
    let fwd = r_stp > vec3<i32>(0);
    for (var i = 0u; i < 32u; i++) {
        n += 1u;
        let local = vc - vmin;
        if (voxel_bit(slot_base, local)) {
            let entry = voxel_palette_at(slot_base, local);
            let mat = entry & MATERIAL_MASK;
            let primary = r_micro && t_cur < MICRO_MAX_T;
            // Sun rays (r_thr < 0) pass grass and flower voxels: their blades are too thin to
            // shade the ground like a 10 cm block would.
            let sun_ray = r_thr < 0.0 && frame.far_origin.w > 0.5;
            var shape = 0u;
            if (primary || sun_ray) {
                shape = u32(materials[mat].detail.w + 0.5);
            }
            var blocked = true;
            if (shape != 0u) {
                if (primary) {
                    if (trace_micro(shape, vc, mat, t_cur, v_out_of(vc, fwd), axis)) {
                        r_hit.fill = entry >> FILL_SHIFT;
                        r_hit.steps += n;
                        return true;
                    }
                    blocked = false;
                } else if (shape == MICRO_GRASS || shape == MICRO_FLOWER) {
                    blocked = false;
                }
            }
            if (blocked) {
                set_hit(t_cur, vc, axis, mat);
                r_hit.fill = entry >> FILL_SHIFT;
                r_hit.steps += n;
                return true;
            }
        }
        let tn = (vec3<f32>(vc + select(vec3<i32>(0), vec3<i32>(1), fwd)) - r_o) * r_inv;
        let ax = argmin3(tn);
        let t_next = min3(tn);
        if (t_next >= t_out) {
            break;
        }
        axis = ax;
        t_cur = max(t_cur, t_next);
        if (ax == 0u) { vc.x += r_stp.x; } else if (ax == 1u) { vc.y += r_stp.y; } else { vc.z += r_stp.z; }
        if (any(vc < vmin) || any(vc > vmax)) {
            break;
        }
    }
    r_hit.steps += n;
    return false;
}

// Palette key (material, plus fill code) of a mid-LOD cell, or the brick's surface material for
// dense bricks.
fn mid_material(slot_base: u32, cell: u32) -> u32 {
    let desc = pool[slot_base + DESC_OFFSET];
    if ((desc & DESC_DENSE_FLAG) != 0u) {
        return (desc >> DESC_SURFACE_SHIFT) & MATERIAL_MASK;
    }
    let k = (pool[slot_base + MID_INDEX_OFFSET + (cell >> 3u)] >> ((cell & 7u) * 4u)) & 15u;
    return (pool[slot_base + PALETTE_OFFSET + (k >> 1u)] >> ((k & 1u) * 16u)) & 0xFFFFu;
}

// Walks the 4x4x4 mid-LOD cells (2x2x2 voxels each, solid when at least half of the voxels are)
// of one data brick. Same contract as trace_brick; the hit voxel is the cell's minimum corner.
fn trace_brick_mid(bc: vec3<i32>, slot_base: u32, t_in: f32, t_out: f32, axis_in: u32) -> bool {
    let cmin = bc * 4;
    let cmax = cmin + vec3<i32>(3);
    var cc = clamp(vec3<i32>(floor((r_o + r_d * t_in) * 0.5)), cmin, cmax);
    var t_cur = t_in;
    var axis = axis_in;
    var n = 0u;
    let fwd = r_stp > vec3<i32>(0);
    let m_lo = pool[slot_base + MID_MASK_OFFSET];
    let m_hi = pool[slot_base + MID_MASK_OFFSET + 1u];
    for (var i = 0u; i < 16u; i++) {
        n += 1u;
        let lc = cc - cmin;
        let bit = u32(lc.x + 4 * lc.y + 16 * lc.z);
        let word = select(m_hi, m_lo, bit < 32u);
        if (((word >> (bit & 31u)) & 1u) != 0u) {
            let key = mid_material(slot_base, bit);
            set_hit(t_cur, cc * 2, axis, (key & MATERIAL_MASK) | MID_HIT_FLAG);
            // A burning cell keeps its glow (liquids never carry fill code 15).
            if ((key >> FILL_SHIFT) == BURNING_FILL_CODE) {
                r_hit.fill = BURNING_FILL_CODE;
            }
            r_hit.steps += n;
            return true;
        }
        let tn = (vec3<f32>(cc + select(vec3<i32>(0), vec3<i32>(1), fwd)) * 2.0 - r_o) * r_inv;
        let ax = argmin3(tn);
        let t_next = min3(tn);
        if (t_next >= t_out) {
            break;
        }
        axis = ax;
        t_cur = max(t_cur, t_next);
        if (ax == 0u) { cc.x += r_stp.x; } else if (ax == 1u) { cc.y += r_stp.y; } else { cc.z += r_stp.z; }
        if (any(cc < cmin) || any(cc > cmax)) {
            break;
        }
    }
    r_hit.steps += n;
    return false;
}

// Walks the bricks of one occupied chunk between t_in and t_end.
fn trace_chunk(cc: vec3<i32>, block: u32, t_in: f32, t_end: f32, axis_in: u32) -> bool {
    let bdims = vec3<i32>(frame.brick_dims.xyz);
    let bmin = cc * 4;
    let bmax = min(bmin + vec3<i32>(3), bdims - vec3<i32>(1));
    var bc = clamp(vec3<i32>(floor((r_o + r_d * t_in) * 0.125)), bmin, bmax);
    var t_cur = t_in;
    var axis = axis_in;
    var n = 0u;
    let fwd = r_stp > vec3<i32>(0);
    // 64-bit mask of the non-empty bricks of this chunk (first two words of its block): air
    // bricks are skipped with register arithmetic only, the brick entries are read for occupied
    // bricks only.
    let mask_lo = block_pool[block];
    let mask_hi = block_pool[block + 1u];
    for (var i = 0u; i < 16u; i++) {
        n += 1u;
        let bb = vec3<f32>(bc + select(vec3<i32>(0), vec3<i32>(1), fwd)) * 8.0;
        let tn = (bb - r_o) * r_inv;
        let t_out = min3(tn);
        let lb = bc - bmin;
        let bit = u32(lb.x + 4 * lb.y + 16 * lb.z);
        let word = select(mask_hi, mask_lo, bit < 32u);
        var e = 0u;
        if (((word >> (bit & 31u)) & 1u) != 0u) {
            e = block_pool[block + 2u + bit];
        }
        if (e != 0u) {
            if ((e & SOLID_FLAG) != 0u) {
                let lo = bc * 8;
                let v = clamp(vec3<i32>(floor(r_o + r_d * t_cur)), lo, lo + vec3<i32>(7));
                set_hit(t_cur, v, axis, e & MATERIAL_MASK);
                r_hit.steps += n;
                return true;
            }
            let slot_base = (e - 1u) * SLOT_WORDS;
            // Distance LOD: far from the camera a data brick is traced as 2x2x2-voxel cells
            // (mid) and further out as one 0.8 m voxel (solid if at least half of it is). Each
            // switch is dithered over its fade band with the pixel's stable threshold. Bricks
            // holding liquid never go below mid, so the water level stays accurate.
            var level = 0u;
            let dv = vec3<f32>(bc) * 8.0 + vec3<f32>(4.0) - frame.camera_pos.xyz;
            let dist = sqrt(dot(dv, dv));
            if (dist > min(r_mid.x, r_lod.x)) {
                var thr = r_thr;
                if (thr < 0.0) {
                    thr = hash3(bc + frame.origin_brick.xyz);
                }
                if (dist > r_lod.x && t_cur > r_lod.z) {
                    let f = clamp((dist - r_lod.x) / max(r_lod.y, 1.0), 0.0, 1.0);
                    if (f >= 1.0 || thr < f) {
                        level = 2u;
                    }
                }
                if (level == 0u && dist > r_mid.x) {
                    let f = clamp((dist - r_mid.x) / max(r_mid.y, 1.0), 0.0, 1.0);
                    if (f >= 1.0 || thr < f) {
                        level = 1u;
                    }
                }
            }
            let desc = pool[slot_base + DESC_OFFSET];
            if (level == 2u && r_mid.x < 1.0e20 && (desc & DESC_LIQUID_FLAG) != 0u) {
                level = 1u;
            }
            if (level == 2u) {
                if (f32(desc & DESC_SOLID_MASK) >= r_lod.w) {
                    let surface = (desc >> DESC_SURFACE_SHIFT) & MATERIAL_MASK;
                    set_hit(t_cur, bc * 8, axis, surface | LOD_HIT_FLAG);
                    r_hit.steps += n;
                    return true;
                }
            } else if (level == 1u) {
                if (trace_brick_mid(bc, slot_base, t_cur, min(t_out, t_end), axis)) {
                    r_hit.steps += n;
                    return true;
                }
            }
            if (level == 0u && trace_brick(bc, slot_base, t_cur, min(t_out, t_end), axis)) {
                r_hit.steps += n;
                return true;
            }
        }
        if (t_out >= t_end) {
            break;
        }
        axis = argmin3(tn);
        t_cur = max(t_cur, t_out);
        if (axis == 0u) { bc.x += r_stp.x; } else if (axis == 1u) { bc.y += r_stp.y; } else { bc.z += r_stp.z; }
        if (any(bc < bmin) || any(bc > bmax)) {
            break;
        }
    }
    r_hit.steps += n;
    return false;
}

// Walks the chunks of one occupied region between t_in and t_end.
fn trace_region(rc: vec3<i32>, t_in: f32, t_end: f32, axis_in: u32) -> bool {
    let cdims = vec3<i32>(frame.chunk_dims.xyz);
    let cmin = rc * 4;
    let cmax = min(cmin + vec3<i32>(3), cdims - vec3<i32>(1));
    var cc = clamp(vec3<i32>(floor((r_o + r_d * t_in) * (1.0 / 32.0))), cmin, cmax);
    var t_cur = t_in;
    var axis = axis_in;
    let fwd = r_stp > vec3<i32>(0);
    var n = 0u;
    for (var i = 0u; i < 16u; i++) {
        n += 1u;
        let cb = vec3<f32>(cc + select(vec3<i32>(0), vec3<i32>(1), fwd)) * 32.0;
        let tn = (cb - r_o) * r_inv;
        let t_out = min3(tn);
        let ce = chunk_grid[chunk_slot(cc)];
        if (ce != 0u) {
            if ((ce & CHUNK_UNLOADED_FLAG) != 0u) {
                if (trace_placeholder(t_cur, min(t_out, t_end))) {
                    r_hit.steps += n;
                    return true;
                }
            } else if ((ce & CHUNK_UNIFORM_FLAG) != 0u) {
                let lo = cc * 32;
                let v = clamp(vec3<i32>(floor(r_o + r_d * t_cur)), lo, lo + vec3<i32>(31));
                set_hit(t_cur, v, axis, ce & MATERIAL_MASK);
                r_hit.steps += n;
                return true;
            } else if (trace_chunk(cc, (ce - 1u) * BLOCK_WORDS, t_cur, min(t_out, t_end), axis)) {
                r_hit.steps += n;
                return true;
            }
        }
        if (t_out >= t_end) {
            break;
        }
        axis = argmin3(tn);
        t_cur = max(t_cur, t_out);
        if (axis == 0u) { cc.x += r_stp.x; } else if (axis == 1u) { cc.y += r_stp.y; } else { cc.z += r_stp.z; }
        if (any(cc < cmin) || any(cc > cmax)) {
            break;
        }
    }
    r_hit.steps += n;
    return false;
}

// Closest hit along the unit ray o + d*t, 0 <= t <= t_max (voxels).
fn trace(o: vec3<f32>, d: vec3<f32>, t_max: f32, lod: vec4<f32>, mid: vec2<f32>) -> Hit {
    r_lod = lod;
    r_mid = mid;
    r_hit.hit = false;
    r_hit.t = t_max;
    r_hit.steps = 0u;
    r_hit.material = 0u;
    r_hit.fill = 0u;
    r_hit.micro = 0u;
    r_hit.voxel = vec3<i32>(0);
    r_hit.normal = vec3<i32>(0, 1, 0);
    r_far_n = vec3<f32>(0.0, 1.0, 0.0);
    r_o = o;
    r_d = d;
    r_inv = safe_inv(d);
    r_stp = select(vec3<i32>(1), vec3<i32>(-1), d < vec3<f32>(0.0));
    let inv = r_inv;
    let cdims = vec3<i32>(frame.chunk_dims.xyz);
    let vdims = vec3<f32>(cdims) * 32.0;

    // Clip against the volume box.
    let ta = (vec3<f32>(0.0) - o) * inv;
    let tb = (vdims - o) * inv;
    let tlo = min(ta, tb);
    let thi = max(ta, tb);
    let t_enter = max(max(tlo.x, tlo.y), max(tlo.z, 0.0));
    let t_exit = min(min(thi.x, thi.y), min(thi.z, t_max));
    if (t_enter >= t_exit) {
        return r_hit;
    }
    // Axis of the face the ray enters the volume through (or the dominant axis when the ray
    // starts inside; only matters if the start voxel itself is solid).
    var axis = argmax3(tlo);
    if (t_enter <= 0.0) {
        axis = argmax3(abs(d));
    }

    let rdims = (cdims + vec3<i32>(3)) / 4;
    var rc = clamp(vec3<i32>(floor((o + d * t_enter) * (1.0 / 128.0))), vec3<i32>(0), rdims - vec3<i32>(1));
    var t_cur = t_enter;
    let fwd = r_stp > vec3<i32>(0);
    for (var i = 0u; i < MAX_STEPS_PER_LEVEL; i++) {
        r_hit.steps += 1u;
        let rb = vec3<f32>(rc + select(vec3<i32>(0), vec3<i32>(1), fwd)) * 128.0;
        let tn = (rb - o) * inv;
        let t_out = min3(tn);
        if (region_occ[region_slot(rc)] != 0u) {
            if (trace_region(rc, t_cur, min(t_out, t_exit), axis)) {
                return r_hit;
            }
        }
        if (t_out >= t_exit) {
            break;
        }
        axis = argmin3(tn);
        t_cur = max(t_cur, t_out);
        if (axis == 0u) { rc.x += r_stp.x; } else if (axis == 1u) { rc.y += r_stp.y; } else { rc.z += r_stp.z; }
        if (any(rc < vec3<i32>(0)) || any(rc >= rdims)) {
            break;
        }
    }
    return r_hit;
}

// World-space ray direction (unit) of an NDC position.
fn ray_dir(ndc: vec2<f32>) -> vec3<f32> {
    let p = frame.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    return normalize(p.xyz / p.w);
}

// Unit view ray through the centre of internal pixel `px`, including the TAA sub-pixel jitter
// (the same ray the primary pass traced).
fn pixel_ray(px: vec2<i32>) -> vec3<f32> {
    let size = vec2<f32>(frame.screen.xy);
    let ndc = vec2<f32>(
        (f32(px.x) + 0.5 + frame.jitter.x) / size.x * 2.0 - 1.0,
        1.0 - (f32(px.y) + 0.5 + frame.jitter.y) / size.y * 2.0,
    );
    return ray_dir(ndc);
}

// Outward face normal of a G-buffer normal code (0 +x, 1 -x, 2 +y, 3 -y, 4 +z, 5 -z).
fn decode_normal(code: u32) -> vec3<i32> {
    if (code == 0u) { return vec3<i32>(1, 0, 0); }
    if (code == 1u) { return vec3<i32>(-1, 0, 0); }
    if (code == 2u) { return vec3<i32>(0, 1, 0); }
    if (code == 3u) { return vec3<i32>(0, -1, 0); }
    if (code == 4u) { return vec3<i32>(0, 0, 1); }
    return vec3<i32>(0, 0, -1);
}

// Hit point in voxel units, snapped onto the face plane and clamped into the face (`extent`
// voxels wide: 1 for a voxel, 8 for a coarse LOD brick) so the large-coordinate float error of
// camera + d * t cannot leave the voxel.
fn surface_point(v: vec3<i32>, n: vec3<i32>, d: vec3<f32>, t_vox: f32, extent: f32) -> vec3<f32> {
    let lo = vec3<f32>(v);
    var p = clamp(frame.camera_pos.xyz + d * t_vox, lo + vec3<f32>(0.001), lo + vec3<f32>(extent - 0.001));
    if (n.x != 0) { p.x = f32(v.x) + extent * f32(max(n.x, 0)); }
    else if (n.y != 0) { p.y = f32(v.y) + extent * f32(max(n.y, 0)); }
    else { p.z = f32(v.z) + extent * f32(max(n.z, 0)); }
    return p;
}


// ---------------------------------------------------------------------------------------------
// Plan height field (unloaded chunks and the far terrain). World metres, x east, z south.

fn far_node(i: i32, j: i32) -> vec4<f32> {
    let w = i32(frame.far_a.x);
    let h = i32(frame.far_a.y);
    return far_cells[u32(clamp(j, 0, h - 1) * w + clamp(i, 0, w - 1))];
}

// (surface, water) of a node: bare ground blended into the canopy top by `wc`.
fn far_node_cw(i: i32, j: i32, wc: f32) -> vec2<f32> {
    let n = far_node(i, j);
    return vec2<f32>(mix(n.x, n.w, wc), n.y);
}

// Terrain height (x) and water surface (y) at (x, z) metres, bilinear between plan cell centres.
fn far_hw(x: f32, z: f32) -> vec2<f32> {
    let cs = frame.far_b.x;
    let u = x / cs - 0.5;
    let v = z / cs - 0.5;
    let fu = floor(u);
    let fv = floor(v);
    let i = i32(fu);
    let j = i32(fv);
    let f = vec2<f32>(u - fu, v - fv);
    let a = far_node(i, j).xy;
    let b = far_node(i + 1, j).xy;
    let c = far_node(i, j + 1).xy;
    let d = far_node(i + 1, j + 1).xy;
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// Share of the canopy relief in the far height field at distance `t` metres from the camera:
// none inside CANOPY_FAR_START_M, where 3D tree proxies stand on the bare ground, fully there
// from CANOPY_FAR_FULL_M on (the horizon canopy).
const CANOPY_FAR_START_M: f32 = 480.0;
const CANOPY_FAR_FULL_M: f32 = 640.0;

fn far_canopy_weight(t: f32) -> f32 {
    return smoothstep(CANOPY_FAR_START_M, CANOPY_FAR_FULL_M, t);
}

// Surface height (x) and water surface (y) at (x, z) metres: the bare ground blended into the
// canopy top (w channel of the nodes) by the canopy weight `wc`. The canopy top equals the
// terrain height where there is no canopy.
fn far_cw(x: f32, z: f32, wc: f32) -> vec2<f32> {
    let cs = frame.far_b.x;
    let u = x / cs - 0.5;
    let v = z / cs - 0.5;
    let fu = floor(u);
    let fv = floor(v);
    let i = i32(fu);
    let j = i32(fv);
    let f = vec2<f32>(u - fu, v - fv);
    let a = far_node_cw(i, j, wc);
    let b = far_node_cw(i + 1, j, wc);
    let c = far_node_cw(i, j + 1, wc);
    let d = far_node_cw(i + 1, j + 1, wc);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

fn far_top(x: f32, z: f32, wc: f32) -> f32 {
    let cw = far_cw(x, z, wc);
    return max(cw.x, cw.y);
}

// Gentle multi-scale crown bump (a 2D gradient of smooth value noise) for the shading normal of
// canopy hits, a pure function of the world position so it never shimmers.
fn far_crown_grad(p: vec2<f32>) -> vec2<f32> {
    var g = vec2<f32>(0.0);
    var amp = 1.0;
    var freq = 0.35;
    for (var o = 0; o < 3; o++) {
        let q = p * freq;
        let fq = floor(q);
        let f = q - fq;
        let s = f * f * (3.0 - 2.0 * f);
        let ds = 6.0 * f * (1.0 - f);
        let ii = vec3<i32>(i32(fq.x), i32(fq.y), 31 + o);
        let a = hash3(ii);
        let b = hash3(ii + vec3<i32>(1, 0, 0));
        let c = hash3(ii + vec3<i32>(0, 1, 0));
        let d = hash3(ii + vec3<i32>(1, 1, 0));
        let gx = mix(b - a, d - c, s.y) * ds.x;
        let gy = mix(c - a, d - b, s.x) * ds.y;
        g += amp * freq * vec2<f32>(gx, gy);
        amp *= 0.5;
        freq *= 2.3;
    }
    return g;
}

// First t in [ta, tb] where the ray o + d t (world metres, unit d) is below max(terrain, water),
// or -1: the exact quadratic solve (hf_cell) in each dual cell the segment crosses (a chunk-sized
// segment crosses at most three).
fn hf_segment(o: vec3<f32>, d: vec3<f32>, ta: f32, tb: f32) -> f32 {
    let cs = frame.far_b.x;
    let inv = safe_inv(d);
    let fwd = vec2<f32>(select(0.0, 1.0, d.x > 0.0), select(0.0, 1.0, d.z > 0.0));
    var t = ta;
    for (var k = 0; k < 8; k++) {
        // The cell just past `t` (the nudge keeps a start exactly on a border in the next cell).
        let p = o + d * (t + 0.002);
        let cell = floor(vec2<f32>(p.x, p.z) / cs + vec2<f32>(0.5));
        let xb = (cell + fwd - vec2<f32>(0.5)) * cs;
        let tn = (xb - vec2<f32>(o.x, o.z)) * vec2<f32>(inv.x, inv.z);
        let t_end = min(max(min(tn.x, tn.y), t + 0.001), tb);
        let th = hf_cell(o, d, t, t_end);
        if (th >= 0.0) {
            return th;
        }
        if (t_end >= tb) {
            break;
        }
        t = t_end;
    }
    return -1.0;
}

// Material of the height field at a hit point; sets r_far_n to the smooth normal (water is flat).
fn far_surface(p: vec3<f32>, t: f32) -> u32 {
    let wc = far_canopy_weight(t);
    let cw = far_cw(p.x, p.z, wc);
    if (cw.y > cw.x) {
        r_far_n = vec3<f32>(0.0, 1.0, 0.0);
        return frame.far_a.w;
    }
    let e = frame.far_b.x;
    var dx = far_top(p.x + e, p.z, wc) - far_top(p.x - e, p.z, wc);
    var dz = far_top(p.x, p.z + e, wc) - far_top(p.x, p.z - e, wc);
    // Canopy: roughen the normal with crown-sized bumps, fading in with the canopy thickness.
    let ground = far_hw(p.x, p.z).x;
    let canopy = clamp((cw.x - ground - 0.5) * 0.5, 0.0, 1.0);
    if (canopy > 0.0) {
        let cg = far_crown_grad(vec2<f32>(p.x, p.z));
        dx += cg.x * canopy * 6.0;
        dz += cg.y * canopy * 6.0;
    }
    r_far_n = normalize(vec3<f32>(-dx, 2.0 * e, -dz));
    let cs = frame.far_b.x;
    let node = far_node(i32(floor(p.x / cs)), i32(floor(p.z / cs)));
    return u32(node.z);
}

// An unloaded chunk: solid below the plan height field. t_in, t_out in voxels (window space).
fn trace_placeholder(t_in: f32, t_out: f32) -> bool {
    let o_w = r_o * VOXEL_M + frame.far_origin.xyz;
    let t = hf_segment(o_w, r_d, t_in * VOXEL_M, t_out * VOXEL_M);
    if (t < 0.0) {
        return false;
    }
    let mat = far_surface(o_w + r_d * t, t);
    r_hit.hit = true;
    r_hit.t = t / VOXEL_M;
    r_hit.voxel = vec3<i32>(floor(r_o + r_d * r_hit.t));
    r_hit.normal = vec3<i32>(0, 1, 0);
    r_hit.material = mat | FAR_FLAG;
    return true;
}

// Edge length in voxels of the cell a G-buffer hit refers to: 8 (coarse brick), 2 (mid cell), 1.
fn gb_extent(w: i32) -> f32 {
    let f = u32(w);
    if ((f & LOD_HIT_FLAG) != 0u) {
        return 8.0;
    }
    return select(1.0, 2.0, (f & MID_HIT_FLAG) != 0u);
}

// Shading normal of a coarse hit. Side faces of coarse cubes read as dark risers on a gentle
// distant slope (a 0.8 m staircase), which is darker on average than the surface they stand for
// and than the smooth far terrain behind them; lean them towards the sky. Bottom faces and
// voxel-sized hits are untouched.
fn lod_shading_normal(n: vec3<f32>, extent: f32) -> vec3<f32> {
    if (n.y < 0.0 || extent < 1.5) {
        return n;
    }
    return normalize(n + vec3<f32>(0.0, select(0.35, 1.2, extent > 4.0), 0.0));
}

// Smoothed shading normal of a full-detail voxel face (xyz) and its weight (w, 0..1). The voxel
// surface is a staircase of the plan height field plus metre-scale detail: lit with the face
// normals, every step riser facing away from the sun is a dark line and every riser facing it a
// bright one, which on gentle slopes reads as noisy contour lines and hard shadow bands. Where
// the voxel surface still follows the plan (hit within SMOOTH_DY0_M .. SMOOTH_DY1_M of the plan
// ground, so not dug, collapsed or built over) the face normal is blended towards the plan
// height field's smooth normal, the one the far terrain is lit with, so near and far agree.
// `p_vox` is the hit point in voxel units relative to the frame origin.
const SMOOTH_STRENGTH: f32 = 0.85;
const SMOOTH_DY0_M: f32 = 0.6;
const SMOOTH_DY1_M: f32 = 1.4;
const SMOOTH_LIFT_VOXELS: f32 = 3.0;

fn terrain_smooth_normal(p_vox: vec3<f32>, n: vec3<i32>) -> vec4<f32> {
    let nf = vec3<f32>(n);
    // No plan height field (a renderer without far terrain): nothing to smooth towards.
    if (n.y < 0 || frame.far_b.x <= 0.0) {
        return vec4<f32>(nf, 0.0);
    }
    let pw = p_vox * VOXEL_M + frame.far_origin.xyz;
    // The bilinear plan patch under the point (same nodes as `far_hw`): its height and gradient
    // from the four corner heights.
    let cs = frame.far_b.x;
    let u = pw.x / cs - 0.5;
    let v = pw.z / cs - 0.5;
    let fu = floor(u);
    let fv = floor(v);
    let f = vec2<f32>(u - fu, v - fv);
    let i = i32(fu);
    let j = i32(fv);
    let a = far_node(i, j).x;
    let b = far_node(i + 1, j).x;
    let c = far_node(i, j + 1).x;
    let e = far_node(i + 1, j + 1).x;
    let ground = mix(mix(a, b, f.x), mix(c, e, f.x), f.y);
    let w = SMOOTH_STRENGTH * (1.0 - smoothstep(SMOOTH_DY0_M, SMOOTH_DY1_M, abs(pw.y - ground)));
    if (w <= 0.0) {
        return vec4<f32>(nf, 0.0);
    }
    let dx = mix(b - a, e - c, f.y);
    let dz = mix(c - a, e - b, f.x);
    let plan_n = normalize(vec3<f32>(-dx, cs, -dz));
    return vec4<f32>(normalize(mix(nf, plan_n, w)), w);
}

fn gb_is_far(w: i32) -> bool {
    return (u32(w) & FAR_FLAG) != 0u;
}

fn gb_far_normal(g: vec4<i32>) -> vec3<f32> {
    return vec3<f32>(bitcast<f32>(g.x), bitcast<f32>(g.y), bitcast<f32>(g.z));
}

fn gb_is_dyn(w: i32) -> bool {
    return (u32(w) & DYN_FLAG) != 0u;
}

// Octahedral encoding of a unit vector into [-1, 1]^2.
fn oct_encode(n: vec3<f32>) -> vec2<f32> {
    let a = n / (abs(n.x) + abs(n.y) + abs(n.z));
    var e = a.xy;
    if (a.z < 0.0) {
        e = (vec2<f32>(1.0) - abs(a.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), a.xy >= vec2<f32>(0.0));
    }
    return e;
}

fn oct_decode(e: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) {
        let s = select(vec2<f32>(-1.0), vec2<f32>(1.0), n.xy >= vec2<f32>(0.0));
        n = vec3<f32>((vec2<f32>(1.0) - abs(n.yx)) * s, n.z);
    }
    return normalize(n);
}

// Surface normal of a dynamic box pixel.
fn gb_dyn_normal(g: vec4<i32>) -> vec3<f32> {
    return oct_decode(unpack2x16snorm(bitcast<u32>(g.x)));
}

// Albedo jitter factor of a dynamic box pixel (per voxel-sized cell of the box).
fn gb_dyn_jitter(g: vec4<i32>) -> f32 {
    return bitcast<f32>(g.y);
}


// First t in [ta, tb] where the ray is below max(terrain, water), EXACTLY, for a segment inside
// ONE dual cell (between four plan cell centres). Along a ray the bilinear patch is a quadratic
// in t, so the crossing is a quadratic root: no sampling, no missed grazing bumps (the saw-tooth
// silhouettes of a sampled march). Returns -1 for no hit.
fn hf_cell(o: vec3<f32>, d: vec3<f32>, ta: f32, tb: f32) -> f32 {
    let cs = frame.far_b.x;
    let pm = o + d * (0.5 * (ta + tb));
    let ij = vec2<i32>(floor(vec2<f32>(pm.x, pm.z) / cs - vec2<f32>(0.5)));
    // (surface, water) at the four nodes of the cell: bare ground near the camera (3D tree
    // proxies stand on it), blending into the canopy top with distance. far_max bounds the
    // canopy top, so the blend never rises above the cell bounds of the hierarchical march.
    let wc = far_canopy_weight(0.5 * (ta + tb));
    let n00 = far_node_cw(ij.x, ij.y, wc);
    let n10 = far_node_cw(ij.x + 1, ij.y, wc);
    let n01 = far_node_cw(ij.x, ij.y + 1, wc);
    let n11 = far_node_cw(ij.x + 1, ij.y + 1, wc);
    let p0 = o + d * ta;
    let s0 = p0.x / cs - 0.5 - f32(ij.x);
    let w0 = p0.z / cs - 0.5 - f32(ij.y);
    let a = d.x / cs;
    let b = d.z / cs;
    // H(s, w) = n00 + B s + C w + D s w; along the ray s = s0 + a tau, w = w0 + b tau.
    let bb = n10 - n00;
    let cc = n01 - n00;
    let dd = n11 - n10 - n01 + n00;
    let h0 = n00 + bb * s0 + cc * w0 + dd * (s0 * w0);
    let h1 = bb * a + cc * b + dd * (a * w0 + b * s0);
    let h2 = dd * (a * b);
    let len = tb - ta;
    var best = len + 1.0;
    for (var ch = 0; ch < 2; ch++) {
        let c0 = p0.y - h0[ch];
        if (c0 <= 0.0) {
            return ta;
        }
        let c1 = d.y - h1[ch];
        let c2 = -h2[ch];
        var tau = -1.0;
        if (abs(c2) < 1.0e-7) {
            if (c1 < 0.0) {
                tau = -c0 / c1;
            }
        } else {
            let disc = c1 * c1 - 4.0 * c2 * c0;
            if (disc >= 0.0) {
                let q = -0.5 * (c1 + select(-1.0, 1.0, c1 >= 0.0) * sqrt(disc));
                // Roots q / c2 and c0 / q; c0 > 0, so the first crossing is the smaller
                // non-negative one.
                let r1 = q / c2;
                let r2 = select(-1.0, c0 / q, abs(q) > 1.0e-30);
                if (r1 >= 0.0 && r2 >= 0.0) {
                    tau = min(r1, r2);
                } else if (r1 >= 0.0) {
                    tau = r1;
                } else if (r2 >= 0.0) {
                    tau = r2;
                }
            }
        }
        if (tau >= 0.0 && tau <= len) {
            best = min(best, tau);
        }
    }
    return select(-1.0, ta + best, best <= len);
}

const FAR_MAX_ITERATIONS: i32 = 384;

// Distance (voxels) at which the ray leaves the window box, or 0 if it does not cross it.
fn window_exit(o: vec3<f32>, d: vec3<f32>) -> f32 {
    let inv = safe_inv(d);
    let vdims = vec3<f32>(frame.chunk_dims.xyz) * 32.0;
    let ta = (vec3<f32>(0.0) - o) * inv;
    let tb = (vdims - o) * inv;
    let tlo = min(ta, tb);
    let thi = max(ta, tb);
    let t_enter = max(max(tlo.x, tlo.y), max(tlo.z, 0.0));
    let t_exit = min(min(thi.x, thi.y), thi.z);
    if (t_enter >= t_exit) {
        return 0.0;
    }
    return t_exit;
}

// First hit of the ray (world metres, unit d) with the height field in [t0, t1], or -1.
fn far_march(o: vec3<f32>, d: vec3<f32>, t0: f32, t1: f32) -> f32 {
    let cs = frame.far_b.x;
    let gmax = frame.far_b.w;
    var t = t0;
    if (o.y + d.y * t > gmax) {
        if (d.y >= 0.0) {
            return -1.0;
        }
        t = max(t, (gmax - o.y) / d.y);
    }
    let inv = safe_inv(d);
    let fwd = vec2<f32>(select(0.0, 1.0, d.x > 0.0), select(0.0, 1.0, d.z > 0.0));
    let levels = i32(frame.far_a.z);
    let nodes = vec2<i32>(i32(frame.far_a.x), i32(frame.far_a.y));
    var lvl = min(3, levels - 1);
    for (var it = 0; it < FAR_MAX_ITERATIONS; it++) {
        if (t >= t1) {
            break;
        }
        let p = o + d * t;
        // Dual cell: node coordinate s = x / cs + 0.5, cell k = floor(s); level L covers 2^L cells.
        let k = vec2<i32>(floor(vec2<f32>(p.x, p.z) / cs + vec2<f32>(0.5)));
        let sh = u32(lvl);
        let kl = vec2<i32>(k.x >> sh, k.y >> sh);
        let size = f32(1u << sh);
        let sb = (vec2<f32>(kl) + fwd) * size;
        let xb = (sb - vec2<f32>(0.5)) * cs;
        let tn = (xb - vec2<f32>(o.x, o.z)) * vec2<f32>(inv.x, inv.z);
        var t_exit = min(tn.x, tn.y);
        if (t_exit <= t) {
            t_exit = t + 0.01;
        }
        t_exit = min(t_exit, t1);
        // Level dimensions: ceil((nodes + 1) / 2^L).
        let lw = ((nodes.x + 1) + (1 << sh) - 1) >> sh;
        let lh = ((nodes.y + 1) + (1 << sh) - 1) >> sh;
        let off = frame.far_levels[sh >> 2u][sh & 3u];
        let mx = far_max[off + u32(clamp(kl.y, 0, lh - 1) * lw + clamp(kl.x, 0, lw - 1))];
        let y_out = o.y + d.y * t_exit;
        if (min(p.y, y_out) > mx) {
            t = t_exit + 0.01;
            lvl = min(lvl + 1, levels - 1);
        } else if (lvl > 0) {
            lvl -= 1;
        } else {
            let th = hf_cell(o, d, t, t_exit);
            if (th >= 0.0) {
                return th;
            }
            t = t_exit + 0.01;
        }
    }
    return -1.0;
}


// Longest sun shadow cast by the far terrain (metres along the ray).
const FAR_SHADOW_MAX_M: f32 = 1500.0;

// Does the far terrain (the plan height field outside the voxel window) block the ray from
// `o_vox` (voxels, window space) in direction `d`? The part inside the window is the caller's
// job (`trace`); the march starts where the ray leaves the window.
fn far_shadow_hit(o_vox: vec3<f32>, d: vec3<f32>) -> bool {
    if ((frame.win_wrap.w & 1u) == 0u) {
        return false;
    }
    let o_w = o_vox * VOXEL_M + frame.far_origin.xyz;
    let t0 = window_exit(o_vox, d) * VOXEL_M;
    return far_march(o_w, d, t0, FAR_SHADOW_MAX_M) >= 0.0;
}

// Albedo of the height field at world position `p` (metres): the surface colours of the four
// plan cells around it blended bilinearly, times a smooth per-cell brightness variation, so the
// far field shows neither square colour blocks nor flat colour.
const FAR_VARIATION: f32 = 0.08;

// Cubic B-spline weights of the four nodes around fractional position f.
fn bspline_w(f: f32) -> vec4<f32> {
    let g = 1.0 - f;
    return vec4<f32>(g * g * g, 3.0 * f * f * f - 6.0 * f * f + 4.0, 3.0 * g * g * g - 6.0 * g * g + 4.0, f * f * f) / 6.0;
}

// Smooth colour of the far terrain: a 4 x 4 cubic B-spline over the coarse nodes, so material
// ids that jump across steep strata blend over several cells instead of sawtoothing.
fn far_albedo(p: vec3<f32>) -> vec3<f32> {
    let cs = frame.far_b.x;
    let u = p.x / cs - 0.5;
    let v = p.z / cs - 0.5;
    let fu = floor(u);
    let fv = floor(v);
    let i = i32(fu);
    let j = i32(fv);
    let wx = bspline_w(u - fu);
    let wy = bspline_w(v - fv);
    var acc = vec3<f32>(0.0);
    var var_acc = 0.0;
    for (var k = 0; k < 16; k++) {
        let o = vec2<i32>(k & 3, k >> 2);
        let w = wx[o.x] * wy[o.y];
        let n = vec2<i32>(i + o.x - 1, j + o.y - 1);
        let node = far_node(n.x, n.y);
        acc += w * materials[u32(node.z)].albedo_flags.rgb;
        var_acc += w * hash3(vec3<i32>(n.x, n.y, 17));
    }
    return acc * (1.0 + (var_acc - 0.5) * 2.0 * FAR_VARIATION);
}


// ---------------------------------------------------------------------------------------------
// Dynamic boxes (shared by dynamic_bounds.wgsl and dynamic.wgsl).

struct DynBox {
    // xyz: centre in voxels (volume-relative), w: bit cast material id.
    center_mat: vec4<f32>,
    // xyz: half extents in voxels, w: bit cast stable box id.
    half_id: vec4<f32>,
    // Orientation quaternion (x, y, z, w), local to world.
    rot: vec4<f32>,
    // xyz: centre displacement since the previous frame in voxels, w: sin of the rotation angle
    // since the previous frame.
    motion: vec4<f32>,
    // xyz: unit axis of that rotation (world space), w: its cosine.
    spin: vec4<f32>,
}

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn quat_rotate_inv(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return quat_rotate(vec4<f32>(-q.xyz, q.w), v);
}

// Boxes closer than this along the view axis (voxels) count as crossing the near plane.
const DYN_NEAR_VOXELS: f32 = 0.25;
// Slack around the projected bounds, in pixels per side (covers float rounding only: the jitter
// is applied exactly).
const DYN_BOUNDS_SLACK_PX: f32 = 0.25;

// Screen bounds of a box in NDC as (lo.x, lo.y, hi.x, hi.y) for the jittered primary rays, or an
// empty rectangle (lo > hi) when the box cannot be seen. Projection written from the columns of
// inv_view_proj (right * tan_x, up * tan_y, forward): z = distance along forward and
// ndc = (dot(rel, col0) / |col0|^2, dot(rel, col1) / |col1|^2) / z.
fn dyn_bounds(b: DynBox) -> vec4<f32> {
    let c0 = frame.inv_view_proj[0].xyz;
    let c1 = frame.inv_view_proj[1].xyz;
    let fwd = frame.inv_view_proj[2].xyz;
    let k0 = c0 / dot(c0, c0);
    let k1 = c1 / dot(c1, c1);
    let base = b.center_mat.xyz - frame.camera_pos.xyz;
    // Box axes in world space (columns of the rotation), scaled by the half extents.
    let ax = quat_rotate(b.rot, vec3<f32>(b.half_id.x, 0.0, 0.0));
    let ay = quat_rotate(b.rot, vec3<f32>(0.0, b.half_id.y, 0.0));
    let az = quat_rotate(b.rot, vec3<f32>(0.0, 0.0, b.half_id.z));
    var lo = vec2<f32>(1.0e9);
    var hi = vec2<f32>(-1.0e9);
    var n_front = 0u;
    for (var c = 0u; c < 8u; c++) {
        let sx = f32(c & 1u) * 2.0 - 1.0;
        let sy = f32((c >> 1u) & 1u) * 2.0 - 1.0;
        let sz = f32((c >> 2u) & 1u) * 2.0 - 1.0;
        let rel = base + ax * sx + ay * sy + az * sz;
        let z = dot(rel, fwd);
        if (z > DYN_NEAR_VOXELS) {
            let ndc = vec2<f32>(dot(rel, k0), dot(rel, k1)) / z;
            lo = min(lo, ndc);
            hi = max(hi, ndc);
            n_front++;
        }
    }
    if (n_front == 0u) {
        return vec4<f32>(1.0, 1.0, -1.0, -1.0);
    }
    let px = 2.0 / vec2<f32>(frame.screen.xy);
    if (n_front < 8u) {
        // Crossing the near plane: the projected corners are not a bound; cover the screen.
        lo = vec2<f32>(-1.0);
        hi = vec2<f32>(1.0);
    } else {
        // The primary rays are jittered by `frame.jitter` pixels; shift the geometry the opposite
        // way so that the rasteriser's pixel centres see exactly the jittered rays.
        let shift = vec2<f32>(-frame.jitter.x, frame.jitter.y) * px;
        lo += shift - px * DYN_BOUNDS_SLACK_PX;
        hi += shift + px * DYN_BOUNDS_SLACK_PX;
    }
    if (hi.x < -1.0 || lo.x > 1.0 || hi.y < -1.0 || lo.y > 1.0) {
        return vec4<f32>(1.0, 1.0, -1.0, -1.0);
    }
    return vec4<f32>(clamp(lo, vec2<f32>(-1.0), vec2<f32>(1.0)), clamp(hi, vec2<f32>(-1.0), vec2<f32>(1.0)));
}

// Light constants and tone curve shared by the lighting and smoke passes.
const SUN_COLOR: vec3<f32> = vec3<f32>(1.0, 0.93, 0.80);
const SKY_HORIZON: vec3<f32> = vec3<f32>(0.62, 0.76, 0.93);
const SKY_ZENITH: vec3<f32> = vec3<f32>(0.10, 0.26, 0.64);
// Irradiance (as radiance of a white Lambertian surface) from the whole sky onto an upward
// facing surface: the cosine-weighted mean of the sky gradient above. A surface facing sideways
// sees half of it; the other half of its hemisphere sees the ground.
const SKY_IRRADIANCE_UP: vec3<f32> = vec3<f32>(0.45, 0.60, 0.85);
// Mean albedo of the terrain seen as a bounce light source below the horizon.
const GROUND_ALBEDO: vec3<f32> = vec3<f32>(0.22, 0.19, 0.15);

// The sky dome is displayed at this fraction of its radiance. The default exposure is raised so
// that dim terrain albedo and ambient-only faces clear the toe of the tone curve; this keeps the
// visible sky from washing out. (Ambient light uses SKY_IRRADIANCE_UP, unscaled.)
const SKY_DISPLAY_SCALE: f32 = 0.62;

// Day and night: `frame.lod_mid.w` is 1 with the sun well above the horizon and falls smoothly to
// 0 below it; the sky and the ambient light fall to NIGHT_FLOOR of their day value (starlight
// and moon), so the terrain still reads faintly. The sun's own light is switched off with the
// same horizon fade on the CPU (`frame.sun_dir.w`).
const NIGHT_FLOOR: f32 = 0.1;

fn night_scale() -> f32 {
    return mix(NIGHT_FLOOR, 1.0, frame.lod_mid.w);
}

fn sky_base(dir: vec3<f32>) -> vec3<f32> {
    let up = clamp(dir.y, 0.0, 1.0);
    let sun = frame.sun_dir.xyz;
    let sunset = (1.0 - smoothstep(0.02, 0.36, sun.y)) * smoothstep(-0.08, 0.04, sun.y);
    let sd = max(dot(dir, sun), 0.0);
    let horizon_band = pow(1.0 - up, 3.0);

    var zenith = mix(SKY_ZENITH, vec3<f32>(0.14, 0.22, 0.44), sunset * 0.65);
    var horizon = mix(SKY_HORIZON, vec3<f32>(0.88, 0.56, 0.38), sunset * 0.60);
    var col = mix(horizon, zenith, pow(up, 0.5));
    // Warm Mie forward-scatter glow near the sun, strongest near the horizon at golden hour.
    let mie = pow(sd, 5.0) * (0.14 + 0.55 * sunset) * (0.35 + 0.65 * horizon_band);
    col += vec3<f32>(1.15, 0.68, 0.34) * mie;
    col = mix(col, horizon * 0.45, clamp(-dir.y * 3.0, 0.0, 1.0));
    return col * (SKY_DISPLAY_SCALE * night_scale());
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

