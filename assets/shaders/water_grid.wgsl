// Hydro grid access shared by the water block pass (water_blocks.wgsl), the water functions
// (water.wgsl, included by the lighting pass) and the GPU test.
//
// The grid is the scrolling hydro window of cw_sim_hydro: one slot per cell of 0.4 m, toroidal
// addressing (slot of local cell (x, z) = ((z + origin_slot.z) % n) * n + (x + origin_slot.x) % n).
// Cell centres are the nodes of a bilinear field: node i of the window sits at x = (i + 0.5) cs.
// "Level" is ground + water depth in metres (world y); the water surface is the bilinear level
// field, and a point is wet where the bilinear depth is positive.
//
// Steps: the bilinear blend is a fair picture of the surface only where the water is continuous
// between two cell centres. Across a step in the ground far taller than the water on it (a rain
// film on a 10 m wall, a pond at the foot of a cliff) the blend is a wall-high sloped sheet that
// no water forms, so such corners are cut (see `w_cut`): the patch takes the lower side's water
// there, the pool runs flat to the step and the voxels of the step hide the rest. Water that
// really falls over a step carries discharge through the face and keeps the blend.

struct WaterParams {
    // x: cells per side, y, z: slot (x, z) of local cell (0, 0), w: 1 when a grid is bound.
    info: vec4<u32>,
    // x: cell size (m), y: blocks per side (8 x 8 patches), z: time (s), w: rain intensity 0..1.
    geom: vec4<f32>,
    // xz: world position (m) of the minimum corner of local cell (0, 0). yw: unused.
    origin: vec4<f32>,
    // xz: camera position relative to the origin (m), y: camera height (world m).
    cam: vec4<f32>,
}

@group(2) @binding(0) var<uniform> wp: WaterParams;
// Per slot: ground height in um (x) and water depth in HU = um of depth (y).
@group(2) @binding(1) var<storage, read> w_gd: array<vec2<i32>>;
// Flow: per slot qx, qz (f32 bits, m^2/s, east and south face of the cell), then HU moved.
@group(2) @binding(2) var<storage, read> w_flux: array<vec4<i32>>;

const W_UM: f32 = 1.0e-6;

fn w_wrap(i: u32) -> u32 {
    // i < 2 n: one conditional subtraction instead of a division.
    return select(i, i - wp.info.x, i >= wp.info.x);
}

fn w_slot(lx: i32, lz: i32) -> u32 {
    let n = i32(wp.info.x);
    let x = u32(clamp(lx, 0, n - 1));
    let z = u32(clamp(lz, 0, n - 1));
    return w_wrap(z + wp.info.z) * wp.info.x + w_wrap(x + wp.info.y);
}

// (ground height, water depth) in metres of local cell (i, j); indices clamp to the window.
fn w_node(i: i32, j: i32) -> vec2<f32> {
    let g = w_gd[w_slot(i, j)];
    return vec2<f32>(f32(g.x), f32(g.y)) * W_UM;
}

// Step cut (see the header). An edge between two cell centres is continuous water when the
// higher ground stands less than W_STEP_DEPTH_RATIO times the water on it above the water level
// of the lower side, give or take W_STEP_FREE_M (fully cut W_STEP_FREE_M later), or when the
// discharge through the face is that of a fall (from W_FALL_Q0 to W_FALL_Q1).
//
// Scales: natural ground steps up to 0.3 m between 0.4 m cells (37 degrees) always blend, as
// before. A rain film off a placed wall carries ~1e-4 m^2/s (40 mm/h over a 10 m^2 top, 0.1 l/s,
// shed over a few metres of edge); a mountain stream or a river over a ledge carries 0.05 to
// 5 m^2/s, so 3 to 15 l/s per metre of edge separates the two with margin either side.
const W_STEP_FREE_M: f32 = 0.3;
const W_STEP_DEPTH_RATIO: f32 = 4.0;
const W_FALL_Q0: f32 = 0.003;
const W_FALL_Q1: f32 = 0.015;

// The four corners (ground, depth in metres) of the bilinear patch between the cell centres
// (i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1).
struct WQuad {
    a: vec2<f32>,
    b: vec2<f32>,
    c: vec2<f32>,
    d: vec2<f32>,
}

fn w_quad_raw(i: i32, j: i32) -> WQuad {
    return WQuad(w_node(i, j), w_node(i + 1, j), w_node(i, j + 1), w_node(i + 1, j + 1));
}

// Whether any edge of the patch can be cut: cheap test on the ground range alone.
fn w_quad_stepped(q: WQuad) -> bool {
    let lo = min(min(q.a.x, q.b.x), min(q.c.x, q.d.x));
    let hi = max(max(q.a.x, q.b.x), max(q.c.x, q.d.x));
    return hi - lo > W_STEP_FREE_M;
}

// Continuity 0..1 of the water across the edge between nodes p and q with face discharge `qf`.
fn w_edge_link(p: vec2<f32>, q: vec2<f32>, qf: f32) -> f32 {
    let p_high = p.x >= q.x;
    let high = select(q, p, p_high);
    let low = select(p, q, p_high);
    // Height of the higher ground above the water level of the lower side.
    let exposed = high.x - (low.x + low.y);
    let excess = exposed - W_STEP_DEPTH_RATIO * high.y;
    let by_depth = 1.0 - smoothstep(W_STEP_FREE_M, 2.0 * W_STEP_FREE_M, excess);
    let by_flux = smoothstep(W_FALL_Q0, W_FALL_Q1, abs(qf));
    return max(by_depth, by_flux);
}

// The patch (i, j) with its corners cut across tall dry-ish steps: each corner is pulled towards
// the corner of the lowest water level by how poorly it is linked to it through the patch edges
// (the better of the two ways round). Levels only go down, so a max-level bound of the raw
// nodes stays a bound.
fn w_cut(q: WQuad, i: i32, j: i32) -> WQuad {
    if (!w_quad_stepped(q)) {
        return q;
    }
    let f00 = w_flux[w_slot(i, j)];
    // Edges round the patch a - b - d - c - a.
    let e_ab = w_edge_link(q.a, q.b, bitcast<f32>(f00.x));
    let e_bd = w_edge_link(q.b, q.d, bitcast<f32>(w_flux[w_slot(i + 1, j)].y));
    let e_dc = w_edge_link(q.d, q.c, bitcast<f32>(w_flux[w_slot(i, j + 1)].x));
    let e_ca = w_edge_link(q.c, q.a, bitcast<f32>(f00.y));
    // Link of each pair of corners: the better of the two ways round (plain registers, no
    // indexed arrays, which spill on Metal).
    let l_ab = max(e_ab, min(e_bd, min(e_dc, e_ca)));
    let l_bd = max(e_bd, min(e_dc, min(e_ca, e_ab)));
    let l_dc = max(e_dc, min(e_ca, min(e_ab, e_bd)));
    let l_ca = max(e_ca, min(e_ab, min(e_bd, e_dc)));
    let l_ad = max(min(e_ab, e_bd), min(e_dc, e_ca));
    let l_bc = max(min(e_bd, e_dc), min(e_ca, e_ab));
    // One-hot of the corner with the lowest water level (a, b, d, c).
    let lv = vec4<f32>(q.a.x + q.a.y, q.b.x + q.b.y, q.d.x + q.d.y, q.c.x + q.c.y);
    let lo = min(min(lv.x, lv.y), min(lv.z, lv.w));
    var oh = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (lv.x == lo) {
        oh = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    } else if (lv.y == lo) {
        oh = vec4<f32>(0.0, 1.0, 0.0, 0.0);
    } else if (lv.z == lo) {
        oh = vec4<f32>(0.0, 0.0, 1.0, 0.0);
    }
    let nr = q.a * oh.x + q.b * oh.y + q.d * oh.z + q.c * oh.w;
    let w_a = dot(oh, vec4<f32>(1.0, l_ab, l_ad, l_ca));
    let w_b = dot(oh, vec4<f32>(l_ab, 1.0, l_bd, l_bc));
    let w_d = dot(oh, vec4<f32>(l_ad, l_bd, 1.0, l_dc));
    let w_c = dot(oh, vec4<f32>(l_ca, l_bc, l_dc, 1.0));
    return WQuad(mix(nr, q.a, w_a), mix(nr, q.b, w_b), mix(nr, q.c, w_c), mix(nr, q.d, w_d));
}

// The patch (i, j) as drawn.
fn w_quad(i: i32, j: i32) -> WQuad {
    return w_cut(w_quad_raw(i, j), i, j);
}

// Bilinear (level, depth) of a patch at the fractions `f` (0..1 from corner a).
fn w_quad_eval(q: WQuad, f: vec2<f32>) -> vec2<f32> {
    let g = mix(mix(q.a, q.b, f.x), mix(q.c, q.d, f.x), f.y);
    return vec2<f32>(g.x + g.y, g.y);
}

// Water thinner than this is not drawn (the voxel ground shows through).
const W_DEPTH_MIN_M: f32 = 0.002;

// The patch (as drawn) under hydro-local (x, z) metres and the fractions of the point in it.
struct WPatchAt {
    q: WQuad,
    f: vec2<f32>,
}

fn w_patch_at(x: f32, z: f32) -> WPatchAt {
    let cs = wp.geom.x;
    let u = x / cs - 0.5;
    let v = z / cs - 0.5;
    let fu = floor(u);
    let fv = floor(v);
    return WPatchAt(w_quad(i32(fu), i32(fv)), vec2<f32>(u - fu, v - fv));
}

// Bilinear water level (x) and depth (y) at hydro-local (x, z) metres, steps cut.
fn w_bilinear(x: f32, z: f32) -> vec2<f32> {
    let p = w_patch_at(x, z);
    return w_quad_eval(p.q, p.f);
}

// Max-level grids: level 1 has one entry per block of 8 x 8 patches (nb per side), level 2 one
// per 8 x 8 blocks (nb2 per side), stored after it; the last entry says whether the camera is
// under water (1) or not (0).
fn w_nb2() -> i32 {
    return (i32(wp.geom.y) + 7) / 8;
}

fn w_l2_offset() -> u32 {
    return u32(wp.geom.y) * u32(wp.geom.y);
}

fn w_cam_offset() -> u32 {
    let nb2 = u32(w_nb2());
    return w_l2_offset() + nb2 * nb2;
}

