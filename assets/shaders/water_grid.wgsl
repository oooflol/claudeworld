// Hydro grid access shared by the water block pass (water_blocks.wgsl), the water functions
// (water.wgsl, included by the lighting pass) and the GPU test.
//
// The grid is the scrolling hydro window of cw_sim_hydro: one slot per cell of 0.4 m, toroidal
// addressing (slot of local cell (x, z) = ((z + origin_slot.z) % n) * n + (x + origin_slot.x) % n).
// Cell centres are the nodes of a bilinear field: node i of the window sits at x = (i + 0.5) cs.
// "Level" is ground + water depth in metres (world y); the water surface is the bilinear level
// field, and a point is wet where the bilinear depth is positive.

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

// Water thinner than this is not drawn (the voxel ground shows through).
const W_DEPTH_MIN_M: f32 = 0.002;

// Bilinear water level (x) and depth (y) at hydro-local (x, z) metres.
fn w_bilinear(x: f32, z: f32) -> vec2<f32> {
    let cs = wp.geom.x;
    let u = x / cs - 0.5;
    let v = z / cs - 0.5;
    let fu = floor(u);
    let fv = floor(v);
    let i = i32(fu);
    let j = i32(fv);
    let f = vec2<f32>(u - fu, v - fv);
    let a = w_node(i, j);
    let b = w_node(i + 1, j);
    let c = w_node(i, j + 1);
    let d = w_node(i + 1, j + 1);
    let g = mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
    return vec2<f32>(g.x + g.y, g.y);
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

