// Sediment kernels of the hydro window (cw_sim_hydro, task C of M4). They share the buffers of
// `hydro.wgsl` and its `Params` block (keep the two declarations in sync).
//
// Units. Sediment is counted in BU = 1 um of bulk bed material over one 0.4 m cell = 1.6e-7 m^3
// (the same number as the water depth in HU and as a ground height change in um, so eroding `e`
// BU lowers the ground by `e` um). A voxel is 6250 BU. Per cell and sediment channel (one per
// granular material, at most 8) the state is
//   S  suspended sediment in BU (u32, advected with the water),
//   P  pending bed change in BU (i32): positive = deposited, not yet a voxel; negative = eroded,
//      the voxel is still in the world.
// `S + P` only changes by transport; the ground height of a cell is the voxel mean plus the
// debts of the CPU plus `sum P`, so the bed moves smoothly while whole voxels are added and
// removed by the CPU later (a budgeted queue; see `hydro.rs`).
//
// Memory: one buffer holds the two ping-pong halves of S and the pending bed: vec4 index
// `half * n * n * 2 + slot * 2 + (channel >> 2)` for S (`half` = 0 or 1, `P.sed_cur` is the one
// that holds the truth), `2 * n * n * 2 + slot * 2 + (channel >> 2)` for P (bitcast to i32).
//
// Tiles: the kernels work on tiles of 16 x 16 local cells like `hydro.wgsl`. A tile is processed
// when it moves water (bit 0 of its state) or holds sediment (bit 3). Both halves of an
// unprocessed tile are zero; a processed tile writes the half it writes entirely, and keeps bit 3
// until both halves are zero (so the stale half is cleaned).

struct Params {
    n: u32,
    origin_x: u32,
    origin_z: u32,
    tick: u32,
    dt: f32,
    tick_dt: f32,
    manning_n: f32,
    gravity: f32,
    cell_len_m: f32,
    q_to_w: f32,
    hu_m3: f32,
    h_min_um: i32,
    rain_um: f32,
    evap_um: f32,
    seed: u32,
    n_updates: u32,
    gather_base: u32,
    mode: u32,
    minimap_dim: u32,
    force_active: u32,
    wave_cap_m: f32,
    tiles: u32,
    sed_on: u32,
    sed_ch: u32,
    sed_cur: u32,
    sed_pad0: u32,
    sed_pad1: u32,
    sed_pad2: u32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> gd: array<vec2<i32>>;
@group(0) @binding(2) var<storage, read_write> flux: array<vec4<i32>>;
@group(0) @binding(3) var<storage, read_write> soilw: array<u32>;
@group(0) @binding(4) var<storage, read_write> soilp: array<vec4<u32>>;
@group(0) @binding(11) var<storage, read_write> outv: array<vec4<i32>>;
@group(0) @binding(13) var<storage, read_write> tile_state: array<atomic<u32>>;
@group(0) @binding(16) var<storage, read_write> sedv: array<vec4<u32>>;
// Sediment that crossed the border: per channel, the low and high 16 bits of the sum of what
// left (words 0..16) and of what was fed in at the margin of the window (words 16..32).
@group(0) @binding(17) var<storage, read_write> border: array<atomic<u32>>;
// Whole voxels of bed change per cell, one nibble per channel (tile-major: tile * 256 + cell in
// the tile).
@group(0) @binding(18) var<storage, read_write> commit: array<u32>;
// Per channel three vec4: (d, s - 1, w_s, theta_c), (1 - porosity, sqrt((s - 1) g d^3), active,
// tan(angle of repose)) and (tau_c, k_d, 0, 0) with the critical shear stress in Pa and k_d =
// 0.2 tau_c^-0.5 cm3/(N s) in m3/(N s).
@group(0) @binding(19) var<storage, read_write> tab: array<vec4<f32>>;
@group(0) @binding(20) var<storage, read_write> sat8: array<u32>;
@group(0) @binding(21) var<storage, read_write> exit_sums: array<atomic<u32>>;
@group(0) @binding(22) var<storage, read_write> updates: array<u32>;

const TILE: u32 = 16u;
// Root cohesion of the cell (M7a task D): 7 bits (bits 1..7) of the cell flags in steps of
// 200 Pa, which add `ROOT_TAU_STEP_PA` of critical shear stress each (0.001 Pa per Pa of
// cohesion: 10 kPa of roots add 10 Pa; keep in sync with `sediment::ROOT_TAU_PER_PA`).
const ROOT_SHIFT: u32 = 1u;
const ROOT_MASK: u32 = 127u;
const ROOT_TAU_STEP_PA: f32 = 0.2;
const UPD_WORDS: u32 = 12u;
const UPD_INIT: u32 = 1u;
const UPD_STATIC: u32 = 2u;
const FLAG_BLOCKED: u32 = 1u;
const VOXEL_BU: i32 = 6250;
const MAX_COMMIT: i32 = 7;
// Water below this depth (um) deposits all its sediment (a film settles everything within one
// tick), and nothing erodes under less than ERODE_MIN_DEPTH_UM: below a centimetre the flow is a
// film or rill whose depth-averaged Manning shear is not representative.
const SETTLE_DEPTH_UM: i32 = 1000;
const ERODE_MIN_DEPTH_UM: i32 = 10000;
// Largest equilibrium concentration of solids by volume (hyperconcentrated flow, Wan & Wang
// 1994, begins at about 0.1 to 0.2).
const C_MAX: f32 = 0.1;
// Meyer-Peter and Mueller (1948) coefficient and exponent of q_s = 8 (theta - theta_c)^1.5 ...
const MPM_COEFF: f32 = 8.0;
// Cells at the border of the window in which the bed is left alone and the water entering
// carries the equilibrium load of the cell: a river that enters with clear water would otherwise
// scour a pit at the border (clear-water scour), which is an artefact of the window, not of the
// river. The load fed in is counted (`border` words 16..32).
const MARGIN_CELLS: i32 = 2;
// Erosion never digs a cell deeper below its lowest neighbour than the repose slope of its
// surface material allows over one cell: tan(angle_of_repose) * cell length (the channel table
// holds the tangent, `tab[3 c + 1].w`). Without it a fast flow bores a well one cell wide and the
// water falls into it at 20 m/s; in nature the walls of such a hole avalanche as fast as it
// deepens.

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn hash3(a: u32, b: u32, c: u32) -> u32 {
    return pcg(a ^ pcg(b ^ pcg(c)));
}

// Unbiased integer rounding of a non-negative expected value.
fn dither(x: f32, h: u32) -> u32 {
    return u32(floor(x + f32(h >> 8u) * (1.0 / 16777216.0)));
}

fn slot_i(lx: i32, lz: i32) -> u32 {
    let n = i32(P.n);
    var sx = lx + i32(P.origin_x);
    if (sx >= n) { sx = sx - n; }
    var sz = lz + i32(P.origin_z);
    if (sz >= n) { sz = sz - n; }
    return u32(sz) * P.n + u32(sx);
}

fn n2v() -> u32 {
    return P.n * P.n * 2u;
}

// Ground height (um) that face erosion has taken from a cell and `sed_erode` has not yet applied
// to its ground height (a cell's pending bed already includes it): the x component of one vec4
// per slot in a fourth region of the sediment buffer (after the two halves of S and P).
fn facedrop_get(slot: u32) -> i32 {
    return bitcast<i32>(sedv[3u * n2v() + slot].x);
}

fn facedrop_set(slot: u32, v: i32) {
    sedv[3u * n2v() + slot] = vec4<u32>(bitcast<u32>(v), 0u, 0u, 0u);
}

var<workgroup> wg_word: u32;
var<workgroup> wg_any: atomic<u32>;
var<workgroup> wg_count: atomic<u32>;
var<workgroup> wg_near: u32;

// Reads the state word of the tile of this workgroup uniformly (all invocations must call it).
fn tile_word(tid: u32, t: u32) -> u32 {
    if (tid == 0u) {
        wg_word = atomicLoad(&tile_state[t]);
        atomicStore(&wg_any, 0u);
        atomicStore(&wg_count, 0u);
    }
    workgroupBarrier();
    return workgroupUniformLoad(&wg_word);
}

// ---------------------------------------------------------------------------------------------
// Advection: the sediment follows the water volume that each cell sends through its four faces.
// A cell that sends `a` HU out of `D` HU sends the fraction a / D of every channel's S; the
// four amounts come from a sequential minimum (so they never add up to more than S) and are
// computed once per sending cell, staged in workgroup memory, and read by its neighbours.

const HALO: u32 = 18u;
const HALO_CELLS: u32 = 324u;
// sent amounts: index cell * 4 + face (west, east, north, south), four channels per vec4
var<workgroup> sent: array<vec4<u32>, 1296>;

fn split(s: u32, depth: i32, o: vec4<i32>) -> vec4<u32> {
    if (s == 0u || depth <= 0) { return vec4<u32>(0u); }
    let inv = 1.0 / f32(depth);
    let fs = f32(s);
    var rest = s;
    let a = min(u32(floor(fs * (f32(max(o.x, 0)) * inv))), rest);
    rest = rest - a;
    let b = min(u32(floor(fs * (f32(max(o.y, 0)) * inv))), rest);
    rest = rest - b;
    let c = min(u32(floor(fs * (f32(max(o.z, 0)) * inv))), rest);
    rest = rest - c;
    let d = min(u32(floor(fs * (f32(max(o.w, 0)) * inv))), rest);
    return vec4<u32>(a, b, c, d);
}

@compute @workgroup_size(16, 16)
fn sed_advect(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let t = wid.y * P.tiles + wid.x;
    let word = tile_word(tid, t);
    if ((word & 9u) == 0u) { return; }
    let n = i32(P.n);
    let bx = i32(wid.x * TILE);
    let bz = i32(wid.y * TILE);
    let src = P.sed_cur * n2v();
    let dst = (1u - P.sed_cur) * n2v();
    let lx = bx + i32(lid.x);
    let lz = bz + i32(lid.y);
    let inside = lx < n && lz < n;
    let c0 = (lid.y + 1u) * HALO + lid.x + 1u;
    for (var g = 0u; g < 2u; g = g + 1u) {
        if (g * 4u >= P.sed_ch) { break; }
        // Phase 1: what every cell of the tile and its halo sends.
        for (var k = tid; k < HALO_CELLS; k = k + 256u) {
            let hx = bx + i32(k % HALO) - 1;
            let hz = bz + i32(k / HALO) - 1;
            var w = vec4<u32>(0u);
            var e = vec4<u32>(0u);
            var no = vec4<u32>(0u);
            var so = vec4<u32>(0u);
            if (hx >= 0 && hz >= 0 && hx < n && hz < n) {
                let s = slot_i(hx, hz);
                let depth = gd[s].y;
                let o = outv[s];
                let sv = sedv[src + s * 2u + g];
                for (var c = 0u; c < 4u; c = c + 1u) {
                    let r = split(sv[c], depth, o);
                    w[c] = r.x;
                    e[c] = r.y;
                    no[c] = r.z;
                    so[c] = r.w;
                }
            }
            sent[k * 4u] = w;
            sent[k * 4u + 1u] = e;
            sent[k * 4u + 2u] = no;
            sent[k * 4u + 3u] = so;
        }
        workgroupBarrier();
        // Phase 2: new state of the cell.
        if (inside) {
            let s = slot_i(lx, lz);
            let old = sedv[src + s * 2u + g];
            let mine = sent[c0 * 4u] + sent[c0 * 4u + 1u] + sent[c0 * 4u + 2u] + sent[c0 * 4u + 3u];
            let inc = sent[(c0 - 1u) * 4u + 1u] + sent[(c0 + 1u) * 4u]
                + sent[(c0 - HALO) * 4u + 3u] + sent[(c0 + HALO) * 4u + 2u];
            let nv = old - mine + inc;
            sedv[dst + s * 2u + g] = nv;
            if (any(old != vec4<u32>(0u)) || any(nv != vec4<u32>(0u))) {
                atomicOr(&wg_any, 1u);
            }
            // Sediment that leaves through the border of the window.
            var out_w = vec4<u32>(0u);
            if (lx == 0) { out_w = out_w + sent[c0 * 4u]; }
            var out_e = vec4<u32>(0u);
            if (lx == n - 1) { out_e = sent[c0 * 4u + 1u]; }
            var out_n = vec4<u32>(0u);
            if (lz == 0) { out_n = sent[c0 * 4u + 2u]; }
            var out_s = vec4<u32>(0u);
            if (lz == n - 1) { out_s = sent[c0 * 4u + 3u]; }
            let leave = out_w + out_e + out_n + out_s;
            if (any(leave != vec4<u32>(0u))) {
                for (var c = 0u; c < 4u; c = c + 1u) {
                    let ch = g * 4u + c;
                    atomicAdd(&border[ch * 2u], leave[c] & 0xFFFFu);
                    atomicAdd(&border[ch * 2u + 1u], leave[c] >> 16u);
                }
            }
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        atomicAnd(&tile_state[t], 0xFFFFFFF7u);
        if (atomicLoad(&wg_any) != 0u) {
            atomicOr(&tile_state[t], 8u);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Face erosion (toe erosion of banks), once per tick before `sed_erode`.
//
// A soil cell C whose neighbour N holds water (deeper than ERODE_MIN_DEPTH_UM) and lies lower
// loses material from its own face at the excess-shear rate of Partheniades (1965) in the form of
// Hanson and Simon (2001),
//   E = k_d (tau - tau_c)            [m/s retreat of the face],  k_d = 0.2 tau_c^-0.5 cm3/(N s),
// with tau the Manning bed shear of the wet neighbour (the same formula as for the bed) and
// tau_c the critical shear stress of the surface material of C (table entry 2 of the channel).
// The face is the part of the step that is under water, f = min(h_N, ground_C - ground_N), and
// as wide as the cell, so per tick
//   e = E f l dt / HU_M3   (BU),
// rounded with the hash dither (unbiased). The eroded material is C's surface channel: it is
// taken from the pending bed of C and enters the suspended load of N, in the same tick and in
// the same amount: both cells compute the amount `face_amount(C, direction)` from the same
// inputs (ground, depth and flux are not written by this kernel), each writing only its own
// state, so no atomics are needed and the sum S + P is exactly unchanged. The ground height of C
// follows through `facedrop`, which `sed_erode` applies on the turn of the cell.
// Erosion stops when C has been lowered to the ground of N (e <= ground_C - ground_N). The
// voxels that follow from it are removed from the toe of the face by the CPU (see
// `apply_bed_debt`); the granular simulation drops what is left unsupported.

const RHO_WATER: f32 = 1000.0;

struct FaceE {
    // expected BU this tick
    expected: f32,
    // most BU that may be taken (um of ground above the neighbour)
    room: i32,
    // channel of the eroded material
    ch: u32,
};

// Critical shear stress the roots add to the surface of a cell with flags `fl`, in Pa.
fn root_tau_pa(fl: u32) -> f32 {
    return f32((fl >> ROOT_SHIFT) & ROOT_MASK) * ROOT_TAU_STEP_PA;
}

fn dir_x(d: u32) -> i32 {
    if (d == 0u) { return -1; }
    if (d == 1u) { return 1; }
    return 0;
}

fn dir_z(d: u32) -> i32 {
    if (d == 2u) { return -1; }
    if (d == 3u) { return 1; }
    return 0;
}

fn in_margin(lx: i32, lz: i32) -> bool {
    let n = i32(P.n);
    return lx < MARGIN_CELLS || lz < MARGIN_CELLS || lx >= n - MARGIN_CELLS || lz >= n - MARGIN_CELLS;
}

// Magnitude of the discharge per unit width of a cell: mean of the faces on both sides.
fn cell_q(lx: i32, lz: i32) -> f32 {
    let f0 = flux[slot_i(lx, lz)];
    var qx = bitcast<f32>(f0.x);
    var qz = bitcast<f32>(f0.y);
    if (lx > 0) { qx = qx + bitcast<f32>(flux[slot_i(lx - 1, lz)].x); }
    if (lz > 0) { qz = qz + bitcast<f32>(flux[slot_i(lx, lz - 1)].y); }
    qx = 0.5 * qx;
    qz = 0.5 * qz;
    return sqrt(qx * qx + qz * qz);
}

fn tile_bits(lx: i32, lz: i32) -> u32 {
    let t = u32(lz) / TILE * P.tiles + u32(lx) / TILE;
    return atomicLoad(&tile_state[t]);
}

// What the cell C at (lx, lz) loses towards its neighbour in direction d (0 west, 1 east,
// 2 north, 3 south).
fn face_expected(lx: i32, lz: i32, d: u32) -> FaceE {
    var r = FaceE(0.0, 0, 0u);
    let n = i32(P.n);
    let nx = lx + dir_x(d);
    let nz = lz + dir_z(d);
    if (nx < 0 || nz < 0 || nx >= n || nz >= n) { return r; }
    let in_ = slot_i(nx, nz);
    let gn = gd[in_];
    if (gn.y < ERODE_MIN_DEPTH_UM) { return r; }
    let ic = slot_i(lx, lz);
    let gc = gd[ic];
    if (gn.x >= gc.x) { return r; }
    if (in_margin(lx, lz) || in_margin(nx, nz)) { return r; }
    // the two cells must be in tiles that are active: the pair is evaluated from both sides
    if (((tile_bits(lx, lz) | tile_bits(nx, nz)) & 1u) == 0u) { return r; }
    let sc = soilp[ic];
    if ((sc.w & FLAG_BLOCKED) != 0u || (soilp[in_].w & FLAG_BLOCKED) != 0u) { return r; }
    let chs = (sc.w >> 8u) & 15u;
    if (chs == 0u) { return r; }
    let t1 = tab[(chs - 1u) * 3u + 1u];
    if (t1.z <= 0.0) { return r; }
    let t2 = tab[(chs - 1u) * 3u + 2u];
    // Roots raise the critical shear stress of the soil of C; k_d follows it (0.2 tau_c^-0.5).
    let tau_c = t2.x + root_tau_pa(sc.w);
    let k_d = t2.y * sqrt(t2.x / tau_c);
    let q = cell_q(nx, nz);
    let h = f32(gn.y) * 1.0e-6;
    let tau = RHO_WATER * P.gravity * P.manning_n * P.manning_n * q * q / pow(h, 7.0 / 3.0);
    if (tau <= tau_c) { return r; }
    let face_um = min(gn.y, gc.x - gn.x);
    // BU per second: E [m/s] * face height [m] * cell width [m] / m3 per BU
    let rate = k_d * (tau - tau_c) * f32(face_um) * 1.0e-6 * P.cell_len_m / P.hu_m3;
    r.expected = rate * P.tick_dt;
    r.room = gc.x - gn.x;
    r.ch = chs - 1u;
    return r;
}

// BU taken from the face of the cell at (lx, lz) towards direction d in this tick.
fn face_amount(lx: i32, lz: i32, d: u32) -> u32 {
    let e = face_expected(lx, lz, d);
    if (e.expected <= 0.0) { return 0u; }
    let h = hash3(slot_i(lx, lz), P.tick, P.seed ^ (0x40u + d));
    return min(dither(e.expected, h), u32(max(e.room, 0)));
}

@compute @workgroup_size(16, 16)
fn sed_face(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let t = wid.y * P.tiles + wid.x;
    let word = tile_word(tid, t);
    // Runs when this tile or one of its neighbours moves water (a pair is evaluated by the
    // kernels of both its tiles, so both must run whenever one of them moves water).
    if (tid == 0u) {
        var any_moving = (word & 1u) != 0u;
        let tx = i32(wid.x);
        let tz = i32(wid.y);
        let nt = i32(P.tiles);
        for (var k = 0; k < 9; k = k + 1) {
            let ax = tx + k % 3 - 1;
            let az = tz + k / 3 - 1;
            if (ax >= 0 && az >= 0 && ax < nt && az < nt) {
                any_moving = any_moving
                    || (atomicLoad(&tile_state[u32(az) * P.tiles + u32(ax)]) & 1u) != 0u;
            }
        }
        wg_near = select(0u, 1u, any_moving);
    }
    workgroupBarrier();
    let near = workgroupUniformLoad(&wg_near) != 0u;
    let lx = i32(wid.x * TILE + lid.x);
    let lz = i32(wid.y * TILE + lid.y);
    let n = i32(P.n);
    if (near && lx < n && lz < n) {
        let i = slot_i(lx, lz);
        let sp = soilp[i];
        if ((sp.w & FLAG_BLOCKED) == 0u) {
            let cur = P.sed_cur * n2v();
            let pb = 2u * n2v();
            let wet_here = gd[i].y >= ERODE_MIN_DEPTH_UM;
            var debit = 0u;
            for (var d = 0u; d < 4u; d = d + 1u) {
                let nx = lx + dir_x(d);
                let nz = lz + dir_z(d);
                if (nx < 0 || nz < 0 || nx >= n || nz >= n) { continue; }
                // this cell as the soil cell
                debit = debit + face_amount(lx, lz, d);
                // this cell as the wet neighbour of the soil cell on the other side
                if (wet_here) {
                    let e = face_expected(nx, nz, d ^ 1u);
                    if (e.expected > 0.0) {
                        let amt = face_amount(nx, nz, d ^ 1u);
                        if (amt > 0u) {
                            let si = cur + i * 2u + (e.ch >> 2u);
                            var sv = sedv[si];
                            sv[e.ch & 3u] = sv[e.ch & 3u] + amt;
                            sedv[si] = sv;
                            atomicOr(&wg_any, 1u);
                        }
                    }
                }
            }
            if (debit > 0u) {
                let ch = ((sp.w >> 8u) & 15u) - 1u;
                let pi = pb + i * 2u + (ch >> 2u);
                var pv = bitcast<vec4<i32>>(sedv[pi]);
                pv[ch & 3u] = pv[ch & 3u] - i32(debit);
                sedv[pi] = bitcast<vec4<u32>>(pv);
                facedrop_set(i, facedrop_get(i) + i32(debit));
            }
        }
    }
    workgroupBarrier();
    if (tid == 0u && atomicLoad(&wg_any) != 0u) {
        atomicOr(&tile_state[t], 8u);
    }
}

// ---------------------------------------------------------------------------------------------
// Erosion and deposition once per tick, then the commit of whole voxels.
//
// Deposition: a channel with settling velocity w_s loses the fraction w_s dt / h of its
// suspended sediment to the bed per tick (all of it below SETTLE_DEPTH_UM).
// Erosion: the surface material of the cell (the channel in bits 8..11 of the cell flags,
// plus one) is picked up at the rate of the equilibrium transport (not in the margin cells of
// the window border, which are fed the equilibrium load where water flows in),
//   theta = tau / ((rho_s - rho) g d),  tau = rho g n^2 |q|^2 / h^(7/3),
//   q_s*  = 8 (theta - theta_c)^1.5 sqrt((s - 1) g d^3)   (Meyer-Peter and Mueller 1948),
//   C*    = min(q_s* / |q|, C_MAX),
// so that it balances the deposition at C = C*: w_s C* dt (solids) per area, divided by
// (1 - porosity) for bulk bed volume. The adaptation length of this relaxation is u h / w_s.
// Both are rounded to whole BU with the hash dither (unbiased, exact bookkeeping).
// Cells are updated on alternate ticks in a checkerboard (with twice the time step), so that
// the repose limit reads neighbours that are not being written in the same pass.

fn commit_word(p: ptr<function, vec4<i32>>, base: u32) -> u32 {
    var word = 0u;
    for (var c = 0u; c < 4u; c = c + 1u) {
        let v = (*p)[c];
        var nib = 0u;
        if (v >= VOXEL_BU) {
            let k = min(v / VOXEL_BU, MAX_COMMIT);
            (*p)[c] = v - k * VOXEL_BU;
            nib = u32(k);
        } else if (v <= -VOXEL_BU) {
            let k = min((-v) / VOXEL_BU, MAX_COMMIT);
            (*p)[c] = v + k * VOXEL_BU;
            nib = u32(-k) & 15u;
        }
        word = word | (nib << ((base + c) * 4u));
    }
    return word;
}

@compute @workgroup_size(16, 16)
fn sed_erode(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let t = wid.y * P.tiles + wid.x;
    let word = tile_word(tid, t);
    let run = (word & 9u) != 0u;
    let lx = i32(wid.x * TILE + lid.x);
    let lz = i32(wid.y * TILE + lid.y);
    let n = i32(P.n);
    if (run && lx < n && lz < n) {
        let i = slot_i(lx, lz);
        let sp = soilp[i];
        var commits = 0u;
        let turn = ((lx + lz + i32(P.tick)) & 1) == 0;
        if ((sp.w & FLAG_BLOCKED) == 0u && turn) {
            let dt = 2.0 * P.tick_dt;
            let cur = P.sed_cur * n2v();
            let pb = 2u * n2v();
            var s_a = sedv[cur + i * 2u];
            var s_b = sedv[cur + i * 2u + 1u];
            var p_a = bitcast<vec4<i32>>(sedv[pb + i * 2u]);
            var p_b = bitcast<vec4<i32>>(sedv[pb + i * 2u + 1u]);
            let g = gd[i];
            let h_um = g.y;
            let h = f32(max(h_um, 1)) * 1.0e-6;
            let settle_all = h_um < SETTLE_DEPTH_UM;
            var dground = 0;
            // cell discharge per unit width: mean of the faces on both sides
            let f0 = flux[i];
            var qx = bitcast<f32>(f0.x);
            var qz = bitcast<f32>(f0.y);
            if (lx > 0) { qx = qx + bitcast<f32>(flux[slot_i(lx - 1, lz)].x); }
            if (lz > 0) { qz = qz + bitcast<f32>(flux[slot_i(lx, lz - 1)].y); }
            qx = 0.5 * qx;
            qz = 0.5 * qz;
            let qmag = sqrt(qx * qx + qz * qz);
            let chs = (sp.w >> 8u) & 15u;
            // How far the ground may still drop: down to the repose slope from the lowest
            // neighbour (the neighbours are not written in this pass, see above).
            var low = 2147483647;
            if (lx > 0) { low = min(low, gd[slot_i(lx - 1, lz)].x); }
            if (lz > 0) { low = min(low, gd[slot_i(lx, lz - 1)].x); }
            if (lx + 1 < n) { low = min(low, gd[slot_i(lx + 1, lz)].x); }
            if (lz + 1 < n) { low = min(low, gd[slot_i(lx, lz + 1)].x); }
            let margin = lx < MARGIN_CELLS || lz < MARGIN_CELLS
                || lx >= n - MARGIN_CELLS || lz >= n - MARGIN_CELLS;
            let inward = (lx < MARGIN_CELLS && qx > 0.0) || (lx >= n - MARGIN_CELLS && qx < 0.0)
                || (lz < MARGIN_CELLS && qz > 0.0) || (lz >= n - MARGIN_CELLS && qz < 0.0);
            for (var c = 0u; c < 8u; c = c + 1u) {
                if (c >= P.sed_ch) { break; }
                let t0 = tab[c * 3u];
                let t1 = tab[c * 3u + 1u];
                var room = 2147483647;
                if (low != 2147483647) {
                    room = g.x - (low - i32(t1.w * P.cell_len_m * 1.0e6));
                }
                var s = 0u;
                var pend = 0;
                if (c < 4u) {
                    s = s_a[c];
                    pend = p_a[c];
                } else {
                    s = s_b[c - 4u];
                    pend = p_b[c - 4u];
                }
                var cstar = 0.0;
                if (chs == c + 1u && t1.z > 0.0 && h_um >= ERODE_MIN_DEPTH_UM && qmag > 0.0) {
                    let theta = P.manning_n * P.manning_n * qmag * qmag
                        / (t0.y * t0.x * pow(h, 7.0 / 3.0));
                    // The entrainment threshold of the table follows the critical shear stress of
                    // the material; the roots add theirs.
                    let tau_c = tab[c * 3u + 2u].x + root_tau_pa(sp.w);
                    let theta_c = max(t0.w, tau_c / (t0.y * t0.x * RHO_WATER * P.gravity));
                    if (theta > theta_c) {
                        let qs = MPM_COEFF * pow(theta - theta_c, 1.5) * t1.y;
                        cstar = min(qs / qmag, C_MAX);
                    }
                }
                // Cells that are fed the equilibrium load neither erode nor deposit it.
                let feeding = cstar > 0.0 && margin && inward;
                var dep = 0u;
                if (s > 0u && t1.z > 0.0 && (!feeding || settle_all)) {
                    if (settle_all) {
                        dep = s;
                    } else {
                        let frac = min(t0.z * dt / h, 1.0);
                        dep = min(dither(f32(s) * frac, hash3(i, P.tick, P.seed ^ (0x10u + c))), s);
                    }
                }
                var ero = 0u;
                if (cstar > 0.0 && !margin) {
                    let expected = t0.z * dt * 1.0e6 * cstar / t1.x;
                    ero = dither(expected, hash3(i, P.tick, P.seed ^ (0x20u + c)));
                    ero = min(ero, u32(max(room, 0)));
                }
                var fed = 0u;
                if (feeding) {
                    // Bulk volume per area of the suspended load at the equilibrium
                    // concentration of solids.
                    let eq = u32(cstar * f32(h_um) / t1.x);
                    if (eq > s) {
                        fed = eq - s;
                        atomicAdd(&border[16u + c * 2u], fed & 0xFFFFu);
                        atomicAdd(&border[16u + c * 2u + 1u], fed >> 16u);
                    }
                }
                s = s - dep + ero + fed;
                pend = pend + i32(dep) - i32(ero);
                dground = dground + i32(dep) - i32(ero);
                if (c < 4u) { s_a[c] = s; p_a[c] = pend; } else { s_b[c - 4u] = s; p_b[c - 4u] = pend; }
            }
            commits = commit_word(&p_a, 0u) | commit_word(&p_b, 4u);
            sedv[cur + i * 2u] = s_a;
            sedv[cur + i * 2u + 1u] = s_b;
            sedv[pb + i * 2u] = bitcast<vec4<u32>>(p_a);
            sedv[pb + i * 2u + 1u] = bitcast<vec4<u32>>(p_b);
            // ground lowered by face erosion since the last turn of this cell
            let fd = facedrop_get(i);
            if (fd != 0) {
                dground = dground - fd;
                facedrop_set(i, 0);
            }
            if (dground != 0) { gd[i].x = g.x + dground; }
            if (any(s_a != vec4<u32>(0u)) || any(s_b != vec4<u32>(0u))) {
                atomicOr(&wg_any, 1u);
            }
        }
        commit[t * 256u + lid.y * TILE + lid.x] = commits;
        if (commits != 0u) { atomicAdd(&wg_count, 1u); }
    }
    workgroupBarrier();
    if (tid == 0u) {
        if (atomicLoad(&wg_any) != 0u) { atomicOr(&tile_state[t], 8u); }
        // the number of cells with a commit word (zero for tiles that did not run)
        atomicStore(&tile_state[P.tiles * P.tiles + t], atomicLoad(&wg_count));
    }
}

// ---------------------------------------------------------------------------------------------
// Hand-over of cells to and from the CPU (see `HydroGpu::apply_updates`).

// Adds up the sediment and pending bed of the cells that INIT records are about to overwrite
// (low and high 16 bits per channel; the pending bed with a bias of 2^31).
@compute @workgroup_size(64)
fn sed_gather(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= P.n_updates) { return; }
    let b = k * UPD_WORDS;
    if ((updates[b + 1u] & UPD_INIT) == 0u) { return; }
    let slot = updates[b];
    let cur = P.sed_cur * n2v();
    let pb = 2u * n2v();
    for (var g = 0u; g < 2u; g = g + 1u) {
        let s = sedv[cur + slot * 2u + g];
        let p = bitcast<vec4<i32>>(sedv[pb + slot * 2u + g]);
        for (var c = 0u; c < 4u; c = c + 1u) {
            let ch = g * 4u + c;
            let pv = u32(p[c]) + 0x80000000u;
            atomicAdd(&exit_sums[ch * 4u], s[c] & 0xFFFFu);
            atomicAdd(&exit_sums[ch * 4u + 1u], s[c] >> 16u);
            atomicAdd(&exit_sums[ch * 4u + 2u], pv & 0xFFFFu);
            atomicAdd(&exit_sums[ch * 4u + 3u], pv >> 16u);
        }
    }
}

// After the ordinary scatter: INIT records clear the sediment of the cell (both halves) and the
// pending bed; the ground height of a cell is kept in step with the pending bed it holds.
@compute @workgroup_size(64)
fn sed_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= P.n_updates) { return; }
    let b = k * UPD_WORDS;
    let slot = updates[b];
    let mode = updates[b + 1u];
    let pb = 2u * n2v();
    var sum = 0;
    if ((mode & UPD_INIT) != 0u) {
        // The ground height does not yet contain what face erosion took (the pending bed does).
        sum = facedrop_get(slot);
        facedrop_set(slot, 0);
        for (var g = 0u; g < 2u; g = g + 1u) {
            let p = bitcast<vec4<i32>>(sedv[pb + slot * 2u + g]);
            sum = sum + p.x + p.y + p.z + p.w;
            sedv[pb + slot * 2u + g] = vec4<u32>(0u);
            sedv[slot * 2u + g] = vec4<u32>(0u);
            sedv[n2v() + slot * 2u + g] = vec4<u32>(0u);
        }
        if ((mode & UPD_STATIC) == 0u) {
            gd[slot].x = gd[slot].x - sum;
        }
    } else if ((mode & UPD_STATIC) != 0u) {
        // The record carries the voxel ground plus the CPU debts; the pending bed of the GPU is
        // added here (it contains what face erosion took, which is then not applied again).
        facedrop_set(slot, 0);
        var add = 0;
        for (var g = 0u; g < 2u; g = g + 1u) {
            let p = bitcast<vec4<i32>>(sedv[pb + slot * 2u + g]);
            add = add + p.x + p.y + p.z + p.w;
        }
        gd[slot].x = gd[slot].x + add;
    }
}

// ---------------------------------------------------------------------------------------------
// Soil moisture for the CPU mirror: saturation 0..255 per cell, four cells (consecutive slots)
// per word, the true saturation of the soil store (no cap under water: the strength of soaked
// soil is lost whether or not water stands over it). After those `ceil(n^2 / 4)` words follow the
// elevation of the surface water in um per slot (i32 bits, 0x80000000 where the cell is not
// submerged: blocked, or no more than 1 cm of water). The consumers decide what submergence
// means for strength.

const SUBMERGED_UM: i32 = 10000;
const NO_SURFACE_WATER: u32 = 0x80000000u;

@compute @workgroup_size(64)
fn sat_pack(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = gid.x;
    let total = P.n * P.n;
    if (w * 4u >= total) { return; }
    let wo = (total + 3u) / 4u;
    var packed = 0u;
    for (var j = 0u; j < 4u; j = j + 1u) {
        let i = w * 4u + j;
        if (i < total) {
            let sp = soilp[i];
            let cap = sp.x;
            var v = 0u;
            if (cap > 0u) {
                v = u32(clamp(f32(soilw[i]) / f32(cap), 0.0, 1.0) * 255.0 + 0.5);
            }
            packed = packed | (v << (j * 8u));
            let g = gd[i];
            var surf = NO_SURFACE_WATER;
            if ((sp.w & FLAG_BLOCKED) == 0u && g.y > SUBMERGED_UM) {
                surf = bitcast<u32>(g.x + g.y);
            }
            sat8[wo + i] = surf;
        }
    }
    sat8[w] = packed;
}
