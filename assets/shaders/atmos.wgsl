// Atmosphere window (M5 task A, ADR 0005). Integer state per cell of 0.8 m (one brick):
//   moles[2 * slot], moles[2 * slot + 1]  amounts of species 0..3 and 4..7 in umol (u32),
//   energy[slot]         internal energy of the gas in mJ (u32),
//   me[slot], ms[2 * slot ..]  the matter of the cell (task B, see the heat section below),
//   stat[slot]           (S0, S1): S0 = gas voxels (bits 0..9) | open area of the -x, -y, -z faces
//                        in voxel faces (7 bits each from bit 10), S1 = open area of the +x, +y, +z
//                        faces (8 bits each). A face of one voxel is 0.01 m2.
// The window is toroidal in slot space; the slot origin (oslot) is the slot of the local cell
// (0, 0, 0). Faces between the last and the first cell of an axis (the seam) are the border of the
// window: they exchange with the ambient reservoir (table `amb`, one level per local y from -1 to
// ny, 4 x vec4 per level).
//
// One substep = six phases (x even, x odd, y even, ...). In a phase every thread owns one pair of
// neighbouring cells and updates both in place, so pairs never overlap and there is no race; the
// flux through a face is computed once from the current state of its two cells and applied to
// both, which makes conservation exact. The pair order of a phase does not matter, so the result
// does not depend on the order of the tile list or on thread scheduling.

const R_GAS: f32 = 8.314462618;
const GRAV: f32 = 9.80665;
const CELL_M: f32 = 0.8;
const MAXU: u32 = 4294967295u;
const SAT_I: u32 = 2000000000u;
const HEAT_LIMIT: f32 = 0.5;
// Words of one update record, and of one gathered cell.
const REC: u32 = 24u;
const GATH: u32 = 11u;
const CKW: u32 = 10u;
const NQ: u32 = 10u;

override AXIS: u32 = 0u;
override PARITY: u32 = 0u;

struct Params {
    dims: vec4<u32>,  // nx, ny, nz, tick
    oslot: vec4<u32>, // slot origin x, y, z, substep
    tiles: vec4<u32>, // tiles x, y, z, count
    a: vec4<f32>,     // dt_s, discharge coefficient, dead band Pa, max phase fraction
    b: vec4<f32>,     // eddy diffusivity, thermal diffusivity, gamma, virtual cell volume m3
    c: vec4<u32>,     // quiet substeps, update count, minimap mode, minimap level
    d: vec4<f32>,     // minimap low, minimap high, store tolerance, equalisation fraction
    e: vec4<u32>,     // checkpoint capacity, minimap species, settling species slot, minimap axis
    f: vec4<f32>,     // heat: dt_s, convective coefficient, radiation threshold K, emissivity-free sigma
    g: vec4<f32>,     // saturation curve of the vapour (Magnus a_pa, b, c_k), 0
    h: vec4<u32>,     // vapour slot, umol per fill step, latent bound J per step, quiet runs
}

@group(0) @binding(0) var<uniform> prm: Params;
@group(0) @binding(1) var<uniform> spv: array<vec4<f32>, 10>; // cp, cv, M, pressure weight, D: low and high half of the species
@group(0) @binding(2) var<storage, read_write> moles: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> energy: array<u32>;
@group(0) @binding(4) var<storage, read_write> stat: array<vec2<u32>>;
// Per tile 4 words (quiet, run, dirty, changed), then the list of tiles to run (count words),
// then 16 scalars: 0 max fraction (f32 bits), 1 saturations, 2 list length, 3 awake tiles.
@group(0) @binding(5) var<storage, read_write> tile: array<atomic<u32>>;
// Per tile: [export, import, deposited][species 0..7, energy, matter][low 16 bits, high 16 bits].
@group(0) @binding(6) var<storage, read_write> border: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> amb: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> updates: array<u32>;
@group(0) @binding(9) var<storage, read_write> gathered: array<u32>;
@group(0) @binding(10) var<storage, read_write> tsum: array<u32>;
@group(0) @binding(11) var<storage, read_write> indirect: array<u32>;
@group(0) @binding(12) var<storage, read_write> nonamb: array<atomic<u32>>;
@group(0) @binding(13) var<storage, read_write> minimap: array<u32>;
@group(0) @binding(14) var<storage, read_write> me: array<u32>;
@group(0) @binding(15) var<storage, read_write> ms: array<vec4<u32>>;
// Events of the heat pass: [phase changes due, condensations], then entries (see below).
@group(0) @binding(16) var<storage, read_write> ev: array<atomic<u32>>;
// Cells whose state fire wants back at the end of the tick (slots), and their state (GATH words
// each: 8 amounts, the energy, the first static word, the enthalpy of the matter).
@group(0) @binding(17) var<storage, read> probes: array<u32>;
@group(0) @binding(18) var<storage, read_write> probe_out: array<u32>;

fn scal(i: u32) -> u32 {
    return 5u * prm.tiles.w + i;
}

fn tile_index(t: vec3<u32>) -> u32 {
    return (t.z * prm.tiles.y + t.y) * prm.tiles.x + t.x;
}

fn slot_of(g: vec3<u32>) -> u32 {
    return (g.z * prm.dims.y + g.y) * prm.dims.x + g.x;
}

fn cell_of_slot(slot: u32) -> vec3<u32> {
    let nx = prm.dims.x;
    let ny = prm.dims.y;
    return vec3<u32>(slot % nx, (slot / nx) % ny, slot / (nx * ny));
}

fn local_y(gy: u32) -> u32 {
    return (gy + prm.dims.y - prm.oslot.y) % prm.dims.y;
}

fn border_add(tile_id: u32, dir: u32, q: u32, v: u32) {
    if (v == 0u) {
        return;
    }
    let base = tile_id * 60u + (dir * NQ + q) * 2u;
    atomicAdd(&border[base], v & 0xFFFFu);
    atomicAdd(&border[base + 1u], v >> 16u);
}

// ---------------------------------------------------------------------------------------------
// Cells. The eight species live in two vec4s so that the kernels need no arrays with dynamic
// indices (those go to slow private memory on the GPU).

// Species constants (uniform `spv`): cp, cv, molar mass, pressure weight, diffusivity, each as
// a low and a high vec4.
fn cv_of(i: u32) -> f32 {
    return spv[2u + (i >> 2u)][i & 3u];
}

fn mget(slot: u32, i: u32) -> u32 {
    return moles[slot * 2u + (i >> 2u)][i & 3u];
}

fn mset(slot: u32, i: u32, v: u32) {
    var w = moles[slot * 2u + (i >> 2u)];
    w[i & 3u] = v;
    moles[slot * 2u + (i >> 2u)] = w;
}

struct Cell {
    nu0: vec4<u32>,
    nu1: vec4<u32>,
    uu: u32,
    vox: u32,
    n0: vec4<f32>,
    n1: vec4<f32>,
    u: f32,
    vol: f32,
    p: f32,
    t: f32,
    rho: f32,
    conc: f32,
    cvm: f32,
    ntot: f32,
    virt: bool,
}

fn derive(c: ptr<function, Cell>) {
    let n0 = (*c).n0;
    let n1 = (*c).n1;
    let ngas = dot(n0, spv[6]) + dot(n1, spv[7]);
    let nall = n0.x + n0.y + n0.z + n0.w + n1.x + n1.y + n1.z + n1.w;
    let cvt = dot(n0, spv[2]) + dot(n1, spv[3]);
    let mass = dot(n0, spv[4]) + dot(n1, spv[5]);
    (*c).ntot = nall;
    var tk = 0.0;
    if (cvt > 0.0) {
        tk = (*c).u * 1000.0 / cvt;
    }
    (*c).t = tk;
    (*c).p = ngas * 1.0e-6 * R_GAS * tk / (*c).vol;
    (*c).rho = mass * 1.0e-6 / (*c).vol;
    (*c).conc = nall / (*c).vol;
    var cvm = 0.0;
    if (nall > 0.0) {
        cvm = cvt / nall;
    }
    (*c).cvm = cvm;
}

fn load_cell(slot: u32, c: ptr<function, Cell>) {
    (*c).nu0 = moles[slot * 2u];
    (*c).nu1 = moles[slot * 2u + 1u];
    (*c).n0 = vec4<f32>((*c).nu0);
    (*c).n1 = vec4<f32>((*c).nu1);
    (*c).uu = energy[slot];
    (*c).u = f32((*c).uu);
    (*c).vox = stat[slot].x & 1023u;
    (*c).vol = f32((*c).vox) * 1.0e-3;
    (*c).virt = false;
    if ((*c).vox > 0u) {
        derive(c);
    }
}

// The ambient reservoir beyond a border face, as a cell of virtual volume.
fn virtual_cell(level: u32, c: ptr<function, Cell>) {
    let e0 = amb[level * 4u];
    let vv = prm.b.w;
    (*c).virt = true;
    (*c).vol = vv;
    (*c).n0 = amb[level * 4u + 1u] * vv;
    (*c).n1 = amb[level * 4u + 2u] * vv;
    let cvt = dot((*c).n0, spv[2]) + dot((*c).n1, spv[3]);
    (*c).u = cvt * e0.y * 1.0e-3;
    derive(c);
    (*c).p = e0.x;
    (*c).t = e0.y;
    (*c).rho = e0.z;
}

// ---------------------------------------------------------------------------------------------
// The exchange through one face

struct Outcome {
    phi: f32,
    changed: bool,
}

const SATF: f32 = 2000000000.0;

// Clamps the change `d` (positive from a to b) so that neither real cell leaves the u32 range.
fn limit4(d: vec4<i32>, na: vec4<u32>, nb: vec4<u32>, a_real: bool, b_real: bool) -> vec4<i32> {
    let sat = vec4<u32>(SAT_I);
    let room = vec4<u32>(MAXU);
    var hi = vec4<i32>(i32(SAT_I));
    var lo = vec4<i32>(-i32(SAT_I));
    if (a_real) {
        hi = min(hi, vec4<i32>(min(na, sat)));
        lo = max(lo, -vec4<i32>(min(room - na, sat)));
    }
    if (b_real) {
        hi = min(hi, vec4<i32>(min(room - nb, sat)));
        lo = max(lo, -vec4<i32>(min(nb, sat)));
    }
    return clamp(d, lo, hi);
}

// `a` is the lower cell along the axis, `b` the upper one; either may be virtual (not both).
// `tile_a` / `tile_b` are the tiles whose border counters take the flows of the real cell.
fn exchange(
    a: ptr<function, Cell>,
    b: ptr<function, Cell>,
    sa: u32,
    sb: u32,
    area_m2: f32,
    tile_a: u32,
    tile_b: u32,
    tref_a: f32,
    tref_b: f32,
) -> Outcome {
    var out: Outcome;
    var dn0 = vec4<i32>(0);
    var dn1 = vec4<i32>(0);
    var de = 0;
    let dt = prm.a.x;

    // Advection: orifice flow driven by the pressure difference without its hydrostatic part.
    var dp = (*a).p - (*b).p;
    if (AXIS == 1u) {
        dp -= 0.5 * ((*a).rho + (*b).rho) * GRAV * CELL_M;
    }
    var qa = 0.0;
    var qb = 0.0;
    if (!(*a).virt) {
        qa = R_GAS * (*a).t * 1.0e-6 / (*a).vol;
    }
    if (!(*b).virt) {
        qb = R_GAS * (*b).t * 1.0e-6 / (*b).vol;
    }
    let x = abs(dp) - (prm.a.z + qa + qb);
    if (x > 0.0) {
        let a_sends = dp > 0.0;
        let ns0 = select((*b).n0, (*a).n0, a_sends);
        let ns1 = select((*b).n1, (*a).n1, a_sends);
        let rho_s = select((*b).rho, (*a).rho, a_sends);
        let p_s = select((*b).p, (*a).p, a_sends);
        let t_s = select((*b).t, (*a).t, a_sends);
        let vol_s = select((*b).vol, (*a).vol, a_sends);
        let s_real = select(!(*b).virt, !(*a).virt, a_sends);
        let r_real = select(!(*a).virt, !(*b).virt, a_sends);
        let vol_r = select((*a).vol, (*b).vol, a_sends);
        let inv_s = select(0.0, 1.0 / vol_s, s_real);
        let inv_r = select(0.0, 1.0 / vol_r, r_real);
        // Volume through the face: the orifice law, limited to what relieves the pressure
        // difference (the pressure change of sender and receiver per unit of volume).
        let dv_orifice = prm.a.y * area_m2 * dt * sqrt(2.0 * x / max(rho_s, 1.0e-6));
        let dv_eq = prm.d.w * x / (prm.b.z * max(p_s, 1.0) * (inv_s + inv_r));
        let phi_raw = min(dv_orifice, dv_eq) / vol_s;
        out.phi = phi_raw;
        let phi = min(phi_raw, prm.a.w);
        var q0 = vec4<u32>(min(floor(ns0 * phi), vec4<f32>(SATF)));
        var q1 = vec4<u32>(min(floor(ns1 * phi), vec4<f32>(SATF)));
        let qcp = dot(vec4<f32>(q0), spv[0]) + dot(vec4<f32>(q1), spv[1]);
        // Energy leaves as enthalpy: cp T per mole moved.
        let e = i32(min(floor(t_s * qcp * 1.0e-3), SATF));
        if (a_sends) {
            dn0 += vec4<i32>(q0);
            dn1 += vec4<i32>(q1);
            de += e;
        } else {
            dn0 -= vec4<i32>(q0);
            dn1 -= vec4<i32>(q1);
            de -= e;
        }
    }

    // Diffusion: Fick on the mole fractions and conduction on the temperature, molecular plus
    // eddy diffusivity. Equal composition and temperature move nothing.
    if ((*a).ntot > 0.0 && (*b).ntot > 0.0) {
        let conc = 0.5 * ((*a).conc + (*b).conc);
        let f = area_m2 * dt / CELL_M * conc; // umol per (m2/s)
        let ia = 1.0 / (*a).ntot;
        let ib = 1.0 / (*b).ntot;
        var d0 = (spv[8] + prm.b.x) * f * ((*a).n0 * ia - (*b).n0 * ib);
        var d1 = (spv[9] + prm.b.x) * f * ((*a).n1 * ia - (*b).n1 * ib);
        // At most an eighth of what the donor holds per phase.
        d0 = clamp(d0, -0.125 * (*b).n0, 0.125 * (*a).n0);
        d1 = clamp(d1, -0.125 * (*b).n1, 0.125 * (*a).n1);
        dn0 += vec4<i32>(round(d0));
        dn1 += vec4<i32>(round(d1));
        // Heat diffuses down the gradient of the deviation from the ambient profile: the
        // stratification of the reservoir (maintained by radiation and weather, M7) is not
        // mixed away by the eddy diffusion.
        let dtemp = ((*a).t - tref_a) - ((*b).t - tref_b);
        let dth = (prm.b.y + prm.b.x) * f * 0.5 * ((*a).cvm + (*b).cvm) * 1.0e-3 * dtemp;
        de += i32(round(clamp(dth, -0.125 * (*b).u, 0.125 * (*a).u)));
    }

    // Apply to the real cells, never beyond what a cell holds or can count.
    let a_real = !(*a).virt;
    let b_real = !(*b).virt;
    dn0 = limit4(dn0, (*a).nu0, (*b).nu0, a_real, b_real);
    dn1 = limit4(dn1, (*a).nu1, (*b).nu1, a_real, b_real);
    let de_lim = limit4(
        vec4<i32>(de, 0, 0, 0),
        vec4<u32>((*a).uu, 0u, 0u, 0u),
        vec4<u32>((*b).uu, 0u, 0u, 0u),
        a_real,
        b_real,
    );
    de = de_lim.x;
    if (all(dn0 == vec4<i32>(0)) && all(dn1 == vec4<i32>(0)) && de == 0) {
        return out;
    }
    out.changed = true;
    // Wrapping u32 arithmetic gives the right result for any change inside the limits.
    if (a_real) {
        moles[sa * 2u] = (*a).nu0 - vec4<u32>(dn0);
        moles[sa * 2u + 1u] = (*a).nu1 - vec4<u32>(dn1);
        energy[sa] = (*a).uu - u32(de);
    }
    if (b_real) {
        moles[sb * 2u] = (*b).nu0 + vec4<u32>(dn0);
        moles[sb * 2u + 1u] = (*b).nu1 + vec4<u32>(dn1);
        energy[sb] = (*b).uu + u32(de);
    }
    // The reservoir side: what the real cell gave (an export) or took (an import).
    if (!a_real || !b_real) {
        let t_real = select(tile_b, tile_a, a_real);
        for (var i = 0u; i < 9u; i++) {
            var d = de;
            if (i < 4u) {
                d = dn0[i];
            } else if (i < 8u) {
                d = dn1[i - 4u];
            }
            if (d != 0) {
                let exporting = (d > 0) == a_real;
                border_add(t_real, select(1u, 0u, exporting), i, u32(abs(d)));
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
// Activity

// Per substep: a tile that changed in the last substep (flux, an update from the CPU) is no
// longer quiet.
@compute @workgroup_size(64)
fn age(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    if (t >= prm.tiles.w) {
        return;
    }
    let changed = atomicExchange(&tile[t * 4u + 3u], 0u);
    let q = atomicLoad(&tile[t * 4u]);
    atomicStore(&tile[t * 4u], select(min(q + 1u, 255u), 0u, changed != 0u));
}

// A tile runs while it or one of its six neighbours changed in the last few substeps. The
// running tiles are listed for the indirect dispatches of the phases.
@compute @workgroup_size(64)
fn list_run(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    let nt = prm.tiles.w;
    if (t >= nt) {
        return;
    }
    let tx = t % prm.tiles.x;
    let ty = (t / prm.tiles.x) % prm.tiles.y;
    let tz = t / (prm.tiles.x * prm.tiles.y);
    var q = atomicLoad(&tile[t * 4u]);
    for (var k = 0u; k < 6u; k++) {
        var o = vec3<i32>(0, 0, 0);
        let axis = k / 2u;
        let stp = select(-1, 1, (k & 1u) == 1u);
        if (axis == 0u) {
            o.x = stp;
        } else if (axis == 1u) {
            o.y = stp;
        } else {
            o.z = stp;
        }
        let nx = (i32(tx) + o.x + i32(prm.tiles.x)) % i32(prm.tiles.x);
        let ny = (i32(ty) + o.y + i32(prm.tiles.y)) % i32(prm.tiles.y);
        let nz = (i32(tz) + o.z + i32(prm.tiles.z)) % i32(prm.tiles.z);
        q = min(q, atomicLoad(&tile[tile_index(vec3<u32>(u32(nx), u32(ny), u32(nz))) * 4u]));
    }
    let run = q < prm.c.x;
    atomicStore(&tile[t * 4u + 1u], select(0u, 1u, run));
    if (run) {
        let idx = atomicAdd(&tile[scal(2u)], 1u);
        atomicStore(&tile[4u * nt + idx], t);
    }
}

@compute @workgroup_size(1)
fn args() {
    let count = atomicExchange(&tile[scal(2u)], 0u);
    indirect[0] = count;
    indirect[1] = 1u;
    indirect[2] = 1u;
    atomicMax(&tile[scal(3u)], count);
}

// ---------------------------------------------------------------------------------------------
// One phase of one axis: the pairs (g, g + 1) of the tiles in the list whose lower cell has the
// parity PARITY along AXIS.

var<workgroup> wg_changed: atomic<u32>;
var<workgroup> wg_phi: atomic<u32>;

@compute @workgroup_size(256)
fn pair(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let nt = prm.tiles.w;
    let tile_id = atomicLoad(&tile[4u * nt + wid.x]);
    let tx = tile_id % prm.tiles.x;
    let ty = (tile_id / prm.tiles.x) % prm.tiles.y;
    let tz = tile_id / (prm.tiles.x * prm.tiles.y);
    var l = vec3<u32>(li & 7u, (li >> 3u) & 7u, li >> 6u);
    if (AXIS == 0u) {
        l = vec3<u32>(2u * (li & 3u) + PARITY, (li >> 2u) & 7u, li >> 5u);
    } else if (AXIS == 1u) {
        l = vec3<u32>(li & 7u, 2u * ((li >> 3u) & 3u) + PARITY, li >> 5u);
    } else {
        l = vec3<u32>(li & 7u, (li >> 3u) & 7u, 2u * (li >> 6u) + PARITY);
    }
    // li >> 5 reaches 7 for axes x and y (256 threads = 4 x 8 x 8 pairs).
    let g = vec3<u32>(tx * 8u + l.x, ty * 8u + l.y, tz * 8u + l.z);
    var gb = g;
    let n_axis = prm.dims[AXIS];
    gb[AXIS] = (g[AXIS] + 1u) % n_axis;
    let seam = gb[AXIS] == prm.oslot[AXIS];
    let sa = slot_of(g);
    let sb = slot_of(gb);
    let tile_a = tile_index(g / 8u);
    let tile_b = tile_index(gb / 8u);

    var changed = false;
    var phi = 0.0;
    if (!seam) {
        let s1 = stat[sa].y;
        let area = f32((s1 >> (8u * AXIS)) & 255u) * 0.01;
        if (area > 0.0) {
            var a: Cell;
            var b: Cell;
            load_cell(sa, &a);
            load_cell(sb, &b);
            if (a.vox > 0u && b.vox > 0u) {
                let tref_a = amb[(local_y(g.y) + 1u) * 4u].y;
                let tref_b = amb[(local_y(gb.y) + 1u) * 4u].y;
                let o = exchange(&a, &b, sa, sb, area, tile_a, tile_b, tref_a, tref_b);
                changed = o.changed;
                phi = o.phi;
                if (changed && tile_a != tile_b) {
                    mark_gas(tile_b);
                }
            }
        }
    } else {
        // The window border: the last cell towards the reservoir beyond the +face, the first
        // cell towards the one beyond its -face.
        let ny = prm.dims.y;
        // Level index in the ambient table: local y + 1 (level -1 is 0, level ny is ny + 1).
        var level_hi = local_y(g.y) + 1u;
        var level_lo = local_y(gb.y) + 1u;
        if (AXIS == 1u) {
            level_hi = ny + 1u;
            level_lo = 0u;
        }
        var chg = false;
        let area_hi = f32((stat[sa].y >> (8u * AXIS)) & 255u) * 0.01;
        if (area_hi > 0.0) {
            var a: Cell;
            var v: Cell;
            load_cell(sa, &a);
            virtual_cell(level_hi, &v);
            if (a.vox > 0u) {
                let tref_a = amb[(local_y(g.y) + 1u) * 4u].y;
                let o = exchange(&a, &v, sa, sa, area_hi, tile_a, tile_a, tref_a, v.t);
                chg = chg || o.changed;
                phi = max(phi, o.phi);
                if (o.changed) {
                    mark_gas(tile_a);
                }
            }
        }
        let area_lo = f32((stat[sb].x >> (10u + 7u * AXIS)) & 127u) * 0.01;
        if (area_lo > 0.0) {
            var v: Cell;
            var b: Cell;
            virtual_cell(level_lo, &v);
            load_cell(sb, &b);
            if (b.vox > 0u) {
                let tref_b = amb[(local_y(gb.y) + 1u) * 4u].y;
                let o = exchange(&v, &b, sb, sb, area_lo, tile_b, tile_b, v.t, tref_b);
                chg = chg || o.changed;
                phi = max(phi, o.phi);
                if (o.changed) {
                    mark_gas(tile_b);
                }
            }
        }
        changed = chg;
    }
    if (changed) {
        atomicStore(&wg_changed, 1u);
    }
    if (phi > 0.0) {
        atomicMax(&wg_phi, bitcast<u32>(phi));
    }
    workgroupBarrier();
    if (li == 0u) {
        if (atomicLoad(&wg_changed) != 0u) {
            mark_gas(tile_id);
        }
        let m = atomicLoad(&wg_phi);
        if (m != 0u) {
            atomicMax(&tile[scal(0u)], m);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Updates from the CPU

@compute @workgroup_size(64)
fn gather(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= prm.c.y) {
        return;
    }
    let slot = updates[k * REC];
    for (var i = 0u; i < 8u; i++) {
        gathered[k * GATH + i] = mget(slot, i);
    }
    gathered[k * GATH + 8u] = energy[slot];
    gathered[k * GATH + 9u] = stat[slot].x;
    gathered[k * GATH + 10u] = me[slot];
}

const MODE_INIT: u32 = 1u;
const MODE_STATIC: u32 = 2u;
const MODE_ADD: u32 = 4u;
// Set the enthalpy of the matter to word 13 (with the statics of the record).
const MODE_MINIT: u32 = 8u;
// With STATIC: keep the enthalpy of the matter (a phase change moved no energy), instead of
// keeping its temperature.
const MODE_KEEP_E: u32 = 16u;

@compute @workgroup_size(64)
fn scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= prm.c.y) {
        return;
    }
    let base = k * REC;
    let slot = updates[base];
    let mode = updates[base + 1u];
    let tile_id = tile_index(cell_of_slot(slot) / 8u);
    if ((mode & MODE_INIT) != 0u) {
        for (var i = 0u; i < 8u; i++) {
            mset(slot, i, updates[base + 4u + i]);
        }
        energy[slot] = updates[base + 12u];
    }
    if ((mode & MODE_STATIC) != 0u) {
        let new_s0 = updates[base + 2u];
        let old_vox = stat[slot].x & 1023u;
        if ((new_s0 & 1023u) == 0u && old_vox > 0u && (mode & MODE_INIT) == 0u) {
            // The cell is filled with solid: its gas goes to the reservoir.
            for (var i = 0u; i < 8u; i++) {
                border_add(tile_id, 0u, i, mget(slot, i));
                mset(slot, i, 0u);
            }
            border_add(tile_id, 0u, 8u, energy[slot]);
            energy[slot] = 0u;
        }
        let new_s1 = updates[base + 3u];
        let new_vox = new_s0 & 1023u;
        // A cell with an open face whose gas volume changes (water rises or falls in it, a
        // voxel is dug or built) keeps its density: the gas that the water displaces or that
        // fills the new volume comes from or goes to the surroundings, which the cell does not
        // see as a pressure surge. The difference is counted as import or export. A cell
        // without open faces keeps its moles (a sealed room changes its pressure).
        if (old_vox > 0u && new_vox > 0u && new_vox != old_vox && (mode & MODE_INIT) == 0u
            && (new_s1 & 0xFFFFFFu) != 0u) {
            let r = f32(new_vox) / f32(old_vox);
            for (var i = 0u; i < 9u; i++) {
                var old = energy[slot];
                if (i < 8u) {
                    old = mget(slot, i);
                }
                var nv = u32(clamp(round(f32(old) * r), 0.0, 4294967040.0));
                if (i == prm.h.x) {
                    // The vapour of a liquid is accounted with the liquid (the water of the world
                    // is conserved in every form): a volume change does not create or remove it.
                    nv = old;
                }
                if (nv >= old) {
                    border_add(tile_id, 1u, i, nv - old);
                } else {
                    border_add(tile_id, 0u, i, old - nv);
                }
                if (i < 8u) {
                    mset(slot, i, nv);
                } else {
                    energy[slot] = nv;
                }
            }
        }
        stat[slot] = vec2<u32>(new_s0, new_s1);
        // The matter. A change of its heat capacity or enthalpy offset (a voxel dug, built,
        // melted, water that flowed in or out) keeps the temperature of the matter and counts the
        // energy that appears or disappears as import or export; a phase change keeps the energy.
        let ow = ms[slot * 2u];
        let nw = vec4<u32>(updates[base + 16u], updates[base + 17u], updates[base + 18u], updates[base + 19u]);
        if ((mode & MODE_MINIT) == 0u && (mode & MODE_KEEP_E) == 0u && (ow.x != nw.x || ow.y != nw.y)) {
            let old_e = me[slot];
            var new_e = 0u;
            if (nw.x > 0u && ow.x > 0u) {
                let t = mat_temp_of(f32(ow.x), f32(bitcast<i32>(ow.y)), bitcast<f32>(ow.z), f32(ow.w), old_e);
                var base = f32(nw.x) * t + f32(bitcast<i32>(nw.y));
                // The heat absorbed towards a phase change stays with the cell when the same
                // phase change is still the next one (water that flows out of an ice cell must
                // not reset the melting).
                if (ow.w > 0u && nw.z == ow.z && nw.w == ow.w) {
                    let de = f32(old_e) - (f32(ow.x) * bitcast<f32>(ow.z) + f32(bitcast<i32>(ow.y)));
                    if (de > 0.0) {
                        base = f32(nw.x) * bitcast<f32>(nw.z) + f32(bitcast<i32>(nw.y)) + de;
                    }
                }
                new_e = u32(clamp(round(base), 0.0, 4294967040.0));
            }
            if (new_e >= old_e) {
                border_add(tile_id, 1u, 9u, new_e - old_e);
            } else {
                border_add(tile_id, 0u, 9u, old_e - new_e);
            }
            me[slot] = new_e;
        }
        ms[slot * 2u] = nw;
        ms[slot * 2u + 1u] = vec4<u32>(updates[base + 20u], updates[base + 21u], updates[base + 22u], updates[base + 23u]);
    }
    if ((mode & MODE_MINIT) != 0u) {
        me[slot] = updates[base + 13u];
    }
    if ((mode & MODE_ADD) != 0u) {
        // Signed source terms: a removal takes at most what the cell holds, an addition at most
        // what fits; what actually moved is counted as import or export.
        for (var i = 0u; i < 9u; i++) {
            let d = bitcast<i32>(updates[base + 4u + i]);
            var old = energy[slot];
            if (i < 8u) {
                old = mget(slot, i);
            }
            var nv = old;
            if (d >= 0) {
                let add = min(u32(d), MAXU - old);
                nv = old + add;
                border_add(tile_id, 1u, i, add);
            } else {
                let rem = min(u32(-d), old);
                nv = old - rem;
                border_add(tile_id, 0u, i, rem);
            }
            if (i < 8u) {
                mset(slot, i, nv);
            } else {
                energy[slot] = nv;
            }
        }
    }
    if ((mode & MODE_ADD) != 0u) {
        let d = bitcast<i32>(updates[base + 13u]);
        let old = me[slot];
        if (d >= 0) {
            let add = min(u32(d), MAXU - old);
            me[slot] = old + add;
            border_add(tile_id, 1u, 9u, add);
        } else {
            let rem = min(u32(-d), old);
            me[slot] = old - rem;
            border_add(tile_id, 0u, 9u, rem);
        }
    }
    mark_gas(tile_id);
}

// ---------------------------------------------------------------------------------------------
// Sums per tile (only tiles that changed since the last sum), in 16-bit halves so that the
// CPU can add them exactly in 64 bits.

var<workgroup> ws: array<atomic<u32>, 20>;

@compute @workgroup_size(256)
fn tile_stats(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let tile_id = tile_index(wid);
    let dirty = atomicLoad(&tile[tile_id * 4u + 2u]) != 0u;
    if (dirty) {
        // 512 cells, two per thread.
        for (var k = 0u; k < 2u; k++) {
            let c = li + 256u * k;
            let g = wid * 8u + vec3<u32>(c & 7u, (c >> 3u) & 7u, c >> 6u);
            let slot = slot_of(g);
            for (var q = 0u; q < NQ; q++) {
                var v = me[slot];
                if (q < 8u) {
                    v = mget(slot, q);
                } else if (q == 8u) {
                    v = energy[slot];
                }
                atomicAdd(&ws[2u * q], v & 0xFFFFu);
                atomicAdd(&ws[2u * q + 1u], v >> 16u);
            }
        }
    }
    workgroupBarrier();
    if (dirty && li < 20u) {
        tsum[tile_id * 20u + li] = atomicLoad(&ws[li]);
    }
    if (dirty && li == 0u) {
        atomicStore(&tile[tile_id * 4u + 2u], 0u);
    }
}

// ---------------------------------------------------------------------------------------------
// The checkpoint scan: cells that differ from the ambient air.

@compute @workgroup_size(256)
fn scan_nonambient(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    let ncells = prm.dims.x * prm.dims.y * prm.dims.z;
    if (slot >= ncells) {
        return;
    }
    let vox = stat[slot].x & 1023u;
    if (vox == 0u) {
        return;
    }
    let g = cell_of_slot(slot);
    let level = local_y(g.y) + 1u;
    // Air between the coolest and the warmest ambient of the recent past is ambient too (the air
    // of the window lags the daily cycle): tables 1 and 2 follow the current one.
    let table = (prm.dims.y + 2u) * 4u;
    let e0 = amb[level * 4u];
    let vol = f32(vox) * 1.0e-3;
    var cvt = array<f32, 3>(0.0, 0.0, 0.0);
    var differs = false;
    let tol = prm.d.z;
    for (var i = 0u; i < 8u; i++) {
        var lo = 3.4e38;
        var hi = -3.4e38;
        for (var k = 0u; k < 3u; k++) {
            let e1 = amb[k * table + level * 4u + 1u];
            let e2 = amb[k * table + level * 4u + 2u];
            var c = e1.x;
            if (i == 1u) {
                c = e1.y;
            } else if (i == 2u) {
                c = e1.z;
            } else if (i == 3u) {
                c = e1.w;
            } else if (i == 4u) {
                c = e2.x;
            } else if (i == 5u) {
                c = e2.y;
            } else if (i == 6u) {
                c = e2.z;
            } else if (i == 7u) {
                c = e2.w;
            }
            let want = c * vol;
            cvt[k] += want * cv_of(i);
            lo = min(lo, want);
            hi = max(hi, want);
        }
        let have = f32(mget(slot, i));
        let slack = tol * e0.w * vol;
        if (have < lo - slack || have > hi + slack) {
            differs = true;
        }
    }
    var lo_u = 3.4e38;
    var hi_u = -3.4e38;
    for (var k = 0u; k < 3u; k++) {
        let want_u = cvt[k] * amb[k * table + level * 4u].y * 1.0e-3;
        lo_u = min(lo_u, want_u);
        hi_u = max(hi_u, want_u);
    }
    let want_now = cvt[0] * e0.y * 1.0e-3;
    let have_u = f32(energy[slot]);
    if (have_u < lo_u - tol * want_now || have_u > hi_u + tol * want_now) {
        differs = true;
    }
    if (differs) {
        let idx = atomicAdd(&nonamb[0], 1u);
        if (idx < prm.e.x) {
            let o = 1u + idx * CKW;
            atomicStore(&nonamb[o], slot);
            for (var i = 0u; i < 8u; i++) {
                atomicStore(&nonamb[o + 1u + i], mget(slot, i));
            }
            atomicStore(&nonamb[o + 9u], energy[slot]);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Debug slice: one layer of the window as RGBA8 pixels, horizontal (axis 0: x right, z down) or
// vertical (axis 1: across z, x right, y up; axis 2: across x, z right, y up).

fn ramp(t: f32) -> vec3<f32> {
    let x = clamp(t, 0.0, 1.0);
    return vec3<f32>(
        clamp(1.5 - abs(4.0 * x - 3.0), 0.0, 1.0),
        clamp(1.5 - abs(4.0 * x - 2.0), 0.0, 1.0),
        clamp(1.5 - abs(4.0 * x - 1.0), 0.0, 1.0),
    );
}

@compute @workgroup_size(8, 8, 1)
fn minimap_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = prm.dims.x;
    let ny = prm.dims.y;
    let nz = prm.dims.z;
    let axis = prm.e.w;
    // Size of the picture and the local cell of this pixel.
    var width = nx;
    var height = nz;
    var local = vec3<u32>(gid.x, min(prm.c.w, ny - 1u), gid.y);
    if (axis == 1u) {
        height = ny;
        local = vec3<u32>(gid.x, ny - 1u - min(gid.y, ny - 1u), min(prm.c.w, nz - 1u));
    } else if (axis == 2u) {
        width = nz;
        height = ny;
        local = vec3<u32>(min(prm.c.w, nx - 1u), ny - 1u - min(gid.y, ny - 1u), gid.x);
    }
    if (gid.x >= width || gid.y >= height) {
        return;
    }
    let ly = local.y;
    let g = vec3<u32>(
        (local.x + prm.oslot.x) % nx,
        (ly + prm.oslot.y) % ny,
        (local.z + prm.oslot.z) % nz,
    );
    let slot = slot_of(g);
    var c: Cell;
    load_cell(slot, &c);
    var rgb = vec3<f32>(0.1, 0.1, 0.1);
    if (prm.c.z == 3u) {
        var m: Mat;
        load_mat(slot, &m);
        if (m.c > 0.0) {
            rgb = ramp((mat_temp(&m) - prm.d.x) / max(prm.d.y - prm.d.x, 1.0e-9));
        }
    } else if (c.vox > 0u) {
        let e0 = amb[(ly + 1u) * 4u];
        var value = 0.0;
        if (prm.c.z == 0u) {
            var frac = 0.0;
            if (c.ntot > 0.0) {
                let k = min(prm.e.y, 7u);
                frac = select(c.n0, c.n1, k >= 4u)[k & 3u] / c.ntot;
            }
            value = frac;
        } else if (prm.c.z == 1u) {
            value = c.t;
        } else {
            value = c.p - e0.x;
        }
        rgb = ramp((value - prm.d.x) / max(prm.d.y - prm.d.x, 1.0e-9));
    }
    let px = vec3<u32>(vec3<f32>(rgb * 255.0));
    minimap[gid.y * width + gid.x] = px.x | (px.y << 8u) | (px.z << 16u) | (255u << 24u);
}

// ---------------------------------------------------------------------------------------------
// Heat of the matter (task B). Per cell: `me[slot]` the enthalpy of the matter in J, and eight
// static words `ms` (two vec4s):
//   w0 C (J/K, 0 = no matter), w1 H0 (i32 J), w2 T_up (f32 K), w3 L_up (J),
//   w4 conductivity (f32 W/mK),
//   w5 matter-gas contacts towards +x, +y, +z (7 bits each) | emissivity * 255 << 21,
//   w6 gas-matter contacts towards +x, +y, +z (7 bits each),
//   w7 matter-matter contacts towards +x, +y, +z (7 bits each) | internal gas-matter contacts << 21.
// Contacts count voxel faces (0.01 m2). The temperature of the matter is `(E - H0) / C`, held at
// `T_up` while the energy lies between `C T_up + H0` and `C T_up + H0 + L_up` (the latent heat of
// the next phase change of the cell).
//
// The heat pass runs every HEAT_INTERVAL ticks over the tiles that were not quiet: six pair
// phases (conduction, convection between the gas of one cell and the matter of its neighbour,
// radiation) and one pass over the cells (convection inside a cell, detection of phase changes,
// condensation of vapour). All exchanges move whole joules from one integer to another.

const NO_SLOT: u32 = 4294967295u;
const MAX_READY: u32 = 256u;
const MAX_COND: u32 = 256u;
const EV_READY: u32 = 4u;
const EV_COND: u32 = 516u;

fn hbase() -> u32 {
    return 5u * prm.tiles.w + 16u;
}

fn hw(t: u32, i: u32) -> u32 {
    return hbase() + t * 4u + i;
}

fn hlist_at(i: u32) -> u32 {
    return hbase() + 4u * prm.tiles.w + i;
}

fn hcount() -> u32 {
    return hbase() + 5u * prm.tiles.w;
}

// A tile whose matter changed (the sums of the ledger are stale, the heat pass must look again).
fn mark_matter(t: u32) {
    atomicOr(&tile[t * 4u + 2u], 1u);
    atomicStore(&tile[hw(t, 2u)], 1u);
}

// A tile whose gas changed by the heat pass: the gas kernels must look again as well.
fn mark_gas(t: u32) {
    atomicOr(&tile[t * 4u + 3u], 1u);
    atomicOr(&tile[t * 4u + 2u], 1u);
    atomicStore(&tile[hw(t, 2u)], 1u);
}

struct Mat {
    e: u32,
    c: f32,
    h0: f32,
    tup: f32,
    lup: f32,
    k: f32,
    v: vec4<u32>,
}

fn load_mat(slot: u32, m: ptr<function, Mat>) {
    let w = ms[slot * 2u];
    let v = ms[slot * 2u + 1u];
    (*m).e = me[slot];
    (*m).c = f32(w.x);
    (*m).h0 = f32(bitcast<i32>(w.y));
    (*m).tup = bitcast<f32>(w.z);
    (*m).lup = f32(w.w);
    (*m).k = bitcast<f32>(v.x);
    (*m).v = v;
}

fn mat_temp_of(c: f32, h0: f32, tup: f32, lup: f32, e: u32) -> f32 {
    if (c <= 0.0) {
        return 0.0;
    }
    let ef = f32(e);
    let lin = (ef - h0) / c;
    if (lup <= 0.0) {
        return lin;
    }
    let de = ef - (c * tup + h0);
    if (de <= 0.0) {
        return lin;
    }
    if (de < lup) {
        return tup;
    }
    return tup + (de - lup) / c;
}

fn mat_temp(m: ptr<function, Mat>) -> f32 {
    return mat_temp_of((*m).c, (*m).h0, (*m).tup, (*m).lup, (*m).e);
}

fn cnt(word: u32, axis: u32) -> u32 {
    return (word >> (7u * axis)) & 127u;
}

// Temperature (K) and heat capacity (J/K) of the gas of a cell.
fn gas_temp_cap(slot: u32, cap: ptr<function, f32>) -> f32 {
    let n0 = vec4<f32>(moles[slot * 2u]);
    let n1 = vec4<f32>(moles[slot * 2u + 1u]);
    let cvt = dot(n0, spv[2]) + dot(n1, spv[3]);
    (*cap) = cvt * 1.0e-6;
    if (cvt <= 0.0) {
        return 0.0;
    }
    return f32(energy[slot]) * 1000.0 / cvt;
}

// Whole joules moved by `g_dt` (J/K) over the difference `dtdev` (K), at most the share of the
// difference that equalises the two reservoirs of capacities `c0` and `c1`.
fn flux_j(g_dt: f32, dtdev: f32, c0: f32, c1: f32) -> i32 {
    let q = g_dt * dtdev;
    let ceff = c0 * c1 / max(c0 + c1, 1.0e-9);
    let lim = HEAT_LIMIT * ceff * abs(dtdev);
    return i32(round(clamp(q, -lim, lim)));
}

// Clamps a transfer `q` (positive from x to y) to what x holds and y can take, and the reverse
// for negative `q`.
fn clamp_xfer(q: i32, x_avail: u32, y_room: u32, y_avail: u32, x_room: u32) -> i32 {
    if (q > 0) {
        return min(q, min(i32(min(x_avail, SAT_I)), i32(min(y_room, SAT_I))));
    }
    return -min(-q, min(i32(min(y_avail, SAT_I)), i32(min(x_room, SAT_I))));
}

@compute @workgroup_size(64)
fn hage(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    if (t >= prm.tiles.w) {
        return;
    }
    let f = atomicExchange(&tile[hw(t, 2u)], 0u);
    let q = atomicLoad(&tile[hw(t, 0u)]);
    atomicStore(&tile[hw(t, 0u)], select(min(q + 1u, 255u), 0u, f != 0u));
}

@compute @workgroup_size(64)
fn hlist(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    let nt = prm.tiles.w;
    if (t >= nt) {
        return;
    }
    let tx = t % prm.tiles.x;
    let ty = (t / prm.tiles.x) % prm.tiles.y;
    let tz = t / (prm.tiles.x * prm.tiles.y);
    var q = atomicLoad(&tile[hw(t, 0u)]);
    for (var k = 0u; k < 6u; k++) {
        var o = vec3<i32>(0, 0, 0);
        let axis = k / 2u;
        let stp = select(-1, 1, (k & 1u) == 1u);
        if (axis == 0u) {
            o.x = stp;
        } else if (axis == 1u) {
            o.y = stp;
        } else {
            o.z = stp;
        }
        let nx = (i32(tx) + o.x + i32(prm.tiles.x)) % i32(prm.tiles.x);
        let ny = (i32(ty) + o.y + i32(prm.tiles.y)) % i32(prm.tiles.y);
        let nz = (i32(tz) + o.z + i32(prm.tiles.z)) % i32(prm.tiles.z);
        q = min(q, atomicLoad(&tile[hw(tile_index(vec3<u32>(u32(nx), u32(ny), u32(nz))), 0u)]));
    }
    if (q < prm.h.w) {
        let idx = atomicAdd(&tile[hcount()], 1u);
        atomicStore(&tile[hlist_at(idx)], t);
    }
}

@compute @workgroup_size(1)
fn hargs() {
    let count = atomicExchange(&tile[hcount()], 0u);
    indirect[0] = count;
    indirect[1] = 1u;
    indirect[2] = 1u;
    atomicStore(&tile[scal(4u)], count);
}

// One phase of one axis of the heat pass over the pairs of the listed tiles.
@compute @workgroup_size(256)
fn hpair(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let tile_id = atomicLoad(&tile[hlist_at(wid.x)]);
    let tx = tile_id % prm.tiles.x;
    let ty = (tile_id / prm.tiles.x) % prm.tiles.y;
    let tz = tile_id / (prm.tiles.x * prm.tiles.y);
    var l = vec3<u32>(li & 7u, (li >> 3u) & 7u, li >> 6u);
    if (AXIS == 0u) {
        l = vec3<u32>(2u * (li & 3u) + PARITY, (li >> 2u) & 7u, li >> 5u);
    } else if (AXIS == 1u) {
        l = vec3<u32>(li & 7u, 2u * ((li >> 3u) & 3u) + PARITY, li >> 5u);
    } else {
        l = vec3<u32>(li & 7u, (li >> 3u) & 7u, 2u * (li >> 6u) + PARITY);
    }
    let g = vec3<u32>(tx * 8u + l.x, ty * 8u + l.y, tz * 8u + l.z);
    var gb = g;
    gb[AXIS] = (g[AXIS] + 1u) % prm.dims[AXIS];
    if (gb[AXIS] == prm.oslot[AXIS]) {
        return; // the window border is adiabatic for matter
    }
    let sa = slot_of(g);
    let sb = slot_of(gb);
    let va = ms[sa * 2u + 1u];
    let mg = cnt(va.y, AXIS);
    let gm = cnt(va.z, AXIS);
    let mm = cnt(va.w, AXIS);
    if (mg + gm + mm == 0u) {
        return;
    }
    var ma: Mat;
    var mb: Mat;
    load_mat(sa, &ma);
    load_mat(sb, &mb);
    let has_a = ma.c > 0.0;
    let has_b = mb.c > 0.0;
    if (!has_a && !has_b) {
        return;
    }
    let tile_a = tile_index(g / 8u);
    let tile_b = tile_index(gb / 8u);
    let dt = prm.f.x;
    let tref_a = amb[(local_y(g.y) + 1u) * 4u].y;
    let tref_b = amb[(local_y(gb.y) + 1u) * 4u].y;
    var ea = ma.e;
    var eb = mb.e;
    var ua = energy[sa];
    var ub = energy[sb];
    var ta = 0.0;
    var tb = 0.0;
    if (has_a) {
        ta = mat_temp(&ma);
    }
    if (has_b) {
        tb = mat_temp(&mb);
    }
    var cga = 0.0;
    var cgb = 0.0;
    var tga = 0.0;
    var tgb = 0.0;
    if ((stat[sa].x & 1023u) > 0u) {
        tga = gas_temp_cap(sa, &cga);
    }
    if ((stat[sb].x & 1023u) > 0u) {
        tgb = gas_temp_cap(sb, &cgb);
    }
    let has_ga = cga > 0.0;
    let has_gb = cgb > 0.0;
    var matter_changed = false;
    var gas_a_changed = false;
    var gas_b_changed = false;

    // Conduction through the solid contact: harmonic mean of the conductivities.
    if (mm > 0u && has_a && has_b && ma.k + mb.k > 0.0) {
        let kh = 2.0 * ma.k * mb.k / (ma.k + mb.k);
        let g_dt = f32(mm) * 0.01 * kh / CELL_M * dt;
        // Differences from the ambient profile, so that the world at rest does not conduct.
        let dtdev = (ta - tref_a) - (tb - tref_b);
        let q = clamp_xfer(
            flux_j(g_dt, dtdev, ma.c, mb.c),
            ea,
            MAXU - eb,
            eb,
            MAXU - ea,
        );
        if (q != 0) {
            ea = ea - u32(q);
            eb = eb + u32(q);
            matter_changed = true;
        }
    }
    // Convection: the gas of one cell against the matter of the other.
    let h_a = prm.f.y * dt;
    if (gm > 0u && has_ga && has_b) {
        let dtdev = (tb - tref_b) - (tga - tref_a);
        let q = clamp_xfer(
            flux_j(h_a * f32(gm) * 0.01, dtdev, cga, mb.c),
            eb,
            (MAXU - ua) / 1000u,
            ua / 1000u,
            MAXU - eb,
        );
        if (q != 0) {
            eb = eb - u32(q);
            ua = ua + u32(q * 1000);
            matter_changed = true;
            gas_a_changed = true;
        }
    }
    if (mg > 0u && has_a && has_gb) {
        let dtdev = (ta - tref_a) - (tgb - tref_b);
        let q = clamp_xfer(
            flux_j(h_a * f32(mg) * 0.01, dtdev, cgb, ma.c),
            ea,
            (MAXU - ub) / 1000u,
            ub / 1000u,
            MAXU - ea,
        );
        if (q != 0) {
            ea = ea - u32(q);
            ub = ub + u32(q * 1000);
            matter_changed = true;
            gas_b_changed = true;
        }
    }
    // Radiation of hot matter into the face neighbour (its matter, or its gas).
    if (mg > 0u && has_a && ta > prm.f.z) {
        let emis = f32((va.y >> 21u) & 255u) / 255.0;
        let tn = select(tgb, tb, has_b);
        if (ta > tn && (has_b || has_gb)) {
            let t4 = ta * ta * ta * ta - tn * tn * tn * tn;
            let q_raw = emis * prm.f.w * f32(mg) * 0.01 * t4 * dt;
            let lim = HEAT_LIMIT * (ta - tn) * select(cgb, mb.c, has_b) * ma.c
                / max(ma.c + select(cgb, mb.c, has_b), 1.0e-9);
            let q0 = i32(round(min(q_raw, lim)));
            if (has_b) {
                let q = clamp_xfer(q0, ea, MAXU - eb, eb, MAXU - ea);
                if (q != 0) {
                    ea = ea - u32(q);
                    eb = eb + u32(q);
                    matter_changed = true;
                }
            } else {
                let q = clamp_xfer(q0, ea, (MAXU - ub) / 1000u, ub / 1000u, MAXU - ea);
                if (q != 0) {
                    ea = ea - u32(q);
                    ub = ub + u32(q * 1000);
                    matter_changed = true;
                    gas_b_changed = true;
                }
            }
        }
    }
    if (gm > 0u && has_b && tb > prm.f.z) {
        let emis = f32((mb.v.y >> 21u) & 255u) / 255.0;
        let tn = select(tga, ta, has_a);
        if (tb > tn && (has_a || has_ga)) {
            let t4 = tb * tb * tb * tb - tn * tn * tn * tn;
            let q_raw = emis * prm.f.w * f32(gm) * 0.01 * t4 * dt;
            let lim = HEAT_LIMIT * (tb - tn) * select(cga, ma.c, has_a) * mb.c
                / max(mb.c + select(cga, ma.c, has_a), 1.0e-9);
            let q0 = i32(round(min(q_raw, lim)));
            if (has_a) {
                // From b to a: a negative transfer from a to b.
                let q = clamp_xfer(-q0, ea, MAXU - eb, eb, MAXU - ea);
                if (q != 0) {
                    ea = ea - u32(q);
                    eb = eb + u32(q);
                    matter_changed = true;
                }
            } else {
                let q = clamp_xfer(q0, eb, (MAXU - ua) / 1000u, ua / 1000u, MAXU - eb);
                if (q != 0) {
                    eb = eb - u32(q);
                    ua = ua + u32(q * 1000);
                    matter_changed = true;
                    gas_a_changed = true;
                }
            }
        }
    }
    if (matter_changed) {
        me[sa] = ea;
        me[sb] = eb;
        mark_matter(tile_a);
        mark_matter(tile_b);
    }
    if (gas_a_changed) {
        energy[sa] = ua;
        mark_gas(tile_a);
    }
    if (gas_b_changed) {
        energy[sb] = ub;
        mark_gas(tile_b);
    }
}

// The cells of the listed tiles: convection between the gas and the matter inside one cell,
// phase changes that are due, condensation of vapour.
@compute @workgroup_size(256)
fn hcell(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let tile_id = atomicLoad(&tile[hlist_at(wid.x)]);
    let tx = tile_id % prm.tiles.x;
    let ty = (tile_id / prm.tiles.x) % prm.tiles.y;
    let tz = tile_id / (prm.tiles.x * prm.tiles.y);
    for (var k = 0u; k < 2u; k++) {
        let c = li + 256u * k;
        let g = vec3<u32>(tx * 8u + (c & 7u), ty * 8u + ((c >> 3u) & 7u), tz * 8u + (c >> 6u));
        let slot = slot_of(g);
        var m: Mat;
        load_mat(slot, &m);
        let vox = stat[slot].x & 1023u;
        let has_matter = m.c > 0.0;
        if (!has_matter && vox == 0u) {
            continue;
        }
        var e = m.e;
        var u = energy[slot];
        var matter_changed = false;
        var gas_changed = false;
        let aint = m.v.w >> 21u;
        if (has_matter && aint > 0u && vox > 0u) {
            var cg = 0.0;
            let tg = gas_temp_cap(slot, &cg);
            if (cg > 0.0) {
                let tm = mat_temp(&m);
                let q = clamp_xfer(
                    flux_j(prm.f.y * prm.f.x * f32(aint) * 0.01, tm - tg, cg, m.c),
                    e,
                    (MAXU - u) / 1000u,
                    u / 1000u,
                    MAXU - e,
                );
                if (q != 0) {
                    e = e - u32(q);
                    u = u + u32(q * 1000);
                    matter_changed = true;
                    gas_changed = true;
                }
            }
        }
        // Vapour above saturation condenses (whole fill steps of the liquid). What it gives up
        // goes to the matter of the cell, or to the gas where there is none.
        if (prm.h.x != NO_SLOT && vox > 0u && mget(slot, prm.h.x) >= prm.h.y) {
            var cgv = 0.0;
            let tg = gas_temp_cap(slot, &cgv);
            let nv = mget(slot, prm.h.x);
            if (tg > 200.0 && tg < 450.0 && cgv > 0.0) {
                let tc = tg - 273.15;
                let psat = prm.g.x * exp(prm.g.y * tc / (tc + prm.g.z));
                let n_sat = psat * f32(vox) * 1.0e-3 / (R_GAS * tg) * 1.0e6;
                let step = prm.h.y;
                let kk = u32(max(floor((f32(nv) - n_sat) / f32(step)), 0.0));
                let kc = min(kk, nv / step);
                if (kc > 0u) {
                    let idx = atomicAdd(&ev[1], 1u);
                    if (idx < MAX_COND) {
                        let removed = kc * step;
                        // The vapour takes its share of the gas energy with it.
                        let share = f32(removed) * cv_of(prm.h.x) / (cgv * 1.0e6);
                        let xg = min(u32(floor(f32(u) * min(share, 1.0))), u);
                        let released = xg / 1000u + kc * prm.h.z;
                        mset(slot, prm.h.x, nv - removed);
                        u = u - xg;
                        var to_gas = 0u;
                        if (has_matter) {
                            e = e + min(released, MAXU - e);
                            matter_changed = true;
                        } else {
                            u = u + min(released * 1000u, MAXU - u);
                            to_gas = 1u;
                        }
                        gas_changed = true;
                        let o = EV_COND + 4u * idx;
                        atomicStore(&ev[o], slot);
                        atomicStore(&ev[o + 1u], kc | (to_gas << 31u));
                        atomicStore(&ev[o + 2u], xg);
                        atomicStore(&ev[o + 3u], released);
                    }
                }
            }
        }
        // A phase change is due when the energy passed the latent heat of one conversion.
        if (has_matter && m.lup > 0.0 && f32(e) >= m.c * m.tup + m.h0 + m.lup) {
            let idx = atomicAdd(&ev[0], 1u);
            if (idx < MAX_READY) {
                atomicStore(&ev[EV_READY + 2u * idx], slot);
                atomicStore(&ev[EV_READY + 2u * idx + 1u], e);
            }
        }
        if (matter_changed) {
            me[slot] = e;
            mark_matter(tile_id);
        }
        if (gas_changed) {
            energy[slot] = u;
            mark_gas(tile_id);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Smoke settles. Stokes settling of the aerosol species (prm.e.z = its slot, prm.g.w = settling
// velocity / cell height in 1/s): per heat run each cell sends floor(n v dt / h) of its aerosol
// down. The share that crosses the open part of the face goes to the cell below, the rest is
// deposited on the surface under it and leaves the window (booked as exported and deposited).
// The bottom row of the window deposits everything (nothing is below it).

@compute @workgroup_size(256)
fn hsettle(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if (prm.e.z == NO_SLOT || prm.g.w <= 0.0) {
        return;
    }
    let tile_id = atomicLoad(&tile[hlist_at(wid.x)]);
    let tx = tile_id % prm.tiles.x;
    let ty = (tile_id / prm.tiles.x) % prm.tiles.y;
    let tz = tile_id / (prm.tiles.x * prm.tiles.y);
    let l = vec3<u32>(li & 7u, 2u * ((li >> 3u) & 3u) + PARITY, li >> 5u);
    // g is the lower cell of the pair, gb the one above it (the seam: gb is the bottom row).
    let g = vec3<u32>(tx * 8u + l.x, ty * 8u + l.y, tz * 8u + l.z);
    var gb = g;
    gb.y = (g.y + 1u) % prm.dims.y;
    let seam = gb.y == prm.oslot.y;
    let sa = slot_of(gb);
    let sl = slot_of(g);
    let vox = stat[sa].x & 1023u;
    let n = mget(sa, prm.e.z);
    if (vox == 0u || n == 0u) {
        return;
    }
    let frac = min(prm.g.w * prm.f.x, 0.5);
    let total = u32(floor(f32(n) * frac));
    if (total == 0u) {
        return;
    }
    var down = 0u;
    if (!seam) {
        let open = (stat[sl].y >> 8u) & 255u;
        down = min(total, u32(floor(f32(total) * f32(open) / 64.0)));
        if ((stat[sl].x & 1023u) == 0u) {
            down = 0u;
        }
        down = min(down, MAXU - mget(sl, prm.e.z));
    }
    let dep = total - down;
    var cvt = 0.0;
    let tk = gas_temp_cap(sa, &cvt);
    let per_umol_mj = cv_of(prm.e.z) * tk * 1.0e-3;
    let have = energy[sa];
    let e_down = min(u32(floor(f32(down) * per_umol_mj)), have);
    let e_dep = min(u32(floor(f32(dep) * per_umol_mj)), have - e_down);
    let tile_a = tile_index(gb / 8u);
    let tile_l = tile_index(g / 8u);
    mset(sa, prm.e.z, n - total);
    energy[sa] = have - e_down - e_dep;
    if (down > 0u) {
        mset(sl, prm.e.z, mget(sl, prm.e.z) + down);
        energy[sl] = energy[sl] + min(e_down, MAXU - energy[sl]);
        mark_gas(tile_l);
    }
    if (dep > 0u) {
        border_add(tile_a, 0u, prm.e.z, dep);
        border_add(tile_a, 2u, prm.e.z, dep);
        border_add(tile_a, 0u, 8u, e_dep);
    }
    mark_gas(tile_a);
}

// ---------------------------------------------------------------------------------------------
// The state of the cells fire asked for.

@compute @workgroup_size(64)
fn probe_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= prm.c.y) {
        return;
    }
    let slot = probes[k];
    for (var i = 0u; i < 8u; i++) {
        probe_out[k * GATH + i] = mget(slot, i);
    }
    probe_out[k * GATH + 8u] = energy[slot];
    probe_out[k * GATH + 9u] = stat[slot].x;
    probe_out[k * GATH + 10u] = me[slot];
}
