// Atmosphere window (M5 task A, ADR 0005). Integer state per cell of 0.8 m (one brick):
//   moles[2 * slot], moles[2 * slot + 1]  amounts of species 0..3 and 4..7 in umol (u32),
//   energy[slot]         internal energy of the gas in mJ (u32),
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
// Words of one update record, and of one gathered cell.
const REC: u32 = 16u;
const GATH: u32 = 10u;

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
    e: vec4<u32>,     // checkpoint capacity, minimap species, 0, 0
}

@group(0) @binding(0) var<uniform> prm: Params;
@group(0) @binding(1) var<uniform> spv: array<vec4<f32>, 10>; // cp, cv, M, pressure weight, D: low and high half of the species
@group(0) @binding(2) var<storage, read_write> moles: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> energy: array<u32>;
@group(0) @binding(4) var<storage, read_write> stat: array<vec2<u32>>;
// Per tile 4 words (quiet, run, dirty, changed), then the list of tiles to run (count words),
// then 16 scalars: 0 max fraction (f32 bits), 1 saturations, 2 list length, 3 awake tiles.
@group(0) @binding(5) var<storage, read_write> tile: array<atomic<u32>>;
// Per tile: [export, import][species 0..7, energy][low 16 bits, high 16 bits].
@group(0) @binding(6) var<storage, read_write> border: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> amb: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> updates: array<u32>;
@group(0) @binding(9) var<storage, read_write> gathered: array<u32>;
@group(0) @binding(10) var<storage, read_write> tsum: array<u32>;
@group(0) @binding(11) var<storage, read_write> indirect: array<u32>;
@group(0) @binding(12) var<storage, read_write> nonamb: array<atomic<u32>>;
@group(0) @binding(13) var<storage, read_write> minimap: array<u32>;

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
    let base = tile_id * 36u + (dir * 9u + q) * 2u;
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
                    atomicOr(&tile[tile_b * 4u + 3u], 1u);
                    atomicOr(&tile[tile_b * 4u + 2u], 1u);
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
                    atomicOr(&tile[tile_a * 4u + 3u], 1u);
                    atomicOr(&tile[tile_a * 4u + 2u], 1u);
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
                    atomicOr(&tile[tile_b * 4u + 3u], 1u);
                    atomicOr(&tile[tile_b * 4u + 2u], 1u);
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
            atomicOr(&tile[tile_id * 4u + 3u], 1u);
            atomicOr(&tile[tile_id * 4u + 2u], 1u);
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
}

const MODE_INIT: u32 = 1u;
const MODE_STATIC: u32 = 2u;
const MODE_ADD: u32 = 4u;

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
                let nv = u32(clamp(round(f32(old) * r), 0.0, 4294967040.0));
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
    atomicOr(&tile[tile_id * 4u + 3u], 1u);
    atomicOr(&tile[tile_id * 4u + 2u], 1u);
}

// ---------------------------------------------------------------------------------------------
// Sums per tile (only tiles that changed since the last sum), in 16-bit halves so that the
// CPU can add them exactly in 64 bits.

var<workgroup> ws: array<atomic<u32>, 18>;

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
            for (var q = 0u; q < 9u; q++) {
                var v = energy[slot];
                if (q < 8u) {
                    v = mget(slot, q);
                }
                atomicAdd(&ws[2u * q], v & 0xFFFFu);
                atomicAdd(&ws[2u * q + 1u], v >> 16u);
            }
        }
    }
    workgroupBarrier();
    if (dirty && li < 18u) {
        tsum[tile_id * 18u + li] = atomicLoad(&ws[li]);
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
    let e0 = amb[level * 4u];
    let e1 = amb[level * 4u + 1u];
    let e2 = amb[level * 4u + 2u];
    let vol = f32(vox) * 1.0e-3;
    var cvt = 0.0;
    var differs = false;
    let tol = prm.d.z;
    for (var i = 0u; i < 8u; i++) {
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
        cvt += want * cv_of(i);
        let have = f32(mget(slot, i));
        if (abs(have - want) > tol * e0.w * vol) {
            differs = true;
        }
    }
    let want_u = cvt * e0.y * 1.0e-3;
    if (abs(f32(energy[slot]) - want_u) > tol * want_u) {
        differs = true;
    }
    if (differs) {
        let idx = atomicAdd(&nonamb[0], 1u);
        if (idx < prm.e.x) {
            let o = 1u + idx * GATH;
            atomicStore(&nonamb[o], slot);
            for (var i = 0u; i < 8u; i++) {
                atomicStore(&nonamb[o + 1u + i], mget(slot, i));
            }
            atomicStore(&nonamb[o + 9u], energy[slot]);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Debug slice: one horizontal layer of the window as RGBA8 pixels (x right, z down).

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
    let nz = prm.dims.z;
    if (gid.x >= nx || gid.y >= nz) {
        return;
    }
    let ly = min(prm.c.w, prm.dims.y - 1u);
    let g = vec3<u32>(
        (gid.x + prm.oslot.x) % nx,
        (ly + prm.oslot.y) % prm.dims.y,
        (gid.y + prm.oslot.z) % nz,
    );
    let slot = slot_of(g);
    var c: Cell;
    load_cell(slot, &c);
    var rgb = vec3<f32>(0.1, 0.1, 0.1);
    if (c.vox > 0u) {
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
    minimap[gid.y * nx + gid.x] = px.x | (px.y << 8u) | (px.z << 16u) | (255u << 24u);
}
