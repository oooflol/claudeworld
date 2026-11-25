// Atmosphere window (M5 task A, ADR 0005). Integer state per cell of 0.8 m (one brick):
//   moles[8 * slot + i]  amount of species i in umol (u32),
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
@group(0) @binding(1) var<uniform> sp: array<vec4<f32>, 16>; // (cp, cv, M, pressure weight); (D, 0, 0, 0)
@group(0) @binding(2) var<storage, read_write> moles: array<u32>;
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
// Cells

struct Cell {
    nu: array<u32, 8>,
    uu: u32,
    vox: u32,
    n: array<f32, 8>,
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
    var ngas = 0.0;
    var nall = 0.0;
    var cvt = 0.0;
    var mass = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let n = (*c).n[i];
        ngas += n * sp[i].w;
        nall += n;
        cvt += n * sp[i].y;
        mass += n * sp[i].z;
    }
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
    for (var i = 0u; i < 8u; i++) {
        let v = moles[slot * 8u + i];
        (*c).nu[i] = v;
        (*c).n[i] = f32(v);
    }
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
    let e1 = amb[level * 4u + 1u];
    let e2 = amb[level * 4u + 2u];
    let vv = prm.b.w;
    (*c).virt = true;
    (*c).vol = vv;
    (*c).n[0] = e1.x * vv;
    (*c).n[1] = e1.y * vv;
    (*c).n[2] = e1.z * vv;
    (*c).n[3] = e1.w * vv;
    (*c).n[4] = e2.x * vv;
    (*c).n[5] = e2.y * vv;
    (*c).n[6] = e2.z * vv;
    (*c).n[7] = e2.w * vv;
    var cvt = 0.0;
    for (var i = 0u; i < 8u; i++) {
        cvt += (*c).n[i] * sp[i].y;
    }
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
    var dn: array<i32, 8>;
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
        var ns: array<f32, 8>;
        var rho_s = (*b).rho;
        var p_s = (*b).p;
        var t_s = (*b).t;
        var vol_s = (*b).vol;
        var inv_r = 0.0;
        if (a_sends) {
            ns = (*a).n;
            rho_s = (*a).rho;
            p_s = (*a).p;
            t_s = (*a).t;
            vol_s = (*a).vol;
            if (!(*b).virt) {
                inv_r = 1.0 / (*b).vol;
            }
        } else {
            ns = (*b).n;
            if (!(*a).virt) {
                inv_r = 1.0 / (*a).vol;
            }
        }
        var inv_s = 0.0;
        if (a_sends) {
            if (!(*a).virt) {
                inv_s = 1.0 / vol_s;
            }
        } else {
            if (!(*b).virt) {
                inv_s = 1.0 / vol_s;
            }
        }
        // Volume through the face: the orifice law, limited to what equalises half of the
        // pressure difference (the pressure change of sender and receiver per unit of volume).
        let dv_orifice = prm.a.y * area_m2 * dt * sqrt(2.0 * x / max(rho_s, 1.0e-6));
        let dv_eq = prm.d.w * x / (prm.b.z * max(p_s, 1.0) * (inv_s + inv_r));
        let phi_raw = min(dv_orifice, dv_eq) / vol_s;
        out.phi = phi_raw;
        let phi = min(phi_raw, prm.a.w);
        var qcp = 0.0;
        for (var i = 0u; i < 8u; i++) {
            var q = u32(min(floor(ns[i] * phi), f32(SAT_I)));
            // The receiver must have room.
            if (a_sends && !(*b).virt) {
                q = min(q, MAXU - (*b).nu[i]);
            }
            if (!a_sends && !(*a).virt) {
                q = min(q, MAXU - (*a).nu[i]);
            }
            qcp += f32(q) * sp[i].x;
            if (a_sends) {
                dn[i] += i32(q);
            } else {
                dn[i] -= i32(q);
            }
        }
        // Energy leaves as enthalpy: cp T per mole moved.
        let e = i32(min(floor(t_s * qcp * 1.0e-3), f32(SAT_I)));
        if (a_sends) {
            de += e;
        } else {
            de -= e;
        }
    }

    // Diffusion: Fick on the mole fractions and conduction on the temperature, molecular plus
    // eddy diffusivity. Equal composition and temperature move nothing.
    if ((*a).ntot > 0.0 && (*b).ntot > 0.0) {
        let conc = 0.5 * ((*a).conc + (*b).conc);
        let f = area_m2 * dt / CELL_M * conc; // umol per (m2/s)
        for (var i = 0u; i < 8u; i++) {
            if ((*a).n[i] == 0.0 && (*b).n[i] == 0.0) {
                continue;
            }
            let xa = (*a).n[i] / (*a).ntot;
            let xb = (*b).n[i] / (*b).ntot;
            var d = (sp[8u + i].x + prm.b.x) * f * (xa - xb);
            // At most an eighth of what the donor holds per phase.
            if (d > 0.0) {
                d = min(d, 0.125 * (*a).n[i]);
            } else {
                d = max(d, -0.125 * (*b).n[i]);
            }
            dn[i] += i32(round(d));
        }
        // Heat diffuses down the gradient of the deviation from the ambient profile: the
        // stratification of the reservoir (maintained by radiation and weather, M7) is not
        // mixed away by the eddy diffusion.
        let dtemp = ((*a).t - tref_a) - ((*b).t - tref_b);
        let dth = (prm.b.y + prm.b.x) * f * 0.5 * ((*a).cvm + (*b).cvm) * 1.0e-3 * dtemp;
        var h = dth;
        if (h > 0.0) {
            h = min(h, 0.125 * (*a).u);
        } else {
            h = max(h, -0.125 * (*b).u);
        }
        de += i32(round(h));
    }

    // Apply to the real cells, never beyond what a cell holds or can count.
    for (var i = 0u; i < 9u; i++) {
        var d = de;
        var nua = (*a).uu;
        var nub = (*b).uu;
        if (i < 8u) {
            d = dn[i];
            nua = (*a).nu[i];
            nub = (*b).nu[i];
        }
        if (d == 0) {
            continue;
        }
        var hi = i32(SAT_I);
        var lo = -i32(SAT_I);
        if (!(*a).virt) {
            hi = min(hi, i32(min(nua, SAT_I)));
            lo = max(lo, -i32(min(MAXU - nua, SAT_I)));
        }
        if (!(*b).virt) {
            hi = min(hi, i32(min(MAXU - nub, SAT_I)));
            lo = max(lo, -i32(min(nub, SAT_I)));
        }
        let dc = clamp(d, lo, hi);
        if (dc != d) {
            atomicAdd(&tile[scal(1u)], 1u);
        }
        d = dc;
        if (d == 0) {
            continue;
        }
        out.changed = true;
        if (!(*a).virt) {
            let v = select(nua + u32(-d), nua - u32(d), d > 0);
            if (i < 8u) {
                moles[sa * 8u + i] = v;
            } else {
                energy[sa] = v;
            }
        }
        if (!(*b).virt) {
            let v = select(nub - u32(-d), nub + u32(d), d > 0);
            if (i < 8u) {
                moles[sb * 8u + i] = v;
            } else {
                energy[sb] = v;
            }
        }
        if ((*a).virt) {
            if (d > 0) {
                border_add(tile_b, 1u, i, u32(d));
            } else {
                border_add(tile_b, 0u, i, u32(-d));
            }
        } else if ((*b).virt) {
            if (d > 0) {
                border_add(tile_a, 0u, i, u32(d));
            } else {
                border_add(tile_a, 1u, i, u32(-d));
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
        gathered[k * GATH + i] = moles[slot * 8u + i];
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
            moles[slot * 8u + i] = updates[base + 4u + i];
        }
        energy[slot] = updates[base + 12u];
    }
    if ((mode & MODE_STATIC) != 0u) {
        let new_s0 = updates[base + 2u];
        let old_vox = stat[slot].x & 1023u;
        if ((new_s0 & 1023u) == 0u && old_vox > 0u && (mode & MODE_INIT) == 0u) {
            // The cell is filled with solid: its gas goes to the reservoir.
            for (var i = 0u; i < 8u; i++) {
                border_add(tile_id, 0u, i, moles[slot * 8u + i]);
                moles[slot * 8u + i] = 0u;
            }
            border_add(tile_id, 0u, 8u, energy[slot]);
            energy[slot] = 0u;
        }
        stat[slot] = vec2<u32>(new_s0, updates[base + 3u]);
    }
    if ((mode & MODE_ADD) != 0u) {
        // Signed source terms: a removal takes at most what the cell holds, an addition at most
        // what fits; what actually moved is counted as import or export.
        for (var i = 0u; i < 9u; i++) {
            let d = bitcast<i32>(updates[base + 4u + i]);
            var old = energy[slot];
            if (i < 8u) {
                old = moles[slot * 8u + i];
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
                moles[slot * 8u + i] = nv;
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
                    v = moles[slot * 8u + q];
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
        cvt += want * sp[i].y;
        let have = f32(moles[slot * 8u + i]);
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
                atomicStore(&nonamb[o + 1u + i], moles[slot * 8u + i]);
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
                frac = c.n[min(prm.e.y, 7u)] / c.ntot;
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
