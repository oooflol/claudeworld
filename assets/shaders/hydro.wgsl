// Hydro window compute kernels (cw_sim_hydro, ADR 0003).
//
// Water volume is integer: ground height in um (i32), water depth in "hydro units" HU = um of
// depth over one 0.4 m cell = 1.6e-7 m^3 (i32, always >= 0) and the volume moved across a face
// in a substep in HU. Every face volume is computed once (by the cell owning the face, then by the
// cell sending it) and applied to both neighbours, so conservation is exact and nothing needs
// atomics for the state. The face discharge is a float state (it does not need to be conserved).
// Statistics are per-tile partial sums in 16-bit digit lanes, added up on the CPU.
//
// The grid is toroidal: slot = z * n + x; the window's local (0, 0) sits at slot
// (origin_x, origin_z). Local coordinates decide what is an edge. All kernels work on tiles of
// 16 x 16 local cells (one workgroup each), so a tile never straddles the seam of the torus.
//
// Per tick: activity (which tiles run), sources (rain, infiltration, ...), per substep the fused
// pipe pass (proposals of every face and the limit to what the sender holds, through workgroup
// memory) and the apply pass, then statistics.

struct Params {
    n: u32,
    origin_x: u32,
    origin_z: u32,
    tick: u32,
    dt: f32,            // substep length in seconds
    tick_dt: f32,       // tick length in seconds (rates of the sources kernel)
    manning_n: f32,     // s / m^(1/3)
    gravity: f32,       // m / s^2
    cell_len_m: f32,
    q_to_w: f32,        // HU/s -> m^2/s per unit width (1.6e-7 / cell_len)
    hu_m3: f32,         // m^3 per HU
    h_min_um: i32,      // faces with less flow depth than this carry nothing
    rain_um: f32,       // expected rain depth per tick in um
    evap_um: f32,       // expected evaporation per tick in um
    seed: u32,
    n_updates: u32,
    gather_base: u32,   // first record of this batch in the gather buffer
    mode: u32,          // minimap mode
    minimap_dim: u32,
    force_active: u32,
    wave_cap_m: f32,    // flow depth limit of the pressure term (wave speed limit)
    tiles: u32,         // tiles per side
    sed_on: u32,        // sediment kernels (hydro_sediment.wgsl) are enabled
    sed_ch: u32,        // sediment channels
    sed_cur: u32,       // half of the sediment buffer that holds the truth
    fld_ox: u32,        // cells of the window origin past the first block of the source field
    fld_oz: u32,
    fld_stride: u32,    // blocks per row of the source field (0 = the uniform rates)
};

@group(0) @binding(0) var<uniform> P: Params;

// ground (um) in x, depth (HU) in y
@group(0) @binding(1) var<storage, read_write> gd: array<vec2<i32>>;
// qx, qz (f32 bits, discharge per unit width in m^2/s, positive towards +x / +z) of the east and
// south face of the cell, vx, vz (HU moved across them in the substep)
@group(0) @binding(2) var<storage, read_write> flux: array<vec4<i32>>;
// soil store water (HU)
@group(0) @binding(3) var<storage, read_write> soilw: array<u32>;
// capacity (HU), K_s bits (f32 um/s), K_b bits (f32 um/s), flags (bit 0 = blocked)
@group(0) @binding(4) var<storage, read_write> soilp: array<vec4<u32>>;
// boundary outflow accumulated over the tick (HU)
@group(0) @binding(6) var<storage, read_write> edge_acc: array<u32>;
// per-tile partial sums (LANES words per tile)
@group(0) @binding(7) var<storage, read_write> partials: array<u32>;
// CPU -> GPU cell updates (12 words each)
@group(0) @binding(8) var<storage, read_write> updates: array<u32>;
// GPU -> CPU: depth and soil water of cells about to be overwritten
@group(0) @binding(9) var<storage, read_write> gathered: array<u32>;
// minimap pixels
@group(0) @binding(10) var<storage, read_write> minimap: array<u32>;
// limited outflow volumes of each cell in this substep (HU): west, east, north, south
@group(0) @binding(11) var<storage, read_write> outv: array<vec4<i32>>;
// proposed face velocities and volumes of the substep (same layout as flux)
@group(0) @binding(12) var<storage, read_write> prop: array<vec4<i32>>;
// per 16 x 16 tile: bit 0 runs the pipe passes, bit 1 runs sources and statistics (the tile holds
// cells that are not blocked, or water), bit 2 was written by the CPU this tick (wakes the 3 x 3
// tiles around it), bit 3 the tile holds suspended sediment (hydro_sediment.wgsl). The second half
// of the buffer holds per tile the number of commit words of the last sediment pass.
@group(0) @binding(13) var<storage, read_write> tile_state: array<atomic<u32>>;
// cell flags (bit 0 = blocked), a copy of soilp.w
@group(0) @binding(14) var<storage, read_write> cflags: array<u32>;
// volumes (HU) of surface water that each cell sends into the soil of its west, east, north and
// south neighbour in the lateral seepage of this tick
@group(0) @binding(15) var<storage, read_write> seepv: array<vec4<i32>>;
// source field of the climate: per block of 32 x 32 cells (in local window coordinates, the first
// block starts fld_ox / fld_oz cells before local cell 0): expected rain and snowmelt (x),
// evaporation (y) and transpiration of plants (z, HU taken from the soil store of each cell) in
// um per tick
@group(0) @binding(16) var<storage, read> fld: array<vec4<f32>>;

// Hydraulic gradient of the water table below the soil store (regional gradients are
// 0.001 to 0.05, Freeze & Cherry 1979, chapter 6).
const WATER_TABLE_GRADIENT: f32 = 0.02;
const FLAG_BLOCKED: u32 = 1u;
const UPD_WORDS: u32 = 12u;
// update modes
const UPD_INIT: u32 = 1u;    // set depth, soil water, clear fluxes
const UPD_STATIC: u32 = 2u;  // set ground, soil parameters, flags
const UPD_FLUX: u32 = 4u;    // set the face discharges (words 10, 11 as f32 bits)
// set only the root cohesion bits (1..7) of the flags (word 8); nothing else of the cell changes
const UPD_ROOTS: u32 = 8u;
const ROOT_BITS: u32 = 254u;
// Words per tile in the partial-sum buffers (keep in sync with the Rust side).
const LANES: u32 = 10u;
const TILE: u32 = 16u;

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn hash3(a: u32, b: u32, c: u32) -> u32 {
    return pcg(a ^ pcg(b ^ pcg(c)));
}

// Unbiased integer rounding of a non-negative expected value: E[result] = x.
fn dither(x: f32, h: u32) -> u32 {
    return u32(floor(x + f32(h >> 8u) * (1.0 / 16777216.0)));
}

fn slot_of_local(lx: u32, lz: u32) -> u32 {
    let sx = (lx + P.origin_x) % P.n;
    let sz = (lz + P.origin_z) % P.n;
    return sz * P.n + sx;
}

// Slot of an existing local cell (0 <= lx, lz < n) without the modulo.
fn slot_i(lx: i32, lz: i32) -> u32 {
    let n = i32(P.n);
    var sx = lx + i32(P.origin_x);
    if (sx >= n) { sx = sx - n; }
    var sz = lz + i32(P.origin_z);
    if (sz >= n) { sz = sz - n; }
    return u32(sz) * P.n + u32(sx);
}

// ---------------------------------------------------------------------------------------------
// Updates from the CPU

// Marks every cell as blocked (the state of a window that has not been filled yet).
@compute @workgroup_size(8, 8)
fn init_blocked(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.n || gid.y >= P.n) { return; }
    let i = gid.y * P.n + gid.x;
    soilp[i] = vec4<u32>(0u, 0u, 0u, FLAG_BLOCKED);
    cflags[i] = FLAG_BLOCKED;
}

@compute @workgroup_size(64)
fn gather(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= P.n_updates) { return; }
    let slot = updates[k * UPD_WORDS];
    gathered[(P.gather_base + k) * 2u] = u32(gd[slot].y);
    gathered[(P.gather_base + k) * 2u + 1u] = soilw[slot];
}

@compute @workgroup_size(64)
fn scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= P.n_updates) { return; }
    let b = k * UPD_WORDS;
    let slot = updates[b];
    let mode = updates[b + 1u];
    if (mode == UPD_ROOTS) {
        let fl = (soilp[slot].w & ~ROOT_BITS) | (updates[b + 8u] & ROOT_BITS);
        soilp[slot].w = fl;
        cflags[slot] = fl;
        return;
    }
    var g = gd[slot];
    if ((mode & UPD_STATIC) != 0u) {
        g.x = bitcast<i32>(updates[b + 2u]);
        soilp[slot] = vec4<u32>(updates[b + 5u], updates[b + 6u], updates[b + 7u], updates[b + 8u]);
        cflags[slot] = updates[b + 8u];
    }
    if ((mode & UPD_INIT) != 0u) {
        g.y = bitcast<i32>(updates[b + 3u]);
        soilw[slot] = updates[b + 4u];
        flux[slot] = vec4<i32>(0, 0, 0, 0);
    }
    if ((mode & UPD_FLUX) != 0u) {
        flux[slot] = vec4<i32>(bitcast<i32>(updates[b + 10u]), bitcast<i32>(updates[b + 11u]), 0, 0);
    }
    g.y = g.y + bitcast<i32>(updates[b + 9u]);
    gd[slot] = g;
    // Wake the tile (and, in the activity kernel, its neighbours).
    let n = P.n;
    let lx = (slot % n + n - P.origin_x) % n;
    let lz = (slot / n + n - P.origin_z) % n;
    atomicOr(&tile_state[(lz / TILE) * P.tiles + lx / TILE], 4u);
}

const DISPLACE_WORDS: u32 = 5u;
const DISPLACE_RADIUS: i32 = 32;

// Displaces water off cells whose ground was raised by an edit or settling grain, into the
// nearest Manhattan ring of live cells whose ground is below the old water surface. Runs
// sequentially on one GPU thread after `scatter` so zero CPU readback is needed and the
// transfers sum to exactly zero HU.
@compute @workgroup_size(1)
fn displace() {
    let n = i32(P.n);
    for (var k = 0u; k < P.n_updates; k = k + 1u) {
        let b = k * DISPLACE_WORDS;
        let slot = updates[b];
        let lx = i32(updates[b + 1u]);
        let lz = i32(updates[b + 2u]);
        let old_ground_um = bitcast<i32>(updates[b + 3u]);
        let rise_um = bitcast<i32>(updates[b + 4u]);
        let depth = max(gd[slot].y, 0);
        let excess = min(rise_um, depth);
        if (excess <= 0) { continue; }
        var targets: array<u32, 128>;
        var t_lx: array<u32, 128>;
        var t_lz: array<u32, 128>;
        for (var r = 1; r <= DISPLACE_RADIUS; r = r + 1) {
            var count = 0u;
            for (var dx = -r; dx <= r; dx = dx + 1) {
                let adx = abs(dx);
                let dz_abs = r - adx;
                let n_dz = select(2, 1, dz_abs == 0);
                for (var s = 0; s < n_dz; s = s + 1) {
                    let dz = select(dz_abs, -dz_abs, s == 0);
                    let nx = lx + dx;
                    let nz = lz + dz;
                    if (nx < 0 || nz < 0 || nx >= n || nz >= n) { continue; }
                    let ns = slot_i(nx, nz);
                    if ((cflags[ns] & FLAG_BLOCKED) != 0u) { continue; }
                    if (gd[ns].x - old_ground_um < depth) {
                        targets[count] = ns;
                        t_lx[count] = u32(nx);
                        t_lz[count] = u32(nz);
                        count = count + 1u;
                    }
                }
            }
            if (count > 0u) {
                let share = excess / i32(count);
                let rest = excess % i32(count);
                for (var j = 0u; j < count; j = j + 1u) {
                    let amount = share + select(0, 1, i32(j) < rest);
                    if (amount > 0) {
                        gd[targets[j]].y = gd[targets[j]].y + amount;
                        atomicOr(&tile_state[(t_lz[j] / TILE) * P.tiles + t_lx[j] / TILE], 4u);
                    }
                }
                gd[slot].y = gd[slot].y - excess;
                atomicOr(&tile_state[(u32(lz) / TILE) * P.tiles + u32(lx) / TILE], 4u);
                break;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Workgroup reduction of LANES lanes over the 64 threads of a tile (each thread handles a 2 x 2
// block of its 16 x 16 tile): sum, or max for lanes in max_mask

var<workgroup> red: array<u32, 640>;
var<workgroup> wg_flag: u32;

fn reduce_lanes(tid: u32, max_mask: u32) {
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            for (var l = 0u; l < LANES; l = l + 1u) {
                let a = red[tid * LANES + l];
                let b = red[(tid + s) * LANES + l];
                red[tid * LANES + l] = select(a + b, max(a, b), ((max_mask >> l) & 1u) != 0u);
            }
        }
        workgroupBarrier();
    }
}

// Reads the state word of the tile of this workgroup uniformly.
fn tile_word(tid: u32, t: u32) -> u32 {
    if (tid == 0u) { wg_flag = atomicLoad(&tile_state[t]); }
    workgroupBarrier();
    return workgroupUniformLoad(&wg_flag);
}

fn write_partials(tid: u32, t: u32) {
    if (tid == 0u) {
        for (var l = 0u; l < LANES; l = l + 1u) {
            partials[t * LANES + l] = red[l];
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Sources: rain, evaporation, infiltration, soil drainage. Once per tick.

// Water the plants took from the soil store of the cell in the last `source_cell` call (HU; a
// second result, which the lanes 8 and 9 of the tile sums carry).
var<private> transpired_hu: u32;

// Rain, evaporation, infiltration and drainage of the cell in slot i: (rain, evaporated,
// drained, infiltrated) in HU; the transpiration is left in `transpired_hu`.
fn source_cell(i: u32, lx: u32, lz: u32) -> vec4<u32> {
    transpired_hu = 0u;
    let sp = soilp[i];
    if ((sp.w & FLAG_BLOCKED) != 0u) { return vec4<u32>(0u); }
    var d = u32(gd[i].y);
    var sw = soilw[i];
    let cap = sp.x;
    if (sw > cap) {
        d = d + (sw - cap);
        sw = cap;
    }
    var rain_um = P.rain_um;
    var evap_um = P.evap_um;
    var transp_um = 0.0;
    if (P.fld_stride != 0u) {
        let f = fld[((P.fld_oz + lz) / 32u) * P.fld_stride + (P.fld_ox + lx) / 32u];
        rain_um = f.x;
        evap_um = f.y;
        transp_um = f.z;
    }
    let rain = dither(rain_um, hash3(i, P.tick, P.seed ^ 0x1u));
    d = d + rain;
    let evap = min(dither(evap_um, hash3(i, P.tick, P.seed ^ 0x2u)), d);
    d = d - evap;
    let ks = bitcast<f32>(sp.y);
    let infil = min(dither(ks * P.tick_dt, hash3(i, P.tick, P.seed ^ 0x3u)), min(d, cap - sw));
    d = d - infil;
    sw = sw + infil;
    // Plants draw on the soil store: never more than it holds (water that is not there cannot be
    // transpired, so the vapour of the climate gains exactly what left the store).
    if (transp_um > 0.0) {
        transpired_hu = min(dither(transp_um, hash3(i, P.tick, P.seed ^ 0x5u)), sw);
        sw = sw - transpired_hu;
    }
    var drain = 0u;
    if (cap > 0u && sw > 0u) {
        // The store rests on the water table: drainage is Darcy flow under the gradient of the
        // table, not under unit gradient.
        let kb = bitcast<f32>(sp.z) * WATER_TABLE_GRADIENT;
        let sat = f32(sw) / f32(cap);
        drain = min(dither(kb * P.tick_dt * sat, hash3(i, P.tick, P.seed ^ 0x4u)), sw);
        sw = sw - drain;
    }
    gd[i].y = i32(d);
    soilw[i] = sw;
    return vec4<u32>(rain, evap, drain, infil);
}

@compute @workgroup_size(8, 8)
fn sources(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let t = wid.y * P.tiles + wid.x;
    let st = tile_word(tid, t);
    var lo = vec4<u32>(0u);
    var hi = vec4<u32>(0u);
    var tr_lo = 0u;
    var tr_hi = 0u;
    if ((st & 2u) != 0u) {
        for (var dz = 0u; dz < 2u; dz = dz + 1u) {
            for (var dx = 0u; dx < 2u; dx = dx + 1u) {
                let lx = wid.x * TILE + lid.x * 2u + dx;
                let lz = wid.y * TILE + lid.y * 2u + dz;
                if (lx < P.n && lz < P.n) {
                    let s = source_cell(slot_i(i32(lx), i32(lz)), lx, lz);
                    lo = lo + (s & vec4<u32>(0xFFFFu));
                    hi = hi + (s >> vec4<u32>(16u));
                    tr_lo = tr_lo + (transpired_hu & 0xFFFFu);
                    tr_hi = tr_hi + (transpired_hu >> 16u);
                }
            }
        }
    }
    let b = tid * LANES;
    red[b + 0u] = lo.x;
    red[b + 1u] = hi.x;
    red[b + 2u] = lo.y;
    red[b + 3u] = hi.y;
    red[b + 4u] = lo.z;
    red[b + 5u] = hi.z;
    red[b + 6u] = lo.w;
    red[b + 7u] = hi.w;
    red[b + 8u] = tr_lo;
    red[b + 9u] = tr_hi;
    reduce_lanes(tid, 0u);
    write_partials(tid, t);
}

// ---------------------------------------------------------------------------------------------
// Lateral seepage: a cell with standing water (more than SUBMERGED_UM deep) feeds the soil store
// of each of its four neighbours that is not itself submerged, at the Darcy rate
//   Q = K_s (eta_w - h_s) / l * (t l) = K_s (eta_w - h_s) t
// with the surface water elevation eta_w of the wet cell, the water table h_s of the soil store
// of the receiver (store bottom + saturation * store depth), the cell width l (flow length and
// face width cancel) and t the thickness of the store that lies below the water surface. The
// pull form keeps it exact without atomics: `seep_prop` computes, per wet cell, the volumes it
// sends to each neighbour (limited to what the cell holds and to a quarter of the free capacity
// of the receiver) and writes them to `seepv`; `seep_apply` then takes them out of the sender
// and puts them into the receiver, each cell writing only itself. Water moves from the surface
// total to the soil total, so the ledger needs no term.

// Standing water: deeper than this (um, a tenth of a voxel; keep in sync with
// `SUBMERGED_DEPTH_UM` in units.rs).
const SUBMERGED_UM: i32 = 10000;

// Expected HU per tick that water at elevation `eta_um` (um) sends into the soil of slot `ir`
// (x), and the most the receiver accepts from one neighbour (y); zero if it takes none.
fn seep_expected(eta_um: i32, ir: u32) -> vec2<f32> {
    let sp = soilp[ir];
    let cap = sp.x;
    if ((sp.w & FLAG_BLOCKED) != 0u || cap == 0u) { return vec2<f32>(0.0, 0.0); }
    let g = gd[ir];
    let sw = soilw[ir];
    let zs = f32((sp.w >> 16u) & 0xFFFFu) * 1000.0;
    if (g.y > SUBMERGED_UM || sw >= cap || zs <= 0.0) { return vec2<f32>(0.0, 0.0); }
    let rel = eta_um - g.x;
    // head of the water above the water table of the store
    let dh = f32(rel) + zs - zs * f32(sw) / f32(cap);
    // thickness of the store under the water surface
    let t = clamp(f32(min(rel, 0)) + zs, 0.0, zs);
    if (dh <= 0.0 || t <= 0.0) { return vec2<f32>(0.0, 0.0); }
    let ks = bitcast<f32>(sp.y);
    let free = f32((cap - sw) / 4u);
    return vec2<f32>(ks * dh * t * 1.0e-18 * P.tick_dt / P.hu_m3, free);
}

@compute @workgroup_size(16, 16)
fn seep_prop(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let t = wid.y * P.tiles + wid.x;
    let st = tile_word(tid, t);
    if ((st & 2u) == 0u) { return; }
    let n = i32(P.n);
    let lx = i32(wid.x * TILE + lid.x);
    let lz = i32(wid.y * TILE + lid.y);
    if (lx >= n || lz >= n) { return; }
    let i = slot_i(lx, lz);
    var out = vec4<i32>(0, 0, 0, 0);
    let g = gd[i];
    if ((cflags[i] & FLAG_BLOCKED) == 0u && g.y > SUBMERGED_UM) {
        let eta = g.x + g.y;
        var rest = g.y;
        for (var d = 0u; d < 4u; d = d + 1u) {
            var nx = lx;
            var nz = lz;
            if (d == 0u) { nx = lx - 1; }
            if (d == 1u) { nx = lx + 1; }
            if (d == 2u) { nz = lz - 1; }
            if (d == 3u) { nz = lz + 1; }
            if (nx < 0 || nz < 0 || nx >= n || nz >= n) { continue; }
            let e = seep_expected(eta, slot_i(nx, nz));
            if (e.x > 0.0) {
                let v = min(min(dither(e.x, hash3(i, P.tick, P.seed ^ (0x30u + d))), u32(e.y)), u32(rest));
                rest = rest - i32(v);
                out[d] = i32(v);
            }
        }
    }
    seepv[i] = out;
}

fn seep_live(lx: i32, lz: i32) -> bool {
    let t = u32(lz) / TILE * P.tiles + u32(lx) / TILE;
    return (atomicLoad(&tile_state[t]) & 2u) != 0u;
}

@compute @workgroup_size(16, 16)
fn seep_apply(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let t = wid.y * P.tiles + wid.x;
    let st = tile_word(tid, t);
    if ((st & 2u) == 0u) { return; }
    let n = i32(P.n);
    let lx = i32(wid.x * TILE + lid.x);
    let lz = i32(wid.y * TILE + lid.y);
    if (lx >= n || lz >= n) { return; }
    let i = slot_i(lx, lz);
    let o = seepv[i];
    var gain = 0;
    if (lx > 0 && seep_live(lx - 1, lz)) { gain = gain + seepv[slot_i(lx - 1, lz)].y; }
    if (lx + 1 < n && seep_live(lx + 1, lz)) { gain = gain + seepv[slot_i(lx + 1, lz)].x; }
    if (lz > 0 && seep_live(lx, lz - 1)) { gain = gain + seepv[slot_i(lx, lz - 1)].w; }
    if (lz + 1 < n && seep_live(lx, lz + 1)) { gain = gain + seepv[slot_i(lx, lz + 1)].z; }
    let sent = o.x + o.y + o.z + o.w;
    if (sent != 0) { gd[i].y = gd[i].y - sent; }
    if (gain != 0) { soilw[i] = soilw[i] + u32(gain); }
}

// ---------------------------------------------------------------------------------------------
// Pipe model (O'Brien & Hapuarachchi 1993, Mei et al. 2007) with the physical pipe area
// l * h_flow, h_flow = max(eta_i, eta_j) - max(z_i, z_j), written for the discharge per unit
// width q of a face with momentum-conserving first-order upwind advection (Stelling &
// Duinmeijer 2003) and semi-implicit Manning friction (Bates, Horritt & Fewtrell 2010):
//   dq/dt = -d(q u)/dx - g h_flow (eta_j - eta_i) / l - g n^2 |q| q / h_flow^(7/3)
// The momentum flux through a cell centre comes from the face its flow arrives through. Without
// the advection term (local inertial formulation) a dam-break front runs at 0.6 of the true
// speed: a newly wet cell never receives the momentum of the flow behind it.
// The volume moved in the substep is q l dt (HU). q_m / q_p belong to the collinear faces
// before / after this one (u_m / u_p are their velocities, 0 when they do not exist or are dry).

struct FaceOut {
    q: f32,
    v: i32,
};

fn flow_depth_um(z0: i32, d0: i32, z1: i32, d1: i32) -> i32 {
    return max(z0 + d0, z1 + d1) - max(z0, z1);
}

fn velocity(q: f32, h_um: i32) -> f32 {
    if (h_um <= P.h_min_um) { return 0.0; }
    return clamp(q / (f32(h_um) * 1.0e-6), -30.0, 30.0);
}

fn face(zi: i32, di: i32, zj: i32, dj: i32, q_f: f32, q_m: f32, u_m: f32, q_p: f32, u_p: f32) -> FaceOut {
    let hf = flow_depth_um(zi, di, zj, dj);
    if (hf <= P.h_min_um) { return FaceOut(0.0, 0); }
    let hfm = f32(hf) * 1.0e-6;
    let slope = f32((zj + dj) - (zi + di)) * 1.0e-6 / P.cell_len_m;
    let u_f = velocity(q_f, hf);
    let m_i = select(q_f * u_f, q_m * u_m, 0.5 * (u_m + u_f) > 0.0);
    let m_j = select(q_p * u_p, q_f * u_f, 0.5 * (u_f + u_p) > 0.0);
    var q = q_f - P.dt * ((m_j - m_i) / P.cell_len_m + P.gravity * min(hfm, P.wave_cap_m) * slope);
    if (q_f != 0.0) {
        q = q / (1.0 + P.gravity * P.dt * P.manning_n * P.manning_n * abs(q_f) / pow(hfm, 7.0 / 3.0));
    }
    q = clamp(q, -60.0, 60.0);
    let v = i32(trunc(q * P.cell_len_m * P.dt / P.hu_m3));
    return FaceOut(q, v);
}

// Open (transmissive) border: what arrives through the last interior face leaves through the
// border, so a river runs out of the window and standing water does not drain. `q_out` is the
// discharge per unit width of that interior face, positive towards the border; the volume is
// limited later by what the edge cell holds.
fn boundary_volume(q_out: f32, d_edge: i32) -> i32 {
    if (q_out <= 0.0 || d_edge <= P.h_min_um) { return 0; }
    return i32(trunc(q_out * P.cell_len_m * P.dt / P.hu_m3));
}


// Cells of the tile and a margin of two, with their water, discharges and flags. Index
// (dz + 2) * 20 + (dx + 2) for dx, dz in -2..=17, relative to the tile origin.
var<workgroup> s_gd: array<vec2<i32>, 400>;
var<workgroup> s_q: array<vec2<f32>, 400>;
// bit 0 the cell exists (inside the window), bit 1 it is not blocked, bit 2 its tile runs
var<workgroup> s_fl: array<u32, 400>;
// Proposals (qx bits, qz bits, vx, vz) of the east and south faces of the cells -1..=15 of the
// tile: index (dz + 1) * 17 + (dx + 1).
var<workgroup> s_p: array<vec4<i32>, 289>;

fn sidx(dx: i32, dz: i32) -> u32 {
    return u32((dz + 2) * 20 + (dx + 2));
}

fn tile_runs_at(lx: i32, lz: i32) -> bool {
    let t = u32(lz) / TILE * P.tiles + u32(lx) / TILE;
    return (atomicLoad(&tile_state[t]) & 1u) != 0u;
}

// Proposal of the east and south face of the cell at (dx, dz) relative to the tile: both cells
// of a face must exist, be free of walls and lie in tiles that run (a face towards a sleeping
// tile carries nothing).
fn proposal(dx: i32, dz: i32) -> vec4<i32> {
    let c = sidx(dx, dz);
    if ((s_fl[c] & 7u) != 7u) { return vec4<i32>(0); }
    let me = s_gd[c];
    var east = FaceOut(0.0, 0);
    var south = FaceOut(0.0, 0);
    let ce = sidx(dx + 1, dz);
    if ((s_fl[ce] & 7u) == 7u && flow_depth_um(me.x, me.y, s_gd[ce].x, s_gd[ce].y) > P.h_min_um) {
        let o = s_gd[ce];
        let q_f = s_q[c].x;
        var q_m = 0.0;
        var u_m = 0.0;
        let cw = sidx(dx - 1, dz);
        if ((s_fl[cw] & 1u) != 0u) {
            q_m = s_q[cw].x;
            let gw = s_gd[cw];
            u_m = velocity(q_m, flow_depth_um(gw.x, gw.y, me.x, me.y));
        }
        var q_p = 0.0;
        var u_p = 0.0;
        let cp = sidx(dx + 2, dz);
        if ((s_fl[cp] & 1u) != 0u) {
            q_p = s_q[ce].x;
            let gp = s_gd[cp];
            u_p = velocity(q_p, flow_depth_um(o.x, o.y, gp.x, gp.y));
        }
        east = face(me.x, me.y, o.x, o.y, q_f, q_m, u_m, q_p, u_p);
    }
    let cs = sidx(dx, dz + 1);
    if ((s_fl[cs] & 7u) == 7u && flow_depth_um(me.x, me.y, s_gd[cs].x, s_gd[cs].y) > P.h_min_um) {
        let o = s_gd[cs];
        let q_f = s_q[c].y;
        var q_m = 0.0;
        var u_m = 0.0;
        let cn = sidx(dx, dz - 1);
        if ((s_fl[cn] & 1u) != 0u) {
            q_m = s_q[cn].y;
            let gw = s_gd[cn];
            u_m = velocity(q_m, flow_depth_um(gw.x, gw.y, me.x, me.y));
        }
        var q_p = 0.0;
        var u_p = 0.0;
        let cp = sidx(dx, dz + 2);
        if ((s_fl[cp] & 1u) != 0u) {
            q_p = s_q[cs].y;
            let gp = s_gd[cp];
            u_p = velocity(q_p, flow_depth_um(o.x, o.y, gp.x, gp.y));
        }
        south = face(me.x, me.y, o.x, o.y, q_f, q_m, u_m, q_p, u_p);
    }
    return vec4<i32>(bitcast<i32>(east.q), bitcast<i32>(south.q), east.v, south.v);
}

// Proposals of all faces (see `face`) and the limit to what each cell holds, for one tile of
// 16 x 16 cells. The state of the tile and a margin of two cells is staged in workgroup memory;
// the proposals of the cell row and column before the tile are recomputed here (the limit of a
// cell needs the volumes its west and north neighbours send into it), so no proposals travel
// through global memory except for the apply pass. Every directed volume is still computed once
// per sender (with identical arithmetic in every tile that needs it); each cell scales what it
// sends to what it holds with a sequential minimum, which keeps the sum exact.
@compute @workgroup_size(16, 16)
fn pipe_pass(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let t = wid.y * P.tiles + wid.x;
    let st = tile_word(tid, t);
    if ((st & 1u) == 0u) { return; }
    let n = i32(P.n);
    let bx = i32(wid.x * TILE);
    let bz = i32(wid.y * TILE);
    for (var k = tid; k < 400u; k = k + 256u) {
        let dx = i32(k % 20u) - 2;
        let dz = i32(k / 20u) - 2;
        let lx = bx + dx;
        let lz = bz + dz;
        var g = vec2<i32>(0, 0);
        var q = vec2<f32>(0.0, 0.0);
        var fl = 0u;
        if (lx >= 0 && lz >= 0 && lx < n && lz < n) {
            let s = slot_i(lx, lz);
            g = gd[s];
            let f = flux[s];
            q = vec2<f32>(bitcast<f32>(f.x), bitcast<f32>(f.y));
            fl = 1u;
            if ((cflags[s] & FLAG_BLOCKED) == 0u) { fl = fl | 2u; }
            let inside = dx >= 0 && dz >= 0 && dx < 16 && dz < 16;
            if (inside || tile_runs_at(lx, lz)) { fl = fl | 4u; }
        }
        s_gd[k] = g;
        s_q[k] = q;
        s_fl[k] = fl;
    }
    workgroupBarrier();
    for (var p = tid; p < 289u; p = p + 256u) {
        s_p[p] = proposal(i32(p % 17u) - 1, i32(p / 17u) - 1);
    }
    workgroupBarrier();
    let dx = i32(lid.x);
    let dz = i32(lid.y);
    let lx = bx + dx;
    let lz = bz + dz;
    if (lx >= n || lz >= n) { return; }
    let c = sidx(dx, dz);
    let me = s_gd[c];
    let blocked = (s_fl[c] & 2u) == 0u;
    let pi = u32((dz + 1) * 17 + dx + 1);
    let own = s_p[pi];
    var a_w = 0;
    var a_e = 0;
    var a_n = 0;
    var a_s = 0;
    if (lx + 1 < n) {
        a_e = max(own.z, 0);
    } else if (!blocked && n > 1 && lx > 0) {
        a_e = boundary_volume(s_q[sidx(dx - 1, dz)].x, me.y);
    }
    if (lz + 1 < n) {
        a_s = max(own.w, 0);
    } else if (!blocked && n > 1 && lz > 0) {
        a_s = boundary_volume(s_q[sidx(dx, dz - 1)].y, me.y);
    }
    if (lx > 0) {
        a_w = max(-s_p[pi - 1u].z, 0);
    } else if (!blocked && n > 1) {
        a_w = boundary_volume(-s_q[c].x, me.y);
    }
    if (lz > 0) {
        a_n = max(-s_p[pi - 17u].w, 0);
    } else if (!blocked && n > 1) {
        a_n = boundary_volume(-s_q[c].y, me.y);
    }
    let d = max(me.y, 0);
    let total = a_w + a_e + a_n + a_s;
    if (total > d) {
        // Scale to what is there; the sequential minimum keeps the sum exact whatever the
        // rounding of the factor.
        let k = f32(d) / f32(total);
        var rest = d;
        a_w = min(i32(floor(f32(a_w) * k)), rest);
        rest = rest - a_w;
        a_e = min(i32(floor(f32(a_e) * k)), rest);
        rest = rest - a_e;
        a_n = min(i32(floor(f32(a_n) * k)), rest);
        rest = rest - a_n;
        a_s = min(i32(floor(f32(a_s) * k)), rest);
    }
    let i = slot_i(lx, lz);
    outv[i] = vec4<i32>(a_w, a_e, a_n, a_s);
    prop[i] = own;
}

// Applies the limited volumes to the depths and stores the final face velocities and volumes.
@compute @workgroup_size(16, 16)
fn apply_pass(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let n = P.n;
    if (gid.x >= n || gid.y >= n) { return; }
    if ((atomicLoad(&tile_state[wid.y * P.tiles + wid.x]) & 1u) == 0u) { return; }
    let lx = gid.x;
    let lz = gid.y;
    let i = slot_i(i32(lx), i32(lz));
    let o = outv[i];
    let pr = prop[i];
    var ux = 0.0;
    var uz = 0.0;
    var vx = 0;
    var vz = 0;
    var delta = -(o.x + o.y + o.z + o.w);
    if (lx > 0u) {
        delta = delta + outv[slot_i(i32(lx) - 1, i32(lz))].y;
    } else {
        edge_acc[lz] = edge_acc[lz] + u32(o.x);
    }
    if (lz > 0u) {
        delta = delta + outv[slot_i(i32(lx), i32(lz) - 1)].w;
    } else {
        edge_acc[2u * n + lx] = edge_acc[2u * n + lx] + u32(o.z);
    }
    if (lx + 1u < n) {
        let ne = outv[slot_i(i32(lx) + 1, i32(lz))].x;
        delta = delta + ne;
        vx = o.y - ne;
        ux = bitcast<f32>(pr.x);
        if (vx != pr.z) {
            ux = select(0.0, ux * f32(vx) / f32(pr.z), pr.z != 0);
        }
    } else {
        edge_acc[n + lz] = edge_acc[n + lz] + u32(o.y);
    }
    if (lz + 1u < n) {
        let ns = outv[slot_i(i32(lx), i32(lz) + 1)].z;
        delta = delta + ns;
        vz = o.w - ns;
        uz = bitcast<f32>(pr.y);
        if (vz != pr.w) {
            uz = select(0.0, uz * f32(vz) / f32(pr.w), pr.w != 0);
        }
    } else {
        edge_acc[3u * n + lx] = edge_acc[3u * n + lx] + u32(o.w);
    }
    flux[i] = vec4<i32>(bitcast<i32>(ux), bitcast<i32>(uz), vx, vz);
    gd[i].y = gd[i].y + delta;
}

// ---------------------------------------------------------------------------------------------
// Tile activity: a tile runs the pipe passes when it or one of its 8 neighbours held moving water
// at the end of the previous tick (water travels less than a tile per tick) or was written by
// the CPU this tick; lane 4 of the last statistics pass counts the moving cells of every tile.
// A tile that goes to sleep has its proposals and limited volumes cleared, so awake neighbours
// see no stale outflow. A tile holds live cells (sources and statistics run) while it has cells
// that are not blocked, or water.

var<workgroup> tile_run: u32;

@compute @workgroup_size(16, 16)
fn activity(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let g = P.tiles;
    let t = wid.y * g + wid.x;
    if (lid.x == 0u && lid.y == 0u) {
        var run = P.force_active != 0u;
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let tx = i32(wid.x) + dx;
                let ty = i32(wid.y) + dy;
                if (tx >= 0 && ty >= 0 && tx < i32(g) && ty < i32(g)) {
                    let nt = u32(ty) * g + u32(tx);
                    if (partials[nt * LANES + 4u] != 0u) { run = true; }
                    if ((atomicLoad(&tile_state[nt]) & 4u) != 0u) { run = true; }
                }
            }
        }
        let own = atomicLoad(&tile_state[t]);
        let b = t * LANES;
        // (After the window scrolled, the per-tile state belongs to other cells: everything runs.)
        let live = P.force_active != 0u || (own & 4u) != 0u
            || (partials[b + 6u] >> 18u) != 0u
            || (partials[b + 0u] | partials[b + 1u] | partials[b + 2u] | partials[b + 3u]) != 0u;
        // bits 0 and 1 are replaced, bit 2 (written by the CPU) is kept: neighbours read it
        // while this runs, and it does not change here.
        let was = (own & 1u) != 0u;
        atomicStore(&tile_state[t], select(0u, 1u, run) | select(0u, 2u, live) | (own & 12u));
        tile_run = select(0u, 1u, run) | select(0u, 2u, was && !run);
    }
    workgroupBarrier();
    if ((tile_run & 2u) != 0u) {
        let x = wid.x * TILE + lid.x;
        let z = wid.y * TILE + lid.y;
        if (x < P.n && z < P.n) {
            let i = slot_i(i32(x), i32(z));
            let f = flux[i];
            flux[i] = vec4<i32>(f.x, f.y, 0, 0);
            prop[i] = vec4<i32>(0, 0, 0, 0);
            outv[i] = vec4<i32>(0, 0, 0, 0);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Statistics: totals and maxima (per-tile partial sums). Lanes: 0, 1 surface water (low and
// high 16 bits), 2, 3 soil water, 4 cells that move, 5 deepest water, 6 wet cells | negative
// cells << 9 | cells without wall << 18, 7 fastest flow (mm/s, flow depth of at least 2 cm),
// 8 the wave signal of the cells that move: sqrt(g min(depth, cap)) + 1.25 |u| in mm/s, the
// speed the time step condition is written for.

var<workgroup> st_gd: array<vec2<i32>, 289>;

// Flow depth below which the flow speed does not count for the time step: thin films empty
// into their neighbours in one substep whatever the step is (the limit pass keeps that exact),
// so their speed is a property of the step, not of the flow.
const SPEED_MIN_DEPTH_UM: i32 = 20000;
// Margin on the flow speed in the wave signal (the flow may speed up within a tick).
const SPEED_ALLOWANCE: f32 = 1.25;

// Surface difference in um across a face below which no volume moves in a substep: the volume
// g h d_eta dt^2 / HU is truncated to whole units, so for deep water 20 um do not flow at all
// and 600 um over 10 cm of water neither. Such a difference is not motion (it only waits to
// grow, for instance by the dither of rain on a lake), so it does not keep a tile awake.
fn rest_threshold_um(h_um: i32) -> i32 {
    let h = max(min(f32(h_um) * 1.0e-6, P.wave_cap_m), 1.0e-3);
    let dead = 1.0e6 * P.hu_m3 / (P.gravity * h * P.dt * P.dt);
    return max(10, i32(min(2.0 * dead, 1.0e9)));
}

@compute @workgroup_size(8, 8)
fn stats(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let t = wid.y * P.tiles + wid.x;
    let st = tile_word(tid, t);
    var d_lo = 0u;
    var d_hi = 0u;
    var s_lo = 0u;
    var s_hi = 0u;
    var moving = 0u;
    var dmax = 0u;
    var packed = 0u;
    var speed = 0u;
    var cfl = 0u;
    if ((st & 2u) != 0u) {
        let n = P.n;
        let bx = wid.x * TILE;
        let bz = wid.y * TILE;
        for (var k = tid; k < 289u; k = k + 64u) {
            let lx = bx + k % 17u;
            let lz = bz + k / 17u;
            var g = vec2<i32>(0, 0);
            if (lx < n && lz < n) { g = gd[slot_i(i32(lx), i32(lz))]; }
            st_gd[k] = g;
        }
        workgroupBarrier();
        for (var cz = 0u; cz < 2u; cz = cz + 1u) {
            for (var cx = 0u; cx < 2u; cx = cx + 1u) {
                let gx = lid.x * 2u + cx;
                let gz = lid.y * 2u + cz;
                let lx = bx + gx;
                let lz = bz + gz;
                if (lx >= n || lz >= n) { continue; }
                let i = slot_i(i32(lx), i32(lz));
                let me = st_gd[gz * 17u + gx];
                let v = me.y;
                var d = 0u;
                var neg = 0u;
                if (v < 0) { neg = 1u; } else { d = u32(v); }
                let sw = soilw[i];
                var wet = 0u;
                // Wet for the pipe passes: deep enough to carry water (rain films below the
                // minimum flow depth only wait for more).
                if (v > P.h_min_um) {
                    wet = 1u;
                    // The cell is moving when water crossed one of its faces, a face holds
                    // momentum, or the surface differs across a face by more than 10 um (the
                    // dither of rain on a lake is smaller): a lake at rest sleeps.
                    // Speed: discharge over the flow depth of the east and south faces.
                    let f = flux[i];
                    var ufast = 0.0;
                    // Discharge that moves half a unit of volume in a substep.
                    let q_rest = 0.5 * P.hu_m3 / (P.cell_len_m * P.dt);
                    var core = f.z != 0 || f.w != 0 || abs(bitcast<f32>(f.x)) > q_rest || abs(bitcast<f32>(f.y)) > q_rest;
                    if (lx + 1u < n) {
                        let o = st_gd[gz * 17u + gx + 1u];
                        let h = max(me.x + me.y, o.x + o.y) - max(me.x, o.x);
                        if (h > P.h_min_um) {
                            if (h >= SPEED_MIN_DEPTH_UM) {
                                let u = min(abs(bitcast<f32>(f.x)) / (f32(h) * 1.0e-6), 60.0);
                                speed = max(speed, u32(u * 1000.0));
                                ufast = max(ufast, u);
                            }
                            core = core || abs((o.x + o.y) - (me.x + me.y)) > rest_threshold_um(h);
                        }
                    }
                    if (lz + 1u < n) {
                        let o = st_gd[(gz + 1u) * 17u + gx];
                        let h = max(me.x + me.y, o.x + o.y) - max(me.x, o.x);
                        if (h > P.h_min_um) {
                            if (h >= SPEED_MIN_DEPTH_UM) {
                                let u = min(abs(bitcast<f32>(f.y)) / (f32(h) * 1.0e-6), 60.0);
                                speed = max(speed, u32(u * 1000.0));
                                ufast = max(ufast, u);
                            }
                            core = core || abs((o.x + o.y) - (me.x + me.y)) > rest_threshold_um(h);
                        }
                    }
                    var moves = core;
                    if (lx == 0u || lz == 0u || lx + 1u >= n || lz + 1u >= n) {
                        moves = true; // border cells may drain
                    }
                    if (moves) { moving = moving + 1u; }
                    if (core) {
                        let c = sqrt(P.gravity * min(f32(d) * 1.0e-6, P.wave_cap_m));
                        cfl = max(cfl, u32((c + SPEED_ALLOWANCE * ufast) * 1000.0));
                    }
                }
                let free = select(0u, 1u, (cflags[i] & FLAG_BLOCKED) == 0u);
                d_lo = d_lo + (d & 0xFFFFu);
                d_hi = d_hi + (d >> 16u);
                s_lo = s_lo + (sw & 0xFFFFu);
                s_hi = s_hi + (sw >> 16u);
                dmax = max(dmax, d);
                packed = packed + (wet | (neg << 9u) | (free << 18u));
            }
        }
    }
    let b = tid * LANES;
    red[b + 0u] = d_lo;
    red[b + 1u] = d_hi;
    red[b + 2u] = s_lo;
    red[b + 3u] = s_hi;
    red[b + 4u] = moving;
    red[b + 5u] = dmax;
    red[b + 6u] = packed;
    red[b + 7u] = speed;
    red[b + 8u] = cfl;
    red[b + 9u] = 0u;
    reduce_lanes(tid, (1u << 5u) | (1u << 7u) | (1u << 8u));
    write_partials(tid, t);
    if (tid == 0u) {
        // The CPU writes of this tick have been seen by the activity kernel.
        atomicAnd(&tile_state[t], 0xFFFFFFFBu);
    }
}

// ---------------------------------------------------------------------------------------------
// Minimap: one pixel per 4 x 4 cells of the window (local coordinates), RGBA8 packed in a u32.
// mode 0 depth, 1 speed, 2 soil moisture, 3 ground relief only.

fn pack(c: vec3<f32>) -> u32 {
    let v = vec3<u32>(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0 + 0.5);
    return v.x | (v.y << 8u) | (v.z << 16u) | (255u << 24u);
}

fn ground_at(lx: u32, lz: u32) -> f32 {
    let x = min(lx, P.n - 1u);
    let z = min(lz, P.n - 1u);
    return f32(gd[slot_of_local(x, z)].x) * 1.0e-6;
}

@compute @workgroup_size(8, 8)
fn minimap_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let m = P.minimap_dim;
    if (gid.x >= m || gid.y >= m) { return; }
    let bx = gid.x * 4u;
    let bz = gid.y * 4u;
    var depth_max = 0.0;
    var speed_max = 0.0;
    var sat_sum = 0.0;
    var blocked = 0.0;
    for (var dz = 0u; dz < 4u; dz = dz + 1u) {
        for (var dx = 0u; dx < 4u; dx = dx + 1u) {
            let lx = bx + dx;
            let lz = bz + dz;
            if (lx >= P.n || lz >= P.n) { continue; }
            let i = slot_of_local(lx, lz);
            let dm = f32(gd[i].y) * 1.0e-6;
            depth_max = max(depth_max, dm);
            let fl = flux[i];
            let q = vec2<f32>(bitcast<f32>(fl.x), bitcast<f32>(fl.y));
            speed_max = max(speed_max, length(q) / max(dm, 0.02));
            let sp = soilp[i];
            if (sp.x > 0u) { sat_sum = sat_sum + f32(soilw[i]) / f32(sp.x); }
            if ((sp.w & FLAG_BLOCKED) != 0u) { blocked = blocked + 1.0; }
        }
    }
    // hillshade of the ground over the block (sun from the north-west)
    let g0 = ground_at(bx + 1u, bz + 1u);
    let gx = ground_at(bx + 5u, bz + 1u) - ground_at(bx - min(bx, 3u), bz + 1u);
    let gz = ground_at(bx + 1u, bz + 5u) - ground_at(bx + 1u, bz - min(bz, 3u));
    // Lambert shading of the slope over the 8 cells (3.2 m) the differences span, sun from the
    // north-west at 45 degrees; flat ground is 0.6 and steep ground never gets darker than 0.3,
    // so a dry cell is never mistaken for a wall (which has its own colour).
    let nrm = normalize(vec3<f32>(-gx / 3.2, 1.0, -gz / 3.2));
    let shade = clamp(0.85 * dot(nrm, vec3<f32>(-0.5, 0.7071, -0.5)), 0.3, 1.0);
    var col = vec3<f32>(0.55, 0.5, 0.42) * shade;
    if (blocked > 8.0) { col = vec3<f32>(0.12, 0.12, 0.14); }
    if (P.mode == 0u) {
        if (depth_max > 0.002) {
            let t = clamp(log2(1.0 + depth_max * 8.0) / 4.0, 0.0, 1.0);
            col = mix(vec3<f32>(0.45, 0.75, 0.95), vec3<f32>(0.02, 0.1, 0.55), t);
        }
    } else if (P.mode == 1u) {
        if (depth_max > 0.002) {
            let t = clamp(speed_max / 4.0, 0.0, 1.0);
            col = mix(vec3<f32>(0.2, 0.3, 0.8), vec3<f32>(1.0, 0.9, 0.2), t);
        }
    } else if (P.mode == 2u) {
        let s = clamp(sat_sum / 16.0, 0.0, 1.0);
        col = mix(col, mix(vec3<f32>(0.75, 0.6, 0.3), vec3<f32>(0.1, 0.45, 0.85), s), 0.7);
        if (depth_max > 0.002) { col = vec3<f32>(0.05, 0.2, 0.7); }
    }
    minimap[gid.y * m + gid.x] = pack(col) ;
    // g0 only anchors the hillshade; keep the compiler from dropping the read
    if (g0 < -1.0e9) { minimap[0] = 0u; }
}
