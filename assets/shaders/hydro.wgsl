// Hydro window compute kernels (cw_sim_hydro, ADR 0003).
//
// Water volume is integer: ground height in um (i32), water depth in "hydro units" HU = um of
// depth over one 0.4 m cell = 1.6e-7 m^3 (i32, always >= 0) and the volume moved across a face
// in a substep in HU. Every face volume is computed once (by the cell owning the face, then by the
// cell sending it) and applied to both neighbours, so conservation is exact and nothing needs
// atomics. The face discharge is a float state (it does not need to be conserved).
// Statistics are per-workgroup partial sums in 16-bit digit lanes, added up on the CPU.
//
// The grid is toroidal: slot = z * n + x; the window's local (0, 0) sits at slot
// (origin_x, origin_z). Local coordinates decide what is an edge.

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
    _pad: u32,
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
// boundary face volumes of the current substep: side * n + k (0 west, 1 east, 2 north, 3 south)
@group(0) @binding(5) var<storage, read_write> bv: array<i32>;
// boundary outflow accumulated over the tick (HU)
@group(0) @binding(6) var<storage, read_write> edge_acc: array<u32>;
// per-workgroup partial sums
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

const FLAG_BLOCKED: u32 = 1u;
const UPD_WORDS: u32 = 12u;
// update modes
const UPD_INIT: u32 = 1u;    // set depth, soil water, clear fluxes
const UPD_STATIC: u32 = 2u;  // set ground, soil parameters, flags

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

fn local_x(sx: u32) -> u32 { return (sx + P.n - P.origin_x) % P.n; }
fn local_z(sz: u32) -> u32 { return (sz + P.n - P.origin_z) % P.n; }

// ---------------------------------------------------------------------------------------------
// Updates from the CPU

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
    var g = gd[slot];
    if ((mode & UPD_STATIC) != 0u) {
        g.x = bitcast<i32>(updates[b + 2u]);
        soilp[slot] = vec4<u32>(updates[b + 5u], updates[b + 6u], updates[b + 7u], updates[b + 8u]);
    }
    if ((mode & UPD_INIT) != 0u) {
        g.y = bitcast<i32>(updates[b + 3u]);
        soilw[slot] = updates[b + 4u];
        flux[slot] = vec4<i32>(0, 0, 0, 0);
    }
    g.y = g.y + bitcast<i32>(updates[b + 9u]);
    gd[slot] = g;
}

// ---------------------------------------------------------------------------------------------
// Workgroup reduction of 8 lanes (sum, or max for lanes in max_mask)

var<workgroup> red: array<u32, 2048>;

fn reduce8(tid: u32, max_mask: u32) {
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            for (var l = 0u; l < 8u; l = l + 1u) {
                let a = red[tid * 8u + l];
                let b = red[(tid + s) * 8u + l];
                red[tid * 8u + l] = select(a + b, max(a, b), ((max_mask >> l) & 1u) != 0u);
            }
        }
        workgroupBarrier();
    }
}

// ---------------------------------------------------------------------------------------------
// Sources: rain, evaporation, infiltration, soil drainage. Once per tick.

@compute @workgroup_size(16, 16)
fn sources(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    var rain = 0u;
    var evap = 0u;
    var drain = 0u;
    var infil = 0u;
    if (gid.x < P.n && gid.y < P.n) {
        let i = gid.y * P.n + gid.x;
        let sp = soilp[i];
        if ((sp.w & FLAG_BLOCKED) == 0u) {
            var d = u32(gd[i].y);
            var sw = soilw[i];
            let cap = sp.x;
            if (sw > cap) {
                d = d + (sw - cap);
                sw = cap;
            }
            rain = dither(P.rain_um, hash3(i, P.tick, P.seed ^ 0x1u));
            d = d + rain;
            evap = min(dither(P.evap_um, hash3(i, P.tick, P.seed ^ 0x2u)), d);
            d = d - evap;
            let ks = bitcast<f32>(sp.y);
            infil = min(dither(ks * P.tick_dt, hash3(i, P.tick, P.seed ^ 0x3u)), min(d, cap - sw));
            d = d - infil;
            sw = sw + infil;
            if (cap > 0u && sw > 0u) {
                let kb = bitcast<f32>(sp.z);
                let sat = f32(sw) / f32(cap);
                drain = min(dither(kb * P.tick_dt * sat, hash3(i, P.tick, P.seed ^ 0x4u)), sw);
                sw = sw - drain;
            }
            gd[i].y = i32(d);
            soilw[i] = sw;
        }
    }
    red[tid * 8u + 0u] = rain & 0xFFFFu;
    red[tid * 8u + 1u] = rain >> 16u;
    red[tid * 8u + 2u] = evap & 0xFFFFu;
    red[tid * 8u + 3u] = evap >> 16u;
    red[tid * 8u + 4u] = drain & 0xFFFFu;
    red[tid * 8u + 5u] = drain >> 16u;
    red[tid * 8u + 6u] = infil & 0xFFFFu;
    red[tid * 8u + 7u] = infil >> 16u;
    reduce8(tid, 0u);
    if (tid == 0u) {
        let wg = wid.y * nwg.x + wid.x;
        for (var l = 0u; l < 8u; l = l + 1u) {
            partials[wg * 8u + l] = red[l];
        }
    }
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
    var q = q_f - P.dt * ((m_j - m_i) / P.cell_len_m + P.gravity * hfm * slope);
    q = q / (1.0 + P.gravity * P.dt * P.manning_n * P.manning_n * abs(q_f) / pow(hfm, 7.0 / 3.0));
    q = clamp(q, -60.0, 60.0);
    let v = i32(trunc(q * P.cell_len_m * P.dt / P.hu_m3));
    return FaceOut(q, v);
}

// Free outflow through the window border: Manning normal-depth discharge driven by the water
// surface slope towards the border. eta_in is the surface of the neighbour towards the interior
// (a dry neighbour pushes nothing: its surface is the ground).
fn boundary_volume(d_edge: i32, eta_edge: i32, d_in: i32, eta_in: i32) -> i32 {
    if (d_edge <= P.h_min_um || d_in <= P.h_min_um) { return 0; }
    let s = f32(eta_in - eta_edge) * 1.0e-6 / P.cell_len_m;
    if (s <= 0.0) { return 0; }
    let h = f32(d_edge) * 1.0e-6;
    let q = pow(h, 5.0 / 3.0) * sqrt(s) / P.manning_n;
    return i32(trunc(q * P.cell_len_m / P.hu_m3 * P.dt));
}

// (depth, surface) of a cell by local coordinates
fn depth_surface(lx: u32, lz: u32) -> vec2<i32> {
    let w = gd[slot_of_local(lx, lz)];
    return vec2<i32>(w.y, w.x + w.y);
}

@compute @workgroup_size(16, 16)
fn flux_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.n || gid.y >= P.n) { return; }
    let n = P.n;
    let i = gid.y * n + gid.x;
    let lx = local_x(gid.x);
    let lz = local_z(gid.y);
    let me = gd[i];
    let blocked = (soilp[i].w & FLAG_BLOCKED) != 0u;
    let f = flux[i];
    var east = FaceOut(0.0, 0);
    var south = FaceOut(0.0, 0);
    var b_w = 0;
    var b_e = 0;
    var b_n = 0;
    var b_s = 0;
    if (!blocked) {
        let eta = me.x + me.y;
        if (lx + 1u < n) {
            let j = slot_of_local(lx + 1u, lz);
            if ((soilp[j].w & FLAG_BLOCKED) == 0u) {
                let o = gd[j];
                let q_f = bitcast<f32>(f.x);
                var q_m = 0.0;
                var u_m = 0.0;
                if (lx > 0u) {
                    let w = slot_of_local(lx - 1u, lz);
                    q_m = bitcast<f32>(flux[w].x);
                    let gw = gd[w];
                    u_m = velocity(q_m, flow_depth_um(gw.x, gw.y, me.x, me.y));
                }
                var q_p = 0.0;
                var u_p = 0.0;
                if (lx + 2u < n) {
                    q_p = bitcast<f32>(flux[j].x);
                    let gp = gd[slot_of_local(lx + 2u, lz)];
                    u_p = velocity(q_p, flow_depth_um(o.x, o.y, gp.x, gp.y));
                }
                east = face(me.x, me.y, o.x, o.y, q_f, q_m, u_m, q_p, u_p);
            }
        } else if (n > 1u) {
            let w = depth_surface(lx - 1u, lz);
            b_e = boundary_volume(me.y, eta, w.x, w.y);
        }
        if (lz + 1u < n) {
            let j = slot_of_local(lx, lz + 1u);
            if ((soilp[j].w & FLAG_BLOCKED) == 0u) {
                let o = gd[j];
                let q_f = bitcast<f32>(f.y);
                var q_m = 0.0;
                var u_m = 0.0;
                if (lz > 0u) {
                    let w = slot_of_local(lx, lz - 1u);
                    q_m = bitcast<f32>(flux[w].y);
                    let gw = gd[w];
                    u_m = velocity(q_m, flow_depth_um(gw.x, gw.y, me.x, me.y));
                }
                var q_p = 0.0;
                var u_p = 0.0;
                if (lz + 2u < n) {
                    q_p = bitcast<f32>(flux[j].y);
                    let gp = gd[slot_of_local(lx, lz + 2u)];
                    u_p = velocity(q_p, flow_depth_um(o.x, o.y, gp.x, gp.y));
                }
                south = face(me.x, me.y, o.x, o.y, q_f, q_m, u_m, q_p, u_p);
            }
        } else if (n > 1u) {
            let w = depth_surface(lx, lz - 1u);
            b_s = boundary_volume(me.y, eta, w.x, w.y);
        }
        if (lx == 0u && n > 1u) {
            let w = depth_surface(1u, lz);
            b_w = boundary_volume(me.y, eta, w.x, w.y);
        }
        if (lz == 0u && n > 1u) {
            let w = depth_surface(lx, 1u);
            b_n = boundary_volume(me.y, eta, w.x, w.y);
        }
    }
    if (lx == 0u) { bv[lz] = b_w; }
    if (lx + 1u >= n) { bv[n + lz] = b_e; }
    if (lz == 0u) { bv[2u * n + lx] = b_n; }
    if (lz + 1u >= n) { bv[3u * n + lx] = b_s; }
    prop[i] = vec4<i32>(bitcast<i32>(east.q), bitcast<i32>(south.q), east.v, south.v);
}

// Each cell limits what it sends to what it holds. Every directed volume is computed once, by
// its sender, and applied to both ends by apply_pass.
@compute @workgroup_size(16, 16)
fn limit_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.n || gid.y >= P.n) { return; }
    let n = P.n;
    let i = gid.y * n + gid.x;
    let lx = local_x(gid.x);
    let lz = local_z(gid.y);
    let own = prop[i];
    var a_w = 0;
    var a_e = 0;
    var a_n = 0;
    var a_s = 0;
    if (lx + 1u < n) { a_e = max(own.z, 0); } else { a_e = bv[n + lz]; }
    if (lz + 1u < n) { a_s = max(own.w, 0); } else { a_s = bv[3u * n + lx]; }
    if (lx > 0u) { a_w = max(-prop[slot_of_local(lx - 1u, lz)].z, 0); } else { a_w = bv[lz]; }
    if (lz > 0u) { a_n = max(-prop[slot_of_local(lx, lz - 1u)].w, 0); } else { a_n = bv[2u * n + lx]; }
    let d = max(gd[i].y, 0);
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
    outv[i] = vec4<i32>(a_w, a_e, a_n, a_s);
}

// Applies the limited volumes to the depths and stores the final face velocities and volumes.
@compute @workgroup_size(16, 16)
fn apply_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.n || gid.y >= P.n) { return; }
    let n = P.n;
    let i = gid.y * n + gid.x;
    let lx = local_x(gid.x);
    let lz = local_z(gid.y);
    let o = outv[i];
    let pr = prop[i];
    var ux = 0.0;
    var uz = 0.0;
    var vx = 0;
    var vz = 0;
    var delta = -(o.x + o.y + o.z + o.w);
    if (lx > 0u) {
        delta = delta + outv[slot_of_local(lx - 1u, lz)].y;
    } else {
        edge_acc[lz] = edge_acc[lz] + u32(o.x);
    }
    if (lz > 0u) {
        delta = delta + outv[slot_of_local(lx, lz - 1u)].w;
    } else {
        edge_acc[2u * n + lx] = edge_acc[2u * n + lx] + u32(o.z);
    }
    if (lx + 1u < n) {
        let ne = outv[slot_of_local(lx + 1u, lz)].x;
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
        let ns = outv[slot_of_local(lx, lz + 1u)].z;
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
// Statistics: totals and maximum depth (per-workgroup partial sums)

@compute @workgroup_size(16, 16)
fn stats(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    var d = 0u;
    var sw = 0u;
    var wet = 0u;
    var neg = 0u;
    if (gid.x < P.n && gid.y < P.n) {
        let i = gid.y * P.n + gid.x;
        let v = gd[i].y;
        if (v < 0) { neg = 1u; } else { d = u32(v); }
        sw = soilw[i];
        if (d > 0u) { wet = 1u; }
    }
    red[tid * 8u + 0u] = d & 0xFFFFu;
    red[tid * 8u + 1u] = d >> 16u;
    red[tid * 8u + 2u] = sw & 0xFFFFu;
    red[tid * 8u + 3u] = sw >> 16u;
    red[tid * 8u + 4u] = wet;
    red[tid * 8u + 5u] = d;     // max lane
    red[tid * 8u + 6u] = neg;
    red[tid * 8u + 7u] = 0u;
    reduce8(tid, 1u << 5u);
    if (tid == 0u) {
        let wg = wid.y * nwg.x + wid.x;
        for (var l = 0u; l < 8u; l = l + 1u) {
            partials[wg * 8u + l] = red[l];
        }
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
    let shade = clamp(0.6 - 0.35 * (gx + gz), 0.15, 1.0);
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
