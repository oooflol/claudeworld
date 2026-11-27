// Water surface of the hydro grid: exact ray / bilinear height field intersection (the same
// quadratic as hf_cell in common.wgsl, on the water level field), a block-skipping march, flow
// velocity, and the procedural ripples and foam used by the lighting pass.
// Needs water_grid.wgsl; does not use the frame uniform (the GPU test includes it alone).

// Max level per block of 8 x 8 patches (water_blocks.wgsl).
@group(2) @binding(3) var<storage, read> w_blocks: array<f32>;

const W_MAX_ITERATIONS: i32 = 360;

// Gradient of the water level (dy/dx, dy/dz) of the patch `q` at the fractions `f`.
fn w_quad_slope(q: WQuad, f: vec2<f32>) -> vec2<f32> {
    let cs = wp.geom.x;
    let la = q.a.x + q.a.y;
    let lb = q.b.x + q.b.y;
    let lc = q.c.x + q.c.y;
    let ld = q.d.x + q.d.y;
    let dx = mix(lb - la, ld - lc, f.y) / cs;
    let dz = mix(lc - la, ld - lb, f.x) / cs;
    return vec2<f32>(dx, dz);
}

// Whether the ray o + d t passes above all four corners of `q` over [ta, tb]: no crossing (the
// field is bilinear, so its maximum is at a corner).
fn w_quad_above(q: WQuad, o: vec3<f32>, d: vec3<f32>, ta: f32, tb: f32) -> bool {
    let top = max(max(q.a.x + q.a.y, q.b.x + q.b.y), max(q.c.x + q.c.y, q.d.x + q.d.y));
    return min(o.y + d.y * ta, o.y + d.y * tb) > top;
}

// First t in [ta, tb] where the ray o + d t is below the water level of the patch `q` at `pi`
// (the bilinear piece between the cell centres pi, pi + (1, 0), pi + (0, 1), pi + (1, 1)), or
// -1: an exact quadratic root, no sampling.
fn w_patch(o: vec3<f32>, d: vec3<f32>, ta: f32, tb: f32, pi: vec2<i32>, q: WQuad) -> f32 {
    let cs = wp.geom.x;
    let l00 = q.a.x + q.a.y;
    let l10 = q.b.x + q.b.y;
    let l01 = q.c.x + q.c.y;
    let l11 = q.d.x + q.d.y;
    let p0 = o + d * ta;
    if (w_quad_above(q, o, d, ta, tb)) {
        return -1.0;
    }
    let s0 = p0.x / cs - 0.5 - f32(pi.x);
    let w0 = p0.z / cs - 0.5 - f32(pi.y);
    let a = d.x / cs;
    let b = d.z / cs;
    let bb = l10 - l00;
    let cc = l01 - l00;
    let dd = l11 - l10 - l01 + l00;
    let h0 = l00 + bb * s0 + cc * w0 + dd * (s0 * w0);
    let h1 = bb * a + cc * b + dd * (a * w0 + b * s0);
    let h2 = dd * (a * b);
    let len = tb - ta;
    let c0 = p0.y - h0;
    if (c0 <= 0.0) {
        return ta;
    }
    let c1 = d.y - h1;
    let c2 = -h2;
    var tau = -1.0;
    if (abs(c2) < 1.0e-7) {
        if (c1 < 0.0) {
            tau = -c0 / c1;
        }
    } else {
        let disc = c1 * c1 - 4.0 * c2 * c0;
        if (disc >= 0.0) {
            let q = -0.5 * (c1 + select(-1.0, 1.0, c1 >= 0.0) * sqrt(disc));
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
        return ta + tau;
    }
    return -1.0;
}

fn w_inv(x: f32) -> f32 {
    if (abs(x) < 1.0e-20) {
        return select(1.0e20, -1.0e20, x < 0.0);
    }
    return 1.0 / x;
}

// First intersection of the ray `o + d t` (hydro-local metres in x and z, world metres in y,
// unit `d`) with the water surface for t in [0, t_max], or -1. The surface counts only where
// the bilinear depth exceeds W_DEPTH_MIN_M. The start of the ray must be above the water. A
// two level DDA (64 and 8 patches) skips dry ground and ground the ray passes above.
fn w_march(o: vec3<f32>, d: vec3<f32>, t_max: f32) -> f32 {
    let cs = wp.geom.x;
    let n = i32(wp.info.x);
    let nb = i32(wp.geom.y);
    let nb2 = w_nb2();
    let l2_off = w_l2_offset();
    let inv = vec2<f32>(w_inv(d.x), w_inv(d.z));
    let o2 = vec2<f32>(o.x, o.z);
    // Patches 0..n-2 cover x in [0.5 cs, (n - 0.5) cs].
    let lo = vec2<f32>(0.5 * cs);
    let hi = vec2<f32>((f32(n) - 0.5) * cs);
    let ta = (lo - o2) * inv;
    let tb = (hi - o2) * inv;
    let tlo = min(ta, tb);
    let thi = max(ta, tb);
    let t_enter = max(max(tlo.x, tlo.y), 0.0);
    let t_exit = min(min(thi.x, thi.y), t_max);
    if (t_enter >= t_exit) {
        return -1.0;
    }
    // `>=` as in w_inv: a zero component steps towards +1e20, so its boundary is ahead.
    let fwd = vec2<f32>(select(0.0, 1.0, d.x >= 0.0), select(0.0, 1.0, d.z >= 0.0));
    var t = t_enter;
    for (var it2 = 0; it2 < 96; it2++) {
        if (t >= t_exit) {
            break;
        }
        let p = o + d * t;
        let q = vec2<f32>(p.x, p.z) / cs - vec2<f32>(0.5);
        let c2 = clamp(vec2<i32>(floor(q * (1.0 / 64.0))), vec2<i32>(0), vec2<i32>(nb2 - 1));
        let xb2 = ((vec2<f32>(c2) + fwd) * 64.0 + vec2<f32>(0.5)) * cs;
        let tn2 = (xb2 - o2) * inv;
        var t2 = min(tn2.x, tn2.y);
        if (t2 <= t) {
            t2 = t + 0.001;
        }
        t2 = min(t2, t_exit);
        let mx2 = w_blocks[l2_off + u32(c2.y * nb2 + c2.x)];
        if (mx2 > -1.0e29 && min(p.y, o.y + d.y * t2) <= mx2) {
            var t1 = t;
            for (var it1 = 0; it1 < 32; it1++) {
                if (t1 >= t2) {
                    break;
                }
                let p1 = o + d * t1;
                let q1 = vec2<f32>(p1.x, p1.z) / cs - vec2<f32>(0.5);
                let b = clamp(vec2<i32>(floor(q1 * 0.125)), vec2<i32>(0), vec2<i32>(nb - 1));
                let xb = ((vec2<f32>(b) + fwd) * 8.0 + vec2<f32>(0.5)) * cs;
                let tn = (xb - o2) * inv;
                var t_blk = min(tn.x, tn.y);
                if (t_blk <= t1) {
                    t_blk = t1 + 0.001;
                }
                t_blk = min(t_blk, t2);
                let mx = w_blocks[u32(b.y * nb + b.x)];
                if (mx > -1.0e29 && min(p1.y, o.y + d.y * t_blk) <= mx) {
                    var tc = t1;
                    var cut = false;
                    for (var k = 0; k < 24; k++) {
                        let pp = o + d * min(tc + 0.002, t_blk);
                        let pi = clamp(
                            vec2<i32>(floor(vec2<f32>(pp.x, pp.z) / cs - vec2<f32>(0.5))),
                            vec2<i32>(0), vec2<i32>(n - 2));
                        let pb = (vec2<f32>(pi) + fwd + vec2<f32>(0.5)) * cs;
                        let tpn = (pb - o2) * inv;
                        let t_end = min(max(min(tpn.x, tpn.y), tc + 0.0005), t_blk);
                        // The raw patch first; a hit on a patch with a step runs this patch
                        // again with its corners cut (cutting only lowers them, so a miss on the
                        // raw patch is a miss). One intersection site keeps the loop small.
                        var q = w_quad_raw(pi.x, pi.y);
                        if (cut) {
                            q = w_cut(q, pi.x, pi.y);
                        }
                        let th = w_patch(o, d, tc, t_end, pi, q);
                        if (th >= 0.0 && !cut && w_quad_stepped(q)) {
                            cut = true;
                            continue;
                        }
                        cut = false;
                        if (th >= 0.0) {
                            let hp = o + d * th;
                            let f = vec2<f32>(hp.x, hp.z) / cs - vec2<f32>(0.5) - vec2<f32>(pi);
                            if (w_quad_eval(q, f).y > W_DEPTH_MIN_M) {
                                return th;
                            }
                        }
                        if (t_end >= t_blk) {
                            break;
                        }
                        tc = t_end;
                    }
                }
                t1 = t_blk + 0.0005;
            }
        }
        t = t2 + 0.0005;
    }
    return -1.0;
}

// Depth-averaged flow velocity (m/s) at hydro-local (x, z) from the face discharges of the cell
// containing the point, for a water depth `h` (m).
fn w_velocity(x: f32, z: f32, h: f32) -> vec2<f32> {
    let cs = wp.geom.x;
    let ci = i32(floor(x / cs));
    let cj = i32(floor(z / cs));
    let e = w_flux[w_slot(ci, cj)];
    let w = w_flux[w_slot(ci - 1, cj)];
    let nn = w_flux[w_slot(ci, cj - 1)];
    let q = vec2<f32>(
        0.5 * (bitcast<f32>(e.x) + bitcast<f32>(w.x)),
        0.5 * (bitcast<f32>(e.y) + bitcast<f32>(nn.y)));
    let v = q / max(h, 0.03);
    let s = length(v);
    return v * (min(s, 8.0) / max(s, 1.0e-6));
}

// ---------------------------------------------------------------------------------------------
// Procedural ripples and foam (value noise advected by the flow with two cross-faded phases).

fn w_hash(p: vec2<i32>) -> f32 {
    var x = bitcast<u32>(p.x) * 0x8da6b343u ^ bitcast<u32>(p.y) * 0xd8163841u;
    x = (x ^ (x >> 16u)) * 0x7feb352du;
    x = (x ^ (x >> 15u)) * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return f32(x) * (1.0 / 4294967295.0);
}

fn w_noise(p: vec2<f32>) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(w_hash(i), w_hash(i + vec2<i32>(1, 0)), u.x),
        mix(w_hash(i + vec2<i32>(0, 1)), w_hash(i + vec2<i32>(1, 1)), u.x),
        u.y);
}

// Value noise (x) and its gradient (yz).
fn w_noise_d(p: vec2<f32>) -> vec3<f32> {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let du = 6.0 * f * (1.0 - f);
    let a = w_hash(i);
    let b = w_hash(i + vec2<i32>(1, 0));
    let c = w_hash(i + vec2<i32>(0, 1));
    let d = w_hash(i + vec2<i32>(1, 1));
    let v = mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
    let dx = mix(b - a, d - c, u.y) * du.x;
    let dy = mix(c - a, d - b, u.x) * du.y;
    return vec3<f32>(v, dx, dy);
}

const W_FLOW_PERIOD_S: f32 = 3.0;

// Slope (dh/dx, dh/dz) of a ripple field of wavelength ~1/`freq` metres and unit amplitude at
// the world position `p` (m), drifting with velocity `v` (m/s) at time `t` (s): two octaves of
// value noise with analytic gradients, advected with two cross-faded phases.
fn w_ripple_slope(p: vec2<f32>, v: vec2<f32>, t: f32, freq: f32) -> vec2<f32> {
    var acc = vec2<f32>(0.0);
    for (var k = 0; k < 2; k++) {
        let ph = fract(t / W_FLOW_PERIOD_S + 0.5 * f32(k));
        let wgt = 1.0 - abs(1.0 - 2.0 * ph);
        let q = (p - v * ((ph - 0.5) * W_FLOW_PERIOD_S)) * freq;
        let n0 = w_noise_d(q);
        let n1 = w_noise_d(q * 2.7 + vec2<f32>(3.1, 7.7));
        acc += wgt * (n0.yz * 0.65 + n1.yz * (0.35 * 2.7));
    }
    return acc * freq;
}

// Foam pattern in 0..1 at the world position `p` (m), advected like the ripples.
fn w_foam_pattern(p: vec2<f32>, v: vec2<f32>, t: f32) -> f32 {
    var acc = 0.0;
    for (var k = 0; k < 2; k++) {
        let ph = fract(t / W_FLOW_PERIOD_S + 0.5 * f32(k));
        let wgt = 1.0 - abs(1.0 - 2.0 * ph);
        let q = (p - v * ((ph - 0.5) * W_FLOW_PERIOD_S)) * 3.0;
        acc += wgt * (w_noise(q) * 0.55 + w_noise(q * 2.3 + vec2<f32>(9.2, 1.7)) * 0.3
            + w_noise(q * 5.1 + vec2<f32>(4.4, 8.8)) * 0.15);
    }
    return acc;
}
