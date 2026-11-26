// Smoke grid passes: the sweep turns the atmosphere state into `dens` and the block maxima, the
// dilation spreads the maxima to the neighbours. Nothing here names a species: the extinction
// cross-section per umol of every species slot comes from the uniform (zero for gases).

@group(2) @binding(1) var<storage, read> sm_moles: array<vec4<u32>>;
@group(2) @binding(2) var<storage, read> sm_energy: array<u32>;
@group(2) @binding(3) var<storage, read> sm_stat: array<vec2<u32>>;
@group(2) @binding(4) var<storage, read_write> sm_dens: array<f32>;
@group(2) @binding(5) var<storage, read_write> sm_bl: array<f32>;
@group(2) @binding(6) var<storage, read_write> sm_occ: array<vec2<f32>>;
// Bounding box of the occupied blocks (after dilation) in LOCAL block coordinates, cleared to 0
// each frame: words 0..3 hold BBOX_BIG - minimum, words 3..6 hold maximum + 1 (so an empty box
// has word 3 = 0) and atomicMax finds both.
@group(2) @binding(7) var<storage, read_write> sm_bbox: array<atomic<u32>>;
const BBOX_BIG: u32 = 1024u;

// The value of one cell: the extinction coefficient (1/m) of its aerosols, or the overlay field
// normalised to 0..1.
fn cell_value(slot: u32) -> f32 {
    let vox = sm_stat[slot].x & sp.sweep.y;
    if (vox == 0u) {
        return 0.0;
    }
    let n0 = vec4<f32>(sm_moles[slot * 2u]);
    let n1 = vec4<f32>(sm_moles[slot * 2u + 1u]);
    if (sp.dims.w == 0u) {
        let cross_section_m2 = dot(n0, sp.coef[0]) + dot(n1, sp.coef[1]);
        return cross_section_m2 / (f32(vox) * sp.offset.w);
    }
    var value = 0.0;
    if (sp.dims.w == 1u) {
        let ngas = dot(n0, sp.gas[0]) + dot(n1, sp.gas[1]);
        if (ngas <= 0.0) {
            return 0.0;
        }
        let k = min(sp.sweep.z, 7u);
        value = select(n0, n1, k >= 4u)[k & 3u] / ngas;
    } else {
        let cv_total = (dot(n0, sp.cv[0]) + dot(n1, sp.cv[1])) * 1.0e-6;
        if (cv_total <= 0.0) {
            return 0.0;
        }
        value = f32(sm_energy[slot]) * 1.0e-3 / cv_total;
    }
    let v = select(value - sp.ov.x, sp.ov.x - value, sp.ov.w > 0.5);
    return clamp((v - sp.ov.y) / max(sp.ov.z - sp.ov.y, 1.0e-12), 0.0, 1.0);
}

var<workgroup> wg_max: atomic<u32>;

// One workgroup per block of this frame's phase; every thread one cell.
@compute @workgroup_size(4, 4, 4)
fn sweep(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    if (li == 0u) {
        atomicStore(&wg_max, 0u);
    }
    workgroupBarrier();
    let block = wid.x * sp.sweep.x + sp.oslot.w;
    let valid = block < sp.blocks.w;
    if (valid) {
        let nbx = sp.blocks.x;
        let nby = sp.blocks.y;
        let b = vec3<u32>(block % nbx, (block / nbx) % nby, block / (nbx * nby));
        let g = b * 4u + lid;
        if (all(g < sp.dims.xyz)) {
            let slot = sm_slot(g);
            var v = cell_value(slot);
            if (!(v > 0.0) || v > 1.0e12) {
                v = 0.0;
            }
            sm_dens[slot] = v;
            // Non-negative floats order like their bits.
            atomicMax(&wg_max, bitcast<u32>(v));
        }
    }
    workgroupBarrier();
    if (li == 0u && valid) {
        sm_bl[block * 2u] = bitcast<f32>(atomicLoad(&wg_max));
    }
}

// One thread per block: the largest value and visibility over the 27 blocks around it
// (toroidal in slot space, which is how local neighbours are connected).
@compute @workgroup_size(64)
fn dilate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let block = gid.x;
    if (block >= sp.blocks.w) {
        return;
    }
    let nb = vec3<i32>(sp.blocks.xyz);
    let nbx = sp.blocks.x;
    let nby = sp.blocks.y;
    let b = vec3<i32>(i32(block % nbx), i32((block / nbx) % nby), i32(block / (nbx * nby)));
    var m = 0.0;
    var vis = 0.0;
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let n = vec3<u32>((b + vec3<i32>(dx, dy, dz) + nb) % nb);
                let i = sm_block_index(n);
                let v = sm_bl[i * 2u];
                if (v > 0.0) {
                    m = max(m, v);
                    vis = max(vis, sm_bl[i * 2u + 1u]);
                }
            }
        }
    }
    sm_occ[block] = vec2<f32>(m, vis);
    if (m > 0.0) {
        let lb = vec3<u32>((b - vec3<i32>(sp.oslot.xyz >> vec3<u32>(2u)) + nb) % nb);
        atomicMax(&sm_bbox[0], BBOX_BIG - lb.x);
        atomicMax(&sm_bbox[1], BBOX_BIG - lb.y);
        atomicMax(&sm_bbox[2], BBOX_BIG - lb.z);
        atomicMax(&sm_bbox[3], lb.x + 1u);
        atomicMax(&sm_bbox[4], lb.y + 1u);
        atomicMax(&sm_bbox[5], lb.z + 1u);
    }
}
