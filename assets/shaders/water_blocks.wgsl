// Coarse max-level grid of the hydro window, rebuilt every frame (inside the lighting pass,
// before it): one thread per block of 8 x 8 patches (a patch is the bilinear piece between four
// cell centres). A block stores the highest water level (ground + depth, metres) over the 9 x 9
// nodes its patches touch, or a huge negative number when none of those nodes holds water, so
// the water march can skip dry blocks and blocks the ray passes above.

@group(2) @binding(3) var<storage, read_write> w_blocks_rw: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nb = u32(wp.geom.y);
    if (gid.x >= nb || gid.y >= nb) {
        return;
    }
    let n = i32(wp.info.x);
    let i0 = i32(gid.x) * 8;
    let j0 = i32(gid.y) * 8;
    var mx = -1.0e30;
    var wet = false;
    for (var dj = 0; dj <= 8; dj++) {
        let j = j0 + dj;
        if (j >= n) {
            break;
        }
        for (var di = 0; di <= 8; di++) {
            let i = i0 + di;
            if (i >= n) {
                break;
            }
            let g = w_node(i, j);
            mx = max(mx, g.x + g.y);
            wet = wet || g.y > 0.0;
        }
    }
    w_blocks_rw[gid.y * nb + gid.x] = select(-1.0e30, mx, wet);
}

// Level 2: the maximum of 8 x 8 blocks (thread per level 2 block), and, from thread (0, 0), whether
// the camera is under water.
@compute @workgroup_size(8, 8, 1)
fn main_l2(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nb = i32(wp.geom.y);
    let nb2 = w_nb2();
    if (i32(gid.x) >= nb2 || i32(gid.y) >= nb2) {
        return;
    }
    var mx = -1.0e30;
    for (var dj = 0; dj < 8; dj++) {
        let j = i32(gid.y) * 8 + dj;
        if (j >= nb) {
            break;
        }
        for (var di = 0; di < 8; di++) {
            let i = i32(gid.x) * 8 + di;
            if (i >= nb) {
                break;
            }
            mx = max(mx, w_blocks_rw[u32(j * nb + i)]);
        }
    }
    w_blocks_rw[w_l2_offset() + gid.y * u32(nb2) + gid.x] = mx;
    if (gid.x == 0u && gid.y == 0u) {
        let lv = w_bilinear(wp.cam.x, wp.cam.z);
        let under = lv.y > W_DEPTH_MIN_M && wp.cam.y < lv.x;
        w_blocks_rw[w_cam_offset()] = select(0.0, 1.0, under);
    }
}
