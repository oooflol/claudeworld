// Octahedral tree impostors, shared by the main and the shadow pass (smooth_trees_deform.wgsl is
// prepended for `tree_rotate_y`).
//
// Species are baked on demand into an 8 x 8 grid of 96 x 96 px tiles of one array layer pair of an
// 8-pair atlas with a full mip chain (even layer: albedo rgb + coverage a, odd layer: octahedral
// normal rg + ambient tint b + leaf flag a; all premultiplied by coverage, and every mip keeps the
// coverage share of mip 0, so distant crowns do not thin out). Tile (ix, iy) shows the tree from the direction `hemi_oct_decode` of the tile centre,
// orthographically, centred on the species' bounding sphere of radius R. At runtime one
// camera-facing (main pass) or sun-facing (shadow pass) quad per tree blends the three nearest
// tiles, each re-projected onto its own image plane, so orbiting never pops.

@group(1) @binding(0) var imp_tex: texture_2d_array<f32>;
@group(1) @binding(1) var imp_samp: sampler;
// Two vec4 per species: [0] xyz = centre of the bounding sphere in unit-height tree space, w = its
// radius; [1].x = the atlas layer pair the species is resident in.
@group(1) @binding(2) var<storage, read> imp_species: array<vec4<f32>>;

const IMP_TILES: f32 = 8.0;
const IMP_TILE_PX: f32 = 96.0;
// Coarsest mip that is sampled: 96 / 2^5 = 3 texels per tile, so no texel straddles a tile border.
const IMP_MAX_LOD: f32 = 5.0;

// Hemi-octahedral decode: `e` in [-1, 1]^2 to a unit vector with y >= 0.
fn hemi_oct_decode(e: vec2<f32>) -> vec3<f32> {
    let t = vec2<f32>(e.x + e.y, e.x - e.y) * 0.5;
    let y = 1.0 - abs(t.x) - abs(t.y);
    return normalize(vec3<f32>(t.x, y, t.y));
}

// Inverse of `hemi_oct_decode` for y >= 0.
fn hemi_oct_encode(v: vec3<f32>) -> vec2<f32> {
    let t = v.xz / max(abs(v.x) + abs(v.y) + abs(v.z), 1.0e-5);
    return vec2<f32>(t.x + t.y, t.x - t.y);
}

// Full octahedral decode of the baked tile normals (the bake shader holds the encoder).
fn imp_oct_decode(e: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) {
        let xy = (1.0 - abs(n.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), n.xy >= vec2<f32>(0.0));
        n = vec3<f32>(xy.x, xy.y, n.z);
    }
    return normalize(n);
}

// Image-plane axes of a tile looking at the tree from direction `d` (tree to camera): the camera
// of the bake is `look_at_rh(centre + d, centre, +y)`.
fn imp_right(d: vec3<f32>) -> vec3<f32> {
    let r = cross(vec3<f32>(0.0, 1.0, 0.0), d);
    let l = length(r);
    return select(vec3<f32>(1.0, 0.0, 0.0), r / max(l, 1.0e-6), l > 1.0e-3);
}

// A tree's billboard: where a corner of its quad is, in camera-relative world space and in the
// tree's own (unrotated) frame.
struct ImpPlace {
    rel: vec3<f32>,
    // Offset from the quad centre in units of the quad half size, along the quad's right/up axes
    // expressed in the tree frame (so tiles can re-project it).
    q: vec3<f32>,
    // Tree to viewer (or sun) in the tree frame, y clamped into the baked hemisphere.
    view_local: vec3<f32>,
    slot: f32,
}

fn imp_corner(vid: u32) -> vec2<f32> {
    var c = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    return c[vid];
}

// `ia` = camera-relative anchor and yaw, `ib.x` = height, `ic.w` = species slot. `toward` is the
// unit direction (world) the quad faces; `NaN`-free: it may be (0,0,0), then +y is used.
fn imp_place(ia: vec4<f32>, height: f32, slot_f: f32, vid: u32, toward_world: vec3<f32>, use_camera: bool) -> ImpPlace {
    let sp = imp_species[2u * u32(slot_f + 0.5)];
    let yaw = ia.w;
    let radius = sp.w * height;
    let centre_rel = ia.xyz + tree_rotate_y(sp.xyz * height, yaw);
    var toward = toward_world;
    if (use_camera) {
        toward = -centre_rel / max(length(centre_rel), 1.0e-3);
    }
    var v = tree_rotate_y(toward, -yaw);
    v.y = max(v.y, 0.04);
    v = normalize(v);
    let right = imp_right(v);
    let up = cross(v, right);
    let c = imp_corner(vid);
    let q = right * c.x + up * c.y;
    var out: ImpPlace;
    out.rel = centre_rel + tree_rotate_y(q * radius, yaw);
    out.q = q;
    out.view_local = v;
    out.slot = slot_f;
    return out;
}

// Result of blending the three nearest tiles.
struct ImpSample {
    // Coverage, 0..1.
    alpha: f32,
    // Albedo before the per-instance tint.
    rgb: vec3<f32>,
    // Normal in the tree frame (unit, or zero where nothing is covered).
    normal: vec3<f32>,
    tint: f32,
    // 1 foliage, 0 wood.
    leaf: f32,
}

fn imp_tile(slot: u32, tile: vec2<f32>, w: f32, q: vec3<f32>, acc: ptr<function, ImpSample>, norm_acc: ptr<function, vec3<f32>>) {
    let d = hemi_oct_decode((tile + 0.5) * (2.0 / IMP_TILES) - 1.0);
    let right = imp_right(d);
    let up = cross(d, right);
    let xy = vec2<f32>(dot(q, right), dot(q, up));
    let uv = vec2<f32>(0.5 + 0.5 * xy.x, 0.5 - 0.5 * xy.y);
    let inside = select(0.0, 1.0, all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0)));
    // Mip level from the screen-space footprint of one tile texel (uniform control flow).
    let fw = max(length(dpdx(uv)), length(dpdy(uv))) * IMP_TILE_PX;
    let lod = clamp(log2(max(fw, 1.0)), 0.0, IMP_MAX_LOD);
    let half_texel = 0.5 * exp2(ceil(lod)) / IMP_TILE_PX;
    let uvc = clamp(uv, vec2<f32>(half_texel), vec2<f32>(1.0 - half_texel));
    let atlas = (tile + uvc) * (1.0 / IMP_TILES);
    let layer = i32(imp_species[2u * slot + 1u].x + 0.5) * 2;
    let a = textureSampleLevel(imp_tex, imp_samp, atlas, layer, lod);
    let nd = textureSampleLevel(imp_tex, imp_samp, atlas, layer + 1, lod);
    let k = w * inside;
    (*acc).alpha += k * a.a;
    (*acc).rgb += k * a.rgb;
    (*acc).tint += k * nd.b;
    (*acc).leaf += k * nd.a;
    // Filtered values are premultiplied by coverage: undo that before decoding the normal.
    let n = imp_oct_decode((nd.rg / max(a.a, 0.02)) * 2.0 - 1.0);
    *norm_acc += n * (k * a.a);
}

// Blends the three tiles around `view_local` (tree to viewer in the tree frame).
fn imp_sample(slot_f: f32, view_local: vec3<f32>, q: vec3<f32>) -> ImpSample {
    let slot = u32(slot_f + 0.5);
    let e = hemi_oct_encode(view_local) * 0.5 + 0.5;
    let g = clamp(e * IMP_TILES - 0.5, vec2<f32>(0.0), vec2<f32>(IMP_TILES - 1.0));
    let b = min(floor(g), vec2<f32>(IMP_TILES - 2.0));
    let f = g - b;
    var t0: vec2<f32>;
    var t1: vec2<f32>;
    var t2: vec2<f32>;
    var w: vec3<f32>;
    if (f.x + f.y < 1.0) {
        t0 = b;
        t1 = b + vec2<f32>(1.0, 0.0);
        t2 = b + vec2<f32>(0.0, 1.0);
        w = vec3<f32>(1.0 - f.x - f.y, f.x, f.y);
    } else {
        t0 = b + vec2<f32>(1.0, 1.0);
        t1 = b + vec2<f32>(1.0, 0.0);
        t2 = b + vec2<f32>(0.0, 1.0);
        w = vec3<f32>(f.x + f.y - 1.0, 1.0 - f.y, 1.0 - f.x);
    }
    var acc = ImpSample(0.0, vec3<f32>(0.0), vec3<f32>(0.0), 0.0, 0.0);
    var nrm = vec3<f32>(0.0);
    imp_tile(slot, t0, w.x, q, &acc, &nrm);
    imp_tile(slot, t1, w.y, q, &acc, &nrm);
    imp_tile(slot, t2, w.z, q, &acc, &nrm);
    let inv = 1.0 / max(acc.alpha, 1.0e-3);
    acc.rgb = acc.rgb * inv;
    acc.tint = acc.tint * inv;
    acc.leaf = acc.leaf * inv;
    acc.normal = normalize(nrm + vec3<f32>(0.0, 1.0e-4, 0.0));
    return acc;
}
