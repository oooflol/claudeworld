// Bakes one orthographic view of a botanical tree into one tile of the impostor atlas. Two
// colour targets: albedo rgb + coverage, and octahedral normal rg + ambient tint b + leaf flag a.
// Albedo carries no per-instance colour: the runtime multiplies leaves and wood by the tree's
// own foliage and trunk colour.

struct Tile {
    view_proj: mat4x4<f32>,
    // Unit direction from the tree to the baked camera.
    dir: vec4<f32>,
}
@group(0) @binding(0) var<uniform> tile: Tile;

@group(1) @binding(0) var leaf_tex: texture_2d_array<f32>;
@group(1) @binding(1) var leaf_samp: sampler;
@group(1) @binding(3) var bark_albedo: texture_2d<f32>;
@group(1) @binding(5) var bark_samp: sampler;

struct BakeIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) extra: vec4<f32>,
}

struct BakeVs {
    @builtin(position) pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) @interpolate(flat) kind: vec2<f32>,
    @location(3) tint: f32,
}

struct BakeOut {
    @location(0) albedo: vec4<f32>,
    @location(1) normal: vec4<f32>,
}

// Metres of branch per repeat of the bark texture along `v` (as in smooth_trees.wgsl).
const BARK_TILE_M: f32 = 0.9;

@vertex
fn vs_bake(v: BakeIn) -> BakeVs {
    var out: BakeVs;
    out.pos = tile.view_proj * vec4<f32>(v.pos, 1.0);
    out.normal = normalize(v.normal.xyz);
    out.uv = v.uv;
    out.kind = vec2<f32>(v.extra.x, round(v.extra.y * 255.0));
    out.tint = v.extra.z;
    return out;
}

fn oct_encode(n: vec3<f32>) -> vec2<f32> {
    let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if (n.z >= 0.0) {
        return p;
    }
    return (1.0 - abs(p.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), p >= vec2<f32>(0.0));
}

@fragment
fn fs_bake(in: BakeVs) -> BakeOut {
    let is_leaf = in.kind.x > 0.5;
    let t = textureSample(leaf_tex, leaf_samp, in.uv, i32(in.kind.y));
    // Wood is averaged over the bark texture: the tile is far too small for its detail.
    let buv = vec2<f32>(in.uv.x, in.uv.y / BARK_TILE_M);
    let b = textureSampleLevel(bark_albedo, bark_samp, buv, 4.0).rgb * (1.0 / 0.85);
    if (is_leaf && t.a < 0.5) {
        discard;
    }
    var rgb = b;
    var leaf = 0.0;
    if (is_leaf) {
        let woody = clamp((t.r - t.b - 0.05) * 8.0, 0.0, 1.0);
        rgb = mix(t.rgb, vec3<f32>(t.r * 3.0), woody);
        leaf = 1.0 - woody;
    }
    var n = normalize(in.normal);
    if (dot(n, tile.dir.xyz) < 0.0) {
        n = -n;
    }
    var out: BakeOut;
    out.albedo = vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    out.normal = vec4<f32>(oct_encode(n) * 0.5 + 0.5, clamp(in.tint, 0.0, 1.0), leaf);
    return out;
}
