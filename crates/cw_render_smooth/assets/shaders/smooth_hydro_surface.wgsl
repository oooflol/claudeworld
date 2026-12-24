// Hydro surface of the smooth renderer (hydro_surface.rs): one compute pass that reads the hydro
// simulation's buffers (read only) and writes, per cell of a window around the camera,
//   r = saturation of the soil store (soil water / capacity; 1 under standing water),
//   g = light scattering (1/m) of the sediment suspended in the water column.
// The terrain (wet banks) and the water (turbidity) sample it with bilinear filtering.

struct Params {
    // x = cells per side of the hydro grid, y, z = slot of local cell (0, 0), w = channels
    grid: vec4<u32>,
    // x, y = local cell of texel (0, 0), z = texels per side, w = 1 when the sediment is bound
    window: vec4<u32>,
    // Scattering per BU per metre of depth, per sediment channel.
    scatter: array<vec4<f32>, 2>,
}

@group(0) @binding(0) var<uniform> P: Params;
// Per slot: ground height in um (x) and water depth in HU = um (y).
@group(0) @binding(1) var<storage, read> gd: array<vec2<i32>>;
// Per slot: soil water in HU.
@group(0) @binding(2) var<storage, read> soil_w: array<u32>;
// Per slot: soil capacity (HU), K_s bits, K_b bits, flags.
@group(0) @binding(3) var<storage, read> soil_p: array<vec4<u32>>;
// Both halves of the suspended sediment (BU), vec4 index half * n^2 * 2 + slot * 2 + ch / 4.
@group(0) @binding(4) var<storage, read> sed: array<vec4<u32>>;
@group(0) @binding(5) var surface_out: texture_storage_2d<rgba16float, write>;

// Water thinner than this (m) has no column to be turbid in.
const MIN_DEPTH_M: f32 = 0.003;
// Standing water this deep (m) saturates the soil under it.
const SUBMERGED_M: f32 = 0.01;
// Scattering beyond this (1/m) is opaque mud anyway (keeps the half float in range).
const MAX_SCATTER: f32 = 500.0;

fn wrap(i: u32, n: u32) -> u32 {
    return select(i, i - n, i >= n);
}

@compute @workgroup_size(8, 8, 1)
fn cs_hydro_surface(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = P.window.z;
    if (id.x >= size || id.y >= size) {
        return;
    }
    let n = P.grid.x;
    let lx = P.window.x + id.x;
    let lz = P.window.y + id.y;
    if (lx >= n || lz >= n) {
        // Past the grid (a window wider than the grid): nothing known.
        textureStore(surface_out, vec2<i32>(id.xy), vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }
    let slot = wrap(lz + P.grid.z, n) * n + wrap(lx + P.grid.y, n);
    let depth_m = f32(gd[slot].y) * 1.0e-6;
    let cap = soil_p[slot].x;
    var sat = 0.0;
    if (cap > 0u) {
        sat = clamp(f32(soil_w[slot]) / f32(cap), 0.0, 1.0);
    }
    sat = select(sat, 1.0, depth_m > SUBMERGED_M);
    var b = 0.0;
    if (P.window.w != 0u && depth_m > MIN_DEPTH_M) {
        let half = n * n * 2u;
        for (var g = 0u; g < 2u; g++) {
            if (g * 4u >= P.grid.w) {
                break;
            }
            let s = max(sed[slot * 2u + g], sed[half + slot * 2u + g]);
            b += dot(vec4<f32>(s), P.scatter[g]);
        }
        b = min(b / depth_m, MAX_SCATTER);
    }
    textureStore(surface_out, vec2<i32>(id.xy), vec4<f32>(sat, b, 0.0, 1.0));
}
