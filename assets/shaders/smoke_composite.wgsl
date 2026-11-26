// Smoke composite: lays the reduced-resolution smoke over the lit image (before the temporal
// resolve). The four nearest smoke texels are blended with bilinear weights times a depth weight
// (the smoke march stopped at its own nearest surface), so the smoke does not leak over the edges
// of near objects. Tonemaps the smoke radiance with the curve of the lighting pass.

@group(1) @binding(0) var lit_color: texture_2d<f32>;
@group(1) @binding(1) var gb_depth: texture_2d<f32>;
@group(1) @binding(2) var smoke_tex: texture_2d<f32>;
@group(1) @binding(3) var smoke_depth: texture_2d<f32>;
@group(1) @binding(4) var out_color: texture_storage_2d<rgba16float, write>;

const SKY_DEPTH_M: f32 = 1.0e6;

@compute @workgroup_size(8, 8, 1)
fn composite(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = frame.screen.xy;
    if (gid.x >= size.x || gid.y >= size.y) {
        return;
    }
    let px = vec2<i32>(gid.xy);
    let c = textureLoad(lit_color, px, 0);
    let z = textureLoad(gb_depth, px, 0).x;
    let depth_m = select(SKY_DEPTH_M, z, z >= 0.0);
    let qsize = vec2<i32>((size + vec2<u32>(1u)) / vec2<u32>(2u));
    // Position in smoke texels with texel centres at integers (a texel covers 2 x 2 pixels).
    let qf = (vec2<f32>(px) + vec2<f32>(0.5)) * 0.5 - vec2<f32>(0.5);
    let q0 = vec2<i32>(floor(qf));
    let fr = qf - floor(qf);
    var s = vec3<f32>(0.0);
    var tr = 0.0;
    var wsum = 0.0;
    for (var k = 0; k < 4; k++) {
        let o = vec2<i32>(k & 1, k >> 1);
        let q = clamp(q0 + o, vec2<i32>(0), qsize - vec2<i32>(1));
        let bil = select(1.0 - fr.x, fr.x, o.x == 1) * select(1.0 - fr.y, fr.y, o.y == 1);
        let zq = textureLoad(smoke_depth, q, 0).x;
        let dw = 1.0 / (1.0e-3 + abs(zq - depth_m) / (0.1 * depth_m + 0.2));
        let w = bil * dw;
        let v = textureLoad(smoke_tex, q, 0);
        s += w * v.rgb;
        tr += w * v.a;
        wsum += w;
    }
    let inv = 1.0 / max(wsum, 1.0e-12);
    s *= inv;
    tr *= inv;
    var rgb = c.rgb;
    if (max(s.x, max(s.y, s.z)) > 0.0 || tr < 0.9999) {
        rgb = c.rgb * tr + aces(s * frame.params.x);
    }
    textureStore(out_color, px, vec4<f32>(rgb, c.a));
}
