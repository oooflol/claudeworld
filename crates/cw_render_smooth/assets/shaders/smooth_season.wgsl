// Autumn colour of a species of its own (foliage_season.rs). Pure functions of their arguments (the
// season weights come in as `w`), appended after smooth_terrain.wgsl, whose `hue_like` they use; a
// test runs them in a compute shader.
//
// A tint code is an f32 per instance: an sRGB colour packed as r * 65536 + g * 256 + b (exact in
// an f32), or one of the negative SEASON_CODE_* values.

// No tint of its own: the season class of the leaf style decides (`season_foliage`).
const SEASON_CODE_DEFAULT: f32 = -1.0;
// Evergreen: the foliage keeps its colour all year.
const SEASON_CODE_EVERGREEN: f32 = -2.0;

// Linear colour of a tint code (>= 0).
fn tint_of_code(code: f32) -> vec3<f32> {
    let u = u32(max(code, 0.0) + 0.5);
    let s = vec3<f32>(f32((u >> 16u) & 255u), f32((u >> 8u) & 255u), f32(u & 255u)) / 255.0;
    return select(pow((s + 0.055) / 1.055, vec3<f32>(2.4)), s / 12.92, s <= vec3<f32>(0.04045));
}

// Foliage colour `c` of a species that turns to `tint` (linear), at the spring, autumn and winter
// weights `w` (summer is the rest). `h` (0..1) varies the shade per plant and staggers the turning.
fn species_foliage(c: vec3<f32>, tint: vec3<f32>, w: vec3<f32>, h: f32) -> vec3<f32> {
    let fresh = hue_like(vec3<f32>(0.40, 0.62, 0.12), c, 1.25);
    // A little redder or yellower per plant, and between the authored brightness and that of the
    // summer leaf (which carries the light and dark plants of the stand).
    let shade = tint * vec3<f32>(1.0, 0.88 + 0.24 * fract(h * 7.31), 1.0);
    let turned = mix(hue_like(shade, c, 1.6), shade, 0.5);
    let dormant = hue_like(vec3<f32>(0.32, 0.24, 0.12), c, 0.9);
    let turn_k = mix(0.75, 1.0, smoothstep(0.1, 0.35, h));
    let summer = max(1.0 - w.x - w.y - w.z, 0.0);
    return c * summer + fresh * w.x + mix(c, turned, turn_k) * w.y + dormant * w.z;
}

// Foliage colour of a plant with autumn code `code` >= 0 or evergreen.
fn coded_foliage(c: vec3<f32>, code: f32, w: vec3<f32>, h: f32) -> vec3<f32> {
    if (code < 0.0 || w.x + w.y + w.z <= 0.0) {
        return c;
    }
    return species_foliage(c, tint_of_code(code), w, h);
}
