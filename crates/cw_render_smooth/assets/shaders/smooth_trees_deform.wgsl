// Shared by the tree main and shadow passes: deforms the unit tree mesh per instance.
//
// Mesh `part`: 0 trunk (pos = (0, y, 0) along the trunk), 0.25 limb (pos on the limb axis in crown
// space), 1 foliage (pos in crown space). In crown space x and z are crown radii and y runs from
// the crown start (0) to the tree top (1). `offset` is a ring offset in trunk radii.

struct TreeIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) offset: vec3<f32>,
    // x = part, y = ambient shade weight
    @location(3) shade: vec2<f32>,
    // camera-relative anchor, yaw
    @location(4) ia: vec4<f32>,
    // height, crown start fraction, crown radius, trunk radius
    @location(5) ib: vec4<f32>,
    // trunk colour, share of the height the trunk reaches
    @location(6) ic: vec4<f32>,
    // foliage colour, seed bits
    @location(7) id: vec4<f32>,
}

// Trunks reach this far below the anchor so slopes never show a floating trunk.
const TREE_BELOW_M: f32 = 0.5;
// Trunks never get thinner than this fraction of the distance (capped), so they stay visible far out.
const TRUNK_MIN_PER_M: f32 = 0.0005;
const TRUNK_MIN_CAP_M: f32 = 0.45;

fn tree_rotate_y(v: vec3<f32>, yaw: f32) -> vec3<f32> {
    let c = cos(yaw);
    let s = sin(yaw);
    return vec3<f32>(c * v.x + s * v.z, v.y, -s * v.x + c * v.z);
}

// Camera-relative position of a vertex.
fn tree_place(v: TreeIn) -> vec3<f32> {
    let height = v.ib.x;
    let crown_start = v.ib.y;
    let crown_r = v.ib.z;
    let trunk_r = max(v.ib.w, min(length(v.ia.xyz) * TRUNK_MIN_PER_M, TRUNK_MIN_CAP_M));
    let part = v.shade.x;
    var local: vec3<f32>;
    if (part < 0.1) {
        let y = v.pos.y * v.ic.w * height - TREE_BELOW_M * (1.0 - v.pos.y);
        local = vec3<f32>(0.0, y, 0.0) + v.offset * trunk_r;
    } else {
        let y = mix(crown_start, 1.0, v.pos.y) * height;
        local = vec3<f32>(v.pos.x * crown_r, y, v.pos.z * crown_r);
        if (part < 0.5) {
            local += v.offset * trunk_r;
        }
    }
    return v.ia.xyz + tree_rotate_y(local, v.ia.w);
}

fn tree_normal(v: TreeIn) -> vec3<f32> {
    var n = v.normal;
    if (v.shade.x >= 0.5) {
        // Crown space is stretched by the radius and half the crown height.
        let crown_h = max(0.5 * (1.0 - v.ib.y) * v.ib.x, 0.05);
        n = normalize(n / vec3<f32>(max(v.ib.z, 0.05), crown_h, max(v.ib.z, 0.05)));
    }
    return tree_rotate_y(n, v.ia.w);
}

// ---- Botanical (species mesh) trees ----
// Mesh space: metres divided by the skeleton height (y up, base at 0), scaled by the instance
// height. `extra` = (part: 0 wood / 1 leaf card, style layer / 3, ambient tint / 1.25, wind weight).

struct BotIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) extra: vec4<f32>,
    @location(4) ia: vec4<f32>,
    @location(5) ib: vec4<f32>,
    @location(6) ic: vec4<f32>,
    @location(7) id: vec4<f32>,
}

// Camera-relative position of a botanical vertex; `time_s` drives the wind (0 for shadows).
fn bot_place(v: BotIn, time_s: f32) -> vec3<f32> {
    let height = v.ib.x;
    let local = v.pos * height;
    var p = v.ia.xyz + tree_rotate_y(local, v.ia.w);
    let w = v.extra.w;
    if (w > 0.0 && time_s != 0.0) {
        let phase = bitcast<u32>(v.id.w) & 0xFFFFu;
        let ph = f32(phase) * 0.0007;
        let amp = 0.045 * sqrt(height) * w;
        let gust = sin(time_s * 1.1 + ph) + 0.5 * sin(time_s * 2.3 + ph * 1.7 + p.x * 0.05);
        let flutter = sin(time_s * 7.0 + local.x * 9.0 + local.z * 7.0 + ph) * w * w;
        p += vec3<f32>(gust * amp + flutter * 0.03, flutter * 0.015, gust * amp * 0.4);
    }
    return p;
}

// ---- Felled-tree bodies (ADR 0009): a species mesh carried by a rigid body ----
// Instance: `ba` = camera-relative body pivot and tree height (m), `bb` = body rotation,
// `bc` = previous pivot (relative to this frame's camera) and the lower clip height (mesh space),
// `bd` = previous rotation, `be` = tree base in body-local metres and yaw, `bf` = bark colour and
// the upper clip height, `bg` = foliage colour and the seed (bits).

struct BotBodyIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) extra: vec4<f32>,
    @location(4) ba: vec4<f32>,
    @location(5) bb: vec4<f32>,
    @location(6) bc: vec4<f32>,
    @location(7) bd: vec4<f32>,
    @location(8) be: vec4<f32>,
    @location(9) bf: vec4<f32>,
    @location(10) bg: vec4<f32>,
}

fn body_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

// Body-local metres of a vertex of a felled tree.
fn bot_body_local(v: BotBodyIn) -> vec3<f32> {
    return v.be.xyz + tree_rotate_y(v.pos * v.ba.w, v.be.w);
}
