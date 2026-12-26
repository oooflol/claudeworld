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

// ---- Wind (shared by every swaying plant; the main passes fill it from `env`) ----

// The wind as the vertex shaders see it.
struct Wind {
    // Unit direction (x, z) the wind blows towards.
    dir: vec2<f32>,
    speed_m_s: f32,
    // Distance the gust pattern has travelled along `dir`, m.
    travel_m: f32,
    // Wind clock for the flutter, s.
    time_s: f32,
    // World (x, z) of the camera: positions are camera relative.
    origin_xz: vec2<f32>,
}

// The gust pattern repeats after this distance along the wind (keep in sync with wind.rs).
const WIND_GUST_PERIOD_M: f32 = 48.0;
// Lean of a tree crown at full load, m per square root of a metre of tree height.
const TREE_SWAY_M: f32 = 0.05;

fn wind_calm() -> Wind {
    return Wind(vec2<f32>(1.0, 0.0), 0.0, 0.0, 0.0, vec2<f32>(0.0));
}

// Gust strength at world (x, z): 0 in a lull .. 1 at a gust front. Two waves travelling with the
// wind (16 m and 48 m), their fronts bent a little across it, so gusts sweep visibly over meadows
// and crowns in unison.
fn wind_gust(w: Wind, xz: vec2<f32>) -> f32 {
    let along = dot(xz, w.dir) - w.travel_m;
    let across = dot(xz, vec2<f32>(-w.dir.y, w.dir.x));
    let k = 6.2831853 / WIND_GUST_PERIOD_M;
    let fine = sin(along * k * 3.0 + 1.3 * sin(across * 0.09));
    let swell = sin(along * k + 0.8 * sin(across * 0.05 + 1.0));
    return clamp(0.5 + 0.3 * fine + 0.2 * swell, 0.0, 1.0);
}

// Bending load relative to a 6 m/s breeze: drag grows with the square of the speed, softened at
// low speeds so a light breeze still stirs the grass; capped for storms.
fn wind_load(w: Wind) -> f32 {
    let s = w.speed_m_s / 6.0;
    return min(s * (0.5 + 0.5 * s), 3.0);
}

// Lean along the wind (unitless, times a plant's own amplitude): a steady share plus the gust.
fn wind_lean(w: Wind, xz: vec2<f32>) -> f32 {
    return wind_load(w) * (0.35 + 0.65 * wind_gust(w, xz));
}

// ---- Botanical (species mesh) trees ----
// Mesh space: metres divided by the skeleton height (y up, base at 0), scaled by the instance
// height. `extra` = (part: 0 wood / 1 leaf card, layer / 255 of the leaf style or, on wood, of the
// bark style, ambient tint / 1.25, wind weight); `normal.w` = 1 on dead weathered wood. The
// instance's `ib` = (height, autumn code, blossom code, unused), see smooth_season.wgsl.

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

// Camera-relative position of a botanical vertex swayed by `w` (`wind_calm()` for shadows). The
// whole crown leans with the travelling gust at its anchor; leaves flutter on top.
fn bot_place(v: BotIn, w: Wind) -> vec3<f32> {
    let height = v.ib.x;
    let local = v.pos * height;
    var p = v.ia.xyz + tree_rotate_y(local, v.ia.w);
    let ww = v.extra.w;
    if (ww > 0.0 && w.speed_m_s > 0.0) {
        let seed = bitcast<u32>(v.id.w);
        let ph = f32(seed & 0xFFFFu) * 0.0007;
        // Trees a few metres apart lean a little out of step.
        let jitter = vec2<f32>(sin(ph * 3.1), cos(ph * 2.3)) * 1.5;
        let anchor = w.origin_xz + v.ia.xz + jitter;
        let lean = wind_lean(w, anchor);
        let amp = TREE_SWAY_M * sqrt(height) * ww;
        let flutter = sin(w.time_s * 7.0 + local.x * 9.0 + local.z * 7.0 + ph) * ww * ww
            * (0.3 + 0.7 * wind_gust(w, anchor)) * min(wind_load(w) + 0.25, 1.5);
        let across = vec2<f32>(-w.dir.y, w.dir.x);
        let side = w.dir * (lean * amp) + across * (flutter * 0.03);
        p += vec3<f32>(side.x, flutter * 0.015 - lean * amp * 0.15 * ww, side.y);
    }
    return p;
}

// ---- Felled-tree bodies (ADR 0009): a species mesh carried by a rigid body ----
// Instance: `ba` = camera-relative body pivot and tree height (m), `bb` = body rotation,
// `bc` = previous pivot (relative to this frame's camera) and the lower clip height (mesh space),
// `bd` = previous rotation, `be` = tree base in body-local metres and yaw, `bf` = bark colour and
// the upper clip height, `bg` = foliage colour and the seed (bits), `bh` = autumn and blossom code.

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
    @location(11) bh: vec2<f32>,
}

fn body_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

// Body-local metres of a vertex of a felled tree.
fn bot_body_local(v: BotBodyIn) -> vec3<f32> {
    return v.be.xyz + tree_rotate_y(v.pos * v.ba.w, v.be.w);
}
