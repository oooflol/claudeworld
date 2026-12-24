// Ambient woodland particles (ambient_particles.rs), appended to smooth_terrain.wgsl for the frame
// uniform, the sun, sky and shadow helpers. One instanced draw of four-vertex strips over the lit
// HDR frame, depth tested against the opaque scene, premultiplied alpha:
//   role 0  pollen and dust: camera-facing specks lit by the sun through the shadow cascades and
//           scattered forward (bright when looking towards the sun), added to the frame;
//   role 1  leaves: lens-shaped blades tumbling in their own plane, lit from both sides with
//           some transmission, covering what is behind them;
//   role 2  fireflies: a hot core in a soft halo, emitted light added to the frame (bloom picks
//           the brightest up).
// Specks smaller than a pixel are drawn a pixel wide with their light spread over it, so distant
// motes dim instead of flickering.

// Emitted radiance of a firefly core at full flash (scene units: a sunlit ground pixel is about
// 0.25 * sun intensity).
const FIREFLY_RADIANCE: f32 = 16.0;
// Pollen scattering: a faint isotropic share plus the forward lobe of `hg_phase`.
const POLLEN_ISOTROPIC: f32 = 0.3;
const POLLEN_FORWARD: f32 = 2.0;
// Smallest drawn half size of a round speck, pixels.
const MIN_HALF_PX: f32 = 1.0;
// Width of a leaf blade relative to its length.
const LEAF_WIDTH: f32 = 0.55;
// Share of the sun a leaf transmits to its shaded side.
const LEAF_TRANSMISSION: f32 = 0.45;

struct PIn {
    @location(0) pos_size: vec4<f32>,
    @location(1) color_alpha: vec4<f32>,
    @location(2) orient: vec4<f32>,
    @location(3) misc: vec4<f32>,
}

struct POut {
    @builtin(position) pos: vec4<f32>,
    // Corner coordinates in [-1, 1].
    @location(0) uv: vec2<f32>,
    @location(1) rel: vec3<f32>,
    @location(2) @interpolate(flat) color_alpha: vec4<f32>,
    // xyz = leaf normal, w = role.
    @location(3) @interpolate(flat) normal_role: vec4<f32>,
    // Light kept after a speck was widened to the smallest drawn size.
    @location(4) @interpolate(flat) gain: f32,
    // This vertex in the previous frame's clip space (it moved by its step since).
    @location(5) prev_clip: vec4<f32>,
}

// The lit colour (premultiplied, alpha 0 for light that adds) and the motion vector, with its
// weight in alpha.
struct FOut {
    @location(0) color: vec4<f32>,
    @location(1) velocity: vec4<f32>,
}

fn particle_out(in: POut, col: vec4<f32>, weight: f32) -> FOut {
    var o: FOut;
    o.color = col;
    o.velocity = vec4<f32>(motion_vector(in.pos, in.prev_clip), 0.0, clamp(weight, 0.0, 1.0));
    return o;
}

@vertex
fn vs_ambient(@builtin(vertex_index) vi: u32, p: PIn) -> POut {
    let corner = vec2<f32>(f32(vi & 1u) * 2.0 - 1.0, f32(vi >> 1u) * 2.0 - 1.0);
    let rel = p.pos_size.xyz;
    let role = u32(p.misc.x + 0.5);
    var half = p.pos_size.w;
    var au = frame.cam_right.xyz;
    var av = frame.cam_up.xyz;
    var gain = 1.0;
    var n = p.orient.xyz;
    if (role == 1u) {
        // The blade's plane, turned by its in-plane angle.
        let helper = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.x) > 0.9);
        let t = normalize(cross(n, helper));
        let b = cross(n, t);
        let cs = cos(p.orient.w);
        let sn = sin(p.orient.w);
        au = (t * cs + b * sn) * LEAF_WIDTH;
        av = b * cs - t * sn;
    } else {
        let depth = max(dot(rel, frame.cam_fwd.xyz), 0.05);
        let px_m = 2.0 * depth * frame.cam_fwd.w / max(frame.jitter.w, 1.0);
        let min_half = MIN_HALF_PX * px_m;
        if (half < min_half) {
            gain = (half * half) / (min_half * min_half);
            half = min_half;
        }
    }
    let world = rel + (au * corner.x + av * corner.y) * half;
    var out: POut;
    out.pos = frame.view_proj * vec4<f32>(world, 1.0);
    out.uv = corner;
    out.rel = world;
    out.color_alpha = p.color_alpha;
    out.normal_role = vec4<f32>(n, f32(role));
    out.gain = gain;
    out.prev_clip = frame.prev_view_proj * vec4<f32>(world - p.misc.yzw, 1.0);
    return out;
}

// Sunlight reaching a particle at `rel` through the cascades and the clouds.
fn particle_sun(rel: vec3<f32>, n: vec3<f32>, ndl: f32) -> vec3<f32> {
    if (frame.sun.w <= 0.0) {
        return vec3<f32>(0.0);
    }
    let vis = sun_visibility(rel, n, dot(rel, frame.cam_fwd.xyz), ndl) * cloud_sun_shadow(rel);
    return sun_color() * (frame.sun.w * vis);
}

@fragment
fn fs_ambient(in: POut) -> FOut {
    g_frag_xy = in.pos.xy;
    let role = u32(in.normal_role.w + 0.5);
    let r2 = dot(in.uv, in.uv);
    let albedo = in.color_alpha.rgb;
    let alpha = in.color_alpha.a;
    // A leaf is a lens-shaped blade, pointed at both ends and widest in the middle (the edge
    // distance and its derivative are taken before any branch).
    let v = in.uv.y;
    let edge = pow(max(1.0 - v * v, 0.0), 0.7) - abs(in.uv.x);
    let aa = max(fwidth(edge), 1.0e-3);
    if (role == 1u) {
        let cover = clamp(edge / aa + 0.5, 0.0, 1.0) * alpha;
        if (cover <= 0.002) {
            discard;
        }
        let to_cam = -normalize(in.rel);
        var n = normalize(in.normal_role.xyz);
        if (dot(n, to_cam) < 0.0) {
            n = -n;
        }
        let ndl = dot(n, frame.sun.xyz);
        let sun = particle_sun(in.rel, n * sign(ndl + 1.0e-4), abs(ndl));
        let lit = max(ndl, 0.0) + LEAF_TRANSMISSION * max(-ndl, 0.0);
        let col = albedo * (sun * lit + ambient_light(n));
        return particle_out(in, vec4<f32>(col * cover, cover), cover * 2.0);
    }
    if (r2 >= 1.0) {
        discard;
    }
    if (role == 2u) {
        let glow = exp(-r2 * 10.0) + 0.22 * exp(-r2 * 3.0);
        let col = vec4<f32>(albedo * (FIREFLY_RADIANCE * alpha * glow * in.gain), 0.0);
        return particle_out(in, col, glow * 3.0);
    }
    // Pollen: a soft speck, scattering the sun forward.
    let cover = 1.0 - smoothstep(0.2, 1.0, r2);
    let view = normalize(in.rel);
    let phase = POLLEN_ISOTROPIC + POLLEN_FORWARD * hg_phase(dot(view, frame.sun.xyz));
    let sun = particle_sun(in.rel, frame.sun.xyz, 1.0);
    let col = albedo * (sun * phase + 0.05 * sky_irr_up());
    return particle_out(in, vec4<f32>(col * (cover * alpha * in.gain), 0.0), cover * 2.0);
}
