// Depth-only pass of one shadow cascade for the instanced trees (deform code is prepended).

struct TreeCascade {
    view_proj: mat4x4<f32>,
}

@group(0) @binding(0) var<uniform> tree_cascade: TreeCascade;
@group(1) @binding(0) var leaf_tex: texture_2d_array<f32>;
@group(1) @binding(1) var leaf_samp: sampler;

@vertex
fn vs_tree_shadow(v: TreeIn) -> @builtin(position) vec4<f32> {
    return tree_cascade.view_proj * vec4<f32>(tree_place(v), 1.0);
}

struct BotShadowVs {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) leaf_style: vec2<f32>,
}

@vertex
fn vs_bot_shadow(v: BotIn) -> BotShadowVs {
    var out: BotShadowVs;
    out.pos = tree_cascade.view_proj * vec4<f32>(bot_place(v, wind_calm()), 1.0);
    out.uv = v.uv;
    out.leaf_style = vec2<f32>(v.extra.x, round(v.extra.y * 255.0));
    return out;
}

// Alpha-tested leaf cards cast dappled shadows; wood is opaque.
@fragment
fn fs_bot_shadow(in: BotShadowVs) {
    let t = textureSample(leaf_tex, leaf_samp, in.uv, i32(in.leaf_style.y));
    if (in.leaf_style.x > 0.5 && t.a < 0.5) {
        discard;
    }
}

// Felled-tree bodies (ADR 0009): the species mesh at the body's pose, clipped to its kept span.
struct BotBodyShadowVs {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) leaf_style: vec2<f32>,
    @location(2) model_y: f32,
    @location(3) @interpolate(flat) keep: vec2<f32>,
}

@vertex
fn vs_bot_body_shadow(v: BotBodyIn) -> BotBodyShadowVs {
    var out: BotBodyShadowVs;
    let rel = v.ba.xyz + body_rotate(v.bb, bot_body_local(v));
    out.pos = tree_cascade.view_proj * vec4<f32>(rel, 1.0);
    out.uv = v.uv;
    out.leaf_style = vec2<f32>(v.extra.x, round(v.extra.y * 255.0));
    out.model_y = v.pos.y;
    out.keep = vec2<f32>(v.bc.w, v.bf.w);
    return out;
}

@fragment
fn fs_bot_body_shadow(in: BotBodyShadowVs) {
    let t = textureSample(leaf_tex, leaf_samp, in.uv, i32(in.leaf_style.y));
    if (in.model_y < in.keep.x || in.model_y > in.keep.y || (in.leaf_style.x > 0.5 && t.a < 0.5)) {
        discard;
    }
}
