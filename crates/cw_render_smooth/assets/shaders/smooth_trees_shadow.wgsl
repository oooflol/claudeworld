// Depth-only pass of one shadow cascade for the instanced trees (deform code is prepended).

struct TreeCascade {
    view_proj: mat4x4<f32>,
}

@group(0) @binding(0) var<uniform> tree_cascade: TreeCascade;

@vertex
fn vs_tree_shadow(v: TreeIn) -> @builtin(position) vec4<f32> {
    return tree_cascade.view_proj * vec4<f32>(tree_place(v), 1.0);
}
