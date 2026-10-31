// Dynamic boxes, pass 1: one thread per instance computes the screen bounds of its box (see
// dyn_bounds in common.wgsl) so the vertex shader of the draw only reads one vec4. Boxes that
// cannot be seen get an empty rectangle and cost nothing in the draw.

@group(1) @binding(0) var<storage, read> boxes: array<DynBox>;
@group(1) @binding(1) var<storage, read_write> bounds: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&bounds)) {
        return;
    }
    bounds[i] = dyn_bounds(boxes[i]);
}
