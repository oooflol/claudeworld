// Smoke (volumetric aerosol and debug fields of the atmosphere): declarations shared by the sweep
// and the march passes (group 2 binding 0; the other bindings of group 2 differ per pass).
//
// The atmosphere window (`cw_sim_atmos`) holds cells of 0.8 m in slot order, toroidal: local cell
// `l` is in slot `(l + oslot) mod dims`. The renderer keeps three buffers derived from it:
//   dens  one `f32` per cell (slot order): the extinction coefficient in 1/m (smoke mode), or the
//         debug field normalised to 0..1 (overlay modes);
//   bl    two `f32` per block of 4 x 4 x 4 cells (slot space): the largest `dens` and the sun
//         visibility of the block (0..1);
//   occ   two `f32` per block: the largest value and visibility over the block and its 26
//         neighbours (the trilinear taps of a sample reach into the next block).
// Local cell positions are in cell units; `offset` converts the voxel units of the frame (volume
// window origin) into the voxel units of the atmosphere window: p_atmos = p_frame - offset.

struct SmokeParams {
    // nx, ny, nz, mode (0 smoke, 1 fraction of a species, 2 temperature).
    dims: vec4<u32>,
    // Blocks along x, y, z, and their number.
    blocks: vec4<u32>,
    // Slot origin x, y, z, and the sweep phase of this frame.
    oslot: vec4<u32>,
    // Sweep phases per full pass over the blocks, mask of the gas voxel count, overlay species, 0.
    sweep: vec4<u32>,
    // xyz: offset (voxels), w: volume of one voxel (m3).
    offset: vec4<f32>,
    // x: single scattering albedo, y: cell size (m), z: march step (cells), w: 1 when the sun is up.
    optics: vec4<f32>,
    // Overlay: reference value, low, high, 1 to subtract from the reference instead.
    ov: vec4<f32>,
    // Per species slot (low half, high half): extinction cross-section per umol (m2).
    coef: array<vec4<f32>, 2>,
    // Per species slot: 1 for a gas (counts in mole fractions), 0 for an aerosol.
    gas: array<vec4<f32>, 2>,
    // Per species slot: molar heat capacity at constant volume (J/(mol K)).
    cv: array<vec4<f32>, 2>,
}

@group(2) @binding(0) var<uniform> sp: SmokeParams;

fn sm_slot(g: vec3<u32>) -> u32 {
    return (g.z * sp.dims.y + g.y) * sp.dims.x + g.x;
}

// Slot of local cell `l` (inside the window).
fn sm_slot_of_local(l: vec3<u32>) -> u32 {
    let d = sp.dims.xyz;
    var g = l + sp.oslot.xyz;
    g = select(g, g - d, g >= d);
    return sm_slot(g);
}

// Index of the slot-space block with block coordinates `b`.
fn sm_block_index(b: vec3<u32>) -> u32 {
    return (b.z * sp.blocks.y + b.y) * sp.blocks.x + b.x;
}

// Block coordinates (slot space) of the local block `lb` (needs a slot origin and size that are
// multiples of 4, which the renderer checks).
fn sm_block_of_local(lb: vec3<u32>) -> vec3<u32> {
    let nb = sp.blocks.xyz;
    var b = lb + (sp.oslot.xyz >> vec3<u32>(2u));
    b = select(b, b - nb, b >= nb);
    return b;
}
