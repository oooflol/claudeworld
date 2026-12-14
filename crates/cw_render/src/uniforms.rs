//! Plain-old-data structs shared with the shaders. Every member is a `vec4`/`mat4` so there is
//! no implicit WGSL padding; sizes are checked against the shader in `tests/shader_layout.rs`.

use bytemuck::{Pod, Zeroable};

/// Per-frame uniform block (`struct Frame` in `common.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct FrameUniform {
    /// Inverse of the (translation-free) view-projection matrix: maps NDC with z = 1 to a ray
    /// direction in volume space.
    pub inv_view_proj: [[f32; 4]; 4],
    /// xyz: camera position in voxels relative to the volume origin. w: unused.
    pub camera_pos: [f32; 4],
    /// xyz: unit vector towards the sun. w: sun intensity.
    pub sun_dir: [f32; 4],
    /// xyz: brick coordinates of the volume origin (shader `origin_brick`). w: unused.
    pub origin_brick: [i32; 4],
    /// xyz: brick grid size. w: total pool slots.
    pub brick_dims: [u32; 4],
    /// xyz: chunk occupancy grid size. w: look mode (0 baseline, 1 option A, 2 option B).
    pub chunk_dims: [u32; 4],
    /// x, y: internal render size in pixels. z: debug view mode. w: frame index.
    pub screen: [u32; 4],
    /// x: exposure. y: fog density per voxel. z: AO strength. w: sky ambient strength.
    pub params: [f32; 4],
    /// x: primary-ray LOD start in voxels. y: LOD fade width. z, w: the same for shadow rays.
    pub lod: [f32; 4],
    /// xy: sub-pixel jitter of the primary rays in internal pixels. z: TAA history weight. w: 1 = checkerboard primary rays.
    pub jitter: [f32; 4],
    /// Previous frame: camera-relative position in voxels to clip space.
    pub prev_view_proj: [[f32; 4]; 4],
    /// xyz: previous camera position in voxels relative to the volume origin.
    pub prev_camera_pos: [f32; 4],
    /// xy: output (history) size in pixels. z: shadow downscale shift.
    pub out_screen: [u32; 4],
    /// xyz: window origin chunk modulo the window size (toroidal slot offset). w: bit 0 = a far
    /// terrain is present.
    pub win_wrap: [u32; 4],
    /// x, y: far terrain nodes (width, height). z: mip level count. w: water material.
    pub far_a: [u32; 4],
    /// x: plan cell size in metres. y, z: world size in metres. w: highest terrain or water point.
    pub far_b: [f32; 4],
    /// xyz: window origin in world metres. w: 1 = render plants as 1 cm micro-voxels near the camera.
    pub far_origin: [f32; 4],
    /// Offsets of the far max-height mip levels (levels 0..3, then 4..7).
    pub far_levels: [[u32; 4]; 2],
    /// x: mid-LOD start in voxels. y: its fade width. z: 1 when the dynamic box pass ran. w: daylight (1 by day, 0 at night).
    pub lod_mid: [f32; 4],
}

/// One entry of the material table (`struct MaterialGpu` in `common.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct MaterialGpu {
    /// rgb: linear albedo. w: flags (1.0 = liquid).
    pub albedo_flags: [f32; 4],
    /// x: detail pattern index. y: micro-texel contrast. z: roughness. w: micro shape (0 none, 1 grass, 2 leaves, 3 flower, 4 berries).
    pub detail: [f32; 4],
}

/// One instance of the dynamic box pass (`struct DynBox` in `dynamic.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct DynamicBoxGpu {
    /// xyz: centre in voxels relative to the volume origin. w: material id (bit cast `u32`).
    pub center_mat: [f32; 4],
    /// xyz: half extents in voxels. w: stable box id (bit cast `u32`).
    pub half_id: [f32; 4],
    /// Orientation quaternion (x, y, z, w).
    pub rot: [f32; 4],
    /// xyz: centre displacement since the previous frame in voxels.
    pub motion: [f32; 4],
    /// xyz: rotation since the previous frame as an axis-angle vector in radians.
    pub spin: [f32; 4],
}

/// Maximum number of active local point lights uploaded to the lighting pass.
pub const MAX_POINT_LIGHTS: usize = 64;

/// A local emissive light source in world metres (fire, hot furnace, torch).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointLight {
    /// World position in metres.
    pub position_m: [f64; 3],
    /// Maximum reach in metres (light attenuates smoothly to zero at `radius_m`).
    pub radius_m: f32,
    /// Linear RGB radiance tint.
    pub color: [f32; 3],
    /// Peak radiance multiplier at 1 m.
    pub intensity: f32,
    /// Flicker amplitude in `0..=1` (0 for steady glow, 1 for lively fire).
    pub flicker: f32,
}

/// GPU representation of one point light (`struct PointLight` in `lighting.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PointLightGpu {
    /// xyz: position in window-relative voxels; w: radius in voxels.
    pub pos_radius: [f32; 4],
    /// rgb: linear colour scaled by intensity; w: flicker amplitude (0..1).
    pub color_intensity: [f32; 4],
}

/// Uniform block of active point lights (`struct LightBlock` in `lighting.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct LightBlockUniform {
    /// x: number of active lights (0..=[`MAX_POINT_LIGHTS`]); yzw: padding.
    pub count: [u32; 4],
    /// Active light entries.
    pub lights: [PointLightGpu; MAX_POINT_LIGHTS],
}

impl Default for LightBlockUniform {
    fn default() -> Self {
        Self {
            count: [0; 4],
            lights: [PointLightGpu::default(); MAX_POINT_LIGHTS],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_and_offsets() {
        assert_eq!(
            std::mem::size_of::<FrameUniform>(),
            176 + 16 + 16 + 64 + 16 + 16 + 16 * 4 + 32 + 16
        );
        assert_eq!(std::mem::size_of::<MaterialGpu>(), 32);
        assert_eq!(std::mem::size_of::<DynamicBoxGpu>(), 80);
        assert_eq!(std::mem::size_of::<PointLightGpu>(), 32);
        assert_eq!(
            std::mem::size_of::<LightBlockUniform>(),
            16 + MAX_POINT_LIGHTS * 32
        );
        assert_eq!(std::mem::offset_of!(FrameUniform, camera_pos), 64);
        assert_eq!(std::mem::offset_of!(FrameUniform, params), 160);
    }
}
