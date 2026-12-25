//! Placed micro-components (R8 Stage 1): the baked surface mesh of each compiled 32^3 component
//! drawn at its world pose, lit like the terrain (sun and moon shadows, sky, point lights), with
//! a metallic response for metals and incandescent emission on faces whose material is hot.
//! Every glowing device also becomes a warm point light whose intensity follows its luminous
//! flux, so a micro-lamp lights the ground around it.
//!
//! The application hands [`MicroDeviceInstance`]s to
//! [`crate::SmoothRenderer::set_micro_devices`] every frame; meshes are uploaded once per
//! [`MicroDeviceMesh::key`] and shared by every device built from the same grid. With no
//! devices nothing is uploaded or drawn.

pub mod blackbody;
pub(crate) mod gpu;
pub mod machines;
pub mod sculpt_overlay;
pub mod wires;

use crate::frustum::Frustum;
pub use blackbody::{GLOW_FROM_K, GLOW_REFERENCE_K, blackbody_rgb, glow_brightness};
use cw_core::glam::{DVec3, Quat, Vec3};
use cw_core::ids::MaterialId;
use cw_data::MaterialRegistry;
use cw_render::PointLight;
use std::sync::Arc;

/// Materials of a mesh that can glow (the conductors first: they carry the Joule heat).
pub const GLOW_SLOTS: usize = 4;
/// Slot value of faces whose material has no glow slot.
const NO_SLOT: f32 = GLOW_SLOTS as f32;
/// Conductors below this resistivity are metals (free-electron conduction: copper 1.7e-8, iron
/// 9.7e-8, nichrome 1.1e-6), drawn with a tinted metallic reflection; carbon (1e-5 to 1e-4) and
/// the insulators are dielectrics.
pub const METALLIC_RESISTIVITY_OHM_M: f32 = 1.5e-6;
/// Emitted radiance of a face at the reference temperature with emissivity 1, in the scene's
/// linear HDR units (a hundred times a sunlit white wall: a filament is far brighter than
/// anything lit).
pub const GLOW_RADIANCE: f32 = 150.0;
/// A device lights its surroundings from this luminous flux on, lm.
pub const LIGHT_MIN_LUMENS: f32 = 0.5;
/// Point-light intensity per lumen, and its range.
pub const LIGHT_INTENSITY_PER_LM: f32 = 0.06;
const LIGHT_INTENSITY_RANGE: (f32, f32) = (0.08, 6.0);
/// Most point-light reach of a device, m.
const LIGHT_MAX_RADIUS_M: f32 = 12.0;
/// Shadow cascades the devices cast into (the nearest two, like the bodies).
pub(crate) const SHADOW_CASCADES: usize = 2;

/// One vertex of a device mesh (mirrors `vs_micro` in `smooth_micro.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MicroDeviceVertex {
    /// Position in grid units (the 32-cell grid edge is 1): x and z centred on the occupied
    /// box, y from its bottom.
    pub pos: [f32; 3],
    /// Unit normal.
    pub normal: [f32; 3],
    /// Linear albedo and roughness.
    pub color_rough: [f32; 4],
    /// Metallic (0 or 1) and the glow slot of the face's material ([`GLOW_SLOTS`]: none).
    pub metal_slot: [f32; 2],
}

/// The drawable mesh of a compiled component.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MicroDeviceMesh {
    /// Cache key (the source grid's content hash): equal keys share one GPU mesh.
    pub key: u64,
    /// Vertices.
    pub vertices: Vec<MicroDeviceVertex>,
    /// Triangle list.
    pub indices: Vec<u32>,
    /// Material of every glow slot, in slot order.
    pub slot_materials: Vec<MaterialId>,
    /// Centroid of every glow slot's faces, grid units.
    pub slot_centroids: Vec<[f32; 3]>,
    /// Radius around the origin that holds every vertex, grid units.
    pub radius: f32,
}

/// Linear value of an sRGB byte.
fn srgb_to_linear(c: u8) -> f32 {
    let c = f32::from(c) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

impl MicroDeviceMesh {
    /// Builds the mesh from baked vertices `(position m, normal, material)` measured from the
    /// minimum corner of an occupied box of `bounds_m`, on a grid whose 32-cell edge is
    /// `grid_edge_m`. Colours, roughness and the metallic flag come from the registry's
    /// properties.
    pub fn build(
        key: u64,
        vertices: impl IntoIterator<Item = ([f32; 3], [f32; 3], MaterialId)>,
        indices: Vec<u32>,
        bounds_m: [f32; 3],
        grid_edge_m: f32,
        registry: &MaterialRegistry,
    ) -> Self {
        let inv = if grid_edge_m > 0.0 {
            1.0 / grid_edge_m
        } else {
            0.0
        };
        let raw: Vec<([f32; 3], [f32; 3], MaterialId)> = vertices.into_iter().collect();
        // Glow slots: conductors first, then the rest, each in id order.
        let mut materials: Vec<(bool, MaterialId)> = raw
            .iter()
            .map(|v| {
                let conductor = registry.get(v.2).is_some_and(|m| m.electrical.is_some());
                (!conductor, v.2)
            })
            .collect();
        materials.sort_unstable();
        materials.dedup();
        let slot_materials: Vec<MaterialId> =
            materials.iter().take(GLOW_SLOTS).map(|m| m.1).collect();
        let mut sums = vec![(Vec3::ZERO, 0u32); slot_materials.len()];
        let offset = Vec3::new(0.5 * bounds_m[0], 0.0, 0.5 * bounds_m[2]) * inv;
        let mut radius = 0.0f32;
        let vertices = raw
            .iter()
            .map(|(p, n, m)| {
                let pos = Vec3::from_array(*p) * inv - offset;
                radius = radius.max(pos.length());
                let slot = slot_materials.iter().position(|s| s == m);
                if let Some(k) = slot {
                    sums[k].0 += pos;
                    sums[k].1 += 1;
                }
                let mat = registry.get(*m);
                let (r, g, b) = mat.map_or((255, 0, 255), |x| x.color_srgb);
                let metal = mat
                    .and_then(|x| x.electrical)
                    .is_some_and(|e| e.resistivity_ohm_m < METALLIC_RESISTIVITY_OHM_M);
                MicroDeviceVertex {
                    pos: pos.to_array(),
                    normal: *n,
                    color_rough: [
                        srgb_to_linear(r),
                        srgb_to_linear(g),
                        srgb_to_linear(b),
                        mat.map_or(0.8, |x| x.detail.roughness),
                    ],
                    metal_slot: [
                        f32::from(u8::from(metal)),
                        slot.map_or(NO_SLOT, |k| k as f32),
                    ],
                }
            })
            .collect();
        Self {
            key,
            vertices,
            indices,
            slot_centroids: sums
                .iter()
                .map(|(s, n)| (*s / (*n).max(1) as f32).to_array())
                .collect(),
            slot_materials,
            radius,
        }
    }

    /// Triangles.
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

/// How hot one material of a device is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialGlow {
    /// The material.
    pub material: MaterialId,
    /// Its hottest temperature, K.
    pub temp_k: f32,
    /// Emissivity of its surface.
    pub emissivity: f32,
}

/// One placed device to draw this frame.
#[derive(Clone, Debug, PartialEq)]
pub struct MicroDeviceInstance {
    /// Device id (stable while it exists).
    pub id: u32,
    /// Centre of the bottom of the device, world metres.
    pub pos_m: DVec3,
    /// Rotation about +y, radians.
    pub yaw_rad: f32,
    /// World length of the grid edge, m.
    pub scale_m: f32,
    /// The mesh.
    pub mesh: Arc<MicroDeviceMesh>,
    /// Temperatures of its materials.
    pub glow: Vec<MaterialGlow>,
    /// Luminous flux it gives off, lm.
    pub lumens: f32,
    /// The fuse is open: no glow, no light.
    pub blown: bool,
}

impl MicroDeviceInstance {
    fn rotation(&self) -> Quat {
        Quat::from_rotation_y(self.yaw_rad)
    }

    /// World position of a mesh point (grid units).
    pub fn to_world(&self, local: Vec3) -> DVec3 {
        self.pos_m + (self.rotation() * (local * self.scale_m)).as_dvec3()
    }

    /// Temperature of glow slot `k`, K (ambient-cold when unknown).
    fn slot_temp_k(&self, k: usize) -> Option<(f32, f32)> {
        let m = self.mesh.slot_materials.get(k)?;
        self.glow
            .iter()
            .find(|g| g.material == *m)
            .map(|g| (g.temp_k, g.emissivity))
    }

    /// Emitted linear radiance (rgb) of every glow slot: blackbody colour at the material's
    /// temperature times its emissivity and the glow brightness; zero once blown.
    pub fn slot_emission(&self) -> [[f32; 4]; GLOW_SLOTS] {
        let mut out = [[0.0; 4]; GLOW_SLOTS];
        if self.blown {
            return out;
        }
        for (k, slot) in out.iter_mut().enumerate() {
            let Some((t, eps)) = self.slot_temp_k(k) else {
                continue;
            };
            let b = glow_brightness(t) * eps.clamp(0.0, 1.0) * GLOW_RADIANCE;
            if b > 0.0 {
                let c = blackbody_rgb(t);
                *slot = [c[0] * b, c[1] * b, c[2] * b, 0.0];
            }
        }
        out
    }

    /// The warm point light of a glowing device: at the centroid of its hottest glowing
    /// material, blackbody-coloured, intensity and reach growing with the luminous flux.
    /// `None` when it gives off less than [`LIGHT_MIN_LUMENS`] or has blown.
    pub fn light(&self) -> Option<PointLight> {
        if self.blown || !(self.lumens.is_finite() && self.lumens >= LIGHT_MIN_LUMENS) {
            return None;
        }
        let (k, t) = (0..self.mesh.slot_materials.len())
            .filter_map(|k| self.slot_temp_k(k).map(|(t, _)| (k, t)))
            .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))?;
        let c = blackbody_rgb(t.max(GLOW_FROM_K + 1.0));
        let peak = c.iter().copied().fold(0.0f32, f32::max).max(1e-6);
        let local = Vec3::from_array(self.mesh.slot_centroids.get(k).copied().unwrap_or([0.0; 3]));
        let lm = self.lumens;
        Some(PointLight {
            position_m: self.to_world(local).to_array(),
            radius_m: (2.5 + 0.8 * lm.sqrt()).min(LIGHT_MAX_RADIUS_M),
            color: c.map(|v| v / peak),
            intensity: (LIGHT_INTENSITY_PER_LM * lm)
                .clamp(LIGHT_INTENSITY_RANGE.0, LIGHT_INTENSITY_RANGE.1),
            flicker: 0.0,
        })
    }
}

/// The point lights of every glowing device, in device order.
pub fn device_lights(devices: &[MicroDeviceInstance]) -> Vec<PointLight> {
    devices
        .iter()
        .filter_map(MicroDeviceInstance::light)
        .collect()
}

/// Per-instance data of the pass (mirrors `vs_micro`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct MicroInstGpu {
    /// Camera-relative position (m) and the scale (m per grid unit).
    pub a: [f32; 4],
    /// sin and cos of the yaw, 0, 0.
    pub b: [f32; 4],
    /// Emitted radiance of the glow slots.
    pub glow: [[f32; 4]; GLOW_SLOTS],
}

/// What the pass draws this frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct MicroPlan {
    pub instances: Vec<MicroInstGpu>,
    /// (mesh key, instance) of the main pass and of each shadow cascade.
    pub main: Vec<(u64, u32)>,
    pub shadow: [Vec<(u64, u32)>; SHADOW_CASCADES],
    /// Hash of what each cascade draws (its cache key).
    pub shadow_signature: [u64; SHADOW_CASCADES],
}

impl MicroPlan {
    /// Nothing to draw.
    pub fn is_empty(&self) -> bool {
        self.instances.is_empty()
    }
}

fn mix_hash(h: u64, w: u64) -> u64 {
    (h ^ w).wrapping_mul(0x0100_0000_01b3).rotate_left(23)
}

/// Culls the devices against the main view and the shadow cascades (camera-relative to `cam`).
pub(crate) fn plan(
    devices: &[MicroDeviceInstance],
    cam: DVec3,
    main: &Frustum,
    cascades: &[Frustum],
) -> MicroPlan {
    let mut p = MicroPlan::default();
    for d in devices {
        if d.mesh.indices.is_empty() || !(d.scale_m.is_finite() && d.scale_m > 0.0) {
            continue;
        }
        let rel = (d.pos_m - cam).as_vec3();
        let r = Vec3::splat(d.mesh.radius * d.scale_m + 0.02);
        let (min, max) = (rel - r, rel + r);
        let k = p.instances.len() as u32;
        let (s, c) = d.yaw_rad.sin_cos();
        p.instances.push(MicroInstGpu {
            a: [rel.x, rel.y, rel.z, d.scale_m],
            b: [s, c, 0.0, 0.0],
            glow: d.slot_emission(),
        });
        if main.intersects_aabb(min, max) {
            p.main.push((d.mesh.key, k));
        }
        for (i, f) in cascades.iter().take(SHADOW_CASCADES).enumerate() {
            if f.intersects_aabb(min, max) {
                p.shadow[i].push((d.mesh.key, k));
                for w in [
                    d.mesh.key,
                    u64::from(d.id),
                    d.pos_m.x.to_bits(),
                    d.pos_m.y.to_bits(),
                    d.pos_m.z.to_bits(),
                    u64::from(d.yaw_rad.to_bits()) << 32 | u64::from(d.scale_m.to_bits()),
                ] {
                    p.shadow_signature[i] = mix_hash(p.shadow_signature[i], w);
                }
            }
        }
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_core::glam::{Mat4, Vec4};

    fn registry() -> MaterialRegistry {
        MaterialRegistry::load_bundled().expect("materials")
    }

    /// A unit cube of `m` (4 faces are enough for the tests) and a filament bar of `f` on top.
    fn mesh(reg: &MaterialRegistry) -> MicroDeviceMesh {
        let by = |want: &dyn Fn(&cw_data::Material) -> bool| {
            reg.iter()
                .find(|(_, m)| want(m))
                .map(|(id, _)| id)
                .expect("material")
        };
        let metal = by(&|m| m.electrical.is_some_and(|e| e.resistivity_ohm_m < 1e-7));
        let carbon = by(&|m| {
            m.electrical
                .is_some_and(|e| e.luminous_efficacy_lm_per_w > 0.0)
        });
        let stone = by(&|m| m.electrical.is_none() && m.phase == cw_data::Phase::Solid);
        let edge = 0.032;
        let mut v = Vec::new();
        for (m, y) in [(stone, 0.0), (metal, 0.008), (carbon, 0.016)] {
            for (x, z) in [(0.0, 0.0), (0.016, 0.0), (0.016, 0.016), (0.0, 0.016)] {
                v.push(([x, y, z], [0.0, 1.0, 0.0], m));
            }
        }
        let idx = (0..3u32)
            .flat_map(|q| [0, 1, 2, 0, 2, 3].map(|i| 4 * q + i))
            .collect();
        MicroDeviceMesh::build(42, v, idx, [0.016, 0.016, 0.016], edge, reg)
    }

    fn device(
        mesh: Arc<MicroDeviceMesh>,
        temp_k: f32,
        lumens: f32,
        blown: bool,
    ) -> MicroDeviceInstance {
        let glow = mesh
            .slot_materials
            .iter()
            .map(|m| MaterialGlow {
                material: *m,
                temp_k,
                emissivity: 0.9,
            })
            .collect();
        MicroDeviceInstance {
            id: 3,
            pos_m: DVec3::new(100.0, 12.0, -40.0),
            yaw_rad: 0.5,
            scale_m: 0.32,
            mesh,
            glow,
            lumens,
            blown,
        }
    }

    #[test]
    fn the_mesh_is_centred_scaled_and_slotted_by_property() {
        let reg = registry();
        let m = mesh(&reg);
        // Conductors (metal, carbon) take the first slots, then the stone.
        assert_eq!(m.slot_materials.len(), 3);
        assert!(
            reg.get(m.slot_materials[0])
                .is_some_and(|x| x.electrical.is_some())
        );
        assert!(
            reg.get(m.slot_materials[2])
                .is_some_and(|x| x.electrical.is_none())
        );
        // Grid units: x, z centred on the 16 mm box of a 32 mm grid.
        let xs: Vec<f32> = m.vertices.iter().map(|v| v.pos[0]).collect();
        assert!(xs.iter().all(|x| (-0.25..=0.25).contains(x)), "{xs:?}");
        assert!(m.vertices.iter().all(|v| v.pos[1] >= 0.0));
        // Metals are metallic, the rest not.
        let metal_slots: Vec<(f32, f32)> = m
            .vertices
            .iter()
            .map(|v| (v.metal_slot[0], v.metal_slot[1]))
            .collect();
        assert!(
            metal_slots
                .iter()
                .filter(|(metal, _)| *metal == 1.0)
                .count()
                == 4
        );
        assert!(m.radius > 0.3 && m.radius < 0.65, "{}", m.radius);
    }

    #[test]
    fn hot_faces_glow_and_light_the_world_until_the_fuse_blows() {
        let reg = registry();
        let m = Arc::new(mesh(&reg));
        let cold = device(Arc::clone(&m), 293.0, 0.0, false);
        assert!(cold.slot_emission().iter().all(|s| *s == [0.0; 4]));
        assert!(cold.light().is_none());
        let hot = device(Arc::clone(&m), 2300.0, 120.0, false);
        let e = hot.slot_emission();
        assert!(
            e[0][0] > 30.0 && e[0][0] > e[0][1] && e[0][1] > e[0][2],
            "{e:?}"
        );
        let l = hot.light().expect("a lit lamp lights");
        assert!(
            l.intensity > 1.0 && l.radius_m > 5.0 && l.color[0] == 1.0,
            "{l:?}"
        );
        assert!(DVec3::from_array(l.position_m).distance(hot.pos_m) < 0.32);
        // The fuse blows: glow and light go to zero at once, whatever the temperature.
        let blown = device(m, 2300.0, 120.0, true);
        assert!(blown.slot_emission().iter().all(|s| *s == [0.0; 4]));
        assert!(blown.light().is_none());
        assert!(device_lights(&[blown, cold, hot]).len() == 1);
    }

    #[test]
    fn no_devices_plan_nothing_and_visible_ones_are_drawn_and_cast_shadows() {
        let ortho = Mat4::from_cols(
            Vec4::new(0.01, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 0.01, 0.0, 0.0),
            Vec4::new(0.0, 0.0, -0.001, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 1.0),
        );
        let f = Frustum::from_view_proj(ortho);
        let cam = DVec3::new(100.0, 12.0, -40.0);
        let empty = plan(&[], cam, &f, &[f, f]);
        assert!(empty.is_empty() && empty.main.is_empty());
        assert_eq!(empty.shadow_signature, [0, 0]);
        assert!(device_lights(&[]).is_empty());
        let reg = registry();
        let m = Arc::new(mesh(&reg));
        let mut d = device(Arc::clone(&m), 1200.0, 2.0, false);
        d.pos_m = cam + DVec3::new(0.0, 0.0, -5.0);
        let p = plan(std::slice::from_ref(&d), cam, &f, &[f, f]);
        assert_eq!(p.main, vec![(42, 0)]);
        assert_eq!(p.shadow[0], vec![(42, 0)]);
        assert_ne!(p.shadow_signature[0], 0);
        assert_eq!(p.instances[0].a, [0.0, 0.0, -5.0, 0.32]);
        // Behind the camera: not drawn.
        d.pos_m = cam + DVec3::new(0.0, 0.0, 50.0);
        assert!(plan(&[d], cam, &f, &[]).main.is_empty());
    }
}
