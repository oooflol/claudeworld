//! The placed machines to the body of the walking player: obstacles (R11 stage 1), a box of the
//! footprint and the body height each, fixed to the ground (chimneys, throats and pipes are not
//! solid), and hearths that warm and roast (R11 stage 3).

use crate::sim_industry::{BURST_HEIGHT, Skin, corner_m, ember_temp_k, ray_aabb, skins_for};
use cw_core::glam::{DVec3, Quat, Vec3};
use cw_data::{MachineRegistry, MaterialRegistry};
use cw_game::HeatSource;
use cw_physics::{BodyObstacle, BodyPose, LocalBox};
use cw_render_smooth::machines;
use cw_sim_chem::{IndustryHandle, MachineSnapshot};
use std::sync::Arc;

/// Set in the obstacle ids of machines: the bodies of the physics world count up from zero.
const MACHINE_ID_BIT: u32 = 1 << 31;

/// Share of the near face of a machine that glows: the fire door and the hot stones around it.
const GLOWING_SHARE: f64 = 0.25;

/// Gives the machines near a point as obstacles and as fires.
pub struct MachineBodies {
    handle: IndustryHandle,
    materials: Arc<MaterialRegistry>,
    /// The definitions the skins were made from: a hot reload brings new ones.
    machines: Arc<MachineRegistry>,
    skins: Vec<Skin>,
}

impl MachineBodies {
    /// The machines of `handle`, their boxes of the nearest of `materials`.
    pub fn new(handle: IndustryHandle, materials: Arc<MaterialRegistry>) -> Self {
        let machines = handle.machines();
        Self {
            skins: skins_for(&machines, &materials),
            handle,
            materials,
            machines,
        }
    }

    /// Appends the machines whose bounding sphere comes within `radius_m` of `centre_m`, in id
    /// order, as they were published last.
    pub fn append_near(&mut self, centre_m: DVec3, radius_m: f64, out: &mut Vec<BodyObstacle>) {
        self.follow_reload();
        for m in &self.handle.snapshot().machines {
            let Some((skin, translation_m, half_m)) = self.body(m) else {
                continue;
            };
            let sphere_m = half_m.length();
            if (translation_m - centre_m).length() > radius_m + f64::from(sphere_m) {
                continue;
            }
            out.push(BodyObstacle {
                id: MACHINE_ID_BIT | m.id.0 as u32,
                pose: BodyPose {
                    translation_m,
                    rotation: Quat::IDENTITY,
                },
                mass_kg: f32::INFINITY,
                radius_m: sphere_m,
                boxes: Arc::from([LocalBox {
                    center_m: Vec3::ZERO,
                    half_extents_m: half_m,
                    material: skin.body,
                }]),
            });
        }
    }

    /// Appends the glow of every machine within `radius_m` of `centre_m` that is at least
    /// `min_k` hot, in id order: a part of the face that is nearest.
    pub fn append_heat(
        &mut self,
        centre_m: DVec3,
        radius_m: f64,
        min_k: f64,
        out: &mut Vec<HeatSource>,
    ) {
        self.follow_reload();
        for m in &self.handle.snapshot().machines {
            let Some((_, middle_m, half_m)) = self.body(m) else {
                continue;
            };
            let half = half_m.as_dvec3();
            let at_m = centre_m.clamp(middle_m - half, middle_m + half);
            let temperature_k = self.fire_k(m);
            if temperature_k >= min_k && (at_m - centre_m).length() <= radius_m {
                let face_m2 = 4.0 * half.x.max(half.z) * half.y;
                out.push(HeatSource {
                    at_m,
                    temperature_k,
                    area_m2: GLOWING_SHARE * face_m2,
                });
            }
        }
    }

    /// How far along the view the nearest machine is, if within `max_m`, and whether it is at
    /// least `min_k` hot.
    pub fn look_at(
        &mut self,
        eye_m: DVec3,
        dir: DVec3,
        max_m: f64,
        min_k: f64,
    ) -> Option<(f64, bool)> {
        self.follow_reload();
        let snap = self.handle.snapshot();
        let seen = snap.machines.iter().filter_map(|m| {
            // As `IndustryTool::pick`: up to the top of the stack.
            let size = self.skins.get(usize::from(m.def_id.0))?.half_m * 2.0;
            let top_m = machines::top_m(self.machines.get(&m.def_name)?.role, size);
            let min = corner_m(m.pos_voxel);
            let max = min + size.with_y(top_m).as_dvec3();
            let t = ray_aabb(eye_m, dir, min, max, max_m)?;
            Some((t, self.fire_k(m) >= min_k))
        });
        seen.min_by(|a, b| a.0.total_cmp(&b.0))
    }

    /// Takes the definitions of a hot reload.
    fn follow_reload(&mut self) {
        let machines = self.handle.machines();
        if !Arc::ptr_eq(&machines, &self.machines) {
            self.skins = skins_for(&machines, &self.materials);
            self.machines = machines;
        }
    }

    /// The skin, the middle and half the size of a machine.
    fn body(&self, m: &MachineSnapshot) -> Option<(&Skin, DVec3, Vec3)> {
        let skin = self.skins.get(usize::from(m.def_id.0))?;
        let mut half_m = skin.half_m;
        if m.ruptured {
            half_m.y *= BURST_HEIGHT;
        }
        Some((skin, corner_m(m.pos_voxel) + half_m.as_dvec3(), half_m))
    }

    /// Temperature of the fire in a machine, or of its chamber, K.
    fn fire_k(&self, m: &MachineSnapshot) -> f64 {
        let max_w = (self.machines.get(&m.def_name)).map_or(0.0, |d| d.max_power_in_w);
        f64::from(ember_temp_k(m, max_w))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim_industry::rig::Rig;
    use crate::survival::{PlayerTool, test_player};
    use cw_core::coords::VoxelPos;
    use cw_sim_chem::MachineId;

    /// A player on the rig's ground at the origin who knows its machines.
    fn walker(rig: &mut Rig) -> (PlayerTool, u64) {
        let mut player = test_player(&rig.materials);
        let (handle, materials) = (rig.tool.handle.clone(), Arc::clone(&rig.materials));
        player.attach_machines(MachineBodies::new(handle, materials));
        for tick in 1..=30 {
            player.tick(&mut rig.world, tick);
        }
        (player, 30)
    }

    /// Walks towards (`right`, `forward`) for `ticks`; how far the feet went.
    fn walk(
        rig: &mut Rig,
        (player, tick): &mut (PlayerTool, u64),
        (right, forward): (f32, f32),
        ticks: u64,
    ) -> DVec3 {
        let from = player.feet_m();
        player.steer(right, forward);
        for _ in 0..ticks {
            *tick += 1;
            player.tick(&mut rig.world, *tick);
        }
        player.feet_m() - from
    }

    /// Stands `name` around (x, z) before the player, on the ground.
    fn stand(rig: &mut Rig, name: &str, at: (f64, f64)) -> (MachineId, Vec3) {
        let def = rig.tool.definitions().get(name).expect("definition");
        let size = crate::sim_industry::size_m(def);
        let least = |c: f64, s: f32| ((c - 0.5 * f64::from(s)) * 10.0).round() as i32;
        let min = VoxelPos::new(least(at.0, size.x), 0, least(at.1, size.z));
        let id = rig.tool.handle.place_machine(name, min).expect("placed");
        rig.run(2);
        (id, size)
    }

    #[test]
    fn a_machine_stops_the_walker_until_it_is_taken_away() {
        for name in ["boiler", "electrolyzer", "pressure_tank"] {
            let mut rig = Rig::new(None);
            let mut player = walker(&mut rig);
            let dir = player.0.walk_dir();
            let at = dir * 1.6;
            let (id, size) = stand(&mut rig, name, (at.x, at.z));
            let went = walk(&mut rig, &mut player, (0.0, 1.0), 60);
            let ahead = went.dot(dir);
            // Up to its near face, and not up onto it.
            let half = 0.5 * f64::from(size.x.max(size.z));
            assert!(ahead > 0.1 && ahead < 1.6 - half, "{name}: {went}");
            assert!(went.y.abs() < 0.01, "{name}: {went}");
            assert_eq!(
                player.0.health_hp(),
                test_player(&rig.materials).health_hp()
            );
            rig.tool.handle.remove(id);
            rig.run(2);
            let went = walk(&mut rig, &mut player, (0.0, 1.0), 20);
            assert!(went.dot(dir) > 0.8, "{name}: free again: {went}");
        }
    }

    #[test]
    fn the_walker_slides_along_a_machine() {
        let mut rig = Rig::new(None);
        let mut player = walker(&mut rig);
        let dir = player.0.walk_dir();
        let at = dir * 1.6;
        stand(&mut rig, "bloomery_furnace", (at.x, at.z));
        walk(&mut rig, &mut player, (0.0, 1.0), 40);
        let along = walk(&mut rig, &mut player, (1.0, 1.0), 12);
        assert!(along.dot(dir).abs() < 0.01, "{along}");
        assert!(along.cross(dir).length() > 0.3, "{along}");
        // Past the corner the way ahead is free.
        let past = walk(&mut rig, &mut player, (1.0, 1.0), 30);
        assert!(past.dot(dir) > 0.5, "{past}");
    }

    #[test]
    fn a_machine_put_on_the_player_pushes_and_does_not_crush() {
        let mut rig = Rig::new(None);
        let mut player = walker(&mut rig);
        let feet = player.0.feet_m();
        let (_, size) = stand(&mut rig, "kiln", (feet.x + 0.5, feet.z));
        let went = walk(&mut rig, &mut player, (0.0, 0.0), 5);
        assert!(went.length() > 0.05 && went.length() < f64::from(size.x));
        assert_eq!(
            player.0.health_hp(),
            test_player(&rig.materials).health_hp()
        );
    }
}
