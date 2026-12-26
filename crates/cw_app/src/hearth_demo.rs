//! `--set hearth_demo=1` (R11 stage 3): a hut around the camera with a burning furnace in it and
//! raw food in the pack, for pictures of the shelter, the warmth of a fire and the roasting; `=2`
//! builds the hut of wood. The hut, the charge and the food come from nothing, like the other
//! demos.

use crate::camera::FlyCamera;
use crate::industry_demo::{place_m, preheat, top_row};
use crate::machine_build::{Spot, find_spot};
use crate::machine_ops::{self, Hands};
use crate::sim_industry::IndustryTool;
use cw_core::coords::VoxelPos;
use cw_core::glam::{DVec3, IVec3};
use cw_data::{MachineRole, MaterialRegistry};
use cw_sim::{SimEvent, VoxelBox};
use cw_sim_chem::MachineId;
use cw_voxel::{Voxel, VoxelWorld};

/// `--set` key of the demo.
pub const DEMO_KEY: &str = "hearth_demo";
/// All `--set` keys of this module (so the render settings parser skips them).
pub const KEYS: [&str; 1] = [DEMO_KEY];
/// The furnace stands this far before the camera and to its right, m.
const AHEAD_M: f64 = 1.9;
const RIGHT_M: f64 = 0.5;
/// The hut in voxels: half its width, the height of the roof and of the wall one looks over.
const HALF_WIDTH: i32 = 21;
const ROOF: i32 = 24;
const LOW_WALL: i32 = 9;
/// How deep the walls reach into uneven ground, voxels.
const FOOT: i32 = 8;
/// The furnace starts hot (warming it up takes minutes), K.
const START_K: f64 = 1250.0;
/// Raw food in the pack, mg.
const FOOD_MG: u64 = 900_000;
/// Seconds the fire burns before the picture.
const SETTLE_S: f64 = 4.0;

enum Stage {
    Build,
    Light(MachineId),
    Burn { s: f64 },
}

/// The scripted hut.
pub struct HearthDemo {
    stage: Stage,
    /// Tag of the material the hut is built of.
    walls: &'static str,
}

impl HearthDemo {
    /// The demo if the `--set` overrides ask for it.
    pub fn from_overrides(overrides: &[(String, f32)]) -> Option<Self> {
        let mode = crate::sim_hydro::override_value(overrides, DEMO_KEY).filter(|v| *v >= 0.5)?;
        Some(Self {
            stage: Stage::Build,
            walls: if mode >= 1.5 { "wood" } else { "stone" },
        })
    }

    /// The fire burns and the picture can be taken.
    pub fn shot_ready(&self) -> bool {
        matches!(self.stage, Stage::Burn { s } if s >= SETTLE_S)
    }

    /// One frame with the settled world; returns what the hut changed in it.
    pub fn frame(
        &mut self,
        world: &mut VoxelWorld,
        camera: &FlyCamera,
        industry: &IndustryTool,
        hands: &mut Hands<'_>,
        dt_s: f64,
    ) -> Option<SimEvent> {
        match &mut self.stage {
            Stage::Build => {
                let defs = industry.definitions();
                let def = defs.iter().find(|d| d.role == MachineRole::Furnace)?;
                let at = place_m(camera, RIGHT_M, AHEAD_M);
                let spot = find_spot(world, hands.registry, def, at, top_row(camera))?;
                match machine_ops::build(industry, &def.name, spot.min, hands) {
                    Ok(id) => self.stage = Stage::Light(id),
                    Err(e) => {
                        tracing::error!("hearth demo: {e}");
                        return None;
                    }
                }
                let raw = hands.registry.iter().find(|(_, m)| m.roasts_to.is_some());
                if let Some((raw, _)) = raw
                    && let Err(e) = hands.inventory.add(raw, FOOD_MG)
                {
                    tracing::error!("hearth demo: {e}");
                }
                build_hut(world, hands.registry, camera, &spot, self.walls)
            }
            Stage::Light(id) => {
                industry.handle.snapshot().machine(*id)?;
                let note = machine_ops::use_machine(industry, *id, hands);
                tracing::info!("hearth demo: {note}");
                preheat(industry, *id, START_K);
                self.stage = Stage::Burn { s: 0.0 };
                None
            }
            Stage::Burn { s } => {
                *s += dt_s;
                None
            }
        }
    }
}

/// A hut of the first material tagged `walls` around the camera and the furnace on `spot`: a roof,
/// closed walls at both sides, a low one ahead and none behind.
fn build_hut(
    world: &mut VoxelWorld,
    registry: &MaterialRegistry,
    camera: &FlyCamera,
    spot: &Spot,
    walls: &str,
) -> Option<SimEvent> {
    let (material, _) = (registry.iter()).find(|(_, m)| m.tags.iter().any(|t| t == walls))?;
    let voxel = cw_game::laid_voxel(registry, material);
    let floor = spot.min.0.y;
    let middle = VoxelPos::from_world_m(place_m(camera, 0.0, 0.5 * AHEAD_M).as_vec3()).0;
    let ahead = place_m(camera, 0.0, 1.0) - camera.position_m;
    let lo = IVec3::new(middle.x - HALF_WIDTH, floor - FOOT, middle.z - HALF_WIDTH);
    let hi = IVec3::new(
        middle.x + HALF_WIDTH,
        floor + ROOF + 2,
        middle.z + HALF_WIDTH,
    );
    let air = |v: Voxel| v.is_air();
    let mut placed = 0;
    for z in lo.z..hi.z {
        for y in lo.y..hi.y {
            for x in lo.x..hi.x {
                let at = IVec3::new(x, y, z);
                let top = wall_top(at - middle, ahead);
                let up = y - floor;
                let built = up >= ROOF || top.is_some_and(|top| up < top);
                let pos = VoxelPos(at);
                if built && air(world.get(pos)) && world.set(pos, voxel) {
                    placed += 1;
                }
            }
        }
    }
    tracing::info!(placed, "hearth demo: the hut stands");
    Some(SimEvent::VoxelsAdded {
        region: VoxelBox::new(VoxelPos(lo), VoxelPos(hi)),
    })
}

/// How high the wall is in the column `at` from the middle of the hut, voxels over the floor
/// (`None`: no wall there).
fn wall_top(at: IVec3, ahead: DVec3) -> Option<i32> {
    let edge = |v: i32| !(2 - HALF_WIDTH..HALF_WIDTH - 2).contains(&v);
    let along_x = ahead.x.abs() > ahead.z.abs();
    let (forth, side) = if along_x {
        (f64::from(at.x) * ahead.x.signum(), at.z)
    } else {
        (f64::from(at.z) * ahead.z.signum(), at.x)
    };
    if edge(side) {
        Some(ROOF)
    } else if forth >= f64::from(HALF_WIDTH - 2) {
        Some(LOW_WALL)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim_industry::rig::Rig;
    use crate::survival::test_player;
    use std::sync::Arc;

    #[test]
    fn the_player_in_the_hut_is_sheltered_and_warm_and_can_roast() {
        let mut rig = Rig::new(None);
        let mut player = test_player(&rig.materials);
        player.attach_machines(rig.tool.bodies());
        player.attach_weather(|_, _| cw_game::Weather {
            wind_m_s: 5.0,
            rain_mm_h: 8.0,
        });
        for tick in 1..=30 {
            player.tick(&mut rig.world, tick);
        }
        assert_eq!(player.comfort(), (false, false), "out in the rain");
        assert!(player.wetness() > 0.0);
        let eye = player.feet_m() + DVec3::new(0.0, 1.65, 0.0);
        let camera = FlyCamera::new(eye, 0.0, -30.0);
        let set = [(DEMO_KEY.to_owned(), 1.0)];
        let mut demo = HearthDemo::from_overrides(&set).expect("on");
        let materials = Arc::clone(&rig.materials);
        for _ in 0..200 {
            player.with_free_hands(|hands| {
                demo.frame(&mut rig.world, &camera, &rig.tool, hands, 0.05);
            });
            rig.run(1);
        }
        assert!(demo.shot_ready());
        let wet = player.wetness();
        player.look(0.0, 0.0);
        for tick in 31..=60 {
            player.tick(&mut rig.world, tick);
        }
        assert_eq!(player.comfort(), (true, true), "sheltered and warm");
        assert!(player.wetness() < wet, "the fire dries");

        // At the furnace the prompt offers to roast, looking away it does not.
        let furnace = place_m(&camera, RIGHT_M, AHEAD_M) - eye;
        let yaw = furnace.x.atan2(furnace.z) as f32;
        assert_eq!(player.roast_prompt(), None);
        player.look(yaw, -0.5);
        for tick in 61..=70 {
            player.tick(&mut rig.world, tick);
        }
        assert!(player.roast_prompt().is_some());
        // The stack above the body belongs to the furnace, too.
        player.look(yaw, -0.2);
        for tick in 71..=80 {
            player.tick(&mut rig.world, tick);
        }
        let prompt = player.roast_prompt().expect("a prompt");
        assert!(prompt.starts_with("[C] Roast "), "{prompt}");
        let raw = materials.iter().find(|(_, m)| m.roasts_to.is_some());
        let (raw, m) = raw.expect("a raw food");
        let into = m.roasts_to.as_ref().expect("roasts").into.clone();
        let into = materials.id_of(&into).expect("roasted");
        let _ = player.take_sounds();
        player.roast();
        player.tick(&mut rig.world, 81);
        let has = |p: &crate::survival::PlayerTool, id| p.carried_mg(id);
        assert!(has(&player, raw) < FOOD_MG && has(&player, into) > 0);
        let (_, cues) = player.take_sounds();
        let sizzle = |c: &crate::audio::Cue| c.kind == cw_audio::SfxKind::Sizzle;
        assert_eq!(cues.iter().filter(|c| sizzle(c)).count(), 1);
        assert!(player.notice().is_some_and(|n| n.starts_with("Roasted ")));
    }
}
