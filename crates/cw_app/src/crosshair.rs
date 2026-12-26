//! The line under the crosshair: what the keys do to what the player looks at.

use crate::micro_sculpt::{aimed_device, aimed_surface};
use crate::micro_world::MicroWorldTool;
use crate::vegetation::item_at;
use cw_core::glam::{DVec3, Vec3};
use cw_data::MaterialRegistry;
use cw_render_smooth::SmoothRenderer;
use cw_voxel::VoxelWorld;
use std::borrow::Cow;

/// Frames between two looks (the shrubs around are searched).
const LOOK_EVERY_FRAMES: u32 = 6;

/// Something in the world with keys of its own.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Target {
    /// A loose stone or stick, by its name; one under `water` leaves `E` to drinking.
    Loose { label: String, water: bool },
    /// A berry bush with fruit.
    Bush,
    /// A shrub to clear.
    Shrub,
    /// A placed micro-device: one of the knife switches, or any other.
    Device { switch: bool },
}

impl Target {
    fn line(&self) -> Cow<'_, str> {
        Cow::Borrowed(match self {
            Self::Loose { label, water: true } => {
                return format!("[E] Drink   [H] Pick up {label}").into();
            }
            Self::Loose { label, .. } => return format!("[E / H] Pick up {label}").into(),
            Self::Bush => "[H] Pick berries",
            Self::Shrub => "[H] Clear shrub",
            Self::Device { switch: true } => "[U] Flip switch   [K] Wire   [Z] Sculpt",
            Self::Device { switch: false } => "[Z] Sculpt   [K] Wire   [U] Open / close",
        })
    }
}

/// The prompt between two looks.
#[derive(Debug, Default)]
pub struct Prompt {
    frames: u32,
    target: Option<Target>,
}

impl Prompt {
    /// Looks along the view now and then: the devices within reach, then the loose items
    /// and shrubs within `item_reach_m` (none without the smooth renderer), before the terrain.
    /// `under_water` tells whether a point lies under water that can be drunk.
    pub fn look(
        &mut self,
        world: &VoxelWorld,
        registry: &MaterialRegistry,
        (eye, dir): (DVec3, Vec3),
        micro: &MicroWorldTool,
        (smooth, item_reach_m): (Option<&SmoothRenderer>, f32),
        under_water: &dyn Fn([f32; 3]) -> bool,
    ) {
        self.frames = (self.frames + 1) % LOOK_EVERY_FRAMES;
        if self.frames != 1 {
            return;
        }
        let surface_m = aimed_surface(world, registry, eye, dir).map(|s| s.0);
        let blocked_m = surface_m.unwrap_or(f32::INFINITY);
        let device =
            aimed_device(micro.world().devices(), eye, dir, blocked_m).map(|d| Target::Device {
                switch: micro.is_switch(d),
            });
        self.target = device.or_else(|| {
            let smooth = smooth?;
            let hit = item_at(smooth, eye, dir, item_reach_m, surface_m)?;
            let loose = hit.pickup.and_then(|rule| smooth.scatter_pickup(rule));
            Some(if let Some(loose) = loose {
                Target::Loose {
                    label: loose.label.clone(),
                    water: under_water(hit.pos_m),
                }
            } else if hit.fruiting {
                Target::Bush
            } else {
                Target::Shrub
            })
        });
    }

    /// What to show: the line of a `machine`, else of what was seen, else what the `hands` can do;
    /// and after it what the `fire` there is good for.
    pub fn line<'a>(
        &'a self,
        machine: Option<&'a str>,
        hands: Option<&'a str>,
        fire: Option<&'a str>,
    ) -> Option<Cow<'a, str>> {
        let line = (machine.map(Cow::Borrowed))
            .or_else(|| self.target.as_ref().map(Target::line))
            .or(hands.map(Cow::Borrowed));
        match (line, fire) {
            (Some(line), Some(fire)) => Some(format!("{line}   {fire}").into()),
            (line, fire) => line.or(fire.map(Cow::Borrowed)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::micro_world::build_part;
    use cw_sim_industry::{BenchSupply, Blueprint, DEFAULT_DEVICE_SCALE_M, DevicePose};
    use cw_voxel::VoxelBounds;
    use std::sync::Arc;

    #[test]
    fn the_nearest_thing_with_keys_gets_the_line() {
        let reg = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
        let world = VoxelWorld::new(VoxelBounds::new(
            cw_core::coords::VoxelPos::new(-32, -32, -32),
            cw_core::coords::VoxelPos::new(32, 32, 32),
        ));
        let mut micro = MicroWorldTool::new(Arc::clone(&reg), None, &[]);
        let supply = BenchSupply {
            emf_v: 0.0,
            source_resistance_ohm: 1.0,
        };
        for (blueprint, z) in [(Blueprint::KnifeSwitch, 1.0), (Blueprint::MicroLamp, -1.0)] {
            let pose = DevicePose {
                pos_m: DVec3::new(0.0, 0.0, z),
                yaw_rad: 0.0,
                scale_m: DEFAULT_DEVICE_SCALE_M,
            };
            micro.place(build_part(blueprint, &reg).expect("part"), pose, supply);
        }
        let look = |dir: Vec3| {
            let mut p = Prompt::default();
            let view = (DVec3::new(0.0, 0.05, 0.0), dir);
            p.look(&world, &reg, view, &micro, (None, 2.0), &|_| false);
            p
        };
        assert!(
            look(Vec3::Z)
                .line(None, None, None)
                .is_some_and(|l| l.starts_with("[U] Flip switch"))
        );
        assert!(
            look(Vec3::NEG_Z)
                .line(None, None, None)
                .is_some_and(|l| l.starts_with("[Z] Sculpt"))
        );
        let nothing = look(Vec3::Y);
        assert_eq!(nothing.line(None, None, None), None);
        assert_eq!(
            nothing.line(None, Some("[E] Drink"), None).as_deref(),
            Some("[E] Drink")
        );
        assert_eq!(
            look(Vec3::Z)
                .line(Some("Kiln"), Some("[E] Drink"), None)
                .as_deref(),
            Some("Kiln")
        );
        // A fire adds its key and takes none away.
        let fire = Some("[C] Roast berries");
        assert_eq!(nothing.line(None, None, fire).as_deref(), fire);
        assert_eq!(
            nothing.line(Some("Kiln   [E] Load"), None, fire).as_deref(),
            Some("Kiln   [E] Load   [C] Roast berries")
        );
    }

    #[test]
    fn a_loose_stone_is_picked_up_with_either_key_but_not_through_water_with_e() {
        let prompt = |water| Prompt {
            frames: 0,
            target: Some(Target::Loose {
                label: "loose stone".into(),
                water,
            }),
        };
        let line = |water, machine| {
            let p = prompt(water);
            p.line(machine, Some("[E] Drink"), None)
                .map(Cow::into_owned)
        };
        assert_eq!(
            line(false, None).as_deref(),
            Some("[E / H] Pick up loose stone")
        );
        assert_eq!(
            line(true, None).as_deref(),
            Some("[E] Drink   [H] Pick up loose stone")
        );
        assert_eq!(line(false, Some("Kiln")).as_deref(), Some("Kiln"));
    }
}
