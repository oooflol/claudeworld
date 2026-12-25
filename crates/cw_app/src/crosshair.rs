//! The line under the crosshair: what the keys do to what the player looks at.

use crate::micro_sculpt::{aimed_device, aimed_surface};
use crate::micro_world::MicroWorldTool;
use crate::vegetation::shrub_at;
use cw_core::glam::{DVec3, Vec3};
use cw_data::MaterialRegistry;
use cw_render_smooth::SmoothRenderer;
use cw_voxel::VoxelWorld;

/// Frames between two looks (the shrubs around are searched).
const LOOK_EVERY_FRAMES: u32 = 6;

/// Something in the world with keys of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Target {
    /// A berry bush with fruit.
    Bush,
    /// A shrub to clear.
    Shrub,
    /// A placed micro-device: one of the knife switches, or any other.
    Device { switch: bool },
}

impl Target {
    fn line(self) -> &'static str {
        match self {
            Self::Bush => "[H] Pick berries",
            Self::Shrub => "[H] Clear shrub",
            Self::Device { switch: true } => "[U] Flip switch   [K] Wire   [Z] Sculpt",
            Self::Device { switch: false } => "[Z] Sculpt   [K] Wire   [U] Open / close",
        }
    }
}

/// The prompt between two looks.
#[derive(Debug, Default)]
pub struct Prompt {
    frames: u32,
    target: Option<Target>,
}

impl Prompt {
    /// Looks along the view now and then: the devices within reach, then the shrubs within
    /// `shrub_reach_m` (none without the smooth renderer), before the terrain.
    pub fn look(
        &mut self,
        world: &VoxelWorld,
        registry: &MaterialRegistry,
        (eye, dir): (DVec3, Vec3),
        micro: &MicroWorldTool,
        smooth: Option<&SmoothRenderer>,
        shrub_reach_m: f32,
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
            let hit = shrub_at(smooth?, eye, dir, shrub_reach_m, surface_m)?;
            Some(if hit.fruiting {
                Target::Bush
            } else {
                Target::Shrub
            })
        });
    }

    /// What to show: the line of a `machine`, else of what was seen, else what the `hands` can do.
    pub fn line<'a>(&self, machine: Option<&'a str>, hands: Option<&'a str>) -> Option<&'a str> {
        machine.or(self.target.map(Target::line)).or(hands)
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
            p.look(&world, &reg, view, &micro, None, 2.0);
            p
        };
        assert!(
            look(Vec3::Z)
                .line(None, None)
                .is_some_and(|l| l.starts_with("[U] Flip switch"))
        );
        assert!(
            look(Vec3::NEG_Z)
                .line(None, None)
                .is_some_and(|l| l.starts_with("[Z] Sculpt"))
        );
        let nothing = look(Vec3::Y);
        assert_eq!(nothing.line(None, None), None);
        assert_eq!(nothing.line(None, Some("[E] Drink")), Some("[E] Drink"));
        assert_eq!(
            look(Vec3::Z).line(Some("Kiln"), Some("[E] Drink")),
            Some("Kiln")
        );
    }
}
