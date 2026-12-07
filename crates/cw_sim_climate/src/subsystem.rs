//! `cw_sim::Subsystem` for the climate.

use crate::climate::Climate;
use cw_sim::{InvariantReport, SimContext, Subsystem, WakePolicy};

impl Subsystem for Climate {
    fn name(&self) -> &str {
        "climate"
    }

    fn tick(&mut self, ctx: &mut SimContext<'_>) {
        // The climate reads no voxels, so it has nothing to do in any chunk. A chunk it does
        // not settle stays awake for every subsystem (the scheduler sleeps a chunk when all
        // have settled it), which made granular matter rescan every awake chunk every tick.
        for c in ctx.pending_chunks() {
            ctx.settle(c);
        }
        Climate::tick(self);
    }

    fn wake_policy(&self) -> WakePolicy {
        // The climate reads no voxels: edits wake nothing for it.
        WakePolicy {
            reach_voxels: 0,
            own_reach_voxels: 0,
            on_value_changes: false,
        }
    }

    fn invariants(&self, _world: &cw_voxel::VoxelWorld) -> InvariantReport {
        match self.check_ledger() {
            Ok(()) => InvariantReport::ok(),
            Err(e) => InvariantReport {
                violations: vec![e],
            },
        }
    }

    fn state_hash(&self) -> u64 {
        Climate::state_hash(self)
    }

    fn summary(&self) -> Option<String> {
        let l = self.ledger();
        let s = self.stores();
        Some(format!(
            "{} ticks, vapour {:.3} m3 cloud {:.4} m3 snow {:.4} m3, evaporated {:.3} m3 rain {:.3} m3 border net {:.3} m3",
            self.ticks(),
            s.vapour_hu as f64 * cw_sim::units::HU_M3,
            s.cloud_hu as f64 * cw_sim::units::HU_M3,
            s.snow_hu as f64 * cw_sim::units::HU_M3,
            l.evaporated_hu as f64 * cw_sim::units::HU_M3,
            l.to_hydro_hu as f64 * cw_sim::units::HU_M3,
            l.border_net_hu() as f64 * cw_sim::units::HU_M3,
        ))
    }
}
