//! Digging wet soil keeps its water (M6 task B): the player digs soil that the hydro holds
//! saturated, the inventory takes the dry mass of the voxels, and the water of the soil that is
//! gone surfaces in the hydro, which keeps its exact water ledger. Needs a GPU (skipped without).

#[cfg(test)]
mod tests {
    use cw_core::coords::VoxelPos;
    use cw_core::glam::DVec3;
    use cw_data::{MaterialRegistry, PlayerData, ToolsData};
    use cw_game::{InteractEnv, Mode, Player, PlayerInput, ToolItem};
    use cw_gpu::{GpuConfig, HeadlessGpu};
    use cw_sim::{Sim, SimEvent};
    use cw_sim_hydro::{Hydro, HydroConfig};
    use cw_voxel::{UnloadedPolicy, Voxel, VoxelBounds, VoxelWorld};

    const SIZE_XZ: i32 = 512;
    const SIZE_Y: i32 = 192;
    /// Top of the plateau in voxels.
    const PLATEAU: i32 = 100;
    /// Voxels of soil on the plateau.
    const SOIL: i32 = 4;
    /// Cell (60, 62) of the hydro grid covers voxels x 240..244, z 248..252.
    const CELL: (usize, usize) = (60, 62);

    fn slot_of(cx: usize, cz: usize) -> usize {
        (cz % 64) * 64 + (cx % 64)
    }

    #[test]
    fn digging_wet_soil_gives_the_inventory_the_dry_mass_and_the_water_stays_in_the_hydro() {
        let Ok(gpu) = HeadlessGpu::new_blocking(GpuConfig::default()) else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let tools = ToolsData::load_bundled(&reg).expect("tools");
        let data = PlayerData::load_bundled().expect("player data");
        let loam = reg
            .iter()
            .find(|(_, m)| m.phase == cw_data::Phase::Granular && m.name == "loam")
            .map(|(id, _)| id)
            .expect("a soil to dig");
        // The plateau: rock, then SOIL voxels of soil (found by name only to build the scene;
        // the dig itself reads phases and properties).
        let rock = reg
            .iter()
            .find(|(_, m)| m.phase == cw_data::Phase::Solid && m.tags.iter().any(|t| t == "stone"))
            .map(|(id, _)| id)
            .expect("a rock");
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(SIZE_XZ, SIZE_Y, SIZE_XZ),
        ));
        world.fill_box(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(SIZE_XZ, PLATEAU - SOIL, SIZE_XZ),
            Voxel::from_material(rock),
        );
        world.fill_box(
            VoxelPos::new(0, PLATEAU - SOIL, 0),
            VoxelPos::new(SIZE_XZ, PLATEAU, SIZE_XZ),
            Voxel::from_material(loam),
        );
        let mut cfg = HydroConfig {
            window_cells: 64,
            evaporation_mm_per_day: 0.0,
            entry_saturation: 1.0,
            ..HydroConfig::default()
        };
        cfg.weather.storm_interval_mean_days = 1.0e9;
        let (hydro, handle) =
            Hydro::new(gpu.device.clone(), gpu.queue.clone(), cfg, 7).expect("hydro");
        let mut sim = Sim::new(7);
        sim.add_subsystem(Box::new(hydro), 1);
        handle.set_focus(24.0, 24.0);
        for _ in 0..30 {
            sim.tick(&mut world, &reg);
        }
        let totals = |h: &cw_sim_hydro::HydroHandle| {
            let snap = h.snapshot().expect("snapshot");
            let k = slot_of(CELL.0, CELL.1);
            (
                snap.depth_hu.iter().map(|&d| i64::from(d)).sum::<i64>()
                    + snap.soil_w_hu.iter().map(|&w| i64::from(w)).sum::<i64>(),
                snap.soil_params[k][0],
                snap.depth_hu[k],
            )
        };
        let (water0, cap0, depth0) = totals(&handle);
        let ledger0 = handle.ledger();
        assert!(cap0 > 1000, "the cell has soil: {cap0} HU of capacity");
        assert_eq!(depth0, 0, "nothing stands on the soil");
        assert_eq!(
            world.get(VoxelPos::new(242, PLATEAU - 1, 249)).material(),
            loam
        );

        // A player with a shovel stands over the cell and digs the top layer under the crosshair
        // (2 x 2 voxels, all inside the cell).
        let mut player = Player::new(&data, DVec3::new(24.2, 10.0, 24.95), Mode::Survival);
        let shovel = tools.tool("wooden_shovel").expect("shovel");
        player
            .inventory_mut()
            .add_tool(ToolItem::with_hardest_head(shovel, &reg).expect("shovel item"));
        player.cycle_tool();
        let input = PlayerInput {
            pitch_rad: -std::f32::consts::FRAC_PI_2,
            dig: true,
            ..PlayerInput::default()
        };
        let inventory0 = player.inventory().mass_mg();
        let mut dug = false;
        for _ in 0..200 {
            let env = InteractEnv {
                registry: &reg,
                tools: &tools,
                unloaded: UnloadedPolicy::Air,
                displace: None,
            };
            // Ticks of one second of digging each keep the test short; the world ticks as usual.
            for event in player.interact(&input, &mut world, env, 1.0) {
                assert!(matches!(event, SimEvent::VoxelsRemoved { .. }));
                sim.emit(event);
                dug = true;
            }
            sim.tick(&mut world, &reg);
            if dug {
                break;
            }
        }
        assert!(dug, "the shovel digs the soil");
        let voxels = (player.inventory().material_mg(loam)) / reg.voxel_mass_mg(loam);
        assert_eq!(voxels, 4, "a shovel takes 2 x 2 x 1 voxels");
        assert_eq!(
            player.inventory().mass_mg() - inventory0,
            4 * reg.voxel_mass_mg(loam),
            "the inventory holds the dry mass of the voxels"
        );
        for _ in 0..30 {
            sim.tick(&mut world, &reg);
        }
        let (water1, cap1, depth1) = totals(&handle);
        let ledger1 = handle.ledger();
        assert!(cap1 < cap0, "the soil lost capacity: {cap1} vs {cap0}");
        assert!(depth1 > 0, "the water of the removed soil surfaced");
        let stats = handle.stats();
        assert!(stats.ledger_ok, "{:?}", stats.violation);
        // The water of the cell is where it was: the total of surface and soil changed only by
        // what the hydro itself drained to the groundwater, and nothing came from or went to
        // the voxels or the border.
        let flows = |l: &cw_sim_hydro::Ledger| {
            (
                l.rain_hu,
                l.inflow_hu,
                l.evaporated_hu,
                l.boundary_out_hu,
                l.exchange_in_hu,
                l.exchange_out_hu,
                l.exited_surface_hu,
                l.exited_soil_hu,
            )
        };
        assert_eq!(flows(&ledger0), flows(&ledger1), "no other water flows");
        let drained = (ledger1.drained_hu - ledger0.drained_hu) as i64;
        assert_eq!(
            water1 + drained,
            water0,
            "surface plus soil water: only drainage leaves"
        );
    }
}
