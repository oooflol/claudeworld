//! The water of the plants stays a closed books (M7a task D): what the plants transpire is taken
//! from the soil store of the hydro window, and the vapour of the climate gains exactly that, in
//! integers. Hydro, climate and plants are run together on a voxel world. Needs a GPU (skipped
//! without).

#[cfg(test)]
mod tests {
    use cw_core::coords::VoxelPos;
    use cw_data::{MaterialRegistry, PlantRegistry};
    use cw_gpu::{GpuConfig, HeadlessGpu};
    use cw_sim::Sim;
    use cw_sim::climate::ClimatePort;
    use cw_sim_climate::{Climate, ClimateConfig, UniformClimatology};
    use cw_sim_hydro::{Hydro, HydroConfig, HydroHandle};
    use cw_sim_plants::soil::SoilColumn;
    use cw_sim_plants::{Controls, Plants, PlantsConfig, PlantsHandle};
    use cw_voxel::{Voxel, VoxelBounds, VoxelWorld};
    use std::sync::Arc;

    const SIZE_XZ: i32 = 512;
    const SIZE_Y: i32 = 192;
    const PLATEAU: i32 = 100;

    struct Scene {
        reg: MaterialRegistry,
        world: VoxelWorld,
        sim: Sim,
        hydro: HydroHandle,
        plants: PlantsHandle,
        climate: Option<cw_sim_climate::ClimateHandle>,
        port: ClimatePort,
        /// Transpiration the climate side of the port was handed, summed over the ticks.
        vapour_gain_hu: u64,
        _gpu: HeadlessGpu,
    }

    /// A loam plateau with a meadow of 400 columns in the hydro window. `entry_saturation` is
    /// the saturation of the soil store when a cell enters the window; with `real_climate` a
    /// climate subsystem runs and takes the flows, otherwise the test does.
    fn scene(entry_saturation: f64, real_climate: bool) -> Option<Scene> {
        let gpu = HeadlessGpu::new_blocking(GpuConfig::default()).ok()?;
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let plant_reg = Arc::new(PlantRegistry::load_bundled(&reg).expect("plants"));
        let mut world = VoxelWorld::new(VoxelBounds::new(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(SIZE_XZ, SIZE_Y, SIZE_XZ),
        ));
        let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
        let loam = Voxel::from_material(reg.id_of("loam").expect("loam"));
        world.fill_box(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(SIZE_XZ, PLATEAU - 4, SIZE_XZ),
            granite,
        );
        world.fill_box(
            VoxelPos::new(0, PLATEAU - 4, 0),
            VoxelPos::new(SIZE_XZ, PLATEAU, SIZE_XZ),
            loam,
        );
        let port = ClimatePort::new();
        let mut sim = Sim::new(7);
        let mut climate_handle = None;
        if real_climate {
            let mut cfg = ClimateConfig::bundled().expect("data");
            cfg.storm.storm_interval_mean_days = 1.0e9;
            cfg.cloudburst.interval_mean_days = 0.0;
            cfg.drought.interval_mean_days = 0.0;
            let (mut climate, handle) =
                Climate::new(cfg, Arc::new(UniformClimatology::default()), 7);
            climate.set_port(port.clone());
            sim.add_subsystem(Box::new(climate), 1);
            climate_handle = Some(handle);
        }
        let mut cfg = HydroConfig {
            window_cells: 64,
            evaporation_mm_per_day: 0.0,
            entry_saturation,
            ..HydroConfig::default()
        };
        cfg.weather.storm_interval_mean_days = 1.0e9;
        let (mut hydro, hydro_handle) =
            Hydro::new(gpu.device.clone(), gpu.queue.clone(), cfg, 7).expect("hydro");
        hydro.set_climate(port.clone());
        let moisture = hydro_handle.moisture_source();
        sim.add_subsystem(Box::new(hydro), 1);
        hydro_handle.set_focus(25.6, 25.6);

        let (mut plants, plants_handle) = Plants::new(
            Arc::clone(&plant_reg),
            PlantsConfig {
                period_ticks: 4,
                // Half a game day per update: the meadow grows fast.
                time_factor: 0.5 * 86_400.0 / (0.05 * 4.0),
                check_every_periods: 5,
                ..PlantsConfig::default()
            },
        );
        plants.set_soil_moisture(moisture);
        plants.set_climate(port.clone());
        let grass = plant_reg.id_of("meadow_grass").expect("grass");
        let rich = SoilColumn {
            available_ug: [0, 400_000_000, 40_000_000, 400_000_000],
            organic_ug: [600_000_000, 40_000_000, 4_000_000, 4_000_000],
        };
        // The window covers cells 32..96; the meadow is 20 x 20 cells in its middle.
        for x in 54..74 {
            for z in 54..74 {
                plants.layer_mut().add_column((x, z), rich);
                plants.layer_mut().plant((x, z), grass, 50_000);
            }
        }
        // Soil water is what limits transpiration here, not the moisture the plants feel.
        plants_handle.set_controls(Controls {
            moisture: Some(0.5),
            ..Controls::default()
        });
        sim.add_subsystem(Box::new(plants), 1);
        Some(Scene {
            reg,
            world,
            sim,
            hydro: hydro_handle,
            plants: plants_handle,
            climate: climate_handle,
            port,
            vapour_gain_hu: 0,
            _gpu: gpu,
        })
    }

    impl Scene {
        /// Runs `ticks` ticks. Without a real climate the test plays it: it takes the flows
        /// every tick and adds up the transpiration the vapour gains.
        fn run(&mut self, ticks: u32) {
            for _ in 0..ticks {
                self.sim.tick(&mut self.world, &self.reg);
                if self.climate.is_none() {
                    self.vapour_gain_hu += self
                        .port
                        .take_flows()
                        .iter()
                        .map(|f| f.transpired_hu)
                        .sum::<u64>();
                }
            }
        }

        fn assert_invariants(&self) {
            for (name, report) in self.sim.check_invariants(&self.world) {
                assert!(report.is_ok(), "{name}: {report:?}");
            }
            assert!(
                self.hydro.stats().ledger_ok,
                "{:?}",
                self.hydro.stats().violation
            );
        }
    }

    #[test]
    fn what_the_plants_transpire_leaves_the_soil_and_enters_the_vapour_exactly() {
        let Some(mut s) = scene(1.0, false) else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        s.run(600);
        let soil_debit = s.hydro.ledger().transpired_hu;
        let demand_m3 = s.plants.snapshot().transpired_m3;
        assert!(soil_debit > 0, "the meadow drew water from the soil");
        assert!(demand_m3 > 0.0, "the plants asked for water");
        // The vapour of the climate gained exactly what left the soil store, not a unit more.
        assert_eq!(
            s.vapour_gain_hu, soil_debit,
            "vapour gain equals soil debit"
        );
        // The hydro's own identity (grid water = entered + rain - everything that left,
        // transpiration included) and the ledgers of plants and climate hold.
        s.assert_invariants();
        // The plants asked for water and the wet soil gave it (within what the window and the
        // dither of a few HU per cell allow).
        let debited_m3 = soil_debit as f64 * cw_sim::units::HU_M3;
        eprintln!("transpired: asked {demand_m3:.4} m3, taken from the soil {debited_m3:.4} m3");
        assert!(
            debited_m3 > 0.5 * demand_m3 && debited_m3 < 1.05 * demand_m3,
            "debited {debited_m3} m3 of {demand_m3} m3 asked"
        );
    }

    #[test]
    fn a_dry_soil_gives_no_water_to_the_plants_and_the_air_gains_none() {
        let Some(mut s) = scene(0.0, false) else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        s.run(400);
        assert!(s.plants.snapshot().transpired_m3 > 0.0, "the plants asked");
        let hydro = s.hydro.ledger();
        assert_eq!(hydro.transpired_hu, 0, "there was no water to take");
        assert_eq!(s.vapour_gain_hu, 0, "nothing was created");
        s.assert_invariants();
    }

    #[test]
    fn the_climate_books_the_transpiration_the_hydro_debited() {
        let Some(mut s) = scene(1.0, true) else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        s.run(500);
        // A killing frost stops the growth, so no more water is asked for; then the last flows
        // reach the climate.
        s.plants.set_controls(Controls {
            moisture: Some(0.5),
            temperature_k: Some(200.0),
            ..Controls::default()
        });
        s.run(200);
        let debited = s.hydro.ledger().transpired_hu;
        assert!(debited > 0);
        let climate = s.climate.clone().expect("climate");
        let booked = climate.snapshot().ledger.transpired_hu;
        assert_eq!(booked, debited, "the climate booked exactly the soil debit");
        s.assert_invariants();
    }
}
