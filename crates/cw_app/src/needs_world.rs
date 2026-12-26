//! The needs against the real atmosphere and hydro (M6 task C): a sealed chamber with the player
//! in it, and drinking from a hydro pond. Both need a GPU (skipped without).

#[cfg(test)]
mod tests {
    use cw_core::coords::VoxelPos;
    use cw_core::glam::DVec3;
    use cw_data::{GasRegistry, MaterialRegistry, PlayerData, ToolsData};
    use cw_game::{Activity, Hazard, LiveEnv, Mode, NeedsParams, Player, PlayerEvent, PlayerInput};
    use cw_gpu::{GpuConfig, HeadlessGpu};
    use cw_physics::{MaterialClasses, VoxelWater};
    use cw_sim::{AirPort, CouplingPort, Sim};
    use cw_sim_atmos::config::AmbientConfig;
    use cw_sim_atmos::{Atmos, AtmosConfig, AtmosHandle, SLOTS};
    use cw_voxel::{UnloadedPolicy, Voxel, VoxelBounds, VoxelWorld};
    use std::sync::Arc;

    const DT_S: f32 = 0.05;
    const GROUND: i32 = 160;

    fn p(x: i32, y: i32, z: i32) -> VoxelPos {
        VoxelPos::new(x, y, z)
    }

    struct Chamber {
        reg: Arc<MaterialRegistry>,
        gases: GasRegistry,
        world: VoxelWorld,
        sim: Sim,
        handle: AtmosHandle,
        air: AirPort,
        player: Player,
        params: Arc<NeedsParams>,
        classes: MaterialClasses,
        data: PlayerData,
        _gpu: HeadlessGpu,
    }

    /// A sealed chamber of 20 x 20 x 20 voxels (2 m) in granite, the atmosphere, a player.
    fn chamber() -> Option<Chamber> {
        let gpu = HeadlessGpu::new_blocking(GpuConfig::default()).ok()?;
        let reg = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
        let gases = GasRegistry::load_bundled().expect("gases");
        let data = PlayerData::load_bundled().expect("player data");
        let tools = ToolsData::load_bundled(&reg).expect("tools");
        let mut world = VoxelWorld::new(VoxelBounds::new(p(0, 0, 0), p(1024, 320, 1024)));
        let granite = Voxel::from_material(reg.id_of("granite").expect("granite"));
        world.fill_box(p(0, 0, 0), p(1024, GROUND, 1024), granite);
        world.fill_box(p(32, 130, 32), p(52, 150, 52), Voxel::AIR);
        let cfg = AtmosConfig {
            window_cells: [32, 24, 32],
            ambient: AmbientConfig {
                sea_level_y_m: 0.0,
                ..AmbientConfig::default()
            },
            ..AtmosConfig::default()
        };
        let (mut atmos, handle) =
            Atmos::new(gpu.device.clone(), gpu.queue.clone(), cfg, &gases, &reg).expect("atmos");
        let air = AirPort::new();
        atmos.set_air_port(air.clone());
        let mut sim = Sim::new(3);
        sim.add_subsystem(Box::new(atmos), 1);
        let reactions = cw_data::ReactionRegistry::load_bundled(&reg, &gases).expect("reactions");
        let params = Arc::new(
            NeedsParams::new(
                &data,
                &gases,
                &reg,
                &reactions,
                f64::from(tools.game_time_factor),
            )
            .expect("params"),
        );
        let feet = DVec3::new(4.2, 13.0, 4.2);
        let mut player = Player::new(&data, feet, Mode::Survival);
        player.enable_life(Arc::clone(&params), feet);
        let classes = MaterialClasses::from_registry(&reg);
        Some(Chamber {
            reg,
            gases,
            world,
            sim,
            handle,
            air,
            player,
            params,
            classes,
            data,
            _gpu: gpu,
        })
    }

    impl Chamber {
        fn tick(&mut self, input: &PlayerInput) -> Vec<PlayerEvent> {
            self.handle.set_focus(4.2, 14.0, 4.2);
            self.sim.tick(&mut self.world, &self.reg);
            let water = VoxelWater::new(&self.world, &self.classes);
            self.player
                .tick(input, &self.world, &self.classes, &water, &[], DT_S);
            let env = LiveEnv {
                registry: &self.reg,
                classes: &self.classes,
                unloaded: UnloadedPolicy::Air,
                air: &self.air,
                hydro: None,
                moisture: None,
                injury: self.data.injury,
                weather: cw_game::Weather::default(),
                heat_sources: &[],
            };
            let _ = self.player.live(input, &mut self.world, &env, DT_S);
            self.player.take_events()
        }

        /// Total of a species over the window in umol and the gas energy in mJ.
        fn window_total(&self, name: &str) -> (u64, u64) {
            let slot = self.gases.id_of(name).expect("species").index();
            let snap = self.handle.snapshot().expect("snapshot").expect("window");
            let n = snap.grid.moles.len() / SLOTS;
            let moles = (0..n)
                .map(|c| u64::from(snap.grid.moles[c * SLOTS + slot]))
                .sum();
            let energy = snap.grid.energy.iter().map(|&e| u64::from(e)).sum();
            (moles, energy)
        }
    }

    #[test]
    fn a_sealed_chamber_runs_out_of_air_at_the_rate_of_the_data_with_exact_books() {
        let Some(mut c) = chamber() else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        let idle = PlayerInput::default();
        for _ in 0..200 {
            c.tick(&idle);
        }
        assert!(c.player.body().grounded, "the player stands in the chamber");
        assert!(
            c.air.view().is_some_and(|v| v.gas_voxels > 0),
            "the head cell is read"
        );
        let t = |c: &Chamber| c.player.life().expect("life").needs().totals;
        let (o2_0, e_0) = c.window_total("O2");
        let (co2_0, _) = c.window_total("CO2");
        let (taken_0, given_0) = (t(&c).o2_taken_umol, t(&c).co2_given_umol);
        let ticks = 4000u64;
        for _ in 0..ticks {
            c.tick(&idle);
        }
        let (o2_1, e_1) = c.window_total("O2");
        let (co2_1, _) = c.window_total("CO2");
        let totals = t(&c);
        // Exact: what left the air is what the body took, what the body gave is in the air.
        assert_eq!(o2_0 - o2_1, totals.o2_taken_umol - taken_0, "oxygen");
        assert_eq!(
            co2_1 - co2_0,
            totals.co2_given_umol - given_0,
            "carbon dioxide"
        );
        assert!(co2_1 > co2_0 && e_1 > e_0, "CO2 and heat rise");
        // The rate of the data, within 2 %.
        let seconds = ticks as f64 * f64::from(DT_S);
        let predicted = c.params.o2_umol_per_s(c.params.activity_w(Activity::Idle)) * seconds;
        let measured = (o2_0 - o2_1) as f64;
        assert!(
            (measured / predicted - 1.0).abs() < 0.02,
            "{measured} umol against {predicted}"
        );
        // The atmosphere's ledger holds with the exchange in it.
        let stats = c.handle.stats();
        assert!(
            stats.ledger_ok,
            "ledger: {:?}",
            c.handle.ledger().violations
        );
        assert!(c.handle.ledger().is_exact());
        // The heat that left the body is in the gas (some of it goes on into the walls through
        // the atmosphere's heat pass, which the gas energy alone does not show; the ledger
        // above counts both).
        assert!(totals.heat_given_mj > 0);
        let d_e = e_1 as i64 - e_0 as i64;
        assert!(
            d_e > 0 && d_e < totals.heat_given_mj,
            "{d_e} mJ of gas energy"
        );
    }

    /// Cost of the head probe and the exchange in the atmosphere tick: interleaved pairs of
    /// runs without (A: nobody sets the head, no probe) and with (B) the player.
    /// `cargo test --release -p cw_app --bin claudeworld -- --ignored --nocapture atmos_cost`
    #[test]
    #[ignore = "a measurement"]
    fn atmos_cost_of_the_head_probe() {
        let idle = PlayerInput::default();
        let mut diffs = Vec::new();
        for _ in 0..3 {
            let mut times = [0.0f64; 2];
            for (k, with_player) in [false, true].into_iter().enumerate() {
                let Some(mut c) = chamber() else {
                    return;
                };
                for _ in 0..200 {
                    c.handle.set_focus(4.2, 14.0, 4.2);
                    c.sim.tick(&mut c.world, &c.reg);
                    if with_player {
                        c.tick(&idle);
                    }
                }
                let t = std::time::Instant::now();
                let n = 1500;
                for _ in 0..n {
                    c.handle.set_focus(4.2, 14.0, 4.2);
                    c.sim.tick(&mut c.world, &c.reg);
                    if with_player {
                        // the player's part, not counted: only its effect on the next tick
                        let env = LiveEnv {
                            registry: &c.reg,
                            classes: &c.classes,
                            unloaded: UnloadedPolicy::Air,
                            air: &c.air,
                            hydro: None,
                            moisture: None,
                            injury: c.data.injury,
                            weather: cw_game::Weather::default(),
                            heat_sources: &[],
                        };
                        let t0 = std::time::Instant::now();
                        let _ = c.player.live(&idle, &mut c.world, &env, DT_S);
                        times[k] -= t0.elapsed().as_secs_f64();
                    }
                }
                times[k] += t.elapsed().as_secs_f64();
                times[k] = times[k] / f64::from(n) * 1e6;
            }
            println!(
                "atmos tick without / with the head probe: {:.1} / {:.1} us",
                times[0], times[1]
            );
            diffs.push(times[1] - times[0]);
        }
        diffs.sort_by(|a, b| a.total_cmp(b));
        println!("median of the differences: {:.1} us per tick", diffs[1]);
    }

    #[test]
    fn in_thin_air_in_a_sealed_chamber_the_player_dies_and_the_inventory_drops() {
        let Some(mut c) = chamber() else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        let idle = PlayerInput::default();
        for _ in 0..100 {
            c.tick(&idle);
        }
        // Take 75 % of the oxygen out of every cell of the chamber (the energy with it).
        let snap = c.handle.snapshot().expect("snapshot").expect("window");
        let o2 = c.gases.id_of("O2").expect("O2").index();
        for cx in 4..7 {
            for cy in 16..19 {
                for cz in 4..7 {
                    let cell = [cx, cy, cz];
                    let Some((state, voxels)) = snap.cell(cell) else {
                        continue;
                    };
                    if voxels == 0 {
                        continue;
                    }
                    let mut delta = [0i32; SLOTS];
                    delta[o2] = -((u64::from(state.moles[o2]) * 3 / 4) as i32);
                    let cv: f64 = (0..SLOTS)
                        .map(|i| f64::from(state.moles[i]) * 1e-6 * 21.0)
                        .sum();
                    let _ = cv;
                    let frac = f64::from(-delta[o2]) / f64::from(state.moles.iter().sum::<u32>());
                    c.handle
                        .add_source(cell, delta, -((f64::from(state.energy) * frac) as i32));
                }
            }
        }
        let granite = c.reg.id_of("granite").expect("granite");
        let at = VoxelPos::new(42, 130, 42);
        c.player
            .inventory_mut()
            .add(granite, 4 * c.reg.voxel_mass_mg(granite) + 999)
            .expect("add");
        let before = c.player.inventory().mass_mg();
        let mut died = None;
        for t in 0..20_000u64 {
            for e in c.tick(&idle) {
                if let PlayerEvent::Died { hazard, .. } = e {
                    died = Some((t, hazard));
                }
            }
            if died.is_some() {
                break;
            }
        }
        let (t, hazard) = died.expect("the player suffocates");
        assert_eq!(hazard, Hazard::Hypoxia);
        let seconds = t as f64 * 0.05;
        assert!(seconds > 100.0, "the store lasts a while: {seconds} s");
        // Nothing was lost: the world and the stash hold what the inventory held.
        let mut voxels = 0;
        for z in 32..52 {
            for y in 130..150 {
                for x in 32..52 {
                    if c.world.get(p(x, y, z)).material() == granite {
                        voxels += 1;
                    }
                }
            }
        }
        let stash: u64 = c
            .player
            .life()
            .expect("life")
            .stashes()
            .iter()
            .map(|s| s.mass_mg())
            .sum();
        assert_eq!(voxels * c.reg.voxel_mass_mg(granite) + stash, before);
        let _ = at;
    }

    #[test]
    fn drinking_from_the_hydro_takes_exactly_that_much_from_the_cells() {
        use cw_sim_hydro::{Hydro, HydroConfig};
        const SIZE_XZ: i32 = 512;
        const PLATEAU: i32 = 100;
        let Ok(gpu) = HeadlessGpu::new_blocking(GpuConfig::default()) else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        let reg = Arc::new(MaterialRegistry::load_bundled().expect("materials"));
        let gases = GasRegistry::load_bundled().expect("gases");
        let data = PlayerData::load_bundled().expect("player data");
        let rock = reg
            .iter()
            .find(|(_, m)| m.phase == cw_data::Phase::Solid && m.tags.iter().any(|t| t == "stone"))
            .map(|(id, _)| id)
            .expect("a rock");
        let mut world = VoxelWorld::new(VoxelBounds::new(p(0, 0, 0), p(SIZE_XZ, 192, SIZE_XZ)));
        world.fill_box(
            p(0, 0, 0),
            p(SIZE_XZ, PLATEAU, SIZE_XZ),
            Voxel::from_material(rock),
        );
        // A pond of 16 x 16 voxels, 3 voxels deep, level with the plateau.
        world.fill_box(p(240, PLATEAU - 3, 240), p(256, PLATEAU, 256), Voxel::AIR);
        let reactions = cw_data::ReactionRegistry::load_bundled(&reg, &gases).expect("reactions");
        let params =
            Arc::new(NeedsParams::new(&data, &gases, &reg, &reactions, 1.0).expect("params"));
        let water = Voxel::from_material(params.water_material);
        world.fill_box(p(240, PLATEAU - 3, 240), p(256, PLATEAU, 256), water);
        let mut cfg = HydroConfig {
            window_cells: 64,
            evaporation_mm_per_day: 0.0,
            ..HydroConfig::default()
        };
        cfg.weather.storm_interval_mean_days = 1.0e9;
        let (mut hydro, handle) =
            Hydro::new(gpu.device.clone(), gpu.queue.clone(), cfg, 7).expect("hydro");
        let port = CouplingPort::new();
        hydro.set_coupling(port.clone());
        let mut sim = Sim::new(7);
        sim.add_subsystem(Box::new(hydro), 1);
        handle.set_focus(24.0, 24.0);
        let classes = MaterialClasses::from_registry(&reg);
        let field = handle.moisture_source();
        let air = AirPort::new();
        let feet = DVec3::new(23.8, 10.0, 24.8);
        let mut player = Player::new(&data, feet, Mode::Survival);
        player.enable_life(Arc::clone(&params), feet);
        player.life_mut().expect("life").needs_mut().water_w = params.reserve_w / 4;
        let step =
            |sim: &mut Sim, world: &mut VoxelWorld, player: &mut Player, input: &PlayerInput| {
                sim.tick(world, &reg);
                let sw = cw_game::SurfaceWater::new(world, &classes, Some(&*field), 1000.0);
                player.tick(input, world, &classes, &sw, &[], DT_S);
                let env = LiveEnv {
                    registry: &reg,
                    classes: &classes,
                    unloaded: UnloadedPolicy::Air,
                    air: &air,
                    hydro: Some(&port),
                    moisture: Some(&*field),
                    injury: data.injury,
                    weather: cw_game::Weather::default(),
                    heat_sources: &[],
                };
                let _ = player.live(input, world, &env, DT_S);
            };
        let idle = PlayerInput::default();
        for _ in 0..60 {
            step(&mut sim, &mut world, &mut player, &idle);
        }
        let total_hu = |h: &cw_sim_hydro::HydroHandle| {
            let s = h.snapshot().expect("snapshot");
            s.depth_hu.iter().map(|&d| i64::from(d)).sum::<i64>()
                + s.soil_w_hu.iter().map(|&w| i64::from(w)).sum::<i64>()
        };
        let before_hu = total_hu(&handle);
        let ledger0 = handle.ledger();
        let reserve0 = player.life().expect("life").needs().water_w;
        assert!(
            before_hu > 100_000,
            "the pond is in the hydro: {before_hu} HU"
        );
        let drink = PlayerInput {
            yaw_rad: std::f32::consts::FRAC_PI_2,
            pitch_rad: -60f32.to_radians(),
            drink: true,
            ..PlayerInput::default()
        };
        for _ in 0..300 {
            step(&mut sim, &mut world, &mut player, &drink);
        }
        for _ in 0..5 {
            step(&mut sim, &mut world, &mut player, &idle);
        }
        let l = player.life().expect("life");
        let drunk_w = l.needs().totals.drunk_w;
        assert!(drunk_w > 0, "the player drank from the hydro");
        let ledger1 = handle.ledger();
        let out_hu = ledger1.exchange_out_hu - ledger0.exchange_out_hu;
        assert_eq!(
            drunk_w,
            out_hu * 255,
            "the player holds what the hydro gave"
        );
        assert!(l.needs().water_w > reserve0, "the reserve rose");
        // The same amount is gone from the cells (nothing else changed them but the hydro's own
        // flows, which the ledger counts).
        let net = |l: &cw_sim_hydro::Ledger| {
            (l.rain_hu
                + l.inflow_hu
                + l.entered_surface_hu
                + l.entered_soil_hu
                + l.added_hu
                + l.exchange_in_hu) as i64
                - (l.evaporated_hu
                    + l.transpired_hu
                    + l.drained_hu
                    + l.boundary_out_hu
                    + l.exchange_out_hu
                    + l.exited_surface_hu
                    + l.exited_soil_hu) as i64
        };
        let after_hu = total_hu(&handle);
        assert_eq!(
            after_hu - before_hu,
            net(&ledger1) - net(&ledger0),
            "the cells changed by the ledger's flows, the player's take among them"
        );
        assert!(handle.stats().ledger_ok, "{:?}", handle.stats().violation);
    }
}
