//! Inventory, dig and place (M6 task B), headless, on synthetic worlds. Materials and tools are
//! chosen by their properties and tags in the data, not by name.
#![allow(clippy::expect_used)] // test helpers, not `#[test]` functions

use cw_core::coords::{ChunkPos, VoxelPos};
use cw_core::glam::DVec3;
use cw_core::ids::MaterialId;
use cw_core::rng::Pcg32;
use cw_data::{MaterialRegistry, Phase, PlayerData, ToolsData};
use cw_game::{
    DigBlock, DigStatus, InteractEnv, Inventory, Mode, PartRole, PlaceBlock, Player, PlayerInput,
    PlayerSave, ToolItem, voxel_dig_time_s,
};
use cw_physics::{MaterialClasses, NoWater};
use cw_sim::SimEvent;
use cw_voxel::{UnloadedPolicy, Voxel, VoxelBounds, VoxelWorld};
use std::path::Path;

const DT_S: f32 = 0.05;
/// Edge of the test world in voxels.
const SIZE: i32 = 64;
/// The floor fills `y < FLOOR_TOP`.
const FLOOR_TOP: i32 = 20;

struct Rig {
    reg: MaterialRegistry,
    tools: ToolsData,
    data: PlayerData,
    world: VoxelWorld,
    player: Player,
}

fn empty_world() -> VoxelWorld {
    let mut world = VoxelWorld::new(VoxelBounds::new(
        VoxelPos::new(0, 0, 0),
        VoxelPos::new(SIZE, SIZE, SIZE),
    ));
    for z in 0..2 {
        for y in 0..2 {
            for x in 0..2 {
                world.mark_loaded_air(ChunkPos::new(x, y, z));
            }
        }
    }
    // Like the streamed world of the app: ground that is not loaded is unknown, not air.
    world.set_edits_need_loaded(true);
    world
}

fn feet_over(x_m: f64, z_m: f64) -> DVec3 {
    DVec3::new(x_m, f64::from(FLOOR_TOP) * 0.1, z_m)
}

impl Rig {
    /// A world with a floor of `floor` and a player standing on it at (x, z) in metres.
    fn new(floor: MaterialId) -> Rig {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let tools = ToolsData::load_bundled(&reg).expect("tools");
        let data = PlayerData::load_bundled().expect("player data");
        let mut world = empty_world();
        world.fill_box(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(SIZE, FLOOR_TOP, SIZE),
            Voxel::from_material(floor),
        );
        let player = Player::new(&data, feet_over(3.25, 3.25), Mode::Survival);
        Rig {
            reg,
            tools,
            data,
            world,
            player,
        }
    }

    /// One tick of the hands with the given buttons, looking straight down. Returns the events.
    fn tick(&mut self, dig: bool, place: bool) -> Vec<SimEvent> {
        self.tick_aimed(dig, place, 0.0, -std::f32::consts::FRAC_PI_2)
    }

    /// Lets the place cooldown run out.
    fn wait(&mut self) {
        for _ in 0..9 {
            self.tick(false, false);
        }
    }

    fn tick_aimed(&mut self, dig: bool, place: bool, yaw: f32, pitch: f32) -> Vec<SimEvent> {
        let input = PlayerInput {
            yaw_rad: yaw,
            pitch_rad: pitch,
            dig,
            place,
            ..PlayerInput::default()
        };
        let env = InteractEnv {
            registry: &self.reg,
            tools: &self.tools,
            unloaded: UnloadedPolicy::Hit,
            displace: None,
        };
        self.player.interact(&input, &mut self.world, env, DT_S)
    }

    /// Digs until an event comes, at most `max_s` seconds. Returns the ticks it took.
    fn dig_until_done(&mut self, max_s: f32) -> Option<u32> {
        let max_ticks = (max_s / DT_S) as u32;
        (1..=max_ticks).find(|_| !self.tick(true, false).is_empty())
    }

    /// Gives the player a tool of the definition `name` with the best head the data allows
    /// (the hardest head material of the role, then the lowest id) and takes it in hand.
    fn give_tool(&mut self, name: &str) -> MaterialId {
        let def = self.tools.tool(name).expect("tool").clone();
        let head = self
            .tools
            .head_candidates(&def, &self.reg)
            .into_iter()
            .max_by(|&a, &b| {
                let h = |id| {
                    self.reg
                        .get(id)
                        .and_then(|m| m.hardness_mohs)
                        .unwrap_or(0.0)
                };
                h(a).total_cmp(&h(b)).then(b.cmp(&a))
            })
            .expect("head material");
        let handle = self
            .reg
            .iter()
            .find(|(_, m)| def.handle.matches(m))
            .map(|(id, _)| id)
            .expect("handle material");
        self.player
            .inventory_mut()
            .add_tool(ToolItem::new(&def, head, handle));
        let index = self.player.inventory().tools().len() - 1;
        while self.player.active_tool() != Some(index) {
            self.player.cycle_tool();
        }
        head
    }
}

fn hardness(reg: &MaterialRegistry, id: MaterialId) -> f32 {
    reg.get(id).and_then(|m| m.hardness_mohs).unwrap_or(0.0)
}

fn solids(reg: &MaterialRegistry) -> Vec<MaterialId> {
    reg.iter()
        .filter(|(_, m)| m.phase == Phase::Solid)
        .map(|(id, _)| id)
        .collect()
}

fn granulars(reg: &MaterialRegistry) -> Vec<MaterialId> {
    reg.iter()
        .filter(|(_, m)| m.phase == Phase::Granular)
        .map(|(id, _)| id)
        .collect()
}

/// The hardest solid (the lowest id among equals).
fn hardest_solid(reg: &MaterialRegistry) -> MaterialId {
    solids(reg)
        .into_iter()
        .max_by(|&a, &b| {
            hardness(reg, a)
                .total_cmp(&hardness(reg, b))
                .then(b.cmp(&a))
        })
        .expect("a solid")
}

/// The softest solid that the hand cannot dig (hardness above the hand's) and a stone head can.
fn rock_between_hand_and_stone(rig: &Rig, head: MaterialId) -> MaterialId {
    let (hand, stone) = (rig.tools.hand.hardness_mohs, hardness(&rig.reg, head));
    solids(&rig.reg)
        .into_iter()
        .filter(|&id| {
            let h = hardness(&rig.reg, id);
            h > hand && h <= stone
        })
        .min_by(|&a, &b| {
            hardness(&rig.reg, a)
                .total_cmp(&hardness(&rig.reg, b))
                .then(a.cmp(&b))
        })
        .expect("a solid between the hand and a stone head")
}

fn count(world: &VoxelWorld, id: MaterialId) -> u64 {
    let mut n = 0;
    for z in 0..SIZE {
        for y in 0..SIZE {
            for x in 0..SIZE {
                if world.get(VoxelPos::new(x, y, z)).material() == id {
                    n += 1;
                }
            }
        }
    }
    n
}

#[test]
fn the_hand_cannot_dig_the_hardest_rock_and_a_stone_tool_can_dig_a_softer_one() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let hard = hardest_solid(&reg);
    // The hand against the hardest solid: blocked for as long as you like.
    let mut rig = Rig::new(hard);
    assert!(hardness(&rig.reg, hard) > rig.tools.hand.hardness_mohs);
    assert_eq!(rig.dig_until_done(600.0), None);
    assert!(matches!(
        rig.player.dig_status(),
        DigStatus::Blocked(DigBlock::TooHard { material, .. }) if material == hard
    ));
    assert_eq!(count(&rig.world, hard), (SIZE * SIZE * FLOOR_TOP) as u64);
    assert_eq!(rig.player.inventory().mass_mg(), 0);
    // A stone pick against the hardest solid it was made of: allowed (equal hardness).
    let head = rig.give_tool("stone_pick");
    let tool_mass_mg = rig.player.inventory().mass_mg();
    assert!(hardness(&rig.reg, head) >= hardness(&rig.reg, hard));
    assert!(
        rig.dig_until_done(600.0).is_some(),
        "equal hardness is enough"
    );
    assert_eq!(
        rig.player.inventory().material_mg(hard),
        rig.reg.voxel_mass_mg(hard)
    );
    // A softer rock that the hand cannot dig, with the same pick.
    let soft = rock_between_hand_and_stone(&rig, head);
    let mut rig2 = Rig::new(soft);
    assert_eq!(
        rig2.dig_until_done(600.0),
        None,
        "the hand is too soft for it"
    );
    rig2.give_tool("stone_pick");
    assert!(rig2.dig_until_done(600.0).is_some());
    assert_eq!(
        rig2.player.inventory().material_mg(soft),
        rig2.reg.voxel_mass_mg(soft)
    );
    assert_eq!(
        rig2.player.inventory().mass_mg(),
        tool_mass_mg + rig2.reg.voxel_mass_mg(soft),
        "the pick keeps its own mass"
    );
}

#[test]
fn dig_time_follows_the_formula() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    // Granular, by hand: mass / rate. (Granular is scooped, whatever the grains' hardness.)
    for soil in granulars(&reg) {
        let mut rig = Rig::new(soil);
        let rate = f64::from(rig.tools.hand.dig_rate_kg_s * rig.tools.game_time_factor);
        let expected_s = reg.voxel_mass_mg(soil) as f64 / 1.0e6 / rate;
        let ticks = rig.dig_until_done(3600.0).expect("digs");
        let dt = f64::from(DT_S);
        assert!(
            f64::from(ticks) * dt >= expected_s - 1e-9
                && f64::from(ticks - 1) * dt < expected_s + 1e-9,
            "{}: {ticks} ticks for {expected_s} s",
            reg.get(soil).map_or("?", |m| m.name.as_str())
        );
    }
    // Solid, with a stone pick: mass / rate x (1 + (h_material / h_tool)^2).
    let head_probe = Rig::new(MaterialId(1)).give_tool("stone_pick");
    let rig0 = Rig::new(MaterialId(1));
    let rock = rock_between_hand_and_stone(&rig0, head_probe);
    let mut rig = Rig::new(rock);
    let head = rig.give_tool("stone_pick");
    let rate = f64::from(
        rig.tools.tool("stone_pick").expect("pick").dig_rate_kg_s * rig.tools.game_time_factor,
    );
    let ratio = f64::from(hardness(&reg, rock)) / f64::from(hardness(&reg, head));
    let expected_s = reg.voxel_mass_mg(rock) as f64 / 1.0e6 / rate * (1.0 + ratio * ratio);
    let tool = rig.player.resolved_tool(&rig.reg, &rig.tools);
    let from_fn = voxel_dig_time_s(&rig.reg, rock, &tool).expect("diggable");
    assert!(
        (from_fn - expected_s).abs() < 1e-9,
        "{from_fn} vs {expected_s}"
    );
    let ticks = rig.dig_until_done(3600.0).expect("digs");
    let dt = f64::from(DT_S);
    assert!(
        f64::from(ticks) * dt >= expected_s - 1e-9 && f64::from(ticks - 1) * dt < expected_s + 1e-9,
        "{ticks} ticks for {expected_s} s"
    );
    // A tool as hard as the material takes (1 + 1) = twice the soft-material time.
    assert!(ratio <= 1.0);
}

#[test]
fn the_progress_is_kept_while_the_target_stays_and_lost_when_the_button_is_released() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let soil = granulars(&reg)[0];
    let mut rig = Rig::new(soil);
    let total = rig.dig_until_done(3600.0).expect("digs");
    assert!(total > 4);
    let mut rig = Rig::new(soil);
    for _ in 0..total - 2 {
        assert!(rig.tick(true, false).is_empty());
    }
    let DigStatus::Digging { progress, .. } = rig.player.dig_status() else {
        panic!("digging");
    };
    assert!(progress > 0.5 && progress < 1.0, "{progress}");
    // Release for one tick: the progress starts again.
    assert!(rig.tick(false, false).is_empty());
    assert_eq!(rig.player.dig_status(), DigStatus::Idle);
    for _ in 0..total - 1 {
        assert!(rig.tick(true, false).is_empty());
    }
    assert!(!rig.tick(true, false).is_empty());
}

#[test]
fn a_shovel_takes_two_by_two_by_one() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let soil = granulars(&reg)[0];
    let mass = reg.voxel_mass_mg(soil);
    for (aim_x_m, aim_z_m) in [(3.21, 3.21), (3.29, 3.29), (3.21, 3.29), (3.29, 3.21)] {
        let mut rig = Rig::new(soil);
        rig.give_tool("wooden_shovel");
        // Stand over the aim point and look straight down.
        rig.player = {
            let mut p = Player::new(&rig.data, feet_over(aim_x_m, aim_z_m), Mode::Survival);
            *p.inventory_mut() = rig.player.inventory().clone();
            p.cycle_tool();
            p
        };
        assert!(rig.player.active_tool().is_some());
        let before = count(&rig.world, soil);
        let events = loop {
            let e = rig.tick(true, false);
            if !e.is_empty() {
                break e;
            }
        };
        assert_eq!(events.len(), 1);
        let removed: Vec<VoxelPos> = (0..SIZE)
            .flat_map(|x| (0..SIZE).map(move |z| (x, z)))
            .map(|(x, z)| VoxelPos::new(x, FLOOR_TOP - 1, z))
            .filter(|&p| rig.world.get(p).is_air())
            .collect();
        assert_eq!(removed.len(), 4, "a 2 x 2 patch of the top layer");
        let (xs, zs): (Vec<i32>, Vec<i32>) = removed.iter().map(|p| (p.0.x, p.0.z)).unzip();
        let span = |v: &[i32]| v.iter().max().expect("max") - v.iter().min().expect("min");
        assert_eq!((span(&xs), span(&zs)), (1, 1));
        // The voxel under the crosshair is one of them, and the layer below is untouched.
        let target = VoxelPos::from_world_m(cw_core::glam::Vec3::new(
            aim_x_m as f32,
            0.0,
            aim_z_m as f32,
        ));
        assert!(
            removed
                .iter()
                .any(|p| p.0.x == target.0.x && p.0.z == target.0.z)
        );
        assert_eq!(count(&rig.world, soil), before - 4);
        assert_eq!(rig.player.inventory().material_mg(soil), 4 * mass);
    }
}

#[test]
fn the_footprint_leaves_out_air_and_the_time_is_the_sum_of_its_voxels() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let soil = granulars(&reg)[0];
    let mut rig = Rig::new(soil);
    rig.give_tool("wooden_shovel");
    // The top layer is air for x >= 33 (a ledge edge). Aim at x = 3.29 m, z = 3.29 m: voxel
    // (32, 32), upper half in both axes, so the footprint reaches over to voxels 33: the two
    // at x = 33 are air and are left out, the two at x = 32 are dug.
    rig.world.fill_box(
        VoxelPos::new(33, FLOOR_TOP - 1, 0),
        VoxelPos::new(SIZE, FLOOR_TOP, SIZE),
        Voxel::AIR,
    );
    rig.player = {
        let mut p = Player::new(&rig.data, feet_over(3.29, 3.29), Mode::Survival);
        *p.inventory_mut() = rig.player.inventory().clone();
        p.cycle_tool();
        p
    };
    let tool = rig.player.resolved_tool(&rig.reg, &rig.tools);
    let per_voxel = voxel_dig_time_s(&rig.reg, soil, &tool).expect("soil");
    let mut ticks = 0;
    loop {
        ticks += 1;
        if !rig.tick(true, false).is_empty() {
            break;
        }
    }
    let dug = rig.player.inventory().material_mg(soil) / reg.voxel_mass_mg(soil);
    assert_eq!(dug, 2, "the air of the footprint is left out");
    for z in [32, 33] {
        assert!(rig.world.get(VoxelPos::new(32, FLOOR_TOP - 1, z)).is_air());
    }
    let expected_s = per_voxel * dug as f64;
    let dt = f64::from(DT_S);
    assert!(
        f64::from(ticks) * dt >= expected_s - 1e-9 && f64::from(ticks - 1) * dt < expected_s + 1e-9,
        "{ticks} ticks for {dug} voxels of {per_voxel} s"
    );
}

#[test]
fn placing_takes_exactly_one_voxel_mass_and_needs_it() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let soil = granulars(&reg)[0];
    let mass = reg.voxel_mass_mg(soil);
    let mut rig = Rig::new(soil);
    // Nothing selected, nothing held.
    assert!(rig.tick(false, true).is_empty());
    assert_eq!(rig.player.last_place(), Some(Err(PlaceBlock::NoSelection)));
    rig.wait();
    rig.player.select_material(Some(soil));
    // Stand beside the spot, look at the floor a metre away (a cell not under the feet).
    let pitch = -(1.65f32.atan2(1.0));
    rig.tick_aimed(false, true, 0.0, pitch);
    assert!(matches!(
        rig.player.last_place(),
        Some(Err(PlaceBlock::NotEnough { have_mg: 0, .. }))
    ));
    rig.wait();
    // One mg short of a voxel is not enough; one voxel and a bit places one and keeps the bit.
    rig.player.inventory_mut().add(soil, mass - 1).expect("add");
    assert!(rig.tick_aimed(false, true, 0.0, pitch).is_empty());
    rig.wait();
    assert!(matches!(
        rig.player.last_place(),
        Some(Err(PlaceBlock::NotEnough { .. }))
    ));
    rig.player.inventory_mut().add(soil, mass + 1).expect("add");
    let before = count(&rig.world, soil);
    let events = rig.tick_aimed(false, true, 0.0, pitch);
    assert!(matches!(events[..], [SimEvent::VoxelsAdded { .. }]));
    assert_eq!(count(&rig.world, soil), before + 1);
    assert_eq!(rig.player.inventory().material_mg(soil), mass);
    // The voxel sits on the floor in front of the player, one layer up.
    let placed = rig.player.last_place().expect("tried").expect("placed");
    assert_eq!(placed.0.y, FLOOR_TOP);
}

#[test]
fn nothing_is_placed_into_the_body() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let soil = granulars(&reg)[0];
    let mut rig = Rig::new(soil);
    rig.player.select_material(Some(soil));
    rig.player
        .inventory_mut()
        .add(soil, 10 * reg.voxel_mass_mg(soil))
        .expect("add");
    // Looking straight down at the feet: the cell above the floor is where the player stands.
    assert!(rig.tick(false, true).is_empty());
    assert_eq!(rig.player.last_place(), Some(Err(PlaceBlock::InsideBody)));
}

#[test]
fn placing_into_liquid_goes_through_the_displacement_and_never_without_it() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let soil = granulars(&reg)[0];
    let liquid = reg
        .iter()
        .find(|(_, m)| m.phase == Phase::Liquid)
        .map(|(id, _)| id)
        .expect("a liquid");
    let mass = reg.voxel_mass_mg(soil);
    let mut rig = Rig::new(soil);
    // A pool two voxels deep at the top of the floor, away from the feet.
    rig.world.fill_box(
        VoxelPos::new(36, FLOOR_TOP - 2, 30),
        VoxelPos::new(40, FLOOR_TOP, 34),
        Voxel::from_material(liquid).with_aux(255),
    );
    rig.player.select_material(Some(soil));
    rig.player.inventory_mut().add(soil, 3 * mass).expect("add");
    rig.player = {
        let mut p = Player::new(&rig.data, feet_over(3.85, 2.4), Mode::Survival);
        p.select_material(Some(soil));
        *p.inventory_mut() = rig.player.inventory().clone();
        p
    };
    let look = PlayerInput {
        yaw_rad: 0.0,
        pitch_rad: -1.12,
        place: true,
        ..PlayerInput::default()
    };
    let idle = PlayerInput::default();
    let calls = std::cell::Cell::new(0);
    let some = |_: &VoxelWorld, _: &[VoxelPos]| {
        calls.set(calls.get() + 1);
        Some(Vec::new())
    };
    let none = |_: &VoxelWorld, _: &[VoxelPos]| None;
    // Without a displacement, and with one that finds no room: nothing is placed or taken.
    for displace in [None, Some(&none as cw_game::DisplaceLiquid<'_>)] {
        rig.player.interact(
            &idle,
            &mut rig.world,
            mk_env(&rig.reg, &rig.tools, None),
            1.0,
        );
        let e = rig.player.interact(
            &look,
            &mut rig.world,
            mk_env(&rig.reg, &rig.tools, displace),
            DT_S,
        );
        assert!(e.is_empty());
        assert_eq!(
            rig.player.last_place(),
            Some(Err(PlaceBlock::NoRoomForLiquid))
        );
        assert_eq!(rig.player.inventory().material_mg(soil), 3 * mass);
    }
    assert_eq!(calls.get(), 0);
    // With a displacement that finds room, the block goes into the liquid's cell.
    rig.player.interact(
        &idle,
        &mut rig.world,
        mk_env(&rig.reg, &rig.tools, None),
        1.0,
    );
    let e = rig.player.interact(
        &look,
        &mut rig.world,
        mk_env(&rig.reg, &rig.tools, Some(&some)),
        DT_S,
    );
    assert!(matches!(e[..], [SimEvent::VoxelsAdded { .. }]));
    let Some(Ok(cell)) = rig.player.last_place() else {
        panic!("not placed: {:?}", rig.player.last_place());
    };
    assert_eq!(rig.world.get(cell).material(), soil);
    assert_eq!(rig.player.inventory().material_mg(soil), 2 * mass);
    assert_eq!(calls.get(), 1, "the displacement is asked once");
}

/// The ledger: over a long random script of digging and placing with random tools and
/// materials, `voxels x voxel mass + inventory` stays constant per material, exactly.
#[test]
fn the_mass_ledger_is_exact_over_random_dig_and_place_scripts() {
    for seed in [1u64, 2, 3] {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let tools = ToolsData::load_bundled(&reg).expect("tools");
        let data = PlayerData::load_bundled().expect("player data");
        let mut rng = Pcg32::from_seed(seed);
        // A random floor of a few materials, solid and granular.
        let mut kinds: Vec<MaterialId> = solids(&reg).into_iter().take(3).collect();
        kinds.extend(granulars(&reg).into_iter().take(3));
        let mut world = empty_world();
        for z in 0..SIZE {
            for y in 0..FLOOR_TOP {
                for x in 0..SIZE {
                    let k = rng.range_i32(0, kinds.len() as i32) as usize;
                    world.set(VoxelPos::new(x, y, z), Voxel::from_material(kinds[k]));
                }
            }
        }
        let before: Vec<u64> = kinds.iter().map(|&k| count(&world, k)).collect();
        let mut player = Player::new(&data, feet_over(3.25, 3.25), Mode::Survival);
        // Tools with their own masses: never dug into, always in the books.
        let mut rig_tools = Rig::new(kinds[0]);
        rig_tools.give_tool("stone_pick");
        rig_tools.give_tool("wooden_shovel");
        for t in rig_tools.player.inventory().tools() {
            player.inventory_mut().add_tool(t.clone());
        }
        let tool_parts_before: Vec<u64> = kinds
            .iter()
            .map(|&k| player.inventory().total_material_mg(k) - player.inventory().material_mg(k))
            .collect();
        // Ticks of 2 s keep the script short (a voxel takes a few ticks); the player holds one
        // aim and buttons for a stretch of ticks, then picks new ones.
        let big_dt_s = 2.0;
        let (mut dug, mut placed) = (0u32, 0u32);
        let mut input = PlayerInput::default();
        let mut stretch = 0;
        for tick in 0..6000u32 {
            if stretch == 0 {
                stretch = rng.range_i32(10, 40);
                // A new spot, view, tool and selection.
                let x = 1.0 + f64::from(rng.next_f32()) * 4.4;
                let z = 1.0 + f64::from(rng.next_f32()) * 4.4;
                let (vx, vz) = ((x / 0.1) as i32, (z / 0.1) as i32);
                let top = (0..SIZE)
                    .rev()
                    .find(|&y| !world.get(VoxelPos::new(vx, y, vz)).is_air())
                    .unwrap_or(0);
                player = {
                    let mut p = Player::new(
                        &data,
                        DVec3::new(x, f64::from(top + 1) * 0.1, z),
                        Mode::Survival,
                    );
                    *p.inventory_mut() = player.inventory().clone();
                    p
                };
                for _ in 0..rng.range_i32(0, 3) {
                    player.cycle_tool();
                }
                let sel = kinds[rng.range_i32(0, kinds.len() as i32) as usize];
                player.select_material(Some(sel));
                input = PlayerInput {
                    yaw_rad: rng.next_f32() * std::f32::consts::TAU,
                    pitch_rad: -0.6 - rng.next_f32() * 0.9,
                    dig: rng.next_f32() < 0.7,
                    place: rng.next_f32() < 0.3,
                    ..PlayerInput::default()
                };
            }
            stretch -= 1;
            let env = InteractEnv {
                registry: &reg,
                tools: &tools,
                unloaded: UnloadedPolicy::Hit,
                displace: None,
            };
            for e in player.interact(&input, &mut world, env, big_dt_s) {
                match e {
                    SimEvent::VoxelsRemoved { .. } => dug += 1,
                    SimEvent::VoxelsAdded { .. } => placed += 1,
                    other => panic!("unexpected event {other:?}"),
                }
            }
            if tick % 500 == 499 {
                for (i, &k) in kinds.iter().enumerate() {
                    let books =
                        count(&world, k) * reg.voxel_mass_mg(k) + player.inventory().material_mg(k);
                    assert_eq!(
                        books,
                        before[i] * reg.voxel_mass_mg(k),
                        "seed {seed} tick {tick}: ledger of material {k:?}"
                    );
                }
            }
        }
        assert!(
            dug > 20 && placed > 5,
            "seed {seed}: {dug} digs, {placed} places"
        );
        for (i, &k) in kinds.iter().enumerate() {
            assert_eq!(
                player.inventory().total_material_mg(k) - player.inventory().material_mg(k),
                tool_parts_before[i],
                "the tools' own masses are untouched"
            );
        }
    }
}

#[test]
fn the_ledger_script_is_deterministic() {
    // The same seed twice: the same dig and place counts and the same final inventory.
    let run = |seed: u64| {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let tools = ToolsData::load_bundled(&reg).expect("tools");
        let data = PlayerData::load_bundled().expect("player data");
        let mut rng = Pcg32::from_seed(seed);
        let kinds: Vec<MaterialId> = granulars(&reg).into_iter().take(2).collect();
        let mut world = empty_world();
        for z in 0..SIZE {
            for y in 0..FLOOR_TOP {
                for x in 0..SIZE {
                    let k = rng.range_i32(0, 2) as usize;
                    world.set(VoxelPos::new(x, y, z), Voxel::from_material(kinds[k]));
                }
            }
        }
        let mut player = Player::new(&data, feet_over(3.25, 3.25), Mode::Survival);
        player.select_material(Some(kinds[0]));
        let mut events = 0u32;
        let mut input = PlayerInput::default();
        for tick in 0..1500 {
            if tick % 20 == 0 {
                input = PlayerInput {
                    yaw_rad: rng.next_f32() * std::f32::consts::TAU,
                    pitch_rad: -0.6 - rng.next_f32() * 0.9,
                    dig: rng.next_f32() < 0.9,
                    place: rng.next_f32() < 0.3,
                    ..PlayerInput::default()
                };
            }
            let env = InteractEnv {
                registry: &reg,
                tools: &tools,
                unloaded: UnloadedPolicy::Hit,
                displace: None,
            };
            events += player.interact(&input, &mut world, env, 2.0).len() as u32;
        }
        (events, player.inventory().clone(), count(&world, kinds[0]))
    };
    let first = run(7);
    assert!(
        first.0 > 10,
        "the script does something: {} events",
        first.0
    );
    assert_eq!(first, run(7));
    assert_ne!(first, run(8));
}

#[test]
fn the_carried_mass_slows_walking_linearly_to_zero_at_twice_the_limit() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let data = PlayerData::load_bundled().expect("player data");
    let rock = solids(&reg)[0];
    let floor_feet = feet_over(1.0, 1.0);
    let walk = |carried_kg: f64| -> (f64, f32) {
        let mut world = empty_world();
        world.fill_box(
            VoxelPos::new(0, 0, 0),
            VoxelPos::new(SIZE, FLOOR_TOP, SIZE),
            Voxel::from_material(rock),
        );
        let mut p = Player::new(&data, floor_feet, Mode::Survival);
        p.inventory_mut()
            .add(rock, (carried_kg * 1.0e6) as u64)
            .expect("add");
        let classes = MaterialClasses::from_registry(&reg);
        let input = PlayerInput {
            forward: 1.0,
            yaw_rad: 0.0,
            ..PlayerInput::default()
        };
        // Up to speed, then a second of walking.
        let mut from_z = floor_feet.z;
        for t in 0..30 {
            if t == 10 {
                from_z = p.body().position_m.z;
            }
            p.tick(&input, &world, &classes, &NoWater, &[], DT_S);
        }
        (p.body().position_m.z - from_z, p.carry_speed_factor())
    };
    let limit = f64::from(data.carry.limit_kg);
    let (free, f0) = walk(0.0);
    assert_eq!(f0, 1.0);
    assert!(free > 1.0, "walks about a second at 1.4 m/s: {free}");
    let (at_limit, f1) = walk(limit);
    assert_eq!(f1, 1.0);
    assert!((at_limit - free).abs() < 1e-6);
    let (half, fh) = walk(1.5 * limit);
    assert!((f64::from(fh) - 0.5).abs() < 1e-6);
    assert!((half / free - 0.5).abs() < 0.01, "{half} vs {free}");
    let (stuck, fz) = walk(2.0 * limit);
    assert_eq!(fz, 0.0);
    assert!(stuck.abs() < 1e-9, "no walking at twice the limit: {stuck}");
}

#[test]
fn the_inventory_is_saved_with_the_player_and_old_files_still_load() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let tools = ToolsData::load_bundled(&reg).expect("tools");
    let data = PlayerData::load_bundled().expect("player data");
    let soil = granulars(&reg)[0];
    let mut rig = Rig::new(soil);
    rig.give_tool("wooden_shovel");
    rig.player.inventory_mut().add(soil, 123_456).expect("add");
    rig.player.select_material(Some(soil));
    let save = rig.player.to_save(10.0, -5.0, &reg);
    assert_eq!(save.version, cw_game::PLAYER_FILE_VERSION);
    let dir = std::env::temp_dir().join(format!("cw_game_inventory_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    save.write(&dir).expect("write");
    let back = PlayerSave::read(&dir).expect("read").expect("present");
    assert_eq!(back, save);
    let mut q = Player::from_save(&data, &back);
    q.restore_inventory(&back, &reg, &tools).expect("restore");
    assert_eq!(q.inventory(), rig.player.inventory());
    assert_eq!(q.selected_material(), Some(soil));
    assert_eq!(q.active_tool(), rig.player.active_tool());
    let _ = std::fs::remove_dir_all(dir);

    // A version 1 file has no inventory: it loads, and the player starts with nothing.
    let v1 = "(version: 1, mode: Survival, position_m: (1.0, 2.0, 3.0), velocity_m_s: (0.0, 0.0, 0.0), yaw_deg: 0.0, pitch_deg: 0.0)";
    let old = PlayerSave::parse(v1, Path::new("player.ron")).expect("a version 1 file loads");
    let mut p = Player::from_save(&data, &old);
    p.restore_inventory(&old, &reg, &tools).expect("restore");
    assert_eq!(p.inventory().mass_mg(), 0);
    assert_eq!(p.selected_material(), None);

    // A material the data no longer has is an error and changes nothing.
    let mut bad = save.clone();
    bad.inventory.materials[0].0 = "no_such_material".to_string();
    let mut r = Player::from_save(&data, &bad);
    r.inventory_mut().add(soil, 7).expect("add");
    assert!(r.restore_inventory(&bad, &reg, &tools).is_err());
    assert_eq!(r.inventory().material_mg(soil), 7);
}

#[test]
fn fly_mode_has_no_hands() {
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let soil = granulars(&reg)[0];
    let mut rig = Rig::new(soil);
    rig.player = Player::new(&rig.data, feet_over(3.25, 3.25), Mode::Fly);
    for _ in 0..2000 {
        assert!(rig.tick(true, true).is_empty());
    }
    assert_eq!(count(&rig.world, soil), (SIZE * SIZE * FLOOR_TOP) as u64);
    assert_eq!(rig.player.dig_status(), DigStatus::Idle);
}

#[test]
fn a_tool_part_keeps_its_role_in_the_save() {
    // PartRole is part of the file format: it round-trips as written.
    let item = ToolItem {
        worn_j: 0.0,
        tool: "x".to_string(),
        parts: vec![cw_game::ToolPart {
            role: PartRole::Handle,
            material: MaterialId(1),
            mass_mg: 5,
        }],
        sculpted: None,
    };
    let mut inv = Inventory::new();
    inv.add_tool(item);
    let reg = MaterialRegistry::load_bundled().expect("materials");
    let save = inv.to_save(&reg);
    assert_eq!(save.tools[0].parts[0].0, PartRole::Handle);
}

fn mk_env<'a>(
    registry: &'a MaterialRegistry,
    tools: &'a ToolsData,
    displace: Option<cw_game::DisplaceLiquid<'a>>,
) -> InteractEnv<'a> {
    InteractEnv {
        registry,
        tools,
        unloaded: UnloadedPolicy::Hit,
        displace,
    }
}
