//! Compiled micro-components placed in the world (R8 Stage 1): each device is a
//! [`BlackBoxNode`] with a pose, a supply setting and a switch, fed either by a generator's
//! regulated bus or by a portable bench battery.
//!
//! **Generator buses.** A generator (a turbine of the industry) offers its network's power
//! through a *tap*: each step the world asks the tap for the power its devices want, the tap
//! delivers at most what the generator makes (the industry books it), and the delivered joules
//! land in the bus buffer of that generator. The devices draw from the buffer only: when it
//! holds less than they want, the bus voltage is lowered by `sqrt(available / wanted)` (the
//! networks are linear, so power scales with the square of the voltage), so the drawn energy
//! never exceeds what the generator delivered. The buffer holds at most [`BUS_BUFFER_S`] of
//! demand; the regulator burns any excess in its dump load (booked).
//!
//! **Circuits.** Devices joined by wires run as one circuit on one supply (`circuit_net`).
//!
//! **Thermal trip.** A device with a `trip_temp_k` is a thermostat: once its hot spot reaches
//! that temperature it is an open switch, and it closes again [`TRIP_HYSTERESIS_K`] below.
//!
//! **Books.** `generator_in + bench_in = device_in + wire_loss + source_loss + dumped +
//! buffered` exactly,
//! and every device's own ledger closes (`electrical in = light + heat to ambient + stored`).

use crate::bench::{BenchSupply, BlackBoxNode, EnergyLedger};
use crate::circuit_net::{Pin, WireNet};
use crate::micro_compile::CompiledBlackBox;
use crate::micro_grid::{MICRO_DIM, MicroGrid};
use crate::micro_mesh::MicroMesh;
use crate::micro_thermal::BlackBoxState;
use cw_core::glam::{DVec3, Quat, Vec3};
use cw_core::ids::MaterialId;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Default world size of a placed device: the 32-cell grid edge drawn 0.32 m long (1 cm per
/// micro-voxel), so a millimetre circuit is clearly visible on the ground. The physics runs at
/// the compiled grid's own cell size.
pub const DEFAULT_DEVICE_SCALE_M: f32 = 0.32;
/// A device within this distance of a running generator is wired to its bus, m.
pub const WIRING_RANGE_M: f64 = 12.0;
/// The bus buffer holds at most this many seconds of its devices' demand.
pub const BUS_BUFFER_S: f64 = 0.5;
/// Longest step of one call, s (a stalled frame does not jump the temperatures).
pub const MAX_DEVICE_STEP_S: f32 = 0.1;
/// A tripped device closes again this far below its trip point, K: the band a thermostat keeps
/// its hot spot in.
pub const TRIP_HYSTERESIS_K: f32 = 30.0;
/// Margin kept below the buffer when the bus voltage is clamped, so rounding never draws a
/// buffer below zero.
const CLAMP_MARGIN: f64 = 1.0e-12;
/// Relative tolerance of the world books.
const LEDGER_TOLERANCE: f64 = 1.0e-9;

/// A power producer the devices can be wired to, as the industry reports it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Generator {
    /// Stable id of the producer.
    pub id: u64,
    /// Where it stands, world metres.
    pub pos_m: DVec3,
    /// Power it makes now, W.
    pub output_w: f64,
    /// Energy its tap has delivered to this world so far, J (cumulative, from the industry's
    /// books).
    pub delivered_j: f64,
}

/// What a tap should ask its generator for until the next step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TapDemand {
    /// The generator.
    pub generator: u64,
    /// Power to ask for, W (0 closes the tap).
    pub demand_w: f64,
}

/// Where a device's energy came from in its last step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Feed {
    /// Switched off, blown or nothing in reach.
    #[default]
    None,
    /// The portable bench battery.
    Bench,
    /// The regulated bus of this generator.
    Generator(u64),
}

/// The world placement of a device.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DevicePose {
    /// Centre of the bottom face of the device's bounding box, world metres.
    pub pos_m: DVec3,
    /// Rotation about +y, radians.
    pub yaw_rad: f32,
    /// World length of the 32-cell grid edge, m.
    pub scale_m: f32,
}

/// One step of a placed device.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DeviceReading {
    /// Where the energy came from.
    pub feed: Feed,
    /// Voltage across the device, V.
    pub terminal_v: f64,
    /// Current from port 0 to port 1, A.
    pub current_a: f64,
    /// Electrical power, W.
    pub power_w: f64,
    /// Of it, visible light, W.
    pub light_w: f64,
    /// Luminous flux, lm (0 the moment the fuse blows).
    pub light_lm: f64,
    /// Hot-spot temperature, K.
    pub hot_k: f64,
    /// Hottest node, K.
    pub max_k: f64,
    /// The fuse is open.
    pub blown: bool,
    /// It blew in this step.
    pub just_blew: bool,
}

/// A compiled component standing in the world.
#[derive(Clone, Debug)]
pub struct PlacedMicroDevice {
    /// Stable id (unique in its world).
    pub id: u32,
    /// Where it stands.
    pub pose: DevicePose,
    /// The source grid (what a save stores).
    pub grid: Arc<MicroGrid>,
    /// The compiled model (shared by devices of the same grid).
    pub compiled: Arc<CompiledBlackBox>,
    /// The baked surface mesh.
    pub mesh: Arc<MicroMesh>,
    /// Supply voltage the device is run at (bus set point or battery EMF), V.
    pub supply_v: f32,
    /// Internal resistance of its supply (battery or the bus adapter), ohm.
    pub source_r_ohm: f32,
    /// Its switch.
    pub powered: bool,
    /// It is flipped open: no current passes it (any device can serve as a switch).
    pub switch_open: bool,
    /// It opens by itself once its hot spot is this hot, K, and closes again
    /// [`TRIP_HYSTERESIS_K`] below (`None`: it never trips).
    pub trip_temp_k: Option<f32>,
    /// Its thermal trip is open: the hot spot reached `trip_temp_k` and has not cooled back
    /// below the band. Like `switch_open` it passes no current; unlike a blown fuse it closes
    /// again by itself. A device without a trip point is never tripped.
    pub tripped: bool,
    /// Its terminals in grid edges from the foot of the device (`None`: no such port).
    pins: [Option<Vec3>; 2],
    node: BlackBoxNode,
    reading: DeviceReading,
}

/// Centroids of the terminals of ports A and B, in grid edges from the middle of the bottom of
/// the occupied box.
fn pins_of(grid: &MicroGrid) -> [Option<Vec3>; 2] {
    let Some((lo, hi)) = grid.occupied_bounds() else {
        return [None; 2];
    };
    let (lo, hi) = (
        Vec3::from_array(lo.map(f32::from)),
        Vec3::from_array(hi.map(f32::from)),
    );
    let foot = (0.5 * (lo + hi)).with_y(lo.y);
    Pin::BOTH.map(|pin| {
        let cells = &grid.ports().get(pin.index())?.cells;
        let sum = cells.iter().fold(Vec3::ZERO, |s, c| {
            s + Vec3::new(f32::from(c.0), f32::from(c.1), f32::from(c.2)) + 0.5
        });
        (!cells.is_empty()).then(|| (sum / cells.len() as f32 - foot) / MICRO_DIM as f32)
    })
}

impl PlacedMicroDevice {
    /// World position of a terminal: the middle of its voxels (`None`: the port has none).
    pub fn pin_position_m(&self, pin: Pin) -> Option<DVec3> {
        let local = self.pins[pin.index()]? * self.pose.scale_m;
        let turned = Quat::from_rotation_y(self.pose.yaw_rad) * local;
        Some(self.pose.pos_m + turned.as_dvec3())
    }

    /// Node temperatures and the fuse.
    pub fn state(&self) -> &BlackBoxState {
        self.node.state()
    }

    /// The device's own energy books.
    pub fn ledger(&self) -> &EnergyLedger {
        self.node.ledger()
    }

    /// The last step.
    pub fn reading(&self) -> &DeviceReading {
        &self.reading
    }

    /// Hottest temperature (K) and surface emissivity of every material of the device, in
    /// material order: what the renderer glows its faces with.
    pub fn material_temperatures(&self) -> Vec<(MaterialId, f64, f64)> {
        let mut out: Vec<(MaterialId, f64, f64)> = Vec::new();
        let temps = &self.node.state().node_temp_k;
        for (node, t) in self.compiled.nodes.iter().zip(temps) {
            match out.iter_mut().find(|(m, _, _)| *m == node.material) {
                Some(e) if *t > e.1 => {
                    e.1 = *t;
                    e.2 = node.emissivity;
                }
                Some(_) => {}
                None => out.push((node.material, *t, node.emissivity)),
            }
        }
        out.sort_by_key(|e| e.0);
        out
    }

    /// Power the device would take from a supply at its set point now, W (the source loss
    /// included; 0 when off, blown or tripped).
    fn nominal_power_w(&self) -> f64 {
        let y = self.conductance_s();
        let r = f64::from(self.source_r_ohm).max(0.0);
        let v = f64::from(self.supply_v);
        if !self.powered || y <= 0.0 {
            return 0.0;
        }
        v * v * y / (1.0 + r * y)
    }

    /// Conductance from port A to port B now, S: 0 once blown, while its switch is open or
    /// while it is tripped.
    pub(crate) fn conductance_s(&self) -> f64 {
        if self.node.state().blown || self.switch_open || self.tripped {
            0.0
        } else {
            self.compiled.conductance_s(0, 0).max(0.0)
        }
    }

    /// Steps the device with its supply at `emf_v` behind its source resistance; returns the
    /// energy taken from the supply and the share lost in the source resistance, J.
    fn run(&mut self, feed: Feed, emf_v: f64, dt_s: f32) -> (f64, f64) {
        let r = f64::from(self.source_r_ohm).max(0.0);
        let v = emf_v / (1.0 + r * self.conductance_s());
        let device_j = self.advance(feed, v, dt_s);
        let current = self.reading.current_a;
        let loss_j = current * current * r * f64::from(dt_s.max(0.0));
        (device_j + loss_j, loss_j)
    }

    /// Steps the device with `v` across it (port A against port B; an open switch or a tripped
    /// device takes no current from it); returns the electrical energy it took, J.
    pub(crate) fn advance(&mut self, feed: Feed, v: f64, dt_s: f32) -> f64 {
        let on_parts_v = if self.switch_open || self.tripped {
            0.0
        } else {
            v
        };
        let e = self.node.step(&[on_parts_v, 0.0], dt_s);
        self.reading = DeviceReading {
            feed,
            terminal_v: if e.blown { 0.0 } else { v.abs() },
            current_a: e.port_currents_a.first().copied().unwrap_or(0.0),
            power_w: e.electrical_power_w,
            light_w: e.light_power_w,
            light_lm: if e.blown { 0.0 } else { e.luminous_flux_lm },
            hot_k: e.hot_spot_temp_k,
            max_k: e.max_temp_k,
            blown: e.blown,
            just_blew: e.just_blew,
        };
        // The trip follows the step it tripped in, which ran with the old currents like the step
        // a fuse blows in: the hot spot it ended at decides the next one. Only a device with a
        // trip point can be tripped, and a blown one is open for good without it.
        self.tripped = match self.trip_temp_k {
            Some(trip_k) if !e.blown => {
                let hot_k = e.hot_spot_temp_k;
                if self.tripped {
                    hot_k > f64::from(trip_k - TRIP_HYSTERESIS_K)
                } else {
                    hot_k >= f64::from(trip_k)
                }
            }
            _ => false,
        };
        e.electrical_power_w * f64::from(dt_s.max(0.0))
    }
}

/// The energy books of all placed devices and their supplies since the world was made, J.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WorldLedger {
    /// Delivered by the generators' taps into the bus buffers.
    pub generator_in_j: f64,
    /// Drawn from the bench battery.
    pub bench_in_j: f64,
    /// Taken by the devices (their electrical input).
    pub device_in_j: f64,
    /// Joule heat of the wires.
    pub wire_loss_j: f64,
    /// Lost in the supplies' internal resistance.
    pub source_loss_j: f64,
    /// Burnt in the bus regulators' dump loads.
    pub dumped_j: f64,
    /// Held in the bus buffers now.
    pub buffered_j: f64,
}

impl WorldLedger {
    /// `in - out`: zero up to rounding.
    pub fn residual_j(&self) -> f64 {
        self.generator_in_j + self.bench_in_j
            - self.device_in_j
            - self.wire_loss_j
            - self.source_loss_j
            - self.dumped_j
            - self.buffered_j
    }

    /// Whether the books close.
    pub fn balanced(&self) -> bool {
        let scale = (self.generator_in_j + self.bench_in_j).abs().max(1.0);
        self.residual_j().abs() <= LEDGER_TOLERANCE * scale
    }
}

/// The bus of one generator.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Bus {
    buffer_j: f64,
    /// The generator's cumulative `delivered_j` when last seen (`None`: not seen yet).
    seen_j: Option<f64>,
    demand_w: f64,
}

/// Every placed device of a world and the supplies they run on.
#[derive(Clone, Debug)]
pub struct MicroDeviceWorld {
    devices: Vec<PlacedMicroDevice>,
    next_id: u32,
    /// The portable bench battery is switched on (it feeds powered devices out of reach of a
    /// generator).
    pub bench_on: bool,
    buses: BTreeMap<u64, Bus>,
    ledger: WorldLedger,
    ambient_k: f32,
    pub(crate) net: WireNet,
}

impl MicroDeviceWorld {
    /// No devices, the bench battery off, surroundings at `ambient_k`.
    pub fn new(ambient_k: f32) -> Self {
        Self {
            devices: Vec::new(),
            next_id: 1,
            bench_on: false,
            buses: BTreeMap::new(),
            ledger: WorldLedger::default(),
            ambient_k,
            net: WireNet::default(),
        }
    }

    /// Ambient temperature the devices cool towards, K.
    pub fn ambient_k(&self) -> f32 {
        self.ambient_k
    }

    /// The devices in id order.
    pub fn devices(&self) -> &[PlacedMicroDevice] {
        &self.devices
    }

    pub(crate) fn devices_mut(&mut self) -> &mut [PlacedMicroDevice] {
        &mut self.devices
    }

    /// A device by id.
    pub fn device(&self, id: u32) -> Option<&PlacedMicroDevice> {
        self.devices.iter().find(|d| d.id == id)
    }

    /// A device by id, to change its supply or switch.
    pub fn device_mut(&mut self, id: u32) -> Option<&mut PlacedMicroDevice> {
        self.devices.iter_mut().find(|d| d.id == id)
    }

    /// Sets the supply voltage of every device, V.
    pub fn set_supply_all(&mut self, supply_v: f32) {
        for d in &mut self.devices {
            d.supply_v = supply_v.max(0.0);
        }
    }

    /// The id the next placed device gets.
    pub fn next_id(&self) -> u32 {
        self.next_id
    }

    /// The world books.
    pub fn ledger(&self) -> &WorldLedger {
        &self.ledger
    }

    /// Places a cold, switched-on device; returns its id.
    pub fn place(
        &mut self,
        grid: Arc<MicroGrid>,
        compiled: Arc<CompiledBlackBox>,
        mesh: Arc<MicroMesh>,
        pose: DevicePose,
        supply: BenchSupply,
    ) -> u32 {
        let id = self.next_id;
        self.insert(id, grid, compiled, mesh, pose, supply, true);
        id
    }

    /// Inserts a device with a given id (loading a save); keeps the ids ordered and unique.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn insert(
        &mut self,
        id: u32,
        grid: Arc<MicroGrid>,
        compiled: Arc<CompiledBlackBox>,
        mesh: Arc<MicroMesh>,
        pose: DevicePose,
        supply: BenchSupply,
        powered: bool,
    ) -> &mut PlacedMicroDevice {
        self.devices.retain(|d| d.id != id);
        self.next_id = self.next_id.max(id.saturating_add(1));
        let node = BlackBoxNode::new(Arc::clone(&compiled), self.ambient_k);
        let device = PlacedMicroDevice {
            id,
            pose,
            pins: pins_of(&grid),
            switch_open: false,
            trip_temp_k: None,
            tripped: false,
            grid,
            compiled,
            mesh,
            supply_v: supply.emf_v as f32,
            source_r_ohm: supply.source_resistance_ohm as f32,
            powered,
            node,
            reading: DeviceReading::default(),
        };
        let at = self.devices.partition_point(|d| d.id < id);
        self.devices.insert(at, device);
        &mut self.devices[at]
    }

    /// Swaps the component of device `id` for a newly compiled one at `pose`; its supply, switch
    /// and trip point and its wires stay, it starts cold with a closed fuse, a closed trip and
    /// fresh books. Returns whether the device exists.
    pub fn replace(
        &mut self,
        id: u32,
        part: (Arc<MicroGrid>, Arc<CompiledBlackBox>, Arc<MicroMesh>),
        pose: DevicePose,
    ) -> bool {
        let ambient_k = self.ambient_k;
        let Some(d) = self.device_mut(id) else {
            return false;
        };
        (d.grid, d.compiled, d.mesh) = part;
        d.pins = pins_of(&d.grid);
        d.pose = pose;
        d.node = BlackBoxNode::new(Arc::clone(&d.compiled), ambient_k);
        // Cold again, so the trip is closed at once rather than one step later.
        d.tripped = false;
        d.reading = DeviceReading::default();
        true
    }

    /// Restores a device's thermal state and fuse (a save of the same compiled model).
    pub(crate) fn restore_state(device: &mut PlacedMicroDevice, state: BlackBoxState) {
        device.node.set_state(state);
    }

    /// Sets the id counter (a save remembers it, so removed ids are not reused).
    pub(crate) fn set_next_id(&mut self, next_id: u32) {
        self.next_id = self.next_id.max(next_id);
    }

    /// Removes a device and its wires; returns whether it existed.
    pub fn remove(&mut self, id: u32) -> bool {
        let before = self.devices.len();
        self.net.detach(id);
        self.devices.retain(|d| d.id != id);
        self.devices.len() != before
    }

    /// Removes every device and wire (the books and the bus buffers stay).
    pub fn clear(&mut self) {
        self.devices.clear();
        self.net.clear();
    }

    /// Switches every device on or off.
    pub fn set_powered_all(&mut self, on: bool) {
        for d in &mut self.devices {
            d.powered = on;
        }
    }

    /// Whether any device is switched on.
    pub fn any_powered(&self) -> bool {
        self.devices.iter().any(|d| d.powered)
    }

    /// Cools every device and wire to ambient and closes its fuse and its thermal trip.
    pub fn reset_all(&mut self) {
        for d in &mut self.devices {
            d.node.reset();
            d.tripped = false;
            d.reading = DeviceReading::default();
        }
        self.net.cool(self.ambient_k);
    }

    /// The generator a device at `pos_m` is wired to: the nearest within [`WIRING_RANGE_M`]
    /// that runs or still has energy in its bus (ties by id).
    pub(crate) fn wired_generator(&self, pos_m: DVec3, generators: &[Generator]) -> Option<u64> {
        generators
            .iter()
            .filter(|g| {
                let buffered = self.buses.get(&g.id).is_some_and(|b| b.buffer_j > 0.0);
                (g.output_w > 0.0 || buffered) && g.pos_m.distance(pos_m) <= WIRING_RANGE_M
            })
            .min_by(|a, b| {
                let (da, db) = (a.pos_m.distance(pos_m), b.pos_m.distance(pos_m));
                da.total_cmp(&db).then(a.id.cmp(&b.id))
            })
            .map(|g| g.id)
    }

    /// Advances every device by `dt_s` (at most [`MAX_DEVICE_STEP_S`]): takes in what the
    /// generators' taps delivered, runs the devices on their buses or the bench battery, and
    /// returns what each tap should ask for next (every known generator, in id order).
    pub fn step(&mut self, generators: &[Generator], dt_s: f32) -> Vec<TapDemand> {
        let dt_s = dt_s.clamp(0.0, MAX_DEVICE_STEP_S);
        let dt = f64::from(dt_s);
        // What the taps delivered since the last step.
        for g in generators {
            let bus = self.buses.entry(g.id).or_default();
            if let Some(seen) = bus.seen_j {
                let delivered = (g.delivered_j - seen).max(0.0);
                bus.buffer_j += delivered;
                self.ledger.generator_in_j += delivered;
            }
            bus.seen_j = Some(g.delivered_j);
        }
        let circuits = self.circuits(generators);
        let wired: BTreeSet<usize> = circuits.iter().flat_map(|c| &c.devices).copied().collect();
        // Who feeds whom (a device in a circuit is not fed on its own).
        let feeds: Vec<Feed> = self
            .devices
            .iter()
            .enumerate()
            .map(|(i, d)| {
                if wired.contains(&i) || d.nominal_power_w() <= 0.0 {
                    Feed::None
                } else if let Some(g) = self.wired_generator(d.pose.pos_m, generators) {
                    Feed::Generator(g)
                } else if self.bench_on {
                    Feed::Bench
                } else {
                    Feed::None
                }
            })
            .collect();
        // Clamp each bus to its buffer.
        let mut wanted_w: BTreeMap<u64, f64> = BTreeMap::new();
        for (d, f) in self.devices.iter().zip(&feeds) {
            if let Feed::Generator(g) = f {
                *wanted_w.entry(*g).or_default() += d.nominal_power_w();
            }
        }
        for c in &circuits {
            if let Feed::Generator(g) = c.feed {
                *wanted_w.entry(g).or_default() += c.nominal_power_w();
            }
        }
        let scale: BTreeMap<u64, f64> = wanted_w
            .iter()
            .map(|(g, w)| {
                let buffer = self.buses.get(g).map_or(0.0, |b| b.buffer_j);
                let need = w * dt;
                let s = if need > 0.0 {
                    (buffer / need).min(1.0) * (1.0 - CLAMP_MARGIN)
                } else {
                    0.0
                };
                (*g, s)
            })
            .collect();
        // Run the devices.
        for (i, (d, f)) in self.devices.iter_mut().zip(&feeds).enumerate() {
            if wired.contains(&i) {
                continue;
            }
            let emf = match f {
                Feed::None => 0.0,
                Feed::Bench => f64::from(d.supply_v),
                Feed::Generator(g) => {
                    f64::from(d.supply_v) * scale.get(g).copied().unwrap_or(0.0).sqrt()
                }
            };
            let (drawn_j, loss_j) = d.run(*f, emf, dt_s);
            self.ledger.device_in_j += drawn_j - loss_j;
            self.ledger.source_loss_j += loss_j;
            match f {
                Feed::None => {}
                Feed::Bench => self.ledger.bench_in_j += drawn_j,
                Feed::Generator(g) => {
                    if let Some(bus) = self.buses.get_mut(g) {
                        bus.buffer_j -= drawn_j;
                    }
                }
            }
        }
        for c in &circuits {
            let throttle = match c.feed {
                Feed::Generator(g) => scale.get(&g).copied().unwrap_or(0.0).sqrt(),
                Feed::None | Feed::Bench => 1.0,
            };
            let e = self.run_circuit(c, throttle, dt_s);
            self.ledger.device_in_j += e.devices_j;
            self.ledger.wire_loss_j += e.wires_j;
            self.ledger.source_loss_j += e.source_j;
            let drawn_j = e.devices_j + e.wires_j + e.source_j;
            match c.feed {
                Feed::None => {}
                Feed::Bench => self.ledger.bench_in_j += drawn_j,
                Feed::Generator(g) => {
                    if let Some(bus) = self.buses.get_mut(&g) {
                        bus.buffer_j -= drawn_j;
                    }
                }
            }
        }
        // Next demand: the devices' power plus a refill of the buffer; the excess is dumped.
        for (id, bus) in &mut self.buses {
            let w = wanted_w.get(id).copied().unwrap_or(0.0);
            let target_j = w * BUS_BUFFER_S;
            if bus.buffer_j > 2.0 * target_j {
                let excess = bus.buffer_j - 2.0 * target_j;
                bus.buffer_j -= excess;
                self.ledger.dumped_j += excess;
            }
            bus.demand_w = w + (target_j - bus.buffer_j).max(0.0) / BUS_BUFFER_S;
        }
        self.ledger.buffered_j = self.buses.values().map(|b| b.buffer_j).sum();
        self.buses
            .iter()
            .map(|(id, b)| TapDemand {
                generator: *id,
                demand_w: b.demand_w,
            })
            .collect()
    }

    /// The world books and every device's books close.
    pub fn invariants(&self) -> Result<(), String> {
        if !self.ledger.balanced() {
            return Err(format!(
                "world energy ledger off by {:e} J ({:?})",
                self.ledger.residual_j(),
                self.ledger
            ));
        }
        if let Some(b) = self.buses.values().find(|b| b.buffer_j < 0.0) {
            return Err(format!("a bus buffer went negative: {} J", b.buffer_j));
        }
        for d in &self.devices {
            if !d.ledger().balanced() {
                return Err(format!(
                    "device {} energy ledger off by {:e} J",
                    d.id,
                    d.ledger().residual_j()
                ));
            }
        }
        Ok(())
    }
}
