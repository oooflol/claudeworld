//! Copper wires between the terminals of placed devices, and the circuits they make (R9 Stage 3).
//!
//! **Poles.** A circuit is a set of devices joined by wires. It has one supply, that of its first
//! switched-on device. Port A is the plus side of a device and port B its minus side, exactly as
//! for a device without wires: pins joined by wires form a *net*, a net of A pins only hangs on
//! the supply's plus pole and a net of B pins only on its minus pole (each through one lead, to
//! its first pin). So `B-A` wires put devices in series and `A-A` with `B-B` in parallel. A closed
//! ring has no such ends: there the supply sits in the lead of port A of one device of the ring.
//!
//! **Solution.** Nodal analysis with the poles at 1 V and 0 V: every pin is a node, every wire and
//! every conducting device a conductance. That gives the conductance `G` of the whole circuit;
//! the supply `E` with internal resistance `r` then puts `E / (1 + r G)` across it, and every
//! voltage scales with that.

use crate::blueprints::best_conductor;
use crate::error::BlueprintError;
use crate::micro_solve::solve_dense;
use crate::micro_thermal::{NATURAL_CONVECTION_W_M2K, STEFAN_BOLTZMANN_W_M2K4};
use crate::world_devices::{Feed, Generator, MicroDeviceWorld, PlacedMicroDevice};
use cw_core::ids::MaterialId;
use cw_data::MaterialRegistry;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

/// Conducting cross-section of a wire, m^2 (2 mm^2, between the common 1.5 and 2.5 mm^2).
pub const WIRE_CROSS_SECTION_M2: f64 = 2.0e-6;
/// Length of a wire over the distance it spans (it sags).
pub const WIRE_SLACK: f64 = 1.05;
/// Longest distance a wire spans, m.
pub const MAX_WIRE_SPAN_M: f64 = 12.0;
/// Shares of the supply voltage below this are rounding errors of the solution, not voltages.
const VOLTAGE_NOISE: f64 = 1.0e-13;

/// Id of a placed device.
pub type MicroDeviceId = u32;

/// Id of a wire (unique in its world).
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct WireId(pub u32);

/// One of the two terminals of a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Pin {
    /// Port 0, the plus side.
    A,
    /// Port 1, the minus side.
    B,
}

impl Pin {
    /// Both pins.
    pub const BOTH: [Self; 2] = [Self::A, Self::B];

    /// Index of its port.
    pub fn index(self) -> usize {
        match self {
            Self::A => 0,
            Self::B => 1,
        }
    }

    /// The pin at the other end of the device.
    pub fn other(self) -> Self {
        match self {
            Self::A => Self::B,
            Self::B => Self::A,
        }
    }
}

/// A pin of a placed device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PinRef {
    /// The device.
    pub device: MicroDeviceId,
    /// Its terminal.
    pub pin: Pin,
}

/// A wire between two pins.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CopperWire {
    /// Stable id.
    pub id: WireId,
    /// One end.
    pub from: PinRef,
    /// The other end.
    pub to: PinRef,
    /// Length of the wire, m (it keeps it when a device is sculpted and its pins move).
    pub length_m: f32,
    /// `rho L / A`, ohm.
    pub resistance_ohm: f32,
}

/// What a wire did in the last step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WireReading {
    /// Current from `from` to `to`, A.
    pub current_a: f64,
    /// Joule heat, W.
    pub loss_w: f64,
    /// Temperature, K. Wires do not melt: it stops at the melting point.
    pub temp_k: f64,
}

/// The metal wires are drawn from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WireStock {
    /// The solid metal that conducts best.
    pub material: MaterialId,
    /// Resistivity, ohm m.
    pub resistivity_ohm_m: f64,
    /// Density, kg/m^3.
    pub density_kg_m3: f64,
    /// Specific heat, J/(kg K).
    pub specific_heat_j_kgk: f64,
    /// Emissivity of its surface.
    pub emissivity: f64,
    /// Melting point, K.
    pub melt_temp_k: f64,
}

impl WireStock {
    /// The best conductor of `registry`.
    pub fn from_registry(registry: &MaterialRegistry) -> Result<Self, BlueprintError> {
        let missing = BlueprintError::MissingMaterial("a conductor for wires");
        let material = best_conductor(registry)?;
        let m = registry.get(material).ok_or(missing.clone())?;
        let e = m.electrical.ok_or(missing)?;
        Ok(Self {
            material,
            resistivity_ohm_m: f64::from(e.resistivity_ohm_m),
            density_kg_m3: f64::from(m.density_kg_m3),
            specific_heat_j_kgk: f64::from(m.thermal.specific_heat_j_kgk),
            emissivity: f64::from(m.thermal.emissivity),
            melt_temp_k: f64::from(e.melt_temp_k),
        })
    }

    /// Resistance of a wire of `length_m`, ohm.
    pub fn resistance_ohm(&self, length_m: f32) -> f32 {
        (self.resistivity_ohm_m * f64::from(length_m) / WIRE_CROSS_SECTION_M2) as f32
    }

    /// Mass of a wire of `length_m`, mg.
    pub fn mass_mg(&self, length_m: f32) -> u64 {
        let kg = self.density_kg_m3 * f64::from(length_m) * WIRE_CROSS_SECTION_M2;
        (kg * 1.0e6).round().max(0.0) as u64
    }

    /// Temperature after `dt_s` of a wire at `temp_k` that takes `heat_w_m` per metre and loses
    /// heat by convection and radiation (one implicit step, linearised like the devices').
    fn warmed_k(&self, temp_k: f64, heat_w_m: f64, ambient_k: f64, dt_s: f64) -> f64 {
        let capacity = self.density_kg_m3 * self.specific_heat_j_kgk * WIRE_CROSS_SECTION_M2;
        let around = 2.0 * (std::f64::consts::PI * WIRE_CROSS_SECTION_M2).sqrt();
        let rad = self.emissivity * STEFAN_BOLTZMANN_W_M2K4;
        let loss = NATURAL_CONVECTION_W_M2K * (temp_k - ambient_k)
            + rad * (temp_k.powi(4) - ambient_k.powi(4));
        let slope = NATURAL_CONVECTION_W_M2K + 4.0 * rad * temp_k.powi(3);
        let rise = dt_s * (heat_w_m - around * loss) / (capacity + dt_s * around * slope);
        (temp_k + rise).clamp(ambient_k.min(self.melt_temp_k), self.melt_temp_k)
    }
}

/// Why two pins cannot be joined.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum WireError {
    /// Both ends are on one device.
    #[error("a wire goes from one device to another")]
    SameDevice,
    /// The device does not exist or has no such terminal.
    #[error("device {0} has no terminal {1:?}")]
    NoPin(MicroDeviceId, Pin),
    /// A wire already joins them.
    #[error("these terminals are already wired")]
    AlreadyWired,
    /// Farther apart than [`MAX_WIRE_SPAN_M`].
    #[error("too far: {0:.1} m, a wire spans {MAX_WIRE_SPAN_M} m at most")]
    TooFar(f64),
}

/// The wires of a world.
#[derive(Clone, Debug, Default)]
pub(crate) struct WireNet {
    wires: Vec<CopperWire>,
    /// Current, heat and temperature, in step with `wires`.
    readings: Vec<WireReading>,
    next_id: u32,
    /// What the wires are made of (`None` until there is one).
    stock: Option<WireStock>,
}

impl WireNet {
    pub(crate) fn insert(&mut self, wire: CopperWire, stock: &WireStock, ambient_k: f32) {
        let at = self.wires.partition_point(|w| w.id < wire.id);
        self.next_id = self.next_id.max(wire.id.0.saturating_add(1));
        self.wires.insert(at, wire);
        let cold = WireReading {
            current_a: 0.0,
            loss_w: 0.0,
            temp_k: f64::from(ambient_k),
        };
        self.readings.insert(at, cold);
        self.stock = Some(*stock);
    }

    pub(crate) fn next_id(&self) -> u32 {
        self.next_id
    }

    pub(crate) fn set_next_id(&mut self, next_id: u32) {
        self.next_id = self.next_id.max(next_id);
    }

    pub(crate) fn clear(&mut self) {
        self.wires.clear();
        self.readings.clear();
    }

    pub(crate) fn cool(&mut self, ambient_k: f32) {
        for r in &mut self.readings {
            *r = WireReading {
                current_a: 0.0,
                loss_w: 0.0,
                temp_k: f64::from(ambient_k),
            };
        }
    }

    /// Takes off the wires of `device`.
    pub(crate) fn detach(&mut self, device: MicroDeviceId) -> Vec<CopperWire> {
        let on = |w: &CopperWire| w.from.device == device || w.to.device == device;
        let mut keep = self.wires.iter().map(|w| !on(w));
        self.readings.retain(|_| keep.next().unwrap_or(false));
        let (off, left) = self.wires.iter().partition(|w| on(w));
        self.wires = left;
        off
    }
}

/// One wired circuit in one step.
#[derive(Clone, Debug)]
pub(crate) struct Circuit {
    /// Its devices and wires, as indices into the world's lists.
    pub(crate) devices: Vec<usize>,
    wires: Vec<usize>,
    /// What feeds it.
    pub(crate) feed: Feed,
    /// Set point and internal resistance of the supply.
    emf_v: f64,
    source_r_ohm: f64,
    /// Voltage of every device (A against B) and wire with 1 V across the circuit.
    device_share: Vec<f64>,
    wire_share: Vec<f64>,
    /// Conductance between the poles, S.
    conductance_s: f64,
}

impl Circuit {
    /// Power it takes from the supply at its set point, W (the source loss included).
    pub(crate) fn nominal_power_w(&self) -> f64 {
        let g = self.conductance_s;
        self.emf_v * self.emf_v * g / (1.0 + self.source_r_ohm * g)
    }
}

/// Energy a circuit turned over in one step, J.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CircuitEnergy {
    pub(crate) devices_j: f64,
    pub(crate) wires_j: f64,
    pub(crate) source_j: f64,
}

/// Smallest member of the set of `i`, with the paths halved on the way.
fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

fn join(parent: &mut [usize], a: usize, b: usize) {
    let (a, b) = (root(parent, a), root(parent, b));
    parent[a.max(b)] = a.min(b);
}

/// Voltages of `n` nodes joined by `links` (node, node, conductance) with the nodes `plus` held
/// at 1 V and `minus` at 0 V. Nodes no pole reaches stay at 0 V.
fn unit_voltages(
    n: usize,
    links: &[(usize, usize, f64)],
    plus: &[usize],
    minus: &[usize],
) -> Vec<f64> {
    // All poles count as one body: what hangs together with it has a definite voltage.
    let mut parent: Vec<usize> = (0..n).collect();
    let mut volts = vec![0.0; n];
    let mut fixed = vec![false; n];
    for &p in minus.iter().chain(plus) {
        fixed[p] = true;
        join(&mut parent, minus[0], p);
    }
    for &p in plus {
        volts[p] = 1.0;
    }
    for &(a, b, g) in links {
        if g > 0.0 {
            join(&mut parent, a, b);
        }
    }
    let live = root(&mut parent, minus[0]);
    let mut row = vec![None; n];
    let mut m = 0;
    for i in 0..n {
        if !fixed[i] && root(&mut parent, i) == live {
            row[i] = Some(m);
            m += 1;
        }
    }
    let mut a = vec![0.0; m * m];
    let mut b = vec![0.0; m];
    for &(i, j, g) in links.iter().filter(|l| l.2 > 0.0) {
        for (i, j) in [(i, j), (j, i)] {
            let Some(r) = row[i] else { continue };
            a[r * m + r] += g;
            match row[j] {
                Some(c) => a[r * m + c] -= g,
                None => b[r] += g * volts[j],
            }
        }
    }
    solve_dense(&mut a, &mut b);
    for (v, r) in volts.iter_mut().zip(row) {
        if let Some(r) = r {
            *v = b[r];
        }
    }
    volts
}

/// The leads of a circuit's supply: the pins on its poles, and the pin whose wires hang on the
/// minus pole instead of on the pin (the supply sits in that lead of a ring).
struct Leads {
    plus: Vec<usize>,
    minus: Vec<usize>,
    cut: Option<usize>,
}

/// Finds the leads of a circuit of `count` devices, where pin `p` of device `d` is node
/// `2 d + p`; `net` is the net of every node, and the device `supply` gives the supply.
fn leads(count: usize, net: &[usize], supply: usize) -> Leads {
    let mut has: BTreeMap<usize, [bool; 2]> = BTreeMap::new();
    for (node, k) in net.iter().enumerate() {
        has.entry(*k).or_default()[node % 2] = true;
    }
    // The supply's own pin where it is in the net, else the first.
    let pins = |side: usize| -> Vec<usize> {
        has.iter()
            .filter(|(_, h)| h[side] && !h[1 - side])
            .filter_map(|(k, _)| {
                let own = 2 * supply + side;
                let first = (0..net.len()).find(|n| net[*n] == *k);
                if net[own] == *k { Some(own) } else { first }
            })
            .collect()
    };
    let (mut plus, minus) = (pins(0), pins(1));
    if !plus.is_empty() && !minus.is_empty() {
        return Leads {
            plus,
            minus,
            cut: None,
        };
    }
    // Every net is fed by some port B or feeds some port A: there is a ring to follow.
    let in_ring = |d: usize| {
        let mut seen = BTreeSet::new();
        let mut todo = vec![net[2 * d + 1]];
        while let Some(k) = todo.pop() {
            if seen.insert(k) {
                todo.extend(
                    (0..count)
                        .filter(|e| net[2 * e] == k)
                        .map(|e| net[2 * e + 1]),
                );
            }
        }
        seen.contains(&net[2 * d])
    };
    let at = std::iter::once(supply)
        .chain(0..count)
        .find(|d| in_ring(*d))
        .unwrap_or(supply);
    plus.push(2 * at);
    Leads {
        plus,
        minus,
        cut: Some(2 * at),
    }
}

impl MicroDeviceWorld {
    /// The wires in id order.
    pub fn wires(&self) -> &[CopperWire] {
        &self.net.wires
    }

    /// Current, heat and temperature of every wire, in the order of [`MicroDeviceWorld::wires`].
    pub fn wire_readings(&self) -> &[WireReading] {
        &self.net.readings
    }

    /// The wires on device `id`.
    pub fn wires_on(&self, id: MicroDeviceId) -> impl Iterator<Item = &CopperWire> {
        let on = move |w: &&CopperWire| w.from.device == id || w.to.device == id;
        self.net.wires.iter().filter(on)
    }

    /// Length of a wire that would join two pins, m, or why it cannot.
    pub fn wire_length_m(&self, from: PinRef, to: PinRef) -> Result<f32, WireError> {
        if from.device == to.device {
            return Err(WireError::SameDevice);
        }
        let at = |p: PinRef| {
            self.device(p.device)
                .and_then(|d| d.pin_position_m(p.pin))
                .ok_or(WireError::NoPin(p.device, p.pin))
        };
        let span_m = at(from)?.distance(at(to)?);
        if span_m > MAX_WIRE_SPAN_M {
            return Err(WireError::TooFar(span_m));
        }
        let ends = [(from, to), (to, from)];
        if self.wires().iter().any(|w| ends.contains(&(w.from, w.to))) {
            return Err(WireError::AlreadyWired);
        }
        Ok((span_m * WIRE_SLACK) as f32)
    }

    /// Joins two pins with a wire of `stock`.
    pub fn connect(
        &mut self,
        from: PinRef,
        to: PinRef,
        stock: &WireStock,
    ) -> Result<CopperWire, WireError> {
        let length_m = self.wire_length_m(from, to)?;
        let wire = CopperWire {
            id: WireId(self.net.next_id()),
            from,
            to,
            length_m,
            resistance_ohm: stock.resistance_ohm(length_m),
        };
        self.net.insert(wire, stock, self.ambient_k());
        Ok(wire)
    }

    /// Takes the wires off device `id` and returns them.
    pub fn disconnect(&mut self, id: MicroDeviceId) -> Vec<CopperWire> {
        self.net.detach(id)
    }

    /// The devices with wires, grouped into circuits and solved for the present switches and
    /// fuses.
    pub(crate) fn circuits(&self, generators: &[Generator]) -> Vec<Circuit> {
        if self.net.wires.is_empty() {
            return Vec::new();
        }
        let devices = self.devices();
        let index = |p: PinRef| devices.binary_search_by_key(&p.device, |d| d.id).ok();
        // Pin `p` of device `i` is node `2 i + p`.
        let wires: Vec<(usize, usize, usize)> = (self.net.wires.iter().enumerate())
            .filter_map(|(k, w)| {
                let (a, b) = (index(w.from)?, index(w.to)?);
                Some((k, 2 * a + w.from.pin.index(), 2 * b + w.to.pin.index()))
            })
            .collect();
        let mut group: Vec<usize> = (0..devices.len()).collect();
        let mut wired = BTreeSet::new();
        for &(_, a, b) in &wires {
            join(&mut group, a / 2, b / 2);
            wired.extend([a / 2, b / 2]);
        }
        let mut members: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for d in wired {
            members.entry(root(&mut group, d)).or_default().push(d);
        }
        members
            .into_iter()
            .map(|(k, own)| {
                let mine: Vec<_> = (wires.iter().copied())
                    .filter(|(_, a, _)| root(&mut group, a / 2) == k)
                    .collect();
                self.solve_circuit(own, &mine, generators)
            })
            .collect()
    }

    /// The supply of a circuit: the first switched-on device a generator reaches, else the
    /// first switched-on one on the bench battery. Its place in `own` and what feeds it.
    fn circuit_supply(&self, own: &[usize], generators: &[Generator]) -> (usize, Feed) {
        let on = |i: &usize| {
            let d = &self.devices()[own[*i]];
            d.powered && d.supply_v > 0.0
        };
        let reached = (0..own.len()).filter(on).find_map(|i| {
            let pos_m = self.devices()[own[i]].pose.pos_m;
            let g = self.wired_generator(pos_m, generators)?;
            Some((i, Feed::Generator(g)))
        });
        let bench = || (0..own.len()).find(on).filter(|_| self.bench_on);
        reached
            .or_else(|| bench().map(|i| (i, Feed::Bench)))
            .unwrap_or((0, Feed::None))
    }

    fn solve_circuit(
        &self,
        own: Vec<usize>,
        wires: &[(usize, usize, usize)],
        generators: &[Generator],
    ) -> Circuit {
        let devices = self.devices();
        let (supply, feed) = self.circuit_supply(&own, generators);
        // Nodes: the pins of its devices, and one for the far side of a supply inside a ring.
        let n = 2 * own.len();
        let local = |node: usize| 2 * own.binary_search(&(node / 2)).unwrap_or(0) + node % 2;
        let ends: Vec<(usize, usize)> = wires.iter().map(|w| (local(w.1), local(w.2))).collect();
        let mut net: Vec<usize> = (0..n).collect();
        for &(a, b) in &ends {
            join(&mut net, a, b);
        }
        let net: Vec<usize> = (0..n).map(|i| root(&mut net, i)).collect();
        let mut leads = leads(own.len(), &net, supply);
        if leads.cut.is_some() {
            leads.minus.push(n);
        }
        let end = |node: usize| if leads.cut == Some(node) { n } else { node };
        let device_links =
            (own.iter().enumerate()).map(|(i, d)| (2 * i, 2 * i + 1, devices[*d].conductance_s()));
        let wire_links = (wires.iter().zip(&ends)).map(|(w, (a, b))| {
            let r = f64::from(self.net.wires[w.0].resistance_ohm);
            (end(*a), end(*b), 1.0 / r.max(f64::MIN_POSITIVE))
        });
        let links: Vec<(usize, usize, f64)> = device_links.chain(wire_links).collect();
        let volts = unit_voltages(n + 1, &links, &leads.plus, &leads.minus);
        let shares: Vec<f64> = links
            .iter()
            .map(|(a, b, _)| volts[*a] - volts[*b])
            .map(|v| if v.abs() < VOLTAGE_NOISE { 0.0 } else { v })
            .collect();
        // With 1 V across the circuit its conductance is the power it takes.
        let conductance_s = links.iter().zip(&shares).map(|(l, v)| l.2 * v * v).sum();
        let source = &devices[own[supply]];
        Circuit {
            device_share: shares[..own.len()].to_vec(),
            wire_share: shares[own.len()..].to_vec(),
            wires: wires.iter().map(|w| w.0).collect(),
            devices: own,
            feed,
            emf_v: f64::from(source.supply_v),
            source_r_ohm: f64::from(source.source_r_ohm).max(0.0),
            conductance_s,
        }
    }

    /// Runs a circuit for `dt_s` with its supply at `throttle` times the set point.
    pub(crate) fn run_circuit(
        &mut self,
        circuit: &Circuit,
        throttle: f64,
        dt_s: f32,
    ) -> CircuitEnergy {
        let dt = f64::from(dt_s);
        let ambient_k = f64::from(self.ambient_k());
        let emf_v = if circuit.feed == Feed::None {
            0.0
        } else {
            circuit.emf_v * throttle
        };
        let across_v = emf_v / (1.0 + circuit.source_r_ohm * circuit.conductance_s);
        let source_a = across_v * circuit.conductance_s;
        let mut out = CircuitEnergy {
            source_j: source_a * source_a * circuit.source_r_ohm * dt,
            ..CircuitEnergy::default()
        };
        for (d, share) in circuit.devices.iter().zip(&circuit.device_share) {
            let device: &mut PlacedMicroDevice = &mut self.devices_mut()[*d];
            out.devices_j += device.advance(circuit.feed, share * across_v, dt_s);
        }
        for (k, share) in circuit.wires.iter().zip(&circuit.wire_share) {
            let wire = self.net.wires[*k];
            let drop_v = share * across_v;
            let current_a = drop_v / f64::from(wire.resistance_ohm).max(f64::MIN_POSITIVE);
            let loss_w = drop_v * current_a;
            out.wires_j += loss_w * dt;
            let r = &mut self.net.readings[*k];
            (r.current_a, r.loss_w) = (current_a, loss_w);
            if let Some(stock) = self.net.stock {
                let heat_w_m = loss_w / f64::from(wire.length_m).max(1.0e-6);
                r.temp_k = stock.warmed_k(r.temp_k, heat_w_m, ambient_k, dt);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bridge_is_solved_exactly_and_floating_nodes_stay_at_zero() {
        // An unbalanced Wheatstone bridge between nodes 0 (plus) and 3 (minus); 4-5 floats, 6
        // hangs on the plus pole.
        let links = [
            (0, 1, 1.0),
            (0, 2, 0.5),
            (1, 2, 0.25),
            (1, 3, 0.2),
            (2, 3, 1.0),
            (4, 5, 3.0),
            (0, 6, 2.0),
        ];
        let v = unit_voltages(7, &links, &[0], &[3]);
        for node in [1, 2] {
            let net: f64 = links
                .iter()
                .map(|&(a, b, g)| match node {
                    n if n == a => g * (v[a] - v[b]),
                    n if n == b => g * (v[b] - v[a]),
                    _ => 0.0,
                })
                .sum();
            assert!(net.abs() < 1e-12, "Kirchhoff at {node}: {net}");
        }
        assert_eq!((v[0], v[3], v[4], v[5]), (1.0, 0.0, 0.0, 0.0));
        assert!((v[6] - 1.0).abs() < 1e-12);
        // Dissipation with 1 V across it is the conductance, seen from either pole.
        let g: f64 = links.iter().map(|l| l.2 * (v[l.0] - v[l.1]).powi(2)).sum();
        let into: f64 = (1.0 - v[1]) + 0.5 * (1.0 - v[2]);
        assert!((g - into).abs() < 1e-12);
    }

    #[test]
    fn leads_follow_the_polarity_and_open_rings() {
        // Nets by node: pins (A, B) of every device.
        let series = leads(2, &[0, 1, 1, 3], 0);
        assert_eq!((series.plus, series.minus), (vec![0], vec![3]));
        let parallel = leads(2, &[0, 1, 0, 1], 1);
        assert_eq!((parallel.plus, parallel.minus), (vec![2], vec![3]));
        // A ring of two with device 2 feeding it: the supply sits in the ring, not in the tail.
        let ring = leads(3, &[0, 1, 1, 0, 4, 0], 2);
        assert_eq!((ring.plus, ring.cut), (vec![4, 0], Some(0)));
        assert!(ring.minus.is_empty());
    }
}
