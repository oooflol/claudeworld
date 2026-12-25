//! Starter components: four circuits on a 1 mm grid and four tools at their world size of 1 cm
//! per cell. Materials are chosen by property, never
//! by name: the conductor is the lowest-resistivity material, the heater element the most
//! resistive conductor that does not glow, the filament the one with the highest luminous
//! efficacy and the lamp base the solid insulator with the highest melting point. Tool heads are
//! the hardest rock (picks), the toughest rock (axes) or the best conductor (metal), handles the
//! wood with the highest tensile strength.

use crate::error::BlueprintError;
use crate::micro_grid::MicroGrid;
use crate::micro_tool::TOOL_CELL_M;
use cw_core::ids::MaterialId;
use cw_data::{Material, MaterialRegistry, Phase};

/// Cell edge of the starter blueprints, m (1 mm circuits).
pub const BLUEPRINT_CELL_M: f32 = crate::micro_grid::DEFAULT_CELL_M;

/// A starter component.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blueprint {
    /// A 4 x 4 mm conductor bar 32 mm long, terminals on its end faces: `R = rho L / A`.
    ResistorBar,
    /// Two 8 x 8 mm busbars joined by a 1 x 1 x 6 mm neck, in series with a 4 x 4 x 8 mm
    /// heater element and a terminal cap: the assembly heats, and the neck blows open at
    /// over-voltage.
    FuseHeater,
    /// Two 2 x 2 mm leads through a refractory base, bridged by a 1 x 1 x 24 mm filament.
    MicroLamp,
    /// A rough cobble to knap.
    RawStoneBlank,
    /// A stone head tapering to a wide edge, on a wooden handle.
    KnappedAxe,
    /// A stone head tapering to a point at both ends, on a wooden handle.
    StonePick,
    /// A slim flared metal bit in a socket, on a wooden handle.
    MetalBlade,
    /// Two conductor posts on a refractory base, bridged by a lever with an insulating knob.
    KnifeSwitch,
}

impl Blueprint {
    /// Every blueprint, in menu order.
    pub const ALL: [Self; 8] = [
        Self::ResistorBar,
        Self::FuseHeater,
        Self::MicroLamp,
        Self::RawStoneBlank,
        Self::KnappedAxe,
        Self::StonePick,
        Self::MetalBlade,
        Self::KnifeSwitch,
    ];
    /// The circuits (with ports) among [`Blueprint::ALL`].
    pub const CIRCUITS: [Self; 4] = [
        Self::ResistorBar,
        Self::FuseHeater,
        Self::MicroLamp,
        Self::KnifeSwitch,
    ];
    /// The tools (without ports) among [`Blueprint::ALL`].
    pub const TOOLS: [Self; 4] = [
        Self::RawStoneBlank,
        Self::KnappedAxe,
        Self::StonePick,
        Self::MetalBlade,
    ];

    /// Menu label.
    pub fn label(self) -> &'static str {
        match self {
            Self::ResistorBar => "Conductor resistor bar",
            Self::FuseHeater => "Fuse + heater",
            Self::MicroLamp => "Incandescent micro-lamp",
            Self::RawStoneBlank => "Raw stone blank",
            Self::KnappedAxe => "Knapped axe",
            Self::StonePick => "Stone pick",
            Self::MetalBlade => "Metal blade",
            Self::KnifeSwitch => "Knife switch",
        }
    }

    /// Builds the grid from the materials of `registry`.
    pub fn build(self, registry: &MaterialRegistry) -> Result<MicroGrid, BlueprintError> {
        match self {
            Self::RawStoneBlank => raw_stone_blank(registry),
            Self::KnappedAxe => knapped_axe(registry),
            Self::StonePick => stone_pick(registry),
            Self::MetalBlade => metal_blade(registry),
            Self::KnifeSwitch => knife_switch(registry, false),
            Self::ResistorBar | Self::FuseHeater | Self::MicroLamp => self.build_circuit(registry),
        }
    }

    fn build_circuit(self, registry: &MaterialRegistry) -> Result<MicroGrid, BlueprintError> {
        let mut g = MicroGrid::new(BLUEPRINT_CELL_M)?;
        let conductor = Some(best_conductor(registry)?);
        match self {
            Self::ResistorBar => {
                g.fill_box((0, 14, 14), (32, 18, 18), conductor);
                let a = g.add_port("A")?;
                g.add_port_box(a, (0, 0, 0), (1, 32, 32))?;
                let b = g.add_port("B")?;
                g.add_port_box(b, (31, 0, 0), (32, 32, 32))?;
            }
            Self::FuseHeater => {
                let heater = Some(heater_element(registry)?);
                g.fill_box((0, 12, 12), (10, 20, 20), conductor);
                g.fill_box((10, 16, 16), (16, 17, 17), conductor);
                g.fill_box((16, 12, 12), (22, 20, 20), conductor);
                g.fill_box((22, 14, 14), (30, 18, 18), heater);
                g.fill_box((30, 12, 12), (32, 20, 20), conductor);
                let a = g.add_port("A")?;
                g.add_port_box(a, (0, 0, 0), (1, 32, 32))?;
                let b = g.add_port("B")?;
                g.add_port_box(b, (31, 0, 0), (32, 32, 32))?;
            }
            _ => {
                let filament = Some(brightest_filament(registry)?);
                let base = Some(refractory_insulator(registry)?);
                g.fill_box((0, 0, 8), (32, 3, 24), base);
                g.fill_box((2, 0, 15), (4, 25, 17), conductor);
                g.fill_box((28, 0, 15), (30, 25, 17), conductor);
                g.fill_box((4, 23, 16), (28, 24, 17), filament);
                let a = g.add_port("A")?;
                // On the outside of the leads, clear of the base, where a wire can reach.
                g.add_port_box(a, (2, 9, 15), (3, 13, 17))?;
                let b = g.add_port("B")?;
                g.add_port_box(b, (29, 9, 15), (30, 13, 17))?;
            }
        }
        Ok(g)
    }
}

/// The knife switch with its lever down (`open`: swung up about the post of port A). The base and
/// the posts are the same, so both stand on the same foot; only the closed one conducts.
pub fn knife_switch(registry: &MaterialRegistry, open: bool) -> Result<MicroGrid, BlueprintError> {
    let mut g = MicroGrid::new(BLUEPRINT_CELL_M)?;
    let conductor = Some(best_conductor(registry)?);
    let insulator = Some(refractory_insulator(registry)?);
    g.fill_box((0, 0, 9), (32, 3, 23), insulator);
    g.fill_box((2, 3, 13), (6, 9, 19), conductor);
    g.fill_box((26, 3, 13), (30, 9, 19), conductor);
    if open {
        // Two cells up for every cell along.
        for k in 0..9u8 {
            g.fill_box((4 + k, 8 + 2 * k, 15), (6 + k, 11 + 2 * k, 17), conductor);
        }
        g.fill_box((12, 26, 14), (15, 30, 18), insulator);
    } else {
        g.fill_box((6, 6, 15), (26, 8, 17), conductor);
        g.fill_box((21, 8, 14), (25, 11, 18), insulator);
    }
    let a = g.add_port("A")?;
    g.add_port_box(a, (2, 3, 13), (3, 9, 19))?;
    let b = g.add_port("B")?;
    g.add_port_box(b, (29, 3, 13), (30, 9, 19))?;
    Ok(g)
}

/// Lays an upright wooden handle, 3 x 3 cells across, from the ground to `top`.
fn handle(g: &mut MicroGrid, registry: &MaterialRegistry, top: u8) -> Result<(), BlueprintError> {
    g.fill_box((9, 0, 14), (12, top, 17), Some(best_handle(registry)?));
    Ok(())
}

/// A lump about 10 x 9 x 9 cells with two flat faces struck off.
fn raw_stone_blank(registry: &MaterialRegistry) -> Result<MicroGrid, BlueprintError> {
    let mut g = MicroGrid::new(TOOL_CELL_M)?;
    let stone = Some(toughest_rock(registry)?);
    for z in 0..32u8 {
        for y in 0..9u8 {
            for x in 0..32u8 {
                let d = |v: u8, mid: f32, half: f32| ((f32::from(v) - mid) / half).powi(2);
                let inside = d(x, 16.0, 6.5) + d(y, 4.0, 5.2) + d(z, 16.0, 5.5) <= 1.0;
                if inside && x < 20 && z < 20 {
                    g.set((x, y, z), stone)?;
                }
            }
        }
    }
    Ok(g)
}

fn knapped_axe(registry: &MaterialRegistry) -> Result<MicroGrid, BlueprintError> {
    let mut g = MicroGrid::new(TOOL_CELL_M)?;
    let stone = Some(toughest_rock(registry)?);
    // The poll and the body around the handle, then the cheeks, then the flaring bit.
    g.fill_box((7, 21, 13), (14, 27, 18), stone);
    g.fill_box((14, 20, 14), (18, 27, 17), stone);
    g.fill_box((18, 19, 15), (20, 28, 16), stone);
    g.fill_box((20, 20, 15), (21, 27, 16), stone);
    handle(&mut g, registry, 29)?;
    Ok(g)
}

fn stone_pick(registry: &MaterialRegistry) -> Result<MicroGrid, BlueprintError> {
    let mut g = MicroGrid::new(TOOL_CELL_M)?;
    let stone = Some(hardest_rock(registry)?);
    let (mid, reach) = (10u8, 10u8);
    for x in mid - reach..=mid + reach {
        let out = x.abs_diff(mid);
        // Half thickness: a one-cell point, then the shaft, then the eye. The arms droop.
        let half = match reach - out {
            0..=2 => 0,
            3..=6 => 1,
            _ => 2,
        };
        let y = 25 - out.min(8).pow(2) / 30;
        g.fill_box(
            (x, y - half, 15 - half),
            (x + 1, y + half + 1, 16 + half),
            stone,
        );
    }
    handle(&mut g, registry, 29)?;
    Ok(g)
}

fn metal_blade(registry: &MaterialRegistry) -> Result<MicroGrid, BlueprintError> {
    let mut g = MicroGrid::new(TOOL_CELL_M)?;
    let metal = Some(best_conductor(registry)?);
    g.fill_box((8, 22, 13), (13, 26, 18), metal);
    g.fill_box((13, 22, 14), (16, 26, 17), metal);
    g.fill_box((16, 21, 15), (18, 27, 16), metal);
    g.fill_box((18, 20, 15), (20, 28, 16), metal);
    g.fill_box((20, 21, 15), (21, 27, 16), metal);
    handle(&mut g, registry, 28)?;
    Ok(g)
}

/// The first material (in id order) with the highest `score`.
fn pick(
    registry: &MaterialRegistry,
    what: &'static str,
    score: impl Fn(&Material) -> Option<f32>,
) -> Result<MaterialId, BlueprintError> {
    let mut best: Option<(MaterialId, f32)> = None;
    for (id, m) in registry.iter() {
        if let Some(s) = score(m)
            && best.is_none_or(|(_, b)| s > b)
        {
            best = Some((id, s));
        }
    }
    best.map(|(id, _)| id)
        .ok_or(BlueprintError::MissingMaterial(what))
}

/// The solid conductor with the lowest resistivity (wires, busbars, leads).
pub fn best_conductor(registry: &MaterialRegistry) -> Result<MaterialId, BlueprintError> {
    pick(registry, "a conductor", |m| {
        m.electrical
            .filter(|_| m.phase == Phase::Solid)
            .map(|e| -e.resistivity_ohm_m)
    })
}

/// The most resistive conductor that is not an incandescent filament (heater elements).
pub fn heater_element(registry: &MaterialRegistry) -> Result<MaterialId, BlueprintError> {
    pick(registry, "a non-incandescent resistive conductor", |m| {
        m.electrical
            .filter(|e| e.luminous_efficacy_lm_per_w == 0.0)
            .map(|e| e.resistivity_ohm_m)
    })
}

/// The conductor with the highest luminous efficacy (incandescent filaments).
pub fn brightest_filament(registry: &MaterialRegistry) -> Result<MaterialId, BlueprintError> {
    pick(registry, "an incandescent filament", |m| {
        m.electrical
            .map(|e| e.luminous_efficacy_lm_per_w)
            .filter(|e| *e > 0.0)
    })
}

/// The solid insulator with the highest melting point (lamp bases).
pub fn refractory_insulator(registry: &MaterialRegistry) -> Result<MaterialId, BlueprintError> {
    pick(registry, "a refractory insulator", |m| {
        (m.phase == Phase::Solid && m.electrical.is_none())
            .then_some(m.thermal.melting_point_k)
            .flatten()
    })
}

/// Whether `m` is a solid with a strength that carries `tag`; its hardness and tensile strength.
fn workable(m: &Material, tag: &str) -> Option<(f32, f32)> {
    let tagged = m.phase == Phase::Solid && m.tags.iter().any(|t| t == tag);
    tagged.then_some((m.hardness_mohs?, m.strength?.tensile_pa))
}

/// The hardest rock, the stronger among equals (pick heads).
pub fn hardest_rock(registry: &MaterialRegistry) -> Result<MaterialId, BlueprintError> {
    // Tensile strengths of rock stay far below 1 GPa, so they only break ties.
    pick(registry, "a rock", |m| {
        workable(m, "rock").map(|(mohs, pa)| mohs + pa * 1.0e-9)
    })
}

/// The rock with the highest product of hardness and tensile strength: it takes an edge and
/// keeps it (axe heads).
pub fn toughest_rock(registry: &MaterialRegistry) -> Result<MaterialId, BlueprintError> {
    pick(registry, "a rock", |m| {
        workable(m, "rock").map(|(mohs, pa)| mohs * pa)
    })
}

/// The wood with the highest tensile strength (handles).
pub fn best_handle(registry: &MaterialRegistry) -> Result<MaterialId, BlueprintError> {
    pick(registry, "a wood", |m| {
        workable(m, "wood").map(|(_, pa)| pa)
    })
}
