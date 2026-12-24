//! Three procedural starter components on a 1 mm grid. Materials are chosen by property, never
//! by name: the conductor is the lowest-resistivity material, the heater element the most
//! resistive conductor that does not glow, the filament the one with the highest luminous
//! efficacy and the lamp base the solid insulator with the highest melting point.

use crate::error::BlueprintError;
use crate::micro_grid::MicroGrid;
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
}

impl Blueprint {
    /// Every blueprint, in menu order.
    pub const ALL: [Self; 3] = [Self::ResistorBar, Self::FuseHeater, Self::MicroLamp];

    /// Menu label.
    pub fn label(self) -> &'static str {
        match self {
            Self::ResistorBar => "Conductor resistor bar",
            Self::FuseHeater => "Fuse + heater",
            Self::MicroLamp => "Incandescent micro-lamp",
        }
    }

    /// Builds the grid from the materials of `registry`.
    pub fn build(self, registry: &MaterialRegistry) -> Result<MicroGrid, BlueprintError> {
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
            Self::MicroLamp => {
                let filament = Some(brightest_filament(registry)?);
                let base = Some(refractory_insulator(registry)?);
                g.fill_box((0, 0, 8), (32, 3, 24), base);
                g.fill_box((2, 0, 15), (4, 25, 17), conductor);
                g.fill_box((28, 0, 15), (30, 25, 17), conductor);
                g.fill_box((4, 23, 16), (28, 24, 17), filament);
                let a = g.add_port("A")?;
                g.add_port_box(a, (2, 0, 15), (4, 1, 17))?;
                let b = g.add_port("B")?;
                g.add_port_box(b, (28, 0, 15), (30, 1, 17))?;
            }
        }
        Ok(g)
    }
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

/// The conductor with the lowest resistivity (wires, busbars, leads).
pub fn best_conductor(registry: &MaterialRegistry) -> Result<MaterialId, BlueprintError> {
    pick(registry, "a conductor", |m| {
        m.electrical.map(|e| -e.resistivity_ohm_m)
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
