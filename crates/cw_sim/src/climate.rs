//! The climate port (M7a task A, ADR 0007): what the climate model, the hydro window and the
//! atmosphere exchange without depending on each other.
//!
//! The climate (`cw_sim_climate`) owns a 2D grid of *blocks* of [`BLOCK_CELLS`] x [`BLOCK_CELLS`]
//! hydro cells (12.8 m). The hydro window is aligned to half a block ([`WINDOW_ALIGN_CELLS`]), so
//! every 16 x 16 tile of the window lies inside one block and the per-tile source counters of the
//! hydro GPU can be added up per block.
//!
//! Directions:
//! - climate to hydro: a [`SourceField`], the liquid water to put on the ground (rain and
//!   snowmelt) and the evaporation demand per block, in micrometres of depth per tick;
//! - hydro to climate: [`BlockFlow`]s, the integer water (HU, see [`crate::units`]) that really
//!   fell on each block and that really evaporated, read back from the GPU one tick late; the
//!   window the hydro currently owns; storm requests of the debug UI;
//! - climate to atmosphere: the [`AmbientAir`] of the window (temperature reduced to sea level
//!   and relative humidity).
//!
//! Nothing here is created or destroyed: the climate debits its stores with the *actual* flows,
//! so its ledger closes exactly in integers.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

/// Hydro cells along one side of a climate block (32 cells of 0.4 m: 12.8 m).
pub const BLOCK_CELLS: i32 = 32;
/// The hydro window origin is a multiple of this many cells while a climate is attached: tiles of
/// the GPU (16 cells) then never straddle two blocks.
pub const WINDOW_ALIGN_CELLS: i32 = 16;

/// Index of the climate block that contains the absolute hydro cell coordinate `cell`.
pub fn block_of_cell(cell: i32) -> i32 {
    cell.div_euclid(BLOCK_CELLS)
}

/// The hydro window as the climate needs to know it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClimateWindow {
    /// Absolute cell coordinates of the window's local cell (0, 0).
    pub origin_cell: (i32, i32),
    /// Cells per side.
    pub cells: i32,
}

impl ClimateWindow {
    /// The first block (smallest indices) the window touches.
    pub fn first_block(&self) -> (i32, i32) {
        (
            block_of_cell(self.origin_cell.0),
            block_of_cell(self.origin_cell.1),
        )
    }

    /// Blocks per axis the window touches (`x`, `z`).
    pub fn blocks(&self) -> (i32, i32) {
        let n = |o: i32| block_of_cell(o + self.cells - 1) - block_of_cell(o) + 1;
        (n(self.origin_cell.0), n(self.origin_cell.1))
    }
}

/// Liquid input and evaporation demand per climate block, valid until replaced.
///
/// Values are expected micrometres of depth per hydro cell per tick (the hydro dithers them into
/// whole hydro units, so what really falls is a random integer around them: the climate books the
/// actual amounts reported back through [`BlockFlow`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SourceField {
    /// Increases with every new field.
    pub version: u64,
    /// Block indices of the first entry.
    pub block0: (i32, i32),
    /// Blocks per axis.
    pub blocks: (i32, i32),
    /// Liquid water that falls on the ground (rain and snowmelt), row-major (x fastest).
    pub liquid_um: Vec<f32>,
    /// Evaporation demand of open water, same layout.
    pub evap_um: Vec<f32>,
}

impl SourceField {
    /// Index of an absolute block, `None` outside the field.
    pub fn index(&self, block: (i32, i32)) -> Option<usize> {
        let (x, z) = (block.0 - self.block0.0, block.1 - self.block0.1);
        if x < 0 || z < 0 || x >= self.blocks.0 || z >= self.blocks.1 {
            return None;
        }
        Some((z * self.blocks.0 + x) as usize)
    }

    /// Mean liquid input over the window cells, in m/s (cells outside the field count as dry;
    /// `window` selects the cells, `tick_dt_s` converts per tick to per second).
    pub fn mean_liquid_m_s(&self, window: &ClimateWindow, tick_dt_s: f64) -> f64 {
        let n = i64::from(window.cells);
        let mut sum = 0.0f64;
        let (first, blocks) = (window.first_block(), window.blocks());
        for bz in 0..blocks.1 {
            for bx in 0..blocks.0 {
                let block = (first.0 + bx, first.1 + bz);
                let Some(i) = self.index(block) else { continue };
                // Overlap of the block with the window along each axis, in cells.
                let overlap = |b: i32, origin: i32| -> i64 {
                    let lo = (b * BLOCK_CELLS).max(origin);
                    let hi = ((b + 1) * BLOCK_CELLS).min(origin + window.cells);
                    i64::from((hi - lo).max(0))
                };
                let cells =
                    overlap(block.0, window.origin_cell.0) * overlap(block.1, window.origin_cell.1);
                sum += f64::from(self.liquid_um[i]) * cells as f64;
            }
        }
        sum / (n * n) as f64 * 1.0e-6 / tick_dt_s
    }
}

/// Water that the hydro delivered to and took from one block, in HU (1 um over one hydro cell).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockFlow {
    /// Absolute block indices.
    pub block: (i32, i32),
    /// Liquid water that fell on the block's cells (rain and snowmelt, exactly what the hydro
    /// ledger counts as rain).
    pub liquid_hu: u64,
    /// Water that evaporated from the block's surface water.
    pub evaporated_hu: u64,
    /// Water that left the soil store of the block through plants. With a hydro attached this is
    /// what the hydro really debited from its soil store (task D of M7a); the plants only post
    /// a *demand* ([`ClimatePort::post_transpiration`]). Without a hydro the plants post it
    /// here directly.
    pub transpired_hu: u64,
}

/// A storm requested by the debug UI.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StormRequest {
    /// Peak intensity in mm/h.
    pub peak_mm_h: f64,
    /// Duration in seconds.
    pub duration_s: f64,
}

/// The state of the air outside the window, as the atmosphere needs it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmbientAir {
    /// Increases with every new value.
    pub version: u64,
    /// Air temperature of the window reduced to sea level in K (mean over the blocks, each
    /// reduced with the lapse rate of the climate data).
    pub sea_level_temperature_k: f64,
    /// Relative humidity of the air, 0 to 1.
    pub relative_humidity: f64,
}

#[derive(Default)]
struct PortState {
    field: Arc<SourceField>,
    flows: BTreeMap<(i32, i32), BlockFlow>,
    transpiration_demand: BTreeMap<(i32, i32), u64>,
    window: Option<ClimateWindow>,
    hydro_attached: bool,
    storms: Vec<StormRequest>,
    ambient: Option<AmbientAir>,
}

/// Shared mailbox between the climate, the hydro window and the atmosphere. Cheap to clone.
#[derive(Clone, Default)]
pub struct ClimatePort {
    inner: Arc<Mutex<PortState>>,
}

impl ClimatePort {
    /// A new, empty port.
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> MutexGuard<'_, PortState> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    // ---- climate side -----------------------------------------------------------------------

    /// Climate side: publishes a new source field.
    pub fn publish_field(&self, field: SourceField) {
        self.lock().field = Arc::new(field);
    }

    /// Climate side: takes the flows the hydro posted since the last call, merged per block and
    /// sorted by block.
    pub fn take_flows(&self) -> Vec<BlockFlow> {
        std::mem::take(&mut self.lock().flows)
            .into_values()
            .collect()
    }

    /// Climate side: takes the storm requests of the debug UI.
    pub fn take_storm_requests(&self) -> Vec<StormRequest> {
        std::mem::take(&mut self.lock().storms)
    }

    /// Climate side: publishes the ambient air of the window.
    pub fn publish_ambient(&self, ambient: AmbientAir) {
        self.lock().ambient = Some(ambient);
    }

    /// Climate side: the window the hydro owns, `None` while there is none.
    pub fn hydro_window(&self) -> Option<ClimateWindow> {
        self.lock().window
    }

    /// Whether a hydro is attached (it then reports the water that really fell and evaporated;
    /// without it the climate settles its own flows).
    pub fn hydro_attached(&self) -> bool {
        self.lock().hydro_attached
    }

    // ---- hydro side -------------------------------------------------------------------------

    /// Hydro side: marks a hydro as attached.
    pub fn attach_hydro(&self) {
        self.lock().hydro_attached = true;
    }

    /// Hydro side: the current source field (a cheap shared copy).
    pub fn field(&self) -> Arc<SourceField> {
        Arc::clone(&self.lock().field)
    }

    /// Hydro side: posts what was delivered and taken in a tick (merged per block).
    pub fn post_flows(&self, flows: impl IntoIterator<Item = BlockFlow>) {
        let mut s = self.lock();
        for f in flows {
            let e = s.flows.entry(f.block).or_insert(BlockFlow {
                block: f.block,
                ..BlockFlow::default()
            });
            e.liquid_hu += f.liquid_hu;
            e.evaporated_hu += f.evaporated_hu;
            e.transpired_hu += f.transpired_hu;
        }
    }

    /// Hydro side: takes the transpiration the plants asked for since the last call, per block
    /// (sorted by block), in HU. What the hydro cannot debit from its soil is not transpired.
    pub fn take_transpiration_demand(&self) -> Vec<((i32, i32), u64)> {
        std::mem::take(&mut self.lock().transpiration_demand)
            .into_iter()
            .collect()
    }

    /// Hydro side: the window the hydro owns now.
    pub fn set_hydro_window(&self, window: Option<ClimateWindow>) {
        self.lock().window = window;
    }

    /// Debug UI: asks the climate to start a storm over the window now.
    pub fn request_storm(&self, peak_mm_h: f64, duration_s: f64) {
        self.lock().storms.push(StormRequest {
            peak_mm_h,
            duration_s,
        });
    }

    // ---- plants side ------------------------------------------------------------------------

    /// Plants side: asks for `hu` of water to be transpired in `block`. With a hydro attached
    /// the demand waits for it ([`ClimatePort::take_transpiration_demand`]): the hydro debits
    /// its soil store and posts the amount it really took as `transpired_hu` of a
    /// [`BlockFlow`], so the vapour of the climate only ever gains what left the soil. Without
    /// a hydro there is no soil store to debit and the water is posted as a flow directly.
    pub fn post_transpiration(&self, block: (i32, i32), hu: u64) {
        if hu == 0 {
            return;
        }
        let mut s = self.lock();
        if s.hydro_attached {
            *s.transpiration_demand.entry(block).or_default() += hu;
        } else {
            let e = s.flows.entry(block).or_insert(BlockFlow {
                block,
                ..BlockFlow::default()
            });
            e.transpired_hu += hu;
        }
    }

    // ---- atmosphere side --------------------------------------------------------------------

    /// Atmosphere side: the latest ambient air, `None` until the climate published one.
    pub fn ambient(&self) -> Option<AmbientAir> {
        self.lock().ambient
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_of_a_window() {
        let w = ClimateWindow {
            origin_cell: (-16, 32),
            cells: 960,
        };
        assert_eq!(w.first_block(), (-1, 1));
        assert_eq!(w.blocks(), (31, 30));
        let aligned = ClimateWindow {
            origin_cell: (64, 64),
            cells: 64,
        };
        assert_eq!(aligned.blocks(), (2, 2));
    }

    #[test]
    fn flows_merge_per_block() {
        let p = ClimatePort::new();
        let f = |l, e| BlockFlow {
            block: (1, 2),
            liquid_hu: l,
            evaporated_hu: e,
            transpired_hu: 0,
        };
        p.post_flows([f(5, 1), f(7, 2)]);
        let out = p.take_flows();
        assert_eq!(out, vec![f(12, 3)]);
        assert!(p.take_flows().is_empty());
    }

    #[test]
    fn transpiration_waits_for_an_attached_hydro_and_is_a_flow_without_one() {
        let p = ClimatePort::new();
        p.post_transpiration((0, 0), 5);
        assert!(p.take_transpiration_demand().is_empty());
        let flows = p.take_flows();
        assert_eq!(flows.len(), 1);
        assert_eq!(flows[0].transpired_hu, 5);
        p.attach_hydro();
        p.post_transpiration((1, 0), 3);
        p.post_transpiration((1, 0), 4);
        p.post_transpiration((0, 2), 0);
        assert!(p.take_flows().is_empty());
        assert_eq!(p.take_transpiration_demand(), vec![((1, 0), 7)]);
        assert!(p.take_transpiration_demand().is_empty());
    }

    #[test]
    fn mean_liquid_follows_the_overlap() {
        let w = ClimateWindow {
            origin_cell: (16, 0),
            cells: 64,
        };
        // Blocks 0, 1, 2 in x: 16, 32 and 16 cells of the window.
        let field = SourceField {
            version: 1,
            block0: (0, 0),
            blocks: (3, 2),
            liquid_um: vec![1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
            evap_um: vec![0.0; 6],
        };
        // Window z 0..64 covers blocks 0 and 1 in z; only row 0 has rain.
        let m = field.mean_liquid_m_s(&w, 1.0);
        let expect = (1.0 * 16.0 * 32.0 + 2.0 * 32.0 * 32.0 + 3.0 * 16.0 * 32.0) / (64.0 * 64.0);
        assert!((m - expect * 1.0e-6).abs() < 1e-15, "{m}");
    }
}
