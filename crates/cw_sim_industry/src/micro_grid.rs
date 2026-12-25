//! The local 32^3 micro-voxel grid of one component, with its electrical ports.

use crate::error::GridError;
use crate::fnv::Fnv;
use cw_core::ids::MaterialId;
use cw_data::MaterialRegistry;

/// Edge length of a micro grid in cells.
pub const MICRO_DIM: usize = 32;
/// Number of cells of a micro grid (32^3).
pub const MICRO_CELLS: usize = MICRO_DIM * MICRO_DIM * MICRO_DIM;
/// Most ports a component may have.
pub const MAX_PORTS: usize = 8;

/// A cell position inside a micro grid, each coordinate in `0..32`.
pub type CellPos = (u8, u8, u8);

/// An electrical terminal of a component: the cells whose centres an ideal contact holds at
/// the port voltage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MicroPort {
    /// Stable id of the port within its grid.
    pub id: u32,
    /// Display name (`"A"`, `"+"`).
    pub name: String,
    /// Terminal cells, sorted and without duplicates.
    pub cells: Vec<CellPos>,
}

/// A 32 x 32 x 32 grid of micro-voxels of edge `cell_m` (1 mm for circuits). Lives next to the
/// world grid, never inside it: the 10 cm world voxel is not subdivided (ADR 0010).
#[derive(Clone, Debug, PartialEq)]
pub struct MicroGrid {
    cell_m: f32,
    cells: Vec<Option<MaterialId>>,
    ports: Vec<MicroPort>,
    next_port_id: u32,
}

/// Index of `(x, y, z)` in the cell array (x fastest).
pub fn cell_index(p: CellPos) -> usize {
    usize::from(p.0) + MICRO_DIM * (usize::from(p.1) + MICRO_DIM * usize::from(p.2))
}

/// Position of a cell index (inverse of [`cell_index`]).
pub fn cell_pos(index: usize) -> CellPos {
    // Each coordinate is below 32, so the casts cannot truncate.
    (
        (index % MICRO_DIM) as u8,
        ((index / MICRO_DIM) % MICRO_DIM) as u8,
        (index / (MICRO_DIM * MICRO_DIM)) as u8,
    )
}

fn in_grid(p: CellPos) -> bool {
    usize::from(p.0) < MICRO_DIM && usize::from(p.1) < MICRO_DIM && usize::from(p.2) < MICRO_DIM
}

/// Edge of the cells of a default grid, m (1 mm circuits).
pub const DEFAULT_CELL_M: f32 = 0.001;

impl Default for MicroGrid {
    /// An empty grid of 1 mm cells.
    fn default() -> Self {
        Self {
            cell_m: DEFAULT_CELL_M,
            cells: vec![None; MICRO_CELLS],
            ports: Vec::new(),
            next_port_id: 0,
        }
    }
}

impl MicroGrid {
    /// An empty grid of cells of edge `cell_m` metres (finite and positive).
    pub fn new(cell_m: f32) -> Result<Self, GridError> {
        if !(cell_m.is_finite() && cell_m > 0.0) {
            return Err(GridError::BadCellSize(cell_m));
        }
        Ok(Self {
            cell_m,
            ..Self::default()
        })
    }

    /// Edge of a cell in metres.
    pub fn cell_m(&self) -> f32 {
        self.cell_m
    }

    /// Volume of one cell in cubic metres.
    pub fn cell_volume_m3(&self) -> f64 {
        let l = f64::from(self.cell_m);
        l * l * l
    }

    /// All cells in [`cell_index`] order (`None` = empty).
    pub fn cells(&self) -> &[Option<MaterialId>] {
        &self.cells
    }

    /// The ports in creation order.
    pub fn ports(&self) -> &[MicroPort] {
        &self.ports
    }

    /// Material of a cell (`None` if empty or outside the grid).
    pub fn get(&self, p: CellPos) -> Option<MaterialId> {
        if in_grid(p) {
            self.cells[cell_index(p)]
        } else {
            None
        }
    }

    /// Sets a cell; `None` or air empties it. Emptying a terminal cell removes it from its port.
    pub fn set(&mut self, p: CellPos, material: Option<MaterialId>) -> Result<(), GridError> {
        if !in_grid(p) {
            return Err(GridError::OutOfGrid(p));
        }
        let material = material.filter(|m| *m != MaterialId::AIR);
        self.cells[cell_index(p)] = material;
        if material.is_none() {
            for port in &mut self.ports {
                port.cells.retain(|c| *c != p);
            }
        }
        Ok(())
    }

    /// Fills the box `min..max` (exclusive upper corner, clamped to the grid) with `material`.
    pub fn fill_box(&mut self, min: CellPos, max: CellPos, material: Option<MaterialId>) {
        let hi = |v: u8| v.min(MICRO_DIM as u8);
        for z in min.2..hi(max.2) {
            for y in min.1..hi(max.1) {
                for x in min.0..hi(max.0) {
                    // In the grid by construction.
                    let _ = self.set((x, y, z), material);
                }
            }
        }
    }

    /// Empties every cell and removes every port.
    pub fn clear(&mut self) {
        self.cells.fill(None);
        self.ports.clear();
        self.next_port_id = 0;
    }

    /// Number of occupied cells.
    pub fn occupied(&self) -> usize {
        self.cells.iter().filter(|c| c.is_some()).count()
    }

    /// Inclusive-exclusive corners of the box around the occupied cells (`None` if empty).
    pub fn occupied_bounds(&self) -> Option<([u8; 3], [u8; 3])> {
        let mut bounds: Option<([u8; 3], [u8; 3])> = None;
        for (i, _) in self.cells.iter().enumerate().filter(|(_, c)| c.is_some()) {
            let p = cell_pos(i);
            let p = [p.0, p.1, p.2];
            let (lo, hi) = bounds.get_or_insert((p, p));
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k] + 1);
            }
        }
        bounds
    }

    /// The same component lowered until its lowest cell rests on `y = 0`, terminals included.
    pub fn seated(&self) -> Self {
        let drop = self.occupied_bounds().map_or(0, |(lo, _)| lo[1]);
        let mut out = self.clone();
        if drop == 0 {
            return out;
        }
        out.cells.fill(None);
        for (i, c) in self.cells.iter().enumerate().filter(|(_, c)| c.is_some()) {
            let p = cell_pos(i);
            out.cells[cell_index((p.0, p.1 - drop, p.2))] = *c;
        }
        for c in out.ports.iter_mut().flat_map(|p| &mut p.cells) {
            c.1 -= drop;
        }
        out
    }

    /// The same cells without any port.
    pub(crate) fn without_ports(&self) -> Self {
        Self {
            ports: Vec::new(),
            ..self.clone()
        }
    }

    /// Adds a port named `name` (at most [`MAX_PORTS`]); returns its id.
    pub fn add_port(&mut self, name: &str) -> Result<u32, GridError> {
        if self.ports.len() >= MAX_PORTS {
            return Err(GridError::TooManyPorts);
        }
        let id = self.next_port_id;
        self.next_port_id += 1;
        self.ports.push(MicroPort {
            id,
            name: name.to_owned(),
            cells: Vec::new(),
        });
        Ok(id)
    }

    /// Adds (`on`) or removes a terminal cell of port `id`. A terminal must be an occupied cell
    /// and belongs to one port only: adding it to `id` takes it from any other port.
    pub fn set_port_cell(&mut self, id: u32, p: CellPos, on: bool) -> Result<(), GridError> {
        if !in_grid(p) {
            return Err(GridError::OutOfGrid(p));
        }
        if !self.ports.iter().any(|port| port.id == id) {
            return Err(GridError::NoSuchPort(id));
        }
        if on && self.get(p).is_none() {
            return Err(GridError::EmptyTerminal(p));
        }
        for port in &mut self.ports {
            port.cells.retain(|c| *c != p);
            if on && port.id == id {
                let at = port.cells.partition_point(|c| *c < p);
                port.cells.insert(at, p);
            }
        }
        Ok(())
    }

    /// Makes every occupied cell of the box `min..max` a terminal of port `id`.
    pub fn add_port_box(&mut self, id: u32, min: CellPos, max: CellPos) -> Result<(), GridError> {
        let hi = |v: u8| v.min(MICRO_DIM as u8);
        for z in min.2..hi(max.2) {
            for y in min.1..hi(max.1) {
                for x in min.0..hi(max.0) {
                    if self.get((x, y, z)).is_some() {
                        self.set_port_cell(id, (x, y, z), true)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Exact mass in kg: the sum over occupied cells of cell volume x density.
    pub fn total_mass_kg(&self, registry: &MaterialRegistry) -> f64 {
        let v = self.cell_volume_m3();
        self.cells
            .iter()
            .flatten()
            .map(|id| {
                registry
                    .get(*id)
                    .map_or(0.0, |m| f64::from(m.density_kg_m3))
                    * v
            })
            .sum()
    }

    /// Deterministic 64-bit FNV-1a hash of the cell size, every cell and every port.
    pub fn content_hash(&self) -> u64 {
        let mut h = Fnv::new();
        h.u32(self.cell_m.to_bits());
        for c in &self.cells {
            h.u16(c.map_or(u16::MAX, |m| m.0));
        }
        for port in &self.ports {
            h.u32(port.id);
            h.bytes(port.name.as_bytes());
            h.u32(port.cells.len() as u32);
            for c in &port.cells {
                h.bytes(&[c.0, c.1, c.2]);
            }
        }
        h.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_round_trips_and_ports_follow_cells() {
        for i in [0, 1, 31, 32, 1023, 1024, MICRO_CELLS - 1] {
            assert_eq!(cell_index(cell_pos(i)), i);
        }
        let mut g = MicroGrid::new(0.001).expect("grid");
        let m = Some(MaterialId(3));
        g.set((1, 2, 3), m).expect("set");
        let a = g.add_port("A").expect("port");
        let b = g.add_port("B").expect("port");
        assert!(g.set_port_cell(a, (0, 0, 0), true).is_err(), "empty cell");
        g.set_port_cell(a, (1, 2, 3), true).expect("terminal");
        g.set_port_cell(b, (1, 2, 3), true).expect("moves to b");
        assert!(g.ports()[0].cells.is_empty());
        assert_eq!(g.ports()[1].cells, vec![(1, 2, 3)]);
        let before = g.content_hash();
        g.set((1, 2, 3), None).expect("erase");
        assert!(
            g.ports()[1].cells.is_empty(),
            "erasing a cell removes the terminal"
        );
        assert_ne!(g.content_hash(), before);
        assert!(g.set((32, 0, 0), m).is_err());
        assert!(MicroGrid::new(0.0).is_err());
    }

    #[test]
    fn seating_lowers_cells_and_terminals_to_the_work_surface() {
        assert_eq!(MicroGrid::default().occupied_bounds(), None);
        let mut g = MicroGrid::default();
        g.fill_box((3, 14, 5), (6, 18, 7), Some(MaterialId(3)));
        let a = g.add_port("A").expect("port");
        g.set_port_cell(a, (3, 15, 5), true).expect("terminal");
        assert_eq!(g.occupied_bounds(), Some(([3, 14, 5], [6, 18, 7])));
        let s = g.seated();
        assert_eq!(s.occupied_bounds(), Some(([3, 0, 5], [6, 4, 7])));
        assert_eq!(s.ports()[0].cells, vec![(3, 1, 5)]);
        assert_eq!(s.occupied(), g.occupied());
        assert_eq!(s.seated(), s);
    }
}
