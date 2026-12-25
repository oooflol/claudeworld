//! Reads a sculpted micro-grid as a hand tool: edge, point, blade, neck and mass come from the
//! voxels, hardness, density and strength from the registry. No material is named; the only
//! tags used are `"wood"` and `"organic"`, which mark what a handle is made of.
//!
//! A tool is measured at the size it stands in the world, [`TOOL_CELL_M`] per cell, whatever the
//! circuit scale of its grid.

mod edge;

use crate::micro_grid::{MICRO_CELLS, MICRO_DIM, MicroGrid, cell_pos};
use cw_core::ids::MaterialId;
use cw_data::{Material, MaterialRegistry};
use edge::{Edge, Planes, best_edge};

/// World edge of a tool voxel, m.
pub const TOOL_CELL_M: f32 = 0.01;
/// Volume of a tool voxel, m3.
const CELL_M3: f64 = 1.0e-6;
/// Fewer voxels than this are a chip, not a tool.
const MIN_TOOL_VOXELS: u32 = 20;
/// A handle is at least this share of the voxels (1 / n); less is an inlay of the head.
const HANDLE_SHARE: u32 = 20;
/// Sharpness from which a head cuts, and pointiness from which it pierces.
const CUTS: f32 = 0.6;
const PIERCES: f32 = 0.65;
/// A blade is a plate at most this thick on average (cells), at least this long and wide.
const PLATE_THICKNESS: f32 = 2.0;
const PLATE_SIDE: u32 = 5;
/// Strain at which a part gives way, and the blows a tool takes at its rated energy. Both are
/// game parameters: they set the scale of `durability_j`, not the order of tools.
const FAILURE_STRAIN: f64 = 0.01;
const RATED_BLOWS: f64 = 1.0e4;
/// Physical dig rate of a good hafted head of [`REFERENCE_MASS_KG`] and
/// [`REFERENCE_HARDNESS_MOHS`], kg/s, as the stone tools of `tools.ron`; a blade scoops faster.
const CUT_RATE_KG_S: f32 = 0.1;
const SCOOP_RATE_KG_S: f32 = 0.35;
const REFERENCE_MASS_KG: f32 = 0.8;
const REFERENCE_HARDNESS_MOHS: f32 = 6.5;

/// What a shape is good for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ToolArchetype {
    /// A wide sharp edge beside a handle: fells wood.
    Axe,
    /// A narrow point beside a handle: breaks rock.
    Pick,
    /// A broad thin blade: moves soil.
    Shovel,
    /// A blunt hafted mass: crushes and forges.
    Hammer,
    /// A long shallow edge, or a point in line with its handle: cuts.
    Knife,
    /// Not a tool yet.
    #[default]
    Unshaped,
}

impl ToolArchetype {
    /// Name shown to the player.
    pub fn label(self) -> &'static str {
        match self {
            Self::Axe => "Axe",
            Self::Pick => "Pick",
            Self::Shovel => "Shovel",
            Self::Hammer => "Hammer",
            Self::Knife => "Knife",
            Self::Unshaped => "Unshaped",
        }
    }
}

/// The voxels of one material in a tool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ToolMaterial {
    /// The material.
    pub material: MaterialId,
    /// It belongs to the head (not the handle).
    pub head: bool,
    /// How many voxels of it the tool has.
    pub voxels: u32,
}

/// A shape reduced to what the hands need.
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledTool {
    /// What it is good for.
    pub archetype: ToolArchetype,
    /// Mass of the connected piece, kg.
    pub mass_kg: f32,
    /// Keenness of the working edge: 1 is one voxel tapering smoothly to a thicker body.
    pub sharpness: f32,
    /// Narrowness of the leading tip: 1 is a single-voxel point, 0 a wide edge.
    pub pointiness: f32,
    /// Flatness of the head: 0 for a cube, towards 1 for a broad thin plate.
    pub blade_area_share: f32,
    /// Mohs hardness the working edge brings to bear.
    pub effective_hardness: f32,
    /// Physical dig rate on soft material, kg/s (before the game time factor).
    pub dig_rate_kg_s: f32,
    /// Work the tool can do before its neck or head gives way, J.
    pub durability_j: f32,
    /// Efficiency on wood.
    pub wood_mult: f32,
    /// Efficiency on rock and ore.
    pub rock_mult: f32,
    /// Efficiency on loose ground.
    pub soil_mult: f32,
    /// Longest side, m.
    pub length_m: f32,
    /// Material of the working edge.
    pub head_material: MaterialId,
    /// The head sits on a handle of another material.
    pub has_handle: bool,
    /// Voxels that do not hang together with the tool (not part of its mass).
    pub disconnected_voxels: u32,
    /// Voxels of the tool.
    pub voxel_count: u32,
    /// What it is made of, by material id.
    pub materials: Vec<ToolMaterial>,
}

/// A set of cells with its inclusive bounds.
struct Part {
    cells: Vec<[u8; 3]>,
    lo: [u8; 3],
    hi: [u8; 3],
}

impl Part {
    /// `None` without cells.
    fn new(cells: Vec<[u8; 3]>) -> Option<Self> {
        let first = *cells.first()?;
        let (mut lo, mut hi) = (first, first);
        for c in &cells {
            for a in 0..3 {
                lo[a] = lo[a].min(c[a]);
                hi[a] = hi[a].max(c[a]);
            }
        }
        Some(Self { cells, lo, hi })
    }

    fn extent(&self, axis: usize) -> u32 {
        u32::from(self.hi[axis] - self.lo[axis]) + 1
    }

    /// Middle of the cells along `axis`.
    fn middle(&self, axis: usize) -> f32 {
        let sum: u32 = self.cells.iter().map(|c| u32::from(c[axis])).sum();
        sum as f32 / self.cells.len() as f32
    }

    /// The axis with the largest `key`, the first among equals.
    fn axis_by(key: impl Fn(usize) -> f32) -> usize {
        (1..3).fold(0, |best, a| if key(a) > key(best) { a } else { best })
    }
}

/// Reads the shape of `grid` as a tool; `None` when it is empty or holds a material the registry
/// does not know. Pure and deterministic: whole cells are counted in a fixed order.
pub fn compile_tool(grid: &MicroGrid, registry: &MaterialRegistry) -> Option<CompiledTool> {
    let piece = largest_component(grid)?;
    let voxel_count = piece.len() as u32;
    let mut counts: Vec<(MaterialId, u32)> = Vec::new();
    for c in &piece {
        let id = grid.get((c[0], c[1], c[2]))?;
        match counts.iter_mut().find(|(m, _)| *m == id) {
            Some((_, n)) => *n += 1,
            None => counts.push((id, 1)),
        }
    }
    counts.sort_unstable();
    let mut handle_ids = handle_materials(&counts, registry)?;
    let in_handle = counts.iter().filter(|(id, _)| handle_ids.contains(id));
    if in_handle.map(|(_, n)| n).sum::<u32>() * HANDLE_SHARE < voxel_count {
        handle_ids.clear();
    }
    let is_handle = |c: &[u8; 3]| {
        grid.get((c[0], c[1], c[2]))
            .is_some_and(|m| handle_ids.contains(&m))
    };
    let (handle, head): (Vec<_>, Vec<_>) = piece.iter().partition(|c| is_handle(c));
    let (head, handle) = (Part::new(head)?, Part::new(handle));
    let whole = Part::new(piece)?;

    let planes = Planes::new(&head.cells);
    let edge = best_edge(&head, &planes, handle.as_ref());
    let areas = planes.projections();
    let head_material = edge_material(grid, &head, &edge)?;
    let edge_props = registry.get(head_material)?;
    let blade_area_share = blade_share(areas);
    let mass_kg = counts.iter().fold(0.0, |sum, (id, n)| {
        let density = registry.get(*id).map_or(0.0, |m| m.density_kg_m3);
        sum + f64::from(density) * f64::from(*n) * CELL_M3
    }) as f32;
    let archetype = classify(&head, areas, handle.as_ref(), &edge, voxel_count, mass_kg);
    let (wood_mult, rock_mult, soil_mult) = efficiency(archetype, &edge, blade_area_share);
    let effective_hardness = brought_to_bear(edge_props.hardness_mohs.unwrap_or(0.0), &edge);
    Some(CompiledTool {
        archetype,
        mass_kg,
        sharpness: edge.sharpness,
        pointiness: edge.pointiness,
        blade_area_share,
        effective_hardness,
        dig_rate_kg_s: dig_rate(
            archetype,
            mass_kg,
            &edge,
            effective_hardness,
            handle.is_some(),
        ),
        durability_j: durability(grid, registry, &whole, &head, handle.as_ref()),
        wood_mult,
        rock_mult,
        soil_mult,
        length_m: (0..3).map(|a| whole.extent(a)).fold(0, u32::max) as f32 * TOOL_CELL_M,
        head_material,
        has_handle: handle.is_some(),
        disconnected_voxels: grid.occupied() as u32 - voxel_count,
        voxel_count,
        materials: counts
            .iter()
            .map(|&(material, voxels)| ToolMaterial {
                material,
                head: !handle_ids.contains(&material),
                voxels,
            })
            .collect(),
    })
}

/// The cells of the largest 6-connected piece in index order (the first among equals).
fn largest_component(grid: &MicroGrid) -> Option<Vec<[u8; 3]>> {
    const STRIDES: [usize; 3] = [1, MICRO_DIM, MICRO_DIM * MICRO_DIM];
    let cells = grid.cells();
    // Number of the piece a cell belongs to, 0 for none.
    let mut piece_of = vec![0u32; MICRO_CELLS];
    let (mut pieces, mut best, mut best_len) = (0, 0, 0);
    let mut queue: Vec<usize> = Vec::new();
    for start in 0..MICRO_CELLS {
        if piece_of[start] != 0 || cells[start].is_none() {
            continue;
        }
        pieces += 1;
        piece_of[start] = pieces;
        queue.clear();
        queue.push(start);
        let mut next = 0;
        while let Some(&i) = queue.get(next) {
            next += 1;
            for stride in STRIDES {
                let at = (i / stride) % MICRO_DIM;
                let neighbours = [
                    (at > 0).then(|| i - stride),
                    (at + 1 < MICRO_DIM).then(|| i + stride),
                ];
                for j in neighbours.into_iter().flatten() {
                    if piece_of[j] == 0 && cells[j].is_some() {
                        piece_of[j] = pieces;
                        queue.push(j);
                    }
                }
            }
        }
        if queue.len() > best_len {
            (best, best_len) = (pieces, queue.len());
        }
    }
    let of_best = piece_of.iter().enumerate().filter(|(_, p)| **p == best);
    (best != 0).then(|| {
        of_best
            .map(|(i, _)| {
                let (x, y, z) = cell_pos(i);
                [x, y, z]
            })
            .collect()
    })
}

/// The materials of the handle: the woody ones if anything else is there, otherwise those both
/// softer and lighter than the hardest (the denser among equals). Empty for a piece without any.
fn handle_materials(
    counts: &[(MaterialId, u32)],
    registry: &MaterialRegistry,
) -> Option<Vec<MaterialId>> {
    let woody = |m: &Material| m.tags.iter().any(|t| t == "wood" || t == "organic");
    let key = |m: &Material| (m.hardness_mohs.unwrap_or(0.0), m.density_kg_m3);
    let mut parts = Vec::with_capacity(counts.len());
    for &(id, _) in counts {
        parts.push((id, registry.get(id)?));
    }
    let mixed = parts.iter().any(|(_, m)| woody(m)) && !parts.iter().all(|(_, m)| woody(m));
    let head = parts
        .iter()
        .map(|(_, m)| key(m))
        .fold((0.0, 0.0), |best, k| if k > best { k } else { best });
    let in_handle = |m: &Material| {
        let (hardness, density) = key(m);
        if mixed {
            woody(m)
        } else {
            hardness < head.0 && density < head.1
        }
    };
    let handle = parts.iter().filter(|(_, m)| in_handle(m));
    Some(handle.map(|(id, _)| *id).collect())
}

/// The commonest material of the leading layers of the edge (the lowest id among equals).
fn edge_material(grid: &MicroGrid, head: &Part, edge: &Edge) -> Option<MaterialId> {
    let mut ids: Vec<MaterialId> = head
        .cells
        .iter()
        .filter(|c| edge.depth_of(head, c) < edge::EDGE_LAYERS)
        .filter_map(|c| grid.get((c[0], c[1], c[2])))
        .collect();
    ids.sort_unstable();
    ids.chunk_by(|a, b| a == b)
        .fold(None::<&[MaterialId]>, |best, run| match best {
            Some(b) if b.len() >= run.len() => best,
            _ => Some(run),
        })
        .and_then(|run| run.first().copied())
}

fn blade_share(areas: [u32; 3]) -> f32 {
    let largest = areas.iter().copied().fold(0, u32::max) as f32;
    let share = largest / areas.iter().sum::<u32>().max(1) as f32;
    // A cube shows a third of its area to each side.
    ((share - 1.0 / 3.0) * 1.5).clamp(0.0, 1.0)
}

fn classify(
    head: &Part,
    areas: [u32; 3],
    handle: Option<&Part>,
    edge: &Edge,
    voxels: u32,
    mass_kg: f32,
) -> ToolArchetype {
    if voxels < MIN_TOOL_VOXELS {
        return ToolArchetype::Unshaped;
    }
    let flat = Part::axis_by(|a| areas[a] as f32);
    let thickness = head.cells.len() as f32 / areas[flat].max(1) as f32;
    let sides = [head.extent((flat + 1) % 3), head.extent((flat + 2) % 3)];
    let (short, long) = (sides[0].min(sides[1]), sides[0].max(sides[1]));
    let is_plate = thickness <= PLATE_THICKNESS && short >= PLATE_SIDE && 2 * long <= 5 * short;
    // Along the handle, and how much of the head the handle runs beside.
    let hafting = handle.map(|h| {
        let axis = handle_axis(head, h);
        let lo = head.lo[axis].max(h.lo[axis]);
        let hi = head.hi[axis].min(h.hi[axis]);
        let shared = if hi >= lo { u32::from(hi - lo) + 1 } else { 0 };
        (axis, 2 * shared >= head.extent(axis))
    });
    let lateral = hafting.is_some_and(|(axis, _)| axis != edge.axis);
    if is_plate && blade_share(areas) >= 0.4 {
        let blade = match hafting {
            Some((_, beside)) => !beside,
            None => edge.taper < 0.5,
        };
        if blade {
            return ToolArchetype::Shovel;
        }
    }
    let bulky = handle.is_none() && thickness > PLATE_THICKNESS;
    if edge.pointiness >= PIERCES && edge.sharpness >= CUTS {
        return if lateral || bulky {
            ToolArchetype::Pick
        } else {
            ToolArchetype::Knife
        };
    }
    if edge.sharpness >= CUTS {
        let shallow = 2 * edge.width >= 5 * head.extent(edge.axis);
        return if !shallow && (lateral || bulky) {
            ToolArchetype::Axe
        } else {
            ToolArchetype::Knife
        };
    }
    if handle.is_some() && mass_kg >= 0.25 * REFERENCE_MASS_KG {
        ToolArchetype::Hammer
    } else {
        ToolArchetype::Unshaped
    }
}

/// The axis the handle runs along: its longest, the one it is offset along among equals.
fn handle_axis(head: &Part, handle: &Part) -> usize {
    Part::axis_by(|a| {
        let offset = (handle.middle(a) - head.middle(a)).abs();
        handle.extent(a) as f32 + offset / (2.0 * MICRO_DIM as f32)
    })
}

/// Efficiency on wood, rock and soil.
fn efficiency(archetype: ToolArchetype, edge: &Edge, blade: f32) -> (f32, f32, f32) {
    match archetype {
        ToolArchetype::Axe => (0.8 + 0.8 * edge.sharpness, 0.4, 0.6),
        ToolArchetype::Pick => (0.5, 0.8 + 0.8 * edge.pointiness, 1.0),
        ToolArchetype::Shovel => (0.3, 0.25, 1.1 + 0.8 * blade),
        ToolArchetype::Hammer => (0.3, 0.9, 0.5),
        ToolArchetype::Knife => (0.7 * edge.sharpness, 0.2, 0.4),
        ToolArchetype::Unshaped => (0.3, 0.3, 0.4),
    }
}

/// A keen edge or point brings the full hardness of its material to bear, a blunt one spreads
/// the blow and marks only softer things.
fn brought_to_bear(hardness_mohs: f32, edge: &Edge) -> f32 {
    hardness_mohs * (0.6 + 0.4 * (edge.focus() / 0.75).min(1.0))
}

fn dig_rate(
    archetype: ToolArchetype,
    mass_kg: f32,
    edge: &Edge,
    hardness: f32,
    has_handle: bool,
) -> f32 {
    // A light head lacks momentum; a heavy one tires the arm.
    let swing = (mass_kg / REFERENCE_MASS_KG).sqrt().clamp(0.3, 1.5);
    let lever = if has_handle { 1.0 } else { 0.6 };
    let base = if archetype == ToolArchetype::Shovel {
        // Scooping needs a blade, not a hard edge.
        SCOOP_RATE_KG_S
    } else {
        let bite = 0.4 + 0.6 * edge.focus();
        CUT_RATE_KG_S * bite * (0.5 + 0.5 * hardness / REFERENCE_HARDNESS_MOHS)
    };
    base * swing * lever
}

/// Work until failure: the elastic energy the neck and the head take per blow, in series, over
/// the rated blows.
fn durability(
    grid: &MicroGrid,
    registry: &MaterialRegistry,
    whole: &Part,
    head: &Part,
    handle: Option<&Part>,
) -> f32 {
    let strengths: Vec<f64> = registry
        .iter()
        .map(|(_, m)| m.strength.map_or(0.0, |s| f64::from(s.tensile_pa)))
        .collect();
    let tensile_pa = |c: &[u8; 3]| {
        grid.get((c[0], c[1], c[2]))
            .and_then(|m| strengths.get(m.index()).copied())
            .unwrap_or(0.0)
    };
    // The neck lies between the middles of head and handle, or in the inner half of a bare
    // piece.
    let (axis, from, to) = match handle {
        Some(h) => {
            let axis = handle_axis(head, h);
            (axis, h.middle(axis), head.middle(axis))
        }
        None => {
            let axis = Part::axis_by(|a| whole.extent(a) as f32);
            let quarter = 0.25 * whole.extent(axis) as f32;
            let (lo, hi) = (f32::from(whole.lo[axis]), f32::from(whole.hi[axis]));
            (axis, lo + quarter, hi - quarter)
        }
    };
    // Strength of every slice across the axis, Pa x cells.
    let mut slices = [0.0f64; MICRO_DIM];
    for c in &whole.cells {
        slices[usize::from(c[axis])] += tensile_pa(c);
    }
    let (lo, hi) = (from.min(to).floor() as usize, from.max(to).ceil() as usize);
    let neck = slices[lo..=hi.min(MICRO_DIM - 1)]
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let blow_j = |pa_cells: f64| pa_cells * CELL_M3 * FAILURE_STRAIN;
    let (neck_j, head_j) = (
        blow_j(neck),
        blow_j(head.cells.iter().map(tensile_pa).sum::<f64>()),
    );
    if neck_j <= 0.0 || head_j <= 0.0 {
        return 0.0;
    }
    (RATED_BLOWS * neck_j * head_j / (neck_j + head_j)) as f32
}
