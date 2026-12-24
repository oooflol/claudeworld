//! Errors of the micro-voxel grid, compiler and blueprints.

use crate::micro_grid::CellPos;
use thiserror::Error;

/// An invalid edit of a [`crate::MicroGrid`].
#[derive(Clone, Debug, PartialEq, Error)]
pub enum GridError {
    /// The cell edge is not finite and positive.
    #[error("cell size must be finite and positive, got {0} m")]
    BadCellSize(f32),
    /// A position outside `0..32` on some axis.
    #[error("cell {0:?} is outside the 32^3 grid")]
    OutOfGrid(CellPos),
    /// No port has this id.
    #[error("no port with id {0}")]
    NoSuchPort(u32),
    /// A terminal must be an occupied cell.
    #[error("terminal cell {0:?} is empty")]
    EmptyTerminal(CellPos),
    /// More than [`crate::MAX_PORTS`] ports.
    #[error("a component has at most {} ports", crate::MAX_PORTS)]
    TooManyPorts,
}

/// The compiler could not reduce a grid.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum CompileError {
    /// A cell names a material the registry does not have.
    #[error("cell {0:?} has a material that is not in the registry")]
    UnknownMaterial(CellPos),
    /// A port terminal is not a conductor.
    #[error("terminal {cell:?} of port `{port}` is not a conductor")]
    InsulatingTerminal {
        /// Name of the port.
        port: String,
        /// The terminal cell.
        cell: CellPos,
    },
    /// A port has no terminal cells.
    #[error("port `{0}` has no terminal cells")]
    EmptyPort(String),
    /// The conjugate gradient solve did not converge.
    #[error(
        "nodal solve did not converge after {iterations} iterations (relative residual {residual:e})"
    )]
    NotConverged {
        /// Iterations run.
        iterations: usize,
        /// Relative residual reached.
        residual: f64,
    },
}

/// A starter blueprint needs a kind of material the registry does not have.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum BlueprintError {
    /// No material has the property the blueprint looks for.
    #[error("no material in the registry is {0}")]
    MissingMaterial(&'static str),
    /// Building the grid failed (a bug in the blueprint).
    #[error(transparent)]
    Grid(#[from] GridError),
}
