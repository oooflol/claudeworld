//! Name to subsystem constructor table. Milestone tasks add their crate and one entry here.

use cw_sim::Subsystem;

/// Names accepted by [`build`], for the usage text.
pub const NAMES: &[&str] = &["granular", "structural", "hydro", "fluid3d", "atmos"];

/// Creates the subsystem called `name` with its default tick-rate divisor, `None` if unknown.
///
/// To register a subsystem add its crate to `Cargo.toml`, its name to [`NAMES`] and a line like
/// `if name == "granular" { return Some((Box::new(cw_sim_granular::Granular::new()), 1)); }`.
pub fn build(name: &str) -> Option<(Box<dyn Subsystem>, u32)> {
    if name == "granular" {
        return Some((Box::new(cw_sim_granular::Granular::new()), 1));
    }
    if name == "structural" {
        return Some((Box::new(cw_sim_structural::Structural::new().0), 1));
    }
    if name == "fluid3d" {
        // Without a hydro grid every liquid voxel is simulated. With `hydro`, list `fluid3d`
        // first: `main` connects the two.
        return Some((
            Box::new(cw_sim_fluid3d::Fluid3d::new(cw_sim_fluid3d::Fluid3dConfig::default()).0),
            1,
        ));
    }
    None
}
