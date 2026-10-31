//! The scripted edit list.
//!
//! One command per line, `#` starts a comment, blank lines are ignored. Every command starts
//! with the tick before which it is applied:
//!
//! ```text
//! 0  sphere X_M Y_M Z_M RADIUS_M MATERIAL     # edit_sphere (metres); `air` digs
//! 0  box X0 Y0 Z0 X1 Y1 Z1 MATERIAL           # fill_box (voxel coordinates, max exclusive)
//! 5  set X Y Z MATERIAL                        # one voxel (voxel coordinates)
//! 0  pour X_M Y_M Z_M RATE_KG_S TICKS MATERIAL # a granular stream (`SimEvent::PourStream`)
//! ```

use anyhow::{Context, Result, anyhow, bail};
use cw_core::coords::VoxelPos;
use cw_core::glam::Vec3;
use cw_core::ids::MaterialId;
use cw_data::MaterialRegistry;
use cw_sim::{SimEvent, VoxelBox};
use cw_voxel::{Voxel, VoxelWorld};

/// One parsed edit.
#[derive(Clone, Debug, PartialEq)]
pub enum Edit {
    /// Replace everything inside a sphere (metres).
    Sphere {
        /// Centre in metres.
        center_m: Vec3,
        /// Radius in metres.
        radius_m: f32,
        /// New material.
        material: MaterialId,
    },
    /// Fill a voxel box.
    Fill {
        /// Inclusive corner.
        min: VoxelPos,
        /// Exclusive corner.
        max: VoxelPos,
        /// New material.
        material: MaterialId,
    },
    /// Pour a granular material from a point for a number of ticks.
    Pour {
        /// Release point in metres.
        pos_m: Vec3,
        /// Mass flow in kg/s.
        rate_kg_s: f32,
        /// Duration in ticks.
        ticks: u16,
        /// Material poured.
        material: MaterialId,
    },
    /// Set one voxel.
    Set {
        /// Position.
        pos: VoxelPos,
        /// New material.
        material: MaterialId,
    },
}

/// An edit with the tick before which it applies.
#[derive(Clone, Debug, PartialEq)]
pub struct Scripted {
    /// Tick index.
    pub tick: u64,
    /// The edit.
    pub edit: Edit,
}

fn num<T: std::str::FromStr>(tok: Option<&&str>, what: &str) -> Result<T> {
    tok.ok_or_else(|| anyhow!("missing {what}"))?
        .parse::<T>()
        .map_err(|_| anyhow!("bad {what}"))
}

fn material(tok: Option<&&str>, registry: &MaterialRegistry) -> Result<MaterialId> {
    let name = tok.ok_or_else(|| anyhow!("missing material"))?;
    registry
        .id_of(name)
        .ok_or_else(|| anyhow!("unknown material `{name}`"))
}

/// Parses a script, sorted by tick (stable for equal ticks).
pub fn parse(text: &str, registry: &MaterialRegistry) -> Result<Vec<Scripted>> {
    let mut out = Vec::new();
    for (i, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let toks: Vec<&str> = line.split_whitespace().collect();
        let parse_line = || -> Result<Scripted> {
            let tick: u64 = num(toks.first(), "tick")?;
            let args = &toks[2.min(toks.len())..];
            let edit = match toks.get(1).copied() {
                Some("sphere") => Edit::Sphere {
                    center_m: Vec3::new(
                        num(args.first(), "x")?,
                        num(args.get(1), "y")?,
                        num(args.get(2), "z")?,
                    ),
                    radius_m: num(args.get(3), "radius")?,
                    material: material(args.get(4), registry)?,
                },
                Some("box") => Edit::Fill {
                    min: VoxelPos::new(
                        num(args.first(), "x0")?,
                        num(args.get(1), "y0")?,
                        num(args.get(2), "z0")?,
                    ),
                    max: VoxelPos::new(
                        num(args.get(3), "x1")?,
                        num(args.get(4), "y1")?,
                        num(args.get(5), "z1")?,
                    ),
                    material: material(args.get(6), registry)?,
                },
                Some("set") => Edit::Set {
                    pos: VoxelPos::new(
                        num(args.first(), "x")?,
                        num(args.get(1), "y")?,
                        num(args.get(2), "z")?,
                    ),
                    material: material(args.get(3), registry)?,
                },
                Some("pour") => Edit::Pour {
                    pos_m: Vec3::new(
                        num(args.first(), "x")?,
                        num(args.get(1), "y")?,
                        num(args.get(2), "z")?,
                    ),
                    rate_kg_s: num(args.get(3), "rate")?,
                    ticks: num(args.get(4), "ticks")?,
                    material: material(args.get(5), registry)?,
                },
                Some(other) => bail!("unknown command `{other}`"),
                None => bail!("missing command"),
            };
            Ok(Scripted { tick, edit })
        };
        out.push(parse_line().with_context(|| format!("script line {}: `{line}`", i + 1))?);
    }
    out.sort_by_key(|s| s.tick);
    Ok(out)
}

/// Applies one edit to the world and returns the event the application would emit for it.
pub fn apply(edit: &Edit, world: &mut VoxelWorld) -> SimEvent {
    use cw_core::consts::VOXEL_SIZE_M;
    let (region, material) = match *edit {
        Edit::Pour {
            pos_m,
            rate_kg_s,
            ticks,
            material,
        } => {
            return SimEvent::PourStream {
                x_mm: (pos_m.x * 1000.0).round() as i32,
                y_mm: (pos_m.y * 1000.0).round() as i32,
                z_mm: (pos_m.z * 1000.0).round() as i32,
                material,
                rate_g_s: (rate_kg_s * 1000.0).round() as u32,
                duration_ticks: ticks,
            };
        }
        Edit::Sphere {
            center_m,
            radius_m,
            material,
        } => {
            let v = Voxel::from_material(material);
            world.edit_sphere(center_m, radius_m, |_, _| v);
            let r = (radius_m / VOXEL_SIZE_M).ceil() as i32 + 1;
            let c = (center_m / VOXEL_SIZE_M).floor().as_ivec3();
            (
                VoxelBox::new(
                    VoxelPos(c - cw_core::glam::IVec3::splat(r)),
                    VoxelPos(c + cw_core::glam::IVec3::splat(r + 1)),
                ),
                material,
            )
        }
        Edit::Fill { min, max, material } => {
            world.fill_box(min, max, Voxel::from_material(material));
            (VoxelBox::new(min, max), material)
        }
        Edit::Set { pos, material } => {
            world.set(pos, Voxel::from_material(material));
            (VoxelBox::single(pos), material)
        }
    };
    if material == MaterialId::AIR {
        SimEvent::VoxelsRemoved { region }
    } else {
        SimEvent::VoxelsAdded { region }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_sorts() {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        let text = "5 set 1 2 3 sand\n# c\n0 sphere 1.0 2.0 3.0 0.5 air  # dig\n0 box 0 0 0 4 4 4 granite\n";
        let s = parse(text, &reg).expect("parse");
        assert_eq!(s.len(), 3);
        assert_eq!(s[0].tick, 0);
        assert!(matches!(s[0].edit, Edit::Sphere { .. }));
        assert!(matches!(s[1].edit, Edit::Fill { .. }));
        assert_eq!(s[2].tick, 5);
    }

    #[test]
    fn rejects_bad_lines() {
        let reg = MaterialRegistry::load_bundled().expect("materials");
        for bad in [
            "0 sphere 1 2 3 0.5 unobtainium",
            "x set 1 2 3 sand",
            "0 zap",
            "0 set 1 2",
            "0 pour 1 2 3 10 20",
        ] {
            assert!(parse(bad, &reg).is_err(), "{bad}");
        }
    }
}
