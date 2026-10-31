//! Stable soils: the dry infinite-slope factor of safety of a generated soil column.
//!
//! A soil mantle of uniform slope angle `beta` slides along a plane parallel to the surface at
//! depth `z` when the shear stress on the plane exceeds its strength (Mohr-Coulomb, no
//! seepage, so the **dry** case; Lambe and Whitman, *Soil Mechanics*, ch. 14):
//!
//! ```text
//!        c + gamma z cos^2(beta) tan(phi)         c (1 + T^2)     tan(phi)
//! FS  =  --------------------------------   =  -------------- + ----------     T = tan(beta)
//!              gamma z sin(beta) cos(beta)        gamma z T           T
//! ```
//!
//! with the dry cohesion `c` and angle of repose `phi` of the material at the plane and the unit
//! weight `gamma = rho g` of the soil above it (thickness-weighted mean over the layers). The
//! generator evaluates this for the bottom of every layer of a column (the soil-rock contact
//! takes the strength of the lowest layer) and keeps the largest soil thickness for which every
//! plane has `FS >= FS_min`. The cohesion term shrinks as the soil thickens, so a cohesive
//! mantle is thinned until it holds; a cohesionless one (`c = 0`) has `FS = tan(phi) / T`
//! independent of thickness and is removed where `T > tan(phi) / FS_min`, exposing the rock.

/// Gravity in m/s^2 (same value as `cw_physics::GRAVITY_M_S2`).
pub const GRAVITY_M_S2: f32 = 9.81;

/// Slopes flatter than this (rise over run) are always stable.
const MIN_SLOPE: f32 = 1e-3;

/// Strength of one granular material as the stability check needs it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoilProps {
    /// Dry cohesion in pascals.
    pub cohesion_pa: f32,
    /// Tangent of the angle of repose.
    pub tan_phi: f32,
    /// Unit weight `rho g` in N/m^3.
    pub unit_weight_n_m3: f32,
}

/// One layer of a soil column.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layer {
    /// Thickness in metres.
    pub thickness_m: f32,
    /// Strength of the layer's material.
    pub props: SoilProps,
}

/// Dry factor of safety against sliding along the plane at the bottom of `layers[plane]`, for a
/// surface slope `tan_beta` (rise over run). Thicknesses are multiplied by `scale`.
pub fn factor_of_safety(layers: &[Layer], plane: usize, tan_beta: f32, scale: f32) -> f32 {
    if tan_beta < MIN_SLOPE {
        return f32::INFINITY;
    }
    let (mut z, mut weight) = (0.0f32, 0.0f32);
    for l in &layers[..=plane] {
        z += l.thickness_m;
        weight += l.thickness_m * l.props.unit_weight_n_m3;
    }
    let z = z * scale;
    if z <= 0.0 {
        return f32::INFINITY;
    }
    let gamma = weight / (z / scale);
    let p = layers[plane].props;
    p.cohesion_pa * (1.0 + tan_beta * tan_beta) / (gamma * z * tan_beta) + p.tan_phi / tan_beta
}

/// Chooses how much of the soil to keep: `(layers, scale)` such that the first `layers` layers,
/// each scaled in thickness by `scale` in `[0, 1]`, have a factor of safety of at least
/// `fs_min` at every layer boundary. Among the possibilities the one with the thickest soil
/// wins (more layers on ties). `(0, 0.0)` means bare rock.
pub fn stable_stack(layers: &[Layer], tan_beta: f32, fs_min: f32) -> (usize, f32) {
    if layers.is_empty() {
        return (0, 0.0);
    }
    if tan_beta < MIN_SLOPE {
        return (layers.len(), 1.0);
    }
    let mut best = (0usize, 0.0f32);
    let mut best_thickness = 0.0f32;
    let mut scale_limit = 1.0f32;
    let mut z = 0.0f32;
    let mut weight = 0.0f32;
    for (i, l) in layers.iter().enumerate() {
        z += l.thickness_m;
        weight += l.thickness_m * l.props.unit_weight_n_m3;
        let gamma = weight / z;
        let p = l.props;
        // Largest scale for which this plane holds: c (1 + T^2) / (gamma z t T) + tan(phi) / T >= fs.
        let need = fs_min - p.tan_phi / tan_beta;
        let plane_limit = if need <= 0.0 {
            1.0
        } else if p.cohesion_pa <= 0.0 {
            0.0
        } else {
            (p.cohesion_pa * (1.0 + tan_beta * tan_beta) / (gamma * z * tan_beta * need)).min(1.0)
        };
        scale_limit = scale_limit.min(plane_limit);
        let thickness = scale_limit * z;
        if thickness >= best_thickness - 1e-6 && thickness > 0.0 {
            best = (i + 1, scale_limit);
            best_thickness = thickness;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sand() -> SoilProps {
        SoilProps {
            cohesion_pa: 0.0,
            tan_phi: 34.0f32.to_radians().tan(),
            unit_weight_n_m3: 1600.0 * GRAVITY_M_S2,
        }
    }

    fn loam() -> SoilProps {
        SoilProps {
            cohesion_pa: 3000.0,
            tan_phi: 36.0f32.to_radians().tan(),
            unit_weight_n_m3: 1400.0 * GRAVITY_M_S2,
        }
    }

    fn layer(t: f32, props: SoilProps) -> Layer {
        Layer {
            thickness_m: t,
            props,
        }
    }

    #[test]
    fn cohesionless_fs_is_tan_phi_over_slope_for_any_thickness() {
        let s = [layer(0.5, sand()), layer(2.0, sand())];
        for plane in 0..2 {
            let fs = factor_of_safety(&s, plane, 0.5, 1.0);
            assert!((fs - sand().tan_phi / 0.5).abs() < 1e-5);
        }
    }

    #[test]
    fn cohesion_term_matches_the_closed_form() {
        // 1 m of loam on 30 degrees: FS = c / (gamma z sin cos) + tan(phi) / tan(beta).
        let beta = 30.0f32.to_radians();
        let l = [layer(1.0, loam())];
        let fs = factor_of_safety(&l, 0, beta.tan(), 1.0);
        let gamma = 1400.0 * GRAVITY_M_S2;
        let want = 3000.0 / (gamma * beta.sin() * beta.cos()) + loam().tan_phi / beta.tan();
        assert!((fs - want).abs() < 1e-4, "{fs} vs {want}");
    }

    #[test]
    fn sand_survives_below_repose_over_margin_and_vanishes_above() {
        let s = [layer(1.0, sand())];
        let limit = sand().tan_phi / 1.2;
        assert_eq!(stable_stack(&s, limit * 0.99, 1.2), (1, 1.0));
        assert_eq!(stable_stack(&s, limit * 1.01, 1.2), (0, 0.0));
    }

    #[test]
    fn cohesive_soil_is_thinned_until_it_holds() {
        let s = [layer(3.0, loam())];
        let t = 1.2; // 50 degrees, steeper than the angle of repose over the margin
        let (n, scale) = stable_stack(&s, t, 1.2);
        assert_eq!(n, 1);
        assert!(scale > 0.0 && scale < 1.0, "{scale}");
        let fs = factor_of_safety(&s, 0, t, scale);
        assert!((fs - 1.2).abs() < 1e-3, "{fs}");
    }

    #[test]
    fn a_weak_lower_layer_is_dropped() {
        let s = [layer(0.4, loam()), layer(0.6, sand())];
        // Sand fails at this slope, loam alone holds.
        let (n, scale) = stable_stack(&s, 0.8, 1.2);
        assert_eq!(n, 1);
        assert!(scale > 0.9);
    }

    #[test]
    fn flat_ground_keeps_everything() {
        let s = [layer(0.4, loam()), layer(0.6, sand())];
        assert_eq!(stable_stack(&s, 0.0, 1.2), (2, 1.0));
    }
}
