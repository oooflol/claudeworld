//! Colour and brightness of incandescence: Planck's law integrated against the CIE 1931
//! colour matching functions (the multi-lobe Gaussian fit of Wyman, Sloan and Shirley 2013),
//! converted to linear sRGB. A body glows deep cherry red near 900 K, orange-amber at 1600 K
//! and warm white-gold above 2300 K.

/// Below this a solid gives off no visible light (the Draper point, 798 K).
pub const GLOW_FROM_K: f32 = 798.0;
/// The glow fades in over this span above [`GLOW_FROM_K`], K.
const GLOW_FADE_K: f32 = 100.0;
/// Reference temperature of the glow brightness (a carbon filament at full glow), K.
pub const GLOW_REFERENCE_K: f32 = 2300.0;
/// Exponent compressing the enormous range of incandescent luminance (it grows about 10^7 times
/// from 900 K to 2300 K) into what an adapted eye sees: dull red embers remain visible at
/// night next to a white-hot filament.
const GLOW_COMPRESSION: f64 = 0.35;
/// Second radiation constant `h c / k`, m K.
const C2_M_K: f64 = 1.438_776_877e-2;
/// Wavelength samples of the visible spectrum, nm (380 to 780 in 5 nm steps).
const LAMBDA_START_NM: f64 = 380.0;
const LAMBDA_STEP_NM: f64 = 5.0;
const LAMBDA_SAMPLES: usize = 81;

fn lobe(l: f64, mu: f64, s_lo: f64, s_hi: f64) -> f64 {
    let s = if l < mu { s_lo } else { s_hi };
    let t = (l - mu) / s;
    (-0.5 * t * t).exp()
}

/// CIE 1931 2 degree colour matching functions at `l` nm (Wyman et al. 2013, multi-lobe fit).
fn cie_xyz(l: f64) -> [f64; 3] {
    [
        1.056 * lobe(l, 599.8, 37.9, 31.0) + 0.362 * lobe(l, 442.0, 16.0, 26.7)
            - 0.065 * lobe(l, 501.1, 20.4, 26.2),
        0.821 * lobe(l, 568.8, 46.9, 40.5) + 0.286 * lobe(l, 530.9, 16.3, 31.1),
        1.217 * lobe(l, 437.0, 11.8, 36.0) + 0.681 * lobe(l, 459.0, 26.0, 13.8),
    ]
}

/// CIE XYZ of a black body at `temp_k`, in arbitrary but consistent units (Planck's law
/// without its constant factor).
fn planck_xyz(temp_k: f64) -> [f64; 3] {
    let mut xyz = [0.0; 3];
    for i in 0..LAMBDA_SAMPLES {
        let l_nm = LAMBDA_START_NM + LAMBDA_STEP_NM * i as f64;
        let l_m = l_nm * 1e-9;
        let x = C2_M_K / (l_m * temp_k);
        // Scaled by 1e-30 so the numbers stay near one (lambda^-5 of 500 nm is 3e31).
        let b = 1.0 / ((l_m * 1e6).powi(5) * x.exp_m1());
        let c = cie_xyz(l_nm);
        for k in 0..3 {
            xyz[k] += b * c[k];
        }
    }
    xyz
}

fn xyz_to_linear_srgb(c: [f64; 3]) -> [f64; 3] {
    [
        3.2406 * c[0] - 1.5372 * c[1] - 0.4986 * c[2],
        -0.9689 * c[0] + 1.8758 * c[1] + 0.0415 * c[2],
        0.0557 * c[0] - 0.2040 * c[1] + 1.0570 * c[2],
    ]
}

/// Linear sRGB colour of a black body at `temp_k`, scaled to unit luminance (out-of-gamut
/// negative channels clipped). Black for temperatures that are not positive.
pub fn blackbody_rgb(temp_k: f32) -> [f32; 3] {
    if !(temp_k.is_finite() && temp_k > 0.0) {
        return [0.0; 3];
    }
    let xyz = planck_xyz(f64::from(temp_k));
    let rgb = xyz_to_linear_srgb(xyz).map(|c| c.max(0.0));
    let y = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    if y <= 0.0 {
        return [0.0; 3];
    }
    rgb.map(|c| (c / y) as f32)
}

/// Relative brightness of incandescence at `temp_k`: 0 below the Draper point, fading in over
/// 100 K, then the visible luminance of Planck's law relative to [`GLOW_REFERENCE_K`],
/// compressed (1 at the reference).
pub fn glow_brightness(temp_k: f32) -> f32 {
    if !(temp_k.is_finite() && temp_k > GLOW_FROM_K) {
        return 0.0;
    }
    let fade = ((temp_k - GLOW_FROM_K) / GLOW_FADE_K).clamp(0.0, 1.0);
    let y = planck_xyz(f64::from(temp_k))[1];
    let y_ref = planck_xyz(f64::from(GLOW_REFERENCE_K))[1];
    (fade as f64 * (y / y_ref).powf(GLOW_COMPRESSION)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incandescence_goes_from_cherry_red_to_white_gold() {
        let red = blackbody_rgb(900.0);
        let amber = blackbody_rgb(1600.0);
        let gold = blackbody_rgb(2400.0);
        let d65ish = blackbody_rgb(6500.0);
        assert!(red[0] > 20.0 * red[1].max(1e-3) && red[2] < 1e-3, "{red:?}");
        assert!(
            amber[0] > amber[1] && amber[1] > 3.0 * amber[2],
            "{amber:?}"
        );
        assert!(
            gold[0] > gold[1] && gold[1] > gold[2] && gold[2] > 0.08,
            "{gold:?}"
        );
        // Daylight-coloured at 6500 K: the three channels within 15 % of each other.
        let (lo, hi) = (
            d65ish.iter().copied().fold(f32::MAX, f32::min),
            d65ish[0].max(d65ish[2]),
        );
        assert!(hi / lo < 1.15, "{d65ish:?}");
        assert_eq!(blackbody_rgb(0.0), [0.0; 3]);
        assert_eq!(blackbody_rgb(f32::NAN), [0.0; 3]);
    }

    #[test]
    fn glow_brightness_starts_at_the_draper_point_and_rises() {
        assert_eq!(glow_brightness(293.0), 0.0);
        assert_eq!(glow_brightness(GLOW_FROM_K), 0.0);
        assert!((glow_brightness(GLOW_REFERENCE_K) - 1.0).abs() < 1e-5);
        let mut prev = 0.0;
        for t in (800..3200).step_by(50) {
            let b = glow_brightness(t as f32);
            assert!(b > prev, "{t} K: {b} after {prev}");
            prev = b;
        }
        // Embers stay visible next to the filament, but much dimmer.
        let ember = glow_brightness(900.0);
        assert!(ember > 0.001 && ember < 0.05, "{ember}");
    }
}
