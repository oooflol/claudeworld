//! The cumulus cloud layer the smooth renderer draws (`assets/data/clouds.ron`): its altitude,
//! optical depth, phase function, the climatological cover used outside the climate window and
//! the prevailing wind that drifts it.
//!
//! Render only. The climate (`cw_sim_climate`) stays the authority on cloud water and sunlight;
//! these values only shape how the cloud cover it reports looks.

use crate::error::DataError;
use serde::Deserialize;
use std::path::Path;

/// The cloud layer. Every field has a default (the bundled values), so a file may set only some.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CloudsData {
    /// Altitude of the cloud base in metres (world y, above sea level).
    pub base_m: f32,
    /// Altitude of the tops of the tallest cumulus in metres (world y).
    pub top_m: f32,
    /// Extinction coefficient inside a dense cloud in 1/m.
    pub extinction_per_m: f32,
    /// Asymmetry of the forward lobe of the dual-lobe Henyey-Greenstein phase function.
    pub phase_forward_g: f32,
    /// Asymmetry of the backward lobe.
    pub phase_back_g: f32,
    /// Weight of the forward lobe (the backward lobe gets the rest).
    pub phase_forward_weight: f32,
    /// Strength of the "powder" darkening of the sunlit edges of dense cloud (0 = off).
    pub powder: f32,
    /// Multiplier of the sky light that reaches the inside of the cloud.
    pub ambient_scale: f32,
    /// Share of the sky covered by cloud where the climate has no data (outside its window).
    pub climatology_coverage: f32,
    /// Weight of the climate's own cloud cover inside its window (0 = climatology only).
    pub climate_weight: f32,
    /// Prevailing wind at cloud height (x, z) in m/s.
    pub wind_m_s: [f32; 2],
    /// Period of the base shape noise in metres (the size of one cumulus field cell).
    pub shape_scale_m: f32,
    /// Period of the erosion detail noise in metres.
    pub detail_scale_m: f32,
}

impl Default for CloudsData {
    fn default() -> Self {
        Self {
            base_m: 1200.0,
            top_m: 2600.0,
            extinction_per_m: 0.04,
            phase_forward_g: 0.8,
            phase_back_g: -0.3,
            phase_forward_weight: 0.7,
            powder: 2.0,
            ambient_scale: 1.0,
            climatology_coverage: 0.4,
            climate_weight: 0.6,
            wind_m_s: [6.0, 2.5],
            shape_scale_m: 4000.0,
            detail_scale_m: 360.0,
        }
    }
}

fn bad(message: impl Into<String>) -> DataError {
    DataError::BadClouds(message.into())
}

impl CloudsData {
    /// Parses and validates RON text (`path` is only used in error messages).
    pub fn parse(text: &str, path: &Path) -> Result<Self, DataError> {
        let data: Self = ron::from_str(text).map_err(|source| DataError::Parse {
            path: path.to_path_buf(),
            source: Box::new(source),
        })?;
        data.validate()?;
        Ok(data)
    }

    /// Loads and validates a clouds file.
    pub fn load_file(path: &Path) -> Result<Self, DataError> {
        let text = std::fs::read_to_string(path).map_err(|source| DataError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::parse(&text, path)
    }

    /// Loads `assets/data/clouds.ron`.
    pub fn load_bundled() -> Result<Self, DataError> {
        Self::load_file(&crate::assets_dir().join("data").join("clouds.ron"))
    }

    /// Checks every value against its physical range.
    pub fn validate(&self) -> Result<(), DataError> {
        let finite = [
            self.base_m,
            self.top_m,
            self.extinction_per_m,
            self.phase_forward_g,
            self.phase_back_g,
            self.phase_forward_weight,
            self.powder,
            self.ambient_scale,
            self.climatology_coverage,
            self.climate_weight,
            self.wind_m_s[0],
            self.wind_m_s[1],
            self.shape_scale_m,
            self.detail_scale_m,
        ];
        if !finite.iter().all(|v| v.is_finite()) {
            return Err(bad("every value must be finite"));
        }
        if !(self.base_m > 0.0 && self.top_m > self.base_m + 100.0) {
            return Err(bad(format!(
                "the cloud base ({} m) must be positive and at least 100 m below the top ({} m)",
                self.base_m, self.top_m
            )));
        }
        if self.extinction_per_m <= 0.0 {
            return Err(bad("extinction_per_m must be positive"));
        }
        let g_ok = |g: f32| g > -1.0 && g < 1.0;
        if !(g_ok(self.phase_forward_g) && g_ok(self.phase_back_g)) {
            return Err(bad("phase asymmetries must lie in (-1, 1)"));
        }
        let unit = |v: f32| (0.0..=1.0).contains(&v);
        if !(unit(self.phase_forward_weight)
            && unit(self.climatology_coverage)
            && unit(self.climate_weight))
        {
            return Err(bad(
                "phase_forward_weight, climatology_coverage and climate_weight must lie in [0, 1]",
            ));
        }
        if self.powder < 0.0 || self.ambient_scale < 0.0 {
            return Err(bad("powder and ambient_scale must not be negative"));
        }
        if !(self.shape_scale_m > 0.0 && self.detail_scale_m > 0.0) {
            return Err(bad("noise scales must be positive"));
        }
        Ok(())
    }

    /// Thickness of the layer in metres.
    pub fn thickness_m(&self) -> f32 {
        self.top_m - self.base_m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_clouds_parse_and_validate() {
        let c = CloudsData::load_bundled().expect("bundled clouds");
        assert_eq!(c.base_m, 1200.0);
        assert_eq!(c.top_m, 2600.0);
        assert!(c.thickness_m() > 1000.0);
    }

    #[test]
    fn missing_fields_take_their_defaults() {
        let c = CloudsData::parse("(base_m: 900.0)", Path::new("t.ron")).expect("parse");
        assert_eq!(c.base_m, 900.0);
        assert_eq!(c.top_m, CloudsData::default().top_m);
        assert!(CloudsData::default().validate().is_ok());
    }

    #[test]
    fn out_of_range_values_are_rejected() {
        let bad = |text: &str| CloudsData::parse(text, Path::new("t.ron")).is_err();
        assert!(bad("(base_m: 3000.0, top_m: 2600.0)"));
        assert!(bad("(extinction_per_m: 0.0)"));
        assert!(bad("(phase_forward_g: 1.0)"));
        assert!(bad("(climatology_coverage: 1.5)"));
        assert!(bad("(powder: -1.0)"));
        assert!(bad("(shape_scale_m: 0.0)"));
        assert!(bad("(bogus: 1.0)"));
    }
}
