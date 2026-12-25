//! The bridge from the climate to the smooth renderer's clouds: turns the cloud water of the
//! climate window ([`ClimateSnapshot`]) into the coverage map of [`CloudWeather`]. The renderer
//! never sees the climate; outside the climate window the cover is the climatology of
//! `assets/data/clouds.ron`. The clouds drift with the climate's synoptic wind, brought up to
//! the cloud layer.

use cw_data::CloudsData;
use cw_render_smooth::{CloudWeather, WEATHER_SIZE, coverage_byte};
use cw_sim_climate::{BLOCK_SIZE_M, ClimateSnapshot};

/// Edge of one weather map cell in metres (the map spans 256 x 32 m = 8.2 km).
pub const CELL_M: f64 = 32.0;
/// The map centre snaps to this grid, so a moving camera re-uploads it only every 512 m.
pub const SNAP_M: f64 = 512.0;
/// Beyond the climate window the window's mean cover fades into the climatology over this
/// distance (a cumulus field is larger than the window around the player).
pub const FADE_M: f64 = 1500.0;

/// The map centre for a camera position.
pub fn centre_for(x_m: f64, z_m: f64) -> [f64; 2] {
    [
        (x_m / SNAP_M).round() * SNAP_M,
        (z_m / SNAP_M).round() * SNAP_M,
    ]
}

/// Cloud cover of the climate around a map centre: inside the window the cloud fraction of the
/// blocks under each cell (`cloud_mm / cloud_full_mm`), mixed with the climatology by
/// `data.climate_weight`; outside it the window's mean cover fades into the climatology over
/// [`FADE_M`]. The wind is the synoptic wind at cloud height. Without a snapshot (no climate, the
/// lab) cover and wind are the climatology.
pub fn from_climate(
    data: &CloudsData,
    centre_m: [f64; 2],
    snapshot: Option<&ClimateSnapshot>,
    cloud_full_mm: f64,
) -> CloudWeather {
    let mut weather = CloudWeather::uniform(data, centre_m, CELL_M);
    let Some(s) = snapshot.filter(|s| !s.readings.is_empty() && s.blocks.0 > 0 && s.blocks.1 > 0)
    else {
        return weather;
    };
    weather.wind_m_s = crate::vegetation::cloud_wind_m_s(s.synoptic_wind_xz);
    let full_mm = cloud_full_mm.max(1e-6);
    let fraction = |mm: f32| (f64::from(mm) / full_mm).clamp(0.0, 1.0);
    let mean =
        s.readings.iter().map(|r| fraction(r.cloud_mm)).sum::<f64>() / s.readings.len() as f64;
    let lo = [
        f64::from(s.block0.0) * BLOCK_SIZE_M,
        f64::from(s.block0.1) * BLOCK_SIZE_M,
    ];
    let hi = [
        lo[0] + f64::from(s.blocks.0) * BLOCK_SIZE_M,
        lo[1] + f64::from(s.blocks.1) * BLOCK_SIZE_M,
    ];
    let clim = f64::from(data.climatology_coverage);
    let w = f64::from(data.climate_weight);
    for j in 0..WEATHER_SIZE {
        for i in 0..WEATHER_SIZE {
            let x = weather.origin_m[0] + (i as f64 + 0.5) * CELL_M;
            let z = weather.origin_m[1] + (j as f64 + 0.5) * CELL_M;
            // Distance outside the window (0 inside).
            let dx = (lo[0] - x).max(x - hi[0]).max(0.0);
            let dz = (lo[1] - z).max(z - hi[1]).max(0.0);
            let outside = dx.hypot(dz);
            let local = if outside == 0.0 {
                s.reading_at(x, z).map_or(mean, |r| fraction(r.cloud_mm))
            } else {
                mean
            };
            let reach = 1.0 - smoothstep(0.0, FADE_M, outside);
            let cover = clim + (local - clim) * w * reach;
            weather.coverage[j * WEATHER_SIZE + i] = coverage_byte(cover as f32);
        }
    }
    weather
}

fn smoothstep(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Keeps the renderer's weather map current: rebuilt when the climate ticks or the camera
/// crosses a [`SNAP_M`] cell.
#[derive(Default)]
pub struct CloudWeatherBridge {
    last: Option<(Option<u64>, [i64; 2])>,
}

impl CloudWeatherBridge {
    /// The new weather map when it changed since the last call, `None` otherwise.
    pub fn update(
        &mut self,
        data: &CloudsData,
        camera_m: (f64, f64),
        snapshot: Option<&ClimateSnapshot>,
        cloud_full_mm: f64,
    ) -> Option<CloudWeather> {
        let centre = centre_for(camera_m.0, camera_m.1);
        let key = (
            snapshot.map(|s| s.tick),
            [(centre[0] / SNAP_M) as i64, (centre[1] / SNAP_M) as i64],
        );
        if self.last == Some(key) {
            return None;
        }
        self.last = Some(key);
        Some(from_climate(data, centre, snapshot, cloud_full_mm))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cw_sim_climate::BlockReading;

    fn snapshot(cloud_mm: f32) -> ClimateSnapshot {
        let blocks = (20, 20);
        ClimateSnapshot {
            tick: 7,
            time_s: 0.0,
            game_day: 0.0,
            synoptic_wind_xz: [3.0, -1.0],
            day_of_year: 0.0,
            hour: 12.0,
            season: "spring",
            year_days: 365.0,
            window: None,
            block0: (150, 150),
            blocks,
            readings: vec![
                BlockReading {
                    cloud_mm,
                    ..BlockReading::default()
                };
                (blocks.0 * blocks.1) as usize
            ],
            ledger: Default::default(),
            stores: Default::default(),
            ambient_sea_level_k: None,
        }
    }

    fn cover_at(w: &CloudWeather, x: f64, z: f64) -> f32 {
        let i = ((x - w.origin_m[0]) / w.cell_m) as usize;
        let j = ((z - w.origin_m[1]) / w.cell_m) as usize;
        f32::from(w.coverage[j * WEATHER_SIZE + i]) / 255.0
    }

    #[test]
    fn without_a_climate_the_cover_is_the_climatology() {
        let data = CloudsData::default();
        let w = from_climate(&data, [2048.0, 2048.0], None, 1.0);
        assert_eq!(w.coverage.len(), WEATHER_SIZE * WEATHER_SIZE);
        let c = coverage_byte(data.climatology_coverage);
        assert!(w.coverage.iter().all(|&b| b == c));
        assert_eq!(w.wind_m_s, data.wind_m_s);
    }

    #[test]
    fn the_clouds_drift_with_the_synoptic_wind() {
        let s = snapshot(0.0);
        let w = from_climate(&CloudsData::default(), [2048.0, 2048.0], Some(&s), 1.0);
        // The same direction, about three times faster than at plant height.
        assert!((w.wind_m_s[1] / w.wind_m_s[0] + 1.0 / 3.0).abs() < 1.0e-5);
        assert!(
            (2.5..4.0).contains(&(w.wind_m_s[0] / 3.0)),
            "{:?}",
            w.wind_m_s
        );
    }

    #[test]
    fn an_overcast_window_raises_the_cover_and_fades_out() {
        let data = CloudsData::default();
        // Window 1920..2176 m, fully clouded.
        let s = snapshot(2.0);
        let w = from_climate(&data, [2048.0, 2048.0], Some(&s), 1.0);
        let clim = data.climatology_coverage;
        let expect = clim + (1.0 - clim) * data.climate_weight;
        assert!((cover_at(&w, 2048.0, 2048.0) - expect).abs() < 0.01);
        let near = cover_at(&w, 2048.0 + 1000.0, 2048.0);
        assert!(near < expect && near > clim, "{near}");
        let far = cover_at(&w, 2048.0 + 3000.0, 2048.0);
        assert!((far - clim).abs() < 0.01, "{far}");
    }

    #[test]
    fn the_bridge_updates_on_ticks_and_moves_only() {
        let data = CloudsData::default();
        let mut bridge = CloudWeatherBridge::default();
        let mut s = snapshot(0.0);
        assert!(
            bridge
                .update(&data, (2000.0, 2000.0), Some(&s), 1.0)
                .is_some()
        );
        assert!(
            bridge
                .update(&data, (2100.0, 2050.0), Some(&s), 1.0)
                .is_none()
        );
        s.tick += 1;
        assert!(
            bridge
                .update(&data, (2100.0, 2050.0), Some(&s), 1.0)
                .is_some()
        );
        assert!(
            bridge
                .update(&data, (2900.0, 2050.0), Some(&s), 1.0)
                .is_some()
        );
    }
}
