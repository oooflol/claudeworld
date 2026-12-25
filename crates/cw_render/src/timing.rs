//! GPU pass timing with timestamp queries and a small ring of read-back buffers, so reading
//! results never stalls the frame.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};

/// Query slots written per frame. The ray marcher uses the first ten: begin/end of the primary,
/// shadow, lighting and TAA (resolve + present) passes, then of the smoke passes (only valid when
/// they ran). The smooth renderer uses all thirty, see [`GpuTimer::record_smooth`].
pub const QUERY_COUNT: u32 = 32;
const _: () = assert!(
    smooth_slots::PRECIP + 2 <= QUERY_COUNT,
    "the precipitation slots must fit the query set"
);

/// Smooth renderer query layout: begin/end pairs of the three shadow cascades (slots 0 to 5), the
/// opaque main pass, the water pass, the smoke pass, the TAAU resolve + tonemap passes, the
/// atmosphere LUT passes, the auto exposure passes, GTAO, the composite, the two cloud passes, the
/// hydro surface bake and the ambient particles.
pub mod smooth_slots {
    /// First slot of cascade `i` (its end is the next slot).
    pub const fn cascade(i: u32) -> u32 {
        2 * i
    }
    /// Opaque main pass begin.
    pub const MAIN: u32 = 6;
    /// Water pass begin.
    pub const WATER: u32 = 8;
    /// Smoke pass begin.
    pub const SMOKE: u32 = 10;
    /// Resolve (TAAU + tonemap + CAS) begin.
    pub const RESOLVE: u32 = 12;
    /// Atmosphere compute passes (sky view, aerial perspective, sky SH) begin.
    pub const ATMOS: u32 = 14;
    /// Auto exposure compute passes begin.
    pub const EXPOSURE: u32 = 16;
    /// Half-resolution GTAO compute pass begin.
    pub const GTAO: u32 = 18;
    /// Contact shadow, ambient occlusion and aerial perspective composite pass begin.
    pub const COMPOSITE: u32 = 20;
    /// Cloud compute pass begin (cloudy sky dome, cloud shadow map when due, quarter resolution
    /// march and reconstruction, sky spherical harmonics).
    pub const CLOUDS: u32 = 22;
    /// Cloud composite pass (full resolution blend over the opaque frame) begin.
    pub const CLOUD_COMPOSITE: u32 = 24;
    /// Hydro surface bake (soil wetness and turbidity for the water look, 4 Hz) begin; billed to
    /// the water.
    pub const HYDRO_SURFACE: u32 = 26;
    /// Ambient particle pass (pollen, falling leaves, fireflies) begin.
    pub const AMBIENT: u32 = 28;
    /// Precipitation pass (rain streaks, snowflakes) begin.
    pub const PRECIP: u32 = 30;
}
const RING: usize = 8;
const IDLE: u8 = 0;
const RECORDED: u8 = 1;
const MAPPING: u8 = 2;
const READY: u8 = 3;

/// GPU time of one frame in milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuTimings {
    /// First pass begin to last pass end.
    pub total_ms: f32,
    /// Primary ray pass (smooth renderer: opaque terrain, far clipmap, trees, cover, boxes).
    pub primary_ms: f32,
    /// Sun shadow pass (smooth renderer: the cascades redrawn this frame, cached ones excluded).
    pub shadow_ms: f32,
    /// Lighting pass (smooth renderer: water and smoke).
    pub lighting_ms: f32,
    /// Temporal resolve and present pass (TAA / upscale, writes the swapchain; smooth renderer:
    /// TAAU, tonemap and sharpen).
    pub taa_ms: f32,
    /// Smoke passes (sweep, sun visibility, march, composite); 0 when the smoke is not drawn.
    pub smoke_ms: f32,
    /// Smooth renderer: atmosphere LUTs (sky view, aerial perspective, sky SH) and auto
    /// exposure; 0 for the ray marcher.
    pub atmos_ms: f32,
    /// Smooth renderer: GTAO plus the contact shadow and fog composite; 0 for the ray marcher.
    pub ao_ms: f32,
    /// Smooth renderer: the volumetric clouds (compute pass and composite); 0 for the ray
    /// marcher.
    pub cloud_ms: f32,
    /// Smooth renderer: the water pass and the hydro surface bake it reads (`lighting_ms` is
    /// water plus smoke); 0 for the ray marcher.
    pub water_ms: f32,
    /// Smooth renderer: the ambient particles (pollen, falling leaves, fireflies); 0 when none
    /// are drawn and for the ray marcher.
    pub ambient_ms: f32,
    /// Smooth renderer: the rain streaks and snowflakes; 0 when nothing falls and for the ray
    /// marcher.
    pub precip_ms: f32,
    /// Smooth renderer: idle time between timed passes (`total_ms` minus the passes). Foreign
    /// queue work submitted between the frame's passes (a GPU simulation tick) lands here
    /// instead of in the next pass; 0 for the ray marcher.
    pub gap_ms: f32,
}

struct Slot {
    buffer: wgpu::Buffer,
    state: Arc<AtomicU8>,
    /// The smoke passes ran in the frame this slot holds.
    smoke: Arc<AtomicU8>,
    /// Smooth layout: bit `n` set when query slot `n` was written (0: ray marcher layout).
    written: Arc<AtomicU32>,
}

/// Timestamp query set plus read-back ring.
pub struct GpuTimer {
    /// The query set passes write their timestamps to.
    pub query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    slots: Vec<Slot>,
    period_ns: f32,
    frame: usize,
    recorded: Option<usize>,
    latest: Option<GpuTimings>,
    fresh: Vec<GpuTimings>,
}

const BYTES: u64 = QUERY_COUNT as u64 * 8;

impl GpuTimer {
    /// Creates the timer. Requires `Features::TIMESTAMP_QUERY` on the device.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("frame timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: QUERY_COUNT,
        });
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("timestamp resolve"),
            size: BYTES,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let slots = (0..RING)
            .map(|_| Slot {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("timestamp readback"),
                    size: BYTES,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                state: Arc::new(AtomicU8::new(IDLE)),
                smoke: Arc::new(AtomicU8::new(0)),
                written: Arc::new(AtomicU32::new(0)),
            })
            .collect();
        Self {
            query_set,
            resolve,
            slots,
            period_ns: queue.get_timestamp_period(),
            frame: 0,
            recorded: None,
            latest: None,
            fresh: Vec::new(),
        }
    }

    /// Records the resolve and copy for this frame (call after all timed passes, before submit).
    pub fn record(&mut self, encoder: &mut wgpu::CommandEncoder, smoke_ran: bool) {
        self.record_with(encoder, smoke_ran, 0);
    }

    /// Like [`GpuTimer::record`] for the smooth renderer's slot layout ([`smooth_slots`]).
    /// `written` has bit `n` set for every query slot a pass wrote this frame; cached cascades
    /// and absent water or smoke passes leave their bits clear and so contribute nothing.
    pub fn record_smooth(&mut self, encoder: &mut wgpu::CommandEncoder, written: u32) {
        self.record_with(encoder, false, written.max(1));
    }

    fn record_with(&mut self, encoder: &mut wgpu::CommandEncoder, smoke_ran: bool, written: u32) {
        let idx = self.frame % RING;
        self.frame += 1;
        let slot = &self.slots[idx];
        if slot.state.load(Ordering::Acquire) != IDLE {
            return; // the ring is still busy; skip this frame's readback
        }
        encoder.resolve_query_set(&self.query_set, 0..QUERY_COUNT, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &slot.buffer, 0, BYTES);
        slot.smoke.store(u8::from(smoke_ran), Ordering::Release);
        slot.written.store(written, Ordering::Release);
        slot.state.store(RECORDED, Ordering::Release);
        self.recorded = Some(idx);
    }

    /// Call after `queue.submit`: starts mapping the new readback and collects finished ones.
    pub fn after_submit(&mut self, device: &wgpu::Device) {
        if let Some(idx) = self.recorded.take() {
            let slot = &self.slots[idx];
            slot.state.store(MAPPING, Ordering::Release);
            let state = slot.state.clone();
            slot.buffer
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    state.store(if result.is_ok() { READY } else { IDLE }, Ordering::Release);
                });
        }
        let _ = device.poll(wgpu::PollType::Poll);
        for slot in &self.slots {
            if slot.state.load(Ordering::Acquire) != READY {
                continue;
            }
            {
                let data = slot.buffer.slice(..).get_mapped_range();
                let ts: &[u64] = bytemuck::cast_slice(&data);
                let ms =
                    |a: usize, b: usize| ts[b].saturating_sub(ts[a]) as f32 * self.period_ns * 1e-6;
                let written = slot.written.load(Ordering::Acquire);
                if written != 0 {
                    let timings = smooth_timings(ts, written, self.period_ns);
                    self.latest = Some(timings);
                    self.fresh.push(timings);
                    drop(data);
                    slot.buffer.unmap();
                    slot.state.store(IDLE, Ordering::Release);
                    continue;
                }
                let smoke_ms = if slot.smoke.load(Ordering::Acquire) != 0 {
                    ms(8, 9)
                } else {
                    0.0
                };
                let timings = GpuTimings {
                    total_ms: ms(0, 7),
                    primary_ms: ms(0, 1),
                    shadow_ms: ms(2, 3),
                    lighting_ms: ms(4, 5),
                    smoke_ms,
                    // Render-pass timestamps are not reliable on Metal (the begin stamp can precede
                    // earlier compute passes), so the resolve + present pass is the remainder.
                    taa_ms: (ms(0, 7) - ms(0, 1) - ms(2, 3) - ms(4, 5) - smoke_ms).max(0.0),
                    atmos_ms: 0.0,
                    ao_ms: 0.0,
                    cloud_ms: 0.0,
                    water_ms: 0.0,
                    ambient_ms: 0.0,
                    precip_ms: 0.0,
                    gap_ms: 0.0,
                };
                self.latest = Some(timings);
                self.fresh.push(timings);
            }
            slot.buffer.unmap();
            slot.state.store(IDLE, Ordering::Release);
        }
    }

    /// The most recent completed measurement.
    pub fn latest(&self) -> Option<GpuTimings> {
        self.latest
    }

    /// Drains measurements that completed since the last call (each counted once).
    pub fn drain_fresh(&mut self) -> Vec<GpuTimings> {
        std::mem::take(&mut self.fresh)
    }
}

/// Folds the timestamps of one smooth frame into [`GpuTimings`]. Only passes whose bits are set in
/// `written` count, so a cached shadow cascade never adds a stale interval.
///
/// Each pass is billed its own interval `e - b`. On a tile-based GPU a pass's begin stamp can
/// precede the end of the pass before it (vertex work overlaps the previous fragment work); the
/// overlap is billed once, to the earlier pass, so a pass is charged from `max(b, prev_end)`.
/// Idle time between passes (`b - prev_end > 0`) is not any pass's cost: it goes to `gap_ms`,
/// where queue work submitted between the frame's passes shows up. Parts plus gap add up to the
/// total.
fn smooth_timings(ts: &[u64], written: u32, period_ns: f32) -> GpuTimings {
    let ms = |ticks: u64| ticks as f32 * period_ns * 1e-6;
    // Passes in submission order: (first query slot, bucket).
    let order = [
        (smooth_slots::cascade(0), 0),
        (smooth_slots::cascade(1), 0),
        (smooth_slots::cascade(2), 0),
        (smooth_slots::ATMOS, 5),
        (smooth_slots::HYDRO_SURFACE, 2),
        (smooth_slots::CLOUDS, 7),
        (smooth_slots::MAIN, 1),
        (smooth_slots::GTAO, 6),
        (smooth_slots::COMPOSITE, 6),
        (smooth_slots::CLOUD_COMPOSITE, 7),
        (smooth_slots::WATER, 2),
        (smooth_slots::SMOKE, 3),
        (smooth_slots::AMBIENT, 8),
        (smooth_slots::PRECIP, 9),
        (smooth_slots::EXPOSURE, 5),
        (smooth_slots::RESOLVE, 4),
    ];
    let mut parts = [0u64; 10];
    let mut gap = 0u64;
    let mut first: Option<u64> = None;
    let mut prev_end = 0u64;
    for (begin, bucket) in order {
        let both = 0b11u32 << begin;
        if written & both != both {
            continue;
        }
        let (b, e) = (ts[begin as usize], ts[begin as usize + 1]);
        let from = if first.is_none() {
            b
        } else {
            gap += b.saturating_sub(prev_end);
            b.max(prev_end)
        };
        first.get_or_insert(b);
        parts[bucket] += e.saturating_sub(from);
        prev_end = prev_end.max(e);
    }
    GpuTimings {
        total_ms: ms(prev_end.saturating_sub(first.unwrap_or(prev_end))),
        shadow_ms: ms(parts[0]),
        primary_ms: ms(parts[1]),
        lighting_ms: ms(parts[2] + parts[3]),
        smoke_ms: ms(parts[3]),
        taa_ms: ms(parts[4]),
        atmos_ms: ms(parts[5]),
        ao_ms: ms(parts[6]),
        cloud_ms: ms(parts[7]),
        water_ms: ms(parts[2]),
        ambient_ms: ms(parts[8]),
        precip_ms: ms(parts[9]),
        gap_ms: ms(gap),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Timestamps (ticks = ns with period 1e6, so 1 tick = 1 ms) for the given (slot, b, e).
    fn stamps(passes: &[(u32, u64, u64)]) -> (Vec<u64>, u32) {
        let mut ts = vec![0u64; QUERY_COUNT as usize];
        let mut written = 0u32;
        for &(slot, b, e) in passes {
            ts[slot as usize] = b;
            ts[slot as usize + 1] = e;
            written |= 0b11 << slot;
        }
        (ts, written)
    }

    #[test]
    fn idle_time_between_passes_is_billed_to_the_gap() {
        // Shadow 0-2, a foreign 5 ms submission, main 7-17, resolve 17-19.
        let (ts, w) = stamps(&[
            (smooth_slots::cascade(0), 0, 2),
            (smooth_slots::MAIN, 7, 17),
            (smooth_slots::RESOLVE, 17, 19),
        ]);
        let t = smooth_timings(&ts, w, 1.0e6);
        assert_eq!(t.total_ms, 19.0);
        assert_eq!(t.shadow_ms, 2.0);
        assert_eq!(t.primary_ms, 10.0);
        assert_eq!(t.taa_ms, 2.0);
        assert_eq!(t.gap_ms, 5.0);
    }

    #[test]
    fn cloud_passes_are_billed_to_the_clouds() {
        // Atmosphere 0-1, clouds 1-2, main 2-10, composite 10-11, cloud composite 11-12,
        // water 12-14.
        let (ts, w) = stamps(&[
            (smooth_slots::ATMOS, 0, 1),
            (smooth_slots::CLOUDS, 1, 2),
            (smooth_slots::MAIN, 2, 10),
            (smooth_slots::COMPOSITE, 10, 11),
            (smooth_slots::CLOUD_COMPOSITE, 11, 12),
            (smooth_slots::WATER, 12, 14),
        ]);
        let t = smooth_timings(&ts, w, 1.0e6);
        assert_eq!(t.cloud_ms, 2.0);
        assert_eq!(t.water_ms, 2.0);
        assert_eq!(t.lighting_ms, 2.0);
        assert_eq!(t.atmos_ms, 1.0);
        assert_eq!(t.ao_ms, 1.0);
        assert_eq!(t.total_ms, 14.0);
    }

    #[test]
    fn the_ambient_particles_are_billed_on_their_own() {
        let (ts, w) = stamps(&[
            (smooth_slots::MAIN, 0, 8),
            (smooth_slots::SMOKE, 8, 9),
            (smooth_slots::AMBIENT, 9, 10),
            (smooth_slots::RESOLVE, 10, 12),
        ]);
        let t = smooth_timings(&ts, w, 1.0e6);
        assert_eq!(t.ambient_ms, 1.0);
        assert_eq!(t.lighting_ms, 1.0);
        assert_eq!(t.total_ms, 12.0);
    }

    #[test]
    fn the_precipitation_is_billed_on_its_own() {
        let (ts, w) = stamps(&[
            (smooth_slots::MAIN, 0, 8),
            (smooth_slots::AMBIENT, 8, 9),
            (smooth_slots::PRECIP, 9, 11),
            (smooth_slots::RESOLVE, 11, 12),
        ]);
        let t = smooth_timings(&ts, w, 1.0e6);
        assert_eq!((t.ambient_ms, t.precip_ms), (1.0, 2.0));
        assert_eq!(t.total_ms, 12.0);
    }

    #[test]
    fn overlapping_passes_are_billed_once() {
        // Main begins (vertex work) 1 ms before the shadow ends.
        let (ts, w) = stamps(&[
            (smooth_slots::cascade(0), 0, 3),
            (smooth_slots::MAIN, 2, 10),
        ]);
        let t = smooth_timings(&ts, w, 1.0e6);
        assert_eq!((t.shadow_ms, t.primary_ms, t.gap_ms), (3.0, 7.0, 0.0));
        let sum = t.shadow_ms + t.primary_ms + t.gap_ms;
        assert_eq!(sum, t.total_ms);
    }
}
