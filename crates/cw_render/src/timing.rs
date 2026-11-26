//! GPU pass timing with timestamp queries and a small ring of read-back buffers, so reading
//! results never stalls the frame.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

/// Query slots written per frame: begin/end of the primary, shadow, lighting and TAA (resolve +
/// present) passes, then of the smoke passes (only valid when they ran).
pub const QUERY_COUNT: u32 = 10;
const RING: usize = 4;
const IDLE: u8 = 0;
const RECORDED: u8 = 1;
const MAPPING: u8 = 2;
const READY: u8 = 3;

/// GPU time of one frame in milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuTimings {
    /// First pass begin to last pass end.
    pub total_ms: f32,
    /// Primary ray pass.
    pub primary_ms: f32,
    /// Sun shadow pass.
    pub shadow_ms: f32,
    /// Lighting pass.
    pub lighting_ms: f32,
    /// Temporal resolve and present pass (TAA / upscale, writes the swapchain).
    pub taa_ms: f32,
    /// Smoke passes (sweep, sun visibility, march, composite); 0 when the smoke is not drawn.
    pub smoke_ms: f32,
}

struct Slot {
    buffer: wgpu::Buffer,
    state: Arc<AtomicU8>,
    /// The smoke passes ran in the frame this slot holds.
    smoke: Arc<AtomicU8>,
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
        let idx = self.frame % RING;
        self.frame += 1;
        let slot = &self.slots[idx];
        if slot.state.load(Ordering::Acquire) != IDLE {
            return; // the ring is still busy; skip this frame's readback
        }
        encoder.resolve_query_set(&self.query_set, 0..QUERY_COUNT, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &slot.buffer, 0, BYTES);
        slot.smoke.store(u8::from(smoke_ran), Ordering::Release);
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
