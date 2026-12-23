//! [`SimSubmitQueue`]: GPU simulation ticks submitted in budgeted slices between render frames.
//!
//! A GPU simulation tick (hydro, atmosphere) is several milliseconds of small, barrier-separated
//! compute dispatches. Submitted in one go at a 20 Hz tick, it runs concurrently with whatever
//! render pass the GPU is in at the time (Metal overlaps independent command buffers) and
//! stretches that frame by its whole wall time, every third frame. The queue lets a simulation
//! cut its tick into a few command buffers and hand them over instead of submitting them; the
//! render thread then submits them right after its own frame, a budget's worth per frame.
//!
//! Ordering is unchanged: each simulation pushes to its own lane ([`SimSubmitQueue::lane`]), a
//! FIFO submitted strictly in push order under one lock, so a tick's buffers are never reordered
//! or interleaved with a later tick of the same simulation. Only the CPU-side submit time moves.
//! A simulation calls [`SimSubmitQueue::flush`] before anything that must be ordered after its
//! pending work (a `write_buffer`, an immediate submit, a wait for results); that submits its own
//! lane only, so one simulation's wait does not push another's tick into the current frame.
//! Lanes must not share GPU buffers (their relative order is not kept); a drain takes the oldest
//! buffer across lanes.
//!
//! Deferring only pays while the GPU has slack. When it is saturated the CPU runs a couple of
//! frames ahead, and a buffer submitted after a frame queues behind that frame's GPU work, so the
//! simulation's next wait for its tick gets longer. The simulations report those waits
//! ([`SimSubmitQueue::note_wait`]); when waits longer than [`LATE_WAIT`] persist (a leaky count
//! of them passes [`LATE_SCORE`]: three or four late ticks in a row, not a single stall) the
//! queue submits on push for [`BYPASS_FOR`] (as if immediate), then tries deferring again. Real
//! time wins over flat frames.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// Called right after a buffer was submitted, with its submission index (start `map_async`
/// reads of what the buffer copied, remember the index to wait for).
pub type AfterSubmit = Box<dyn FnOnce(&wgpu::SubmissionIndex) + Send>;

/// One command buffer waiting to be submitted.
struct Pending {
    /// Push order across all lanes.
    seq: u64,
    /// When it was pushed (wall clock: only when it is submitted depends on it, never what it
    /// computes).
    pushed: Instant,
    commands: wgpu::CommandBuffer,
    est_ms: f32,
    after: Option<AfterSubmit>,
}

/// A simulation that waited longer than this for its tick: the GPU has no slack (see the module
/// docs).
pub const LATE_WAIT: Duration = Duration::from_millis(2);
/// How long a deferred queue submits on push once waits stay late.
pub const BYPASS_FOR: Duration = Duration::from_secs(5);
/// The late-wait score that switches deferring off: each report decays the score by
/// [`LATE_DECAY`] and a late one adds 1.
pub const LATE_SCORE: f32 = 2.0;
/// Decay of the late-wait score per report.
const LATE_DECAY: f32 = 0.8;

/// The lanes of a deferred queue.
#[derive(Default)]
struct Lanes {
    lanes: Vec<VecDeque<Pending>>,
    next_seq: u64,
    /// Submit on push until then (a simulation waited for its tick).
    bypass_until: Option<Instant>,
    /// Times the bypass was switched on.
    bypasses: u64,
    /// Leaky count of late waits (see [`LATE_SCORE`]).
    late_score: f32,
    /// Late waits switch to submitting on push (off: always defer).
    bypass_on_late: bool,
}

impl Lanes {
    /// The lane whose front buffer was pushed first.
    fn oldest(&self) -> Option<usize> {
        self.lanes
            .iter()
            .enumerate()
            .filter_map(|(i, l)| l.front().map(|p| (p.seq, i)))
            .min()
            .map(|(_, i)| i)
    }

    fn len(&self) -> usize {
        self.lanes.iter().map(VecDeque::len).sum()
    }
}

/// What one [`SimSubmitQueue::drain`] call submitted.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DrainReport {
    /// Command buffers submitted.
    pub submitted: usize,
    /// Sum of their GPU time estimates in milliseconds.
    pub est_ms: f32,
    /// Buffers still waiting.
    pub remaining: usize,
}

/// Command buffers of GPU simulations, submitted in order either at once ([`SimSubmitQueue::immediate`])
/// or by the render thread in budgeted slices ([`SimSubmitQueue::deferred`]). Cheap to clone; the
/// clones share one queue and one lane, [`SimSubmitQueue::lane`] makes a handle to a new lane.
#[derive(Clone, Default)]
pub struct SimSubmitQueue {
    /// `None`: submit on push.
    pending: Option<Arc<Mutex<Lanes>>>,
    /// This handle's lane.
    lane: usize,
}

impl std::fmt::Debug for SimSubmitQueue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SimSubmitQueue")
            .field("deferred", &self.is_deferred())
            .field("pending", &self.len())
            .finish()
    }
}

impl SimSubmitQueue {
    /// Submits every buffer as it is pushed (headless runs, tests, tools).
    pub fn immediate() -> Self {
        Self {
            pending: None,
            lane: 0,
        }
    }

    /// Holds buffers until [`SimSubmitQueue::drain`] or [`SimSubmitQueue::flush`].
    pub fn deferred() -> Self {
        let mut lanes = Lanes {
            bypass_on_late: true,
            ..Lanes::default()
        };
        lanes.lanes.push(VecDeque::new());
        Self {
            pending: Some(Arc::new(Mutex::new(lanes))),
            lane: 0,
        }
    }

    /// A handle to a new lane of the same queue (give each simulation its own); an immediate
    /// queue stays immediate.
    pub fn lane(&self) -> Self {
        let Some(p) = &self.pending else {
            return Self::immediate();
        };
        let mut lanes = lock(p);
        lanes.lanes.push(VecDeque::new());
        Self {
            pending: Some(p.clone()),
            lane: lanes.lanes.len() - 1,
        }
    }

    /// Whether buffers wait for a drain.
    pub fn is_deferred(&self) -> bool {
        self.pending.is_some()
    }

    /// Buffers waiting to be submitted, in all lanes.
    pub fn len(&self) -> usize {
        self.pending.as_ref().map_or(0, |p| lock(p).len())
    }

    /// Summed GPU time estimate of the buffers waiting, in all lanes (ms).
    pub fn pending_est_ms(&self) -> f32 {
        self.pending.as_ref().map_or(0.0, |p| {
            lock(p)
                .lanes
                .iter()
                .flat_map(|l| l.iter().map(|b| b.est_ms))
                .sum()
        })
    }

    /// Whether no buffer is waiting.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Hands over one command buffer with its estimated GPU time; `after` runs right after it is
    /// submitted. An immediate queue submits it now (after anything still pending).
    pub fn push(
        &self,
        queue: &wgpu::Queue,
        commands: wgpu::CommandBuffer,
        est_ms: f32,
        after: Option<AfterSubmit>,
    ) {
        match &self.pending {
            Some(p) => {
                let mut lanes = lock(p);
                if lanes.bypass_until.is_some_and(|t| Instant::now() < t) {
                    // In order: what this lane still holds goes first.
                    let lane = &mut lanes.lanes[self.lane];
                    while let Some(item) = lane.pop_front() {
                        submit(queue, item);
                    }
                    submit(
                        queue,
                        Pending {
                            seq: 0,
                            pushed: Instant::now(),
                            commands,
                            est_ms,
                            after,
                        },
                    );
                    return;
                }
                let seq = lanes.next_seq;
                lanes.next_seq += 1;
                lanes.lanes[self.lane].push_back(Pending {
                    seq,
                    pushed: Instant::now(),
                    commands,
                    est_ms,
                    after,
                });
            }
            None => submit(
                queue,
                Pending {
                    seq: 0,
                    pushed: Instant::now(),
                    commands,
                    est_ms,
                    after,
                },
            ),
        }
    }

    /// Submits buffers of all lanes, oldest first, until their summed estimate would exceed
    /// `budget_ms`, but at least one, so every drain makes progress, and every buffer waiting
    /// for `max_age` or longer whatever the budget, so the GPU finishes a tick before the
    /// simulation waits for it. Call right after submitting a render frame.
    pub fn drain(&self, queue: &wgpu::Queue, budget_ms: f32, max_age: Duration) -> DrainReport {
        let Some(p) = &self.pending else {
            return DrainReport::default();
        };
        let mut lanes = lock(p);
        let mut report = DrainReport::default();
        while let Some(lane) = lanes.oldest() {
            let Some(item) = lanes.lanes[lane].pop_front() else {
                break;
            };
            let overdue = item.pushed.elapsed() >= max_age;
            if report.submitted > 0 && !overdue && report.est_ms + item.est_ms > budget_ms {
                lanes.lanes[lane].push_front(item);
                break;
            }
            report.est_ms += item.est_ms;
            report.submitted += 1;
            submit(queue, item);
        }
        report.remaining = lanes.len();
        report
    }

    /// Whether persistent late waits switch to submitting on push (default on). Turn it off where
    /// the simulation has no real-time deadline (scripted runs that step it inline).
    pub fn set_bypass_on_late_waits(&self, on: bool) {
        if let Some(p) = &self.pending {
            lock(p).bypass_on_late = on;
        }
    }

    /// Reports how long a simulation waited for the GPU to finish its tick. Persistent waits
    /// longer than [`LATE_WAIT`] switch deferring off for [`BYPASS_FOR`] (see [`LATE_SCORE`]).
    pub fn note_wait(&self, waited: Duration) {
        let Some(p) = &self.pending else {
            return;
        };
        let mut lanes = lock(p);
        if !lanes.bypass_on_late {
            return;
        }
        lanes.late_score = lanes.late_score * LATE_DECAY + f32::from(u8::from(waited > LATE_WAIT));
        if lanes.late_score > LATE_SCORE {
            lanes.late_score = 0.0;
            if lanes.bypass_until.is_none_or(|t| Instant::now() >= t) {
                lanes.bypasses += 1;
                tracing::debug!(
                    waited_ms = waited.as_secs_f32() * 1000.0,
                    bypasses = lanes.bypasses,
                    "simulation waited for its GPU tick: submitting on push for a while"
                );
            }
            lanes.bypass_until = Some(Instant::now() + BYPASS_FOR);
        }
    }

    /// Times a late wait switched deferring off so far (diagnostics).
    pub fn bypasses(&self) -> u64 {
        self.pending.as_ref().map_or(0, |p| lock(p).bypasses)
    }

    /// Submits everything waiting in this handle's lane, in order. Returns the number of
    /// buffers submitted.
    pub fn flush(&self, queue: &wgpu::Queue) -> usize {
        let Some(p) = &self.pending else {
            return 0;
        };
        let mut lanes = lock(p);
        let lane = &mut lanes.lanes[self.lane];
        let n = lane.len();
        while let Some(item) = lane.pop_front() {
            submit(queue, item);
        }
        n
    }
}

fn lock(p: &Mutex<Lanes>) -> MutexGuard<'_, Lanes> {
    // A panic while holding the lock leaves the deque itself intact.
    p.lock().unwrap_or_else(PoisonError::into_inner)
}

fn submit(queue: &wgpu::Queue, item: Pending) {
    let index = queue.submit([item.commands]);
    if let Some(after) = item.after {
        after(&index);
    }
}

/// The submission index of the last buffer a simulation submitted through a [`SimSubmitQueue`]
/// (or directly), shared with the [`AfterSubmit`] hooks that record it.
#[derive(Clone, Debug, Default)]
pub struct LastSubmission(Arc<Mutex<Option<wgpu::SubmissionIndex>>>);

impl LastSubmission {
    /// Records `index` as the latest.
    pub fn set(&self, index: &wgpu::SubmissionIndex) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = Some(index.clone());
    }

    /// The latest recorded index.
    pub fn get(&self) -> Option<wgpu::SubmissionIndex> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GpuConfig, HeadlessGpu};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn gpu() -> Option<HeadlessGpu> {
        HeadlessGpu::new_blocking(GpuConfig::default()).ok()
    }

    fn push_n(
        q: &SimSubmitQueue,
        g: &HeadlessGpu,
        n: usize,
        est: f32,
        log: &Arc<Mutex<Vec<usize>>>,
    ) {
        for k in 0..n {
            let enc = g
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            let log = log.clone();
            q.push(
                &g.queue,
                enc.finish(),
                est,
                Some(Box::new(move |_| {
                    log.lock().map(|mut l| l.push(k)).unwrap_or(())
                })),
            );
        }
    }

    #[test]
    fn immediate_submits_on_push() {
        let Some(g) = gpu() else { return };
        let q = SimSubmitQueue::immediate();
        let log = Arc::new(Mutex::new(Vec::new()));
        push_n(&q, &g, 3, 1.0, &log);
        assert_eq!(*log.lock().unwrap(), vec![0, 1, 2]);
        assert_eq!(
            q.drain(&g.queue, 1.0, Duration::MAX),
            DrainReport::default()
        );
    }

    #[test]
    fn drain_respects_the_budget_in_order_and_always_progresses() {
        let Some(g) = gpu() else { return };
        let q = SimSubmitQueue::deferred();
        let log = Arc::new(Mutex::new(Vec::new()));
        push_n(&q, &g, 5, 0.7, &log);
        assert!(log.lock().unwrap().is_empty());
        let r = q.drain(&g.queue, 1.5, Duration::MAX);
        assert_eq!((r.submitted, r.remaining), (2, 3));
        // An estimate above the budget still goes, alone.
        let r = q.drain(&g.queue, 0.1, Duration::MAX);
        assert_eq!((r.submitted, r.remaining), (1, 2));
        assert_eq!(q.flush(&g.queue), 2);
        assert_eq!(*log.lock().unwrap(), vec![0, 1, 2, 3, 4]);
        assert!(q.is_empty());
    }

    #[test]
    fn a_flush_submits_its_own_lane_only_and_drains_take_the_oldest() {
        let Some(g) = gpu() else { return };
        let root = SimSubmitQueue::deferred();
        let (a, b) = (root.lane(), root.lane());
        let log = Arc::new(Mutex::new(Vec::new()));
        push_n(&a, &g, 2, 1.0, &log); // a: 0, 1
        push_n(&b, &g, 2, 1.0, &log); // b: 0, 1
        push_n(&a, &g, 1, 1.0, &log); // a: 0 (third)
        assert_eq!(b.flush(&g.queue), 2);
        assert_eq!(*log.lock().unwrap(), vec![0, 1]);
        assert_eq!(root.len(), 3);
        // Oldest first across lanes, then the budget stops it.
        let r = root.drain(&g.queue, 1.5, Duration::MAX);
        assert_eq!((r.submitted, r.remaining), (1, 2));
        assert_eq!(root.flush(&g.queue), 0, "the root lane is empty");
        assert_eq!(a.flush(&g.queue), 2);
        assert_eq!(*log.lock().unwrap(), vec![0, 1, 0, 1, 0]);
    }

    #[test]
    fn overdue_buffers_go_whatever_the_budget() {
        let Some(g) = gpu() else { return };
        let q = SimSubmitQueue::deferred();
        let log = Arc::new(Mutex::new(Vec::new()));
        push_n(&q, &g, 4, 5.0, &log);
        let r = q.drain(&g.queue, 0.0, Duration::ZERO);
        assert_eq!((r.submitted, r.remaining), (4, 0));
    }

    #[test]
    fn a_late_wait_submits_on_push() {
        let Some(g) = gpu() else { return };
        let q = SimSubmitQueue::deferred();
        let log = Arc::new(Mutex::new(Vec::new()));
        push_n(&q, &g, 1, 1.0, &log);
        q.note_wait(Duration::from_millis(1));
        q.note_wait(LATE_WAIT * 2);
        q.note_wait(Duration::from_millis(1));
        q.note_wait(LATE_WAIT * 2);
        assert_eq!(
            q.bypasses(),
            0,
            "single late waits are stalls, not saturation"
        );
        for _ in 0..3 {
            q.note_wait(LATE_WAIT * 2);
        }
        assert_eq!(q.bypasses(), 1);
        // The waiting buffer goes first, then the new one, both at once.
        push_n(&q, &g, 1, 1.0, &log);
        assert_eq!(*log.lock().unwrap(), vec![0, 0]);
        assert!(q.is_empty());
    }

    #[test]
    fn clones_share_one_fifo() {
        let Some(g) = gpu() else { return };
        let a = SimSubmitQueue::deferred();
        let b = a.clone();
        let count = Arc::new(AtomicUsize::new(0));
        for _ in 0..4 {
            let enc = g
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            let c = count.clone();
            a.push(
                &g.queue,
                enc.finish(),
                0.0,
                Some(Box::new(move |_| {
                    c.fetch_add(1, Ordering::Relaxed);
                })),
            );
        }
        assert_eq!(b.len(), 4);
        b.flush(&g.queue);
        assert_eq!(count.load(Ordering::Relaxed), 4);
        assert!(a.is_empty());
    }
}
