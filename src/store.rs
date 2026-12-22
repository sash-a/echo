use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
#[cfg(feature = "detailed-metrics")]
use std::time::Instant;

use crossbeam_utils::CachePadded;
use parking_lot::{Condvar, Mutex};
use tokio::sync::Notify;

use crate::array_spec::ArraySpec;
use crate::host_pinning::{self, CudaApi, PinError};
use crate::insert::{Claimed, Committed};
use crate::metrics::{DrainerMetrics, Metrics};
use crate::rate_limiter::RateLimiter;
use crate::ring_buf::RingBuffer;
use crate::sampler::Sampler;

/// Zero-copy view into a batch of samples.
/// Each entry in `arrays` is (raw_address, total_bytes) for one array across the batch.
pub struct ConsumerView {
    pub arrays: Vec<(usize, usize)>,
    pub count: usize,
    pub keys: Option<Vec<u64>>,
    pub probabilities: Option<Vec<f64>>,
    pub priorities: Option<Vec<f64>>,
}

/// Decrements `producer_waiters` even if the awaiting task is cancelled.
struct WaiterGuard<'a>(&'a AtomicUsize);

impl<'a> WaiterGuard<'a> {
    fn enter(counter: &'a AtomicUsize) -> Self {
        counter.fetch_add(1, Ordering::SeqCst);
        Self(counter)
    }
}

impl Drop for WaiterGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

pub struct Store {
    ring: RingBuffer,
    claimed: Claimed,
    committed: Committed,
    sampler: Box<dyn Sampler>,
    has_priorities: bool,
    rate_limiter: Option<RateLimiter>,
    specs: Vec<ArraySpec>,
    batch_size: usize,
    capacity: usize,
    metrics: Option<Arc<Metrics>>,
    consumer_mu: Mutex<()>,
    consumer_cv: Condvar,
    /// Wakes async inserters when space becomes available.
    space_available: Notify,
    /// Slow-path waiter count so `sample` skips `notify_waiters` when uncontended.
    producer_waiters: CachePadded<AtomicUsize>,
    shutdown: AtomicBool,
}

impl Store {
    pub fn new(
        specs: Vec<ArraySpec>,
        batch_size: usize,
        capacity: usize,
        sampler: Box<dyn Sampler>,
        rate_limiter: Option<RateLimiter>,
        metrics: Option<Arc<Metrics>>,
    ) -> Self {
        let chunk_size = sampler.chunk_size();
        assert!(batch_size > 0, "batch_size must be > 0");
        assert!(chunk_size > 0, "chunk_size must be > 0");
        assert!(
            capacity >= batch_size,
            "capacity ({capacity}) must be >= batch_size ({batch_size})"
        );
        assert!(
            capacity >= 2 * chunk_size,
            "capacity ({capacity}) must be >= 2 * chunk_size ({})",
            2 * chunk_size
        );
        assert!(
            capacity.is_multiple_of(chunk_size),
            "capacity ({capacity}) must be a multiple of chunk_size ({chunk_size})"
        );

        let headroom = sampler.headroom();
        assert!(
            headroom.is_multiple_of(chunk_size),
            "headroom ({headroom}) must be a multiple of chunk_size ({chunk_size})"
        );
        let ring_capacity = capacity + headroom;
        let slot_bytes: Vec<usize> = specs.iter().map(ArraySpec::num_bytes).collect();
        let ring = RingBuffer::new(slot_bytes, ring_capacity);
        let claimed = Claimed::new(capacity, chunk_size, ring_capacity);
        let committed = Committed::new(chunk_size, ring_capacity);
        let has_priorities = sampler.has_priorities();

        Self {
            ring,
            claimed,
            committed,
            sampler,
            has_priorities,
            rate_limiter,
            specs,
            batch_size,
            capacity,
            metrics,
            consumer_mu: Mutex::new(()),
            consumer_cv: Condvar::new(),
            space_available: Notify::new(),
            producer_waiters: CachePadded::new(AtomicUsize::new(0)),
            shutdown: AtomicBool::new(false),
        }
    }

    /// Page-lock the ring buffers; see [`RingBuffer::pin_host_memory`].
    ///
    /// `&mut self` puts this before the store is shared, so a caller that fails
    /// to finish building unregisters by dropping it.
    pub fn pin_host_memory(&mut self, cuda_vendor_roots: &[PathBuf]) -> Result<(), PinError> {
        let api = *host_pinning::api(cuda_vendor_roots)?;
        self.pin_with(api)
    }

    pub fn pin_with(&mut self, api: CudaApi) -> Result<(), PinError> {
        self.sampler.pin_with(&mut self.ring, api)
    }

    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    pub fn specs(&self) -> &[ArraySpec] {
        &self.specs
    }

    pub fn slot_bytes(&self) -> &[usize] {
        self.ring.slot_bytes()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Items currently committed and visible to the sampler. Relaxed; metric-only.
    pub fn size(&self) -> usize {
        self.sampler.live_size(&self.claimed, &self.committed)
    }

    pub fn has_priorities(&self) -> bool {
        self.has_priorities
    }

    pub fn update_priorities(
        &self,
        keys: Vec<u64>,
        priorities: Vec<f64>,
    ) -> Result<(), &'static str> {
        self.sampler.update_priorities(keys, priorities)
    }

    #[inline]
    fn is_sample_ready(&self) -> bool {
        let live = self.sampler.live_size(&self.claimed, &self.committed);
        live >= self.batch_size
            && self
                .rate_limiter
                .as_ref()
                .is_none_or(|rl| rl.can_sample(live, self.committed.head()))
    }

    #[inline]
    fn maybe_wake_producers(&self) {
        // notify_waiters stores no permit and only wakes registered waiters.
        // SeqCst pairs with `WaiterGuard::enter` and `Claimed::has_space`.
        if self.producer_waiters.load(Ordering::SeqCst) > 0 {
            self.space_available.notify_waiters();
        }
    }

    async fn wait_for_space(&self) -> bool {
        // Register `notified()` before incrementing `producer_waiters` so a
        // notify_waiters firing before `.await` advances the generation and wakes it.
        let notified = self.space_available.notified();
        let _guard = WaiterGuard::enter(&self.producer_waiters);
        if self.is_shutdown() {
            return false;
        }
        if self.claimed.has_space(self.rate_limiter.as_ref()) {
            return true;
        }
        notified.await;
        true
    }

    #[inline]
    fn finish_sample(&self) -> ConsumerView {
        let (view, wake_producers) =
            self.sampler
                .sample(&self.ring, &self.claimed, &self.committed);
        let rate_wake = self
            .rate_limiter
            .as_ref()
            .is_some_and(|rl| rl.on_sample(view.count));
        if rate_wake || wake_producers {
            self.maybe_wake_producers();
        }
        view
    }

    /// Async batch insert. Reserves up to chunk_size slots per CAS and does
    /// one commit fetch_add per reservation. Pass `metrics` from a drainer to
    /// record counters on its per-drainer cache line; pass None for in-process `submit`.
    pub async fn insert(
        &self,
        samples: &[&[u8]],
        priorities: Option<&[Option<f64>]>,
        metrics: Option<&DrainerMetrics>,
    ) {
        if samples.is_empty() {
            return;
        }
        debug_assert!(priorities.is_none_or(|p| p.len() == samples.len()));
        let array_sizes = self.ring.slot_bytes();
        #[cfg(debug_assertions)]
        let expected_bytes: usize = array_sizes.iter().sum();
        let ring_capacity = self.ring.capacity();
        let mut done = 0;
        while done < samples.len() {
            if self.is_shutdown() {
                return;
            }
            let Some((start, n)) =
                self.claimed
                    .try_claim(samples.len() - done, self.rate_limiter.as_ref(), metrics)
            else {
                if !self.wait_for_space().await {
                    return;
                }
                continue;
            };
            #[cfg(feature = "detailed-metrics")]
            let memcpy_start = metrics.map(|_| Instant::now());
            for i in 0..n {
                let slot = (start + i) % ring_capacity;
                let sample = samples[done + i];
                #[cfg(debug_assertions)]
                debug_assert_eq!(
                    sample.len(),
                    expected_bytes,
                    "sample length mismatch: got {}, expected {}",
                    sample.len(),
                    expected_bytes
                );
                let mut offset = 0;
                for (j, &size) in array_sizes.iter().enumerate() {
                    // SAFETY: slot < ring_capacity, j < array_sizes.len(), this claim owns
                    // the slot exclusively, and callers guarantee sample.len() == sum(slot_bytes).
                    unsafe {
                        let dst = self.ring.slot_mut(slot, j);
                        std::ptr::copy_nonoverlapping(sample.as_ptr().add(offset), dst, size);
                    }
                    offset += size;
                }
            }
            if self.has_priorities {
                for i in 0..n {
                    let slot = (start + i) % ring_capacity;
                    self.sampler
                        .write_initial_priority(slot, priorities.and_then(|ps| ps[done + i]));
                }
            }
            if let Some(m) = metrics {
                #[cfg(feature = "detailed-metrics")]
                if let Some(t) = memcpy_start {
                    // Single record per reservation; dividing by n gives per-sample.
                    m.record_memcpy_ns(t.elapsed().as_nanos() as u64);
                }
                m.record_samples_inserted(n as u64);
            }
            // Single fetch_add for all n commits (same batch by construction).
            if self.committed.commit(start, n).is_some() && self.is_sample_ready() {
                if let Some(m) = &self.metrics {
                    m.record_notify();
                }
                let _guard = self.consumer_mu.lock();
                self.consumer_cv.notify_one();
            }
            done += n;
        }
    }

    /// Block until a batch is ready. Returns None on shutdown.
    /// Releases the previous batch's slots on entry.
    pub fn sample(&self) -> Option<ConsumerView> {
        if self.is_shutdown() {
            return None;
        }
        if self.sampler.release_previous(&self.claimed) {
            self.maybe_wake_producers();
        }
        if !self.is_sample_ready() {
            let mut guard = self.consumer_mu.lock();
            loop {
                if self.is_shutdown() {
                    return None;
                }
                if self.is_sample_ready() {
                    break;
                }
                self.consumer_cv.wait(&mut guard);
            }
        }
        Some(self.finish_sample())
    }

    /// Non-blocking sample. Returns None if not enough data.
    pub fn try_sample(&self) -> Option<ConsumerView> {
        if self.sampler.release_previous(&self.claimed) {
            self.maybe_wake_producers();
        }
        if !self.is_sample_ready() {
            return None;
        }
        Some(self.finish_sample())
    }

    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        {
            let _guard = self.consumer_mu.lock();
            self.consumer_cv.notify_all();
        }
        self.space_available.notify_waiters();
    }

    pub fn is_shutdown(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
    }
}
