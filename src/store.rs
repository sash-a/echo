//! Monomorphised replay-buffer coordinator owning storage, atomic cursors,
//! sampling strategy, rate limiter, and park/wake primitives.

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

/// Producer claim cursor and consumer-advanced write limit.
pub struct Claimed {
    claimed: CachePadded<AtomicUsize>,
    write_limit: CachePadded<AtomicUsize>,
    chunk_size: usize,
    ring_capacity: usize,
}

impl Claimed {
    pub fn new(initial_write_limit: usize, chunk_size: usize, ring_capacity: usize) -> Self {
        assert!(chunk_size > 0, "chunk_size must be > 0");
        assert!(
            ring_capacity >= chunk_size,
            "ring_capacity ({ring_capacity}) must be >= chunk_size ({chunk_size})"
        );
        assert!(
            ring_capacity.is_multiple_of(chunk_size),
            "ring_capacity ({ring_capacity}) must be a multiple of chunk_size ({chunk_size})"
        );
        Self {
            claimed: CachePadded::new(AtomicUsize::new(0)),
            write_limit: CachePadded::new(AtomicUsize::new(initial_write_limit)),
            chunk_size,
            ring_capacity,
        }
    }

    /// Claim up to `want` contiguous slots within the current chunk, write limit,
    /// and `max_allowance`. Returns `(start_pos, count)` or `None` if blocked.
    pub fn try_claim(
        &self,
        want: usize,
        max_allowance: usize,
        metrics: Option<&DrainerMetrics>,
    ) -> Option<(usize, usize)> {
        self.try_claim_with(want, |_| max_allowance, metrics)
    }

    /// Like [`Self::try_claim`], recomputing the allowance on every CAS attempt
    /// so concurrent callers never overshoot a shared rate limit.
    pub fn try_claim_with(
        &self,
        want: usize,
        allowance_for: impl Fn(usize) -> usize,
        metrics: Option<&DrainerMetrics>,
    ) -> Option<(usize, usize)> {
        let mut retries = 0u64;
        loop {
            let claimed = self.claimed.load(Ordering::Relaxed);
            let write_limit = self.write_limit.load(Ordering::Acquire);
            let max_allowance = if claimed >= write_limit {
                0
            } else {
                allowance_for(claimed)
            };
            if max_allowance == 0 {
                if let Some(m) = metrics {
                    m.record_reservation_retries(retries);
                }
                return None;
            }
            let in_chunk = self.chunk_size - (claimed % self.chunk_size);
            let n = want
                .min(write_limit - claimed)
                .min(in_chunk)
                .min(max_allowance);
            if n == 0 {
                if let Some(m) = metrics {
                    m.record_reservation_retries(retries);
                }
                return None;
            }
            if self
                .claimed
                .compare_exchange_weak(claimed, claimed + n, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                if let Some(m) = metrics {
                    m.record_cas_success();
                    m.record_reservation_retries(retries);
                }
                return Some((claimed, n));
            }
            if let Some(m) = metrics {
                m.record_cas_failure();
            }
            retries += 1;
        }
    }

    #[inline]
    pub fn claimed(&self) -> usize {
        self.claimed.load(Ordering::Acquire)
    }

    #[inline]
    pub fn write_limit(&self) -> usize {
        self.write_limit.load(Ordering::Acquire)
    }

    #[inline]
    fn claimed_seq_cst(&self) -> usize {
        self.claimed.load(Ordering::SeqCst)
    }

    #[inline]
    fn write_limit_seq_cst(&self) -> usize {
        self.write_limit.load(Ordering::SeqCst)
    }

    /// Monotonically raise `write_limit` to `new_limit`; returns `true` if raised.
    pub fn advance_write_limit(&self, new_limit: usize) -> bool {
        let mut cur = self.write_limit.load(Ordering::Acquire);
        while new_limit > cur {
            match self.write_limit.compare_exchange_weak(
                cur,
                new_limit,
                Ordering::SeqCst,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
        false
    }

    #[inline]
    pub fn fetch_add_write_limit(&self, delta: usize) -> usize {
        self.write_limit.fetch_add(delta, Ordering::SeqCst)
    }

    #[inline]
    pub fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    #[inline]
    pub fn ring_capacity(&self) -> usize {
        self.ring_capacity
    }
}

/// Monotonic per-chunk commit counters and contiguous `committed_head`.
pub struct Committed {
    committed_head: CachePadded<AtomicUsize>,
    chunk_committed: Box<[CachePadded<AtomicUsize>]>,
    chunk_size: usize,
}

impl Committed {
    pub fn new(chunk_size: usize, ring_capacity: usize) -> Self {
        assert!(chunk_size > 0, "chunk_size must be > 0");
        assert!(
            ring_capacity >= chunk_size,
            "ring_capacity ({ring_capacity}) must be >= chunk_size ({chunk_size})"
        );
        assert!(
            ring_capacity.is_multiple_of(chunk_size),
            "ring_capacity ({ring_capacity}) must be a multiple of chunk_size ({chunk_size})"
        );
        let num_chunks = ring_capacity / chunk_size;
        let chunk_committed = (0..num_chunks)
            .map(|_| CachePadded::new(AtomicUsize::new(0)))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            committed_head: CachePadded::new(AtomicUsize::new(0)),
            chunk_committed,
            chunk_size,
        }
    }

    /// Record `n` committed slots within one chunk starting at `start_pos`.
    /// Returns `Some((old_head, new_head))` if this call advanced `committed_head`.
    pub fn commit(&self, start_pos: usize, n: usize) -> Option<(usize, usize)> {
        if n == 0 {
            return None;
        }
        debug_assert_eq!(
            start_pos / self.chunk_size,
            (start_pos + n - 1) / self.chunk_size,
            "commit must not cross a chunk boundary"
        );
        let num_chunks = self.chunk_committed.len();
        let chunk_idx = start_pos / self.chunk_size;
        let chunk_id = chunk_idx % num_chunks;
        let lap = chunk_idx / num_chunks;
        // Counters grow monotonically across laps so targets never need a reset.
        // SeqCst orders chunk completion with head advancement across threads.
        let target = (lap + 1) * self.chunk_size;
        let prev = self.chunk_committed[chunk_id].fetch_add(n, Ordering::SeqCst);
        if prev + n != target {
            return None;
        }

        let mut old_head = None;
        let mut new_head = 0;
        loop {
            let head = self.committed_head.load(Ordering::SeqCst);
            let head_chunk_idx = head / self.chunk_size;
            let head_chunk_id = head_chunk_idx % num_chunks;
            let head_lap = head_chunk_idx / num_chunks;
            let head_target = (head_lap + 1) * self.chunk_size;
            if self.chunk_committed[head_chunk_id].load(Ordering::SeqCst) != head_target {
                break;
            }
            let next = head + self.chunk_size;
            match self.committed_head.compare_exchange_weak(
                head,
                next,
                Ordering::SeqCst,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    if old_head.is_none() {
                        old_head = Some(head);
                    }
                    new_head = next;
                }
                Err(_) => continue,
            }
        }
        old_head.map(|old| (old, new_head))
    }

    #[inline]
    pub fn head(&self) -> usize {
        self.committed_head.load(Ordering::Acquire)
    }
}

/// Core replay buffer coordinator monomorphised over `Sampler` and `RateLimiter`.
pub struct Store<S: Sampler, L: RateLimiter> {
    ring: RingBuffer,
    claimed: Claimed,
    committed: Committed,
    sampler: S,
    rate_limiter: L,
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

impl<S: Sampler, L: RateLimiter> Store<S, L> {
    pub fn new(
        specs: Vec<ArraySpec>,
        batch_size: usize,
        capacity: usize,
        sampler: S,
        rate_limiter: L,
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

        Self {
            ring,
            claimed,
            committed,
            sampler,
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

    /// Page-lock the sampler's DMA source buffers; see [`RingBuffer::pin_host_memory`].
    ///
    /// `&mut self` puts this before the store is shared, so a caller that fails
    /// to finish building unregisters by dropping it.
    pub fn pin_host_memory(&mut self, cuda_vendor_roots: &[PathBuf]) -> Result<(), PinError> {
        let api = *host_pinning::api(cuda_vendor_roots)?;
        self.pin_with(api)
    }

    /// Like [`Self::pin_host_memory`] against a caller-supplied CUDA API.
    pub fn pin_with(&mut self, api: CudaApi) -> Result<(), PinError> {
        self.sampler.pin_with(&mut self.ring, api)
    }

    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    pub fn specs(&self) -> &[ArraySpec] {
        &self.specs
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Items currently committed and visible to the sampler. Relaxed; metric-only.
    pub fn size(&self) -> usize {
        self.sampler.live_size(&self.claimed, &self.committed)
    }

    /// Whether the sampler accepts per-sample priorities.
    pub fn has_priorities(&self) -> bool {
        S::HAS_PRIORITIES
    }

    /// Queue priority updates for existing keys (supported on `Prioritised` only).
    pub fn update_priorities(
        &self,
        keys: Vec<u64>,
        priorities: Vec<f64>,
    ) -> Result<(), &'static str> {
        self.sampler.update_priorities(keys, priorities)
    }

    #[inline]
    fn is_sample_ready(&self) -> bool {
        if !self.sampler.is_ready(&self.claimed, &self.committed) {
            return false;
        }
        if L::IS_UNCONSTRAINED {
            return true;
        }
        self.rate_limiter.can_sample(
            self.sampler.live_size(&self.claimed, &self.committed),
            self.committed.head(),
        )
    }

    #[inline]
    fn maybe_notify_consumer(&self) {
        if self.is_sample_ready() {
            if let Some(m) = &self.metrics {
                m.record_notify();
            }
            let _guard = self.consumer_mu.lock();
            self.consumer_cv.notify_one();
        }
    }

    #[inline]
    fn maybe_wake_producers(&self) {
        // notify_waiters stores no permit and only wakes registered waiters.
        // SeqCst pairs with `WaiterGuard::enter` and `can_claim_any` on the slow path.
        if self.producer_waiters.load(Ordering::SeqCst) > 0 {
            self.space_available.notify_waiters();
        }
    }

    #[inline]
    fn can_claim_any(&self) -> bool {
        let claimed = self.claimed.claimed_seq_cst();
        let write_limit = self.claimed.write_limit_seq_cst();
        if claimed >= write_limit {
            return false;
        }
        if L::IS_UNCONSTRAINED {
            return true;
        }
        self.rate_limiter.insert_allowance(claimed) > 0
    }

    async fn wait_for_space(&self) -> bool {
        // Register `notified()` before incrementing `producer_waiters` so a
        // notify_waiters firing before `.await` advances the generation and wakes it.
        let notified = self.space_available.notified();
        let _guard = WaiterGuard::enter(&self.producer_waiters);
        if self.is_shutdown() {
            return false;
        }
        if self.can_claim_any() {
            return true;
        }
        notified.await;
        true
    }

    #[inline]
    fn write_single_slot(&self, pos: usize, arrays: &[&[u8]], priority: Option<f64>) {
        let slot = pos % self.claimed.ring_capacity();
        for (i, &data) in arrays.iter().enumerate() {
            debug_assert_eq!(data.len(), self.specs[i].num_bytes());
            unsafe {
                let dst = self.ring.slot_mut(slot, i);
                std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
            }
        }
        if S::HAS_PRIORITIES {
            self.sampler.write_initial_priority(slot, priority);
        }
        if self.committed.commit(pos, 1).is_some() {
            self.maybe_notify_consumer();
        }
    }

    #[inline]
    fn release_and_maybe_wake(&self) {
        if self.sampler.release_previous(&self.claimed) {
            self.maybe_wake_producers();
        }
    }

    #[inline]
    fn finish_sample(&self) -> ConsumerView {
        let (view, wake_producers) =
            self.sampler
                .sample(&self.ring, &self.claimed, &self.committed);
        if self.rate_limiter.on_sample(view.count) || wake_producers {
            self.maybe_wake_producers();
        }
        view
    }

    #[inline]
    fn allowance_for(&self, claimed: usize) -> usize {
        if L::IS_UNCONSTRAINED {
            usize::MAX
        } else {
            self.rate_limiter.insert_allowance(claimed)
        }
    }

    /// Async insert. Awaits on `space_available` when blocked and returns on shutdown.
    pub async fn insert(&self, arrays: &[&[u8]]) {
        self.insert_with_priority(arrays, None).await;
    }

    /// Async insert with an optional initial priority (published by chunk commit).
    pub async fn insert_with_priority(&self, arrays: &[&[u8]], priority: Option<f64>) {
        loop {
            if self.is_shutdown() {
                return;
            }
            let Some((pos, _n)) = self
                .claimed
                .try_claim_with(1, |c| self.allowance_for(c), None)
            else {
                if !self.wait_for_space().await {
                    return;
                }
                continue;
            };
            self.write_single_slot(pos, arrays, priority);
            return;
        }
    }

    /// Synchronous insert. Spins when blocked and returns on shutdown.
    pub fn insert_sync(&self, arrays: &[&[u8]]) {
        self.insert_sync_with_priority(arrays, None);
    }

    /// Synchronous insert with an optional initial priority (published by chunk commit).
    pub fn insert_sync_with_priority(&self, arrays: &[&[u8]], priority: Option<f64>) {
        loop {
            if self.is_shutdown() {
                return;
            }
            let Some((pos, _n)) = self
                .claimed
                .try_claim_with(1, |c| self.allowance_for(c), None)
            else {
                std::hint::spin_loop();
                continue;
            };
            self.write_single_slot(pos, arrays, priority);
            return;
        }
    }

    /// Async batch insert. Reserves up to chunk_size slots per CAS and does
    /// one commit fetch_add per reservation. Pass `metrics` from a drainer to
    /// record counters on its per-drainer cache line; pass None for in-process `submit`.
    pub async fn insert_batch(
        &self,
        samples: &[&[u8]],
        array_sizes: &[usize],
        metrics: Option<&DrainerMetrics>,
    ) {
        self.insert_batch_with_priorities(samples, None, array_sizes, metrics)
            .await;
    }

    /// Like [`Self::insert_batch`], attaching optional per-sample initial priorities.
    pub async fn insert_batch_with_priorities(
        &self,
        samples: &[&[u8]],
        priorities: Option<&[Option<f64>]>,
        array_sizes: &[usize],
        metrics: Option<&DrainerMetrics>,
    ) {
        debug_assert!(priorities.is_none_or(|p| p.len() == samples.len()));
        let ring_capacity = self.claimed.ring_capacity();
        let mut done = 0;
        while done < samples.len() {
            if self.is_shutdown() {
                return;
            }
            let Some((start, n)) =
                self.claimed
                    .try_claim_with(samples.len() - done, |c| self.allowance_for(c), metrics)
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
                let mut offset = 0;
                for (j, &size) in array_sizes.iter().enumerate() {
                    unsafe {
                        let dst = self.ring.slot_mut(slot, j);
                        std::ptr::copy_nonoverlapping(sample.as_ptr().add(offset), dst, size);
                    }
                    offset += size;
                }
                if S::HAS_PRIORITIES {
                    let p = priorities.and_then(|ps| ps[done + i]);
                    self.sampler.write_initial_priority(slot, p);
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
            if self.committed.commit(start, n).is_some() {
                self.maybe_notify_consumer();
            }
            done += n;
        }
    }

    /// Block until a batch is ready. Returns `None` on shutdown.
    /// Releases the previous batch's slots on entry.
    pub fn sample(&self) -> Option<ConsumerView> {
        if self.is_shutdown() {
            return None;
        }
        self.release_and_maybe_wake();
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

    /// Non-blocking sample. Returns `None` if not enough data.
    pub fn try_sample(&self) -> Option<ConsumerView> {
        self.release_and_maybe_wake();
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

/// Object-safe seam over monomorphised `Store<S, L>` for `PyServer`.
pub trait StoreOps: Send + Sync {
    fn size(&self) -> usize;
    fn has_priorities(&self) -> bool;
    fn sample(&self) -> Option<ConsumerView>;
    fn submit_sync_with_priority(&self, arrays: &[&[u8]], priority: Option<f64>);
    fn update_priorities(
        &self,
        keys: Vec<u64>,
        priorities: Vec<f64>,
    ) -> Result<(), &'static str>;
    fn shutdown(&self);
}

impl<S: Sampler, L: RateLimiter> StoreOps for Store<S, L> {
    fn size(&self) -> usize {
        Store::size(self)
    }

    fn has_priorities(&self) -> bool {
        Store::has_priorities(self)
    }

    fn sample(&self) -> Option<ConsumerView> {
        Store::sample(self)
    }

    fn submit_sync_with_priority(&self, arrays: &[&[u8]], priority: Option<f64>) {
        Store::insert_sync_with_priority(self, arrays, priority);
    }

    fn update_priorities(
        &self,
        keys: Vec<u64>,
        priorities: Vec<f64>,
    ) -> Result<(), &'static str> {
        Store::update_priorities(self, keys, priorities)
    }

    fn shutdown(&self) {
        Store::shutdown(self);
    }
}
