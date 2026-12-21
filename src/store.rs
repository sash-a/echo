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

/// View into a sampled batch. Each entry in `arrays` is `(raw_address, byte_len)`.
pub struct ConsumerView {
    pub arrays: Vec<(usize, usize)>,
    pub count: usize,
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
        let mut retries = 0u64;
        loop {
            let claimed = self.claimed.load(Ordering::Relaxed);
            let write_limit = self.write_limit.load(Ordering::Acquire);
            if claimed >= write_limit || max_allowance == 0 {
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

    /// Monotonically raise `write_limit` to `new_limit`; returns `true` if raised.
    pub fn advance_write_limit(&self, new_limit: usize) -> bool {
        let mut cur = self.write_limit.load(Ordering::Acquire);
        while new_limit > cur {
            match self.write_limit.compare_exchange_weak(
                cur,
                new_limit,
                Ordering::Release,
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
        self.write_limit.fetch_add(delta, Ordering::Release)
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
    ring_capacity: usize,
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
            ring_capacity,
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
        let cid = chunk_idx % num_chunks;
        let lap = chunk_idx / num_chunks;
        let target = (lap + 1) * self.chunk_size;
        let prev = self.chunk_committed[cid].fetch_add(n, Ordering::SeqCst);
        if prev + n != target {
            return None;
        }

        let mut old_head = None;
        let mut new_head = 0;
        loop {
            let ch = self.committed_head.load(Ordering::SeqCst);
            let ch_idx = ch / self.chunk_size;
            let ch_cid = ch_idx % num_chunks;
            let ch_lap = ch_idx / num_chunks;
            let ch_target = (ch_lap + 1) * self.chunk_size;
            if self.chunk_committed[ch_cid].load(Ordering::SeqCst) != ch_target {
                break;
            }
            let next = ch + self.chunk_size;
            match self.committed_head.compare_exchange_weak(
                ch,
                next,
                Ordering::SeqCst,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    if old_head.is_none() {
                        old_head = Some(ch);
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

    #[inline]
    pub fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    #[inline]
    pub fn ring_capacity(&self) -> usize {
        self.ring_capacity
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
    space_available: Notify,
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
            shutdown: AtomicBool::new(false),
        }
    }

    /// Page-lock the sampler's DMA source buffers; runs before sharing the store.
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

    /// Live committed items available to the sampler. Relaxed; metric-only.
    pub fn size(&self) -> usize {
        self.sampler.live_size(&self.claimed, &self.committed)
    }

    #[inline]
    fn is_sample_ready(&self) -> bool {
        self.sampler.is_ready(&self.claimed, &self.committed)
            && self.rate_limiter.can_sample(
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

    /// Async single-sample insert. Parks on `space_available` when blocked and returns on shutdown.
    pub async fn insert(&self, arrays: &[&[u8]]) {
        let ring_capacity = self.claimed.ring_capacity();
        loop {
            let notified = self.space_available.notified();
            if self.is_shutdown() {
                return;
            }
            let allowance = self.rate_limiter.insert_allowance(self.claimed.claimed());
            let Some((pos, _n)) = self.claimed.try_claim(1, allowance, None) else {
                notified.await;
                continue;
            };
            let slot = pos % ring_capacity;
            for (i, &data) in arrays.iter().enumerate() {
                debug_assert_eq!(data.len(), self.specs[i].num_bytes());
                unsafe {
                    let dst = self.ring.slot_mut(slot, i);
                    std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
                }
            }
            self.sampler.write_initial_priority(slot, None);
            if self.committed.commit(pos, 1).is_some() {
                self.maybe_notify_consumer();
            }
            return;
        }
    }

    /// Synchronous single-sample insert. Spins when blocked and returns on shutdown.
    pub fn insert_sync(&self, arrays: &[&[u8]]) {
        let ring_capacity = self.claimed.ring_capacity();
        loop {
            if self.is_shutdown() {
                return;
            }
            let allowance = self.rate_limiter.insert_allowance(self.claimed.claimed());
            let Some((pos, _n)) = self.claimed.try_claim(1, allowance, None) else {
                std::hint::spin_loop();
                continue;
            };
            let slot = pos % ring_capacity;
            for (i, &data) in arrays.iter().enumerate() {
                debug_assert_eq!(data.len(), self.specs[i].num_bytes());
                unsafe {
                    let dst = self.ring.slot_mut(slot, i);
                    std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
                }
            }
            self.sampler.write_initial_priority(slot, None);
            if self.committed.commit(pos, 1).is_some() {
                self.maybe_notify_consumer();
            }
            return;
        }
    }

    /// Async batch insert claiming up to one chunk per CAS.
    /// Records `samples_inserted` before `commit` so counts precede consumer wakeup.
    pub async fn insert_batch(
        &self,
        samples: &[&[u8]],
        array_sizes: &[usize],
        metrics: Option<&DrainerMetrics>,
    ) {
        let ring_capacity = self.claimed.ring_capacity();
        let mut done = 0;
        while done < samples.len() {
            let notified = self.space_available.notified();
            if self.is_shutdown() {
                return;
            }
            let allowance = self.rate_limiter.insert_allowance(self.claimed.claimed());
            let Some((start, n)) =
                self.claimed
                    .try_claim(samples.len() - done, allowance, metrics)
            else {
                notified.await;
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
                self.sampler.write_initial_priority(slot, None);
            }
            if let Some(m) = metrics {
                #[cfg(feature = "detailed-metrics")]
                if let Some(t) = memcpy_start {
                    m.record_memcpy_ns(t.elapsed().as_nanos() as u64);
                }
                m.record_samples_inserted(n as u64);
            }
            if self.committed.commit(start, n).is_some() {
                self.maybe_notify_consumer();
            }
            done += n;
        }
    }

    /// Block until a batch is ready. Returns `None` on shutdown.
    pub fn sample(&self) -> Option<ConsumerView> {
        if self.sampler.release_previous(&self.claimed) {
            self.space_available.notify_waiters();
        }
        if !self.is_sample_ready() {
            let mut guard = self.consumer_mu.lock();
            loop {
                if self.is_sample_ready() {
                    break;
                }
                if self.shutdown.load(Ordering::Acquire) {
                    return None;
                }
                self.consumer_cv.wait(&mut guard);
            }
        }
        let (view, wake_producers) =
            self.sampler
                .sample(&self.ring, &self.claimed, &self.committed);
        if self.rate_limiter.on_sample(view.count) || wake_producers {
            self.space_available.notify_waiters();
        }
        Some(view)
    }

    /// Non-blocking sample. Returns `None` if not ready.
    pub fn try_sample(&self) -> Option<ConsumerView> {
        if self.sampler.release_previous(&self.claimed) {
            self.space_available.notify_waiters();
        }
        if !self.is_sample_ready() {
            return None;
        }
        let (view, wake_producers) =
            self.sampler
                .sample(&self.ring, &self.claimed, &self.committed);
        if self.rate_limiter.on_sample(view.count) || wake_producers {
            self.space_available.notify_waiters();
        }
        Some(view)
    }

    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::Release);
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
    fn batch_size(&self) -> usize;
    fn specs(&self) -> &[ArraySpec];
    fn capacity(&self) -> usize;
    fn size(&self) -> usize;
    fn sample(&self) -> Option<ConsumerView>;
    fn try_sample(&self) -> Option<ConsumerView>;
    fn submit_sync(&self, arrays: &[&[u8]]);
    fn shutdown(&self);
    fn is_shutdown(&self) -> bool;
}

impl<S: Sampler, L: RateLimiter> StoreOps for Store<S, L> {
    fn batch_size(&self) -> usize {
        Store::batch_size(self)
    }

    fn specs(&self) -> &[ArraySpec] {
        Store::specs(self)
    }

    fn capacity(&self) -> usize {
        Store::capacity(self)
    }

    fn size(&self) -> usize {
        Store::size(self)
    }

    fn sample(&self) -> Option<ConsumerView> {
        Store::sample(self)
    }

    fn try_sample(&self) -> Option<ConsumerView> {
        Store::try_sample(self)
    }

    fn submit_sync(&self, arrays: &[&[u8]]) {
        Store::insert_sync(self, arrays);
    }

    fn shutdown(&self) {
        Store::shutdown(self);
    }

    fn is_shutdown(&self) -> bool {
        Store::is_shutdown(self)
    }
}
