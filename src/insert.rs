use std::sync::atomic::{AtomicUsize, Ordering};

use crossbeam_utils::CachePadded;

use crate::metrics::DrainerMetrics;
use crate::rate_limiter::RateLimiter;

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
    /// and rate limiter allowance. Returns `(start_pos, count)` or `None` if blocked.
    pub fn try_claim(
        &self,
        want: usize,
        rate_limiter: Option<&RateLimiter>,
        metrics: Option<&DrainerMetrics>,
    ) -> Option<(usize, usize)> {
        let mut retries = 0u64;
        loop {
            let claimed = self.claimed.load(Ordering::Relaxed);
            let write_limit = self.write_limit.load(Ordering::Acquire);
            if claimed >= write_limit {
                if let Some(m) = metrics {
                    m.record_reservation_retries(retries);
                }
                return None;
            }
            // Recompute allowance per CAS attempt so concurrent callers never overshoot.
            let max_allowance = match rate_limiter {
                None => usize::MAX,
                Some(rl) => rl.insert_allowance(claimed),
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

    /// SeqCst check paired with `WaiterGuard::enter` and `maybe_wake_producers`.
    #[inline]
    pub(crate) fn has_space(&self, rate_limiter: Option<&RateLimiter>) -> bool {
        let claimed = self.claimed.load(Ordering::SeqCst);
        let write_limit = self.write_limit.load(Ordering::SeqCst);
        claimed < write_limit && rate_limiter.is_none_or(|rl| rl.insert_allowance(claimed) > 0)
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
