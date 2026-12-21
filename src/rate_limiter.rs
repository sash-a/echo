//! Flow-control policies that regulate producer claims and consumer sampling.

use std::sync::atomic::{AtomicUsize, Ordering};

use crossbeam_utils::CachePadded;

/// Policy governing how far inserts and samples may run relative to each other.
pub trait RateLimiter: Send + Sync {
    /// True when `can_sample` is always true, letting `Store` skip `live_size`
    /// and `committed.head()` loads on the consumer path.
    const IS_UNCONSTRAINED: bool = false;

    /// Maximum number of slots a producer may claim given the current `claimed` cursor.
    fn insert_allowance(&self, claimed: usize) -> usize;

    /// Whether sampling is allowed given `live_size` and `committed_head`.
    fn can_sample(&self, live_size: usize, committed_head: usize) -> bool;

    /// Record that `count` samples were drawn; return `true` to wake blocked producers.
    fn on_sample(&self, count: usize) -> bool;
}

/// Zero-sized rate limiter that imposes no constraints on inserts or samples.
#[derive(Debug, Default, Clone, Copy)]
pub struct Unconstrained;

impl RateLimiter for Unconstrained {
    const IS_UNCONSTRAINED: bool = true;

    #[inline(always)]
    fn insert_allowance(&self, _claimed: usize) -> usize {
        usize::MAX
    }

    #[inline(always)]
    fn can_sample(&self, _live_size: usize, _committed_head: usize) -> bool {
        true
    }

    #[inline(always)]
    fn on_sample(&self, _count: usize) -> bool {
        false
    }
}

/// Atomic rate limiter backing both `MinSize` and `SampleToInsertRatio`.
pub struct RatioLimiter {
    samples_per_insert: f64,
    min_size_to_sample: usize,
    min_diff: f64,
    max_diff: f64,
    samples: CachePadded<AtomicUsize>,
}

impl RatioLimiter {
    /// Gate sampling until at least `min_size_to_sample` live slots exist.
    pub fn min_size(min_size_to_sample: usize) -> Self {
        Self {
            samples_per_insert: 1.0,
            min_size_to_sample,
            min_diff: f64::NEG_INFINITY,
            max_diff: f64::INFINITY,
            samples: CachePadded::new(AtomicUsize::new(0)),
        }
    }

    /// Enforce `min_diff <= inserts * samples_per_insert - samples <= max_diff`
    /// centered on `min_size_to_sample * samples_per_insert`.
    pub fn sample_to_insert_ratio(
        samples_per_insert: f64,
        min_size_to_sample: usize,
        error_buffer: f64,
    ) -> Self {
        assert!(
            samples_per_insert.is_finite() && samples_per_insert > 0.0,
            "samples_per_insert must be finite and > 0"
        );
        assert!(
            error_buffer.is_finite() && error_buffer >= 0.0,
            "error_buffer must be finite and >= 0"
        );
        let center = (min_size_to_sample as f64) * samples_per_insert;
        let min_diff = center - error_buffer;
        let max_diff = center + error_buffer;
        assert!(
            center.is_finite() && min_diff.is_finite() && max_diff.is_finite(),
            "rate limiter bounds overflowed to non-finite values"
        );
        Self {
            samples_per_insert,
            min_size_to_sample,
            min_diff,
            max_diff,
            samples: CachePadded::new(AtomicUsize::new(0)),
        }
    }
}

impl RateLimiter for RatioLimiter {
    #[inline]
    fn insert_allowance(&self, claimed: usize) -> usize {
        if self.max_diff.is_infinite() {
            return usize::MAX;
        }
        // SeqCst pairs with `on_sample` and `producer_waiters` (set in
        // `wait_for_space`, checked in `maybe_wake_producers`).
        let samples = self.samples.load(Ordering::SeqCst);
        let raw = ((samples as f64) + self.max_diff) / self.samples_per_insert;
        let mut max_inserts = if raw.is_nan() || raw <= 0.0 {
            0
        } else if raw >= usize::MAX as f64 {
            return usize::MAX;
        } else {
            raw.floor() as usize
        };
        // Step back by one representable f64 ULP if rounding overshoots `max_diff`.
        while max_inserts > 0
            && (max_inserts as f64) * self.samples_per_insert - (samples as f64) > self.max_diff
        {
            max_inserts = (max_inserts as f64).next_down().max(0.0) as usize;
        }
        max_inserts.saturating_sub(claimed)
    }

    #[inline]
    fn can_sample(&self, live_size: usize, committed_head: usize) -> bool {
        if live_size < self.min_size_to_sample {
            return false;
        }
        if self.min_diff.is_infinite() {
            return true;
        }
        let samples = self.samples.load(Ordering::Acquire);
        (committed_head as f64) * self.samples_per_insert - (samples as f64) >= self.min_diff
    }

    #[inline]
    fn on_sample(&self, count: usize) -> bool {
        if self.max_diff.is_infinite() {
            return false;
        }
        self.samples.fetch_add(count, Ordering::SeqCst);
        true
    }
}
