//! Flow-control policies that regulate producer claims and consumer sampling.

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
