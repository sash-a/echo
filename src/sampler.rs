//! Non-blocking sampling strategies over a `Store`'s `RingBuffer`.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crossbeam_utils::CachePadded;

use crate::host_pinning::{CudaApi, PinError};
use crate::ring_buf::RingBuffer;
use crate::store::{Claimed, Committed, ConsumerView};

/// Strategy owning readiness, batch selection, write-limit advancement, and
/// any staging buffers. Implementations must stay non-blocking.
pub trait Sampler: Send + Sync {
    /// Number of slots per claim/commit chunk.
    fn chunk_size(&self) -> usize;

    /// Extra slots allocated beyond logical capacity in the backing ring.
    fn headroom(&self) -> usize;

    /// Whether this sampler accepts per-sample priorities.
    fn has_priorities(&self) -> bool {
        false
    }

    /// Store an optional initial priority for a claimed, uncommitted slot.
    fn write_initial_priority(&self, _slot: usize, _priority: Option<f64>) {}

    /// Whether at least one batch is ready to sample.
    fn is_ready(&self, claimed: &Claimed, committed: &Committed) -> bool;

    /// Number of committed slots currently available to this sampler.
    fn live_size(&self, claimed: &Claimed, committed: &Committed) -> usize;

    /// Release slots held by the previous sample; return `true` if `write_limit` moved.
    fn release_previous(&self, claimed: &Claimed) -> bool;

    /// Produce the next batch view and report whether producers should be woken.
    fn sample(
        &self,
        ring: &RingBuffer,
        claimed: &Claimed,
        committed: &Committed,
    ) -> (ConsumerView, bool);

    /// Page-lock the memory regions that feed host-to-device copies.
    fn pin_with(&mut self, ring: &mut RingBuffer, api: CudaApi) -> Result<(), PinError>;
}

/// Zero-copy blocking FIFO queue sampler with `chunk_size == batch_size` and zero headroom.
pub struct Fifo {
    batch_size: usize,
    read_cursor: CachePadded<AtomicUsize>,
    /// Touched only by the single consumer thread.
    has_previous_batch: AtomicBool,
}

impl Fifo {
    pub fn new(batch_size: usize) -> Self {
        assert!(batch_size > 0, "batch_size must be > 0");
        Self {
            batch_size,
            read_cursor: CachePadded::new(AtomicUsize::new(0)),
            has_previous_batch: AtomicBool::new(false),
        }
    }
}

impl Sampler for Fifo {
    #[inline]
    fn chunk_size(&self) -> usize {
        self.batch_size
    }

    #[inline]
    fn headroom(&self) -> usize {
        0
    }

    #[inline]
    fn is_ready(&self, _claimed: &Claimed, committed: &Committed) -> bool {
        committed
            .head()
            .saturating_sub(self.read_cursor.load(Ordering::Acquire))
            >= self.batch_size
    }

    #[inline]
    fn live_size(&self, _claimed: &Claimed, committed: &Committed) -> usize {
        committed
            .head()
            .saturating_sub(self.read_cursor.load(Ordering::Acquire))
    }

    #[inline]
    fn release_previous(&self, claimed: &Claimed) -> bool {
        if !self.has_previous_batch.load(Ordering::Relaxed) {
            return false;
        }
        self.has_previous_batch.store(false, Ordering::Relaxed);
        claimed.fetch_add_write_limit(self.batch_size);
        true
    }

    fn sample(
        &self,
        ring: &RingBuffer,
        _claimed: &Claimed,
        _committed: &Committed,
    ) -> (ConsumerView, bool) {
        let read = self.read_cursor.load(Ordering::Relaxed);
        let start = read % ring.capacity();
        self.read_cursor
            .store(read + self.batch_size, Ordering::Release);
        self.has_previous_batch.store(true, Ordering::Relaxed);

        let arrays = (0..ring.num_arrays())
            .map(|i| ring.range_ptr(i, start, self.batch_size))
            .collect();
        (
            ConsumerView {
                arrays,
                count: self.batch_size,
            },
            false,
        )
    }

    fn pin_with(&mut self, ring: &mut RingBuffer, api: CudaApi) -> Result<(), PinError> {
        ring.pin_with(api)
    }
}
