use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crossbeam_utils::CachePadded;

use crate::host_pinning::{CudaApi, PinError};
use crate::insert::{Claimed, Committed};
use crate::ring_buf::RingBuffer;
use crate::sampler::Sampler;
use crate::store::ConsumerView;

/// Zero-copy blocking FIFO queue sampler with `chunk_size == batch_size` and zero headroom.
pub struct Fifo {
    batch_size: usize,
    read_pos: CachePadded<AtomicUsize>,
    /// Touched only by the single consumer thread.
    has_previous_batch: AtomicBool,
}

impl Fifo {
    pub fn new(batch_size: usize) -> Self {
        assert!(batch_size > 0, "batch_size must be > 0");
        Self {
            batch_size,
            read_pos: CachePadded::new(AtomicUsize::new(0)),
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
    fn live_size(&self, _claimed: &Claimed, committed: &Committed) -> usize {
        committed
            .head()
            .saturating_sub(self.read_pos.load(Ordering::Acquire))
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
        let read = self.read_pos.load(Ordering::Relaxed);
        let start = read % ring.capacity();
        self.read_pos
            .store(read + self.batch_size, Ordering::Release);
        self.has_previous_batch.store(true, Ordering::Relaxed);

        let arrays = (0..ring.num_arrays())
            .map(|i| ring.range_ptr(i, start, self.batch_size))
            .collect();
        (
            ConsumerView {
                arrays,
                count: self.batch_size,
                keys: None,
                probabilities: None,
                priorities: None,
            },
            false,
        )
    }

    fn pin_with(&mut self, ring: &mut RingBuffer, api: CudaApi) -> Result<(), PinError> {
        ring.pin_with(api)
    }
}
