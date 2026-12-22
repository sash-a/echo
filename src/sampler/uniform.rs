use std::cell::UnsafeCell;

use rand::rngs::SmallRng;
use rand::SeedableRng;

use crate::host_pinning::{CudaApi, PinError};
use crate::insert::{Claimed, Committed};
use crate::ring_buf::RingBuffer;
use crate::sampler::{safe_window, validate_replay_params, Sampler};
use crate::staging::PingPongStaging;
use crate::store::ConsumerView;

/// Without-replacement uniform replay sampler backed by ping-pong staging buffers.
pub struct Uniform {
    batch_size: usize,
    capacity: usize,
    chunk_size: usize,
    headroom: usize,
    sort_indices: bool,
    staging: PingPongStaging,
    /// Touched only by the single consumer thread.
    rng: UnsafeCell<SmallRng>,
}

impl Uniform {
    pub fn new(
        slot_bytes: Vec<usize>,
        batch_size: usize,
        capacity: usize,
        chunk_size: usize,
        headroom: usize,
        sort_indices: bool,
        seed: Option<u64>,
    ) -> Self {
        validate_replay_params(batch_size, capacity, chunk_size, headroom);

        let rng = match seed {
            Some(s) => SmallRng::seed_from_u64(s),
            None => rand::make_rng(),
        };

        Self {
            batch_size,
            capacity,
            chunk_size,
            headroom,
            sort_indices,
            staging: PingPongStaging::new(slot_bytes, batch_size),
            rng: UnsafeCell::new(rng),
        }
    }
}

// Safety: `rng` and `staging` are touched exclusively by the single consumer thread.
unsafe impl Sync for Uniform {}
// Safety: all fields are owned and safe to transfer across threads.
unsafe impl Send for Uniform {}

impl Sampler for Uniform {
    #[inline]
    fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    #[inline]
    fn headroom(&self) -> usize {
        self.headroom
    }

    #[inline]
    fn live_size(&self, claimed: &Claimed, committed: &Committed) -> usize {
        let (safe_start, h) = safe_window(claimed, committed, self.capacity);
        h.saturating_sub(safe_start)
    }

    #[inline]
    fn release_previous(&self, _claimed: &Claimed) -> bool {
        false
    }

    fn sample(
        &self,
        ring: &RingBuffer,
        claimed: &Claimed,
        committed: &Committed,
    ) -> (ConsumerView, bool) {
        let (safe_start, h) = safe_window(claimed, committed, self.capacity);
        let live = h.saturating_sub(safe_start);
        debug_assert!(live >= self.batch_size);

        // SAFETY: only the single consumer thread calls `sample`.
        let rng = unsafe { &mut *self.rng.get() };
        let mut offsets: Vec<usize> = rand::seq::index::sample(rng, live, self.batch_size).into_vec();
        if self.sort_indices {
            offsets.sort_unstable();
        }

        let ring_cap = ring.capacity();
        let mut keys = Vec::with_capacity(self.batch_size);
        let mut slots = Vec::with_capacity(self.batch_size);
        for offset in offsets {
            let pos = safe_start + offset;
            keys.push(pos as u64);
            slots.push(pos % ring_cap);
        }

        let arrays = self.staging.gather(ring, &slots);
        let probabilities = vec![1.0 / (live as f64); self.batch_size];

        // Advance write limit only after gathering so staging reads stay disjoint.
        let new_wl = h.saturating_add(self.headroom).max(self.capacity);
        let wake_producers = claimed.advance_write_limit(new_wl);

        (
            ConsumerView {
                arrays,
                count: self.batch_size,
                keys: Some(keys),
                probabilities: Some(probabilities),
                priorities: None,
            },
            wake_producers,
        )
    }

    fn pin_with(&mut self, _ring: &mut RingBuffer, api: CudaApi) -> Result<(), PinError> {
        self.staging.pin_with(api)
    }
}
