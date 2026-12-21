//! Non-blocking sampling strategies over a `Store`'s `RingBuffer`.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crossbeam_utils::CachePadded;
use rand::rngs::SmallRng;
use rand::SeedableRng;

use crate::host_pinning::{CudaApi, PinError};
use crate::ring_buf::RingBuffer;
use crate::staging::PingPongStaging;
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
    fn is_ready(&self, claimed: &Claimed, committed: &Committed) -> bool {
        self.live_size(claimed, committed) >= self.batch_size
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

/// Smallest multiple of `chunk_size` that is `>= max(chunk_size, batch_size)`.
pub fn default_uniform_headroom(chunk_size: usize, batch_size: usize) -> usize {
    assert!(chunk_size > 0, "chunk_size must be > 0");
    let min_headroom = chunk_size.max(batch_size);
    min_headroom.div_ceil(chunk_size) * chunk_size
}

/// Like [`default_uniform_headroom`], also covering `ceil(batch_size / spi)`.
/// Returns `None` if `spi` is invalid or the result overflows `usize`.
pub fn default_headroom_for_ratio(
    chunk_size: usize,
    batch_size: usize,
    samples_per_insert: f64,
) -> Option<usize> {
    assert!(chunk_size > 0, "chunk_size must be > 0");
    if !samples_per_insert.is_finite() || samples_per_insert <= 0.0 {
        return None;
    }
    let needed = (batch_size as f64 / samples_per_insert).ceil();
    if !needed.is_finite() || needed >= usize::MAX as f64 {
        return None;
    }
    let min_headroom = chunk_size.max(batch_size).max(needed as usize);
    min_headroom
        .checked_add(chunk_size - 1)
        .map(|v| (v / chunk_size) * chunk_size)
}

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
        assert!(batch_size > 0, "batch_size must be > 0");
        assert!(chunk_size > 0, "chunk_size must be > 0");
        assert!(capacity >= batch_size, "capacity must be >= batch_size");
        assert!(
            capacity >= 2 * chunk_size,
            "capacity must be >= 2 * chunk_size"
        );
        assert!(
            capacity.is_multiple_of(chunk_size),
            "capacity must be a multiple of chunk_size"
        );
        assert!(
            headroom > 0 && headroom.is_multiple_of(chunk_size),
            "headroom must be > 0 and a multiple of chunk_size"
        );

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

    #[inline]
    fn safe_window(&self, claimed: &Claimed, committed: &Committed) -> (usize, usize) {
        let wl = claimed.write_limit();
        let h = committed.head();
        let safe_start = wl
            .saturating_sub(claimed.ring_capacity())
            .max(h.saturating_sub(self.capacity));
        (safe_start, h)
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
    fn is_ready(&self, claimed: &Claimed, committed: &Committed) -> bool {
        self.live_size(claimed, committed) >= self.batch_size
    }

    #[inline]
    fn live_size(&self, claimed: &Claimed, committed: &Committed) -> usize {
        let (safe_start, h) = self.safe_window(claimed, committed);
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
        let (safe_start, h) = self.safe_window(claimed, committed);
        let live = h.saturating_sub(safe_start);
        debug_assert!(live >= self.batch_size);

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
