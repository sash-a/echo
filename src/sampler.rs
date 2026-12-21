//! Non-blocking sampling strategies over a `Store`'s `RingBuffer`.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crossbeam::queue::SegQueue;
use crossbeam_utils::CachePadded;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

use crate::host_pinning::{CudaApi, PinError};
use crate::ring_buf::RingBuffer;
use crate::staging::PingPongStaging;
use crate::store::{Claimed, Committed, ConsumerView};
use crate::sum_tree::SumTree;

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

    /// Queue updated priorities for existing keys (if supported).
    fn update_priorities(
        &self,
        _keys: Vec<u64>,
        _priorities: Vec<f64>,
    ) -> Result<(), &'static str> {
        Err("update_priorities is only supported for Prioritised sampler")
    }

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

const EMPTY_KEY: u64 = u64::MAX;
// Caps overflowing `p.powf(alpha)` so sum-tree totals stay finite.
const MAX_SAFE_WEIGHT: f64 = 1e150;

#[inline]
fn priority_to_weight(priority: f64, alpha: f64) -> f64 {
    if priority == 0.0 {
        // Explicit zero avoids 0.0_f64.powf(0.0) == 1.0 when alpha == 0.0.
        0.0
    } else {
        let w = priority.powf(alpha);
        if w.is_finite() {
            w
        } else {
            MAX_SAFE_WEIGHT
        }
    }
}

struct PrioritisedState {
    tree: SumTree,
    slot_keys: Box<[u64]>,
    slot_priorities: Box<[f64]>,
    slot_weights: Box<[f64]>,
    prev_safe_start: usize,
    prev_h: usize,
    max_priority: f64,
    rng: SmallRng,
}

/// Without-replacement prioritised replay sampler backed by a consumer-owned
/// `f64` sum tree and ping-pong staging buffers.
pub struct Prioritised {
    batch_size: usize,
    capacity: usize,
    chunk_size: usize,
    headroom: usize,
    ring_capacity: usize,
    alpha: f64,
    sort_indices: bool,
    staging: PingPongStaging,
    initial_priorities: Box<[UnsafeCell<f64>]>,
    pending_updates: SegQueue<(Vec<u64>, Vec<f64>)>,
    /// Touched only by the single consumer thread.
    state: UnsafeCell<PrioritisedState>,
}

impl Prioritised {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        slot_bytes: Vec<usize>,
        batch_size: usize,
        capacity: usize,
        chunk_size: usize,
        headroom: usize,
        priority_exponent: f64,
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
        assert!(
            priority_exponent.is_finite() && priority_exponent >= 0.0,
            "priority_exponent must be finite and >= 0"
        );

        let ring_capacity = capacity + headroom;
        let rng = match seed {
            Some(s) => SmallRng::seed_from_u64(s),
            None => rand::make_rng(),
        };
        let initial_priorities = (0..ring_capacity)
            .map(|_| UnsafeCell::new(f64::NAN))
            .collect::<Vec<_>>()
            .into_boxed_slice();

        Self {
            batch_size,
            capacity,
            chunk_size,
            headroom,
            ring_capacity,
            alpha: priority_exponent,
            sort_indices,
            staging: PingPongStaging::new(slot_bytes, batch_size),
            initial_priorities,
            pending_updates: SegQueue::new(),
            state: UnsafeCell::new(PrioritisedState {
                tree: SumTree::new(ring_capacity),
                slot_keys: vec![EMPTY_KEY; ring_capacity].into_boxed_slice(),
                slot_priorities: vec![0.0; ring_capacity].into_boxed_slice(),
                slot_weights: vec![0.0; ring_capacity].into_boxed_slice(),
                prev_safe_start: 0,
                prev_h: 0,
                max_priority: 1.0,
                rng,
            }),
        }
    }

    #[inline]
    fn safe_window(&self, claimed: &Claimed, committed: &Committed) -> (usize, usize) {
        let wl = claimed.write_limit();
        let h = committed.head();
        let safe_start = wl
            .saturating_sub(self.ring_capacity)
            .max(h.saturating_sub(self.capacity));
        (safe_start, h)
    }

    /// Sync evictions, queued priority updates, and newly committed slots into the tree.
    fn sync_tree(&self, st: &mut PrioritisedState, safe_start: usize, h: usize) {
        let ring_cap = self.ring_capacity;

        // 1. Evict positions that left the live window.
        let evict_start = st.prev_safe_start.max(safe_start.saturating_sub(ring_cap));
        for pos in evict_start..safe_start {
            let slot = pos % ring_cap;
            if st.slot_keys[slot] == pos as u64 {
                st.slot_keys[slot] = EMPTY_KEY;
                st.slot_priorities[slot] = 0.0;
                st.slot_weights[slot] = 0.0;
                st.tree.set(slot, 0.0);
            }
        }

        // 2. Drain updates before ingesting so new None-priority items inherit latest max_priority.
        while let Some((keys, priorities)) = self.pending_updates.pop() {
            for (k, p) in keys.into_iter().zip(priorities) {
                let slot = (k as usize) % ring_cap;
                if st.slot_keys[slot] == k && k >= safe_start as u64 && k < st.prev_h as u64 {
                    if p > st.max_priority {
                        st.max_priority = p;
                    }
                    let w = priority_to_weight(p, self.alpha);
                    st.slot_priorities[slot] = p;
                    st.slot_weights[slot] = w;
                    st.tree.set(slot, w);
                }
            }
        }

        // 3. Ingest newly committed positions; chunk commit's SeqCst publishes initial_priorities.
        let ingest_start = st.prev_h.max(safe_start);
        for pos in ingest_start..h {
            let slot = pos % ring_cap;
            let raw = unsafe { *self.initial_priorities[slot].get() };
            let p = if raw.is_nan() {
                st.max_priority
            } else {
                if raw > st.max_priority {
                    st.max_priority = raw;
                }
                raw
            };
            let w = priority_to_weight(p, self.alpha);
            st.slot_keys[slot] = pos as u64;
            st.slot_priorities[slot] = p;
            st.slot_weights[slot] = w;
            st.tree.set(slot, w);
        }

        st.prev_safe_start = safe_start;
        st.prev_h = h;
    }
}

// Safety: `state` and `staging` are consumer-only; `initial_priorities` is
// synchronized by chunk claim/commit; `pending_updates` is lock-free MPSC.
unsafe impl Sync for Prioritised {}
// Safety: all fields are owned and safe to transfer across threads.
unsafe impl Send for Prioritised {}

impl Sampler for Prioritised {
    #[inline]
    fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    #[inline]
    fn headroom(&self) -> usize {
        self.headroom
    }

    #[inline]
    fn has_priorities(&self) -> bool {
        true
    }

    #[inline]
    fn write_initial_priority(&self, slot: usize, priority: Option<f64>) {
        debug_assert!(slot < self.ring_capacity);
        let val = priority.unwrap_or(f64::NAN);
        unsafe { *self.initial_priorities[slot].get() = val };
    }

    fn update_priorities(
        &self,
        keys: Vec<u64>,
        priorities: Vec<f64>,
    ) -> Result<(), &'static str> {
        if keys.len() != priorities.len() {
            return Err("keys and priorities must have the same length");
        }
        if !priorities.iter().all(|&p| p.is_finite() && p >= 0.0) {
            return Err("priorities must be finite and >= 0");
        }
        if !keys.is_empty() {
            self.pending_updates.push((keys, priorities));
        }
        Ok(())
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

        let st = unsafe { &mut *self.state.get() };
        self.sync_tree(st, safe_start, h);

        let mut initial_total = st.tree.total();
        if !initial_total.is_finite() || initial_total < 0.0 {
            st.tree.rebuild();
            initial_total = st.tree.total();
        }

        let mut drawn: Vec<(usize, u64, f64, f64)> = Vec::with_capacity(self.batch_size);
        while drawn.len() < self.batch_size {
            let mut cur_total = st.tree.total();
            if !cur_total.is_finite() || cur_total < 0.0 {
                st.tree.rebuild();
                cur_total = st.tree.total();
            }
            if !cur_total.is_finite() || cur_total <= 0.0 {
                break;
            }
            let target = st.rng.random_range(0.0..cur_total);
            let slot = match st.tree.sample_prefix(target) {
                Some(s) => s,
                None => {
                    st.tree.rebuild();
                    let retry_total = st.tree.total();
                    if !retry_total.is_finite() || retry_total <= 0.0 {
                        break;
                    }
                    let retry_target = st.rng.random_range(0.0..retry_total);
                    match st.tree.sample_prefix(retry_target) {
                        Some(s) => s,
                        None => break,
                    }
                }
            };
            let key = st.slot_keys[slot];
            let orig_weight = st.slot_weights[slot];
            let orig_priority = st.slot_priorities[slot];
            st.tree.set(slot, 0.0);
            drawn.push((slot, key, orig_weight, orig_priority));
        }

        for &(slot, _, orig_weight, _) in &drawn {
            st.tree.set(slot, orig_weight);
        }

        // Fill any shortfall uniformly without replacement across unselected live slots.
        let remaining = self.batch_size - drawn.len();
        if remaining > 0 {
            let mut selected = vec![false; live];
            for &(_, key, _, _) in &drawn {
                selected[(key as usize) - safe_start] = true;
            }
            let unselected: Vec<usize> = (0..live).filter(|&offset| !selected[offset]).collect();
            debug_assert!(unselected.len() >= remaining);
            let chosen = rand::seq::index::sample(&mut st.rng, unselected.len(), remaining);
            for ci in chosen {
                let pos = safe_start + unselected[ci];
                let slot = pos % self.ring_capacity;
                drawn.push((
                    slot,
                    st.slot_keys[slot],
                    st.slot_weights[slot],
                    st.slot_priorities[slot],
                ));
            }
        }

        if self.sort_indices {
            drawn.sort_unstable_by_key(|entry| entry.1);
        }

        let use_base_prob = initial_total > 0.0 && initial_total.is_finite();
        let uniform_prob = 1.0 / (live as f64);
        let mut slots = Vec::with_capacity(self.batch_size);
        let mut keys = Vec::with_capacity(self.batch_size);
        let mut probabilities = Vec::with_capacity(self.batch_size);
        let mut priorities = Vec::with_capacity(self.batch_size);
        for (slot, key, orig_weight, orig_priority) in drawn {
            slots.push(slot);
            keys.push(key);
            probabilities.push(if use_base_prob {
                orig_weight / initial_total
            } else {
                uniform_prob
            });
            priorities.push(orig_priority);
        }

        let arrays = self.staging.gather(ring, &slots);

        // Advance write limit only after gathering so staging reads stay disjoint.
        let new_wl = h.saturating_add(self.headroom).max(self.capacity);
        let wake_producers = claimed.advance_write_limit(new_wl);

        (
            ConsumerView {
                arrays,
                count: self.batch_size,
                keys: Some(keys),
                probabilities: Some(probabilities),
                priorities: Some(priorities),
            },
            wake_producers,
        )
    }

    fn pin_with(&mut self, _ring: &mut RingBuffer, api: CudaApi) -> Result<(), PinError> {
        self.staging.pin_with(api)
    }
}
