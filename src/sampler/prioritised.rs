use std::cell::UnsafeCell;

use crossbeam::queue::SegQueue;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

use crate::host_pinning::{CudaApi, PinError};
use crate::insert::{Claimed, Committed};
use crate::ring_buf::RingBuffer;
use crate::sampler::{safe_window, validate_replay_params, Sampler};
use crate::staging::PingPongStaging;
use crate::store::ConsumerView;
use crate::sum_tree::SumTree;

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
            w.min(MAX_SAFE_WEIGHT)
        } else {
            MAX_SAFE_WEIGHT
        }
    }
}

struct Drawn {
    slot: usize,
    key: u64,
    weight: f64,
    priority: f64,
}

fn finite_total(tree: &mut SumTree) -> f64 {
    let total = tree.total();
    if total.is_finite() && total >= 0.0 {
        total
    } else {
        tree.rebuild();
        tree.total()
    }
}

fn draw_weighted_slot(tree: &mut SumTree, rng: &mut SmallRng) -> Option<usize> {
    let cur_total = finite_total(tree);
    if !cur_total.is_finite() || cur_total <= 0.0 {
        return None;
    }
    let target = rng.random_range(0.0..cur_total);
    if let Some(slot) = tree.sample_prefix(target) {
        return Some(slot);
    }
    tree.rebuild();
    let retry_total = tree.total();
    if !retry_total.is_finite() || retry_total <= 0.0 {
        return None;
    }
    tree.sample_prefix(rng.random_range(0.0..retry_total))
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
        validate_replay_params(batch_size, capacity, chunk_size, headroom);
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
            // SAFETY: chunk commit's SeqCst published this slot before `committed_head` reached `h`.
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
    fn has_priorities(&self) -> bool {
        true
    }

    #[inline]
    fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    #[inline]
    fn headroom(&self) -> usize {
        self.headroom
    }

    #[inline]
    fn write_initial_priority(&self, slot: usize, priority: Option<f64>) {
        debug_assert!(slot < self.ring_capacity);
        let val = priority.unwrap_or(f64::NAN);
        // SAFETY: caller exclusively owns this uncommitted slot under claim.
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
        let st = unsafe { &mut *self.state.get() };
        self.sync_tree(st, safe_start, h);

        let initial_total = finite_total(&mut st.tree);

        let mut drawn: Vec<Drawn> = Vec::with_capacity(self.batch_size);
        while drawn.len() < self.batch_size {
            let Some(slot) = draw_weighted_slot(&mut st.tree, &mut st.rng) else {
                break;
            };
            let item = Drawn {
                slot,
                key: st.slot_keys[slot],
                weight: st.slot_weights[slot],
                priority: st.slot_priorities[slot],
            };
            st.tree.set(slot, 0.0);
            drawn.push(item);
        }

        for item in &drawn {
            st.tree.set(item.slot, item.weight);
        }

        // Fill any shortfall uniformly without replacement across unselected live slots.
        let remaining = self.batch_size - drawn.len();
        if remaining > 0 {
            let mut selected = vec![false; live];
            for item in &drawn {
                selected[(item.key as usize) - safe_start] = true;
            }
            let unselected: Vec<usize> = (0..live).filter(|&offset| !selected[offset]).collect();
            debug_assert!(unselected.len() >= remaining);
            let chosen = rand::seq::index::sample(&mut st.rng, unselected.len(), remaining);
            for ci in chosen {
                let pos = safe_start + unselected[ci];
                let slot = pos % self.ring_capacity;
                drawn.push(Drawn {
                    slot,
                    key: st.slot_keys[slot],
                    weight: st.slot_weights[slot],
                    priority: st.slot_priorities[slot],
                });
            }
        }

        if self.sort_indices {
            drawn.sort_unstable_by_key(|item| item.key);
        }

        let use_base_prob = initial_total > 0.0 && initial_total.is_finite();
        let uniform_prob = 1.0 / (live as f64);
        let mut slots = Vec::with_capacity(self.batch_size);
        let mut keys = Vec::with_capacity(self.batch_size);
        let mut probabilities = Vec::with_capacity(self.batch_size);
        let mut priorities = Vec::with_capacity(self.batch_size);
        for item in drawn {
            slots.push(item.slot);
            keys.push(item.key);
            probabilities.push(if use_base_prob {
                item.weight / initial_total
            } else {
                uniform_prob
            });
            priorities.push(item.priority);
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
