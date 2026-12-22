pub mod fifo;
pub mod prioritised;
pub mod uniform;

pub use fifo::Fifo;
pub use prioritised::Prioritised;
pub use uniform::Uniform;

use crate::host_pinning::{CudaApi, PinError};
use crate::insert::{Claimed, Committed};
use crate::ring_buf::RingBuffer;
use crate::store::ConsumerView;

/// Strategy owning readiness, batch selection, write-limit advancement, and
/// any staging buffers. Implementations must stay non-blocking.
pub trait Sampler: Send + Sync {
    /// Whether this sampler accepts per-sample priorities.
    fn has_priorities(&self) -> bool {
        false
    }

    /// Number of slots per claim/commit chunk.
    fn chunk_size(&self) -> usize;

    /// Extra slots allocated beyond logical capacity in the backing ring.
    fn headroom(&self) -> usize;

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

/// Smallest multiple of `chunk_size` covering `max(chunk_size, batch_size)` and,
/// when `samples_per_insert` is given, `ceil(batch_size / spi)`.
pub fn default_headroom(
    chunk_size: usize,
    batch_size: usize,
    samples_per_insert: Option<f64>,
) -> Option<usize> {
    assert!(chunk_size > 0, "chunk_size must be > 0");
    let mut min_headroom = chunk_size.max(batch_size);
    if let Some(spi) = samples_per_insert {
        if !spi.is_finite() || spi <= 0.0 {
            return None;
        }
        let needed = (batch_size as f64 / spi).ceil();
        if !needed.is_finite() || needed >= usize::MAX as f64 {
            return None;
        }
        min_headroom = min_headroom.max(needed as usize);
    }
    min_headroom
        .checked_add(chunk_size - 1)
        .map(|v| (v / chunk_size) * chunk_size)
}

#[inline]
pub(crate) fn safe_window(
    claimed: &Claimed,
    committed: &Committed,
    capacity: usize,
) -> (usize, usize) {
    let wl = claimed.write_limit();
    let h = committed.head();
    let safe_start = wl
        .saturating_sub(claimed.ring_capacity())
        .max(h.saturating_sub(capacity));
    (safe_start, h)
}

pub(crate) fn validate_replay_params(
    batch_size: usize,
    capacity: usize,
    chunk_size: usize,
    headroom: usize,
) {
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
}
