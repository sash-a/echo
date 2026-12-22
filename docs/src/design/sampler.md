# Sampler & rate limiter

`src/sampler/` defines the `Sampler` trait (`mod.rs`) with one file per
implementation (`fifo.rs`, `uniform.rs`, `prioritised.rs`). Supporting pieces
live in `src/staging.rs` (`PingPongStaging`), `src/sum_tree.rs` (`SumTree`),
and `src/rate_limiter.rs` (`RateLimiter`, `Unconstrained`, `RatioLimiter`).

All `Sampler` and `RateLimiter` implementations are non-blocking atomic or
consumer-owned state machines: they never lock, never park, and never re-enter
[`Store`](store.md).

## `Sampler` trait (`src/sampler/mod.rs`)

```rust
pub trait Sampler: Send + Sync {
    const HAS_PRIORITIES: bool = false;
    fn chunk_size(&self) -> usize;
    fn headroom(&self) -> usize;
    fn write_initial_priority(&self, _slot: usize, _priority: Option<f64>) {}
    fn update_priorities(&self, _keys: Vec<u64>, _priorities: Vec<f64>) -> Result<(), &'static str> {
        Err("update_priorities is only supported for Prioritised sampler")
    }
    fn live_size(&self, claimed: &Claimed, committed: &Committed) -> usize;
    fn release_previous(&self, claimed: &Claimed) -> bool;
    fn sample(&self, ring: &RingBuffer, claimed: &Claimed, committed: &Committed) -> (ConsumerView, bool);
    fn pin_with(&mut self, ring: &mut RingBuffer, api: CudaApi) -> Result<(), PinError>;
}
```

`HAS_PRIORITIES` lets `Store` and `ingress` eliminate priority writes and
vectors at compile time for `Fifo` and `Uniform`.

## Consumer-advanced `Write Limit` and safe window

Producers never evict slots or advance a tail cursor. `Store` sizes
`RingBuffer` to `R = capacity + headroom` and starts `write_limit` at logical
`capacity`.

- **`Fifo`** sets `chunk_size = batch_size` and `headroom = 0`.
  `release_previous` (called on entry to the next `sample()`) advances
  `write_limit` by `batch_size` and returns `true`.
- **`Uniform` and `Prioritised`** share `safe_window(claimed, committed, capacity)`:

  ```rust
  let safe_start = wl
      .saturating_sub(claimed.ring_capacity())
      .max(h.saturating_sub(capacity));
  ```

  Every committed `Slot` in `[safe_start, h)` is disjoint from writable
  positions `[claimed, wl)`. After gathering into `PingPongStaging`, `sample()`
  advances `write_limit` to `max(h + headroom, capacity)` via
  `claimed.advance_write_limit(new_wl)`.

`default_headroom(chunk_size, batch_size, samples_per_insert)` returns the
smallest multiple of `chunk_size` covering `max(chunk_size, batch_size)` and,
when `samples_per_insert` is `Some(spi)`, `ceil(batch_size / spi)`.

## `Fifo` (`src/sampler/fifo.rs`)

- `read_pos: CachePadded<AtomicUsize>` tracks the next absolute slot to read.
- `live_size` returns `committed.head().saturating_sub(read_pos)`.
- `sample()` returns zero-copy `ring.range_ptr(i, start, batch_size)` views
  with `keys = probabilities = priorities = None`.
- `pin_with` delegates to `ring.pin_with(api)`.

## `Uniform` (`src/sampler/uniform.rs`)

- Uses consumer-owned `SmallRng` and `rand::seq::index::sample` for exact
  without-replacement sampling over `[safe_start, h)`.
- When `sort_indices` is `true`, sorts offsets ascending (axis-0 age ordering).
- Gathers selected slots array-major into `PingPongStaging`.
- Returns `keys`, `probabilities` (`1.0 / live`), and `priorities = None`.
- `pin_with` delegates to `self.staging.pin_with(api)`.

## `Prioritised` (`src/sampler/prioritised.rs`)

`Prioritised` keeps its `SumTree` exclusively on the single consumer thread:

- **Producer side:** While holding an uncommitted `Chunk`, writers store an
  optional initial priority in `initial_priorities[slot]: UnsafeCell<f64>`
  (`f64::NAN` sentinel for `None`), published by the chunk's `SeqCst` commit.
- **Update queue:** `update_priorities(keys, priorities)` validates finite
  non-negative values and matching lengths, then pushes onto a lock-free
  `SegQueue`.
- **Consumer sync (`sync_tree`)** runs at the start of every `sample()`:
  1. Evict positions leaving `[safe_start, h)`.
  2. Drain `pending_updates` before ingesting new slots so omitted priorities
     inherit the latest `max_priority` (stale keys are silently ignored).
  3. Ingest newly committed positions (`NaN` inherits `max_priority`, starting
     at `1.0`).
- **Weight conversion:** `priority == 0.0` maps explicitly to `0.0` (avoiding
  `0.0.powf(0.0) == 1.0` when `alpha == 0.0`); positive weights are clamped to
  `MAX_SAFE_WEIGHT = 1e150`.
- **Without-replacement draw:** Temporarily zero and restore drawn leaves in
  `O(log R)`. Any shortfall when fewer than `batch_size` live items have
  positive weight is filled uniformly without replacement from unselected live
  slots.
- **Metadata:** Returns `keys`, order-independent base `probabilities`
  (`item.weight / initial_total`, or `1.0 / live` when total is zero or
  non-finite), and raw `priorities`.

## `SumTree` (`src/sum_tree.rs`)

Binary segment tree over `ring_capacity` non-negative `f64` leaves (`tree_cap`
rounded up to a power of two). `set(slot, weight)` recomputes ancestors
bottom-up from children (no subtraction cancellation). Every
`ring_capacity.max(1024)` mutations — and on non-finite total or failed prefix
walk — `rebuild()` recomputes all internal nodes from the leaves.

## Ping-pong staging buffers (`src/staging.rs`) {#ping-pong-staging-buffers}

`PingPongStaging` allocates two banks upfront, each holding `num_arrays`
contiguous `Vec<u8>` allocations of `batch_size * slot_bytes[a]` bytes
(`2 * batch_size * bytes_per_sample` total).

- `active` starts at `1`, so successive `gather` calls alternate banks
  `0, 1, 0, 1, ...`.
- `gather` copies selected slots array-major into the inactive bank and returns
  `(ptr, len)` pairs matching `ConsumerView::arrays`.
- `pin_with` registers all `2 * num_arrays` buffers with all-or-nothing
  rollback; `Drop` unregisters them before the `Vec`s are freed.

## `RateLimiter` (`src/rate_limiter.rs`) {#rate-limiter}

```rust
pub trait RateLimiter: Send + Sync {
    fn insert_allowance(&self, claimed: usize) -> usize;
    fn can_sample(&self, live_size: usize, committed_head: usize) -> bool;
    fn on_sample(&self, count: usize) -> bool;
}
```

- **`Unconstrained`**: zero-sized type returning `usize::MAX`, `true`, `false`
  so `Store` and `Claimed` call the trait directly with zero wrapper helpers.
- **`RatioLimiter`**: backs both `MinSize` (`min_diff = -inf`, `max_diff = +inf`)
  and `SampleToInsertRatio` (`min_diff <= inserts * samples_per_insert - samples <= max_diff`
  around `center = min_size_to_sample * samples_per_insert`). Tracks cumulative
  `samples: CachePadded<AtomicUsize>` with `SeqCst` paired against
  `Store::producer_waiters`, and `insert_allowance` steps down by one `f64` ULP
  if rounding would overshoot `max_diff`.
