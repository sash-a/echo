# Sampler & rate limiter

`src/sampler.rs` defines the `Sampler` trait and its three implementations
(`Fifo`, `Uniform`, `Prioritised`). Supporting pieces live in `src/staging.rs`
(`PingPongStaging`), `src/sum_tree.rs` (`SumTree`), and `src/rate_limiter.rs`
(`RateLimiter`, `Unconstrained`, `RatioLimiter`).

All `Sampler` and `RateLimiter` implementations are non-blocking atomic or
consumer-owned state machines: they never lock, never park, and never re-enter
[`Store`](store.md).

## `Sampler` trait

```rust
pub trait Sampler: Send + Sync {
    const HAS_PRIORITIES: bool = false;
    fn chunk_size(&self) -> usize;
    fn headroom(&self) -> usize;
    fn has_priorities(&self) -> bool { false }
    fn write_initial_priority(&self, _slot: usize, _priority: Option<f64>) {}
    fn update_priorities(&self, _keys: Vec<u64>, _priorities: Vec<f64>) -> Result<(), &'static str> {
        Err("update_priorities is only supported for Prioritised sampler")
    }
    fn is_ready(&self, claimed: &Claimed, committed: &Committed) -> bool;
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
  `release_previous` (called on entry to the next `sample()`) calls
  `claimed.fetch_add_write_limit(batch_size)` and returns `true` so `Store`
  wakes waiting producers.
- **`Uniform` and `Prioritised`** compute the safe live window from
  `wl = claimed.write_limit()` and `h = committed.head()`:

  ```rust
  let safe_start = wl
      .saturating_sub(ring_capacity)
      .max(h.saturating_sub(capacity));
  ```

  Every committed `Slot` in `[safe_start, h)` is disjoint from writable
  positions `[claimed, wl)` because colliding requires `pos + R >= wl`. After
  gathering into `PingPongStaging`, `sample()` advances `write_limit` to
  `max(h + headroom, capacity)` via `claimed.advance_write_limit(new_wl)` and
  returns that boolean so `Store` wakes waiting producers if it moved.

Default headroom helpers:

- `default_uniform_headroom(chunk_size, batch_size)`: smallest multiple of
  `chunk_size` that is `>= max(chunk_size, batch_size)`.
- `default_headroom_for_ratio(chunk_size, batch_size, samples_per_insert)`:
  smallest multiple of `chunk_size` that is
  `>= max(chunk_size, batch_size, ceil(batch_size / samples_per_insert))`.

## `Fifo`

- `read_pos: CachePadded<AtomicUsize>` tracks the next absolute slot to read.
- `has_previous_batch: AtomicBool` is touched only by the single consumer.
- `live_size` returns `committed.head().saturating_sub(read_pos)`.
- `sample()` builds `ConsumerView` directly via `ring.range_ptr(i, start, batch_size)`
  with zero staging buffers and `keys = probabilities = priorities = None`.
- `pin_with` delegates to `ring.pin_with(api)`.

## `Uniform`

- Uses consumer-owned `SmallRng` (seeded via `SmallRng::seed_from_u64` when
  `seed` is provided) and `rand::seq::index::sample(rng, live, batch_size)` for
  exact without-replacement sampling over `[safe_start, h)`.
- When `sort_indices` is `true`, sorts offsets ascending (axis-0 age ordering,
  trading shuffle order for more sequential reads during gather).
- Gathers selected slots into `PingPongStaging` array-major.
- Returns `keys = [pos as u64; batch_size]`,
  `probabilities = [1.0 / live; batch_size]`, and `priorities = None`.
- `pin_with` delegates to `self.staging.pin_with(api)`.

## `Prioritised`

`Prioritised` keeps its `SumTree` exclusively on the single consumer thread
(no table-wide mutex on ingress):

- **Producer side:** While holding an uncommitted `Chunk`, writers store an
  optional initial priority in `initial_priorities[slot]: UnsafeCell<f64>`
  (`f64::NAN` sentinel for `None`). The chunk's `SeqCst` commit in
  [`Committed::commit`](store.md#monotonic-non-reset-chunk_committed-counters)
  publishes those values with zero extra atomics.
- **Update queue:** `update_priorities(keys, priorities)` validates finite
  non-negative values and matching lengths, then pushes `(keys, priorities)`
  onto a lock-free `crossbeam::queue::SegQueue`.
- **Consumer sync (`sync_tree`)** runs at the start of every `sample()` in
  three steps:
  1. **Evict** positions `[prev_safe_start, safe_start)` leaving the live
     window (matching `slot_keys[slot] == pos as u64` before zeroing).
  2. **Drain `pending_updates`** before ingesting new slots so omitted initial
     priorities inherit the latest `max_priority`. Updates whose key does not
     match `slot_keys[slot]` or lies outside `[safe_start, prev_h)` are
     silently ignored.
  3. **Ingest** newly committed positions `[max(prev_h, safe_start), h)`.
     `NaN` entries receive `max_priority` (initialized to `1.0` and raised by
     higher explicit priorities from inserts or updates).
- **Weight conversion:** `priority == 0.0` maps explicitly to `0.0` (avoiding
  `0.0.powf(0.0) == 1.0` when `alpha == 0.0`); positive weights are clamped to
  `MAX_SAFE_WEIGHT = 1e150` so tree sums stay finite.
- **Without-replacement draw:** Walk the `SumTree` `batch_size` times, setting
  each drawn leaf to `0.0` temporarily in `O(log R)` and restoring all drawn
  weights afterwards. If fewer than `batch_size` live items have positive
  weight, fill the shortfall uniformly without replacement from unselected live
  slots.
- **Metadata:** Returns `keys`, order-independent base `probabilities`
  (`item.weight / initial_total`, or `1.0 / live` when `initial_total` is zero
  or non-finite), and raw `priorities`. Optionally sorts drawn items by `key`
  when `sort_indices` is `true`.

## `SumTree` (`src/sum_tree.rs`)

Binary segment tree over `ring_capacity` non-negative `f64` leaves (`tree_cap`
rounded up to a power of two). `set(slot, weight)` recomputes ancestors
bottom-up directly from children (no subtraction cancellation). Every
`ring_capacity.max(1024)` mutations — and on non-finite total or failed prefix
walk — `rebuild()` recomputes all internal nodes bottom-up from the leaves to
eliminate floating-point drift.

## Ping-pong staging buffers (`src/staging.rs`) {#ping-pong-staging-buffers}

`PingPongStaging` allocates two banks upfront, each holding `num_arrays`
contiguous `Vec<u8>` allocations of `batch_size * slot_bytes[a]` bytes
(`2 * batch_size * bytes_per_sample` total).

- `active` starts at `1`, so the first `gather` flips to bank `0` and
  subsequent calls alternate `0, 1, 0, 1, ...`.
- `gather` copies selected slots array-major (`for array { for slot { copy } }`)
  into the inactive bank and returns `(ptr, len)` pairs matching
  `ConsumerView::arrays`.
- `pin_with` registers all `2 * num_arrays` buffers with all-or-nothing
  rollback; `Drop` unregisters them before the `Vec`s are freed.

## `RateLimiter` (`src/rate_limiter.rs`)

```rust
pub trait RateLimiter: Send + Sync {
    const IS_UNCONSTRAINED: bool = false;
    fn insert_allowance(&self, claimed: usize) -> usize;
    fn can_sample(&self, live_size: usize, committed_head: usize) -> bool;
    fn on_sample(&self, count: usize) -> bool;
}
```

- **`Unconstrained`**: zero-sized type with `IS_UNCONSTRAINED = true`; compiles
  away completely on both insert and sample paths.
- **`RatioLimiter`**: single atomic implementation backing both `MinSize`
  (`min_diff = -inf`, `max_diff = +inf`) and `SampleToInsertRatio`
  (`center = min_size_to_sample * samples_per_insert`,
  `min_diff = center - error_buffer`, `max_diff = center + error_buffer`).
  Tracks cumulative `samples: CachePadded<AtomicUsize>` with `SeqCst` paired
  against `Store::producer_waiters`. `insert_allowance(claimed)` computes the
  floor of `(samples + max_diff) / samples_per_insert` and steps down by one
  `f64` ULP if rounding would overshoot `max_diff`.
