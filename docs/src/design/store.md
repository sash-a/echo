# Store

`src/store.rs` coordinates the replay buffer. `Store<S: Sampler, L: RateLimiter>`
owns the pre-allocated [`RingBuffer`](ring-buffer.md), [`Claimed` and
`Committed`](#claimed-and-committed) from `src/insert.rs`, the
[`Sampler`](sampler.md), the [`RateLimiter`](sampler.md#rate-limiter), and the
consumer/producer park-wake primitives.

`Store` is monomorphised across the `Sampler` × `RateLimiter` combinations so
the hot path has no dynamic dispatch; `src/py_bindings/mod.rs` erases
`Arc<Store<S, L>>` once behind a private `StoreOps` trait because PyO3
`#[pyclass]` cannot be generic.

## Sizing & headroom

`Store::new` takes logical `capacity` and queries `sampler.chunk_size()` and
`sampler.headroom()`:

- `capacity` must be a multiple of `chunk_size`, `>= batch_size`, and
  `>= 2 * chunk_size`.
- `headroom` must be a multiple of `chunk_size` (`0` for `Fifo`).
- The backing [`RingBuffer`](ring-buffer.md) is allocated with
  `ring_capacity = capacity + headroom` slots (`R`).

`RingBuffer` only knows `R`. The consumer-advanced `write_limit` starts at
logical `capacity`.

## `Claimed` and `Committed` {#claimed-and-committed}

Both structs use cache-padded atomics with interior mutability and are passed by
shared reference (`&Claimed`, `&Committed`) to `Sampler` — never behind a mutex.

| Struct / field | Owner | Role |
|---|---|---|
| `Claimed::claimed` | producers / drainers | Monotonic absolute cursor of the next `Slot` to claim (CAS). |
| `Claimed::write_limit` | single consumer | Monotonic upper bound on claimable `Slot` positions. Starts at `capacity`. |
| `Committed::chunk_committed[cid]` | producers / drainers | Monotonic non-reset per-chunk fill counter across ring laps. |
| `Committed::committed_head` | producers / drainers | Contiguous prefix of completely committed `Chunk`s. |

All positions are absolute (`usize` growing monotonically) and modded by `R`
only when addressing physical `Slot`s.

### Lock-free `Claimed::try_claim`

Every `Sampler` shares one claim loop (`Claimed::try_claim(want, rate_limiter, metrics)`):

1. Load `claimed` (`Relaxed`) and `write_limit` (`Acquire`).
2. If `claimed >= write_limit`, return `None`.
3. Recompute `rate_limiter.insert_allowance(claimed)` on every CAS attempt
   (compiles to `usize::MAX` for `Unconstrained`).
4. Cap `n = want.min(write_limit - claimed).min(in_chunk).min(max_allowance)`
   where `in_chunk = chunk_size - (claimed % chunk_size)`.
5. CAS `claimed -> claimed + n`. On failure, record `cas_failure` (detailed
   build) and retry.

Capping at the `Chunk` boundary means one reservation maps to exactly one
`Chunk` counter and never straddles two chunks.

### Monotonic non-reset `chunk_committed` counters

`Committed::commit(start_pos, n)` updates one chunk counter without ever
resetting it to zero:

```rust
let chunk_idx = start_pos / self.chunk_size;
let chunk_id = chunk_idx % num_chunks;
let lap = chunk_idx / num_chunks;
let target = (lap + 1) * self.chunk_size;
let prev = self.chunk_committed[chunk_id].fetch_add(n, Ordering::SeqCst);
if prev + n != target {
    return None;
}
```

Only the caller whose `fetch_add(n)` lands the counter at `(lap + 1) * chunk_size`
loops to advance `committed_head` via CAS while subsequent chunks have also
reached their own lap targets. `SeqCst` orders chunk completion with
`committed_head` advancement across threads and publishes both payload bytes
and optional `initial_priorities` written under claim.

## The claim-write-commit dance

`Store::insert(samples, priorities, metrics)` is the single insert path (used by
both the async drainer pool and in-process `submit()` via a thread-local Tokio
`current_thread` runtime in `src/py_bindings/mod.rs`):

1. **Claim.** Call `claimed.try_claim(samples.len() - done, rate_limiter, metrics)`.
2. **Write.** Copy each array slice into `ring.slot_mut(slot, j)`. When
   `S::HAS_PRIORITIES`, also call `sampler.write_initial_priority(slot, p)`
   while holding the uncommitted `Chunk`.
3. **Commit.** Call `committed.commit(start, n)`. If `committed_head` advances
   and `is_sample_ready()` is true, notify the consumer.

If `try_claim` returns `None`, `wait_for_space()` registers
`space_available.notified()`, increments `producer_waiters` (`SeqCst` via
`WaiterGuard`), rechecks `shutdown` and `claimed.has_space(rate_limiter)`
(`SeqCst`), and awaits `space_available`.

## Centralised park/wake

`Store` owns the sole blocking primitives; `Sampler` and `RateLimiter` never
lock or park:

- **Consumer wake:** `consumer_mu: Mutex<()>` + `consumer_cv: Condvar`.
- **Producer wake:** `space_available: Notify` guarded by `producer_waiters`
  so `maybe_wake_producers()` skips `notify_waiters()` when nobody is waiting.
- **Shutdown:** sets `shutdown = true` (`SeqCst`), notifies `consumer_cv`, and
  calls `space_available.notify_waiters()`.

## Consumer path & `release_previous`

On entry to `sample()` / `try_sample()`:

1. Call `sampler.release_previous(&self.claimed)` and wake producers if it
   returns `true` (`Fifo` advances `write_limit` by `batch_size`; `Uniform` and
   `Prioritised` return `false` because they advance `write_limit` after
   gathering into ping-pong staging buffers).
2. Check `is_sample_ready()` (computes `live_size` once, checks
   `live >= batch_size`, and consults `rate_limiter.can_sample`).
3. Call `finish_sample()`, which invokes `sampler.sample(...)` and
   `rate_limiter.on_sample(view.count)`, waking producers if either moved.
