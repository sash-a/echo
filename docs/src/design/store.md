# Store

`src/store.rs` coordinates the replay buffer. `Store<S: Sampler, L: RateLimiter>`
owns the pre-allocated [`RingBuffer`](ring-buffer.md), the atomic
[`Claimed`](#claimed-and-committed) and [`Committed`](#claimed-and-committed)
structs, the [`Sampler`](sampler.md), the `RateLimiter`, and
the sole consumer/producer park-wake primitives.

`Store` is monomorphised across the 3 `Sampler`s × 2 `RateLimiter`s (6
combinations) so the hot path has no dynamic dispatch, and erased once behind
`StoreOps` for `PyServer` and inside [`DrainerPool::new<S, L>`](ingress.md).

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

## `Claimed` and `Committed`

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

### Unified lock-free `try_claim_with`

Every `Sampler` shares one claim loop (`Claimed::try_claim_with`):

1. Load `claimed` (`Relaxed`) and `write_limit` (`Acquire`).
2. If `claimed >= write_limit`, return `None`.
3. Recompute `max_allowance = allowance_for(claimed)` on every CAS attempt so
   concurrent drainers never overshoot a shared `RateLimiter` (always
   `usize::MAX` when `L::IS_UNCONSTRAINED`).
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
and optional `initial_priorities` written under claim. Because counters are
never reset, there is no reset mutex and no ABA hazard across wrap-arounds.

## The claim-write-commit dance

`insert(samples, priorities, metrics)` (async, drainer pool) and
`StoreOps::submit(sample, priority)` (synchronous `block_on` wrapper used by
in-process `submit()`) follow the same three steps:

1. **Claim.** Call `claimed.try_claim_with(...)` to get `(start, n)` within one
   `Chunk`.
2. **Write.** Copy each array slice into `ring.slot_mut(slot, j)`. When
   `S::HAS_PRIORITIES`, also call `sampler.write_initial_priority(slot, p)`
   while holding the uncommitted `Chunk` (zero extra atomics).
3. **Commit.** Call `committed.commit(start, n)`. If `committed_head` advances
   (`Some((old, new))`), call `maybe_notify_consumer()`.

When `try_claim_with` returns `None`:

- Async callers (`insert`) call `wait_for_space()` and await `space_available`.
- Sync callers (`StoreOps::submit`) poll `insert` via a minimal `block_on` helper
  backed by `std::thread::park()` until `space_available` fires or `shutdown` is
  set.

## Centralised park/wake & `WaiterGuard`

`Store` owns the sole blocking primitives; `Sampler` and `RateLimiter` never
lock or park:

- **Consumer wake:** `consumer_mu: Mutex<()>` + `consumer_cv: Condvar`. The
  mutex protects no data state; it only closes the check-then-park window in
  `sample()`. Drainers notify when `committed_head` advances and
  `is_sample_ready()` is true.
- **Producer wake:** `space_available: Notify` guarded by
  `producer_waiters: CachePadded<AtomicUsize>` and RAII `WaiterGuard`.
  `wait_for_space()` registers `space_available.notified()` *before*
  incrementing `producer_waiters` (`SeqCst`), rechecks `shutdown` and
  `can_claim_any()`, and awaits only if still blocked. `WaiterGuard::drop`
  decrements the counter even if the awaiting task is cancelled. On the
  consumer side, `maybe_wake_producers()` loads `producer_waiters` (`SeqCst`)
  and skips `notify_waiters()` when nobody is waiting.
- **Shutdown:** `shutdown()` sets `shutdown = true` (`SeqCst`), calls
  `consumer_cv.notify_all()` under `consumer_mu`, and calls
  `space_available.notify_waiters()`.

## Consumer path & `release_previous`

On entry to `sample()` / `try_sample()`:

1. `release_and_maybe_wake()` calls `sampler.release_previous(&self.claimed)`.
   For `Fifo`, this advances `write_limit` by `batch_size` (releasing the
   previous batch's slots) and wakes waiting producers. For `Uniform` and
   `Prioritised`, it returns `false` because `write_limit` only advances after
   gathering into the ping-pong staging buffer.
2. Wait until `is_sample_ready()` is true (checks `sampler.is_ready(...)`, and
   when `!L::IS_UNCONSTRAINED`, checks `rate_limiter.can_sample(live, head)`).
3. `finish_sample()` calls `sampler.sample(&self.ring, &self.claimed, &self.committed)`
   and calls `rate_limiter.on_sample(view.count)`. If either reports producers
   may now proceed, it calls `maybe_wake_producers()`.

## Type-erasure seam (`StoreOps`)

`StoreOps` is an object-safe trait implemented for every `Store<S, L>`:

- `size()`
- `has_priorities()`
- `sample()`
- `submit(sample, priority)`
- `update_priorities(keys, priorities)`
- `shutdown()`

`PyServer` holds `Arc<dyn StoreOps>`, keeping Python bindings independent of
the sampler/rate-limiter type parameters while all Rust hot paths remain
monomorphised. `DrainerPool::new<S, L>` takes `Arc<Store<S, L>>` directly and
monomorphises `drainer_task<S, L>` per pool.
