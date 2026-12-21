# Ingress & drainers

`src/ingress.rs` sits between the transport and [`Store`](store.md). It owns
the per-connection SPSC queues, the drainer pool, the per-connection buffer
recycling pool, and producer backpressure into the queues.

## The shape

```text
Conn 0 ──> SPSC 0 ──┐
Conn 1 ──> SPSC 1 ──┼── Drainer 0 ──┐
Conn 2 ──> SPSC 2 ──┘               │
Conn 3 ──> SPSC 3 ──┐               ├── store.insert_batch*()
Conn 4 ──> SPSC 4 ──┼── Drainer 1 ──┘
Conn 5 ──> SPSC 5 ──┘
```

Every connection gets its own `crossbeam::ArrayQueue<TransportQueueItem>`.
Multiple connections fan into one drainer task, and a fixed pool of drainers
fans into the `Store`.

`DrainerPool` itself is non-generic so callers (`PyServer`, `TcpTransport`) can
hold `Arc<DrainerPool>` without type parameters; `DrainerPool::new<S, L>`
monomorphises `drainer_task<S, L>` for the exact `Store<S, L>` type.

## Buffer recycling

Reading a sample off the network needs a `Vec<u8>` to read into. Each
connection carries a free pool of `Vec<u8>`s sized to `2 * producer_queue_size + 1`
(up to `Q` in the SPSC queue, `Q` held by the drainer during `insert_batch*`,
plus `1` currently being filled):

1. Transport calls `sender.acquire(payload_size)`, popping from the free pool
   or allocating only if empty.
2. Transport reads `payload_size` bytes (plus an optional 8-byte priority on
   TCP v2) and calls `sender.push(buf).await` or
   `sender.push_with_priority(buf, priority).await`, enqueueing a
   `TransportQueueItem { data, priority, free_pool }`.
3. Drainer pops items, passes slices (and priorities when `S::HAS_PRIORITIES`)
   to `store.insert_batch*`, then drops the local `Vec<TransportQueueItem>`.
4. `TransportQueueItem::Drop` pushes `std::mem::take(&mut self.data)` back
   into `free_pool`, preserving `len` so the next `read_exact` skips zero-fill.

## Push backpressure

`SampleSender::push_with_priority` is async. When the SPSC queue is full it
registers `self.space_available.notified()` *before* attempting the push, so a
drainer popping and notifying between the failed push and `.await` still lands
as a permit:

```rust
let notified = self.space_available.notified();
match self.queue.push(entry) {
    Ok(()) => {
        self.drainer_wake.notify_one();
        return;
    }
    Err(rejected) => {
        self.metrics.record_push_blocked();
        entry = rejected;
        notified.await;
    }
}
```

Sustained `push_blocked_count` growth means drainers cannot keep up with this
connection (or the `Store` is applying `write_limit` / `RateLimiter`
backpressure).

## Drainer round

`drain_round` runs two phases:

1. **Snapshot-bounded pop across assigned queues.** Rotate iteration order by
   `round_counter % n_queues` so no connection is starved or systematically
   first. For each queue, pop at most the snapshot `queue.len()` and call
   `transport.space_available.notify_one()` immediately after popping.
2. **One `store.insert_batch*` call.** Pass all popped payloads to `Store`.
   When `S::HAS_PRIORITIES` is `true`, collect `Vec<Option<f64>>` and call
   `insert_batch_with_priorities`; otherwise call `insert_batch` with zero
   priority overhead. `Claimed::try_claim_with` caps each reservation at the
   `Chunk` boundary (and any `RateLimiter` allowance).

When `drain_round` returns `false`, the drainer awaits its `wake` `Notify`.

Different drainers advance `round_counter` independently so their arrivals at
`Claimed::claimed` drift out of phase instead of synchronising.

## Connection pruning

`SampleSender` and `TransportHandle` share `closed: Arc<AtomicBool>`.
`SampleSender::Drop` sets it to `true` (`Release`). After draining any
remaining items in `drain_round`, the drainer prunes handles whose `closed`
flag is set.

## Detailed-metrics path

With `--features detailed-metrics`:

- `TransportQueueItem` records `pushed_at: Instant`; `drain_round` subtracts it
  to record per-sample `queue_dwell_ns`.
- `drain_round` records wall-clock time when `did_work` is `true`.
- `Store::insert_batch_with_priorities` records per-reservation `memcpy_ns`.

Without the feature, all three compile to no-ops. See
[Reading metrics](../guides/metrics.md).
