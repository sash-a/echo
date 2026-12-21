# echo metrics reference

Glossary for every field exposed on `SampleInfo` and returned from
`Server.sample()`.

## Two build modes

- **Default build**: health-only. Counters, gauges, and replay metadata are
  always on. No hdrhistogram dep, no per-sample timestamps.
- **`--features detailed-metrics`**: adds CAS counters and three timing
  histograms (`memcpy`, `drain_round`, `queue_dwell`).

When the feature is off, the detailed fields are still present on `SampleInfo`
but report `0` / empty `HistSnapshot`.

## Metric categories

1. **Counters** (`_total` / `_count`): monotonic, always go up.
2. **Gauges** (`store_size`, `queue_depth_sum`, `queue_depth_max`, `active_connections`): snapshot values.
3. **Histograms** (`memcpy`, `drain_round`, `queue_dwell`): `count`, `min_ns`, `max_ns`, `mean_ns`, `p50_ns`, `p90_ns`, `p99_ns`.
4. **Replay metadata** (`keys`, `probabilities`, `priorities`): per-batch 1-D numpy arrays on `Uniform` and `Prioritised`.

## Ingestion path: what the drainer did

| Metric | Feature? | What it measures |
|---|---|---|
| `samples_inserted_total` | always | Samples moved by the drainer pool from SPSC to store. `Server.submit()` samples are **not** counted. |
| `cas_success_total` | detailed | Successful CAS on `Claimed::claimed`; one per reservation (a reservation can cover multiple slots in one `Chunk`). |
| `cas_failure_total` | detailed | Failed CAS: two drainers raced to claim slots. |
| `reservation_retries_total` | detailed | Retries inside `Claimed::try_claim_with`. Usually equal to `cas_failure_total`. |
| `cas_failure / cas_success` ratio | detailed | CAS contention rate. >10 % is bad; 0.2 % is fine. |

## Ingress (SPSC) side: what the transport is doing

| Metric | What it measures |
|---|---|
| `active_connections` | Currently-open transport connections. |
| `push_blocked_count` | Times `SampleSender::push*` hit a full SPSC queue. |
| `queue_depth_sum` | Sum of all drainers' SPSC queue depths at the start of the last drain round. |
| `queue_depth_max` | Max single-queue depth observed in the last drain round across all drainers. Equal to `producer_queue_size` means at least one queue was full. |

## Consumer side

| Metric | What it measures |
|---|---|
| `store_size` | Committed-but-unsampled count for `Fifo`; live committed window size (`h - safe_start`) for `Uniform` and `Prioritised`. |
| `notify_count` | Times a producer or drainer notified the consumer when advancing `committed_head` made sampling ready (one per full batch on `Fifo`). |

## Replay metadata (`SampleInfo`)

| Field | `Fifo` | `Uniform` | `Prioritised` |
|---|---|---|---|
| `keys` | `None` | `uint64` shape `(batch_size,)` — monotonic item `Key`s | `uint64` shape `(batch_size,)` — monotonic item `Key`s |
| `probabilities` | `None` | `float64` shape `(batch_size,)` — `1.0 / live_size` | `float64` shape `(batch_size,)` — order-independent `weight / initial_total` (or `1.0 / live_size` if total is zero) |
| `priorities` | `None` | `None` | `float64` shape `(batch_size,)` — raw priorities |

## Timing histograms (detailed build only)

All three are zero-valued `HistSnapshot`s in the default build.

### `drain_round`
Wall-clock for one `drain_round` that did work. p99/tail captures stalls
(e.g. `insert_batch*` blocked on `write_limit` or a `RateLimiter`).

### `memcpy`
Time to memcpy all samples for **one reservation** (not per-sample).
`memcpy.count` ≈ `cas_success_total`. Large `p99 / p50` indicates OS
preemption mid-copy.

### `queue_dwell`
Per-sample time from SPSC `push*` to drainer `pop`. High p50 means slow drainer
cycles; high p99 means occasional drainer stalls.

## Reading them together

| Signal | Interpretation |
|---|---|
| `push_blocked_count` rising quickly | Producers hitting full SPSC queues; drainer or store backpressure is the ceiling |
| `queue_depth_max = producer_queue_size` persistently | At least one connection's queue is full |
| `store_size ≈ 0` (Fifo) | Drainer and consumer in lock-step, or consumer outpacing drainer |
| `store_size ≈ capacity` (Fifo) | Drainer outrunning consumer; downstream (usually GPU) is the ceiling |
| `store_size == capacity` (Uniform/Prioritised) | Replay buffer is warm and full |
| `cas_failure / cas_success > 5%` | Too many drainers contending on `Claimed::claimed` |
| `memcpy.p99_ns / memcpy.p50_ns > 10×` | Scheduler preemption during memcpy |
