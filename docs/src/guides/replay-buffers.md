# Replay buffers & rate limiters

Echo supports three `Sampler` strategies (`Fifo`, `Uniform`, `Prioritised`)
and two explicit `RateLimiter` policies (`MinSize`, `SampleToInsertRatio`) on
the same [`Store`](../design/store.md) core.

For exact parameter lists and defaults, see the
[Samplers & rate limiters API](../api/samplers.md).

## Choosing a sampler

| Sampler | Selection | Default `chunk_size` | `Headroom` | `SampleInfo` metadata | Pinned footprint |
|---|---|---|---|---|---|
| [`Fifo`](../api/samplers.md#fifo) | Blocking FIFO queue | `batch_size` | `0` | All `None` | `capacity * bytes_per_sample` |
| [`Uniform`](../api/samplers.md#uniform) | Without replacement, uniform over live window | `min(64, batch_size)` | auto (see below) | `keys`, `probabilities` (`1/live`) | `2 * batch_size * bytes_per_sample` |
| [`Prioritised`](../api/samplers.md#prioritised) | Without replacement, `p_i ** alpha` | `min(64, batch_size)` | auto (see below) | `keys`, `probabilities`, `priorities` | `2 * batch_size * bytes_per_sample` |

Existing `Server(example, batch_size, num_buffers=...)` calls default to
`sampler=Fifo()` and `rate_limiter=None` (unconstrained).

## Sizing: `capacity`, `chunk_size`, and `write_headroom`

For replay buffers, pass logical item `capacity` instead of `num_buffers`
(the two are mutually exclusive):

```python
from echo import Server, Uniform

server = Server(
    example,
    batch_size=64,
    capacity=10_240,
    chunk_size=64,
    sampler=Uniform(sort_indices=False, seed=0),
)
```

Invariants validated at `Server` construction (`ValueError` otherwise):

- `capacity % chunk_size == 0`, `capacity >= 2 * chunk_size`, and
  `capacity >= batch_size`.
- For `Fifo`: `chunk_size == batch_size` and `write_headroom` is not allowed.
- For `Uniform` / `Prioritised`: `write_headroom` (when provided) must be a
  positive multiple of `chunk_size`. When omitted, Echo allocates:
  - `ceil(max(chunk_size, batch_size) / chunk_size) * chunk_size` normally, or
  - `ceil(max(chunk_size, batch_size, ceil(batch_size / samples_per_insert)) / chunk_size) * chunk_size`
    when paired with `SampleToInsertRatio`.

`Headroom` adds extra write runway on top of `capacity` without shrinking the
live samplable window.

## `Uniform`

`Uniform` draws `batch_size` **distinct** transitions without replacement from
the live committed window `[safe_start, committed_head)`.

- **`seed`:** Pass an integer `seed` for deterministic sampling given identical
  buffer contents.
- **`sort_indices`:** Off by default (axis 0 is shuffled). Setting
  `sort_indices=True` sorts the drawn indices ascending (oldest to newest —
  axis-0 age ordering) for more sequential memory reads during gather on large
  observations.
- **`SampleInfo`:** Populates `keys` (`uint64` monotonic positions) and
  `probabilities` (`1.0 / live_size` `float64`); `priorities` is `None`.

## `Prioritised`

`Prioritised` draws `batch_size` distinct transitions without replacement with
weight proportional to `priority ** priority_exponent` (`alpha >= 0.0`).

```python
from echo import MinSize, Prioritised, Server

server = Server(
    example,
    batch_size=32,
    capacity=4096,
    sampler=Prioritised(priority_exponent=0.6, seed=0),
    rate_limiter=MinSize(min_size_to_sample=256),
)

for obs in rollouts:
    # Omit priority to inherit max_priority (starts at 1.0).
    server.submit(obs, priority=None)

sample = server.sample()
assert sample is not None
# Update priorities asynchronously or synchronously from any thread.
new_priorities = compute_td_errors(sample.batch)
server.update_priorities(sample.info.keys, new_priorities)
```

Key behaviours:

- **Default initial priority:** When `priority=None` is omitted on
  `server.submit(...)` or `TcpClient.send(...)`, the transition receives the
  current `max_priority` (initialized to `1.0` and raised whenever a higher
  explicit priority is inserted or supplied via `update_priorities`).
- **Actor-supplied priorities:** Pass `priority=...` to `server.submit(...)`
  or `TcpClient.send(...)`. Over TCP v2, `Prioritised` negotiates
  `has_priority=1` and appends an 8-byte little-endian `f64` per frame; see
  [Transports](transports.md).
- **Updating priorities:** `server.update_priorities(keys, priorities)` is safe
  from any thread and applies lazily before the next `sample()`. Stale `keys`
  whose slots have already been overwritten are silently ignored. Calling it
  on a non-`Prioritised` server raises `RuntimeError`.
- **Validation:** Priorities must be finite and `>= 0.0` (booleans, negatives,
  `NaN`, and `inf` raise `ValueError`).
- **Zero priority & fallback:** `0.0` is accepted and gives zero selection
  weight (even when `priority_exponent == 0.0`). If fewer than `batch_size`
  live items have positive priority, the remaining slots are filled uniformly
  without replacement from unselected live items.
- **Importance-sampling metadata:** `SampleInfo.probabilities` reports
  order-independent base probabilities `weight / initial_total` (or `1.0 / live`
  if total weight is zero), paired with `SampleInfo.keys` and raw
  `SampleInfo.priorities`.

## Rate limiters

### `MinSize(min_size_to_sample)`

Blocks `sample()` until at least `min_size_to_sample` live committed
transitions exist in the buffer.

- Must satisfy `min_size_to_sample >= chunk_size` (and `>= batch_size` for
  `Uniform` / `Prioritised`) and `min_size_to_sample <= capacity`.

### `SampleToInsertRatio(samples_per_insert, min_size_to_sample, error_buffer)`

Item-level actor/learner pacing following `dm-reverb`'s formula:

```text
min_diff <= inserts * samples_per_insert - samples <= max_diff
```

where:

- `center = min_size_to_sample * samples_per_insert`
- `min_diff = center - error_buffer`
- `max_diff = center + error_buffer`

`sample()` also waits until `live_size >= min_size_to_sample`. Bounds are
validated at `Server(...)` construction: `samples_per_insert > 0` (finite),
`error_buffer >= max(batch_size, chunk_size * samples_per_insert)` (finite),
and `center`, `min_diff`, and `max_diff` must remain finite (not overflow).

Auto-`write_headroom` scales up to `ceil(batch_size / samples_per_insert)`
(rounded up to a multiple of `chunk_size`) so low `samples_per_insert` bursts
do not stall prematurely on `write_limit`.

## Intentional differences from `dm-reverb`

- **Blocks when full before `sample()`:** Producers never overwrite live slots
  on their own. If producers fill logical `capacity` before any `sample()`
  call — or outpace `write_headroom` between consecutive `sample()` calls —
  they block until the consumer advances `write_limit`. This avoids wasting
  actor compute on un-updated policies while keeping reads race-free without
  locks or read pins.
- **No `max_times_sampled` / `MaxSamples` eviction:** Omitted because arbitrary
  deletion over a compact index space has no lock-free implementation.
- **Single consumer:** Echo assumes one learner thread calling `sample()`,
  enabling consumer-owned `write_limit`, `SumTree`, and ping-pong staging
  buffers.
- **Lazy priority updates:** `update_priorities` queues updates lock-free and
  applies them before the next `sample()` rather than locking a shared sum tree
  on ingress.
- **Actor-side sequences:** Multi-step trajectories and n-step transitions are
  assembled on the actor using [`TrajectoryAccumulator`](trajectory-accumulator.md)
  so the Rust core stays pytree-agnostic.
