# In-process use

When the producer and consumer live in the same Python process (unit tests,
microbenchmarks, single-process notebooks), omit `transport=` and call
`server.submit()` directly:

```python
import numpy as np
from echo import Server

example = {"obs": np.zeros((4,), dtype=np.float32)}
server = Server(example, batch_size=32)  # no transport=

for i in range(64):
    server.submit({"obs": np.full((4,), i, dtype=np.float32)})

sample = server.sample()
assert sample is not None
assert sample.batch["obs"].shape == (32, 4)
```

## Using priorities in-process

With `sampler=Prioritised(...)`, pass optional initial priorities to `submit()`
and feed updated priorities back with `update_priorities()`:

```python
from echo import Prioritised, Server

server = Server(
    example,
    batch_size=32,
    capacity=1024,
    sampler=Prioritised(priority_exponent=0.6, seed=0),
)

for i in range(64):
    server.submit({"obs": np.full((4,), i, dtype=np.float32)}, priority=float(i + 1))

sample = server.sample()
assert sample is not None
server.update_priorities(sample.info.keys, np.ones(32, dtype=np.float64))
```

Passing a non-`None` priority to `Fifo` or `Uniform` raises `ValueError`.
Calling `update_priorities()` on a non-`Prioritised` server raises
`RuntimeError`.

## What this skips

When you omit `transport=`, `Server` does **not** spin up:

- The TCP accept loop and worker threads.
- The drainer pool.
- The per-connection SPSC queues.

Instead, `submit()` flattens the pytree, validates leaf lengths, releases the
GIL, and calls `StoreOps::submit` (which drives `Store::insert` via a minimal
parking `block_on` helper), parking on `space_available` while `write_limit` or
a `RateLimiter` blocks (returning immediately on `close()`).

## What you lose

Samples submitted via `submit()` are not counted in `samples_inserted_total`;
that counter tracks samples moved by the drainer pool. `store_size` and
`notify_count` still update normally.
