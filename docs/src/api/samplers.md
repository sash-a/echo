# Samplers & rate limiters

Frozen PyO3 configuration objects passed to `Server(sampler=..., rate_limiter=...)`.
See the [Replay buffers & rate limiters guide](../guides/replay-buffers.md) for
sizing formulas, behaviour, and intentional differences from `dm-reverb`.

## Samplers

### `Fifo` {#fifo}

Zero-copy blocking FIFO queue sampler (`chunk_size == batch_size`,
`write_headroom` disallowed). Default when `sampler=None`.

```python
from echo import Fifo

sampler = Fifo()
```

### `Uniform` {#uniform}

Without-replacement uniform replay sampler backed by two ping-pong
`Staging Buffer`s.

```python
from echo import Uniform

sampler = Uniform(sort_indices=False, seed=None)
```

**Parameters**

- `sort_indices: bool = False`: sort drawn indices ascending (axis-0 age
  ordering) for more sequential reads during gather on large observations.
- `seed: int | None = None`: optional RNG seed (`u64`) for deterministic
  sampling given identical buffer contents.

### `Prioritised` {#prioritised}

Without-replacement prioritised replay sampler backed by a consumer-owned
`f64` `SumTree` and two ping-pong `Staging Buffer`s.

```python
from echo import Prioritised

sampler = Prioritised(priority_exponent=1.0, sort_indices=False, seed=None)
```

**Parameters**

- `priority_exponent: float = 1.0`: exponent `alpha` applied to priorities
  (`p_i ** alpha`). Validated in `Prioritised(...)`: must be finite and
  `>= 0.0` (raises `ValueError` otherwise).
- `sort_indices: bool = False`: sort drawn items ascending by `Key` (axis-0
  age ordering).
- `seed: int | None = None`: optional RNG seed (`u64`) for deterministic
  sampling.

## Rate limiters

### `MinSize` {#minsize}

Blocks `sample()` until at least `min_size_to_sample` live committed
transitions exist.

```python
from echo import MinSize

rate_limiter = MinSize(min_size_to_sample=256)
```

**Parameters**

- `min_size_to_sample: int`: validated at `Server(...)` construction — must
  satisfy `chunk_size <= min_size_to_sample <= capacity` (and
  `min_size_to_sample >= batch_size` for `Uniform` and `Prioritised`).

### `SampleToInsertRatio` {#sampletoinsertratio}

Item-level sample-to-insert ratio limiter enforcing
`min_diff <= inserts * samples_per_insert - samples <= max_diff` where
`center = min_size_to_sample * samples_per_insert`,
`min_diff = center - error_buffer`, and `max_diff = center + error_buffer`.

```python
from echo import SampleToInsertRatio

rate_limiter = SampleToInsertRatio(
    samples_per_insert=2.0,
    min_size_to_sample=256,
    error_buffer=128.0,
)
```

**Parameters** (validated at `Server(...)` construction)

- `samples_per_insert: float`: target replay ratio. Must be finite and `> 0.0`.
- `min_size_to_sample: int`: warm-up threshold; same bounds as `MinSize`.
- `error_buffer: float`: allowed slack around `min_size_to_sample * samples_per_insert`.
  Must be finite and `>= max(batch_size, chunk_size * samples_per_insert)`.
  `center`, `min_diff`, and `max_diff` must all remain finite (not overflow).
