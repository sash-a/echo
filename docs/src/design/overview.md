# Rust internals: overview

This section maps how the Rust core is put together so a reader can navigate
the source without duplicating what each module's doc comments say.

## What it has to do

A single learner consumes one batch per training step while rollout workers
(possibly hundreds of them) produce individual transitions. Python-side
pytree flatten/unflatten is unavoidable; everything inside Rust is designed to
stay lock-free on the insert hot path and bounded by memory bandwidth.

- **No per-sample allocation on the consumer side.** `RingBuffer` allocates
  one contiguous buffer per array; `Uniform` and `Prioritised` also allocate
  two ping-pong `Staging Buffer`s upfront.
- **No mutex on the data path.** Many producers claim slots with one CAS on a
  monotonic `claimed` cursor and commit chunks with one `fetch_add`; the single
  consumer owns `write_limit` advancement, `SumTree`, and staging buffers.
- **Drop the GIL while blocking.** `sample()` parks on a Rust `Condvar` (and
  in-process `submit()` drops the GIL while parking on `space_available`), not
  on a Python lock.

## Data flow

```text
Python actor                Rust server                            Python learner
─────────────              ─────────────────────────              ──────────────
client.send(pytree, prio?)
  │ flatten + concat
  ▼
  ──── TCP v2 ────────►  transport task
                          │ push / push_with_priority
                          ▼
                        SPSC queue (one per connection)
                          │
                          ▼ [drainer wakes via Notify]
                        drainer task
                          │ pop, batch, Claimed::try_claim_with (CAS)
                          │ memcpy into RingBuffer (+ initial priority if Prioritised)
                          │ Committed::commit (monotonic chunk fetch_add)
                          ▼
                        RingBuffer (R = capacity + headroom)
                          │ [head advanced & ready -> notify consumer]
                          └────────── wake ────────────────────►  Store::sample()
                                                                    │ Fifo: direct range_ptr view
                                                                    │ Uniform/Prioritised: gather into ping-pong Staging Buffer
                                                                    ▼
                                                                  sample.batch (numpy views)
```

## Module map

| File | Role |
|---|---|
| [`transport/`](transport.md) | Accept TCP v2 connections, negotiate `has_priority`, push payloads (and optional priorities) into per-connection SPSC queues. |
| [`ingress.rs`](ingress.md) | `DrainerPool` (monomorphised via `new<S, L>`). Owns the SPSC queues, drains them, calls `store.insert`. |
| [`store.rs`](store.md) | Monomorphised `Store<S, L>` owning `RingBuffer`, `Claimed`, `Committed`, `Sampler`, `RateLimiter`, park/wake primitives, and the `StoreOps` type-erasure seam. |
| [`ring_buf.rs`](ring-buffer.md) | Columnar pre-allocated `RingBuffer` with `UnsafeCell` interior mutability; knows only `slot_bytes` and raw `capacity`. |
| [`sampler.rs`](sampler.md) | `Sampler` trait plus `Fifo`, `Uniform`, and `Prioritised` implementations. |
| `staging.rs` | `PingPongStaging`: two contiguous staging banks used by scattered samplers (`Uniform`, `Prioritised`). See [Sampler & rate limiter](sampler.md). |
| `sum_tree.rs` | Consumer-owned `f64` binary segment tree (`SumTree`) used by `Prioritised`. See [Sampler & rate limiter](sampler.md). |
| `rate_limiter.rs` | `RateLimiter` trait plus `Unconstrained` (ZST) and `RatioLimiter` (`MinSize` / `SampleToInsertRatio`). See [Sampler & rate limiter](sampler.md). |
| [`host_pinning/`](host-pinning.md) | Optional CUDA page-locking of the sampler's DMA source buffers. Resolves `libcudart` via `dlopen` with no build-time CUDA dependency. |
| `metrics.rs` | Per-drainer counters + optional hdrhistograms (`detailed-metrics`). See [Reading metrics](../guides/metrics.md). |
| `py_bindings.rs` | PyO3 layer. Validates config, constructs the monomorphised `Store<S, L>`, erases behind `Arc<dyn StoreOps>`, releases the GIL around `sample()`/`submit()`. |
| `array_spec.rs` | Value type holding `shape` and `dtype_size` per flattened leaf. |

## Key design choices

- **Pytree-agnostic Rust.** The server takes leaf shapes and dtype sizes at
  construction and handles raw bytes thereafter. Structure stays in Python via
  `optree`.
- **Monomorphised hot path, single type-erasure seam.** `Store<S, L>` is
  monomorphised across the 3 `Sampler`s × 2 `RateLimiter`s (`Unconstrained` /
  `RatioLimiter`). Compile-time constants (`S::HAS_PRIORITIES`,
  `L::IS_UNCONSTRAINED`) eliminate unused priority and rate-limiter checks on
  `Fifo` and unconstrained builds. Types are erased once into `Arc<dyn StoreOps>`
  for `PyServer` and inside `DrainerPool::new<S, L>`.
- **Consumer-advanced `Write Limit` with `Headroom`.** Producers never evict
  slots or advance a tail cursor. The consumer exclusively advances
  `write_limit`, and `Store` sizes `RingBuffer` to `R = capacity + headroom`
  (`headroom = 0` for `Fifo`). That guarantees every live readable slot is
  disjoint from every writable slot with zero read pins and zero locks.
- **Monotonic non-reset per-chunk commit counters.** Each `Chunk` counter grows
  monotonically across ring laps (`target = (lap + 1) * chunk_size`), removing
  reset races and ABA hazards while keeping one `fetch_add` per reservation.
- **Per-connection SPSC instead of one MPSC.** Producers never contend with
  each other on push; drainers fan in to the single `claimed` CAS cursor.
- **Steady-state zero-allocation ingress.** Per-connection `Vec<u8>` pools of
  depth `2Q + 1` recycle network buffers without `malloc`/`free` in steady
  state. See [Ingress & drainers](ingress.md).
- **Targeted host-memory pinning.** `Fifo` pins `RingBuffer`; `Uniform` and
  `Prioritised` pin only their two ping-pong `Staging Buffer`s. See
  [Host-memory pinning](host-pinning.md).
