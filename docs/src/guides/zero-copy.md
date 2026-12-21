# Zero-copy batches

`server.sample()` and `server.dataset_iter()` return numpy arrays that are
**views into memory owned by Rust**, not Python-owned copies:

- **`Fifo`:** direct views into the pre-allocated [`RingBuffer`](../design/ring-buffer.md)
  (zero staging buffers allocated).
- **`Uniform` and `Prioritised`:** views into one of two alternating
  ping-pong [`Staging Buffer`s](../design/sampler.md#ping-pong-staging-buffers)
  gathered synchronously while the GIL is released.

Either way, Python performs no batch allocation or copy, which puts two rules
on how you use the returned arrays.

## The two rules

1. **View lifetime.** Treat arrays returned by `sample()` as valid only until
   the **next** `sample()` call on the same server.
   - On `Fifo`, the next `sample()` releases the previous batch's slots so
     drainers can overwrite them concurrently.
   - On `Uniform` and `Prioritised`, two ping-pong staging banks alternate on
     each call (`0, 1, 0, 1, ...`), so holding a batch past subsequent calls
     lets a later gather overwrite the bank it points into.
   Always consume or copy each batch before calling `sample()` again.
2. **Server lifetime.** Both `RingBuffer` and the staging buffers are owned by
   the `Server`. Closing or garbage-collecting the `Server` while you still hold
   sample arrays frees their backing memory and leaves dangling pointers. Keep
   the `Server` alive at least as long as any uncopied sample arrays.

## What this means in practice

- **Read, compute, train, then iterate.** The normal training loop consumes
  the batch before fetching the next one.
- **Pass the batch into a framework that copies on entry.** Most optimised
  paths (host-to-device transfers, `jnp.asarray`, etc.) copy the data, after
  which the original view is no longer needed.
- **Don't** store batches in a list across iterations.
- **Don't** hand a batch off to another thread that may outlive the current
  iteration.
- **Don't** close the `Server` while any sample arrays are still in use.

```python
# Wrong: later iterations overwrite the backing buffer.
batches = []
for sample in server.dataset_iter():
    batches.append(sample.batch)

# Right: copy if you need to keep.
batches = []
for sample in server.dataset_iter():
    batches.append(optree.tree_map(np.copy, sample.batch))
```

## Getting a copy when you need one

`dataset_iter` takes a `copy=True` flag that deep-copies every batch before
yielding it. Arrays are then safe to store indefinitely:

```python
for sample in server.dataset_iter(copy=True):
    keep_for_later.append(sample.batch)
```

For one-off copies, `optree.tree_map(np.copy, batch)` or `np.copy(arr)` on
individual leaves works fine.

## Why it works this way

The Rust core pre-allocates its buffers at server construction. The numpy
arrays yielded to Python are constructed with `NPY_ARRAY_OWNDATA` *unset*, so
numpy does not free the memory and trusts the `Server` to keep it alive.

- On `Fifo`, the next `sample()` advances `write_limit` by `batch_size`,
  releasing those ring slots back to drainers.
- On `Uniform` and `Prioritised`, `sample()` gathers scattered slots
  array-major into the inactive ping-pong staging bank and only then advances
  `write_limit`, keeping the gather race-free without locks or read pins.

If you need a batch to outlive the next `sample()` call, use `copy=True` or
`np.copy`.
