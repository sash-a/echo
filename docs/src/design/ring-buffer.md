# Ring buffer

`RingBuffer` (`src/ring_buf.rs`) is the raw columnar backing store: one
`Vec<u8>` per flattened pytree leaf, sized for `capacity` slots (`R = capacity +
headroom`, computed by [`Store`](store.md)). There is **no synchronisation and
no `batch_size` or `Headroom` policy inside this type**.

## Why no synchronisation

Writers already coordinate through `Claimed` and `Committed` in
[`Store`](store.md). Putting locks or per-slot atomics inside `RingBuffer`
would duplicate that work and double cacheline traffic for no benefit.

Instead, the caller guarantees disjoint access: concurrent writers claim
distinct `Slot` indices via CAS on `Claimed::claimed`, and the consumer reads
only committed `Slot`s guaranteed disjoint from `[claimed, write_limit)`.
`unsafe impl Sync for RingBuffer` depends on this external contract.

## Layout

`capacity` slots split across `num_arrays` separate `Vec<u8>` buffers. Slot `i`
of array `j` lives at byte offset `i * slot_bytes[j]` inside `buffers[j]`.

- **`Fifo` (contiguous zero-copy views):** `range_ptr(j, start, count)` returns
  `(ptr, len)` for `count` contiguous slots of array `j`, wrapped directly in a
  numpy view without copying.
- **`Uniform` and `Prioritised` (scattered gather):** `slot_ref(slot, j)`
  returns `&[u8]` for one slot, copied array-major into a
  [`PingPongStaging`](sampler.md#ping-pong-staging-buffers) bank during
  `sample()`.

`RingBuffer::new` only requires `capacity > 0` and `!slot_bytes.is_empty()`.
Chunk divisibility (`capacity % chunk_size == 0`) and `batch_size` checks live
in `Store::new` and `py_bindings.rs`.

## Optional host-memory pinning

`pin_host_memory` / `pin_with` CUDA-page-locks every backing `Vec<u8>` with
all-or-nothing rollback on failure and automatic unregistration in `Drop`
(before the `Vec` fields are freed). Because the buffers are allocated once in
`new` and never resized, registrations remain valid for the struct's lifetime.

Whether `RingBuffer` is actually pinned depends on the `Sampler`:

- **`Fifo`** delegates `Sampler::pin_with` to `RingBuffer::pin_with`.
- **`Uniform` and `Prioritised`** delegate `Sampler::pin_with` to
  `PingPongStaging::pin_with` instead, leaving `RingBuffer` pageable.

See [Host-memory pinning](host-pinning.md) for details.

The buffers are page-*un*aligned in practice (glibc returns large allocations at
a small offset into a page). Measurement showed aligning them buys ~1.6% of copy
time and nothing on host-thread occupancy, so `Vec<u8>` stays.

## What this type does not do

- Track claimed, committed, or live slots (`Store` and `Sampler` do).
- Enforce `Headroom` or `batch_size` divisibility (`Store` does).
- Notify waiters (`Store` owns the park/wake primitives).
- Resize or free memory before `Drop`.
