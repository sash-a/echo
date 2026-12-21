# Host-memory pinning

`src/host_pinning/` optionally CUDA-page-locks the sampler's DMA source
buffers, so a host-to-device copy of a sampled batch is a DMA transfer rather
than a chunked staging copy. For the user-facing contract and sizing formulas,
see the [host-memory pinning guide](../guides/host-memory-pinning.md).

| File | Role |
|---|---|
| `mod.rs` | Shared types: `CudaApi`, `Region`, `PinError`. |
| `resolve.rs` | Find the CUDA runtime via a three-rung ladder. |
| `register.rs` | Page-lock regions with all-or-nothing rollback. |

`resolve` and `register` meet at one point: `resolve` returns a `CudaApi` and
`register` takes one. Beyond `dlsym`, `resolve` makes no CUDA calls, so most of
the module is testable without a GPU.

## Targeted registration per `Sampler`

`Store::pin_with(api)` delegates to `Sampler::pin_with(&mut self.ring, api)`,
page-locking only the memory CUDA actually copies from:

- **`Fifo`** pins [`RingBuffer`](ring-buffer.md) (one allocation per array,
  `capacity * bytes_per_sample` total).
- **`Uniform` and `Prioritised`** pin the two ping-pong `Staging Buffer`s in
  [`PingPongStaging`](sampler.md#ping-pong-staging-buffers) (`2 * num_arrays`
  allocations, `2 * batch_size * bytes_per_sample` total), leaving the large
  `RingBuffer` pageable.

## Why resolution is a ladder

A bare `dlopen("libcudart.so")` fails silently on pip CUDA runtime wheels, which
ship only versioned sonames with no unversioned symlink or ldconfig entry.

Resolution tries three rungs in order, accumulating every attempted path:

1. **Already-loaded scan.** Parse `/proc/self/maps` for a mapped runtime and
   `dlopen` its absolute path (reuses the existing mapping).
2. **Installed-wheel search.** Search beneath the `nvidia` vendor package roots
   supplied by `py_bindings` (works for both CUDA 13 `nvidia/cu13/lib/` and
   CUDA 12 `nvidia/cuda_runtime/lib/`).
3. **Soname load**, versioned before unversioned (`libcudart.so.13`,
   `libcudart.so.12`, `libcudart.so`), each trying `RTLD_NOLOAD` before a full
   load.

`candidates()` builds the whole ladder as a pure function of maps text and
vendor roots, so its ordering is unit-tested. A rung that yields no candidate
still reports itself as a `(none)` line.

## Why registration is not in the constructor

`RingBuffer::new`, `PingPongStaging::new`, and `Store::new` stay infallible.
Page-locking is a separate `pin_host_memory` / `pin_with` call on a
fully-constructed store.

A constructor that returns `Err` never runs `Drop`, so registering inside one
forces a hand-written unregister loop on the error path. Registering afterwards
lets `Drop` own rollback and teardown alike. Both `RingBuffer` and
`PingPongStaging` hold `pinned_with: Option<CudaApi>`, which is both the cue
for `Drop` and what keeps `Drop` off any process-global.

Within one attempt it is all or nothing: if the *n*th buffer is rejected,
`pin_all` unregisters the preceding *n−1* before returning `PinError::Registration`.

## The injection seam

`CudaApi` is a struct of function pointers passed explicitly to `pin_all` /
`unpin_all` rather than a global.

With injection, `tests/host_pinning.rs` hands in a stub that fails on a chosen
region and asserts exact unregister counts and rollback with no GPU. It drives
`RingBuffer` directly and exercises `RingBuffer` (`Fifo`) and `PingPongStaging`
(`Uniform`, `Prioritised`) through `Store::pin_with` and `Drop` with those stubs.

`CudaApi`'s fields stay private behind `unsafe fn CudaApi::new`, and
`pin_all` / `unpin_all` remain `unsafe fn` with stated contracts.

## No CUDA dependency at build time

Nothing links CUDA and nothing is generated from CUDA headers: the four entry
points (`cudaHostRegister`, `cudaHostUnregister`, `cudaGetErrorName`, `cudaFree`)
are `dlsym`'d at pin time. The handle is opened `RTLD_LOCAL` and never
`dlclose`d so registrations outlive it.
