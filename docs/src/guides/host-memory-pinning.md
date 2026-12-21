# Host-memory pinning

`Server(..., pin_host_memory=True)` CUDA-page-locks the buffers that CUDA
copies out of, so transferring a sampled batch to a GPU is a real DMA transfer
instead of a chunked copy the driver walks through by hand.

Registration is targeted to the active `Sampler`:

- **`Fifo`** page-locks the [`RingBuffer`](../design/ring-buffer.md).
- **`Uniform` and `Prioritised`** page-lock only their two ping-pong
  `Staging Buffer`s, leaving the large `RingBuffer` pageable.

It is off by default, and page-locked memory is not swappable.

```python
server = Server(
    example,
    batch_size=512,
    transport=TcpTransport(port=50051),
    pin_host_memory=True,
)
```

## The guarantee

> **If `Server(...)` returns, every DMA source buffer used by its sampler is page-locked.**

There is no state in which you asked for pinning and silently did not get it.
Anything that would prevent it — no CUDA runtime found, no usable device, a
registration rejected — raises `RuntimeError` from the constructor, naming every
path echo probed and the CUDA error symbolically:

```text
RuntimeError: pin_host_memory=True but no CUDA runtime could be loaded. Probed, in order:
  - (none) [already-loaded scan]: this process has no CUDA runtime mapped
  - (none) [installed-wheel search]: no CUDA vendor package is importable
  - libcudart.so.13 [soname load]: libcudart.so.13: cannot open shared object file: No such file or directory
  - libcudart.so.12 [soname load]: libcudart.so.12: cannot open shared object file: No such file or directory
  - libcudart.so [soname load]: libcudart.so: cannot open shared object file: No such file or directory
Install a CUDA runtime (for example the nvidia-cuda-runtime wheel), or construct
the Server after your framework has initialised CUDA.
```

A `(none)` line means that rung ran and found nothing, so the message
distinguishes it from a rung that never ran at all.

With the argument off, echo loads no CUDA library at all and behaves exactly like
a build without the feature.

## Why a pageable "async" copy is not async

Ordinary heap memory is *pageable* — the OS may move or swap it out, so the GPU
cannot safely DMA out of it. When you copy from pageable memory, the driver
stages chunks through an internal pinned buffer on the calling CPU thread while
holding the driver lock. That slows the transfer and blocks kernel launches on
the same thread.

Page-locking the DMA source buffers removes the staging loop so the driver
writes one DMA descriptor to the copy engine and returns immediately.

Echo registers with `cudaHostRegisterPortable`, which makes the locked pages
valid in **every** CUDA context in the process, including contexts created later.
No device argument is required and echo never allocates device memory.

## Sizing the footprint

Let `bytes_per_sample = sum(leaf.nbytes for leaf in example)`:

- **`Fifo`:** locks the entire ring buffer:

  ```text
  page-locked bytes = capacity × bytes_per_sample
  ```

  (where `capacity = batch_size × num_buffers` when using `num_buffers`).
  For a batch of 512 with `num_buffers=3` and 67 KB per sample, that is
  512 × 3 × 67 KB ≈ 102 MB.

- **`Uniform` and `Prioritised`:** lock **only** the two ping-pong staging
  buffers — independent of logical replay `capacity`:

  ```text
  page-locked bytes = 2 × batch_size × bytes_per_sample
  ```

  For a batch of 512 and 67 KB per sample in a 100,000-slot replay buffer, that
  is only 2 × 512 × 67 KB ≈ 67 MB instead of ~6.7 GB.

- **It is not swappable.** Locked pages cannot be reclaimed under memory
  pressure for the life of the server.
- **It multiplies by the number of servers.** One `Server` per GPU in a single
  process means N times the figure above.

Note that `VmLck` in `/proc/self/status` stays at **zero** even when pinning is
working — the driver's page-locking does not go through mlock accounting, so
`ulimit -l` does not bind here.

## Construct the server after CUDA is initialised

Registration needs an initialised CUDA runtime, so the supported order is:

1. let your framework initialise CUDA,
2. then construct the `Server`.

Before registering, echo also attempts best-effort initialisation by freeing a
null pointer. If initialisation fails or no device is usable, the constructor
raises with the CUDA error named.

## Finding the CUDA runtime

Echo has no build-time or link-time CUDA dependency; one wheel installs on GPU
and CPU-only hosts alike. At pin time it probes, in order:

1. **What the process already has mapped.** Version- and path-agnostic.
2. **What the installed CUDA wheels ship.** Searches beneath the `nvidia`
   vendor package (covering both CUDA 13 `nvidia/cu13/lib/` and CUDA 12
   `nvidia/cuda_runtime/lib/`).
3. **Sonames**, versioned first (`libcudart.so.13`, `libcudart.so.12`) and
   `libcudart.so` last.

You should not need a soname symlink or `LD_LIBRARY_PATH` entry. See
[Host-memory pinning](../design/host-pinning.md) under Rust internals for the
implementation details.

## What is not covered

- **Non-CUDA accelerators.** macOS wheels build and the default-off path is a
  clean no-op there, but no equivalent functionality is provided.
