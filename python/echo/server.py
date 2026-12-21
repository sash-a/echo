from collections.abc import Generator
from typing import Any, NamedTuple

import numpy as np
import optree

from echo.echo import (
    Fifo,
    MinSize,
    Prioritised,
    SampleInfo,
    SampleToInsertRatio,
    TcpTransport,
    Uniform,
    _Server,
)


class Sample(NamedTuple):
    """A batch paired with a snapshot of backpressure metrics."""

    batch: Any
    info: SampleInfo


class Server:
    """
    Server that handles pytree flattening/unflattening on top of the Rust core.

    Args:
        example: Example pytree with numpy arrays (used to infer structure)
        batch_size: Number of samples per emitted batch
        transport: Optional TcpTransport. Omit for in-process use; call
            ``submit()`` to feed samples directly. Custom transports
            (gRPC, RDMA, …) can be wired by implementing the Rust
            ``Transport`` trait.
        num_buffers: Number of ring buffer batches (min 2, default 3 when
            ``capacity`` is omitted; mutually exclusive with ``capacity``)
        num_drainers: Number of threads draining from producer queues
        producer_queue_size: Per-connection queue size
        pin_host_memory: CUDA-page-lock the sampler's DMA source buffers so a
            downstream H2D copy is a real DMA transfer instead of a staging
            copy (ring buffers for ``Fifo``; the two ping-pong staging buffers,
            ``2 * batch_size * bytes_per_sample``, for ``Uniform`` and
            ``Prioritised``).
        capacity: Logical item capacity (mutually exclusive with ``num_buffers``)
        chunk_size: Claim/commit chunk size (defaults to ``batch_size`` for
            ``Fifo``, ``min(64, batch_size)`` for ``Uniform`` and ``Prioritised``)
        write_headroom: Extra ring slots beyond ``capacity`` for concurrent
            writes (``Uniform`` and ``Prioritised`` only; must be a positive
            multiple of ``chunk_size``)
        sampler: Sampling strategy (``Fifo()``, ``Uniform(...)``, or
            ``Prioritised(...)``; defaults to ``Fifo()``)
        rate_limiter: Optional flow-control policy (``MinSize(...)`` or
            ``SampleToInsertRatio(...)``; defaults to unconstrained)

    Raises:
        ValueError: If any buffer, chunk, headroom, sampler, or rate limiter
            setting is invalid.
        RuntimeError: If ``pin_host_memory`` is set and the buffers could not
            be page-locked.

    Lifetime: the numpy arrays returned by ``sample()`` are views into
    Rust-owned memory (ring buffers for ``Fifo``, ping-pong staging buffers for
    ``Uniform`` and ``Prioritised``). They are invalidated as soon as the next batch reuses those
    buffers, and the memory is freed when this Server is garbage-collected.
    Don't keep references to a batch beyond the next sample() call without
    ``np.copy``, and don't drop the Server while you still hold sample arrays.
    """

    def __init__(
        self,
        example: Any,
        batch_size: int,
        transport: TcpTransport | None = None,
        num_buffers: int | None = None,
        num_drainers: int = 8,
        producer_queue_size: int = 8,
        pin_host_memory: bool = False,
        capacity: int | None = None,
        chunk_size: int | None = None,
        write_headroom: int | None = None,
        sampler: Fifo | Uniform | Prioritised | None = None,
        rate_limiter: MinSize | SampleToInsertRatio | None = None,
    ):
        leaves, self._treedef = optree.tree_flatten(example)

        if not all(isinstance(leaf, np.ndarray) for leaf in leaves):
            raise TypeError("All leaves must be numpy arrays")

        self._shapes = [leaf.shape for leaf in leaves]
        dtype_sizes = [leaf.dtype.itemsize for leaf in leaves]
        self._dtypes = [leaf.dtype for leaf in leaves]
        self._batch_size = batch_size

        self._server = _Server(
            shapes=list(self._shapes),
            dtype_sizes=list(dtype_sizes),
            batch_size=batch_size,
            transport=transport,
            num_buffers=num_buffers,
            num_drainers=num_drainers,
            producer_queue_size=producer_queue_size,
            pin_host_memory=pin_host_memory,
            capacity=capacity,
            chunk_size=chunk_size,
            write_headroom=write_headroom,
            sampler=sampler,
            rate_limiter=rate_limiter,
        )

    def start(self) -> None:
        """Start the transport (bind port, accept connections)."""
        self._server.start()

    @property
    def port(self) -> int:
        """The port the transport is listening on, valid after ``start()``."""
        return self._server.port

    def sample(self) -> Sample | None:
        """
        Block until a batch is ready. Returns None on shutdown.

        Each leaf of ``Sample.batch`` is a zero-copy view into Rust-owned
        memory and is invalidated on the next ``sample()`` call. Use
        ``np.copy`` (or ``dataset_iter(copy=True)``) if you need to retain a
        batch beyond the next call.
        """
        result = self._server.sample()
        if result is None:
            return None
        flat_arrays, info = result

        reshaped = [
            np.frombuffer(b, dtype=d).reshape((self._batch_size,) + tuple(s))
            for b, d, s in zip(flat_arrays, self._dtypes, self._shapes)
        ]

        batch = optree.tree_unflatten(self._treedef, reshaped)
        return Sample(batch=batch, info=info)

    def dataset_iter(self, *, copy: bool = False) -> Generator[Sample, None, None]:
        """Yield Samples as batches become ready; returns on shutdown.

        Pass ``copy=True`` to deep-copy each batch and free the underlying
        ring slots for reuse on the next iteration.
        """
        while True:
            sample = self.sample()
            if sample is None:
                return
            if copy:
                sample = Sample(
                    batch=optree.tree_map(np.copy, sample.batch),
                    info=sample.info,
                )
            yield sample

    def submit(self, data: Any, priority: float | None = None) -> None:
        """Submit a single sample directly to the store (in-process / tests).

        Args:
            data: Single transition pytree matching ``example``.
            priority: Optional initial non-negative finite priority
                (``Prioritised`` only; defaults to the highest priority seen so
                far, starting at 1.0).
        """
        if priority is not None and isinstance(priority, (bool, np.bool_)):
            raise ValueError("priority must not be a bool")
        leaves, _ = optree.tree_flatten(data)
        self._server.submit([leaf.tobytes() for leaf in leaves], priority=priority)

    def update_priorities(self, keys: Any, priorities: Any) -> None:
        """Queue updated priorities for previously sampled ``keys``.

        Safe to call from any thread; applied before the next ``sample()``.
        Keys whose slots have already been overwritten are silently ignored.

        Raises:
            RuntimeError: If the server is not configured with ``Prioritised``.
            ValueError: If inputs are not 1-D, lengths differ, or priorities
                are negative, ``NaN``, or infinite.
        """
        if not self._server.has_priorities():
            raise RuntimeError(
                "update_priorities is only supported for Prioritised sampler"
            )
        keys_arr = np.asarray(keys)
        priorities_arr = np.asarray(priorities)
        if keys_arr.ndim != 1 or priorities_arr.ndim != 1:
            raise ValueError("keys and priorities must be 1-D arrays")
        if keys_arr.shape[0] != priorities_arr.shape[0]:
            raise ValueError("keys and priorities must have the same length")
        if keys_arr.dtype == np.bool_ or priorities_arr.dtype == np.bool_:
            raise ValueError("keys and priorities must not be boolean arrays")
        if keys_arr.size == 0:
            return
        if not np.issubdtype(keys_arr.dtype, np.integer):
            raise ValueError("keys must have an integer dtype")
        if np.issubdtype(keys_arr.dtype, np.signedinteger) and np.any(keys_arr < 0):
            raise ValueError("keys must be non-negative integers")
        if np.issubdtype(priorities_arr.dtype, np.complexfloating):
            raise ValueError("priorities must be real numbers")
        keys_u64 = np.ascontiguousarray(keys_arr, dtype=np.uint64)
        priorities_f64 = np.ascontiguousarray(priorities_arr, dtype=np.float64)
        self._server.update_priorities(keys_u64, priorities_f64)

    def close(self) -> None:
        """Signal shutdown, causing sample() to return None."""
        self._server.shutdown()

    def reset_histograms(self) -> None:
        """Reset the histogram fields on subsequent SampleInfo snapshots.
        Counters and gauges are unchanged.
        """
        self._server.reset_histograms()
