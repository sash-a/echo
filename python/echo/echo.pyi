"""Type stubs for the Rust extension module."""

from collections.abc import Sequence
from typing import Any

import numpy as np


class TcpTransport:
    def __init__(self, port: int, num_threads: int = 8) -> None: ...


class Fifo:
    def __init__(self) -> None: ...


class Uniform:
    sort_indices: bool
    seed: int | None
    def __init__(self, sort_indices: bool = False, seed: int | None = None) -> None: ...


class Prioritised:
    priority_exponent: float
    sort_indices: bool
    seed: int | None
    def __init__(
        self,
        priority_exponent: float = 1.0,
        sort_indices: bool = False,
        seed: int | None = None,
    ) -> None: ...


class MinSize:
    min_size_to_sample: int
    def __init__(self, min_size_to_sample: int) -> None: ...


class SampleToInsertRatio:
    samples_per_insert: float
    min_size_to_sample: int
    error_buffer: float
    def __init__(
        self,
        samples_per_insert: float,
        min_size_to_sample: int,
        error_buffer: float,
    ) -> None: ...


class HistSnapshot:
    count: int
    min_ns: int
    max_ns: int
    mean_ns: float
    p50_ns: int
    p90_ns: int
    p99_ns: int


class SampleInfo:
    store_size: int
    active_connections: int
    queue_depth_sum: int
    queue_depth_max: int
    push_blocked_count: int
    samples_inserted_total: int
    notify_count: int
    cas_success_total: int
    cas_failure_total: int
    reservation_retries_total: int
    drain_round: HistSnapshot
    memcpy: HistSnapshot
    queue_dwell: HistSnapshot
    keys: np.ndarray[Any, np.dtype[np.uint64]] | None
    probabilities: np.ndarray[Any, np.dtype[np.float64]] | None
    priorities: np.ndarray[Any, np.dtype[np.float64]] | None


class _Server:
    def __init__(
        self,
        shapes: Sequence[Sequence[int]],
        dtype_sizes: Sequence[int],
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
    ) -> None: ...
    @property
    def port(self) -> int: ...
    def start(self) -> None: ...
    def has_priorities(self) -> bool: ...
    def sample(self) -> tuple[list[np.ndarray[Any, np.dtype[np.uint8]]], SampleInfo] | None: ...
    def submit(self, data: Sequence[bytes], priority: float | None = None) -> None: ...
    def update_priorities(
        self,
        keys: np.ndarray[Any, np.dtype[np.uint64]],
        priorities: np.ndarray[Any, np.dtype[np.float64]],
    ) -> None: ...
    def reset_histograms(self) -> None: ...
    def shutdown(self) -> None: ...
